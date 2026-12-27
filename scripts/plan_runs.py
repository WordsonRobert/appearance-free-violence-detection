"""Generate the validation-stage job matrix (SAP §2-§3) as job lists, by code. Nothing here touches test data.

python scripts/plan_runs.py tune  --where laptop|colab --out queue/<name>.yaml
python scripts/plan_runs.py final --where laptop|colab --out queue/<name>.yaml

tune : for each (family, protocol) with no ok tuning result yet: GNN families via train_pg --tune (one 12-member pack
       job), L0-fixed / pixel / skeleton via 4 configs x seeds 0-2 (CPU baselines are tuned in queueA).
final: for each (family, protocol) whose tuning is complete: the selected configuration (max mean val AUROC over
       seeds 0-2, ties -> c1, SAP §3) with the SAP seed count (results/pilot/pilot_stats.json seeds_per_gnn for GNN
       families; SAP §4 counts for the reference baselines), unless an ok final run already exists.
laptop = GNN families and L0; colab = pixel, skeleton and CIGN-3D (L8 inputs are large).
The output yaml is read by scripts/make_queue.py (colab) or turned into a shell queue (laptop: --sh).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity.ledger import live_entries as read_entries  # noqa: E402  (superseded runs excluded, A-001)

PROTOCOLS = (["rwf"] + [f"rlvs:r{r}f{f}" for r in (0, 1) for f in range(5)]
             + [f"lodo:{d}" for d in ("rwf2000", "rlvs", "hockey", "scvd")])
TCFGS = ["c1", "c2", "c3", "c4"]
# family -> (where, script, fixed args, config filter on ledger entries)
GNN = {f"pg-{r}": ["--rung", r] for r in ("L1", "L2", "L3", "L4", "L5", "L7", "L8")}
GNN.update({"cign2d": ["--model", "cign2d", "--rung", "L4"], "deepsets": ["--model", "deepsets", "--rung", "L4"],
            "cign3d": ["--model", "cign3d", "--rung", "L8", "--pack-size", "2"]})
GNN["pg-L8"] += ["--pack-size", "2"]  # D-038: 3D (L8) tuning packs of 4 exceed the 6 GB laptop GPU; packs of 2 fit
GNN_MODEL = {"cign2d": "CIGN2D", "deepsets": "NodeDeepSets", "cign3d": "CIGN3D"}
PIXEL = ("mnv2_bilstm", "x3d_s", "videomae_b")
SKEL = ("stgcnpp",)  # D-033: CTR-GCN dropped (budget); code kept
BASELINE_PROTOCOLS = ["rwf"] + [f"lodo:{d}" for d in ("rwf2000", "rlvs", "hockey", "scvd")]  # D-033: RWF + LODO only
G1_FAMS = ("pg-L3", "l0-fixed", "mnv2_bilstm", "x3d_s")  # SAP §7
COLAB = ("mnv2_bilstm", "videomae_b")  # D-033 placement; everything else on the laptop
REF_SEEDS = {"rwf": 5, "rlvs": 3, "lodo": 3}  # SAP §4: pixel and skeleton baselines (5 RWF, 3 per LODO / RLVS fold)


def where_of(fam):
    return "colab" if fam in COLAB else "laptop"


def protocols_of(fam):
    return BASELINE_PROTOCOLS if (fam in PIXEL or fam in SKEL) else PROTOCOLS


def _match(e, fam, proto):
    c = e.get("config") or {}
    if c.get("protocol", "rwf") != proto or c.get("limit") or any(t in e["job_id"] for t in ("-smoke", "-pilot", "-memtest")):
        return False
    if fam in GNN:
        rung = GNN[fam][GNN[fam].index("--rung") + 1]
        return c.get("model") == GNN_MODEL.get(fam, "PersonGraphNet") and c.get("rung") == rung
    if fam == "l0-fixed":
        return e.get("kind") == "train_l0" and c.get("variant") == "fixed"
    return c.get("model") == fam


def tuning_state(E, fam, proto):
    """Returns (selected tcfg or None, done configs)."""
    if fam in GNN:
        t = [e for e in E if e.get("kind") == "tune_pg" and e.get("status") == "ok" and _match(e, fam, proto)]
        return (t[-1]["result"]["tune_selected"] if t else None), None
    kinds = {"l0-fixed": "train_l0"} | {p: "train_pixel" for p in PIXEL} | {s: "train_skel" for s in SKEL}
    per = {}
    for c in TCFGS:
        r = [e for e in E if e.get("kind") == kinds[fam] and e.get("status") == "ok" and _match(e, fam, proto)
             and (e["config"].get("tcfg") or "c1") == c and e["config"].get("seeds") == [0, 1, 2]]
        if r:
            per[c] = float(np.mean(r[-1]["result"]["val_auroc_per_seed"]))
    if len(per) < 4:
        return None, per
    return max(TCFGS, key=lambda c: (round(per[c], 12), c == "c1")), per


def job(fam, proto, tcfg, seeds, tag=""):
    p = proto.replace(":", "_")
    if fam in GNN:
        args = GNN[fam] + ["--protocol", proto, "--seeds", seeds] + (["--tune"] if tcfg == "tune" else
                                                                       ["--tcfg", tcfg])
        return {"id": f"{fam}-{p}-{tcfg}{tag}", "script": "scripts/train_pg.py", "args": args}
    if fam == "l0-fixed":
        return {"id": f"l0f-{p}-{tcfg}{tag}", "script": "scripts/train_l0.py",
                "args": ["--variant", "fixed", "--protocol", proto, "--seeds", seeds, "--tcfg", tcfg]}
    script = "scripts/train_pixel.py" if fam in PIXEL else "scripts/train_skel.py"
    return {"id": f"{fam}-{p}-{tcfg}{tag}", "script": script,
            "args": ["--model", fam, "--protocol", proto, "--seeds", seeds, "--tcfg", tcfg]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "final", "g1"])
    ap.add_argument("--where", choices=["laptop", "colab"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", help="comma list (default: all for --where)")
    ap.add_argument("--sh", action="store_true", help="write a sequential bash queue instead of yaml")
    ap.add_argument("--extra-shard", nargs="*", default=[],
                    help="ledger shard(s) of a running Colab session (fetched copy): read for planning only, not merged")
    a = ap.parse_args()
    E = read_entries(ROOT / "ledger/ledger.jsonl")
    for sp in a.extra_shard:
        E = E + [json.loads(x) for x in Path(sp).read_text().splitlines() if x.strip()]
    fams = list(GNN) + ["l0-fixed"] + list(PIXEL) + list(SKEL)
    fams = [f for f in fams if where_of(f) == a.where]
    if a.families:
        fams = [f for f in fams if f in a.families.split(",")]
    gnn_seeds = None
    if a.stage == "g1":
        jobs = []
        for fam in [f for f in fams if f in G1_FAMS]:
            for t in ("rwf2000", "rlvs", "hockey", "scvd"):
                sel, _ = tuning_state(E, fam, f"lodo:{t}")
                for s in ("rwf2000", "rlvs", "hockey", "scvd"):
                    if s == t:
                        continue
                    cell = f"ilodo:{t}:{s}"
                    if sel is None:
                        print(f"[g1] {fam} {cell}: lodo:{t} tuning not done yet")
                        continue
                    if any(e.get("status") == "ok" and _match(e, fam, cell) and (e["config"].get("tcfg") or "c1") == sel
                           and set(e["config"].get("seeds", [])) >= {0, 1, 2} for e in E):
                        continue
                    jobs.append(job(fam, cell, sel, "0-2", tag="-g1"))
        return write(a, jobs, 0)
    if a.stage == "final":
        ps = ROOT / "results/pilot/pilot_stats.json"
        gnn_seeds = int(json.loads(ps.read_text())["pooled"]["seeds_per_gnn"])
    jobs, skipped = [], 0
    for fam in fams:
        for proto in protocols_of(fam):
            sel, per = tuning_state(E, fam, proto)
            if a.stage == "tune":
                if sel is not None:
                    skipped += 1
                    continue
                if fam in GNN:
                    jobs.append(job(fam, proto, "tune", "0-2"))
                else:
                    jobs += [job(fam, proto, c, "0-2") for c in TCFGS if c not in (per or {})]
            else:
                if sel is None:
                    continue
                if fam in GNN or fam == "l0-fixed":
                    n = gnn_seeds
                else:
                    n = REF_SEEDS[proto.split(":")[0]]
                # SAP §3 reuse: seeds 0-2 of the selected configuration are its tuning runs; only seeds >= 3 are new
                have = {0, 1, 2}
                for e in E:
                    if (e.get("status") == "ok" and _match(e, fam, proto) and e.get("kind") != "tune_pg"
                            and (e["config"].get("tcfg") or "c1") == sel):
                        have |= set(e["config"].get("seeds", []))
                need = [k for k in range(n) if k not in have]
                if not need:
                    skipped += 1
                    continue
                jobs.append(job(fam, proto, sel, f"{need[0]}-{need[-1]}", tag="-final"))
    return write(a, jobs, skipped)


def write(a, jobs, skipped):
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.sh:
        lines = ["#!/usr/bin/env bash", "# generated by scripts/plan_runs.py; sequential on the laptop GPU",
                 "source ~/venvs/gatv/bin/activate", f"cd {ROOT}",
                 'run() { echo "=== $* $(date -Iseconds)"; python "$@" 2>&1 | grep -E "val_auroc_mean|tune_selected|'
                 'Error|Traceback" | cut -c1-400; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || echo "FAILED rc=$rc $*"; }']
        lines += ["run " + " ".join([j["script"]] + [x if not x.startswith("-") or "=" in x else x for x in j["args"]])
                  for j in jobs]
        lines.append("echo PLAN_DONE")
        out.write_text("\n".join(lines) + "\n")
        out.chmod(0o755)
    else:
        out.write_text(yaml.safe_dump([{**j, "priority": 1} for j in jobs], sort_keys=False, width=200))
    print(f"{len(jobs)} jobs -> {out} ({skipped} family-protocol cells already done)")


if __name__ == "__main__":
    main()
