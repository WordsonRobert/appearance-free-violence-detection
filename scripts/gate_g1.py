"""Gate G1 (SAP §7) from the inner-LODO cells. No LODO target data is used.

python scripts/gate_g1.py [--dry]

For each of the 12 cells ilodo:<t>:<s> it takes the latest ok ledger run with an eval part for: L3 (train_pg,
model PersonGraphNet, rung L3), L0-fixed (train_l0, variant fixed), MobileNetV2-BiLSTM and X3D-S (train_pixel).
Per cell: seed-averaged eval AUROC; "best pixel" = the pixel model with the higher seed-averaged AUROC in that cell.
Statistic 1: P(L3 - best pixel > 0) = baycomp hierarchical correlated t-test (cells as datasets, seeds as folds,
paired by seed index over the seeds both have, rope 0, default priors). Statistic 2: mean over cells of
(L3 - L0-fixed) seed-averaged AUROC difference.
Decision: pivot to the measurement study iff P < 0.6 AND mean(L3 - L0) <= 0.03.
Writes results/gates/g1.json and a ledger entry (kind gate_g1). --dry: report which cells are missing, write nothing.

Note: httpstan's compiled models need its bundled TBB; the script re-executes itself with LD_PRELOAD set.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _ensure_tbb():
    import importlib.util
    spec = importlib.util.find_spec("httpstan")
    if spec is None:
        return
    tbb = Path(spec.origin).parent / "lib/libtbb.so.2"
    if tbb.exists() and str(tbb) not in os.environ.get("LD_PRELOAD", ""):
        env = dict(os.environ, LD_PRELOAD=f"{tbb}:{os.environ.get('LD_PRELOAD', '')}".rstrip(":"))
        os.execve(sys.executable, [sys.executable, *sys.argv], env)


def latest_eval_run(entries, kind, pred):
    ok = [e for e in entries if e.get("kind") == kind and e.get("status") == "ok" and pred(e)
          and not any(t in e["job_id"] for t in ("-smoke", "-pilot"))
          and "eval_auroc_per_seed" in (e.get("result") or {})]
    return ok[-1] if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if not a.dry:
        _ensure_tbb()
    import numpy as np

    from vio.data.protocols import DATASETS
    from vio.integrity.rundirs import find_run_dir
    from vio.integrity import ledger
    from vio.integrity.hashing import sha256_file
    from vio.integrity.ledger import live_entries as read_entries  # superseded runs excluded (A-001)

    E = read_entries(ROOT / "ledger/ledger.jsonl")
    sys.path.insert(0, str(ROOT / "scripts"))
    from plan_runs import tuning_state
    fam_plan = {"L3": "pg-L3", "L0": "l0-fixed", "mnv2_bilstm": "mnv2_bilstm", "x3d_s": "x3d_s"}
    cells = [f"ilodo:{t}:{s}" for t in DATASETS for s in DATASETS if s != t]
    fams = {
        "L3": ("train_pg", lambda e, p: e["config"].get("model") == "PersonGraphNet" and e["config"].get("rung") == "L3"),
        "L0": ("train_l0", lambda e, p: e["config"].get("variant") == "fixed"),
        "mnv2_bilstm": ("train_pixel", lambda e, p: e["config"].get("model") == "mnv2_bilstm"),
        "x3d_s": ("train_pixel", lambda e, p: e["config"].get("model") == "x3d_s"),
    }
    table, missing, inputs = {}, [], {}
    for c in cells:
        for f, (kind, pr) in fams.items():
            sel, _ = tuning_state(E, fam_plan[f], "lodo:" + c.split(":")[1])  # SAP §7: lodo:<t> selection
            if sel is None:
                missing.append((c, f + " (lodo tuning not done)"))
                continue
            r = latest_eval_run(E, kind, lambda e: e["config"].get("protocol") == c and not e["config"].get("limit")
                                and pr(e, c) and (e["config"].get("tcfg") or "c1") == sel
                                and set(e["config"].get("seeds", [])) >= {0, 1, 2})
            if r is None:
                missing.append((c, f))
                continue
            run = find_run_dir(ROOT, r["job_id"])  # laptop or fetched Colab run; hash-checked below
            if sha256_file(run / "eval_preds.parquet") != r["outputs"]["eval_preds.parquet"]:
                raise SystemExit(f"hash mismatch {r['job_id']}")
            inputs[f"{c}|{f}"] = r["job_id"]
            table.setdefault(c, {})[f] = r["result"]["eval_auroc_per_seed"]
    if missing or a.dry:
        print(json.dumps({"missing": missing, "present": len(inputs)}, indent=1))
        if missing:
            raise SystemExit(f"{len(missing)} cell-family runs missing: no decision")
        return
    import baycomp
    xs, ys, l0d, best = [], [], [], {}
    for c in cells:
        t = table[c]
        bp = max(["mnv2_bilstm", "x3d_s"], key=lambda f: np.mean(t[f]))
        best[c] = bp
        n = min(len(t["L3"]), len(t[bp]))
        xs.append(t["L3"][:n])
        ys.append(t[bp][:n])
        l0d.append(float(np.mean(t["L3"]) - np.mean(t["L0"])))
    n = min(len(v) for v in xs)
    x = np.array([v[:n] for v in xs])
    y = np.array([v[:n] for v in ys])
    p_l3_better = float(baycomp.HierarchicalTest.probs(x, y, rope=0, random_state=20261213)[0])
    mean_l0 = float(np.mean(l0d))
    pivot = (p_l3_better < 0.6) and (mean_l0 <= 0.03)
    out = {"p_L3_minus_bestpixel_gt0": round(p_l3_better, 4), "mean_L3_minus_L0": round(mean_l0, 4),
           "mean_L3_minus_bestpixel": round(float((x - y).mean()), 4), "seeds_paired": int(n),
           "best_pixel_per_cell": best, "decision": "PIVOT to measurement study" if pivot else "PASS",
           "runs": inputs}
    p = ROOT / "results/gates/g1.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": f"gate-g1-{t0}", "kind": "gate_g1", "status": "ok",
                                                 "start": t0, "end": t0, "inputs": inputs,
                                                 "outputs": {"results/gates/g1.json": sha256_file(p)},
                                                 "result": {k: v for k, v in out.items() if k != "runs"}})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
