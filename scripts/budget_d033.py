"""D-033 budget table (by code): per model -> device, hours, CU; totals vs caps; headroom for VLM and PoseC3D.

python scripts/budget_d033.py [--since 2026-12-15T01:30]

Baselines: RWF + 4 LODO, 4 configs x seeds 0-2 tuning + extra final seeds (reuse), G1 cells (12 ilodo x seeds 0-2)
for mnv2_bilstm, x3d_s; rates from results/budget/{laptop,colab}_projection.json (VideoMAE and MobileNetV2 on the L4,
X3D-S and ST-GCN++ on the laptop; ST-GCN++ divided by --stgcnpp-concurrency if a measured speedup is given).
GNN families (laptop): remaining tuning cells (no ok tune result yet) x measured per-clip pack rate (tune_pg ledger
entries; families without one use a named proxy, flagged), finals = 0 new runs (seeds_per_gnn <= 3, reuse), G1 cells
for pg-L3 and l0-fixed. Caps: 160 CU incl. spent (D-035; was 130 under D-033) (docs/BUDGET.md); 120 laptop GPU-h from --since.
Writes results/budget/d033.json + ledger entry.
"""

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from colab_budget import EPOCHS  # noqa: E402
from plan_runs import BASELINE_PROTOCOLS, GNN, GNN_MODEL, PROTOCOLS, tuning_state  # noqa: E402
from vio.data.protocols import DATASETS, protocol_split  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.integrity.ledger import read_entries  # noqa: E402

CAP_CU, CAP_LAPTOP_H = 160.0, 120.0  # D-035 raised CU cap 130 -> 160
PLACE = {"mnv2_bilstm": "L4", "videomae_b": "L4", "x3d_s": "laptop", "stgcnpp": "laptop"}
PROXY = {"pg-L3": "pg-L2", "pg-L4": "pg-L2", "pg-L5": "pg-L2", "pg-L7": "pg-L2", "pg-L8": "pg-L2",
         "deepsets": "pg-L2", "cign3d": "cign2d"}  # used only while a family has no measured tuning pack


def sizes_of(protos):
    out = {}
    for p in protos:
        _, tr, va = protocol_split(p)
        out[p] = len(tr) + len(va)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-12-15T01:30")
    ap.add_argument("--stgcnpp-concurrency", type=float, default=1.0, help="measured throughput speedup")
    a = ap.parse_args()
    E = read_entries(ROOT / "ledger/ledger.jsonl")
    col = json.loads((ROOT / "results/budget/colab_projection.json").read_text())
    lap = json.loads((ROOT / "results/budget/laptop_projection.json").read_text())
    cu_h = col["cu_per_hour"]
    g1 = sizes_of([f"ilodo:{t}:{s}" for t in DATASETS for s in DATASETS if s != t])
    base_sz = sizes_of(BASELINE_PROTOCOLS)
    all_sz = sizes_of(PROTOCOLS)
    rows = []
    for m, dev in PLACE.items():
        v = (lap if dev == "laptop" else col)["models"][m]
        per = v.get("sec_per_clip_epoch", v.get("sec_per_clip_epoch_upper"))
        over = v.get("overhead_s", 0.0)
        speed = a.stgcnpp_concurrency if m == "stgcnpp" else 1.0
        h1 = {p: (per * n * EPOCHS[m] + over) / 3600 / speed for p, n in {**base_sz, **g1}.items()}
        h = sum((12 + (2 if p == "rwf" else 0)) * h1[p] for p in base_sz)
        if m in ("mnv2_bilstm", "x3d_s"):
            h += sum(3 * h1[p] for p in g1)
        rows.append({"model": m, "device": dev, "hours": round(h, 1), "cu": round(h * cu_h, 1) if dev == "L4" else 0.0,
                     "rate": "upper bound" if "sec_per_clip_epoch" not in v else "measured",
                     "basis": v.get("inputs", v.get("input"))})
    # GNN families + L0-fixed (laptop)
    rate, src = {}, {}
    for fam in list(GNN):
        t = [e for e in E if e.get("kind") == "tune_pg" and e.get("status") == "ok"
             and e["config"].get("model") == GNN_MODEL.get(fam, "PersonGraphNet")
             and e["config"].get("rung") == GNN[fam][GNN[fam].index("--rung") + 1]]
        if t:
            rate[fam] = float(np.mean([e["result"]["seconds"] / (e["result"]["n_train"] + e["result"]["n_val"])
                                       for e in t]))
            src[fam] = f"measured ({len(t)} tuning packs)"
    pil = [e for e in E if e.get("kind") == "train_pg" and e.get("status") == "ok" and e["config"].get("model") == "CIGN2D"
           and len(e["config"].get("seeds", [])) == 20]
    if "cign2d" not in rate and pil:  # 20-seed pilot = 5 packs of 4; a 12-member tuning pack = 3 packs
        rate["cign2d"] = float(np.mean([e["result"]["seconds"] * 3 / 5 / (e["result"]["n_train"] + e["result"]["n_val"])
                                        for e in pil]))
        src["cign2d"] = f"20-seed pilots x 3/5 ({len(pil)} runs)"
    for fam, p in PROXY.items():
        if fam not in rate and p in rate:
            rate[fam], src[fam] = rate[p], f"PROXY = {p} rate"
    l0 = [e for e in E if e.get("kind") == "train_l0" and e.get("status") == "ok" and e["config"].get("variant") == "fixed"]
    l0_rate = float(np.mean([e["result"]["seconds"] / len(e["config"]["seeds"])
                             / (e["result"]["n_train"] + e["result"]["n_val"]) for e in l0]))
    gnn_h, missing = 0.0, []
    for fam in GNN:
        if fam not in rate:
            missing.append(fam)
            continue
        rem = [p for p in PROTOCOLS if tuning_state(E, fam, p)[0] is None]
        h = sum(rate[fam] * all_sz[p] for p in rem) / 3600
        if fam == "pg-L3":
            h += sum(rate[fam] / 4 * n for n in g1.values()) / 3600  # 3 seeds = one pack of 4 (upper bound)
        gnn_h += h
        rows.append({"model": fam, "device": "laptop", "hours": round(h, 1), "cu": 0.0, "rate": src[fam],
                     "remaining_tuning_protocols": len(rem)})
    rem = [p for p in PROTOCOLS if tuning_state(E, "l0-fixed", p)[0] is None]
    h = (sum(12 * l0_rate * all_sz[p] for p in rem) + sum(3 * l0_rate * n for n in g1.values())) / 3600
    rows.append({"model": "l0-fixed", "device": "laptop", "hours": round(h, 1), "cu": 0.0,
                 "rate": f"measured ({len(l0)} runs)", "remaining_tuning_protocols": len(rem)})
    used = subprocess.run([sys.executable, str(ROOT / "scripts/budget_total.py")], capture_output=True, text=True).stdout
    spent = float(re.search(r"≈ ([0-9.]+) /", used).group(1))
    lap_h = sum(r["hours"] for r in rows if r["device"] == "laptop")
    cu = sum(r["cu"] for r in rows)
    out = {"rows": rows, "gnn_families_without_rate": missing, "gnn_final_new_runs": 0,
           "totals": {"colab_cu_planned": round(cu, 1), "colab_cu_spent": spent,
                      "colab_cu_total": round(cu + spent, 1), "cap_cu": CAP_CU,
                      "cu_left_for_vlm_posec3d": round(CAP_CU - cu - spent, 1),
                      "laptop_gpu_h_planned": round(lap_h, 1), "cap_laptop_h": CAP_LAPTOP_H, "since": a.since,
                      "laptop_h_left": round(CAP_LAPTOP_H - lap_h, 1)},
           "stgcnpp_concurrency": a.stgcnpp_concurrency}
    p = ROOT / "results/budget/d033.json"
    p.write_text(json.dumps(out, indent=1))
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": f"budget-d033-{t0}", "kind": "budget_d033", "status": "ok",
                                                 "start": t0, "end": t0,
                                                 "outputs": {"results/budget/d033.json": sha256_file(p)},
                                                 "result": out["totals"]})
    w = max(len(r["model"]) for r in rows)
    print(f"{'model':{w}s}  device  hours     CU  rate")
    for r in rows:
        print(f"{r['model']:{w}s}  {r['device']:6s} {r['hours']:6.1f} {r['cu']:6.1f}  {r['rate']}")
    print(json.dumps(out["totals"]))


if __name__ == "__main__":
    main()
