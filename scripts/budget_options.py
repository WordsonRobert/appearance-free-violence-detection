"""Budget scenarios for the reference baselines, computed from the measured projections (no typed throughput).

python scripts/budget_options.py

Inputs: results/budget/{colab,laptop}_projection.json (scripts/colab_budget.py, from ledgered pilot runs),
docs/BUDGET.md total (scripts/budget_total.py), pilot seed rule. Device per model: the laptop if a laptop rate was
measured (the model fits in 6 GB), else Colab L4. Scenarios (SAP §3 equal treatment holds in each: every trained
family gets the same 4 configs x seeds 0-2 per tuned protocol):
  scope  all15 = rwf + RLVS 5x2 (10 folds) + 4 LODO;  rlvs5 = rwf + RLVS repeat 0 (5 folds) + 4 LODO;
         core5 = rwf + 4 LODO (MASTER_PLAN P1/P3 scope for pixel/skeleton baselines)
  reuse  final seeds 0-2 of the selected config are the tuning runs themselves (same config, same seeds,
         saved checkpoints) -> only the extra seeds are new runs (RWF: 2; others: 0)
G1 cells (12 ilodo cells x seeds 0-2, pixel families mnv2_bilstm and x3d_s) are added to every scenario.
Writes results/budget/options.json + ledger entry.
"""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from colab_budget import EPOCHS  # noqa: E402
from vio.data.protocols import DATASETS, protocol_split  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

MODELS = ("mnv2_bilstm", "x3d_s", "videomae_b", "stgcnpp", "ctrgcn")
G1_FAMS = ("mnv2_bilstm", "x3d_s")
SCOPES = {"all15": lambda p: True,
          "rlvs5": lambda p: not p.startswith("rlvs:r1"),
          "core5": lambda p: not p.startswith("rlvs")}


def rate(proj, m):
    v = proj["models"].get(m)
    if not isinstance(v, dict):
        return None
    per = v.get("sec_per_clip_epoch", v.get("sec_per_clip_epoch_upper"))
    return per, v.get("overhead_s", 0.0), "sec_per_clip_epoch" not in v


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-colab", action="store_true", help="every model on the L4 (L4 rates only)")
    all_colab = ap.parse_args().all_colab
    col = json.loads((ROOT / "results/budget/colab_projection.json").read_text())
    lap = json.loads((ROOT / "results/budget/laptop_projection.json").read_text())
    cu_h = col["cu_per_hour"]
    sizes = col["protocol_clips"]
    g1 = {}
    for t in DATASETS:
        for s in DATASETS:
            if s != t:
                _, tr, va = protocol_split(f"ilodo:{t}:{s}")
                g1[f"ilodo:{t}:{s}"] = len(tr) + len(va)
    dev, upper = {}, []
    for m in MODELS:
        r = rate(lap, m)
        dev[m] = ("laptop", r) if (r and not all_colab) else ("L4", rate(col, m))
        if dev[m][1] and dev[m][1][2]:
            upper.append(m)

    def hours(m, n):
        per, over, _ = dev[m][1]
        return (per * n * EPOCHS[m] + over) / 3600

    used = subprocess.run([sys.executable, str(ROOT / "scripts/budget_total.py")], capture_output=True,
                          text=True).stdout.strip()
    out = {"device": {m: dev[m][0] for m in MODELS}, "upper_bound_rates": upper, "budget_now": used,
           "cu_per_hour_L4": cu_h, "scenarios": {}}
    for sc, keep in SCOPES.items():
        protos = [p for p in sizes if keep(p)]
        for reuse in (False, True):
            tot = {"L4_h": 0.0, "laptop_h": 0.0}
            per_model = {}
            for m in MODELS:
                h = 0.0
                for p in protos:
                    seeds = 5 if p == "rwf" else 3
                    new_final = max(0, seeds - 3) if reuse else seeds
                    h += (12 + new_final) * hours(m, sizes[p])
                if m in G1_FAMS:
                    h += sum(3 * hours(m, n) for n in g1.values())
                per_model[m] = round(h, 1)
                tot["L4_h" if dev[m][0] == "L4" else "laptop_h"] += h
            out["scenarios"][f"{sc}{'+reuse' if reuse else ''}"] = {
                "protocols": len(protos), "L4_h": round(tot["L4_h"], 1), "colab_cu": round(tot["L4_h"] * cu_h, 1),
                "laptop_gpu_h": round(tot["laptop_h"], 1), "hours_per_model": per_model,
                "colab_cu_without": {m: round((tot["L4_h"] - per_model[m]) * cu_h, 1) for m in MODELS
                                     if dev[m][0] == "L4"}}
    p = ROOT / f"results/budget/options{'_all_colab' if all_colab else ''}.json"
    p.write_text(json.dumps(out, indent=1))
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": f"budget-options-{t0}", "kind": "budget_options",
                                                 "status": "ok", "start": t0, "end": t0,
                                                 "inputs": {f: sha256_file(ROOT / f) for f in
                                                            ("results/budget/colab_projection.json",
                                                             "results/budget/laptop_projection.json")},
                                                 "outputs": {str(p.relative_to(ROOT)): sha256_file(p)},
                                                 "result": {k: v for k, v in out.items() if k != "scenarios"}})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
