"""Project Colab compute for the reference baselines from measured L4 pilots (CLAUDE.md §3: re-budget from
measurements). No hand-typed throughput.

python scripts/colab_budget.py [--device laptop]   (laptop: -pilotLap runs, hours only, CU = 0)

Per model: steady-state seconds per clip-epoch = (seconds(long) - seconds(short)) / (epoch difference * (n_train + n_val))
from the -pilotL4 / -pilotL4e3 ledger runs (same 50+50 clips); fixed overhead = seconds(1 epoch) - 1 epoch.
(Validation clips are counted like training clips: conservative.) Projection over SAP §3/§4 grids with real
protocol sizes: tuning = 4 configs x seeds 0-2 per protocol; final = 5 seeds RWF, 3 per RLVS fold / LODO target.
CU = hours x configs/colab_rates.yaml L4 rate. Writes results/budget/colab_projection.json + ledger entry.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from plan_runs import PROTOCOLS  # noqa: E402
from vio.data.protocols import protocol_split  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.integrity.ledger import read_entries  # noqa: E402

def ep(runs):
    """Epochs of the latest run in a list of ledger entries."""
    return runs[-1]["config"]["epochs"]


EPOCHS = {"mnv2_bilstm": 10, "x3d_s": 10, "videomae_b": 10, "stgcnpp": 80, "ctrgcn": 80}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["L4", "laptop"], default="L4")
    dev = ap.parse_args().device
    t1, t3 = ("pilotL4", "pilotL4e3") if dev == "L4" else ("pilotLap", "pilotLape3")
    E = read_entries(ROOT / "ledger/ledger.jsonl")
    rate = yaml.safe_load((ROOT / "configs/colab_rates.yaml").read_text())["L4"]["cu_per_hour"] if dev == "L4" else 0.0
    sizes = {}
    for p in PROTOCOLS:
        _, tr, va = protocol_split(p)
        sizes[p] = len(tr) + len(va)
    out = {"device": dev, "cu_per_hour": rate, "models": {}}
    for m in ("mnv2_bilstm", "x3d_s", "videomae_b"):
        u1, u3 = (t1 + "ck", t3.replace("e3", "cke3")) if (dev == "laptop" and m == "videomae_b") else (t1, t3)
        r1 = [e for e in E if e.get("status") == "ok" and e["job_id"].startswith(f"px-{m}-rwf-{u1}-")]
        r3 = [e for e in E if e.get("status") == "ok" and e["job_id"].startswith(f"px-{m}-rwf-{u3}-")]
        if not (r1 and r3):
            out["models"][m] = "pilot missing"
            continue
        a, b = r1[-1]["result"], r3[-1]["result"]
        per = (b["seconds"] - a["seconds"]) / ((ep(r3) - ep(r1)) * (a["n_train"] + a["n_val"]))
        over = max(0.0, a["seconds"] - per * (a["n_train"] + a["n_val"]))
        run_h = {p: (per * n * EPOCHS[m] + over) / 3600 for p, n in sizes.items()}
        tune_h = sum(12 * h for h in run_h.values())
        final_h = sum((5 if p == "rwf" else 3) * h for p, h in run_h.items())
        out["models"][m] = {"sec_per_clip_epoch": round(per, 5), "overhead_s": round(over, 1),
                            "rwf_seed_run_min": round(run_h["rwf"] * 60, 1),
                            "tune_h": round(tune_h, 1), "final_h": round(final_h, 1),
                            "tune_cu": round(tune_h * rate, 1), "final_cu": round(final_h * rate, 1),
                            "inputs": [r1[-1]["job_id"], r3[-1]["job_id"]]}
    sk = {}
    for m in ("stgcnpp", "ctrgcn"):
        r = [e for e in E if e.get("status") == "ok" and e["job_id"].startswith(f"sk-{m}-rwf-{t1}-")]
        r3 = [e for e in E if e.get("status") == "ok" and e["job_id"].startswith(f"sk-{m}-rwf-{t3}-")]
        if r and r3 and r[-1]["config"].get("epochs") == 1:  # steady state: (t3 - t1) / 2 epochs
            a, b = r[-1]["result"], r3[-1]["result"]
            per = (b["seconds"] - a["seconds"]) / ((ep(r3) - ep(r)) * (a["n_train"] + a["n_val"]))
            over = max(0.0, a["seconds"] - per * (a["n_train"] + a["n_val"]))
            run_h = {p: (per * n * EPOCHS[m] + over) / 3600 for p, n in sizes.items()}
            sk[m] = {"sec_per_clip_epoch": round(per, 5), "overhead_s": round(over, 1),
                     "rwf_seed_run_min": round(run_h["rwf"] * 60, 1),
                     "tune_h": round(sum(12 * h for h in run_h.values()), 1),
                     "final_h": round(sum((5 if p == "rwf" else 3) * h for p, h in run_h.items()), 1),
                     "tune_cu": round(sum(12 * h for h in run_h.values()) * rate, 1),
                     "final_cu": round(sum((5 if p == "rwf" else 3) * h for p, h in run_h.items()) * rate, 1),
                     "inputs": [r[-1]["job_id"], r3[-1]["job_id"]]}
        elif r:
            res = r[-1]["result"]
            per = res["seconds"] / (2 * (res["n_train"] + res["n_val"]))  # 2-epoch run incl. setup: conservative
            run_h = {p: per * n * EPOCHS[m] / 3600 for p, n in sizes.items()}
            sk[m] = {"sec_per_clip_epoch_upper": round(per, 5), "rwf_seed_run_min": round(run_h["rwf"] * 60, 1),
                     "tune_h": round(sum(12 * h for h in run_h.values()), 1),
                     "final_h": round(sum((5 if p == "rwf" else 3) * h for p, h in run_h.items()), 1),
                     "tune_cu": round(sum(12 * h for h in run_h.values()) * rate, 1),
                     "final_cu": round(sum((5 if p == "rwf" else 3) * h for p, h in run_h.items()) * rate, 1),
                     "input": r[-1]["job_id"]}
        else:
            sk[m] = "pilot missing"
    out["models"].update(sk)
    tot = [v for v in out["models"].values() if isinstance(v, dict)]
    out["total_tune_cu"] = round(sum(v["tune_cu"] for v in tot), 1)
    out["total_final_cu"] = round(sum(v["final_cu"] for v in tot), 1)
    out["total_tune_h"] = round(sum(v["tune_h"] for v in tot), 1)
    out["total_final_h"] = round(sum(v["final_h"] for v in tot), 1)
    out["protocol_clips"] = sizes
    p = ROOT / f"results/budget/{'colab' if dev == 'L4' else 'laptop'}_projection.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": f"colab-budget-{t0}", "kind": "colab_budget",
                                                 "status": "ok", "start": t0, "end": t0,
                                                 "outputs": {str(p.relative_to(ROOT)): sha256_file(p)},
                                                 "result": {k: v for k, v in out.items() if k != "protocol_clips"}})
    print(json.dumps({k: v for k, v in out.items() if k != "protocol_clips"}, indent=1))


if __name__ == "__main__":
    main()
