"""Post hoc, descriptive only (A-004 Q10 b): hardware comparison from runs that already exist, no new compute.

python scripts/post_hardware.py -> results/post/hardware/hardware.json + ledger entry (kind post_hardware)

Source: the sealed-prediction reproduction checks. Every predict_sealed job re-scored the source run's validation clips
from its saved checkpoints and recorded max/mean |diff| against the training-time validation predictions. Training
hardware = the source run's result.gpu; prediction hardware = NVIDIA L4 when a Colab worker entry (kind script,
job_id pred-<run_id>[-...]) exists, else the laptop (RTX 4050). Pairs (train hw, predict hw) x model family are summarised
(n, median/max of the max |diff|, median of the mean |diff|). Same-hardware pairs separate checkpoint-rounding effects
(fp16 pixel checkpoints, D-040) from cross-hardware effects. No test labels are used.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.integrity.ledger import live_entries  # noqa: E402

TRAIN = ("train_pixel", "train_pg", "tune_pg", "train_l0", "train_skel")


def hw(name):
    n = str(name or "")
    return "L4" if "L4" in n else ("A100" if "A100" in n else ("laptop RTX 4050" if "4050" in n else "unknown"))


def main():
    E = live_entries(ROOT / "ledger/ledger.jsonl")
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    train = {e["job_id"]: e for e in E if e.get("status") == "ok" and e.get("kind") in TRAIN}
    colab_pred = {e["job_id"] for e in E if e.get("kind") == "script" and str(e.get("job_id", "")).startswith("pred-")
                  and e.get("status") == "ok"}
    groups = {}
    for e in E:
        if e.get("kind") != "predict_sealed" or e.get("status") != "ok":
            continue
        rid, r = e.get("source_run"), e.get("result") or {}
        if rid not in train or "val_reproduction_max_abs_diff" not in r:
            continue
        fam = rid.split("-")[1] if rid.startswith(("px-", "sk-")) else rid.rsplit("-", 1)[0].split("-")[0]
        on_colab = any(j == f"pred-{rid}" or j.startswith(f"pred-{rid}-") for j in colab_pred)
        key = (fam, hw((train[rid].get("result") or {}).get("gpu")), "L4" if on_colab else "laptop RTX 4050")
        groups.setdefault(key, []).append((r["val_reproduction_max_abs_diff"], r.get("val_reproduction_mean_abs_diff")))
    rows = []
    for (fam, tr, pr), v in sorted(groups.items()):
        mx = np.array([a for a, _ in v], float)
        mn = np.array([b for _, b in v if b is not None], float)
        rows.append({"family": fam, "train_hw": tr, "predict_hw": pr, "cross_hardware": tr != pr, "n_runs": len(v),
                     "max_abs_diff_median": float(np.median(mx)), "max_abs_diff_max": float(mx.max()),
                     "mean_abs_diff_median": float(np.median(mn)) if len(mn) else None})
    d = ROOT / "results/post/hardware"
    d.mkdir(parents=True, exist_ok=True)
    (d / "hardware.json").write_text(json.dumps({"note": "post hoc, descriptive only (A-004 Q10 b); no new compute",
                                                 "rows": rows}, indent=1))
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"post-hardware-{t0[:16]}", "kind": "post_hardware", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": {},
        "outputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(d.iterdir())}, "result": {"n_rows": len(rows)}})
    for r in rows:
        print(f"{r['family']:14s} train {r['train_hw']:16s} predict {r['predict_hw']:16s} n={r['n_runs']:3d} "
              f"max|d| med {r['max_abs_diff_median']:.2e} max {r['max_abs_diff_max']:.2e} "
              f"mean|d| med {r['mean_abs_diff_median'] if r['mean_abs_diff_median'] is None else format(r['mean_abs_diff_median'], '.2e')}")


if __name__ == "__main__":
    main()
