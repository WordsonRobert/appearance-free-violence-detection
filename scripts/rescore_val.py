"""A-003 audit: re-score pixel-model validation clips from the saved (fp16) checkpoints and compare with the
training-time validation predictions (val_preds.parquet, scored with the fp32 weights during training).

python scripts/rescore_val.py --runs RUN_ID [RUN_ID ...]

For every run: loads ckpt_seed<s>.pt for the run's seeds, scores the run's validation clips (open labels; no test
data is touched) with scripts/train_pixel.py's own score() at the training batch size, and writes
runs/<audit_id>/<run_id>__val_rescored.parquet (clip_id, seed, prob_train, prob_rescored, label) plus summary.json:
per run n_clips_gt_0.1 (seed x clip pairs), max/mean |diff|, mean-over-seeds AUROC of the training-time and of the
rescored predictions and their difference. The audit is ledgered (kind audit_rescore)."""
import argparse
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.data.protocols import protocol_split  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import config_hash, sha256_file  # noqa: E402
from vio.integrity.rundirs import find_run_dir  # noqa: E402


def _train_pixel():
    spec = importlib.util.spec_from_file_location("train_pixel", ROOT / "scripts/train_pixel.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    import torch

    tp = _train_pixel()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    chash = config_hash(commit, {"runs": sorted(a.runs), "purpose": "A-003 val rescore"}, {}, "rescore_val")
    aid = f"audit-rescore-{chash[:12]}"
    out = ROOT / "runs" / aid
    out.mkdir(parents=True, exist_ok=True)
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary = {}
    try:
        for rid in a.runs:
            run = find_run_dir(ROOT, rid)
            cfg = json.loads((run / "config.json").read_text())
            seeds, prot, model = cfg["seeds"], cfg["protocol"], cfg["model"]
            va = protocol_split(prot)[2]
            vp = pd.read_parquet(run / "val_preds.parquet")
            rows = []
            for s in seeds:
                st = torch.load(run / f"ckpt_seed{s}.pt", map_location="cpu", weights_only=True)
                pr = tp.score(model, st, va, dev, cfg["batch"], a.workers)
                ref = vp[vp.seed == s].set_index("clip_id").loc[va]
                rows.append(pd.DataFrame({"clip_id": va, "seed": s, "prob_train": ref["prob"].to_numpy(),
                                          "prob_rescored": pr, "label": ref["label"].to_numpy()}))
            df = pd.concat(rows, ignore_index=True)
            f = out / f"{rid}__val_rescored.parquet"
            df.to_parquet(f, index=False)
            d = (df.prob_rescored - df.prob_train).abs()
            au_t = [auroc(g.label.to_numpy(), g.prob_train.to_numpy()) for _, g in df.groupby("seed")]
            au_r = [auroc(g.label.to_numpy(), g.prob_rescored.to_numpy()) for _, g in df.groupby("seed")]
            summary[rid] = {"model": model, "protocol": prot, "tcfg": cfg.get("tcfg"), "seeds": seeds,
                            "n_pairs": int(len(df)), "n_pairs_gt_0.1": int((d > 0.1).sum()),
                            "n_clips_gt_0.1": int(df.loc[d > 0.1, "clip_id"].nunique()),
                            "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                            "auroc_train_per_seed": au_t, "auroc_rescored_per_seed": au_r,
                            "auroc_train_mean": float(np.mean(au_t)), "auroc_rescored_mean": float(np.mean(au_r)),
                            "auroc_train_minus_rescored": float(np.mean(au_t) - np.mean(au_r))}
            print(json.dumps({rid: {k: summary[rid][k] for k in ("n_clips_gt_0.1", "max_abs_diff", "mean_abs_diff",
                                                                  "auroc_train_minus_rescored")}}), flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": aid, "kind": "audit_rescore", "status": "failed",
                      "start": t0, "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "config_hash": chash, "config": {"runs": a.runs}, "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": aid, "kind": "audit_rescore", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash,
        "config": {"runs": a.runs, "git_commit": commit},
        "outputs": {p.name: sha256_file(p) for p in sorted(out.iterdir())}, "result": {"n_runs": len(summary)}})
    print(json.dumps({"audit": aid, "n_runs": len(summary)}))


if __name__ == "__main__":
    main()
