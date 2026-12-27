"""Phase 3 pilot statistics (SAP §4) from ledger-listed validation prediction files only.

python scripts/pilot_stats.py

Uses the latest 'ok' train_pg ledger entries with 20 seeds for model A = PersonGraphNet L2 and
model B = CIGN2D, on protocols rwf and rlvs:r0f0..r0f4. Every val_preds.parquet is checked against its ledger hash.
Computes per protocol:
  sigma_seed : SD (ddof=1) over seeds of per-seed validation AUROC, per model
  psi        : discordant-clip rate between A and B (hard predictions of seed-averaged scores at 0.5)
  r          : Pearson correlation of seed-averaged logit scores between A and B
Pooled values: sigma_seed = sqrt(mean of variances) over protocols and both models; psi, r = mean over protocols.
Derived (SAP §4): seeds = min(30, ceil((sigma/0.005)^2)); paired-accuracy MDE on RWF n=400 = 2.80*sqrt(psi/400);
paired AUROC MDE = 2.80*SE_diff with SE_diff = sqrt(2*SE^2*(1-r)), SE = Hanley-McNeil at the pooled pilot AUROC of
B with n1 = n0 = 200; non-inferiority power at margin 0.05 (one-sided alpha 0.025) for true difference 0 and -0.02.
Writes results/pilot/pilot_stats.json + ledger entry.
"""

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from vio.eval.metrics import auroc  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

PROTOCOLS = ["rwf"] + [f"rlvs:r0f{f}" for f in range(5)]
MODELS = {"A_L2": ("PersonGraphNet", "L2"), "B_CIGN2D": ("CIGN2D", "L4")}


def find_run(model: str, rung: str, protocol: str):
    best = None
    for e in ledger.read_entries(ROOT / "ledger/ledger.jsonl"):
        c = e.get("config") or {}
        if (e.get("kind") == "train_pg" and e.get("status") == "ok" and c.get("model") == model
                and c.get("rung") == rung and c.get("protocol") == protocol and len(c.get("seeds", [])) == 20):
            best = e
    return best


def hanley_mcneil(a: float, n1: int, n0: int) -> float:
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return math.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))


def main():
    per, used = {}, {}
    for p in PROTOCOLS:
        preds = {}
        for k, (model, rung) in MODELS.items():
            e = find_run(model, rung, p)
            if e is None:
                raise SystemExit(f"missing pilot run {k} {p}")
            f = ROOT / "runs" / e["job_id"] / "val_preds.parquet"
            if sha256_file(f) != e["outputs"]["val_preds.parquet"]:
                raise SystemExit(f"hash mismatch {f}")
            used[f"{k}:{p}"] = {"job_id": e["job_id"], "val_preds_sha256": e["outputs"]["val_preds.parquet"]}
            preds[k] = pd.read_parquet(f)
        row = {}
        avg = {}
        for k, d in preds.items():
            per_seed = d.groupby("seed").apply(lambda g: auroc(g.label.to_numpy(), g.prob.to_numpy()),
                                               include_groups=False)
            row[f"{k}_auroc_mean"] = float(per_seed.mean())
            row[f"{k}_sigma_seed"] = float(per_seed.std(ddof=1))
            avg[k] = d.groupby("clip_id").agg(prob=("prob", "mean"), label=("label", "first"))
        a, b = avg["A_L2"], avg["B_CIGN2D"].loc[avg["A_L2"].index]
        ca = (a.prob >= 0.5).astype(int) == a.label
        cb = (b.prob >= 0.5).astype(int) == b.label
        row["psi"] = float((ca != cb).mean())
        lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))  # noqa: E731
        row["r"] = float(np.corrcoef(lg(a.prob.to_numpy()), lg(b.prob.to_numpy()))[0, 1])
        row["n_val"] = int(len(a))
        per[p] = row
    df = pd.DataFrame(per).T
    sig = math.sqrt(float(np.mean(np.concatenate([df["A_L2_sigma_seed"] ** 2, df["B_CIGN2D_sigma_seed"] ** 2]))))
    psi, r = float(df.psi.mean()), float(df.r.mean())
    a_b = float(df["B_CIGN2D_auroc_mean"].mean())
    se = hanley_mcneil(a_b, 200, 200)
    se_diff = math.sqrt(2 * se * se * (1 - r))
    z = norm.ppf(0.975)
    pooled = {"sigma_seed": sig, "psi": psi, "r": r, "pilot_auroc_B": a_b,
              "seeds_per_gnn": int(min(30, math.ceil((sig / 0.005) ** 2))),
              "mde_paired_accuracy_rwf400": 2.80 * math.sqrt(psi / 400), "se_auroc_hanley_mcneil": se,
              "se_diff_auroc": se_diff, "mde_paired_auroc_rwf400": 2.80 * se_diff,
              "ni_power_margin0.05_true0": float(norm.cdf((0.05 - 0.0) / se_diff - z)),
              "ni_power_margin0.05_true-0.02": float(norm.cdf((0.05 - 0.02) / se_diff - z))}
    out = ROOT / "results/pilot"
    out.mkdir(parents=True, exist_ok=True)
    res = {"per_protocol": per, "pooled": pooled, "runs_used": used}
    (out / "pilot_stats.json").write_text(json.dumps(res, indent=1))
    t = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"pilot-stats-{t}", "kind": "pilot_stats", "status": "ok", "start": t, "end": t,
        "inputs": used, "outputs": {"results/pilot/pilot_stats.json": sha256_file(out / "pilot_stats.json")},
        "result": pooled})
    print(df.round(4).to_string())
    print(json.dumps(pooled, indent=1))


if __name__ == "__main__":
    main()
