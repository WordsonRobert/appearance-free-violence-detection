"""Post hoc (after unblinding; Family 4, exploratory) — SAP §8 calibration, figure F7 and T2 calibration columns.

python scripts/post_calibration.py   -> results/post/calibration/calibration.json + ledger entry (kind post_calibration)

For every selected cell on RWF and the 4 LODO protocols: seed-averaged validation scores (the cell's own validation
data = source validation for LODO) -> temperature T fitted on validation logits only (vio.stats.calibration); test
scores (sealed predictions, seed-averaged) before/after temperature scaling: ECE (15-bin equal mass) and Brier; the
in-domain -> OOD calibration gap = test ECE - validation ECE (raw scores); reliability-diagram data (15 equal-mass
bins: mean predicted probability, observed violent fraction, n) for the flagship and the pixel models.
Labels: RWF test via the age key (as scripts/unblind.py), other clips via open labels.
"""
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from post_common import CorrectData  # noqa: E402  (D-054: tcfg-filtered sealed scores)
from vio.eval.assemble import cells, val_preds  # noqa: E402
from vio.eval.metrics import brier, ece_equal_mass  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.stats.calibration import apply_temperature, fit_temperature  # noqa: E402

PROTOS = ["rwf", "lodo:rwf2000", "lodo:rlvs", "lodo:hockey", "lodo:scvd"]
RELIABILITY = ("cign3d", "videomae_b", "x3d_s", "mnv2_bilstm")
EPS = 1e-6


def _unblind():
    spec = importlib.util.spec_from_file_location("unblind", ROOT / "scripts/unblind.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def reliability(y, p, n_bins=15):
    order = np.argsort(p, kind="mergesort")
    return [{"mean_pred": float(p[i].mean()), "frac_pos": float(y[i].mean()), "n": int(len(i))}
            for i in np.array_split(order, min(n_bins, len(p))) if len(i)]


def main():
    if not (ROOT / "UNBLINDED.lock").exists():
        raise SystemExit("post hoc analysis: runs only after unblinding")
    D = CorrectData(False)
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows, rel = [], {}
    for c in cells():
        if c.selected is None or not c.members or c.protocol not in PROTOS:
            continue
        v = val_preds(c).groupby("clip_id").agg(prob=("prob", "mean"), label=("label", "first"))
        T = fit_temperature(logit(v.prob.to_numpy()), v.label.to_numpy())
        S = D.scores(c)
        ids = list(S.columns)
        y = D.labels(ids)
        p = S.mean(axis=0).to_numpy()
        pc = apply_temperature(logit(p), T)
        r = {"family": c.family, "protocol": c.protocol, "tcfg": c.selected, "temperature": T, "n_test": len(ids),
             "val_ece15": ece_equal_mass(v.label.to_numpy(), v.prob.to_numpy()),
             "val_brier": brier(v.label.to_numpy(), v.prob.to_numpy()),
             "test_ece15_raw": ece_equal_mass(y, p), "test_brier_raw": brier(y, p),
             "test_ece15_ts": ece_equal_mass(y, pc), "test_brier_ts": brier(y, pc)}
        r["id_to_ood_ece_gap_raw"] = r["test_ece15_raw"] - r["val_ece15"]
        rows.append(r)
        if c.family in RELIABILITY:
            rel[f"{c.family}|{c.protocol}"] = {"raw": reliability(y, p), "temperature_scaled": reliability(y, pc)}
    out_dir = ROOT / "results/post/calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / "calibration.json"
    f.write_text(json.dumps({"note": "post hoc (after unblinding), Family 4 exploratory", "cells": rows,
                             "reliability": rel}, indent=1))
    pd.DataFrame(rows).to_csv(out_dir / "calibration_table.csv", index=False)
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"post-calibration-{t0[:10]}", "kind": "post_calibration", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": {"protocols": PROTOS},
        "outputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(out_dir.iterdir())},
        "result": {"n_cells": len(rows)}})
    df = pd.DataFrame(rows)
    print(df[df.family.isin(RELIABILITY)][["family", "protocol", "temperature", "val_ece15", "test_ece15_raw",
                                            "test_ece15_ts", "test_brier_raw", "test_brier_ts"]].round(4).to_string())


if __name__ == "__main__":
    main()
