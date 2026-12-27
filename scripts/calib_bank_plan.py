"""Phase 1.5: negative calibration bank plan (SAP §9) — counts by code, no labels of sealed clips.

python scripts/calib_bank_plan.py

Bank for LODO target t = non-overlapping 5-s windows (at least one per clip) of the open-label non-violent clips of
the three source datasets (RWF: train+val only; others: all decodable). Writes results/calib_bank/plan.json with
per-dataset and per-target window counts and whether the SAP minimum (3,000) is met. Ledgered (kind calib_bank_plan).
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.data.protocols import DATASETS  # noqa: E402
from vio.data.sealing import read_manifest  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

MIN_BANK = 3000
WIN_S = 5.0


def main():
    per = {}
    for ds in DATASETS:
        m = read_manifest(ds, ROOT)
        m = m[m.decode_ok]
        if ds == "rwf2000":
            m = m[m.split.isin(["train", "val"])]
        neg = m[m.label == 0]
        w = (neg.duration_s // WIN_S).clip(lower=1)
        per[ds] = {"clips": int(len(neg)), "windows": int(w.sum()),
                   "median_duration_s": round(float(neg.duration_s.median()), 2)}
    targets = {}
    for t in DATASETS:
        n = sum(per[d]["windows"] for d in DATASETS if d != t)
        targets[t] = {"windows": n, "meets_sap_minimum": n >= MIN_BANK, "shortfall": max(0, MIN_BANK - n)}
    out = {"window_s": WIN_S, "sap_minimum": MIN_BANK, "per_dataset": per, "per_lodo_target": targets}
    p = ROOT / "results/calib_bank/plan.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": f"calib-bank-plan-{t0}", "kind": "calib_bank_plan",
                                                 "status": "ok", "start": t0, "end": t0,
                                                 "outputs": {"results/calib_bank/plan.json": sha256_file(p)},
                                                 "result": out})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
