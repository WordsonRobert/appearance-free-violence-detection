"""Distribution of the validation-reproduction differences recorded by every ok predict_sealed ledger entry, per family
(by code from the ledger; writes results/audit/predict_repro_by_family.json)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity.ledger import read_entries  # noqa: E402


def fam(e):
    c = e.get("config") or {}
    m = c.get("model", "?")
    return f"{m}-{c['rung']}" if "rung" in c else (f"{m}-{c['variant']}" if "variant" in c else m)


rows = {}
for e in read_entries(ROOT / "ledger/ledger.jsonl"):
    if e.get("kind") == "predict_sealed" and e.get("status") == "ok":
        r = e["result"]
        if "val_reproduction_max_abs_diff" not in r:
            print("no reproduction check recorded:", e["job_id"])
            continue
        rows.setdefault(fam(e), []).append((r["val_reproduction_max_abs_diff"], r.get("val_reproduction_mean_abs_diff")))
out = {}
for f, v in sorted(rows.items()):
    mx = np.array([a for a, _ in v])
    mn = np.array([b for _, b in v if b is not None])
    out[f] = {"n_runs": len(v), "max_diff": {"median": float(np.median(mx)), "max": float(mx.max())},
              "mean_diff": ({"median": float(np.median(mn)), "max": float(mn.max())} if len(mn) else "not recorded")}
    print(f.ljust(26), len(v), "max-diff median/max", f"{np.median(mx):.2e}/{mx.max():.2e}",
          "mean-diff median/max", f"{np.median(mn):.2e}/{mn.max():.2e}" if len(mn) else "n/a")
(ROOT / "results/audit/predict_repro_by_family.json").write_text(json.dumps(out, indent=1))
