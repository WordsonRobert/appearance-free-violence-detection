"""Validation-only preview of gate G4's quantity (no test data): seed-averaged validation AUROC on RWF of the
selected CIGN-3D configuration vs each pixel model's selected configuration. Writes results/audit/g4_val_preview.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.eval.assemble import cells, val_preds  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402

out = {}
for c in cells(families=["cign3d", "mnv2_bilstm", "x3d_s", "videomae_b"]):
    if c.protocol != "rwf" or c.selected is None:
        continue
    a = val_preds(c).groupby("clip_id").agg(prob=("prob", "mean"), label=("label", "first"))
    out[c.family] = {"selected": c.selected, "seeds": c.seeds, "val_auroc_seed_avg": round(auroc(a.label, a.prob), 4)}
best = max((k for k in out if k != "cign3d"), key=lambda k: out[k]["val_auroc_seed_avg"])
out["cign3d_minus_best_pixel"] = round(out["cign3d"]["val_auroc_seed_avg"] - out[best]["val_auroc_seed_avg"], 4)
out["best_pixel"] = best
(ROOT / "results/audit/g4_val_preview.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
