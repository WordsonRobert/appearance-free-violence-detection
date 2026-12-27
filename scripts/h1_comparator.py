"""SAP A-002 Q2: H1 primary comparator = the pixel model with the best mean pooled-source validation AUROC over the
4 LODO protocols (selected configuration, seed-averaged scores per protocol, equal-weighted mean over protocols).
Validation only; reads no test data. Also reports the RWF 'best pixel' for H2 (A-002 Q3). Writes
results/audit/h1_comparator.json; exits non-zero (and writes status 'incomplete') until every pixel model is
selected on every LODO protocol."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.eval.assemble import cells, val_preds  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402

PIXEL = ("mnv2_bilstm", "x3d_s", "videomae_b")
LODO = [f"lodo:{d}" for d in ("rwf2000", "rlvs", "hockey", "scvd")]
out = {"per_model": {}, "missing": []}
for c in cells(families=list(PIXEL)):
    if c.protocol not in LODO + ["rwf"]:
        continue
    if c.selected is None:
        out["missing"].append(f"{c.family} {c.protocol}")
        continue
    a = val_preds(c).groupby("clip_id").agg(prob=("prob", "mean"), label=("label", "first"))
    out["per_model"].setdefault(c.family, {})[c.protocol] = {"selected": c.selected, "seeds": c.seeds,
                                                              "val_auroc_seed_avg": round(auroc(a.label, a.prob), 4)}
for m, d in out["per_model"].items():
    if all(p in d for p in LODO):
        d["mean_lodo_val_auroc"] = round(sum(d[p]["val_auroc_seed_avg"] for p in LODO) / 4, 4)
complete = not out["missing"]
out["status"] = "complete" if complete else "incomplete"
if complete:
    out["h1_comparator"] = max(PIXEL, key=lambda m: out["per_model"][m]["mean_lodo_val_auroc"])
    out["h2_best_pixel_rwf"] = max(PIXEL, key=lambda m: out["per_model"][m]["rwf"]["val_auroc_seed_avg"])
(ROOT / "results/audit/h1_comparator.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
sys.exit(0 if complete else 3)
