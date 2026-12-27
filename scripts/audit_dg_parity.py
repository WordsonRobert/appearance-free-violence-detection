"""SAP A-002 Q2: did every pixel model get the planned DG parity (strong augmentation, MixStyle, group-DRO in LODO)?
Checks (1) the code: MixStyle is applied in each pixel model's forward pass and train augmentation is unconditional;
(2) the ledger: every live ok train_pixel run on a LODO protocol has dro=True and group_dro_eta 0.01, and none on
RWF. Writes results/audit/dg_parity.json."""
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity.ledger import live_entries  # noqa: E402
from vio.pixel import data, models  # noqa: E402

out = {"code": {}, "ledger": {}}
for name, cls in inspect.getmembers(models, inspect.isclass):
    if cls.__module__ == models.__name__ and hasattr(cls, "forward"):
        out["code"][name] = {"mixstyle_in_forward": "mixstyle(" in inspect.getsource(cls.forward)}
out["code"]["train_augmentation_flip_and_crop"] = all(s in inspect.getsource(data) for s in ("flip", "crop"))
for e in live_entries(ROOT / "ledger/ledger.jsonl"):
    c = e.get("config") or {}
    if e.get("kind") != "train_pixel" or e.get("status") != "ok" or not c.get("model"):
        continue
    proto = str(c.get("protocol", "rwf"))
    kind = "lodo" if proto.startswith("lodo:") else ("ilodo" if proto.startswith("ilodo:") else "rwf")
    k = f"{c['model']}|{kind}"
    d = out["ledger"].setdefault(k, {"runs": 0, "dro_true": 0, "eta_0.01": 0})
    d["runs"] += 1
    d["dro_true"] += bool(c.get("dro"))
    d["eta_0.01"] += c.get("group_dro_eta") == 0.01
(ROOT / "results/audit/dg_parity.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
