"""Move Colab-produced sealed test predictions into sealed/ (Colab ships runs/ only).
For every live ok predict_sealed ledger entry whose sealed output is missing locally, take runs/<run_id>/test_preds.parquet
(transport copy) or runs/colab/<session>/<job>/sealed/preds/<run_id>/test_preds.parquet, check its sha256 equals the ledger hash, and write it to the sealed path (never overwrites)."""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.integrity.rundirs import find_run_dir  # noqa: E402

n = 0
for e in ledger.live_entries(ROOT / "ledger/ledger.jsonl"):
    if e.get("kind") != "predict_sealed" or e.get("status") != "ok":
        continue
    for rel, h in e["outputs"].items():
        if not rel.startswith("sealed/") or (ROOT / rel).exists():
            continue
        cands = sorted(ROOT.glob(f"runs/colab/*/*/{rel}"))  # shipped by the Colab worker (job/sealed/preds/<rid>/...)
        try:
            cands.append(find_run_dir(ROOT, e["source_run"]) / "test_preds.parquet")  # transport copy (vlm_zeroshot)
        except Exception:
            pass
        cands = [c for c in cands if c.exists()]
        if not cands:
            print("missing (not fetched yet):", rel)
            continue
        src = cands[0]
        if sha256_file(src) != h:
            raise SystemExit(f"hash mismatch for {src}")
        (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, ROOT / rel)
        n += 1
        print("imported", rel)
print(f"{n} imported")
