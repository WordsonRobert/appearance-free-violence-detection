"""Verify the hash chain of a ledger file; print the head hash."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vio.integrity.ledger import verify  # noqa: E402

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "ledger/ledger.jsonl"
    n = sum(1 for _ in open(path)) if Path(path).exists() else 0
    print(f"ledger OK: {n} entries, head {verify(path)}")
