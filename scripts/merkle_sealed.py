"""Merkle root of all sealed test predictions (SAP §12). Reads no labels.

python scripts/merkle_sealed.py --check        : verify every sealed/preds/*/test_preds.parquet against its live
                                                 predict_sealed ledger hash; print counts and the root (no writes)
python scripts/merkle_sealed.py --commit       : same, then write results/sealed/merkle.json and a ledger entry
                                                 (kind merkle_root). Run once, when every prediction exists, then
                                                 commit + push (the commit timestamps the root before unblinding).
Superseded runs' files stay in sealed/ but are not leaves (they are listed separately in merkle.json).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.integrity.merkle import root  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--commit", action="store_true")
    a = ap.parse_args()
    L = ROOT / "ledger/ledger.jsonl"
    live = {e["source_run"]: e for e in ledger.live_entries(L)
            if e.get("kind") == "predict_sealed" and e.get("status") == "ok"}
    live_runs = {e["job_id"] for e in ledger.live_entries(L)}
    items, problems, superseded = {}, [], []
    for f in sorted((ROOT / "sealed/preds").glob("*/test_preds.parquet")):
        rid, rel = f.parent.name, str(f.relative_to(ROOT))
        h = sha256_file(f)
        if rid not in live_runs:
            superseded.append({"path": rel, "sha256": h})
            continue
        e = live.get(rid)
        if e is None or e["outputs"].get(rel) != h:
            problems.append(rel)
            continue
        items[rel] = h
    missing = [r for r, e in live.items() if not any(p.startswith(f"sealed/preds/{r}/") for p in items)]
    rt = root(items) if items else None
    out = {"n_leaves": len(items), "root": rt, "problems": problems, "ledger_entries_without_file": missing,
           "superseded_not_leaves": superseded}
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in out.items()}))
    if problems or missing:
        raise SystemExit(f"integrity problem: {problems[:5]} {missing[:5]}")
    if a.commit:
        d = ROOT / "results/sealed"
        d.mkdir(parents=True, exist_ok=True)
        (d / "merkle.json").write_text(json.dumps({**out, "leaves": items}, indent=1) + "\n")
        ledger.append(L, {"job_id": f"merkle-{rt[:16]}", "kind": "merkle_root", "status": "ok", "root": rt,
                          "n_leaves": len(items), "outputs": {"results/sealed/merkle.json": sha256_file(d / "merkle.json")}})


if __name__ == "__main__":
    main()
