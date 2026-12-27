"""SAP amendment A-001: frozen source-validation partitions; every training run records and matches the frozen hash."""
import json
from pathlib import Path

from vio.data.protocols import FROZEN_SPLIT_SHA256, frozen_split_sha256, protocol_eval, protocol_split
from vio.integrity.ledger import SPLIT_HASH_REQUIRED_FROM, TRAIN_KINDS, read_entries

ROOT = Path(__file__).resolve().parents[1]


def _h(ids):
    import hashlib

    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def test_frozen_files_match_hash():
    assert frozen_split_sha256() == FROZEN_SPLIT_SHA256


def test_protocols_reproduce_canonical_laptop_split():
    ref = json.loads((ROOT / "results/audit/split_hashes_laptop_skl191.json").read_text())["protocols"]
    for p, sets in ref.items():
        _, tr, va = protocol_split(p)
        got = {"train": tr, "val": va, "eval": protocol_eval(p)}
        for k in ("train", "val", "eval"):
            assert _h(got[k]) == sets[k]["sha256"], (p, k)


def test_every_training_run_records_frozen_split():
    E = read_entries(ROOT / "ledger/ledger.jsonl")
    for i, e in enumerate(E[SPLIT_HASH_REQUIRED_FROM:], start=SPLIT_HASH_REQUIRED_FROM):
        if e.get("kind") in TRAIN_KINDS and e.get("status") == "ok":
            assert e.get("split_sha256") == FROZEN_SPLIT_SHA256, (i, e["job_id"])


def test_pre_amendment_runs_audited_and_mismatches_superseded():
    E = read_entries(ROOT / "ledger/ledger.jsonl")
    audit = json.loads((ROOT / "results/audit/ledger_split_audit.json").read_text())
    by_i = {r["i"]: r for r in audit["entries"]}
    superseded = {e.get("source_run") for e in E if e.get("kind") == "supersede"}
    for i, e in enumerate(E[:SPLIT_HASH_REQUIRED_FROM]):
        if e.get("kind") in TRAIN_KINDS and e.get("status") == "ok":
            r = by_i[i]
            assert r["job_id"] == e["job_id"]
            if r["split"].startswith("pilot"):
                continue
            assert r["split"] in ("laptop", "laptop+colab") or e["job_id"] in superseded, (i, e["job_id"], r["split"])
