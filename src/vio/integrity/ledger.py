"""Append-only, hash-chained JSONL ledger.

Each line is a JSON object. `entry_hash = sha256(canonical_json(entry without entry_hash))`,
and the entry includes `prev_hash` (the previous line's entry_hash, or GENESIS for the
first line). Any edit, deletion or reordering of a line breaks `verify`.

Colab sessions write *shards* (same format, own chain, own genesis). `merge_shard` verifies
a shard, then appends each of its entries to the main ledger, re-chained, keeping the
original shard entry hash in `shard_entry_hash` and the shard id in `shard_id`.
"""

from __future__ import annotations

import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .hashing import sha256_json

GENESIS = "0" * 64
STATUSES = ("ok", "failed", "killed", "running")
REQUIRED = ("job_id", "kind", "status")


class LedgerError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _entry_hash(entry: dict) -> str:
    return sha256_json({k: v for k, v in entry.items() if k != "entry_hash"})


def _valid_status(s: str) -> bool:
    return s in STATUSES or (s.startswith("excluded:") and len(s) > len("excluded:"))


def read_entries(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with open(p, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                raise LedgerError(f"{p}:{i}: blank line")
            out.append(json.loads(line))
    return out


def verify(path: str | Path) -> str:
    """Verify the chain; return the head hash (GENESIS for an empty ledger)."""
    prev = GENESIS
    for i, e in enumerate(read_entries(path), 1):
        if e.get("prev_hash") != prev:
            raise LedgerError(f"{path}: entry {i} prev_hash mismatch")
        if _entry_hash(e) != e.get("entry_hash"):
            raise LedgerError(f"{path}: entry {i} entry_hash mismatch (edited?)")
        prev = e["entry_hash"]
    return prev


TRAIN_KINDS = ("train_pg", "tune_pg", "train_l0", "train_pixel", "train_skel", "train_cpu_baselines", "scene_probe_fit")
# ledger index from which every ok training entry must carry the frozen split hash (amendment A-001, 2026-12-24)
SPLIT_HASH_REQUIRED_FROM = 952


def append(path: str | Path, entry: dict[str, Any]) -> dict:
    """Append one entry (fields validated), return the stored entry."""
    for k in REQUIRED:
        if k not in entry:
            raise LedgerError(f"missing field {k}")
    if not _valid_status(entry["status"]):
        raise LedgerError(f"bad status {entry['status']!r}")
    if "prev_hash" in entry or "entry_hash" in entry:
        raise LedgerError("prev_hash/entry_hash are set by the ledger")
    p = Path(path)
    # On a Colab VM the worker sets VIO_LEDGER_REDIRECT to its shard: entries meant for the main ledger go to the
    # shard instead (merged on the laptop by merge_shard; the VM's repo copy of the main ledger is never written).
    redirect = os.environ.get("VIO_LEDGER_REDIRECT")
    if redirect and p.name == "ledger.jsonl" and p.parent.name == "ledger":
        p = Path(redirect)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a+", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            head = verify(p)
            e = dict(entry)
            e.setdefault("logged_at", _now())
            if e.get("kind") in TRAIN_KINDS and "split_sha256" not in e:
                # SAP amendment A-001: every training entry records the frozen split it ran on
                from ..data.protocols import frozen_split_sha256

                e["split_sha256"] = frozen_split_sha256()
            e["prev_hash"] = head
            e["entry_hash"] = _entry_hash(e)
            f.seek(0, os.SEEK_END)
            f.write(json.dumps(e, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return e


def merge_shard(ledger_path: str | Path, shard_path: str | Path, shard_id: str) -> int:
    """Verify a shard and append its entries to the main ledger. Idempotent per shard entry."""
    verify(shard_path)
    already = {
        (e.get("shard_id"), e.get("shard_entry_hash"))
        for e in read_entries(ledger_path)
        if "shard_id" in e
    }
    n = 0
    for e in read_entries(shard_path):
        key = (shard_id, e["entry_hash"])
        if key in already:
            continue
        body = {k: v for k, v in e.items() if k not in ("prev_hash", "entry_hash")}
        body["shard_id"] = shard_id
        body["shard_entry_hash"] = e["entry_hash"]
        append(ledger_path, body)
        n += 1
    return n


def find(path: str | Path, **match: Any) -> Iterable[dict]:
    for e in read_entries(path):
        if all(e.get(k) == v for k, v in match.items()):
            yield e


def output_hash_listed(path: str | Path, sha256: str) -> bool:
    """True iff some ok entry lists this file hash among its outputs."""
    for e in read_entries(path):
        if e.get("status") == "ok" and sha256 in (e.get("outputs") or {}).values():
            return True
    return False


def live_entries(path: str | Path) -> list[dict]:
    """Ledger entries minus superseded ones: an entry is superseded by a later `kind: supersede` entry whose
    source_run equals its job_id (applies only to entries logged BEFORE that supersede entry, so a retrained run that
    reuses a queue job id stays live). Superseded entries stay in the ledger; analysis scripts use this view."""
    E = read_entries(path)
    sup_at = {}
    for i, e in enumerate(E):
        if e.get("kind") == "supersede":
            sup_at.setdefault(e.get("source_run"), i)
    return [e for i, e in enumerate(E) if not (e.get("job_id") in sup_at and i < sup_at[e["job_id"]])]
