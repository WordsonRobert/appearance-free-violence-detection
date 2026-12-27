"""Content hashing helpers (SHA-256 everywhere)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

CHUNK = 1 << 20


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, ASCII-safe, no NaN."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj).encode("ascii"))


def config_hash(git_commit: str, resolved_config: dict, input_hashes: dict[str, str], env_lock_hash: str) -> str:
    """config_hash = sha256(git_commit || resolved config || input cache hashes || env lock hash)."""
    return sha256_json(
        {
            "git_commit": git_commit,
            "config": resolved_config,
            "inputs": dict(sorted(input_hashes.items())),
            "env": env_lock_hash,
        }
    )
