"""SHA-256 Merkle root over sealed prediction files (SAP §2, §12; INTEGRITY rule 9).

Leaves are sorted by repo-relative path; leaf = sha256(b"leaf\\0" + path + b"\\0" + file_sha256_hex);
inner = sha256(b"node\\0" + left + right); an odd node at a level is promoted unchanged. Domain-separated so a
leaf can never be confused with an inner node.
"""
from __future__ import annotations

import hashlib


def leaf(path: str, file_sha256: str) -> bytes:
    return hashlib.sha256(b"leaf\0" + path.encode() + b"\0" + file_sha256.encode()).digest()


def root(items: dict[str, str]) -> str:
    """items: {relative path: file sha256 hex} -> Merkle root hex."""
    if not items:
        raise ValueError("no leaves")
    level = [leaf(p, items[p]) for p in sorted(items)]
    while len(level) > 1:
        nxt = [hashlib.sha256(b"node\0" + level[i] + level[i + 1]).digest() for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return level[0].hex()
