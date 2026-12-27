"""Content-addressed, immutable caches: caches/<stage>/<key>/ with meta.json + files.

key = sha256_json(meta_key) where meta_key holds extractor name/version, weights SHA-256,
config, input manifest hash and env hash. A cache dir is written to <key>.tmp-<pid> and
atomically renamed when complete; an existing complete dir is never modified. meta.json
also records the SHA-256 of every file so consumers (laptop or Colab) can verify it.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .hashing import sha256_file, sha256_json

REQUIRED_KEYS = ("stage", "extractor", "version", "weights_sha256", "config", "input_hash", "env_hash")


class CacheError(RuntimeError):
    pass


def cache_key(meta_key: dict) -> str:
    missing = [k for k in REQUIRED_KEYS if k not in meta_key]
    if missing:
        raise CacheError(f"meta_key missing {missing}")
    return sha256_json(meta_key)


def cache_dir(root: str | Path, meta_key: dict) -> Path:
    return Path(root) / meta_key["stage"] / cache_key(meta_key)


def is_complete(d: Path) -> bool:
    return (d / "meta.json").exists()


class CacheWriter:
    """with CacheWriter(root, meta_key) as w: write files under w.path; commit on exit."""

    def __init__(self, root: str | Path, meta_key: dict):
        self.final = cache_dir(root, meta_key)
        self.meta_key = meta_key
        if is_complete(self.final):
            raise CacheError(f"cache already exists (immutable): {self.final}")
        self.path = self.final.with_name(self.final.name + f".tmp-{os.getpid()}")

    def __enter__(self):
        if self.path.exists():
            shutil.rmtree(self.path)
        self.path.mkdir(parents=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            return False  # leave tmp dir for inspection; never promoted
        files = {
            str(p.relative_to(self.path)): sha256_file(p)
            for p in sorted(self.path.rglob("*"))
            if p.is_file()
        }
        meta = {
            **self.meta_key,
            "key": self.final.name,
            "files": files,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (self.path / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
        os.replace(self.path, self.final)
        return False


def verify(d: str | Path) -> dict:
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text())
    key_fields = {k: meta[k] for k in meta if k not in ("key", "files", "created_at")}
    if sha256_json(key_fields) != meta["key"] or d.name != meta["key"]:
        raise CacheError(f"{d}: key mismatch")
    for rel, h in meta["files"].items():
        if sha256_file(d / rel) != h:
            raise CacheError(f"{d}/{rel}: sha256 mismatch")
    return meta
