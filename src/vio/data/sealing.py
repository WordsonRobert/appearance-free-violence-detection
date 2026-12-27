"""Seal test labels. The only module (besides unblind.py) allowed to touch sealed/.

seal_manifest(full_df, ds) writes:
  manifests/<ds>_manifest.csv   committed; for sealed rows label=-1 and relpath="SEALED"
  sealed/<ds>_pathmap.csv       clip_id -> relpath for sealed rows (extraction only; no labels)
  sealed/<ds>_labels.parquet.age   clip_id,label for sealed rows, age-encrypted (x25519)
The age identity lives OUTSIDE the repo (~/.config/gatv/age.key, mode 600). Only the
public recipient is stored in the repo (configs/age_recipient.txt).

Training/eval code gets labels only via `open_labels()`, which raises on any sealed id.
Guarantee is procedural (RWF labels are public on the internet); see SAP §sealing.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import pandas as pd

from ..integrity.hashing import sha256_bytes

SEALED_LABEL = -1
SEALED_PATH = "SEALED"
KEY_PATH = Path(os.environ.get("GATV_AGE_KEY", Path.home() / ".config/gatv/age.key"))


class SealError(RuntimeError):
    pass


def _ensure_identity(recipient_file: Path):
    import pyrage

    if KEY_PATH.exists():
        ident = pyrage.x25519.Identity.from_str(KEY_PATH.read_text().strip())
    else:
        KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
        ident = pyrage.x25519.Identity.generate()
        fd = os.open(KEY_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(str(ident) + "\n")
    rec = str(ident.to_public())
    recipient_file.parent.mkdir(parents=True, exist_ok=True)
    if recipient_file.exists() and recipient_file.read_text().strip() != rec:
        raise SealError("age key does not match committed recipient")
    recipient_file.write_text(rec + "\n")
    return rec


def seal_manifest(full: pd.DataFrame, ds: str, sealed_mask: pd.Series, repo: str | Path = ".") -> dict:
    import pyrage

    repo = Path(repo)
    rec = _ensure_identity(repo / "configs/age_recipient.txt")
    full = full.copy()
    sealed = full[sealed_mask.values]
    pub = full.copy()
    pub.loc[sealed_mask.values, "label"] = SEALED_LABEL
    pub.loc[sealed_mask.values, "relpath"] = SEALED_PATH
    (repo / "manifests").mkdir(exist_ok=True)
    (repo / "sealed").mkdir(exist_ok=True)
    pub.to_csv(repo / f"manifests/{ds}_manifest.csv", index=False)
    sealed[["clip_id", "relpath"]].to_csv(repo / f"sealed/{ds}_pathmap.csv", index=False)
    buf = io.BytesIO()
    sealed[["clip_id", "label"]].reset_index(drop=True).to_parquet(buf, index=False)
    enc = pyrage.encrypt(buf.getvalue(), [pyrage.x25519.Recipient.from_str(rec)])
    (repo / f"sealed/{ds}_labels.parquet.age").write_bytes(enc)
    return {"n_sealed": int(len(sealed)), "n_open": int(len(full) - len(sealed)),
            "sealed_labels_sha256": sha256_bytes(enc)}


def read_manifest(ds: str, repo: str | Path = ".") -> pd.DataFrame:
    return pd.read_csv(Path(repo) / f"manifests/{ds}_manifest.csv")


def open_labels(clip_ids, ds: str, repo: str | Path = ".") -> pd.Series:
    """Labels for non-sealed clips only. Raises SealError if any requested clip is sealed."""
    m = read_manifest(ds, repo).set_index("clip_id")
    lab = m.loc[list(clip_ids), "label"]
    if (lab == SEALED_LABEL).any():
        raise SealError(f"{int((lab == SEALED_LABEL).sum())} requested clips are sealed")
    return lab.astype(int)


def resolve_path(clip_id: str, ds: str, repo: str | Path = ".") -> str:
    """Extraction-only: clip_id -> relpath (reads the sealed pathmap for sealed clips)."""
    m = read_manifest(ds, repo).set_index("clip_id")
    rel = m.at[clip_id, "relpath"]
    if rel != SEALED_PATH:
        return rel
    pm = pd.read_csv(Path(repo) / f"sealed/{ds}_pathmap.csv").set_index("clip_id")
    return pm.at[clip_id, "relpath"]


def write_sealed_preds(run_id: str, df: pd.DataFrame, root: Path) -> tuple[Path, str]:
    """Write test-set predictions of a finished run to sealed/preds/<run_id>/test_preds.parquet (SAP §2).
    Refuses label columns and refuses to overwrite (predictions are written once). Returns (path, sha256)."""
    if any(c.lower() in ("label", "y", "target") for c in df.columns):
        raise SealError("sealed predictions must not contain labels")
    out = Path(root) / "sealed" / "preds" / run_id / "test_preds.parquet"
    if out.exists():
        raise SealError(f"sealed predictions already exist: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    data = buf.getvalue()
    out.write_bytes(data)
    return out, sha256_bytes(data)
