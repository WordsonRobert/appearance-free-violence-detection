"""Clip manifests: one row per clip, built by code from the files on disk.

Columns: clip_id, dataset, relpath, sha256, label, official_split, source_group,
duration_s, fps, width, height, n_frames, decode_ok.
`dedup_group` and `split` are added later by vio.data.dedup / vio.data.splits.

Label 1 = violent. Each dataset has a parser mapping a relative path -> (label,
official_split, source_group) or None (= not a clip; ignored and counted).
"""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import pandas as pd

from ..integrity.hashing import sha256_bytes, sha256_file

VIDEO_EXT = {".avi", ".mp4", ".mkv", ".mov", ".mpg", ".mpeg", ".webm", ".m4v"}
Parsed = tuple[int, str, str] | None


def _rwf_source(stem: str) -> str:
    # RWF clips are cut from YouTube videos: "<youtube_id>_<k>"; same id = same source.
    m = re.match(r"^(.*)_(\d+)$", stem)
    return m.group(1) if m else stem


def parse_rwf2000(rel: Path) -> Parsed:
    """RWF-2000 layout: {train,val}/{Fight,NonFight}/<id>_<k>.avi; `val` is the official test."""
    parts = rel.parts
    if len(parts) < 3 or rel.suffix.lower() not in VIDEO_EXT:
        return None
    split_dir, cls = parts[-3], parts[-2]
    split = {"train": "train", "val": "test"}.get(split_dir.lower())
    label = {"fight": 1, "nonfight": 0}.get(cls.lower())
    if split is None or label is None:
        return None
    return label, split, "rwf:" + _rwf_source(rel.stem)


def parse_scvd(rel: Path) -> Parsed:
    """SCVD primary version (D-009): SCVD/SCVD_converted/{Train,Test}/{Normal,Violence,Weaponized}/*.avi.
    Weaponized and Violence -> 1, Normal -> 0. The sec_split version is ignored here."""
    parts = rel.parts
    if rel.suffix.lower() not in VIDEO_EXT or "SCVD_converted" not in parts:
        return None
    i = parts.index("SCVD_converted")
    if len(parts) != i + 4:
        return None
    split = {"train": "train", "test": "test"}.get(parts[i + 1].lower())
    label = {"normal": 0, "violence": 1, "weaponized": 1}.get(parts[i + 2].lower())
    if split is None or label is None:
        return None
    return label, split, "scvd:" + rel.stem


def parse_rlvs(rel: Path) -> Parsed:
    """RLVS: .../{Violence,NonViolence}/<name>.mp4 (no official split, no source ids in names:
    groups come from the dedup audit). Only the canonical 'Real Life Violence Dataset' tree is
    used if the archive contains duplicate copies of the folders."""
    parts = rel.parts
    if rel.suffix.lower() not in VIDEO_EXT or len(parts) < 2:
        return None
    if len(parts) != 3 or parts[0].lower() != "real life violence dataset":
        return None  # only the canonical top-level tree; the archive's nested copy is byte-identical (CRC check)
    label = {"violence": 1, "nonviolence": 0}.get(parts[-2].lower())
    if label is None:
        return None
    return label, "none", "rlvs:" + rel.stem


def parse_hockey(rel: Path) -> Parsed:
    """Hockey Fight (Bermejo Nievas et al. 2011): data/fi<N>_xvid.avi = fight (1), data/no<N>_xvid.avi = no fight (0).
    No official split and no source ids (groups come from the dedup audit)."""
    if rel.suffix.lower() not in VIDEO_EXT:
        return None
    name = rel.name.lower()
    if name.startswith("fi"):
        return 1, "none", "hockey:" + rel.stem
    if name.startswith("no"):
        return 0, "none", "hockey:" + rel.stem
    return None


PARSERS: dict[str, Callable[[Path], Parsed]] = {"rwf2000": parse_rwf2000, "scvd": parse_scvd, "rlvs": parse_rlvs,
                                                 "hockey": parse_hockey}


def opaque_clip_id(dataset: str, rel: str | Path) -> str:
    """Label-free clip id: dataset + 16 hex of sha256(relpath). RWF paths encode the label
    (val/Fight/...), so ids must not; only extraction code maps id -> relpath."""
    return f"{dataset}:{sha256_bytes(Path(rel).as_posix().encode())[:16]}"


def probe_video(path: str) -> dict:
    """Decode every frame with OpenCV; n_frames is the decoded count (container counts lie)."""
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"decode_ok": False, "n_frames": 0, "fps": float("nan"), "width": 0, "height": 0}
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return {"decode_ok": n > 0, "n_frames": n, "fps": fps, "width": w, "height": h}


_PROBE_CACHE: dict = {}


def _init_probe_cache(cache: dict) -> None:
    global _PROBE_CACHE
    _PROBE_CACHE = cache


def _row(args) -> dict:
    root, rel, dataset, parsed = args
    p = str(Path(root) / rel)
    label, split, group = parsed
    sha = sha256_file(p)
    info = dict(_PROBE_CACHE[sha]) if sha in _PROBE_CACHE else probe_video(p)
    dur = info["n_frames"] / info["fps"] if info["fps"] and info["fps"] > 0 else float("nan")
    return {
        "clip_id": opaque_clip_id(dataset, rel),
        "dataset": dataset,
        "relpath": Path(rel).as_posix(),
        "sha256": sha,
        "label": label,
        "official_split": split,
        "source_group": group,
        "duration_s": dur,
        **info,
    }


def build_manifest(root: str | Path, dataset: str, workers: int = 8,
                   probe_cache: str | Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """probe_cache: parquet {sha256 -> probe fields}; content-keyed (no paths), reused across rebuilds."""
    root = Path(root)
    cache = {}
    if probe_cache and Path(probe_cache).exists():
        pc = pd.read_parquet(probe_cache)
        cache = {r["sha256"]: {k: r[k] for k in pc.columns if k != "sha256"} for r in pc.to_dict("records")}
    parse = PARSERS[dataset]
    jobs, ignored = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        parsed = parse(rel)
        if parsed is None:
            ignored.append(rel.as_posix())
        else:
            jobs.append((str(root), rel.as_posix(), dataset, parsed))
    with ProcessPoolExecutor(workers, initializer=_init_probe_cache, initargs=(cache,)) as ex:
        rows = list(ex.map(_row, jobs, chunksize=8))
    df = pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)
    if probe_cache:
        probe_cols = ["sha256"] + [c for c in df.columns if c not in
                                   ("clip_id", "dataset", "relpath", "sha256", "label", "official_split",
                                    "source_group", "duration_s")]
        Path(probe_cache).parent.mkdir(parents=True, exist_ok=True)
        df[probe_cols].drop_duplicates("sha256").to_parquet(probe_cache, index=False)
    if df["clip_id"].duplicated().any():
        raise ValueError("duplicate clip_id")
    return df, ignored
