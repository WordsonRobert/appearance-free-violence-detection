"""Build dense L0 graph tensors from a detection cache.

Output per variant: x [C, T, N, 10] float32, adj [C, T, N, N] bool, mask [C, T, N] bool,
has_person [C, T] bool, clip_ids [C]. N = max nodes per frame (cap N_MAX, top-confidence kept;
truncation counts are reported). Frames: chosen among the cached sampled frames.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..extract.frames import sample_indices
from .l0 import frame_graph_as_submitted, frame_graph_fixed

N_MAX = 32


def pick_frames_as_submitted(n_decoded: int, sampled: list[int], t: int = 5) -> list[int]:
    """Old code: indices int(i * total / 5); mapped to the nearest cached sampled frame."""
    want = [int(i * n_decoded / t) for i in range(t)]
    s = np.asarray(sampled)
    return [int(s[np.abs(s - w).argmin()]) for w in want]


def pick_frames_uniform(sampled: list[int], t: int) -> list[int]:
    """t frames uniformly over the cached ones; a clip with fewer than t cached frames is padded by nearest-frame
    repetition on a uniform grid (same rule as the pixel sampler), so every clip has exactly t graphs."""
    s = np.asarray(sampled)
    if 0 < len(s) < t:
        return [int(s[i]) for i in np.floor((np.arange(t) + 0.5) * len(s) / t).astype(int)]
    return [int(s[i]) for i in sample_indices(len(s), t)]


def build_clip(det: pd.DataFrame, info: dict, variant: str, t: int, conf: float):
    W, H = info["width"], info["height"]
    if variant == "as_submitted":
        frames = pick_frames_as_submitted(info["n_decoded"], info["frame_idx"], 5)
    else:
        frames = pick_frames_uniform(info["frame_idx"], t)
    d = det[det.conf >= conf]
    # clip-level median person height (fixed variant edge unit)
    ph = (d[d.cls == 0].y2 - d[d.cls == 0].y1).to_numpy()
    med_h = float(np.median(ph)) if len(ph) else None
    xs, adjs, masks, hp, trunc = [], [], [], [], 0
    by_f = {f: g for f, g in d.groupby("frame_idx")}
    for f in frames:
        g = by_f.get(f, d.iloc[0:0]).sort_values("conf", ascending=False, kind="mergesort")
        if len(g) > N_MAX:
            trunc += 1
            g = g.head(N_MAX)
        cls = g.cls.to_numpy()
        box = g[["x1", "y1", "x2", "y2"]].to_numpy()
        if variant == "as_submitted":
            x, ei, has_p = frame_graph_as_submitted(cls, box)
        else:
            x, ei, has_p = frame_graph_fixed(cls, box, (W, H), person_height=med_h)
        n = len(x)
        X = np.zeros((N_MAX, 10), np.float32)
        X[:n] = x
        A = np.zeros((N_MAX, N_MAX), bool)
        A[ei[1], ei[0]] = True  # receiver i, sender j
        Mk = np.zeros(N_MAX, bool)
        Mk[:n] = True
        xs.append(X)
        adjs.append(A)
        masks.append(Mk)
        hp.append(has_p)
    return np.stack(xs), np.stack(adjs), np.stack(masks), np.array(hp), trunc


def build_dataset(det_dir: str | Path, clip_ids: list[str], variant: str, t: int, conf: float) -> dict:
    det_dir = Path(det_dir)
    X, A, M, HP, trunc = [], [], [], [], 0
    for cid in clip_ids:
        stem = cid.replace(":", "__")
        det = pd.read_parquet(det_dir / f"{stem}.parquet")
        info = json.loads((det_dir / f"{stem}.json").read_text())
        x, a, m, hp, tr = build_clip(det, info, variant, t, conf)
        X.append(x)
        A.append(a)
        M.append(m)
        HP.append(hp)
        trunc += tr
    return {"x": np.stack(X), "adj": np.stack(A), "mask": np.stack(M), "has_person": np.stack(HP),
            "clip_ids": np.array(clip_ids), "truncated_frames": trunc,
            "variant": variant, "t": 5 if variant == "as_submitted" else t, "conf": conf, "n_max": N_MAX}
