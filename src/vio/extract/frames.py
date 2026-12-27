"""Deterministic frame sampling and decoding (perception input only; never seen by classifiers)."""

from __future__ import annotations

import numpy as np


def sample_indices(n_frames: int, max_frames: int) -> np.ndarray:
    """All frames if n_frames <= max_frames, else max_frames uniformly spaced indices spanning
    the whole clip (first and last frame included)."""
    if n_frames <= 0:
        return np.zeros(0, dtype=np.int64)
    if n_frames <= max_frames:
        return np.arange(n_frames, dtype=np.int64)
    return np.unique(np.round(np.linspace(0, n_frames - 1, max_frames)).astype(np.int64))


def read_frames(path: str, indices: np.ndarray):
    """Sequential decode (no seeking: AVI seeking is unreliable, bug B4). Returns BGR frames for
    the requested indices, the native fps, and the decoded frame count."""
    import cv2

    want = set(int(i) for i in indices)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames, got, i = [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i in want:
            ok, fr = cap.retrieve()
            if ok:
                frames.append(fr)
                got.append(i)
        i += 1
    cap.release()
    return frames, np.array(got, dtype=np.int64), fps, i
