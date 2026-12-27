"""Dedup / leakage audit, stage 1: perceptual hashes (INTEGRITY §A.2). Pixel use here is data
hygiene only; nothing here reaches a classifier.

pHash: grayscale -> 32x32 (INTER_AREA) -> 2-D DCT-II -> top-left 8x8 block (incl. DC) ->
bits = coeff > median(block) -> 64-bit int.
Clip signature: pHash of K=8 evenly spaced decoded frames.
Pair distance: for each frame of A, the min Hamming distance to any frame of B; take the median
over A's frames, and symmetrise with max(d(A,B), d(B,A)). Robust to time shifts (overlapping
cuts of one source video) without rewarding a single coincidental match.
Pairs with distance <= threshold become review candidates (contact sheets, verdict per pair);
stage 2 (DINOv2 clip embeddings) adds candidates that pHash misses (re-encodes, crops).
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dctn

K_FRAMES = 8


def phash(gray: np.ndarray) -> np.uint64:
    import cv2

    small = cv2.resize(gray.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    block = dctn(small, type=2, norm="ortho")[:8, :8].ravel()
    bits = block > np.median(block)
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def clip_phashes(path: str, k: int = K_FRAMES) -> np.ndarray:
    import cv2

    from ..extract.frames import read_frames, sample_indices

    cap = cv2.VideoCapture(path)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    frames, _, _, _ = read_frames(path, sample_indices(n, k))
    return np.array([phash(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in frames], dtype=np.uint64)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between uint64 arrays a [n] and b [m] -> [n, m]."""
    x = np.bitwise_xor(a[:, None], b[None, :])
    by = x.view(np.uint8).reshape(x.shape + (8,))
    return _POP[by].sum(axis=-1).astype(np.int32)


def clip_distance(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    d = hamming(a, b)
    return float(max(np.median(d.min(axis=1)), np.median(d.min(axis=0))))


def candidate_pairs(sigs: dict[str, np.ndarray], threshold: float, prefilter: int = 16) -> list[tuple[str, str, float]]:
    """All clip pairs with clip_distance <= threshold. Prefilter: pairs must share at least one
    frame pair within `prefilter` bits (computed blockwise on the flat frame-hash table)."""
    ids = list(sigs)
    flat = np.concatenate([sigs[c] for c in ids]) if ids else np.zeros(0, np.uint64)
    owner = np.concatenate([np.full(len(sigs[c]), i) for i, c in enumerate(ids)]) if ids else np.zeros(0, int)
    cand = set()
    step = 2048
    for s in range(0, len(flat), step):
        d = hamming(flat[s : s + step], flat)
        r, c = np.where(d <= prefilter)
        for i, j in zip(owner[s + r], owner[c]):
            if i < j:
                cand.add((int(i), int(j)))
    out = []
    for i, j in sorted(cand):
        dist = clip_distance(sigs[ids[i]], sigs[ids[j]])
        if dist <= threshold:
            out.append((ids[i], ids[j], dist))
    return out
