import numpy as np
import pytest

from vio.data import dedup as D


def test_hamming_basic():
    a = np.array([0, 0xFF], dtype=np.uint64)
    b = np.array([0, 1, np.uint64(0xFFFFFFFFFFFFFFFF)], dtype=np.uint64)
    assert D.hamming(a, b).tolist() == [[0, 1, 64], [8, 7, 56]]


def test_clip_distance_time_shift_robust():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 2**63, 12, dtype=np.uint64)
    a, b = base[:8], base[3:11]  # overlapping cuts of one source
    assert D.clip_distance(a, b) == 0
    c = rng.integers(0, 2**63, 8, dtype=np.uint64)
    assert D.clip_distance(a, c) > 20


def test_candidate_pairs():
    rng = np.random.default_rng(1)
    base = rng.integers(0, 2**63, 8, dtype=np.uint64)
    sigs = {"x": base, "y": base ^ np.uint64(1), "z": rng.integers(0, 2**63, 8, dtype=np.uint64)}
    pairs = D.candidate_pairs(sigs, threshold=4)
    assert [(a, b) for a, b, _ in pairs] == [("x", "y")]


def test_phash_invariances():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(2)
    img = (rng.random((240, 320)) * 255).astype(np.uint8)
    import cv2

    img = cv2.GaussianBlur(img, (0, 0), 6)
    h1 = D.phash(img)
    h2 = D.phash(cv2.resize(img, (640, 480)))  # rescale
    h3 = D.phash(np.clip(img.astype(int) + 10, 0, 255).astype(np.uint8))  # brightness
    other = D.phash(cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (0, 0), 6))
    d = lambda a, b: int(D.hamming(np.array([a]), np.array([b]))[0, 0])  # noqa: E731
    assert d(h1, h2) <= 4 and d(h1, h3) <= 4 and d(h1, other) > 16
