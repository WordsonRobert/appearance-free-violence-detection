"""Lazy JPEG decoding must give exactly the eager inputs (same frames, same augmentation)."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
from vio.pixel import data as D  # noqa: E402


def _clip(path, n=32, h=60, w=80):
    rng = np.random.default_rng(0)
    bufs = [cv2.imencode(".jpg", rng.integers(0, 255, (h, w, 3), dtype=np.uint8))[1] for _ in range(n)]
    off = np.cumsum([0] + [len(b) for b in bufs])
    np.savez(path, jpg=np.concatenate(bufs), off=off)


def test_lazy_equals_eager(tmp_path):
    p = tmp_path / "x.npz"
    _clip(p)
    eager, lazy = D.load_jpegs(p), D.LazyJpegs(p)
    assert len(lazy) == len(eager) == 32
    for j in (0, 5, 31, 5):
        assert np.array_equal(lazy[j], eager[j])


@pytest.mark.parametrize("train", [True, False])
def test_clipframes_unchanged(tmp_path, monkeypatch, train):
    (tmp_path / "rwf2000").mkdir()
    _clip(tmp_path / "rwf2000" / "rwf2000__abc.npz")
    ds = D.ClipFrames(tmp_path, ["rwf2000:abc"], np.array([1]), 16, 32, (0.5,) * 3, (0.2,) * 3, train=train, seed=3)
    ds.dirs["rwf2000"] = tmp_path / "rwf2000"
    lazy = ds[0][0]
    monkeypatch.setattr(D, "LazyJpegs", lambda path: D.load_jpegs(path))
    eager = ds[0][0]
    assert torch.equal(lazy, eager)
