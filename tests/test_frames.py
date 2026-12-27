import numpy as np
import pytest

from vio.extract.frames import read_frames, sample_indices


def test_sample_indices():
    assert sample_indices(0, 64).size == 0
    assert sample_indices(10, 64).tolist() == list(range(10))
    s = sample_indices(150, 64)
    assert len(s) == 64 and s[0] == 0 and s[-1] == 149
    assert (np.diff(s) > 0).all()
    assert np.array_equal(s, sample_indices(150, 64))


def test_read_frames_sequential(tmp_path):
    cv2 = pytest.importorskip("cv2")
    p = str(tmp_path / "v.avi")
    vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 25, (32, 24))
    for i in range(20):
        vw.write(np.full((24, 32, 3), i * 12, np.uint8))
    vw.release()
    fr, got, fps, n = read_frames(p, np.array([0, 5, 19, 40]))
    assert n == 20 and got.tolist() == [0, 5, 19] and fps == pytest.approx(25)
    assert abs(int(fr[1].mean()) - 60) <= 3  # frame 5 has value 60 (MJPG noise)
