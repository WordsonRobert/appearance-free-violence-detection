import numpy as np
import pandas as pd
import pytest

from vio.extract.track import greedy_match, iou_matrix


def test_iou_and_greedy():
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    b = np.array([[21, 21, 31, 31], [0, 0, 10, 10], [100, 100, 101, 101]], float)
    iou = iou_matrix(a, b)
    assert iou[0, 1] == pytest.approx(1.0)
    assert greedy_match(iou) == [(0, 1), (1, 0)]


def test_two_walkers_keep_identities():
    pytest.importorskip("ultralytics")
    from vio.extract.track import track_clip

    rows = []
    for f in range(20):
        # two people moving towards each other but never overlapping
        rows.append((f, 0, 0.9, 10 + 3 * f, 50, 60 + 3 * f, 200))
        rows.append((f, 0, 0.85, 300 - 3 * f, 50, 350 - 3 * f, 200))
        rows.append((f, 2, 0.9, 500, 300, 600, 380))  # a car: ignored by person tracking
    det = pd.DataFrame(rows, columns=["frame_idx", "cls", "conf", "x1", "y1", "x2", "y2"])
    out = track_clip(det, list(range(20)), effective_fps=12.8)
    assert (out.cls == 0).all() and len(out) == 40
    late = out[out.frame_idx >= 2]
    assert (late.track_id >= 0).all()
    left = late[late.x1 < 150].track_id.unique()
    right = late[late.x1 > 150].track_id.unique()
    assert len(left) == 1 and len(right) == 1 and left[0] != right[0]
