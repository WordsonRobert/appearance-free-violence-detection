import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scene_probe import FILL_BGR, mask_persons  # noqa: E402


def test_mask_persons_fills_dilated_box_only():
    f = np.zeros((100, 100, 3), np.uint8)
    m = mask_persons(f, np.array([[40.0, 40.0, 60.0, 60.0]]))
    assert (m[50, 50] == FILL_BGR).all() and (m[38, 38] == FILL_BGR).all()  # 10% dilation = 2 px
    assert (m[30, 30] == 0).all() and (m[0, 0] == 0).all()
    assert (f == 0).all()  # input untouched
