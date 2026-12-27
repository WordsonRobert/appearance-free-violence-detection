from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vio.extract.pose import select_person_boxes

ROOT = Path(__file__).resolve().parents[1]
ONNX = sorted((ROOT / "caches/weights/rtmw").glob("**/*.onnx"))


def test_select_person_boxes():
    df = pd.DataFrame({"cls": [0, 0, 2, 0, 0], "conf": [0.9, 0.2, 0.99, 0.5, 0.3],
                       "x1": 0, "y1": 0, "x2": 1, "y2": 1})
    got = select_person_boxes(df, conf=0.25, max_persons=2)
    assert got.conf.tolist() == [0.9, 0.5]


@pytest.mark.skipif(not ONNX, reason="RTMW weights not downloaded")
def test_batched_matches_rtmlib_reference():
    pytest.importorskip("rtmlib")
    cv2 = pytest.importorskip("cv2")
    from rtmlib import RTMPose

    from vio.extract.pose import BatchedRTMPose

    rng = np.random.default_rng(0)
    frame = cv2.GaussianBlur((rng.random((360, 640, 3)) * 255).astype(np.uint8), (0, 0), 3)
    boxes = [[50, 40, 150, 300], [300, 20, 420, 340], [500, 100, 600, 350]]
    ref = RTMPose(str(ONNX[0]), model_input_size=(192, 256), backend="onnxruntime", device="cpu")
    k_ref, s_ref = ref(frame, bboxes=boxes)
    mine = BatchedRTMPose(str(ONNX[0]), device="cpu")
    k, s = mine([(frame, b) for b in boxes])
    assert np.allclose(k, k_ref, atol=1e-3) and np.allclose(s, s_ref, atol=1e-4)
