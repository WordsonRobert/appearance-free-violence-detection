import pandas as pd
import pytest

from vio.eval.coverage import clip_coverage, g0_decision, wilson_ci


def test_clip_coverage():
    det = pd.DataFrame({"frame_idx": [0, 0, 1, 3, 3, 3], "cls": [0, 0, 0, 0, 2, 0],
                        "conf": [0.9, 0.3, 0.2, 0.5, 0.9, 0.6]})
    c = clip_coverage(det, [0, 1, 2, 3], conf=0.25)
    assert c == {"frac_ge1": 0.5, "frac_ge2": 0.5, "n_frames": 4}


def test_g0_decision_uses_only_open_violent_rwf():
    cov = pd.DataFrame({
        "dataset": ["rwf2000"] * 4 + ["scvd"] * 2,
        "clip_id": list("abcdef"),
        "frac_ge1": [1, 1, 1, 1, 1, 1],
        "frac_ge2": [1, 0, 0, 1, 0, 0],
        "label": [1, -1, 0, 1, 1, 0],  # b is sealed: must be ignored for the >=2 rule
    })
    d = g0_decision(cov)
    assert d["rwf_violent_open_ge2"]["n"] == 2 and d["rwf_violent_open_ge2"]["rate"] == 1.0
    assert d["passes"]


def test_wilson():
    lo, hi = wilson_ci(90, 100)
    assert lo == pytest.approx(0.8256, abs=1e-3) and hi == pytest.approx(0.9448, abs=1e-3)
