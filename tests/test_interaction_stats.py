import numpy as np

from test_person_graph import _clip
from vio.baselines.interaction_stats import clip_features
from vio.graphs.person_graph import build_clip


def test_features_two_walkers():
    info, tr, pose = _clip(speed=20.0)
    f = clip_features(*build_clip(info, tr, pose, t_len=40, k=6)[:4])
    assert f["frac_ge2"] == 1.0 and f["persons_max"] == 2
    assert abs(f["ctr_speed_p50"] - 1.0) < 1e-2
    assert abs(f["approach_max"] - 2.0) < 1e-2
    assert f["dist_min"] < 0.2  # they cross
    assert all(np.isfinite(v) for v in f.values())


def test_features_empty():
    info, tr, pose = _clip()
    f = clip_features(*build_clip(info, tr.iloc[0:0], None, t_len=32, k=6)[:4])
    assert f["frac_ge1"] == 0.0 and all(np.isfinite(v) for v in f.values())
