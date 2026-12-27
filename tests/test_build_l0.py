import json

import numpy as np
import pandas as pd

from vio.graphs.build_l0 import N_MAX, build_dataset, pick_frames_as_submitted, pick_frames_uniform


def test_frame_picking():
    sampled = list(np.unique(np.round(np.linspace(0, 149, 64)).astype(int)))
    fr = pick_frames_as_submitted(150, sampled)
    assert len(fr) == 5 and fr[0] == 0 and all(f in sampled for f in fr)
    assert abs(fr[1] - 30) <= 2 and abs(fr[4] - 120) <= 2
    assert pick_frames_uniform(sampled, 32)[0] == 0 and pick_frames_uniform(sampled, 32)[-1] == 149


def test_build_dataset_both_variants(tmp_path):
    rows = []
    for f in range(0, 150, 3):
        rows += [(f, f / 30, 0, 0.9, 100, 100, 150, 300), (f, f / 30, 0, 0.8, 180, 100, 230, 300),
                 (f, f / 30, 56, 0.7, 400, 200, 450, 260),  # chair: kept as person in as_submitted only
                 (f, f / 30, 0, 0.15, 10, 10, 20, 40)]  # below conf 0.25: dropped in both
    det = pd.DataFrame(rows, columns=["frame_idx", "t_sec", "cls", "conf", "x1", "y1", "x2", "y2"])
    det.to_parquet(tmp_path / "d__c1.parquet")
    (tmp_path / "d__c1.json").write_text(json.dumps({"width": 640, "height": 360, "fps": 30, "n_decoded": 150,
                                                       "frame_idx": list(range(0, 150, 3))}))
    a = build_dataset(tmp_path, ["d:c1"], "as_submitted", 5, 0.25)
    f = build_dataset(tmp_path, ["d:c1"], "fixed", 32, 0.25)
    assert a["x"].shape == (1, 5, N_MAX, 10) and f["x"].shape == (1, 32, N_MAX, 10)
    assert a["mask"][0, 0].sum() == 3 and f["mask"][0, 0].sum() == 2
    assert a["x"][0, 0, 2, 0] == 1  # chair relabelled as person (bug B1)
    assert f["x"][0, 0, :2, 6:].max() <= 1.0  # normalised
    assert a["x"][0, 0, :2, 6:].max() > 100  # raw pixels (bug B2)
    # persons 80 px apart: < 100 px -> edge in as_submitted; height 200 -> 0.4 h < 1.5 -> edge in fixed
    assert a["adj"][0, 0, 0, 1] and f["adj"][0, 0, 0, 1]
    assert a["adj"][0, 0].diagonal().sum() == 0
