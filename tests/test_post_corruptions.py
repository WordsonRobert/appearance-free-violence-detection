import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_corrupt_shapes_and_identity():
    import post_corruptions as PC
    rng = np.random.default_rng(0)
    f = (rng.random((64, 80, 3)) * 255).astype(np.uint8)
    assert np.array_equal(PC.corrupt(f, "none", rng), f)
    for spec in PC.SPECS[1:]:
        occ = (3, 4, 20) if spec.startswith("occlusion") else None
        g = PC.corrupt(f, spec, np.random.default_rng(1), occ)
        assert g.shape == f.shape and g.dtype == np.uint8


def test_clean_dataset_matches_clipframes():
    torch = pytest.importorskip("torch")
    if not any((Path(__file__).resolve().parents[1] / "caches/frames").glob("*/meta.json")):
        pytest.skip("needs the decoded-frames cache (laptop only)")
    import post_corruptions as PC
    from vio.data.protocols import protocol_test
    from vio.pixel.data import ClipFrames
    from vio.pixel.models import SPECS
    try:
        ids = protocol_test("lodo:hockey")[:3]
    except Exception:
        pytest.skip("no data")
    sp = SPECS["x3d_s"]
    a = ClipFrames(ROOT, ids, np.zeros(3, int), sp["t"], sp["size"], sp["mean"], sp["std"], train=False)
    b = PC.make_dataset()(ids, sp["t"], sp["size"], sp["mean"], sp["std"], "none")
    for i in range(3):
        assert torch.equal(a[i][0], b[i][0])


def test_geom_transform_identity_and_determinism():
    import pandas as pd
    import post_geom_common as G
    pose = {"det_row": np.arange(2), "kpts": np.random.default_rng(0).random((2, 133, 2)).astype(np.float32) * 100,
            "scores": np.full((2, 133), 0.9, np.float32), "frame_idx": np.arange(2)}
    tr = pd.DataFrame({"track_id": [0, 1], "conf": [0.3, 0.8], "frame_idx": [0, 1], "det_row": [0, 1]})
    info = {"frame_idx": list(range(10))}
    assert G.apply_transform("none", "c", info, tr, pose)[2] is pose
    p1 = G.apply_transform("jitter:0.3", "c", info, tr, pose)[2]
    p2 = G.apply_transform("jitter:0.3", "c", info, tr, pose)[2]
    assert np.array_equal(p1["kpts"], p2["kpts"]) and not np.array_equal(p1["kpts"], pose["kpts"])
    d = G.apply_transform("dropout:1.0", "c", info, tr, pose)[2]
    assert (d["scores"] == 0).all()
    assert len(G.apply_transform("conf:0.5", "c", info, tr, pose)[1]) == 1
    assert len(G.apply_transform("trunc:0.25", "c", info, tr, pose)[0]["frame_idx"]) == 3
