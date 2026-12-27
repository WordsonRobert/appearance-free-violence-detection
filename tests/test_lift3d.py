from pathlib import Path

import numpy as np
import pytest

from test_person_graph import _clip
from vio.extract.lift3d import canonical, coco2h36m, prep_sequence, slot_pose2d
from vio.graphs.person_graph import build_clip

ROOT = Path(__file__).resolve().parents[1]


def test_slots_align_with_person_graph():
    info, tr, pose = _clip()
    _, _, nmask, _, _ = build_clip(info, tr, pose, 32, 6)
    kp, sc, hp, nm = slot_pose2d(info, tr, pose, 32, 6)
    assert (nm == nmask).all()
    assert (hp == nm).all()  # every tracked row has pose in the synthetic clip
    # slot 0 is track 1 (higher summed conf), moving right
    assert kp[5, 0, 0, 0] > kp[0, 0, 0, 0]


def test_coco2h36m_mapping():
    x = np.zeros((17, 2))
    x[:, 0] = np.arange(17)
    y = coco2h36m(x)
    assert y[0, 0] == (11 + 12) / 2 and y[8, 0] == (5 + 6) / 2 and y[10, 0] == 1.5
    assert y[1, 0] == 12 and y[4, 0] == 11 and y[13, 0] == 9 and y[16, 0] == 10 and y[9, 0] == 0
    assert y[7, 0] == (y[0, 0] + y[8, 0]) / 2


def test_prep_interpolates_and_normalises():
    rng = np.random.default_rng(0)
    kp = rng.uniform(100, 300, (8, 17, 2))
    sc = np.ones((8, 17))
    ok = np.ones(8, bool)
    ok[3] = False
    x = prep_sequence(kp, sc, ok)
    assert x.shape == (8, 17, 3) and np.abs(x[..., :2]).max() <= 1.0 + 1e-6
    assert (x[3, :, 2] == 0).all() and (x[2, :, 2] == 1).all()
    # missing frame is the midpoint of its neighbours (linear interpolation, before the shared affine)
    np.testing.assert_allclose(x[3, :, :2], (x[2, :, :2] + x[4, :, :2]) / 2, atol=1e-5)
    assert prep_sequence(kp, sc, np.zeros(8, bool)) is None


def test_canonical_height_and_traj():
    p = np.zeros((4, 17, 3))
    p[:, 10, 1] = -2.0   # head 2 units above ankles
    p[:, 0, 0] = np.arange(4)  # root moves along x
    p[:, :, 0] += 0  # others at origin
    j, traj, H = canonical(p, np.ones(4, bool))
    assert H == pytest.approx(2.0) and traj[3, 0] == pytest.approx(1.5) and j.shape == (4, 51)


def test_real_checkpoint_lift():
    torch = pytest.importorskip("torch")
    from vio.extract.lift3d import MB_CKPT, MB_HF_REPO, MB_HF_REV, lift, load_model
    mb = ROOT / "caches/third_party/MotionBERT"
    snap = ROOT / f"caches/weights/hf/hub/models--{MB_HF_REPO.replace('/', '--')}/snapshots/{MB_HF_REV}/{MB_CKPT}"
    if not (mb.exists() and snap.exists()):
        pytest.skip("MotionBERT repo/weights not present")
    m = load_model(mb, snap, "cpu")
    info, tr, pose = _clip()
    kp, sc, hp, nm = slot_pose2d(info, tr, pose, 32, 6)
    # give the synthetic body a plausible standing layout (COCO): head top, feet bottom
    prof = np.array([0, -5, -5, -5, -5, 20, 20, 45, 45, 70, 70, 90, 90, 140, 140, 190, 190], np.float32)
    kp[..., 1] = kp[..., 1] + prof - 90
    kp[..., 0] = kp[..., 0] + np.where(np.arange(17) % 2 == 1, -10, 10)
    x = torch.tensor(np.stack([prep_sequence(kp[:, j], sc[:, j], hp[:, j]) for j in range(2)]))
    p, rep = lift(m, x)
    assert p.shape == (2, 32, 17, 3) and rep.shape == (2, 32, 512) and torch.isfinite(p).all()
    _, _, H = canonical(p[0].numpy(), hp[:, 0])
    assert H > 0.1  # a standing body lifts to a non-degenerate height


def test_sample_times_match_person_graph():
    from vio.extract.lift3d import sample_times
    from vio.graphs.person_graph import sample_indices
    info, _, _ = _clip(n_frames=40, fps=10.0)
    t = sample_times(info, 32)
    np.testing.assert_allclose(t, np.asarray(info["frame_idx"])[sample_indices(40, 32)] / 10.0)
    t2 = sample_times({**info, "frame_idx": list(range(5))}, 8)
    assert t2.shape == (8,) and np.all(np.diff(t2[5:]) > 0)


def test_object_features_hand_near_bat():
    import pandas as pd

    from vio.graphs.object_feats import DMAX, object_features
    info, tr, pose = _clip()
    # slot 0 = track 1 (x0=100, +20 px/frame); wrists at box centre in the synthetic pose
    rows = [dict(frame_idx=f, t_sec=f / 10, cls=34, conf=0.9, x1=100 + 20 * f - 5, y1=190.0, x2=100 + 20 * f + 5,
                 y2=210.0) for f in range(40)]
    det = pd.DataFrame(rows)
    o, ok = object_features(info, tr, pose, det, 32, 6)
    assert ok[:, :2].any() and not ok[:, 2:].any()
    assert o.shape == (32, 6, 8)
    assert o[5, 0, 0] == 0.0               # wrist inside the bat box
    assert o[5, 0, 1] == DMAX               # no knife
    assert o[5, 1, 0] > 0                   # the other person is farther from the bat
    assert (o[:, 2:] == 0).all()            # absent slots
