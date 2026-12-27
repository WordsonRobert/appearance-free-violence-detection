import numpy as np
import pytest

from vio.graphs.lift_blocks import LIFT_BLOCKS, lift_nodes


def _z(n=2, t=5, k=3):
    rng = np.random.default_rng(0)
    z = {"j3d": rng.normal(size=(n, t, k, 51)).astype(np.float16), "traj": np.zeros((n, t, k, 3), np.float16),
         "rep": rng.normal(size=(n, t, k, 512)).astype(np.float16), "ok": np.ones((n, t, k), bool),
         "tsec": np.tile(np.arange(t) * 0.5, (n, 1)).astype(np.float32)}
    z["traj"][..., 0] = np.arange(t)[None, :, None]  # 1 unit per frame, frames 0.5 s apart -> 2 units/s
    return z


def test_shapes_and_velocity_in_seconds():
    z = _z()
    z["obj"] = np.full(z["ok"].shape + (8,), 2.0, np.float16)
    x = lift_nodes(z, ["j3d", "traj3d", "kin3d", "obj", "mbrep"])
    assert x.shape[-1] == sum(LIFT_BLOCKS.values())
    assert (x[..., 108:116] == 2.0).all()
    kin = x[..., 54:108]
    assert kin[:, 0].max() == 0  # first frame has no backward difference
    np.testing.assert_allclose(kin[:, 1:, :, 51], 2.0, rtol=1e-3)


def test_mask_zeroes_missing_and_breaks_velocity():
    z = _z()
    z["ok"][0, 2, 1] = False
    x = lift_nodes(z, ["j3d", "traj3d", "kin3d"])
    assert (x[0, 2, 1] == 0).all()
    assert (x[0, 3, 1, 54:] == 0).all()  # difference across a missing frame is not computed
    assert x[0, 4, 1, 105] == pytest.approx(2.0, rel=1e-3)
