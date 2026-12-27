import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_pre_normalize_2d_matches_pyskl_fix_mode():
    from build_skeletons import pre_normalize_2d
    kp = np.array([[[320.0, 240.0], [640.0, 0.0], [0.0, 480.0]]])
    sc = np.array([[0.9, 0.5, 0.005]])
    x = pre_normalize_2d(kp, sc, 640, 480)
    np.testing.assert_allclose(x[0, 0], [0, 0, 0.9], atol=1e-6)
    np.testing.assert_allclose(x[0, 1], [1, -1, 0.5], atol=1e-6)
    np.testing.assert_allclose(x[0, 2], [0, 0, 0.005], atol=1e-6)  # score <= 0.01 -> coords zeroed


def test_skeleton_nets_forward_and_mixstyle():
    torch = pytest.importorskip("torch")
    from train_skel import build
    for name in ("stgcnpp", "ctrgcn"):
        net = build(name)
        x = torch.randn(4, 2, 32, 17, 3)
        net.train()
        assert net(x).shape == (4, 2)
        net.eval()
        with torch.no_grad():
            assert torch.equal(net(x), net(x))  # eval is deterministic (no MixStyle)
