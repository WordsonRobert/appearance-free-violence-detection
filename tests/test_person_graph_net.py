import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vio.models.person_graph_net import PersonGraphNet  # noqa: E402


def _net(f=10, e=3):
    torch.manual_seed(0)
    return PersonGraphNet(f, e, np.zeros(f), np.ones(f), np.zeros(e), np.ones(e)).eval()


def _batch(b=3, t=8, k=4, f=10, e=3):
    g = torch.Generator().manual_seed(1)
    nm = torch.rand(b, t, k, generator=g) > 0.3
    return (torch.randn(b, t, k, f, generator=g), torch.randn(b, t, k, k, e, generator=g), nm,
            torch.ones(b, t, dtype=torch.bool))


def test_shape_and_empty_clip_finite():
    net = _net()
    node, edge, nm, tm = _batch()
    nm[1] = False
    out = net(node, edge, nm, tm)
    assert out.shape == (3, 2) and torch.isfinite(out).all()
    assert torch.allclose(out[1], net(node[1:2] * 0, edge[1:2] * 0, nm[1:2], tm[1:2])[0], atol=1e-6)


def test_slot_permutation_invariance():
    net = _net()
    node, edge, nm, tm = _batch()
    perm = torch.tensor([2, 0, 3, 1])
    out = net(node, edge, nm, tm)
    out_p = net(node[:, :, perm], edge[:, :, perm][:, :, :, perm], nm[:, :, perm], tm)
    assert torch.allclose(out, out_p, atol=1e-5)


def test_padded_content_ignored():
    net = _net()
    node, edge, nm, tm = _batch()
    node2 = node.clone()
    node2[~nm] = 1e3
    assert torch.allclose(net(node, edge, nm, tm), net(node2, edge, nm, tm), atol=1e-5)


def test_float16_input():
    net = _net()
    node, edge, nm, tm = _batch()
    out = net(node.half(), edge.half(), nm, tm)
    assert torch.isfinite(out).all()


def test_deepsets_shape_and_perm():
    from vio.models.person_graph_net import NodeDeepSets

    torch.manual_seed(0)
    net = NodeDeepSets(10, 3, np.zeros(10), np.ones(10), np.zeros(3), np.ones(3)).eval()
    node, edge, nm, tm = _batch()
    nm[1] = False
    out = net(node, edge, nm, tm)
    assert out.shape == (3, 2) and torch.isfinite(out).all()
    perm = torch.tensor([3, 1, 0, 2])
    assert torch.allclose(out, net(node[:, :, perm], edge, nm[:, :, perm], tm), atol=1e-5)
