import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_person_graph import _clip  # noqa: E402
from vio.graphs.person_graph import NODE_BLOCKS, build_clip  # noqa: E402
from vio.models.cign2d import CIGN2D, contact_edges  # noqa: E402

F = sum(NODE_BLOCKS.values())


def _real(speed=20.0):
    info, tr, pose = _clip(speed=speed)
    n, e, nm, tm, _ = build_clip(info, tr, pose, t_len=40, k=6)
    return [torch.from_numpy(a)[None] for a in (n, e, nm, tm)]


def test_contact_edges_crossing_walkers():
    node, edge, nm, tm = _real()
    ce = contact_edges(node.float(), nm)
    assert ce.shape == (1, 40, 6, 6, 4)
    d = ce[0, :, 0, 1, 0]
    assert d[10] < 0.1 and d[0] > 1.0  # they touch when crossing (synthetic: all kpts at box centre)
    assert ce[0, 10, 0, 1, 1] == 1.0 and ce[0, 0, 0, 1, 1] == 0.0
    assert (ce[0, :, 2:] == 0).all()


def _net(**kw):
    torch.manual_seed(0)
    return CIGN2D(F, 6, np.zeros(F), np.ones(F), np.zeros(6), np.ones(6), **kw)


def test_eval_deterministic_and_perm_invariant():
    net = _net().eval()
    node, edge, nm, tm = _real()
    out = net(node, edge, nm, tm)
    assert torch.isfinite(out).all()
    perm = torch.tensor([1, 0, 2, 3, 4, 5])
    out_p = net(node[:, :, perm], edge[:, :, perm][:, :, :, perm], nm[:, :, perm], tm)
    assert torch.allclose(out, out_p, atol=1e-5)


def test_train_mode_runs_and_empty_clip():
    net = _net().train()
    node, edge, nm, tm = _real()
    node2 = torch.cat([node, node * 0])
    edge2 = torch.cat([edge, edge * 0])
    nm2 = torch.cat([nm, nm & False])
    tm2 = torch.cat([tm, tm])
    out = net(node2, edge2, nm2, tm2)
    assert out.shape == (2, 2) and torch.isfinite(out).all()
    out.sum().backward()


def test_vmap_functional():
    from torch.func import functional_call, stack_module_state, vmap

    nets = [_net().train() for _ in range(2)]
    params, bufs = stack_module_state(nets)
    base = _net().to("meta").train()
    node, edge, nm, tm = _real()
    f = vmap(lambda p, b, *x: functional_call(base, (p, b), x), in_dims=(0, 0, None, None, None, None),
             randomness="different")
    out = f(params, bufs, node, edge, nm, tm)
    assert out.shape == (2, 1, 2) and torch.isfinite(out).all()
