import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_person_graph import _clip  # noqa: E402
from vio.graphs.person_graph import build_clip  # noqa: E402
from vio.models.cign3d import F2D, F_IN, CIGN3D, facing_edges  # noqa: E402


def _standing(facing_x: float) -> np.ndarray:
    """H36M-17 root-relative joints of a person facing +x (facing_x=1) or -x (-1); camera y down."""
    j = np.zeros((17, 3), np.float32)
    j[8] = [0, -1, 0]  # thorax above root
    side = np.array([0, 0, -1], np.float32) * facing_x  # right side of a +x-facing person is -z
    for r, lft in [(14, 11), (1, 4)]:
        j[r], j[lft] = side, -side
    return j.ravel()


def _inputs(t=40):
    info, tr, pose = _clip()
    n, e, nm, tm, _ = build_clip(info, tr, pose, t_len=t, k=6)
    x3 = np.zeros(n.shape[:-1] + (F_IN - F2D,), np.float32)
    x3[:, 0, :51] = _standing(1.0)
    x3[:, 1, :51] = _standing(-1.0)
    x3[:, :, 108:] = np.random.default_rng(0).normal(size=x3[:, :, 108:].shape)
    x3 *= nm[..., None]
    node = np.concatenate([n, x3], -1)
    return [torch.from_numpy(a)[None] for a in (node, e, nm, tm)]


def test_facing_edges_geometry():
    node, _, nm, _ = _inputs()
    fe = facing_edges(node.float(), nm)
    t = 0  # at t=0 slot 0 (track 1) is left of slot 1 (track 2)
    assert node[0, t, 0, 0] < node[0, t, 1, 0]
    # slot 0 faces +x toward slot 1; slot 1 faces -x toward slot 0 -> mutual facing
    assert fe[0, t, 0, 1, 0] == pytest.approx(1.0) and fe[0, t, 0, 1, 1] == pytest.approx(1.0)
    assert fe[0, t, 0, 1, 2] == pytest.approx(1.0)
    assert (fe[0, :, 2:] == 0).all()  # absent slots


def _net(**kw):
    torch.manual_seed(0)
    return CIGN3D(F_IN, 6, np.zeros(F_IN), np.ones(F_IN), np.zeros(6), np.ones(6), **kw)


def test_params_budget_and_eval_perm_invariance():
    net = _net().eval()
    assert sum(p.numel() for p in net.parameters()) <= 1_000_000
    node, edge, nm, tm = _inputs()
    out = net(node, edge, nm, tm)
    assert torch.isfinite(out).all()
    perm = torch.tensor([1, 0, 2, 3, 4, 5])
    out_p = net(node[:, :, perm], edge[:, :, perm][:, :, :, perm], nm[:, :, perm], tm)
    assert torch.allclose(out, out_p, atol=1e-5)


def test_train_backward_and_empty_clip():
    net = _net().train()
    node, edge, nm, tm = _inputs()
    out = net(torch.cat([node, node * 0]), torch.cat([edge, edge * 0]), torch.cat([nm, nm & False]),
              torch.cat([tm, tm]))
    assert out.shape == (2, 2) and torch.isfinite(out).all()
    out.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_track_swap_keeps_consistency():
    net = _net(swap_p=1.0)
    node, edge, nm, tm = _inputs()
    torch.manual_seed(3)
    n2, e2, m2 = net._track_swap(node.float(), edge.float(), nm)
    assert m2.sum() == nm.sum()
    assert torch.equal((n2.abs().sum(-1) > 0) & ~m2, torch.zeros_like(m2))  # features move with their mask
    assert torch.allclose(n2.sum((2,)), node.float().sum((2,)))  # per-frame multiset of slots preserved


def test_vmap_functional():
    from torch.func import functional_call, stack_module_state, vmap

    nets = [_net().train() for _ in range(2)]
    params, bufs = stack_module_state(nets)
    node, edge, nm, tm = _inputs(t=16)

    def f(p, b):
        return functional_call(nets[0], (p, b), (node, edge, nm, tm))

    out = vmap(f, randomness="different")(params, bufs)
    assert out.shape == (2, 1, 2) and torch.isfinite(out).all()


def test_yaw_preserves_lengths():
    node, _, nm, _ = _inputs()
    x3 = node[..., F2D:F2D + 108].float()
    from vio.models.cign3d import _rot_y
    th = torch.tensor([0.7])
    r = _rot_y(x3[..., :51].unflatten(-1, (17, 3)), torch.cos(th), torch.sin(th))
    np.testing.assert_allclose(r.norm(dim=-1).numpy(), x3[..., :51].unflatten(-1, (17, 3)).norm(dim=-1).numpy(),
                               rtol=1e-5, atol=1e-6)
    assert torch.allclose(r[..., 1], x3[..., :51].unflatten(-1, (17, 3))[..., 1])  # vertical unchanged
