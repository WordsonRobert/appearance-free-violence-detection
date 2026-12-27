import pytest

torch = pytest.importorskip("torch")
from vio.models.cign3d import edge_rule_adj  # noqa: E402


def test_edge_rules():
    B, T, K = 1, 1, 5
    nm = torch.tensor([[[True, True, True, True, False]]])
    pos = torch.tensor([0.0, 1.0, 2.0, 4.0, 0.5])
    dist = (pos[None, :] - pos[:, None]).abs().view(1, 1, K, K)
    edge = torch.zeros(B, T, K, K, 6)
    edge[..., 2] = dist
    raw = torch.zeros(B, T, K, 10)
    raw[..., 3] = 1.0  # box height 1 -> radius 1.5
    assert edge_rule_adj("complete", raw, edge, nm) is None
    r = edge_rule_adj("radius", raw, edge, nm)[0, 0]
    assert r[0].tolist() == [False, True, False, False, False]  # node 4 absent, node 2 at 2.0 > 1.5
    k = edge_rule_adj("knn3", raw, edge, nm)[0, 0]
    assert k.sum(-1)[:4].tolist() == [3, 3, 3, 3] and not k[:, 4].any() and not k.diagonal().any()
    assert k[3].tolist() == [True, True, True, False, False]
