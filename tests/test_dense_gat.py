import numpy as np
import pytest

torch = pytest.importorskip("torch")
pyg = pytest.importorskip("torch_geometric")

from vio.models.dense_gat import DenseGATConv  # noqa: E402
from vio.models.l0_gat_lstm import L0GatLstm  # noqa: E402


@pytest.mark.parametrize("heads,concat", [(2, True), (1, False), (3, False)])
def test_matches_pyg_gatconv(heads, concat):
    from torch_geometric.nn import GATConv

    torch.manual_seed(0)
    n, f, c = 7, 10, 5
    ref = GATConv(f, c, heads=heads, concat=concat, dropout=0.0)
    mine = DenseGATConv(f, c, heads=heads, concat=concat, dropout=0.0)
    with torch.no_grad():
        mine.lin.weight.copy_(ref.lin.weight if hasattr(ref, "lin") else ref.lin_src.weight)
        mine.att_src.copy_(ref.att_src)
        mine.att_dst.copy_(ref.att_dst)
        mine.bias.copy_(ref.bias)
    x = torch.randn(n, f)
    rng = np.random.default_rng(0)
    A = rng.random((n, n)) < 0.35
    np.fill_diagonal(A, False)
    src, dst = np.nonzero(A.T)  # A[i, j]: j -> i ; PyG edge_index rows = (source, target)
    ei = torch.tensor(np.stack([src, dst]), dtype=torch.long)
    adj = torch.zeros(n, n, dtype=torch.bool)
    adj[ei[1], ei[0]] = True
    out_ref = ref(x, ei)
    out = mine(x, adj, torch.ones(n, dtype=torch.bool))
    assert torch.allclose(out, out_ref, atol=1e-5)


def test_padding_invariance():
    torch.manual_seed(1)
    g = DenseGATConv(4, 3, heads=2).eval()
    x = torch.randn(5, 4)
    adj = torch.rand(5, 5) < 0.5
    m = torch.ones(5, dtype=torch.bool)
    a = g(x, adj, m)
    xp = torch.cat([x, torch.randn(3, 4)])
    adjp = torch.zeros(8, 8, dtype=torch.bool)
    adjp[:5, :5] = adj
    adjp[5:, :] = True
    mp = torch.tensor([True] * 5 + [False] * 3)
    b = g(xp, adjp, mp)
    assert torch.allclose(a, b[:5], atol=1e-6) and (b[5:] == 0).all()


def test_l0_model_shapes_and_vmap():
    from torch.func import functional_call, stack_module_state, vmap

    B, T, N = 4, 5, 6
    x = torch.randn(B, T, N, 10)
    adj = torch.rand(B, T, N, N) < 0.3
    mask = torch.rand(B, T, N) < 0.8
    mask[..., 0] = True
    models = [L0GatLstm().eval() for _ in range(3)]
    assert models[0](x, adj, mask).shape == (B, 2)
    params, bufs = stack_module_state(models)
    base = L0GatLstm().eval().to("meta")
    out = vmap(lambda p, b: functional_call(base, (p, b), (x, adj, mask)))(params, bufs)
    for k in range(3):
        assert torch.allclose(out[k], models[k](x, adj, mask), atol=1e-5)


def test_vmap_lstm_equals_nn_lstm():
    from vio.models.vmap_lstm import VmapLSTM

    torch.manual_seed(0)
    ref = torch.nn.LSTM(6, 5, num_layers=2, batch_first=True).eval()
    mine = VmapLSTM(6, 5, num_layers=2).eval()
    mine.load_state_dict(ref.state_dict())
    x = torch.randn(3, 7, 6)
    assert torch.allclose(mine(x)[0], ref(x)[0], atol=1e-6)
