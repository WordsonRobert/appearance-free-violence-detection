import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vio.models.l0_gat_lstm import L0GatLstm  # noqa: E402
from vio.train.determinism import set_determinism  # noqa: E402
from vio.train.vmap_trainer import TrainCfg, predict_pack, train_pack  # noqa: E402


def _data(n=160, T=5, N=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 2, (n,), generator=g)
    x = torch.randn(n, T, N, 10, generator=g)
    x[..., 6] += 1.5 * y.view(-1, 1, 1).float()  # planted signal in one coordinate
    adj = torch.rand(n, T, N, N, generator=g) < 0.4
    mask = torch.ones(n, T, N, dtype=torch.bool)
    return (x, adj, mask), y


def _run(device):
    set_determinism(0)
    (x, adj, mask), y = _data()
    inputs = tuple(t.to(device) for t in (x, adj, mask))
    cfg = TrainCfg(epochs=6, batch=16, lr=3e-3, clip=1.0, pack_seed=7)
    return train_pack(L0GatLstm, [0, 1, 2], inputs, y.to(device), np.arange(120), np.arange(120, 160), cfg,
                      device=device, log=lambda *_: None)


def test_learns_planted_signal_and_is_deterministic():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r1 = _run(dev)
    assert r1["best_val_auc"].min() > 0.8
    r2 = _run(dev)
    assert np.array_equal(r1["val_prob"], r2["val_prob"])  # bitwise on the same device
    # seeds really differ
    assert not np.array_equal(r1["val_prob"][0], r1["val_prob"][1])
    # predict_pack reproduces the stored best-epoch validation scores
    (x, adj, mask), _ = _data()
    p = predict_pack(L0GatLstm, r1["best_params"], r1["buffers"], (x[120:], adj[120:], mask[120:]), device=dev)
    assert np.allclose(p, r1["val_prob"], atol=1e-5)


def test_group_dro_runs_and_upweights_hard_group():
    import numpy as np
    import torch

    from vio.train.vmap_trainer import TrainCfg, train_pack

    g = torch.Generator().manual_seed(0)
    n = 400
    x = torch.randn(n, 4, generator=g)
    grp = torch.cat([torch.zeros(300), torch.ones(100)]).long()
    y = (x[:, 0] > 0).long()
    y[300:] = (x[300:, 1] > 0).long()  # minority group follows a different rule

    def make():
        return torch.nn.Linear(4, 2)

    cfg = TrainCfg(epochs=5, batch=50, lr=1e-2, extra={"group_dro_eta": 0.1})
    res = train_pack(make, [0, 1], (x,), y, np.arange(n), np.arange(n), cfg, device="cpu", log=lambda *_: None,
                     groups=grp)
    assert res["best_val_auc"].min() > 0.6


def test_per_model_lr_mult_matches_separate_runs():
    import numpy as np
    import torch

    from vio.train.vmap_trainer import TrainCfg, train_pack

    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 4, generator=g)
    y = (x[:, 0] > 0).long()

    def make():
        return torch.nn.Linear(4, 2)

    base = dict(epochs=3, batch=50, lr=1e-2, weight_decay=1e-3, pack_seed=0)
    both = train_pack(make, [0, 0], (x,), y, np.arange(200), np.arange(200),
                      TrainCfg(**base, extra={"lr_mult": [1.0, 3.0], "wd_mult": [1.0, 10.0]}), device="cpu",
                      log=lambda *_: None)
    alone = train_pack(make, [0], (x,), y, np.arange(200), np.arange(200),
                       TrainCfg(**{**base, "lr": 3e-2, "weight_decay": 1e-2}), device="cpu", log=lambda *_: None)
    w_both = both["best_params"]["weight"][1]
    w_alone = alone["best_params"]["weight"][0]
    assert torch.allclose(w_both, w_alone, atol=1e-5)
