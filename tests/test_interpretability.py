"""Core metrics of scripts/post_interpretability.py (post hoc interpretability suite)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("pi", Path(__file__).resolve().parents[1] / "scripts/post_interpretability.py")
PI = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PI)


def test_trapz_auc():
    assert PI.trapz_auc([0, 0.5, 1], [1, 1, 1]) == pytest.approx(1.0)
    assert PI.trapz_auc([0, 1], [1, 0]) == pytest.approx(0.5)


def test_removal_masks_order_and_counts():
    present = np.array([[True, True, False], [True, True, True]])
    score = np.array([[0.9, 0.1, 5.0], [0.5, 0.3, 0.7]])  # absent node has the top score: must be ignored
    d, i = PI.removal_masks(score, present, fracs=[0, 0.2, 0.4, 1.0])
    n = present.sum()
    assert d[0].sum() == n and i[0].sum() == 0
    assert d[-1].sum() == 0 and i[-1].sum() == n
    assert not d[1][0, 0] and i[1][0, 0]  # 20% of 5 -> 1 node: the 0.9 node
    assert i[2].sum() == 2 and i[2][0, 0] and i[2][1, 2]  # 40% -> 0.9 and 0.7
    assert not (d | i)[:, 0, 2].any()  # absent node never kept


def test_spearman():
    assert PI.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert PI.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(PI.spearman([1, 1, 1], [1, 2, 3]))


def test_recovery():
    present = np.ones((2, 2), bool)
    truth = np.array([[True, False], [False, False]])
    a, p = PI.recovery(np.array([[0.9, 0.1], [0.2, 0.3]]), present, truth)
    assert a == pytest.approx(1.0) and p == pytest.approx(1.0)
    a, p = PI.recovery(np.array([[0.0, 0.1], [0.2, 0.3]]), present, truth)
    assert a == pytest.approx(0.0) and p == pytest.approx(0.0)


def test_ig_completeness_linear():
    """IG with the midpoint rule is exact for a linear model: sum of attributions = f(x) - f(baseline)."""
    torch = pytest.importorskip("torch")
    w = torch.tensor([0.5, -2.0, 1.5])
    x, x0 = torch.tensor([1.0, 2.0, -1.0]), torch.zeros(3)
    tot = torch.zeros(3)
    for i in range(32):
        xi = (x0 + (i + 0.5) / 32 * (x - x0)).requires_grad_(True)
        (g,) = torch.autograd.grad((w * xi).sum(), xi)
        tot += g / 32
    assert float(((x - x0) * tot).sum()) == pytest.approx(float((w * x).sum() - (w * x0).sum()), abs=1e-5)
