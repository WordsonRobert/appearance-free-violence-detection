"""scripts/post_explore.py: AUROC, the multi-target statistic and the BCa interval, on synthetic data."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

spec = importlib.util.spec_from_file_location("post_explore", Path(__file__).parents[1] / "scripts/post_explore.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def target(seed, shift_a, shift_b, n=120):
    r = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    s = {k: y * d + r.normal(size=(3, n)) for k, d in (("a", shift_a), ("b", shift_b))}
    return E.Tgt(y, [f"g{i // 2}" for i in range(n)], s)


def test_auc_matches_sklearn_with_ties():
    r = np.random.default_rng(0)
    y, s = r.integers(0, 2, 200), r.integers(0, 10, 200)
    assert E.auc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert np.isnan(E.auc(np.ones(3), np.arange(3)))


def test_gap_is_the_mean_over_targets_and_lies_in_its_interval():
    tg = [target(1, 2.0, 1.0), target(2, 1.5, 1.0)]
    est, lo, hi = E.bca(tg, E.gap("a", "b"), n_boot=200)
    want = np.mean([roc_auc_score(t.y, t.s["a"].mean(0)) - roc_auc_score(t.y, t.s["b"].mean(0)) for t in tg])
    assert est == pytest.approx(want)
    assert lo < est < hi


def test_identical_models_have_zero_gap():
    t = target(3, 1.0, 1.0)
    t.s["b"] = t.s["a"].copy()
    assert E.auc(t.y, t.s["a"].mean(0)) - E.auc(t.y, t.s["b"].mean(0)) == 0
