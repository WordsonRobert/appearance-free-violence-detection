import numpy as np
import pytest

from vio.eval.metrics import auroc
from vio.stats import inference as T
from vio.stats.bootstrap import hierarchical_bootstrap


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    a = y + rng.normal(0, 0.8, n)
    b = y + rng.normal(0, 1.2, n)
    return y, a, b


def test_delong_aucs_match_mann_whitney():
    y, a, b = _data()
    r = T.delong(y, a, b)
    assert r["auc_a"] == pytest.approx(auroc(y, a))
    assert r["auc_b"] == pytest.approx(auroc(y, b))


def test_delong_identical_scores():
    y, a, _ = _data()
    r = T.delong(y, a, a)
    assert r["diff"] == 0 and r["p_two_sided"] == 1.0


def test_delong_se_matches_bootstrap_roughly():
    y, a, _ = _data(400, 1)
    se = T.delong_se(y, a)
    rng = np.random.default_rng(2)
    boots = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            boots.append(auroc(y[i], a[i]))
    assert se == pytest.approx(np.std(boots), rel=0.15)


def test_delong_type1_error_under_null():
    rng = np.random.default_rng(3)
    rej = 0
    for _ in range(300):
        y = rng.integers(0, 2, 200)
        z = y + rng.normal(0, 1, 200)
        a = z + rng.normal(0, 0.5, 200)
        b = z + rng.normal(0, 0.5, 200)
        rej += T.delong(y, a, b)["p_two_sided"] < 0.05
    assert 0.02 < rej / 300 < 0.09


def test_mcnemar_exact_known():
    a = np.array([1] * 10 + [0] * 2 + [1] * 50, bool)
    b = np.array([0] * 10 + [1] * 2 + [1] * 50, bool)
    r = T.mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"]) == (10, 2)
    from scipy.stats import binomtest
    assert r["p_two_sided"] == pytest.approx(binomtest(2, 12, 0.5).pvalue)


def test_nadeau_bengio_wider_than_naive():
    d = np.array([0.02, 0.01, 0.03, 0.0, 0.02, 0.015, 0.025, 0.01, 0.02, 0.03])
    r = T.nadeau_bengio_t(d, n_train=1600, n_test=400)
    naive = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    assert abs(r["t"]) < abs(naive)


def test_hanley_mcneil_values_in_sap():
    assert T.hanley_mcneil_se(0.90, 200, 200) == pytest.approx(0.0159, abs=2e-4)
    assert T.hanley_mcneil_se(0.95, 200, 200) == pytest.approx(0.0113, abs=2e-4)


def test_hierarchical_bootstrap_contains_truth_and_groups():
    y, a, _ = _data(200, 4)
    rng = np.random.default_rng(5)
    scores = {"m": np.stack([a + rng.normal(0, 0.1, len(a)) for _ in range(5)])}
    groups = np.arange(len(y)) // 2
    r = hierarchical_bootstrap(y, scores, lambda yy, s: auroc(yy, s["m"]), groups=groups, n_boot=500, seed=0)
    lo, hi = r["pct_ci"]
    assert lo < r["estimate"] < hi
    assert r["bca_ci"][0] < r["bca_ci"][1]
