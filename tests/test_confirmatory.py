import numpy as np

from vio.stats.confirmatory import Target, bootstrap, delong_combined, permutation, statistic


def _targets(effect, seed=0, k=3, n=300):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(k):
        y = rng.integers(0, 2, n)
        g = np.arange(n) // 2  # dedup pairs
        a = y[None] * (1.0 + effect) + rng.normal(0, 1, (3, n))
        b = y[None] * 1.0 + rng.normal(0, 1, (3, n))
        out.append(Target(f"t{i}", y, g, a, b))
    return out


def test_detects_effect_and_consistent_checks():
    T = _targets(0.8)
    bs = bootstrap(T, n_boot=400, seed=1)
    assert bs["estimate"] == statistic(T) > 0
    assert bs["one_sided_lower"] > 0
    assert permutation(T, n_perm=400, seed=1)["p_one_sided"] < 0.01
    assert delong_combined(T)["p_one_sided"] < 0.01


def test_null_not_rejected():
    T = _targets(0.0, seed=3)
    bs = bootstrap(T, n_boot=400, seed=2)
    assert bs["ci"][0] < 0 < bs["ci"][1]
    assert permutation(T, n_perm=400, seed=2)["p_one_sided"] > 0.02
