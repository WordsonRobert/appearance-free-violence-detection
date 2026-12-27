import math

import numpy as np
import pytest

from vio.eval import metrics as M


def test_hand_checked_confusion():
    # 10 clips, threshold 0.5. Hand-derived: TP=3 TN=4 FP=1 FN=2.
    y = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.6, 0.4, 0.1, 0.7, 0.3, 0.2, 0.2, 0.0]
    r = M.compute_all(y, s, 0.5)
    assert (r["tp"], r["tn"], r["fp"], r["fn"]) == (3, 4, 1, 2)
    assert r["n"] == 10
    assert r["accuracy"] == pytest.approx(7 / 10)
    assert r["precision"] == pytest.approx(3 / 4)
    assert r["recall"] == pytest.approx(3 / 5)
    assert r["specificity"] == pytest.approx(4 / 5)
    assert r["f1"] == pytest.approx(2 * 3 / (2 * 3 + 1 + 2))
    assert r["mcc"] == pytest.approx((3 * 4 - 1 * 2) / math.sqrt(4 * 5 * 5 * 6))
    assert r["balanced_accuracy"] == pytest.approx(0.7)


def test_original_paper_cm_is_internally_consistent_only_as_arithmetic():
    # The old README CM (TN=154 FP=46 FN=26 TP=174): derived metrics must follow arithmetic.
    cm = M.Confusion(tp=174, tn=154, fp=46, fn=26)
    d = M.from_confusion(cm)
    assert cm.n == 400
    assert d["accuracy"] == pytest.approx(328 / 400)  # 0.82, not the 0.76 the README claims
    assert d["precision"] == pytest.approx(174 / 220)


def test_threshold_boundary_is_inclusive():
    assert M.confusion([1, 0], [0.5, 0.5], 0.5) == M.Confusion(tp=1, tn=0, fp=1, fn=0)


def test_auroc_ties_and_known_values():
    assert M.auroc([0, 1], [0.2, 0.8]) == 1.0
    assert M.auroc([0, 1], [0.8, 0.2]) == 0.0
    assert M.auroc([0, 1], [0.5, 0.5]) == 0.5
    assert math.isnan(M.auroc([1, 1], [0.1, 0.2]))


def test_against_sklearn_random():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(5, 300))
        y = rng.integers(0, 2, n)
        if y.min() == y.max():
            continue
        s = np.round(rng.random(n), 2)  # induce ties
        assert M.auroc(y, s) == pytest.approx(sk.roc_auc_score(y, s), abs=1e-12)
        assert M.average_precision(y, s) == pytest.approx(sk.average_precision_score(y, s), abs=1e-12)
        assert M.brier(y, s) == pytest.approx(sk.brier_score_loss(y, s), abs=1e-12)
        r = M.compute_all(y, s, 0.5)
        assert r["mcc"] == pytest.approx(sk.matthews_corrcoef(y, s >= 0.5), abs=1e-12)
        assert r["accuracy"] == pytest.approx((r["tp"] + r["tn"]) / r["n"])
        assert r["tp"] + r["tn"] + r["fp"] + r["fn"] == n


def test_ece_perfect_and_worst():
    y = np.array([0] * 50 + [1] * 50)
    assert M.ece_equal_mass(y, y.astype(float)) == 0.0
    assert M.ece_equal_mass(y, 1 - y.astype(float), n_bins=2) == pytest.approx(1.0)


def test_input_validation():
    with pytest.raises(ValueError):
        M.compute_all([0, 2], [0.1, 0.2], 0.5)
    with pytest.raises(ValueError):
        M.compute_all([0, 1], [0.1, float("nan")], 0.5)
