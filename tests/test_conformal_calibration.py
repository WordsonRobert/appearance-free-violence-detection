import numpy as np
import pytest

from vio.stats import calibration as Cal
from vio.stats import conformal as C


def test_alpha_targets_in_sap():
    assert C.alpha_for_alarms(1) == pytest.approx(0.0014, abs=1e-4)
    assert C.alpha_for_alarms(5) == pytest.approx(0.0069, abs=1e-4)


def test_crc_needs_enough_negatives():
    rng = np.random.default_rng(0)
    assert C.crc_threshold(rng.random(500), 1 / 720) == float("inf")
    assert np.isfinite(C.crc_threshold(rng.random(3000), 1 / 720))


def test_crc_controls_expected_fpr():
    rng = np.random.default_rng(1)
    alpha, fprs = 0.01, []
    for _ in range(400):
        cal = rng.normal(size=1000)
        test = rng.normal(size=5000)
        fprs.append(C.realized_fpr(test, C.crc_threshold(cal, alpha)))
    assert np.mean(fprs) <= alpha * 1.05


def test_rcps_is_more_conservative():
    rng = np.random.default_rng(2)
    cal = rng.normal(size=3000)
    assert C.rcps_threshold(cal, 0.01, 0.1) >= C.crc_threshold(cal, 0.01)


def test_temperature_recovers_scale():
    rng = np.random.default_rng(3)
    true_logit = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-true_logit))).astype(int)
    t = Cal.fit_temperature(true_logit * 3.0, y)  # overconfident by x3
    assert t == pytest.approx(3.0, rel=0.08)


def test_balanced_accuracy_threshold():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.65, 0.8, 0.9])
    assert Cal.balanced_accuracy_threshold(y, p) == pytest.approx(0.625)  # SAP §8: midpoint of 0.6 and 0.65


def test_balanced_accuracy_threshold_tie_closest_to_half():
    # perfect separation at midpoints 0.25 and (after a gap) none better: ties between equal-BA midpoints
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.3, 0.7, 0.9])  # midpoints 0.2 (BA .75), 0.5 (BA .5), 0.8 (BA .75) -> tie .2 vs .8
    assert Cal.balanced_accuracy_threshold(y, p) == pytest.approx(0.2)  # |0.2-0.5| == |0.8-0.5| -> smaller
    assert Cal.balanced_accuracy_threshold(np.array([0, 1]), np.array([0.4, 0.4])) == 0.5


def test_rcps_zero_exceedance_threshold_is_finite():
    from vio.stats import conformal as Cf
    neg = np.linspace(0, 1, 2030)  # n large enough for alpha = 1/720 with zero exceedances (n >= 1657)
    lam = Cf.rcps_threshold(neg, 1 / 720, 0.1)
    assert np.isfinite(lam) and lam > neg.max() and Cf.realized_fpr(neg, lam) == 0.0
    assert not np.isfinite(Cf.rcps_threshold(neg[:1500], 1 / 720, 0.1))  # n too small -> not attainable
