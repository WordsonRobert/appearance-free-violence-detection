"""False-alarm control expressed per camera-hour (SAP §9).

Loss on a negative clip: 1{score >= lambda}. Calibration set = pooled source-domain negatives.
- crc_threshold: conformal risk control (Angelopoulos et al., ICLR 2024) for a monotone loss
  bounded by B=1: smallest lambda with (n * Rhat(lambda) + B) / (n + 1) <= alpha, which gives
  E[FPR_test] <= alpha under exchangeability.
- rcps_threshold: high-probability version — smallest lambda whose Clopper-Pearson upper
  bound (1 - delta) on the FPR is <= alpha.
- alarms_per_hour: FPR * clips per hour (720 for 5-s clips).
With 0/1 loss and alpha = 0.14% the CRC condition needs n >= 1/alpha - 1 ≈ 713 negatives just to
allow any finite threshold, hence the >= 3,000-clip negative bank.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

CLIPS_PER_HOUR_5S = 720


def _candidate_thresholds(neg: np.ndarray) -> np.ndarray:
    # alarm iff score >= lam; candidates are the distinct scores, the smallest float above the largest score (zero
    # exceedances on the bank but still alarming above it; D-052), and +inf (never alarm)
    u = np.unique(neg)
    return np.r_[u, np.nextafter(u[-1], np.inf), np.inf] if len(u) else np.array([np.inf])


def crc_threshold(neg_scores, alpha: float) -> float:
    neg = np.sort(np.asarray(neg_scores, float))
    n = len(neg)
    for lam in _candidate_thresholds(neg):
        k = n - np.searchsorted(neg, lam, side="left")  # #neg with score >= lam
        if (k + 1.0) / (n + 1.0) <= alpha:
            return float(lam)
    return float("inf")


def rcps_threshold(neg_scores, alpha: float, delta: float = 0.1) -> float:
    neg = np.sort(np.asarray(neg_scores, float))
    n = len(neg)
    for lam in _candidate_thresholds(neg):
        k = n - np.searchsorted(neg, lam, side="left")
        ucb = 1.0 if k >= n else stats.beta.ppf(1 - delta, k + 1, n - k)
        if ucb <= alpha:
            return float(lam)
    return float("inf")


def realized_fpr(neg_scores, lam: float) -> float:
    neg = np.asarray(neg_scores, float)
    return float((neg >= lam).mean())


def alarms_per_hour(fpr: float, clips_per_hour: int = CLIPS_PER_HOUR_5S) -> float:
    return fpr * clips_per_hour


def alpha_for_alarms(alarms_per_hour_target: float, clips_per_hour: int = CLIPS_PER_HOUR_5S) -> float:
    return alarms_per_hour_target / clips_per_hour
