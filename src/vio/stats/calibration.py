"""Temperature scaling fitted on source validation only (SAP §8), and the threshold rule."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def _nll(t: float, logits: np.ndarray, y: np.ndarray) -> float:
    z = logits / t
    # binary logits: log(1 + exp(-z)) for y=1, log(1 + exp(z)) for y=0, numerically stable
    return float(np.mean(np.logaddexp(0.0, np.where(y == 1, -z, z))))


def fit_temperature(val_logits, val_y) -> float:
    logits = np.asarray(val_logits, float)
    y = np.asarray(val_y).astype(int)
    res = minimize_scalar(_nll, bounds=(0.05, 20.0), args=(logits, y), method="bounded",
                          options={"xatol": 1e-6})
    return float(res.x)


def apply_temperature(logits, t: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, float) / t))


def balanced_accuracy_threshold(val_y, val_prob) -> float:
    """SAP §8 (frozen): on the seed-averaged validation scores, choose the threshold that maximises balanced accuracy
    among the midpoints of consecutive distinct scores (rule: score >= thr); ties -> the threshold closest to 0.5
    (then the smaller one). Fewer than two distinct scores -> 0.5."""
    y = np.asarray(val_y).astype(int)
    p = np.asarray(val_prob, float)
    u = np.unique(p)
    if len(u) < 2:
        return 0.5
    cands = (u[:-1] + u[1:]) / 2.0
    best, best_t = -1.0, None
    n1, n0 = max(y.sum(), 1), max((1 - y).sum(), 1)
    for t in cands:
        pred = p >= t
        ba = 0.5 * ((pred & (y == 1)).sum() / n1 + (~pred & (y == 0)).sum() / n0)
        if best_t is None or ba > best + 1e-12 or (abs(ba - best) <= 1e-12
                                                     and (abs(t - 0.5), t) < (abs(best_t - 0.5), best_t)):
            best, best_t = ba, t
    return float(best_t)
