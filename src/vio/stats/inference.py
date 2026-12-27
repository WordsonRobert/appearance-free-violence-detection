"""Frequentist tests used by the SAP. All operate on per-clip predictions / per-fold metrics.

- delong(): paired DeLong test for two correlated AUROCs (Sun & Xu 2014 fast algorithm).
- mcnemar_exact(): exact binomial McNemar on discordant hard predictions.
- nadeau_bengio_t(): corrected resampled t-test for repeated CV (variance factor 1/J + n_te/n_tr).
- hanley_mcneil_se(): AUROC SE used in the a-priori MDE section of the SAP.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def _delong_components(y: np.ndarray, scores: np.ndarray):
    """scores: [k, n]. Returns aucs [k] and covariance [k, k]."""
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(np.concatenate([pos[r], neg[r]])) for r in range(k)])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def delong(y, score_a, score_b) -> dict:
    """Two-sided paired DeLong test of AUROC(a) - AUROC(b)."""
    y = np.asarray(y).astype(int)
    s = np.vstack([np.asarray(score_a, float), np.asarray(score_b, float)])
    aucs, cov = _delong_components(y, s)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = math.sqrt(max(var, 0.0))
    z = diff / se if se > 0 else (0.0 if diff == 0 else math.copysign(math.inf, diff))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": float(diff), "se": se,
            "z": float(z), "p_two_sided": float(2 * stats.norm.sf(abs(z))),
            "p_one_sided_a_gt_b": float(stats.norm.sf(z))}


def delong_se(y, score) -> float:
    y = np.asarray(y).astype(int)
    _, cov = _delong_components(y, np.asarray(score, float)[None, :])
    return float(math.sqrt(cov[0, 0]))


def mcnemar_exact(correct_a, correct_b) -> dict:
    a = np.asarray(correct_a, bool)
    b = np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())  # a right, b wrong
    n10 = int((~a & b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(n01, n10), n, 0.5)))
    return {"a_only": n01, "b_only": n10, "discordant": n, "psi": n / len(a), "p_two_sided": p}


def nadeau_bengio_t(diffs, n_train: int, n_test: int) -> dict:
    """Corrected resampled t-test over J = len(diffs) train/test resamples."""
    d = np.asarray(diffs, float)
    j = len(d)
    var = d.var(ddof=1)
    se = math.sqrt((1.0 / j + n_test / n_train) * var)
    t = d.mean() / se if se > 0 else 0.0
    return {"mean": float(d.mean()), "t": float(t), "df": j - 1,
            "p_two_sided": float(2 * stats.t.sf(abs(t), j - 1))}


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    v = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return math.sqrt(v)
