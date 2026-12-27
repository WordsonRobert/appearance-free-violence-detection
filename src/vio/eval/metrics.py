"""THE metrics module. Every reported metric is computed here, from per-clip predictions.

Conventions: label 1 = violent (positive), 0 = non-violent. `score` = P(violent) in [0, 1]
(or any monotone score for rank metrics). Hard predictions are `score >= threshold`, and
the threshold is always supplied by the caller (chosen on validation, never on test).
Confusion matrix and every threshold-dependent metric come from the same `confusion` call.
Undefined ratios (0/0) are returned as NaN, never silently as 0.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

ECE_BINS = 15


@dataclass(frozen=True)
class Confusion:
    tp: int
    tn: int
    fp: int
    fn: int

    @property
    def n(self) -> int:
        return self.tp + self.tn + self.fp + self.fn


def _as_arrays(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s):
        raise ValueError("y and score must be 1-D and equal length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0/1")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    return y.astype(np.int64), s


def confusion(y, score, threshold: float) -> Confusion:
    y, s = _as_arrays(y, score)
    p = (s >= threshold).astype(np.int64)
    return Confusion(
        tp=int(((p == 1) & (y == 1)).sum()),
        tn=int(((p == 0) & (y == 0)).sum()),
        fp=int(((p == 1) & (y == 0)).sum()),
        fn=int(((p == 0) & (y == 1)).sum()),
    )


def _div(a: float, b: float) -> float:
    return a / b if b else math.nan


def from_confusion(cm: Confusion) -> dict[str, float]:
    tp, tn, fp, fn = cm.tp, cm.tn, cm.fp, cm.fn
    prec = _div(tp, tp + fp)
    rec = _div(tp, tp + fn)
    spec = _div(tn, tn + fp)
    f1 = _div(2 * tp, 2 * tp + fp + fn)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = _div(tp * tn - fp * fn, denom)
    return {
        "accuracy": _div(tp + tn, cm.n),
        "balanced_accuracy": (rec + spec) / 2 if not (math.isnan(rec) or math.isnan(spec)) else math.nan,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f1": f1,
        "mcc": mcc,
        "fpr": _div(fp, fp + tn),
    }


def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def auroc(y, score) -> float:
    """Mann-Whitney AUROC with average ranks for ties (= P(s+ > s-) + 0.5 P(tie))."""
    y, s = _as_arrays(y, score)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return math.nan
    r = _rankdata_avg(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def average_precision(y, score) -> float:
    """AP = sum_k (R_k - R_{k-1}) P_k over distinct thresholds (sklearn definition)."""
    y, s = _as_arrays(y, score)
    n1 = int(y.sum())
    if n1 == 0:
        return math.nan
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tps = np.cumsum(ys)
    fps = np.cumsum(1 - ys)
    last = np.r_[np.where(np.diff(ss))[0], len(ss) - 1]  # last index of each distinct score
    tp, fp = tps[last], fps[last]
    prec = tp / (tp + fp)
    rec = tp / n1
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def brier(y, prob) -> float:
    y, p = _as_arrays(y, prob)
    if (p < 0).any() or (p > 1).any():
        raise ValueError("brier needs probabilities")
    return float(np.mean((p - y) ** 2))


def ece_equal_mass(y, prob, n_bins: int = ECE_BINS) -> float:
    """Expected calibration error of P(violent), equal-mass bins (np.array_split of the
    probability-sorted clips into n_bins contiguous chunks)."""
    y, p = _as_arrays(y, prob)
    if (p < 0).any() or (p > 1).any():
        raise ValueError("ece needs probabilities")
    order = np.argsort(p, kind="mergesort")
    tot = 0.0
    for idx in np.array_split(order, min(n_bins, len(p))):
        if len(idx):
            tot += len(idx) * abs(y[idx].mean() - p[idx].mean())
    return float(tot / len(p))


def compute_all(y, prob, threshold: float) -> dict:
    """One call -> confusion matrix + every metric. Used by every table and test."""
    y_arr, p_arr = _as_arrays(y, prob)
    cm = confusion(y_arr, p_arr, threshold)
    if cm.n != len(y_arr):
        raise AssertionError("confusion total != number of clips")
    out = {"n": cm.n, "n_pos": int(y_arr.sum()), "n_neg": int((1 - y_arr).sum()),
           "threshold": float(threshold), **asdict(cm), **from_confusion(cm)}
    out["auroc"] = auroc(y_arr, p_arr)
    out["auprc"] = average_precision(y_arr, p_arr)
    if ((p_arr >= 0) & (p_arr <= 1)).all():
        out["brier"] = brier(y_arr, p_arr)
        out["ece15"] = ece_equal_mass(y_arr, p_arr)
    return out
