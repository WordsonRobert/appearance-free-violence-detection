"""Hierarchical bootstrap for seed-averaged metrics (SAP §6).

Level 1: resample clips, stratified by class, in whole dedup groups (cluster bootstrap).
Level 2: resample seeds (with replacement) within each model.
The statistic is computed on the seed-averaged score of the resampled seeds.
CIs: percentile and BCa (jackknife over groups for the acceleration).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats


def _group_index(groups: np.ndarray, labels: np.ndarray):
    """Per class: list of index arrays, one per group (a group is assigned to its majority class)."""
    out = {}
    uniq = np.unique(groups)
    for g in uniq:
        idx = np.where(groups == g)[0]
        c = int(round(labels[idx].mean()))
        out.setdefault(c, []).append(idx)
    return out


def hierarchical_bootstrap(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    stat: Callable[[np.ndarray, dict[str, np.ndarray]], float],
    groups: np.ndarray | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """scores: model -> array [n_seeds, n_clips]. stat(y_sub, {model: mean_score_sub}) -> float."""
    y = np.asarray(y).astype(int)
    n = len(y)
    groups = np.arange(n) if groups is None else np.asarray(groups)
    rng = np.random.default_rng(seed)
    by_class = _group_index(groups, y)
    full = stat(y, {m: s.mean(axis=0) for m, s in scores.items()})
    boots = np.empty(n_boot)
    for b in range(n_boot):
        parts = []
        for c, glist in by_class.items():
            pick = rng.integers(0, len(glist), len(glist))
            parts.extend(glist[i] for i in pick)
        idx = np.concatenate(parts)
        means = {}
        for m, s in scores.items():
            sidx = rng.integers(0, s.shape[0], s.shape[0])
            means[m] = s[sidx][:, idx].mean(axis=0)
        boots[b] = stat(y[idx], means)
    boots = boots[np.isfinite(boots)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    # BCa: bias correction + jackknife acceleration over groups
    z0 = stats.norm.ppf(np.clip((boots < full).mean() + 0.5 * (boots == full).mean(), 1e-6, 1 - 1e-6))
    uniq = np.unique(groups)
    jack = []
    for g in uniq:
        keep = groups != g
        jack.append(stat(y[keep], {m: s.mean(axis=0)[keep] for m, s in scores.items()}))
    jack = np.asarray(jack)
    jm = jack.mean()
    num = ((jm - jack) ** 3).sum()
    den = 6.0 * (((jm - jack) ** 2).sum() ** 1.5)
    a = num / den if den > 0 else 0.0
    za = stats.norm.ppf([alpha / 2, 1 - alpha / 2])
    adj = stats.norm.cdf(z0 + (z0 + za) / (1 - a * (z0 + za)))
    bca = np.quantile(boots, adj)
    return {"estimate": float(full), "pct_ci": (float(lo), float(hi)),
            "bca_ci": (float(bca[0]), float(bca[1])), "n_boot": int(len(boots)),
            "boot_sd": float(boots.std(ddof=1))}
