"""Confirmatory contrast machinery for SAP §5-§6 (H1: mean over LODO targets; H2: single dataset).

A target t has labels y_t [n_t], dedup groups g_t [n_t] and per-model score matrices [n_seeds, n_t].
Statistic: mean over targets of AUROC(A, seed-averaged) - AUROC(B, seed-averaged).
- hierarchical bootstrap: per target, clips resampled within class in whole dedup groups, then seeds within model;
  targets resampled independently; BCa with jackknife over (target, group) units.
- paired permutation: per clip, swap A/B seed-averaged scores with probability 1/2 (all targets jointly).
- DeLong per target on seed-averaged scores; Stouffer combination (equal weights) for the multi-target check.
Decision helpers return the one-sided bound used by the pre-registered rule; the rule itself is applied by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ..eval.metrics import auroc
from .bootstrap import _group_index
from .inference import delong


@dataclass
class Target:
    name: str
    y: np.ndarray
    groups: np.ndarray
    a: np.ndarray  # [seeds_a, n]
    b: np.ndarray  # [seeds_b, n]


def _diff(y, sa, sb):
    return auroc(y, sa) - auroc(y, sb)


def statistic(targets: list[Target]) -> float:
    return float(np.mean([_diff(t.y, t.a.mean(0), t.b.mean(0)) for t in targets]))


def bootstrap(targets: list[Target], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    idx_by = [_group_index(np.asarray(t.groups), np.asarray(t.y).astype(int)) for t in targets]
    full = statistic(targets)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        d = []
        for t, by in zip(targets, idx_by):
            parts = []
            for _, gl in sorted(by.items()):
                parts.extend(gl[i] for i in rng.integers(0, len(gl), len(gl)))
            ix = np.concatenate(parts)
            sa = t.a[rng.integers(0, t.a.shape[0], t.a.shape[0])][:, ix].mean(0)
            sb = t.b[rng.integers(0, t.b.shape[0], t.b.shape[0])][:, ix].mean(0)
            d.append(_diff(t.y[ix], sa, sb))
        boots[b] = np.mean(d)
    boots = boots[np.isfinite(boots)]
    z0 = stats.norm.ppf(np.clip((boots < full).mean() + 0.5 * (boots == full).mean(), 1e-6, 1 - 1e-6))
    jack = []  # leave one (target, group) unit out
    for k, t in enumerate(targets):
        ma, mb = t.a.mean(0), t.b.mean(0)
        base = [_diff(u.y, u.a.mean(0), u.b.mean(0)) for u in targets]
        for g in np.unique(t.groups):
            keep = t.groups != g
            dk = list(base)
            dk[k] = _diff(t.y[keep], ma[keep], mb[keep])
            jack.append(np.mean(dk))
    jack = np.asarray(jack)
    jm = jack.mean()
    den = 6.0 * (((jm - jack) ** 2).sum() ** 1.5)
    acc = ((jm - jack) ** 3).sum() / den if den > 0 else 0.0
    za = stats.norm.ppf([alpha / 2, 1 - alpha / 2])
    pct = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    with np.errstate(all="ignore"):
        adj = stats.norm.cdf(z0 + (z0 + za) / (1 - acc * (z0 + za)))
    lo_ok = 1.0 / len(boots)
    # A-002: pre-declared fallback to percentile when the BCa adjustment degenerates
    degenerate = (not np.isfinite(acc) or not np.isfinite(z0) or abs(acc) >= 0.5 or not np.all(np.isfinite(adj))
                  or adj[0] < lo_ok or adj[1] > 1 - lo_ok)
    ci = pct if degenerate else np.quantile(boots, adj)
    return {"estimate": full, "ci": [float(ci[0]), float(ci[1])], "ci_method": "percentile" if degenerate else "bca",
            "bca_acceleration": float(acc), "bca_z0": float(z0),
            "pct_ci": [float(x) for x in pct],
            "one_sided_lower": float(ci[0]), "p_boot_one_sided": float((boots <= 0).mean()),
            "n_boot": int(len(boots)), "alpha_two_sided": alpha}


def permutation(targets: list[Target], n_perm: int = 10_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    full = statistic(targets)
    ma = [t.a.mean(0) for t in targets]
    mb = [t.b.mean(0) for t in targets]
    ge = 0
    for _ in range(n_perm):
        d = []
        for t, a, b in zip(targets, ma, mb):
            sw = rng.random(len(t.y)) < 0.5
            d.append(_diff(t.y, np.where(sw, b, a), np.where(sw, a, b)))
        ge += np.mean(d) >= full
    return {"estimate": full, "p_one_sided": float((ge + 1) / (n_perm + 1)), "n_perm": n_perm}


def delong_combined(targets: list[Target]) -> dict:
    per, z = {}, []
    for t in targets:
        r = delong(t.y, t.a.mean(0), t.b.mean(0))
        per[t.name] = r
        z.append(r["z"])
    zc = float(np.sum(z) / np.sqrt(len(z)))
    return {"per_target": per, "stouffer_z": zc, "p_one_sided": float(stats.norm.sf(zc))}
