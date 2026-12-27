"""Gate G0: person-detection coverage (SAP §7).

G0 passes iff, for every dataset, >= 90% of clips have >= 1 person detected (COCO 0, conf >= c)
in >= 50% of their sampled frames, AND >= 90% of violent RWF clips with OPEN labels (train+val;
test labels stay sealed) have >= 2 persons in >= 50% of frames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FRAC_FRAMES = 0.5
FRAC_CLIPS = 0.9


def clip_coverage(det: pd.DataFrame, frame_idx: list[int], conf: float) -> dict:
    """Fraction of sampled frames with >=1 and >=2 persons at this confidence."""
    n = len(frame_idx)
    if n == 0:
        return {"frac_ge1": 0.0, "frac_ge2": 0.0, "n_frames": 0}
    p = det[(det.cls == 0) & (det.conf >= conf)]
    per = p.groupby("frame_idx").size().reindex(frame_idx, fill_value=0).to_numpy()
    return {"frac_ge1": float((per >= 1).mean()), "frac_ge2": float((per >= 2).mean()), "n_frames": n}


def g0_decision(cov: pd.DataFrame) -> dict:
    """cov columns: dataset, clip_id, frac_ge1, frac_ge2, label (−1 = sealed)."""
    out = {"per_dataset_ge1": {}, "passes": True}
    for ds, g in cov.groupby("dataset"):
        r = float((g.frac_ge1 >= FRAC_FRAMES).mean())
        out["per_dataset_ge1"][ds] = {"rate": r, "n": int(len(g)), "pass": r >= FRAC_CLIPS}
        out["passes"] &= r >= FRAC_CLIPS
    v = cov[(cov.dataset == "rwf2000") & (cov.label == 1)]
    if len(v):
        r2 = float((v.frac_ge2 >= FRAC_FRAMES).mean())
        out["rwf_violent_open_ge2"] = {"rate": r2, "n": int(len(v)), "pass": r2 >= FRAC_CLIPS}
        out["passes"] &= r2 >= FRAC_CLIPS
    out["passes"] = bool(out["passes"])
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))
