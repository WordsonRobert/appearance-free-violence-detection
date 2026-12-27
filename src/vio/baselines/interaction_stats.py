"""Handcrafted clip-level interaction statistics for the CPU baselines (MASTER_PLAN 2.4).

Computed from the person-graph cache (same inputs as L1-L3: boxes, 17 body kpts, kinematics, pair edges).
Features are order statistics over (frame, person) or (frame, pair); missing quantities -> 0 plus presence
fractions so that empty clips are representable. No appearance.
"""

from __future__ import annotations

import numpy as np

from ..graphs.person_graph import EDGE_BLOCKS, NODE_BLOCKS, block_slices

NS = block_slices(NODE_BLOCKS)
WRISTS_ANKLES = [9, 10, 15, 16]


def _q(v: np.ndarray, qs=(0.5, 0.9, 1.0)) -> list[float]:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [0.0] * len(qs)
    return [float(np.quantile(v, q)) for q in qs]


def clip_features(node: np.ndarray, edge: np.ndarray, nmask: np.ndarray, tmask: np.ndarray) -> dict[str, float]:
    node = node.astype(np.float32)
    edge = edge.astype(np.float32)
    nm = nmask & tmask[:, None]
    nT = max(int(tmask.sum()), 1)
    cnt = nm.sum(1)
    f = {"frac_ge1": float((cnt >= 1).sum() / nT), "frac_ge2": float((cnt >= 2).sum() / nT),
         "frac_ge3": float((cnt >= 3).sum() / nT), "persons_mean": float(cnt.sum() / nT),
         "persons_max": float(cnt.max(initial=0))}
    P = node[nm]  # [n, F]
    box = P[:, NS["box"]]
    k17 = P[:, NS["kin17"]]
    pose = P[:, NS["pose17"]]
    f["det_conf_mean"] = float(box[:, 4].mean()) if len(P) else 0.0
    f["box_h_std"] = float(box[:, 3].std()) if len(P) else 0.0
    has_pose = pose[:, -1] > 0.5
    f["pose_frac"] = float(has_pose.mean()) if len(P) else 0.0
    f["pose_score_mean"] = float(pose[has_pose, 34:51].mean()) if has_pose.any() else 0.0
    sp = np.linalg.norm(k17[:, 0:2], axis=1)
    ac = np.linalg.norm(k17[:, 2:4], axis=1)
    jk = np.linalg.norm(k17[:, 4:6], axis=1)
    kv = k17[:, 6:40].reshape(-1, 17, 2)
    ka = k17[:, 40:74].reshape(-1, 17, 2)
    kspeed = np.linalg.norm(kv, axis=-1)  # [n, 17]
    kacc = np.linalg.norm(ka, axis=-1)
    for name, v in [("ctr_speed", sp), ("ctr_acc", ac), ("ctr_jerk", jk), ("kpt_speed", kspeed.mean(1) if len(P) else sp),
                    ("limb_speed", kspeed[:, WRISTS_ANKLES].max(1) if len(P) else sp),
                    ("limb_acc", kacc[:, WRISTS_ANKLES].max(1) if len(P) else sp)]:
        for q, x in zip(("p50", "p90", "max"), _q(v)):
            f[f"{name}_{q}"] = x
    pair = nm[:, :, None] & nm[:, None, :] & ~np.eye(nm.shape[1], dtype=bool)
    E = edge[pair]
    es = block_slices(EDGE_BLOCKS)
    dist = E[:, es["geo"]][:, 2] if len(E) else np.zeros(0)
    close = E[:, es["kin"]][:, 0] if len(E) else np.zeros(0)
    rv = np.linalg.norm(E[:, es["kin"]][:, 1:3], axis=1) if len(E) else np.zeros(0)
    f["pair_frac"] = float(pair.any((1, 2)).sum() / nT)
    f["dist_min"] = float(dist.min()) if len(dist) else 0.0
    f["dist_p10"] = float(np.quantile(dist, 0.1)) if len(dist) else 0.0
    f["near_frac"] = float((dist < 1.0).mean()) if len(dist) else 0.0
    f["approach_max"] = float(-close.min()) if len(close) else 0.0
    f["closing_abs_p90"] = float(np.quantile(np.abs(close), 0.9)) if len(close) else 0.0
    for q, x in zip(("p50", "p90", "max"), _q(rv)):
        f[f"relvel_{q}"] = x
    return f
