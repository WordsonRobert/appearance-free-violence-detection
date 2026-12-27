"""Person-object features for CIGN-3D (v2 §B1 person-object edges; D-030 correction, D-031).

Objects: COCO baseball bat (34), knife (43), bottle (39), chair (56) at detector conf >= OBJ_CONF, from the
detector cache (all classes kept). For each person-graph slot (same selection and T frames as build_clip) and
each class: the minimum distance from the person's wrists (pose score >= 0.3) to any object box of that class in
the same frame (0 inside the box), divided by the person's box height and clamped to DMAX (DMAX also when no object
or no wrist), and its per-second backward difference (negative = hand closing on the object). The object edges
are aggregated per person (nearest object per class) so that they enter the graph as node attributes.
Output per clip: ([T, K, 8] = 4 distances | 4 closing speeds, zero for absent slots; ok [T, K] slot present).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vio.extract.frames import sample_indices

OBJ_CLASSES = {"bat": 34, "knife": 43, "bottle": 39, "chair": 56}
OBJ_CONF = 0.3
DMAX = 3.0
WRISTS = [9, 10]
N_OBJ = 2 * len(OBJ_CLASSES)


def _point_box_dist(p: np.ndarray, b: np.ndarray) -> np.ndarray:
    """p [P, 2], b [O, 4] (x1, y1, x2, y2) -> [P, O] Euclidean distance (0 inside)."""
    dx = np.maximum(np.maximum(b[None, :, 0] - p[:, None, 0], 0), p[:, None, 0] - b[None, :, 2])
    dy = np.maximum(np.maximum(b[None, :, 1] - p[:, None, 1], 0), p[:, None, 1] - b[None, :, 3])
    return np.hypot(dx, dy)


def object_features(info: dict, track: pd.DataFrame, pose: dict | None, det: pd.DataFrame,
                    t_len: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    sampled = np.asarray(info["frame_idx"])
    sel = sampled[sample_indices(len(sampled), t_len)]
    fps = float(info.get("fps") or 0) or 25.0
    tsec = np.arange(t_len, dtype=np.float64) / fps
    tsec[:len(sel)] = sel / fps
    dist = np.full((t_len, k, len(OBJ_CLASSES)), DMAX, np.float32)
    ok = np.zeros((t_len, k), bool)
    tr = track[(track.track_id >= 0) & track.frame_idx.isin(sel)]
    if len(tr):
        score = tr.groupby("track_id").conf.sum().sort_values(ascending=False, kind="stable")
        ids = list(score.index[:k])
        tr = tr[tr.track_id.isin(ids)]
        tr = tr.sort_values("conf", ascending=False, kind="stable").drop_duplicates(["frame_idx", "track_id"])
        fpos = {int(f): i for i, f in enumerate(sel)}
        slot = {tid: j for j, tid in enumerate(ids)}
        prow = {int(r): i for i, r in enumerate(pose["det_row"])} if pose is not None and len(pose["det_row"]) else {}
        obj = det[det.cls.isin(list(OBJ_CLASSES.values())) & (det.conf >= OBJ_CONF) & det.frame_idx.isin(sel)]
        byf = {int(f): g for f, g in obj.groupby("frame_idx")}
        for r in tr.itertuples(index=False):
            ti, j = fpos[int(r.frame_idx)], slot[int(r.track_id)]
            ok[ti, j] = True
            pi = prow.get(int(r.det_row))
            g = byf.get(int(r.frame_idx))
            if pi is None or g is None:
                continue
            sc = pose["scores"][pi][WRISTS]
            wr = pose["kpts"][pi][WRISTS][sc >= 0.3].astype(np.float32)
            if len(wr) == 0:
                continue
            h = max(float(r.y2 - r.y1), 1e-3)
            for c, cid in enumerate(OBJ_CLASSES.values()):
                b = g[g.cls == cid][["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
                if len(b):
                    dist[ti, j, c] = min(DMAX, float(_point_box_dist(wr, b).min()) / h)
    dt = np.diff(tsec)
    dt = np.where(dt > 1e-6, dt, np.nan)
    both = ok[1:] & ok[:-1]
    v = (dist[1:] - dist[:-1]) / dt[:, None, None]
    v = np.where(both[..., None] & np.isfinite(v), v, 0.0)
    vel = np.concatenate([np.zeros_like(dist[:1]), v], 0)
    out = np.concatenate([dist, vel], -1) * ok[..., None]
    return np.clip(out, -1e4, 1e4).astype(np.float32), ok
