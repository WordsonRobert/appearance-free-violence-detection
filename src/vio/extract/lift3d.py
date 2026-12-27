"""MotionBERT (DSTformer, MB_ft_h36m_global_lite) 2D->3D lifting per person-graph track slot.

Slots use exactly the selection of vio.graphs.person_graph.build_clip (same frames, same top-K tracks by summed
confidence, same order), so the 3D features align column-for-column with the graph_pg cache.

Per slot we lift the COCO-17 track sequence (converted to H36M-17) over the T sampled frames. Missing frames are
linearly interpolated in 2D with confidence 0 (MotionBERT treats conf 0 as missing), the sequence is normalised with
MotionBERT's crop_scale ([-1, 1] over the track's valid joints), and flip test-time augmentation is averaged as in
the authors' infer_wild.py. Outputs: canonical root-relative 3D joints divided by the slot's 3D body height, the root
trajectory relative to the first valid frame (same units), and the frozen DSTformer representation (mean over
joints, 512-d) for rung L8.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from vio.graphs.person_graph import sample_indices

MB_COMMIT = "705d3a95354db8bdb696b3492e47a3b5537174ff"
MB_HF_REPO = "walterzhu/MotionBERT"
MB_HF_REV = "370a9196aa3c89198b134c82476143b01c0fb32c"
MB_CKPT = "checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin"
MB_CKPT_SHA256 = "9811155371db4ca5d20f31a36a232d41012e12e1333882888a564d741861148f"
MB_ARCH = {"dim_feat": 256, "dim_rep": 512, "depth": 5, "num_heads": 8, "mlp_ratio": 4, "maxlen": 243,
           "num_joints": 17}

# H36M-17 order: 0 root, 1 RHip, 2 RKnee, 3 RAnkle, 4 LHip, 5 LKnee, 6 LAnkle, 7 spine, 8 thorax, 9 nose,
# 10 head, 11 LShoulder, 12 LElbow, 13 LWrist, 14 RShoulder, 15 RElbow, 16 RWrist
_DIRECT = {1: 12, 2: 14, 3: 16, 4: 11, 5: 13, 6: 15, 9: 0, 11: 5, 12: 7, 13: 9, 14: 6, 15: 8, 16: 10}


def coco2h36m(x: np.ndarray) -> np.ndarray:
    """x [..., 17, C] in COCO-17 order -> [..., 17, C] in H36M-17 order (C may include a confidence channel)."""
    y = np.zeros_like(x)
    for h, c in _DIRECT.items():
        y[..., h, :] = x[..., c, :]
    y[..., 0, :] = (x[..., 11, :] + x[..., 12, :]) / 2   # pelvis = mid-hips
    y[..., 8, :] = (x[..., 5, :] + x[..., 6, :]) / 2     # thorax = mid-shoulders
    y[..., 7, :] = (y[..., 0, :] + y[..., 8, :]) / 2     # spine
    y[..., 10, :] = (x[..., 1, :] + x[..., 2, :]) / 2    # head = mid-eyes
    return y


def slot_pose2d(info: dict, track: pd.DataFrame, pose: dict | None, t_len: int, k: int):
    """Returns kp [t_len, k, 17, 2] pixels, sc [t_len, k, 17], has_pose [t_len, k] bool, nmask [t_len, k] bool."""
    from vio.graphs.person_graph import BODY
    sampled = np.asarray(info["frame_idx"])
    sel = sampled[sample_indices(len(sampled), t_len)]
    kp = np.zeros((t_len, k, 17, 2), np.float32)
    sc = np.zeros((t_len, k, 17), np.float32)
    hp = np.zeros((t_len, k), bool)
    nm = np.zeros((t_len, k), bool)
    tr = track[(track.track_id >= 0) & track.frame_idx.isin(sel)]
    if len(tr) == 0:
        return kp, sc, hp, nm
    score = tr.groupby("track_id").conf.sum().sort_values(ascending=False, kind="stable")
    ids = list(score.index[:k])
    tr = tr[tr.track_id.isin(ids)]
    tr = tr.sort_values("conf", ascending=False, kind="stable").drop_duplicates(["frame_idx", "track_id"])
    fpos = {int(f): i for i, f in enumerate(sel)}
    slot = {tid: j for j, tid in enumerate(ids)}
    prow = {int(r): i for i, r in enumerate(pose["det_row"])} if pose is not None and len(pose["det_row"]) else {}
    for r in tr.itertuples(index=False):
        ti, j = fpos[int(r.frame_idx)], slot[int(r.track_id)]
        nm[ti, j] = True
        pi = prow.get(int(r.det_row))
        if pi is not None:
            kp[ti, j] = pose["kpts"][pi][BODY].astype(np.float32)
            sc[ti, j] = pose["scores"][pi][BODY].astype(np.float32)
            hp[ti, j] = True
    return kp, sc, hp, nm


def sample_times(info: dict, t_len: int) -> np.ndarray:
    """Seconds of the T sampled frames, exactly as person_graph.build_clip computes tsec (padding: index / fps)."""
    sampled = np.asarray(info["frame_idx"])
    sel = sampled[sample_indices(len(sampled), t_len)]
    fps = float(info.get("fps") or 0) or 25.0
    t = np.arange(t_len, dtype=np.float64) / fps
    t[:len(sel)] = sel / fps
    return t


def prep_sequence(kp: np.ndarray, sc: np.ndarray, ok: np.ndarray) -> np.ndarray | None:
    """One slot: kp [T, 17, 2] COCO pixels, sc [T, 17], ok [T] -> MotionBERT input [T, 17, 3] (H36M, [-1, 1]).
    Frames without pose are interpolated (hold at the ends) and get confidence 0. None if no frame has pose."""
    T = len(ok)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return None
    x = np.concatenate([kp, sc[..., None]], -1).astype(np.float64)
    full = np.empty_like(x)
    t = np.arange(T)
    for jj in range(17):
        for c in range(2):
            full[:, jj, c] = np.interp(t, idx, x[idx, jj, c])
    full[:, :, 2] = np.where(ok[:, None], x[:, :, 2], 0.0)
    h = coco2h36m(full)
    # MotionBERT crop_scale (scale_range [1, 1]) over joints with conf != 0
    v = h[h[..., 2] != 0][:, :2]
    if len(v) < 4:
        return None
    xmin, ymin = v.min(0)
    xmax, ymax = v.max(0)
    s = max(xmax - xmin, ymax - ymin)
    if s == 0:
        return None
    out = h.copy()
    out[..., :2] = (h[..., :2] - [(xmin + xmax - s) / 2, (ymin + ymax - s) / 2]) / s
    out[..., :2] = (out[..., :2] - 0.5) * 2
    return np.clip(out, -1, 1).astype(np.float32)


FLIP_L = [4, 5, 6, 11, 12, 13]
FLIP_R = [1, 2, 3, 14, 15, 16]


def flip(x):
    y = x.clone()
    y[..., 0] *= -1
    y[..., FLIP_L + FLIP_R, :] = y[..., FLIP_R + FLIP_L, :]
    return y


def load_model(mb_root: Path, ckpt: Path, device: str = "cuda"):
    import torch
    import torch.nn as nn
    sys.path.insert(0, str(mb_root))
    from lib.model.DSTformer import DSTformer  # MotionBERT repo at MB_COMMIT
    m = DSTformer(dim_in=3, dim_out=3, norm_layer=partial(nn.LayerNorm, eps=1e-6), **MB_ARCH)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model_pos"]
    m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}, strict=True)
    return m.to(device).eval()


def lift(model, x):
    """x [N, T, 17, 3] torch -> (pos3d [N, T, 17, 3], rep [N, T, 512]); flip-TTA averaged as in infer_wild.py."""
    import torch
    with torch.no_grad():
        r1 = model(x, return_rep=True)
        r2 = model(flip(x), return_rep=True)
        p = (model.head(r1) + flip(model.head(r2))) / 2
        rep = (r1.mean(2) + r2.mean(2)) / 2
    return p, rep


def canonical(p: np.ndarray, ok: np.ndarray):
    """p [T, 17, 3] -> (joints root-relative / height [T, 51], root trajectory / height [T, 3], height).
    Height = median over valid frames of head-to-mean-ankle distance in the lifted 3D."""
    root = p[:, 0:1]
    rel = p - root
    ank = (p[:, 3] + p[:, 6]) / 2
    hgt = np.linalg.norm(p[:, 10] - ank, axis=-1)
    hv = hgt[ok] if ok.any() else hgt
    H = float(np.median(hv)) if len(hv) else 1.0
    if not np.isfinite(H) or H < 1e-3:
        H = 1.0
    f0 = int(np.flatnonzero(ok)[0]) if ok.any() else 0
    traj = (p[:, 0] - p[f0, 0]) / H
    return (rel / H).reshape(len(p), -1), traj, H
