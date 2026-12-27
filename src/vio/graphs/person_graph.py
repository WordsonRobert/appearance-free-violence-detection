"""Person-track graphs for ladder rungs L1-L4 (Ladder 2.0, v2 §B2; D-021).

One cache per dataset holds every feature block; a rung is a column selection (RUNG_BLOCKS), so
L1..L4 are strictly cumulative and use identical frames, slots and normalisation.

Per clip:
  frames  : T uniformly spaced among the cached sampled frames (padded with tmask=False if fewer).
  slots   : the K ByteTrack tracks with the largest summed detection confidence over the T frames
            (untracked detections are not nodes). Slot order is by that score, so a slot is a
            track identity through time (temporal identity edges = same slot in adjacent frames).
  scale   : s = median box height of the selected tracks' boxes (fallback: frame height);
            origin = median box centre of the selected tracks. Positions are (p - origin) / s,
            so neither absolute screen position nor resolution enters (contrast L0).
Node blocks (per slot, per frame), float32 before storage as float16:
  box    [6]   cx, cy, w, h (scaled), det conf, present
  pose17 [52]  17 COCO body kpts (RTMW 0-16) relative to the box centre / box height [34], scores [17], has_pose [1]
  kin17  [108] centre vel/acc/jerk [6] + 17 body kpts absolute (scaled) vel/acc/jerk [102], units s/sec^k
  pose133x [348] remaining 116 whole-body kpts: relative xy [232] + scores [116]
  kin133x  [232] velocities of those 116 kpts
Edge blocks (per frame, receiver i, sender j):
  geo  [3] dx, dy, distance between box centres (scaled)
  kin  [3] closing speed d(dist)/dt (negative = approaching), relative velocity (dvx, dvy)
Finite differences use real timestamps (t_sec) and are 0 where either frame lacks the quantity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..extract.frames import sample_indices

T_DEFAULT = 32
K_DEFAULT = 6
BODY = np.arange(17)
EXTRA = np.arange(17, 133)

NODE_BLOCKS = {"box": 6, "pose17": 52, "kin17": 108, "pose133x": 348, "kin133x": 232}
EDGE_BLOCKS = {"geo": 3, "kin": 3}
RUNG_BLOCKS = {
    "L1": (["box"], ["geo"]),
    "L2": (["box", "pose17"], ["geo"]),
    "L3": (["box", "pose17", "kin17"], ["geo", "kin"]),
    "L4": (["box", "pose17", "kin17", "pose133x", "kin133x"], ["geo", "kin"]),
}


def block_slices(blocks: dict[str, int]) -> dict[str, slice]:
    out, o = {}, 0
    for k, n in blocks.items():
        out[k] = slice(o, o + n)
        o += n
    return out


def rung_columns(rung: str) -> tuple[np.ndarray, np.ndarray]:
    nb, eb = RUNG_BLOCKS[rung]
    ns, es = block_slices(NODE_BLOCKS), block_slices(EDGE_BLOCKS)
    return (np.concatenate([np.arange(ns[b].start, ns[b].stop) for b in nb]),
            np.concatenate([np.arange(es[b].start, es[b].stop) for b in eb]))


def _diff(x: np.ndarray, ok: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Backward difference along axis 0 (time). x [T, ...], ok [T, ...] bool, t [T] seconds."""
    d = np.zeros_like(x)
    okd = np.zeros_like(ok)
    dt = np.diff(t)
    dt = np.where(dt > 1e-6, dt, np.nan)
    both = ok[1:] & ok[:-1]
    shape = (-1,) + (1,) * (x.ndim - 1)
    v = (x[1:] - x[:-1]) / dt.reshape(shape)
    v = np.where(both & np.isfinite(v), v, 0.0)
    d[1:] = v
    okd[1:] = both & np.isfinite(dt).reshape((-1,) + (1,) * (ok.ndim - 1))
    return d, okd


def build_clip(info: dict, track: pd.DataFrame, pose: dict | None, t_len: int = T_DEFAULT, k: int = K_DEFAULT):
    """Returns node [T, K, 746] f32, edge [T, K, K, 6] f32, nmask [T, K] bool, tmask [T] bool, stats dict."""
    nfeat, efeat = sum(NODE_BLOCKS.values()), sum(EDGE_BLOCKS.values())
    sampled = np.asarray(info["frame_idx"])
    sel = sampled[sample_indices(len(sampled), t_len)]
    T = len(sel)
    node = np.zeros((t_len, k, nfeat), np.float32)
    edge = np.zeros((t_len, k, k, efeat), np.float32)
    nmask = np.zeros((t_len, k), bool)
    tmask = np.zeros(t_len, bool)
    tmask[:T] = True
    fps = float(info.get("fps") or 0) or 25.0
    tsec = np.arange(t_len, dtype=np.float64) / fps
    tsec[:T] = sel / fps
    stats = {"n_tracks_total": 0, "n_slots": 0, "scale_fallback": False}
    tr = track[(track.track_id >= 0) & track.frame_idx.isin(sel)]
    if len(tr) == 0:
        stats["scale_fallback"] = True
        return node, edge, nmask, tmask, stats
    score = tr.groupby("track_id").conf.sum().sort_values(ascending=False, kind="stable")
    stats["n_tracks_total"] = int(len(score))
    ids = list(score.index[:k])
    stats["n_slots"] = len(ids)
    tr = tr[tr.track_id.isin(ids)]
    h = (tr.y2 - tr.y1).to_numpy()
    s = float(np.median(h)) if len(h) else float(info["height"])
    if not np.isfinite(s) or s < 1.0:
        s, stats["scale_fallback"] = float(info["height"]), True
    cx_all = ((tr.x1 + tr.x2) / 2).to_numpy()
    cy_all = ((tr.y1 + tr.y2) / 2).to_numpy()
    ox, oy = float(np.median(cx_all)), float(np.median(cy_all))
    fpos = {int(f): i for i, f in enumerate(sel)}
    slot = {tid: j for j, tid in enumerate(ids)}
    kp_abs = np.zeros((t_len, k, 133, 2), np.float32)
    kp_ok = np.zeros((t_len, k, 133), bool)
    ctr = np.zeros((t_len, k, 2), np.float32)
    prow = {}
    if pose is not None and len(pose["det_row"]):
        prow = {int(r): i for i, r in enumerate(pose["det_row"])}
    ns = block_slices(NODE_BLOCKS)
    # if a track has 2 rows in one frame (should not happen), keep the higher-confidence one
    tr = tr.sort_values("conf", ascending=False, kind="stable").drop_duplicates(["frame_idx", "track_id"])
    for r in tr.itertuples(index=False):
        ti, j = fpos[int(r.frame_idx)], slot[int(r.track_id)]
        bw, bh = max(r.x2 - r.x1, 1e-3), max(r.y2 - r.y1, 1e-3)
        cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        nmask[ti, j] = True
        ctr[ti, j] = ((cx - ox) / s, (cy - oy) / s)
        node[ti, j, ns["box"]] = [(cx - ox) / s, (cy - oy) / s, bw / s, bh / s, r.conf, 1.0]
        pi = prow.get(int(r.det_row))
        if pi is not None:
            kp = pose["kpts"][pi].astype(np.float32)
            sc = pose["scores"][pi].astype(np.float32)
            rel = (kp - np.array([cx, cy], np.float32)) / bh
            node[ti, j, ns["pose17"]] = np.concatenate([rel[BODY].ravel(), sc[BODY], [1.0]])
            node[ti, j, ns["pose133x"]] = np.concatenate([rel[EXTRA].ravel(), sc[EXTRA]])
            kp_abs[ti, j] = (kp - np.array([ox, oy], np.float32)) / s
            kp_ok[ti, j] = True
    # kinematics (over the T frames, real timestamps)
    v, vok = _diff(ctr, nmask[..., None].repeat(2, -1), tsec)
    a, aok = _diff(v, vok, tsec)
    jk, _ = _diff(a, aok, tsec)
    kin17 = [v, a, jk]
    kv, kvok = _diff(kp_abs, kp_ok[..., None].repeat(2, -1), tsec)
    ka, kaok = _diff(kv, kvok, tsec)
    kj, _ = _diff(ka, kaok, tsec)
    node[..., ns["kin17"]] = np.concatenate(
        kin17 + [kv[:, :, BODY].reshape(t_len, k, -1), ka[:, :, BODY].reshape(t_len, k, -1),
                 kj[:, :, BODY].reshape(t_len, k, -1)], -1)
    node[..., ns["kin133x"]] = kv[:, :, EXTRA].reshape(t_len, k, -1)
    # edges
    dxy = ctr[:, None, :, :] - ctr[:, :, None, :]  # [T, i, j, 2] = sender j - receiver i
    dist = np.linalg.norm(dxy, axis=-1)
    pair = nmask[:, :, None] & nmask[:, None, :]
    dd, ddok = _diff(dist, pair, tsec)
    dv = v[:, None, :, :] - v[:, :, None, :]
    pv = vok[..., 0]
    dvok = pv[:, :, None] & pv[:, None, :]
    edge[..., 0:2] = dxy
    edge[..., 2] = dist
    edge[..., 3] = np.where(ddok, dd, 0.0)
    edge[..., 4:6] = np.where(dvok[..., None], dv, 0.0)
    edge *= pair[..., None]
    node *= nmask[..., None]
    return node, edge, nmask, tmask, stats


def load_clip_inputs(det_dir: Path, track_dir: Path, pose_dir: Path, clip_id: str):
    stem = clip_id.replace(":", "__")
    info = json.loads((det_dir / f"{stem}.json").read_text())
    track = pd.read_parquet(track_dir / f"{stem}.parquet")
    pf = pose_dir / f"{stem}.npz"
    pose = dict(np.load(pf)) if pf.exists() else None
    return info, track, pose
