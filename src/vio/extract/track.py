"""Stage `track`: ByteTrack (ultralytics implementation, default bytetrack.yaml parameters) run
offline on cached person detections. Adds `track_id` to every person detection row (-1 if the
row is not part of a confirmed track in that frame).

Track ids are attached to detection rows by greedy max-IoU matching (>= 0.3) between the
tracker's output boxes and that frame's detections, because the tracker outputs Kalman-filtered
boxes. The tracker's frame rate is the *effective* sampled rate (native fps x sampled/decoded),
so `track_buffer` (30 frames at 30 fps = 1 s) keeps the same meaning in seconds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

IOU_MATCH = 0.3


class _Dets:
    """Minimal stand-in for ultralytics Boxes: conf, cls, xyxy, xywh (centre), indexable."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy, self.conf, self.cls = xyxy.astype(np.float32), conf.astype(np.float32), cls.astype(np.float32)

    @property
    def xywh(self):
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _Dets(self.xyxy[idx], self.conf[idx], self.cls[idx])


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def greedy_match(iou: np.ndarray, thr: float = IOU_MATCH) -> list[tuple[int, int]]:
    pairs, used_r, used_c = [], set(), set()
    for r, c in sorted(np.argwhere(iou >= thr).tolist(), key=lambda rc: -iou[rc[0], rc[1]]):
        if r not in used_r and c not in used_c:
            pairs.append((r, c))
            used_r.add(r)
            used_c.add(c)
    return pairs


def make_tracker(effective_fps: float, cfg: dict | None = None):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    args = {"tracker_type": "bytetrack", "track_high_thresh": 0.25, "track_low_thresh": 0.1,
            "new_track_thresh": 0.25, "track_buffer": 30, "match_thresh": 0.8, "fuse_score": True}
    args.update(cfg or {})
    return BYTETracker(IterableSimpleNamespace(**args), frame_rate=max(1, int(round(effective_fps))))


def track_clip(det: pd.DataFrame, frame_idx: list[int], effective_fps: float, cfg: dict | None = None) -> pd.DataFrame:
    """det: detection rows of one clip (all classes). Returns person rows with `track_id`."""
    tracker = make_tracker(effective_fps, cfg)
    persons = det[det.cls == 0].copy()
    persons["track_id"] = -1
    by_frame = {f: g for f, g in persons.groupby("frame_idx")}
    for f in frame_idx:
        g = by_frame.get(f)
        if g is None or len(g) == 0:
            dets = _Dets(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
        else:
            dets = _Dets(g[["x1", "y1", "x2", "y2"]].to_numpy(), g.conf.to_numpy(), g.cls.to_numpy())
        out = tracker.update(dets)
        if g is None or len(out) == 0:
            continue
        iou = iou_matrix(out[:, :4], dets.xyxy)
        for r, c in greedy_match(iou):
            persons.loc[g.index[c], "track_id"] = int(out[r, 4])
    return persons
