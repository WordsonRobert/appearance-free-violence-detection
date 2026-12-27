"""L0 graphs: boxes + class only. Two variants, see docs/OLD_REPO_AUDIT.md.

Input per frame: `cls` (int COCO ids, shape [N]), `xyxy` (float pixels, [N,4]), frame (W, H).
Output per frame: node features X [N', 10] and directed edge_index [2, E] (no self loops).
Empty frames -> 1 all-zero node and no edges in BOTH variants (B5), plus a `has_person` flag
used by L0-fixed (and every later rung) for the learned "no person" prior.
"""

from __future__ import annotations

import numpy as np

# B1 fixed: explicit COCO ids -> node class slot. Every other class is DROPPED, never relabelled.
COCO_KEEP = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5}  # person, bicycle, car, motorcycle, bus, truck
N_CLS = 6

# B1 as submitted: names -> slot via the old dict with the 'bike' typo; unknown names -> 0 (person).
_OLD_TYPES = {"person": 0, "car": 1, "bike": 2, "motorcycle": 3, "bus": 4, "truck": 5}


def coco_name(cid: int) -> str:
    from .coco_names import COCO80

    return COCO80[cid]


def class_slots_fixed(cls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (keep_mask, slot) under the fixed mapping."""
    keep = np.array([int(c) in COCO_KEEP for c in cls], dtype=bool)
    slot = np.array([COCO_KEEP.get(int(c), -1) for c in cls], dtype=np.int64)
    return keep, slot


def class_slots_as_submitted(cls: np.ndarray) -> np.ndarray:
    return np.array([_OLD_TYPES.get(coco_name(int(c)), 0) for c in cls], dtype=np.int64)


def _onehot(slot: np.ndarray) -> np.ndarray:
    oh = np.zeros((len(slot), N_CLS), dtype=np.float32)
    oh[np.arange(len(slot)), slot] = 1.0
    return oh


def _cxcywh(xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = xyxy.T
    return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1).astype(np.float32)


def _radius_edges(centres: np.ndarray, radius: float) -> np.ndarray:
    n = len(centres)
    if n < 2:
        return np.zeros((2, 0), dtype=np.int64)
    d = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    i, j = np.where((d < radius) & ~np.eye(n, dtype=bool))
    return np.stack([i, j]).astype(np.int64)


def _empty():
    return np.zeros((1, 4 + N_CLS), dtype=np.float32), np.zeros((2, 0), dtype=np.int64), False


def frame_graph_as_submitted(cls, xyxy, wh=None, radius_px: float = 100.0):
    """B1-B3 replicated: every class kept (unknown -> person), raw pixels, 100-px edges."""
    cls = np.asarray(cls)
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    if len(cls) == 0:
        return _empty()
    b = _cxcywh(xyxy)
    x = np.concatenate([_onehot(class_slots_as_submitted(cls)), b], axis=1)
    return x, _radius_edges(b[:, :2].astype(np.float64), radius_px), True


def frame_graph_fixed(cls, xyxy, wh, person_height: float | None = None, radius_h: float = 1.5):
    """Fixed: explicit COCO mapping (others dropped), coords / (W,H), edges by distance in units
    of person height (median person box height in this clip, passed in; fallback: this frame)."""
    cls = np.asarray(cls)
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    keep, slot = class_slots_fixed(cls)
    cls, xyxy, slot = cls[keep], xyxy[keep], slot[keep]
    if len(cls) == 0:
        return _empty()
    w, h = wh
    b = _cxcywh(xyxy)
    bn = b / np.array([w, h, w, h], dtype=np.float32)
    x = np.concatenate([_onehot(slot), bn], axis=1)
    if person_height is None:
        ph = b[slot == 0, 3]
        person_height = float(np.median(ph)) if len(ph) else float(np.median(b[:, 3]))
    person_height = max(person_height, 1e-6)
    centres_h = b[:, :2].astype(np.float64) / person_height
    return x, _radius_edges(centres_h, radius_h), bool((slot == 0).any())
