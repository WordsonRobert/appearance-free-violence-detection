"""Stage `det`: YOLO11 detections for every sampled frame of every clip.

Stores ALL 80 COCO classes at conf >= `conf_floor` (0.10) so that the detector-confidence
multiverse {0.25, 0.4, 0.5} and the class mapping are applied downstream without re-running
the detector. One parquet per clip: frame_idx, t_sec, cls, conf, x1, y1, x2, y2 (+ clip-level
frame size in meta). Resumable: finished clips are skipped (per-clip files written atomically).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .frames import read_frames, sample_indices

DET_COLS = ["frame_idx", "t_sec", "cls", "conf", "x1", "y1", "x2", "y2"]


def load_detector(weights: str, device: str = "cuda:0"):
    from ultralytics import YOLO

    m = YOLO(weights)
    m.to(device)
    return m


def detect_clip(model, path: str, max_frames: int, imgsz: int, conf_floor: float, batch: int = 32,
                half: bool = True) -> tuple[pd.DataFrame, dict]:
    import cv2

    cap = cv2.VideoCapture(path)
    n_container = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    # container counts can lie: decode with a generous index set, then trim to decoded count
    idx = sample_indices(max(n_container, 1), max_frames)
    frames, got, fps, n_dec = read_frames(path, idx)
    if n_dec != n_container and n_dec > 0:  # re-sample on the true count for exact uniformity
        idx = sample_indices(n_dec, max_frames)
        frames, got, fps, n_dec = read_frames(path, idx)
    rows = []
    for s in range(0, len(frames), batch):
        res = model.predict(frames[s : s + batch], imgsz=imgsz, conf=conf_floor, half=half,
                            verbose=False, max_det=100)
        for k, r in enumerate(res):
            b = r.boxes
            if b is None or len(b) == 0:
                continue
            xyxy = b.xyxy.cpu().numpy().astype(np.float32)
            fi = int(got[s + k])
            t = fi / fps if fps and fps > 0 else np.nan
            for c, p, bb in zip(b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy(), xyxy):
                rows.append((fi, t, int(c), float(p), *map(float, bb)))
    df = pd.DataFrame(rows, columns=DET_COLS)
    info = {"width": w, "height": h, "fps": fps, "n_decoded": int(n_dec),
            "frame_idx": [int(i) for i in got]}
    return df, info


def run_stage(clips: list[tuple[str, str]], out_dir: str | Path, model, max_frames: int, imgsz: int,
              conf_floor: float, log_every: int = 25, batch: int = 32) -> dict:
    """clips: [(clip_id, abs_path)]. Writes <out_dir>/<clip_id_safe>.parquet + .json; returns stats."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0, n_frames, n_done = time.time(), 0, 0
    for i, (cid, path) in enumerate(clips):
        stem = cid.replace(":", "__")
        pq, js = out / f"{stem}.parquet", out / f"{stem}.json"
        if pq.exists() and js.exists():
            continue
        df, info = detect_clip(model, path, max_frames, imgsz, conf_floor, batch=batch)
        df.to_parquet(str(pq) + ".tmp", index=False)
        os.replace(str(pq) + ".tmp", pq)
        js.write_text(json.dumps({"clip_id": cid, **info}))
        n_frames += len(info["frame_idx"])
        n_done += 1
        if log_every and n_done % log_every == 0:
            el = time.time() - t0
            print(f"[det] {i + 1}/{len(clips)} clips, {n_frames / el:.1f} frames/s", flush=True)
    el = time.time() - t0
    return {"clips": n_done, "frames": n_frames, "seconds": el,
            "fps": n_frames / el if el > 0 else float("nan")}
