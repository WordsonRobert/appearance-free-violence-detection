"""Pose stage CLI: RTMW-l 256x192 on cached person detections (conf >= 0.25, top 8 per frame).

python scripts/extract_pose.py --dataset rwf2000 --det-dir scratch/pilot_det/rwf2000/yolo11x --pilot
python scripts/extract_pose.py --dataset rwf2000 --det-dir caches/det/<key>

Per clip: <stem>.npz with det_row (index into the clip's det parquet), frame_idx, kpts [M,133,2] float32
(pixels), scores [M,133] float32. Throughput/VRAM/disk appended to MEASURED_THROUGHPUT by code; ledger
entry (ok or failed) by code.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vio.data.sealing import resolve_path  # noqa: E402
from vio.extract.frames import read_frames  # noqa: E402
from vio.extract.pose import MAX_PERSONS, PERSON_CONF, BatchedRTMPose, select_person_boxes  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.cache import CacheWriter, cache_key  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

RAW = {"rwf2000": "data/raw/rwf2000", "scvd": "data/raw/scvd", "rlvs": "data/raw/rlvs", "hockey": "data/raw/hockey"}
ONNX = ROOT / "caches/weights/rtmw/rtmw-l_256x192/end2end.onnx"
VERSION = "pose-v1"


def pose_clip(model, det_dir: Path, cid: str, video: str, batch: int):
    stem = cid.replace(":", "__")
    det = pd.read_parquet(det_dir / f"{stem}.parquet")
    info = json.loads((det_dir / f"{stem}.json").read_text())
    sel = []
    for f, g in det.groupby("frame_idx"):
        sel.append(select_person_boxes(g, PERSON_CONF, MAX_PERSONS))
    sel = pd.concat(sel) if sel else det.iloc[0:0]
    frames_needed = sorted(sel.frame_idx.unique().tolist())
    frames, got, _, _ = read_frames(video, np.array(frames_needed, dtype=np.int64))
    fmap = dict(zip(got.tolist(), frames))
    crops, rows = [], []
    for idx, r in sel.iterrows():
        fr = fmap.get(int(r.frame_idx))
        if fr is None:
            continue
        crops.append((fr, [r.x1, r.y1, r.x2, r.y2]))
        rows.append((idx, int(r.frame_idx)))
    k, s = model(crops, batch=batch)
    return {"det_row": np.array([r[0] for r in rows], np.int64), "frame_idx": np.array([r[1] for r in rows], np.int64),
            "kpts": k.astype(np.float32), "scores": s.astype(np.float32)}, info


def run(clips, det_dir: Path, out: Path, model, batch: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0, n_crops, n_done = time.time(), 0, 0
    for i, (cid, video) in enumerate(clips):
        dst = out / (cid.replace(":", "__") + ".npz")
        if dst.exists():
            continue
        res, _ = pose_clip(model, det_dir, cid, video, batch)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **res)
        tmp.replace(dst)
        n_crops += len(res["det_row"])
        n_done += 1
        if n_done % 25 == 0:
            el = time.time() - t0
            print(f"[pose] {i + 1}/{len(clips)} clips, {n_crops / el:.1f} crops/s", flush=True)
    el = time.time() - t0
    return {"clips": n_done, "crops": n_crops, "seconds": el, "crops_per_s": n_crops / el if el else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--det-dir", required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    det_dir = ROOT / a.det_dir
    ids = sorted(p.name[: -len(".parquet")].replace("__", ":") for p in det_dir.glob("*.parquet"))
    clips = [(c, str(ROOT / RAW[a.dataset] / resolve_path(c, a.dataset, ROOT))) for c in ids]
    det_meta = det_dir / "meta.json"
    meta_key = {"stage": "pose2d", "extractor": "rtmlib-rtmw-l-256x192-batched", "version": VERSION,
                "weights_sha256": sha256_file(ONNX),
                "config": {"person_conf": PERSON_CONF, "max_persons": MAX_PERSONS, "padding": 1.25},
                "input_hash": sha256_file(det_meta) if det_meta.exists() else f"pilot:{a.det_dir}",
                "env_hash": sha256_file(ROOT / "env/laptop.lock"), "dataset": a.dataset}
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    job_id = f"pose-{'pilot' if a.pilot else 'full'}-{a.dataset}-{t0}"
    model = BatchedRTMPose(str(ONNX), device="cuda")
    try:
        if a.pilot:
            out = ROOT / "scratch/pilot_pose" / a.dataset
            stats = run(clips, det_dir, out, model, a.batch)
            outputs = {}
        else:
            with CacheWriter(ROOT / "caches", meta_key) as w:
                stats = run(clips, det_dir, w.path, model, a.batch)
                out = w.path
            out = ROOT / "caches/pose2d" / cache_key(meta_key)
            outputs = {"cache_meta": sha256_file(out / "meta.json")}
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": job_id, "kind": "extract_pose",
                      "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
                      "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": meta_key,
                      "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    nbytes = sum(p.stat().st_size for p in out.glob("*.npz"))
    import subprocess

    vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip()
    res = {**stats, "bytes_per_clip": nbytes / max(stats["clips"], 1), "gpu_mem_used_mib_at_end": vram}
    ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": job_id, "kind": "extract_pose", "status": "ok", "start": t0,
                  "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": meta_key,
                  "outputs": outputs, "result": res})
    line = (f"| pose {'pilot' if a.pilot else 'full'} | {a.dataset} | RTMW-l 256x192 ORT-CUDA batch {a.batch} | "
            f"{stats['clips']} clips | {stats['crops']} crops | {stats['crops_per_s']:.1f} crops/s | "
            f"{stats['seconds'] / max(stats['clips'], 1):.2f} s/clip | {vram} MiB used (nvidia-smi, whole GPU) | "
            f"{res['bytes_per_clip'] / 1024:.1f} KiB/clip | laptop | {t0} |\n")
    mt = ROOT / "docs/MEASURED_THROUGHPUT.md"
    mt.write_text(mt.read_text() + line)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
