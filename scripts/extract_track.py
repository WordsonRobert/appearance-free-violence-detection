"""Tracking stage CLI: offline ByteTrack on a detection cache -> caches/track/<key>/<stem>.parquet

python scripts/extract_track.py --dataset rwf2000 --det-dir caches/det/<key> [--workers 8]

Each output parquet = person detection rows of the clip (det_row index kept) + track_id. Effective fps =
native fps x (sampled frames / decoded frames). Ledger entry (ok/failed) by code.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402

from vio.integrity import ledger  # noqa: E402
from vio.integrity.cache import CacheWriter, cache_key  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

VERSION = "track-v1"


def _one(args):
    from vio.extract.track import track_clip

    pq, out_dir = args
    info = json.loads(Path(pq).with_suffix(".json").read_text())
    det = pd.read_parquet(pq)
    det["det_row"] = range(len(det))
    eff = info["fps"] * len(info["frame_idx"]) / max(info["n_decoded"], 1)
    tr = track_clip(det, info["frame_idx"], eff)
    dst = Path(out_dir) / Path(pq).name
    tr.to_parquet(str(dst) + ".tmp", index=False)
    Path(str(dst) + ".tmp").replace(dst)
    return len(tr), int((tr.track_id >= 0).sum()), int(tr.track_id[tr.track_id >= 0].nunique())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--det-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    det_dir = ROOT / a.det_dir
    meta_key = {"stage": "track", "extractor": "ultralytics-bytetrack-offline", "version": VERSION,
                "weights_sha256": "none",
                "config": {"track_high_thresh": 0.25, "track_low_thresh": 0.1, "new_track_thresh": 0.25,
                           "track_buffer": 30, "match_thresh": 0.8, "fuse_score": True, "iou_attach": 0.3},
                "input_hash": sha256_file(det_dir / "meta.json"), "env_hash": sha256_file(ROOT / "env/laptop.lock"),
                "dataset": a.dataset}
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    try:
        with CacheWriter(ROOT / "caches", meta_key) as w:
            jobs = [(str(p), str(w.path)) for p in sorted(det_dir.glob("*.parquet"))]
            with ProcessPoolExecutor(a.workers) as ex:
                res = list(ex.map(_one, jobs, chunksize=8))
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": f"track-{a.dataset}-{t0}", "kind": "extract_track",
                      "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
                      "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": meta_key,
                      "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    out = ROOT / "caches/track" / cache_key(meta_key)
    summ = {"clips": len(res), "person_rows": sum(r[0] for r in res), "tracked_rows": sum(r[1] for r in res),
            "tracks_per_clip_mean": sum(r[2] for r in res) / max(len(res), 1), "seconds": round(time.time() - st, 1)}
    ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": f"track-{a.dataset}-{t0}", "kind": "extract_track",
                  "status": "ok", "start": t0, "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "config": meta_key, "outputs": {"cache_meta": sha256_file(out / "meta.json")}, "result": summ})
    print(json.dumps(summ), out)


if __name__ == "__main__":
    main()
