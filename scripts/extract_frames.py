"""Decode frames for the pixel baselines (reference models; they consume pixels by design).

python scripts/extract_frames.py --dataset rwf2000 [--workers 6]

Per clip: 32 frames uniformly spaced over the whole clip (vio.extract.frames.sample_indices), resized so the short
side is 256 px (aspect kept), JPEG quality 90. Stored as caches/frames/<key>/<stem>.npz with
`jpg` (uint8, concatenated JPEG bytes), `off` (int64 offsets, len n+1), `frame_idx`. Content-addressed + ledgered.
RWF-derived frames stay on the laptop/Drive/the user's Colab VMs only (licence; never redistributed).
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vio.data.sealing import SEALED_PATH, read_manifest  # noqa: E402
from vio.extract.frames import read_frames, sample_indices  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.cache import CacheWriter, cache_dir  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

N_FRAMES, SHORT, QUALITY = 32, 256, 90


def encode_clip(path: str, n_frames: int):
    import cv2

    frames, got, _, _ = read_frames(path, sample_indices(n_frames, N_FRAMES))
    bufs = []
    for f in frames:
        h, w = f.shape[:2]
        s = SHORT / min(h, w)
        f = cv2.resize(f, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else
                       cv2.INTER_LINEAR)
        ok, b = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        assert ok
        bufs.append(b.ravel())
    off = np.cumsum([0] + [len(b) for b in bufs]).astype(np.int64)
    return np.concatenate(bufs) if bufs else np.zeros(0, np.uint8), off, got


_G = {}


def _init(out):
    _G["out"] = out


def _one(args):
    cid, path, n = args
    jpg, off, got = encode_clip(path, n)
    np.savez(Path(_G["out"]) / (cid.replace(":", "__") + ".npz"), jpg=jpg, off=off, frame_idx=got)
    return cid, len(off) - 1, int(jpg.nbytes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    ds = a.dataset
    man = read_manifest(ds, ROOT)
    man = man[man.decode_ok].reset_index(drop=True)
    pm_file = ROOT / f"sealed/{ds}_pathmap.csv"
    pm = pd.read_csv(pm_file).set_index("clip_id").relpath if pm_file.exists() else pd.Series(dtype=str)
    raw = ROOT / "data/raw" / ds
    jobs = [(r.clip_id, str(raw / (r.relpath if r.relpath != SEALED_PATH else pm[r.clip_id])), int(r.n_frames))
            for r in man.itertuples()]
    key = {"stage": "frames", "extractor": "opencv-jpeg", "version": "fr-v1", "weights_sha256": "none",
           "config": {"n_frames": N_FRAMES, "short_side": SHORT, "jpeg_quality": QUALITY},
           "input_hash": sha256_file(ROOT / f"manifests/{ds}_manifest.csv"),
           "env_hash": sha256_file(ROOT / "env/laptop.lock"), "dataset": ds}
    if (cache_dir(ROOT / "caches", key) / "meta.json").exists():
        print("exists")
        return
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    try:
        with CacheWriter(ROOT / "caches", key) as w:
            with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(w.path),)) as ex:
                res = list(ex.map(_one, jobs, chunksize=8))
            d = w.path
            short = [c for c, n, _ in res if n < N_FRAMES]
        nbytes = sum(b for _, _, b in res)
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": f"frames-{ds}-{t0}", "kind": "extract_frames",
            "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "error": f"{type(e).__name__}: {e}"[:500]})
        raise
    d = cache_dir(ROOT / "caches", key)
    result = {"clips": len(res), "clips_lt_32_frames": len(short), "mbytes": round(nbytes / 2**20, 1),
              "seconds": round(time.time() - st, 1), "clips_per_s": round(len(res) / (time.time() - st), 2)}
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"frames-{ds}-{d.name[:12]}", "kind": "extract_frames", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": key["config"],
        "outputs": {"meta.json": sha256_file(d / "meta.json")}, "result": result})
    print(json.dumps(result), d)


if __name__ == "__main__":
    main()
