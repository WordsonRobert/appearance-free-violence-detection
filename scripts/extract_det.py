"""Detection stage CLI (pilot or full).

python scripts/extract_det.py --dataset rwf2000 --model yolo11m.pt --limit 50 --pilot
python scripts/extract_det.py --dataset rwf2000 --model yolo11m.pt            # full -> caches/det/<key>/

Pilot output goes to scratch/pilot_det/<model>/ (not a cache); measured throughput, peak VRAM
and bytes/clip are appended to docs/MEASURED_THROUGHPUT.md by this script, and a ledger
entry records the run. Full runs write an immutable content-addressed cache.
"""

import argparse
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.data.sealing import read_manifest, resolve_path  # noqa: E402
from vio.extract.detect import load_detector, run_stage  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.cache import CacheWriter, cache_key  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

RAW = {"rwf2000": "data/raw/rwf2000", "scvd": "data/raw/scvd", "rlvs": "data/raw/rlvs", "hockey": "data/raw/hockey"}
VERSION = "det-v1"


def env_hash() -> str:
    r = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    import hashlib

    return hashlib.sha256(r.stdout.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--conf-floor", type=float, default=0.10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--clips-file", help="text file of clip_ids to process (pilot/re-measure subsets)")
    ap.add_argument("--tag", default="", help="suffix for the pilot output dir")
    a = ap.parse_args()
    import torch

    man = read_manifest(a.dataset, ROOT)
    man = man[man.decode_ok]
    ids = list(man.clip_id)
    if a.limit:
        ids = sorted(random.Random(0).sample(ids, min(a.limit, len(ids))))  # seeded pilot sample
    if a.clips_file:
        want = set(Path(a.clips_file).read_text().split())
        ids = [c for c in ids if c in want]
    clips = [(c, str(ROOT / RAW[a.dataset] / resolve_path(c, a.dataset, ROOT))) for c in ids]
    wdir = ROOT / "caches/weights"
    wdir.mkdir(parents=True, exist_ok=True)
    wpath = wdir / a.model
    model = load_detector(str(wpath) if wpath.exists() else a.model)
    if not wpath.exists() and Path(a.model).exists():
        Path(a.model).replace(wpath)
    wsha = sha256_file(wpath) if wpath.exists() else "unknown"
    cfg = {"model": a.model, "imgsz": a.imgsz, "max_frames": a.max_frames, "conf_floor": a.conf_floor, "half": True}
    meta_key = {"stage": "det", "extractor": "ultralytics-yolo11", "version": VERSION, "weights_sha256": wsha,
                "config": cfg, "input_hash": sha256_file(ROOT / f"manifests/{a.dataset}_manifest.csv"),
                "env_hash": env_hash(), "dataset": a.dataset}
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    torch.cuda.reset_peak_memory_stats()
    job_id = f"det-{'pilot' if a.pilot else 'full'}-{a.dataset}-{Path(a.model).stem}-{a.imgsz}-{t0}"
    try:
        if a.pilot:
            out = ROOT / "scratch/pilot_det" / a.dataset / f"{Path(a.model).stem}_{a.imgsz}{a.tag}"
            stats = run_stage(clips, out, model, a.max_frames, a.imgsz, a.conf_floor, batch=a.batch)
            nbytes = sum(p.stat().st_size for p in out.glob("*"))
            out_hashes = {}
        else:
            with CacheWriter(ROOT / "caches", meta_key) as w:
                stats = run_stage(clips, w.path, model, a.max_frames, a.imgsz, a.conf_floor, batch=a.batch)
                nbytes = sum(p.stat().st_size for p in w.path.glob("*"))
            out_hashes = {"cache_meta": sha256_file(ROOT / "caches/det" / cache_key(meta_key) / "meta.json")}
    except BaseException as e:  # every failed run is recorded (CLAUDE.md commandment 4)
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": job_id, "kind": "extract_det", "status": "failed" if not isinstance(e, KeyboardInterrupt) else "killed",
            "start": t0, "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": meta_key,
            "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    peak = torch.cuda.max_memory_allocated() / 2**20
    gpu = torch.cuda.get_device_name(0)
    res = {**stats, "peak_vram_mib": round(peak, 1), "bytes_per_clip": nbytes / max(stats["clips"], 1),
           "gpu": gpu, "config": cfg, "n_requested": len(clips)}
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": job_id, "kind": "extract_det",
        "status": "ok", "start": t0, "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": meta_key, "outputs": out_hashes, "result": res})
    line = (f"| det {'pilot' if a.pilot else 'full'} | {a.dataset} | {a.model} imgsz={a.imgsz} T≤{a.max_frames} | "
            f"{stats['clips']} clips | {stats['frames']} frames | {stats['fps']:.1f} frames/s | "
            f"{stats['seconds'] / max(stats['clips'], 1):.2f} s/clip | peak {peak:.0f} MiB | "
            f"{res['bytes_per_clip'] / 1024:.1f} KiB/clip | {gpu} | {t0} |\n")
    mt = ROOT / "docs/MEASURED_THROUGHPUT.md"
    txt = mt.read_text()
    if "## Extraction throughput (appended by code)" not in txt:
        txt += ("\n## Extraction throughput (appended by code)\n\n| stage | dataset | setting | clips | frames | "
                "throughput | per clip | VRAM | disk | GPU | time |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    mt.write_text(txt + line)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
