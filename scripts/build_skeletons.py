"""Skeleton-baseline input cache (ST-GCN++, CTR-GCN): pyskl GCN input per clip.

python scripts/build_skeletons.py --dataset rwf2000

Persons = the top-2 person-graph slots (same track selection and T=32 sampled frames as graph_pg; pyskl's
FormatGCNInput num_person=2). Coordinates: pyskl PreNormalize2D mode 'fix' with the clip's own image size
(x, y -> [-1, 1] around the image centre; points with score <= 0.01 zeroed). Channels (x, y, score) = pyskl
GenSkeFeat feats=['j']. Writes caches/skel2d/<key>/skel.npz: x [N, 2, 32, 17, 3] f16, clip_ids. Ledgered.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_person_graphs import find_caches  # noqa: E402
from vio.data.sealing import read_manifest  # noqa: E402
from vio.extract.lift3d import slot_pose2d  # noqa: E402
from vio.graphs.person_graph import load_clip_inputs  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.cache import CacheWriter, cache_dir  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

_G = {}
M, T = 2, 32


def pre_normalize_2d(kp: np.ndarray, sc: np.ndarray, w: float, h: float, thr: float = 0.01) -> np.ndarray:
    """pyskl PreNormalize2D(mode='fix') + GenSkeFeat j: kp [..., 17, 2] pixels, sc [..., 17] -> [..., 17, 3]."""
    x = np.concatenate([kp, sc[..., None]], -1).astype(np.float32)
    out = (x[..., 2] <= thr)
    x[..., 0] = (x[..., 0] - w / 2) / (w / 2)
    x[..., 1] = (x[..., 1] - h / 2) / (h / 2)
    x[..., 0][out] = 0
    x[..., 1][out] = 0
    return x


def _init(det, track, pose):
    _G.update(det=det, track=track, pose=pose)


def _one(cid):
    info, tr, pose = load_clip_inputs(_G["det"], _G["track"], _G["pose"], cid)
    kp, sc, hp, nm = slot_pose2d(info, tr, pose, T, M)
    sc = sc * hp[..., None]
    x = pre_normalize_2d(kp, sc, float(info["width"]), float(info["height"]))  # [T, M, 17, 3]
    return cid, np.ascontiguousarray(x.transpose(1, 0, 2, 3)).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    det, track, pose = find_caches(a.dataset)
    man = read_manifest(a.dataset, ROOT)
    ids = list(man[man.decode_ok].clip_id)
    key = {"stage": "skel2d", "extractor": "scripts.build_skeletons", "version": "skel-v1", "weights_sha256": "none",
           "config": {"t": T, "m": M, "norm": "pyskl PreNormalize2D fix, thr 0.01", "feats": "j"},
           "input_hash": sha256_file(pose / "meta.json") + ":" + sha256_file(track / "meta.json"),
           "env_hash": "n/a", "dataset": a.dataset}
    d = cache_dir(ROOT / "caches", key)
    if (d / "skel.npz").exists():
        print("exists", d)
        return
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    try:
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(det, track, pose)) as ex:
            res = list(ex.map(_one, ids, chunksize=16))
        assert [r[0] for r in res] == ids
        x = np.stack([r[1] for r in res])
        with CacheWriter(ROOT / "caches", key) as w:
            np.savez(w.path / "skel.npz", x=x, clip_ids=np.array(ids))
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": f"skel2d-{a.dataset}-{t0}", "kind": "skel2d",
            "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": key["config"],
            "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    res = {"clips": len(ids), "seconds": round(time.time() - st, 1),
           "frac_person0_present": round(float((x[:, 0, :, :, 2] > 0).any(-1).mean()), 4),
           "frac_person1_present": round(float((x[:, 1, :, :, 2] > 0).any(-1).mean()), 4)}
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"skel2d-{a.dataset}-{d.name[:12]}", "kind": "skel2d", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": key["config"],
        "outputs": {"meta.json": sha256_file(d / "meta.json")}, "result": res})
    print(json.dumps(res), d)


if __name__ == "__main__":
    main()
