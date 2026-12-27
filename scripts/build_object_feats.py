"""Person-object feature cache for CIGN-3D (vio.graphs.object_feats; D-031), aligned with graph_pg.

python scripts/build_object_feats.py --dataset rwf2000

Writes caches/objfeat/<key>/obj.npz: obj [N, 32, 6, 8] f16, ok [N, 32, 6] bool, clip_ids. Ledgered (kind objfeat).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_person_graphs import find_caches  # noqa: E402
from vio.data.sealing import read_manifest  # noqa: E402
from vio.graphs import object_feats as O  # noqa: E402
from vio.graphs.person_graph import load_clip_inputs  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.cache import CacheWriter, cache_dir  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

_G = {}
T, K = 32, 6


def _init(det, track, pose):
    _G.update(det=det, track=track, pose=pose)


def _one(cid):
    info, tr, pose = load_clip_inputs(_G["det"], _G["track"], _G["pose"], cid)
    det = pd.read_parquet(_G["det"] / f"{cid.replace(':', '__')}.parquet")
    o, ok = O.object_features(info, tr, pose, det, T, K)
    return cid, o.astype(np.float16), ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    det, track, pose = find_caches(a.dataset)
    man = read_manifest(a.dataset, ROOT)
    ids = list(man[man.decode_ok].clip_id)
    key = {"stage": "objfeat", "extractor": "vio.graphs.object_feats", "version": "obj-v2", "weights_sha256": "none",
           "config": {"t": T, "k": K, "classes": O.OBJ_CLASSES, "conf": O.OBJ_CONF, "dmax": O.DMAX},
           "input_hash": ":".join(sha256_file(p / "meta.json") for p in (det, track, pose)),
           "env_hash": "n/a", "dataset": a.dataset}
    d = cache_dir(ROOT / "caches", key)
    if (d / "obj.npz").exists():
        print("exists", d)
        return
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    try:
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(det, track, pose)) as ex:
            res = list(ex.map(_one, ids, chunksize=16))
        assert [r[0] for r in res] == ids
        x = np.stack([r[1] for r in res])
        ok = np.stack([r[2] for r in res])
        with CacheWriter(ROOT / "caches", key) as w:
            np.savez(w.path / "obj.npz", obj=x, ok=ok, clip_ids=np.array(ids))
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": f"objfeat-{a.dataset}-{t0}", "kind": "objfeat",
            "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": key["config"],
            "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    near = (x[..., :4].astype(np.float32) < 0.5) & ok[..., None]  # present slots only
    res = {"clips": len(ids), "seconds": round(time.time() - st, 1),
           "frac_clips_any_present_hand_within_0.5h": {n: round(float(near[..., c].any((1, 2)).mean()), 4)
                                           for c, n in enumerate(O.OBJ_CLASSES)}}
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"objfeat-{a.dataset}-{d.name[:12]}", "kind": "objfeat", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": key["config"],
        "outputs": {"meta.json": sha256_file(d / "meta.json")}, "result": res})
    print(json.dumps(res), d)


if __name__ == "__main__":
    main()
