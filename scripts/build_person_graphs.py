"""Build the L1-L4 person-graph cache for one dataset (all manifest clips; features only, no labels).

python scripts/build_person_graphs.py --dataset rwf2000 [--t 32 --k 6 --workers 6]

Finds the det/track/pose caches of the dataset (the most recent of each, linked by input hash), writes
caches/graph_pg/<key>/{graphs.npz, stats.parquet}. graphs.npz: node f16 [C,T,K,746], edge f16 [C,T,K,K,6],
nmask [C,T,K], tmask [C,T], clip_ids [C]. Values clamped to +-1e4 before the float16 cast (jerk outliers).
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

from vio.data.sealing import read_manifest  # noqa: E402
from vio.graphs.person_graph import build_clip, load_clip_inputs  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.cache import CacheWriter, cache_dir  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

CLAMP = 1e4


def latest(stage: str, ds: str, input_hash: str | None = None) -> Path:
    c = []
    for m in (ROOT / "caches" / stage).glob("*/meta.json"):
        j = json.loads(m.read_text())
        if j.get("dataset") == ds and (input_hash is None or j.get("input_hash") == input_hash):
            c.append((j["created_at"], m.parent))
    if not c:
        raise SystemExit(f"no {stage} cache for {ds}")
    return sorted(c)[-1][1]


def find_caches(ds: str):
    pose = latest("pose2d", ds)
    ih = json.loads((pose / "meta.json").read_text())["input_hash"]
    track = latest("track", ds, ih)
    det = None
    for m in (ROOT / "caches/det").glob("*/meta.json"):
        if json.loads(m.read_text()).get("dataset") == ds and sha256_file(m) == ih:
            det = m.parent
    if det is None:  # input_hash of pose/track = sha256 of the det meta.json
        raise SystemExit(f"det cache for {ds} with meta sha {ih[:12]} not found")
    return det, track, pose


_G = {}


def _init(det, track, pose, t, k):
    _G.update(det=det, track=track, pose=pose, t=t, k=k)


def _one(cid):
    info, tr, pose = load_clip_inputs(_G["det"], _G["track"], _G["pose"], cid)
    n, e, nm, tm, st = build_clip(info, tr, pose, _G["t"], _G["k"])
    n = np.clip(n, -CLAMP, CLAMP).astype(np.float16)
    e = np.clip(e, -CLAMP, CLAMP).astype(np.float16)
    return cid, n, e, nm, tm, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--t", type=int, default=32)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    det, track, pose = find_caches(a.dataset)
    man = read_manifest(a.dataset, ROOT)
    man = man[man.decode_ok].reset_index(drop=True)
    ids = list(man.clip_id)
    key = {"stage": "graph_pg", "extractor": "vio.graphs.person_graph", "version": "pg-v1", "weights_sha256": "none",
           "config": {"t": a.t, "k": a.k, "clamp": CLAMP},
           "input_hash": sha256_file(pose / "meta.json") + ":" + sha256_file(track / "meta.json"),
           "env_hash": "n/a", "dataset": a.dataset}
    d = cache_dir(ROOT / "caches", key)
    if (d / "graphs.npz").exists():
        print("exists", d)
        return
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    try:
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(det, track, pose, a.t, a.k)) as ex:
            res = list(ex.map(_one, ids, chunksize=16))
        assert [r[0] for r in res] == ids
        stats = pd.DataFrame([{"clip_id": r[0], **r[5]} for r in res])
        with CacheWriter(ROOT / "caches", key) as w:
            np.savez(w.path / "graphs.npz", node=np.stack([r[1] for r in res]), edge=np.stack([r[2] for r in res]),
                     nmask=np.stack([r[3] for r in res]), tmask=np.stack([r[4] for r in res]),
                     clip_ids=np.array(ids))
            stats.to_parquet(w.path / "stats.parquet", index=False)
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": f"graph_pg-{a.dataset}-{t0}", "kind": "graph_pg",
            "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": key["config"],
            "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    result = {"clips": len(ids), "seconds": round(time.time() - st, 1),
              "empty_clips": int((stats.n_slots == 0).sum()), "mean_slots": round(float(stats.n_slots.mean()), 3),
              "det": det.name, "track": track.name, "pose": pose.name}
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"graph_pg-{a.dataset}-{d.name[:12]}", "kind": "graph_pg", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": key["config"],
        "outputs": {"meta.json": sha256_file(d / "meta.json")}, "result": result})
    print(json.dumps(result), d)


if __name__ == "__main__":
    main()
