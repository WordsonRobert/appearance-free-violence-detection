"""MotionBERT 3D lift cache aligned with the graph_pg cache (rungs L5 and L8).

python scripts/lift3d.py --dataset rwf2000 [--limit 50] [--batch 128]

Writes caches/lift3d/<key>/lift.npz: j3d [N,T,K,51] f16 (root-relative / 3D height), traj [N,T,K,3] f16,
rep [N,T,K,512] f16 (frozen DSTformer, mean over joints), ok [N,T,K] bool (slot present & lifted),
height [N,K] f32, tsec [N,T] f32 (sampled-frame times, as in build_clip), clip_ids. Ledgered (kind lift3d). --limit writes no cache (pilot: throughput only).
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
from vio.extract import lift3d as L  # noqa: E402
from vio.graphs.person_graph import load_clip_inputs  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.cache import CacheWriter, cache_dir  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

_G = {}


def _init(det, track, pose, t, k):
    _G.update(det=det, track=track, pose=pose, t=t, k=k)


def _prep(cid):
    info, tr, pose = load_clip_inputs(_G["det"], _G["track"], _G["pose"], cid)
    kp, sc, hp, nm = L.slot_pose2d(info, tr, pose, _G["t"], _G["k"])
    seqs = [L.prep_sequence(kp[:, j], sc[:, j], hp[:, j]) for j in range(_G["k"])]
    return cid, seqs, hp, nm, L.sample_times(info, _G["t"])


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--t", type=int, default=32)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    mb = ROOT / "caches/third_party/MotionBERT"
    ckpt = (ROOT / "caches/weights/hf/hub" / f"models--{L.MB_HF_REPO.replace('/', '--')}" / "snapshots"
            / L.MB_HF_REV / L.MB_CKPT)
    if sha256_file(ckpt) != L.MB_CKPT_SHA256:
        raise SystemExit("MotionBERT checkpoint hash mismatch")
    import subprocess
    if subprocess.run(["git", "-C", str(mb), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() \
            != L.MB_COMMIT:
        raise SystemExit("MotionBERT repo not at pinned commit")
    det, track, pose = find_caches(a.dataset)
    man = read_manifest(a.dataset, ROOT)
    ids = list(man[man.decode_ok].clip_id)
    if a.limit:
        ids = ids[:a.limit]
    key = {"stage": "lift3d", "extractor": "vio.extract.lift3d", "version": "lift-v2",
           "weights_sha256": L.MB_CKPT_SHA256,
           "config": {"t": a.t, "k": a.k, "mb_commit": L.MB_COMMIT, "flip_tta": True, "rep": "mean_joints"},
           "input_hash": sha256_file(pose / "meta.json") + ":" + sha256_file(track / "meta.json"),
           "env_hash": "n/a", "dataset": a.dataset}
    d = cache_dir(ROOT / "caches", key)
    if not a.limit and (d / "lift.npz").exists():
        print("exists", d)
        return
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    job = f"lift3d-{a.dataset}-{d.name[:12]}" + (f"-pilot{a.limit}" if a.limit else "")
    st = time.time()
    try:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = L.load_model(mb, ckpt, dev)
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(det, track, pose, a.t, a.k)) as ex:
            prepped = list(ex.map(_prep, ids, chunksize=16))
        t_prep = time.time() - st
        N, T, K = len(ids), a.t, a.k
        j3d = np.zeros((N, T, K, 51), np.float16)
        traj = np.zeros((N, T, K, 3), np.float16)
        rep = np.zeros((N, T, K, 512), np.float16)
        ok = np.zeros((N, T, K), bool)
        height = np.zeros((N, K), np.float32)
        tsec = np.stack([pp[4] for pp in prepped]).astype(np.float32)
        jobs = [(i, j, s) for i, (_, seqs, *_) in enumerate(prepped) for j, s in enumerate(seqs) if s is not None]
        t1 = time.time()
        for b in range(0, len(jobs), a.batch):
            chunk = jobs[b:b + a.batch]
            x = torch.tensor(np.stack([c[2] for c in chunk]), device=dev)
            p, r = L.lift(model, x)
            p, r = p.float().cpu().numpy(), r.float().cpu().numpy()
            for q, (i, j, _) in enumerate(chunk):
                hp, nm = prepped[i][2][:, j], prepped[i][3][:, j]
                jj, tt, H = L.canonical(p[q], hp)
                m = nm[:, None]
                j3d[i, :, j] = np.clip(jj * m, -1e4, 1e4)
                traj[i, :, j] = np.clip(tt * m, -1e4, 1e4)
                rep[i, :, j] = r[q] * m
                ok[i, :, j] = nm
                height[i, j] = H
        t_gpu = time.time() - t1
        res = {"clips": N, "slots_lifted": len(jobs), "seconds": round(time.time() - st, 1),
               "prep_seconds": round(t_prep, 1), "gpu_seconds": round(t_gpu, 1),
               "slots_per_s_gpu": round(len(jobs) / max(t_gpu, 1e-9), 1),
               "clips_per_s": round(N / (time.time() - st), 2),
               "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == "cuda" else 0,
               "height_median": round(float(np.median(height[height > 0])), 4) if (height > 0).any() else None}
        outputs = {}
        if not a.limit:
            with CacheWriter(ROOT / "caches", key) as w:
                np.savez(w.path / "lift.npz", j3d=j3d, traj=traj, rep=rep, ok=ok, height=height, tsec=tsec,
                         clip_ids=np.array(ids))
            outputs = {"meta.json": sha256_file(d / "meta.json")}
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": job, "kind": "lift3d", "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed",
            "start": t0, "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": key["config"],
            "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": job, "kind": "lift3d", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": key["config"],
        "outputs": outputs, "result": res})
    print(json.dumps(res), "" if a.limit else d)


if __name__ == "__main__":
    main()
