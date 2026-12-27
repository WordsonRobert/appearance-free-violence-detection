"""Dedup stage 2 CLI: DINOv2 clip embeddings + candidate pairs not already linked by stage 1.

python scripts/dedup_dinov2.py rwf2000 scvd --device cpu --min-cos 0.90

Writes caches/dedup/<model>_embeddings.npz (ids, emb; derived data, not committed)
and manifests/dedup/dinov2_candidates.csv (clip_a, clip_b, cos, already_linked). Ledger entry by code.
"""

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vio.data.embed_dedup import DINOV2_COMMIT, K, clip_embedding, load_dinov2, top_pairs  # noqa: E402
from vio.data.sealing import read_manifest, resolve_path  # noqa: E402
from vio.data.splits import merge_groups  # noqa: E402
from vio.extract.frames import read_frames, sample_indices  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

RAW = {"rwf2000": "data/raw/rwf2000", "scvd": "data/raw/scvd", "rlvs": "data/raw/rlvs", "hockey": "data/raw/hockey"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default="dinov2_vits14")
    ap.add_argument("--min-cos", type=float, default=0.90)
    a = ap.parse_args()
    import torch

    torch.set_num_threads(8)
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    model = load_dinov2(a.model, a.device)
    hub = Path(torch.hub.get_dir()) / "checkpoints"
    wfiles = sorted(hub.glob(f"{a.model}*.pth"))
    wsha = sha256_file(wfiles[0]) if wfiles else "unknown"
    cache = ROOT / "caches/dedup"
    cache.mkdir(parents=True, exist_ok=True)
    emb_path = cache / f"{a.model}_embeddings.npz"
    have = {}
    if emb_path.exists():
        z = np.load(emb_path, allow_pickle=False)
        have = dict(zip(z["ids"].tolist(), z["emb"]))
    mans = []
    for ds in a.datasets:
        m = read_manifest(ds, ROOT)
        mans.append(m[m.decode_ok])
    man = pd.concat(mans, ignore_index=True)
    st = time.time()
    for i, r in enumerate(man.itertuples()):
        if r.clip_id in have:
            continue
        path = ROOT / RAW[r.dataset] / resolve_path(r.clip_id, r.dataset, ROOT)
        frames, _, _, _ = read_frames(str(path), np.asarray(sample_indices(int(r.n_frames), K)))
        have[r.clip_id] = clip_embedding(model, frames, a.device)
        if (i + 1) % 200 == 0:
            print(f"[dinov2] {i + 1}/{len(man)} clips, {(i + 1) / (time.time() - st):.2f} clips/s", flush=True)
            np.savez(emb_path, ids=np.array(list(have)), emb=np.stack(list(have.values())))
    ids = [c for c in man.clip_id if c in have]
    emb = np.stack([have[c] for c in ids])
    np.savez(emb_path, ids=np.array(ids), emb=emb)
    pairs = top_pairs(ids, emb, a.min_cos)
    links = pd.read_csv(ROOT / "manifests/dedup/links.csv")
    allm = pd.concat([read_manifest(ds, ROOT) for ds in a.datasets], ignore_index=True)
    allm["source_group"] = allm.dataset + "|" + allm.source_group.astype(str)
    gid = dict(zip(allm.clip_id, merge_groups(allm, list(zip(links.clip_a, links.clip_b)))))
    cand = pd.DataFrame(pairs, columns=["clip_a", "clip_b", "cos"])
    cand["already_linked"] = [gid[x] == gid[y] for x, y in zip(cand.clip_a, cand.clip_b)]
    cand = cand.sort_values("cos", ascending=False)
    out = ROOT / "manifests/dedup/dinov2_candidates.csv"
    cand.to_csv(out, index=False)
    q = np.quantile(emb @ emb.T, [0.5, 0.99, 0.999])
    summ = {"n_clips": len(ids), "min_cos": a.min_cos, "n_pairs": len(cand),
            "n_new_pairs": int((~cand.already_linked).sum()), "sim_quantiles_50_99_999": [round(float(x), 4) for x in q],
            "seconds": round(time.time() - st, 1)}
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"dedup-dinov2-{'-'.join(a.datasets)}-{t0}", "kind": "dedup_dinov2", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {"model": a.model, "dinov2_commit": DINOV2_COMMIT, "weights_sha256": wsha, "k_frames": K,
                   "min_cos": a.min_cos, "device": a.device},
        "outputs": {"candidates": sha256_file(out), "embeddings": sha256_file(emb_path)}, "result": summ})
    print(summ)


if __name__ == "__main__":
    main()
