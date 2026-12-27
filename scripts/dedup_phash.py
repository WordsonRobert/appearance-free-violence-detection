"""Dedup stage 1: pHash signatures for every clip of the given datasets (all splits; no labels used),
then candidate pairs within and across datasets.

python scripts/dedup_phash.py rwf2000 scvd [rlvs hockey] --threshold 10

Writes manifests/dedup/phash_signatures.parquet (clip_id, dataset, hashes as int64 list) and
manifests/dedup/phash_candidates.csv (clip_a, clip_b, distance, same_dataset). Ledger entry by code.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vio.data.dedup import candidate_pairs, clip_phashes  # noqa: E402
from vio.data.sealing import read_manifest, resolve_path  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

RAW = {"rwf2000": "data/raw/rwf2000", "scvd": "data/raw/scvd", "rlvs": "data/raw/rlvs", "hockey": "data/raw/hockey"}


def _sig(args):
    cid, path = args
    return cid, clip_phashes(path).astype(np.uint64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--threshold", type=float, default=10)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = ROOT / "manifests/dedup"
    out.mkdir(parents=True, exist_ok=True)
    sig_path = out / "phash_signatures.parquet"
    old = pd.read_parquet(sig_path) if sig_path.exists() else pd.DataFrame(columns=["clip_id", "dataset", "hashes"])
    have = set(old.clip_id)
    jobs, ds_of = [], {}
    for ds in a.datasets:
        m = read_manifest(ds, ROOT)
        for c in m[m.decode_ok].clip_id:
            ds_of[c] = ds
            if c not in have:
                jobs.append((c, str(ROOT / RAW[ds] / resolve_path(c, ds, ROOT))))
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (cid, h) in enumerate(ex.map(_sig, jobs, chunksize=4)):
            rows.append({"clip_id": cid, "dataset": ds_of[cid], "hashes": h.view(np.int64).tolist()})
            if (i + 1) % 250 == 0:
                print(f"[phash] {i + 1}/{len(jobs)}", flush=True)
    sigs_df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("clip_id")
    sigs_df.to_parquet(sig_path, index=False)
    sigs = {r.clip_id: np.asarray(r.hashes, dtype=np.int64).view(np.uint64) for r in sigs_df.itertuples()}
    pairs = candidate_pairs(sigs, a.threshold)
    dsm = dict(zip(sigs_df.clip_id, sigs_df.dataset))
    cand = pd.DataFrame([(x, y, d, dsm[x] == dsm[y]) for x, y, d in pairs],
                        columns=["clip_a", "clip_b", "distance", "same_dataset"])
    cand.to_csv(out / "phash_candidates.csv", index=False)
    summ = {"n_clips": len(sigs), "threshold": a.threshold, "n_pairs": len(cand),
            "n_pairs_within": int(cand.same_dataset.sum()), "n_pairs_across": int((~cand.same_dataset).sum())}
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"dedup-phash-{'-'.join(a.datasets)}-{t0}", "kind": "dedup_phash", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "outputs": {"signatures": sha256_file(sig_path), "candidates": sha256_file(out / "phash_candidates.csv")},
        "result": summ})
    print(summ)


if __name__ == "__main__":
    main()
