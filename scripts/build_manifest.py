"""Build, split and seal one dataset's manifest; append a ledger entry.

python scripts/build_manifest.py rwf2000 data/raw/rwf2000
python scripts/build_manifest.py scvd data/raw/scvd

Groups at this stage = source_group only; dedup links are merged later (re-run with --links).
RWF: split = train/val/test (val = group-aware 15% of official train); test rows are sealed.
Other datasets: split = 'all' (LODO sources/targets; RLVS folds are built separately).
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402

from vio.data.manifest import build_manifest  # noqa: E402
from vio.data.sealing import seal_manifest  # noqa: E402
from vio.data.splits import check_no_straddle, merge_groups, repeated_group_kfold, rwf_val_split  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402


def vc(series) -> dict:
    return {str(k): int(v) for k, v in series.value_counts().head(10).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("root")
    ap.add_argument("--links", help="csv of confirmed duplicate pairs (clip_a, clip_b)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    df, ignored = build_manifest(ROOT / a.root, a.dataset, workers=a.workers,
                                 probe_cache=ROOT / f"caches/probe/{a.dataset}.parquet")
    links = None
    if a.links:
        lk = pd.read_csv(a.links)
        links = list(zip(lk.clip_a, lk.clip_b))
    df["group_id"] = merge_groups(df, links)
    if a.dataset == "rwf2000":
        df["split"] = rwf_val_split(df)
        sealed = df.split == "test"
    else:
        df["split"] = "all"
        sealed = pd.Series(False, index=df.index)
    check_no_straddle(df, "split")
    folds_hash = None
    if a.dataset == "rlvs":  # repeated group k-fold: 5 folds x 10 repeats (first 2 repeats = pre-registered minimum)
        ok = df[df.decode_ok].reset_index(drop=True)
        folds = repeated_group_kfold(ok, n_splits=5, n_repeats=10)
        fpath = ROOT / "manifests/rlvs_folds.csv"
        folds.to_csv(fpath, index=False)
        gid = dict(zip(ok.clip_id, ok.group_id))
        for (r, f), g in folds.groupby(["repeat", "fold"]):
            tr = {gid[c] for c in g[g.role == "train"].clip_id}
            te = {gid[c] for c in g[g.role == "test"].clip_id}
            assert not (tr & te), f"group straddles train/test in repeat {r} fold {f}"
        folds_hash = sha256_file(fpath)
    info = seal_manifest(df, a.dataset, sealed, repo=ROOT)
    man = ROOT / f"manifests/{a.dataset}_manifest.csv"
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    stats = {
        "n_clips": int(len(df)), "n_ignored_files": len(ignored), "decode_fail": int((~df.decode_ok).sum()),
        "n_groups": int(df.group_id.nunique()), "split_counts": vc(df.split),
        "label_counts_open": vc(df[~sealed].label),
        "fps_values": vc(df.fps.round(2)),
        "resolutions": vc(df.width.astype(str) + "x" + df.height.astype(str)),
        "n_frames_min_median_max": [int(df.n_frames.min()), float(df.n_frames.median()), int(df.n_frames.max())],
        **info,
    }
    (ROOT / f"manifests/{a.dataset}_ignored_files.txt").write_text("\n".join(ignored) + ("\n" if ignored else ""))
    e = ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"manifest-{a.dataset}-{t0}", "kind": "manifest", "status": "ok", "git_commit": commit,
        "start": t0, "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "outputs": {"manifest": sha256_file(man), "rlvs_folds": folds_hash,
                    "links_input": sha256_file(a.links) if a.links else None,
                    "sealed_labels": info["sealed_labels_sha256"]}, "result": stats})
    print(json.dumps(stats, indent=1, default=str))
    print("ledger entry", e["entry_hash"])


if __name__ == "__main__":
    main()
