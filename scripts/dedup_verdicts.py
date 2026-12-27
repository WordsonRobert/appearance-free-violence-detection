"""Record dedup verdicts (visual review on contact sheets) and the resulting link set.

python scripts/dedup_verdicts.py \
    --review scratch/dedup_review:straddle_all --review scratch/dedup_review_rwf_within:rwf_within_new_all \
    --review scratch/dedup_review_scvd_sample:scvd_within_new_sample24 \
    --non-match "" --same-camera "straddle_all:15,77;rwf_within_new_all:42;scvd_within_new_sample24:15,19,20,21,22,23"

Verdicts are the reviewer's (Claude Code) visual judgements, passed explicitly as arguments; every reviewed pair not
listed in --non-match is a match. Pairs not reviewed are auto-accepted as matches iff pHash distance <= threshold or
DINOv2 cosine >= min_cos, justified by the reviewed precision (D-013, D-014). Outputs (committed):
  manifests/dedup/verdicts.csv   one row per reviewed pair (+ sheet sha256)
  manifests/dedup/links.csv      all accepted links (clip_a, clip_b, distance, source: reviewed|auto)
  manifests/dedup/cross_dataset_links.csv  subset with different datasets (for target-set removal)
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402

from vio.eval.coverage import wilson_ci  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402


def parse_sets(spec: str) -> dict:
    out = {}
    for part in filter(None, spec.split(";")):
        name, idx = part.split(":")
        out[name] = {int(i) for i in idx.split(",") if i}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", action="append", required=True, help="dir:review_set_name")
    ap.add_argument("--non-match", default="", help="set:i,j;set2:k")
    ap.add_argument("--same-camera", default="", help="set:i,j;... (match subtype)")
    ap.add_argument("--threshold", type=float, default=10)
    ap.add_argument("--dinov2", default="manifests/dedup/dinov2_candidates.csv")
    ap.add_argument("--min-cos", type=float, default=0.90)
    ap.add_argument("--review-only-datasets", nargs="*", default=[],
                    help="pairs involving these datasets are linked only if reviewed as a match (D-023)")
    a = ap.parse_args()
    nonm, samecam = parse_sets(a.non_match), parse_sets(a.same_camera)
    rows = []
    for spec in a.review:
        d, name = spec.split(":")
        idx = pd.read_csv(ROOT / d / "index.csv")
        sheet_sha = {s: sha256_file(ROOT / d / s) for s in idx.sheet.unique()}
        for r in idx.itertuples():
            match = r.pair_idx not in nonm.get(name, set())
            rows.append({"review_set": name, "pair_idx": r.pair_idx, "clip_a": r.clip_a, "clip_b": r.clip_b,
                         "distance": r.distance, "verdict": "match" if match else "non_match",
                         "subtype": ("same_camera" if r.pair_idx in samecam.get(name, set()) else "same_footage")
                         if match else "", "reviewer": "claude-code", "method": "contact_sheet_4frames",
                         "sheet": f"{d}/{r.sheet}", "sheet_sha256": sheet_sha[r.sheet]})
    v = pd.DataFrame(rows)
    out = ROOT / "manifests/dedup"
    v.to_csv(out / "verdicts.csv", index=False)
    key = lambda a_, b_: tuple(sorted((a_, b_)))  # noqa: E731
    reviewed = {key(r.clip_a, r.clip_b): r.verdict for r in v.itertuples()}
    ro = set(a.review_only_datasets)

    def auto_ok(k):
        return not ({k[0].split(":")[0], k[1].split(":")[0]} & ro)

    cand = pd.read_csv(out / "phash_candidates.csv")
    links = []
    for r in cand.itertuples():
        k = key(r.clip_a, r.clip_b)
        if k in reviewed:
            if reviewed[k] == "match":
                links.append((*k, r.distance, "reviewed"))
        elif r.distance <= a.threshold and auto_ok(k):
            links.append((*k, r.distance, "auto"))
    have = {(x, y) for x, y, *_ in links}
    dpath = ROOT / a.dinov2
    if dpath.exists():
        dc = pd.read_csv(dpath)
        for r in dc.itertuples():
            k = key(r.clip_a, r.clip_b)
            if k in have:
                continue
            if k in reviewed:
                if reviewed[k] == "match":
                    links.append((*k, round(1 - r.cos, 4), "reviewed_dinov2"))
                    have.add(k)
            elif r.cos >= a.min_cos and auto_ok(k):
                links.append((*k, round(1 - r.cos, 4), "auto_dinov2"))
                have.add(k)
    L = pd.DataFrame(links, columns=["clip_a", "clip_b", "distance", "source"])
    L.to_csv(out / "links.csv", index=False)
    cross = L[L.clip_a.str.split(":").str[0] != L.clip_b.str.split(":").str[0]]
    cross.to_csv(out / "cross_dataset_links.csv", index=False)
    n_rev, n_match = len(v), int((v.verdict == "match").sum())
    lo, hi = wilson_ci(n_match, n_rev)
    summ = {"n_reviewed": n_rev, "n_match": n_match, "precision_wilson95": [round(lo, 4), round(hi, 4)],
            "n_links": len(L), "n_links_reviewed": int((L.source == "reviewed").sum()),
            "n_links_auto": int((L.source == "auto").sum()),
            "n_links_reviewed_dinov2": int((L.source == "reviewed_dinov2").sum()),
            "n_links_auto_dinov2": int((L.source == "auto_dinov2").sum()), "n_cross_dataset_links": len(cross),
            "by_set": {k: int(n) for k, n in v.review_set.value_counts().items()}}
    t = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"dedup-verdicts-{t}", "kind": "dedup_verdicts", "status": "ok", "start": t, "end": t,
        "config": {"review_only_datasets": sorted(ro), "threshold": a.threshold, "min_cos": a.min_cos, "review_sets": a.review, "non_match": a.non_match,
                   "same_camera": a.same_camera},
        "outputs": {**{f: sha256_file(out / f) for f in ["verdicts.csv", "links.csv", "cross_dataset_links.csv"]},
                    "phash_candidates": sha256_file(out / "phash_candidates.csv"),
                    "dinov2_candidates": sha256_file(dpath) if dpath.exists() else None},
        "result": summ})
    print(summ)


if __name__ == "__main__":
    main()
