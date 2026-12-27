"""Contact sheets for dedup candidate pairs (data hygiene; pixels allowed, labels never read).

python scripts/dedup_review_sheet.py --filter straddle --out scratch/dedup_review

Each sheet holds up to 6 pairs; each pair = two rows of 4 evenly spaced frames (clip A over clip B),
annotated with pair index, short ids, partitions and pHash distance. Writes an index CSV
(pair_idx, clip_a, clip_b, distance, part_a, part_b, sheet) next to the sheets.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vio.data.sealing import resolve_path  # noqa: E402
from vio.extract.frames import read_frames, sample_indices  # noqa: E402

RAW = {"rwf2000": "data/raw/rwf2000", "scvd": "data/raw/scvd", "rlvs": "data/raw/rlvs", "hockey": "data/raw/hockey"}
TW, TH = 200, 150


def strip(cid: str, man: pd.DataFrame, text: str, k: int = 4) -> np.ndarray:
    ds = cid.split(":")[0]
    r = man.loc[cid]
    path = ROOT / RAW[ds] / resolve_path(cid, ds, ROOT)
    idx = sample_indices(int(r.n_frames), k + 2)[1:-1] if k < 4 else sample_indices(int(r.n_frames), k)
    frames, _, _, _ = read_frames(str(path), np.asarray(idx))
    tiles = [cv2.resize(f, (TW, TH)) for f in frames] + [np.zeros((TH, TW, 3), np.uint8)] * (k - len(frames))
    row = np.concatenate(tiles, axis=1)
    cv2.rectangle(row, (0, 0), (k * TW, 16), (0, 0, 0), -1)
    cv2.putText(row, text, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", choices=["straddle", "within", "all"], default="straddle")
    ap.add_argument("--sample", type=int, default=0, help="random sample of this many pairs (seeded)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--new-only", action="store_true", help="skip pairs already in the same source_group")
    ap.add_argument("--datasets", nargs="+", default=["rwf2000", "scvd"])
    ap.add_argument("--out", default="scratch/dedup_review")
    ap.add_argument("--candidates", default="manifests/dedup/phash_candidates.csv",
                    help="csv with clip_a, clip_b and a score column (distance or cos)")
    ap.add_argument("--unlinked-only", action="store_true", help="only rows with already_linked == False")
    ap.add_argument("--compact", action="store_true", help="2 frames per clip, A|B on one row, 12 pairs per sheet")
    ap.add_argument("--parts", nargs="*", help="keep pairs whose 'part_a x part_b' (sorted) is in this list")
    a = ap.parse_args()
    man = pd.concat([pd.read_csv(ROOT / f"manifests/{d}_manifest.csv") for d in a.datasets]).set_index("clip_id")
    part = (man.dataset + "/" + man.split.astype(str)).to_dict()
    c = pd.read_csv(ROOT / a.candidates)
    if "distance" not in c.columns:  # DINOv2 candidates: show 1 - cos as the distance column
        c["distance"] = (1 - c["cos"]).round(4)
    if a.unlinked_only:
        c = c[~c.already_linked.astype(bool)]
    c = c[c.clip_a.isin(man.index) & c.clip_b.isin(man.index)].copy()
    c["part_a"], c["part_b"] = c.clip_a.map(part), c.clip_b.map(part)
    if a.filter == "straddle":
        c = c[c.part_a != c.part_b]
    elif a.filter == "within":
        c = c[c.part_a == c.part_b]
    if a.new_only:
        sg = man.source_group.to_dict()
        c = c[c.clip_a.map(sg) != c.clip_b.map(sg)]
    if a.parts:
        key = [" x ".join(sorted((x, y))) for x, y in zip(c.part_a, c.part_b)]
        c = c[[k in set(a.parts) for k in key]]
    if a.sample:
        c = c.sample(n=min(a.sample, len(c)), random_state=a.seed)
    c = c.sort_values(["part_a", "part_b", "distance"]).reset_index(drop=True)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    sheets = []
    if a.compact:
        for s in range(0, len(c), 12):
            rows = []
            for i, r in c.iloc[s : s + 12].iterrows():
                left = strip(r.clip_a, man, f"#{i} {r.part_a} d={r.distance}", k=2)
                right = strip(r.clip_b, man, f"#{i} {r.part_b}", k=2)
                rows.append(np.concatenate([left, np.full((TH, 6, 3), 255, np.uint8), right], axis=1))
                rows.append(np.full((5, rows[-1].shape[1], 3), 255, np.uint8))
            name = f"sheet_{s // 12:03d}.jpg"
            cv2.imwrite(str(out / name), np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 85])
            sheets += [name] * len(c.iloc[s : s + 12])
        c["sheet"] = sheets
        c.insert(0, "pair_idx", c.index)
        c.to_csv(out / "index.csv", index=False)
        print(f"{len(c)} pairs -> {len(set(sheets))} sheets in {out}")
        return
    for s in range(0, len(c), 6):
        rows = []
        for i, r in c.iloc[s : s + 6].iterrows():
            rows.append(strip(r.clip_a, man, f"#{i} A {r.clip_a[-8:]} {r.part_a}  d={r.distance}"))
            rows.append(strip(r.clip_b, man, f"#{i} B {r.clip_b[-8:]} {r.part_b}"))
            rows.append(np.full((6, 4 * TW, 3), 255, np.uint8))
        name = f"sheet_{s // 6:03d}.jpg"
        cv2.imwrite(str(out / name), np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 85])
        sheets += [name] * len(c.iloc[s : s + 6])
    c["sheet"] = sheets
    c.insert(0, "pair_idx", c.index)
    c.to_csv(out / "index.csv", index=False)
    print(f"{len(c)} pairs -> {len(set(sheets))} sheets in {out}")


if __name__ == "__main__":
    main()
