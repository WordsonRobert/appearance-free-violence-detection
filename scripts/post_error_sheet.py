"""Post hoc (after unblinding): error-taxonomy review sheets for two independent raters (A-004 Q12 a).

python scripts/post_error_sheet.py [--per-cell 10]

Final model = CIGN-3D, selected configuration per protocol (rwf + the 4 LODO targets). Seed-averaged sealed test
scores, threshold = SAP §8 rule on the cell's validation predictions (scripts/unblind.py code). Each test clip falls in
one confusion cell (TP/FP/FN/TN); a seeded random sample (seed 20261213) of --per-cell clips per protocol x cell (all
if fewer) is drawn. Outputs in results/post/error_taxonomy/:
  codebook.md          categories and definitions, fixed before any rating
  sheet_rater1.csv     item_id, local file (scratch/error_clips/<item_id>.<ext>: a renamed local copy, because the
                       original folder names reveal the label), empty `category` and `notes` (no score, label, cell)
  sheet_rater2.csv     the same items in an independently shuffled order
  key.csv              item_id -> clip_id, protocol, true label, prediction, cell, score (kept separate from sheets)
The raters fill `category` (one code from the codebook) blind to each other, the label, the prediction and the score;
scripts/post_error_kappa.py then computes Cohen's kappa. Clips are referenced by opaque id + local path only (no video
content leaves the machine; RWF-2000 is never redistributed). Ledger entry kind post_error_sheet.
"""
import argparse
import importlib.util
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from post_common import CorrectData  # noqa: E402  (D-054: tcfg-filtered sealed scores)
from vio.data.sealing import resolve_path  # noqa: E402
from vio.eval.assemble import cells  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

SEED = 20261213
OUT = ROOT / "results/post/error_taxonomy"
PROTOCOLS = ["rwf", "lodo:rwf2000", "lodo:rlvs", "lodo:hockey", "lodo:scvd"]
CODEBOOK = """# Error-taxonomy codebook (fixed before rating; A-004 Q12)

Rate each clip independently. Pick exactly ONE primary code (`category`), the one that best explains why a
geometry-only (boxes/keypoints/tracks) violence detector could get this clip wrong or right; free text in `notes`.
You do not see the label, the model's prediction or its score. Do not discuss clips with the other rater.

| code | name | definition |
|---|---|---|
| OCC | occlusion / crowd | people overlap heavily or a crowd hides the interaction |
| DARK | low light / poor image | night, low contrast, heavy blur or compression that makes people hard to see |
| CONTACT | non-violent contact | close body contact that is not violence (sport, hugging, dancing, play-fighting) |
| SMALL | small persons / far camera | people occupy a small part of the frame |
| CAMMOV | camera motion | strong camera shake, panning or zoom |
| DETFAIL | person detection failure | people clearly present but likely missed (unusual pose, truncation, edge of frame) |
| BRIEF | brief / ambiguous action | the violent action is very short, partial, or happens off-frame |
| ANNOT | annotation doubt | the clip's violent / non-violent label itself looks questionable |
| CLEAR | clear case | nothing unusual; the clip is easy to judge |
| OTHER | other | none of the above (describe in notes) |
"""


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=10)
    a = ap.parse_args()
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        ub = _mod("unblind_mod", "scripts/unblind.py")
        D = CorrectData(False)
        C = {c.protocol: c for c in cells(families=["cign3d"]) if c.selected and c.members}
        rng = np.random.default_rng(SEED)
        rows = []
        for p in PROTOCOLS:
            c = C[p]
            S = D.scores(c)
            ids = list(S.columns)
            y = D.labels(ids)
            s = S.mean(axis=0).to_numpy()
            pred = (s >= ub.threshold(c)).astype(int)
            cell = np.where(y == 1, np.where(pred == 1, "TP", "FN"), np.where(pred == 1, "FP", "TN"))
            for cc in ("TP", "FP", "FN", "TN"):
                idx = np.flatnonzero(cell == cc)
                take = np.sort(rng.choice(idx, size=min(a.per_cell, len(idx)), replace=False)) if len(idx) else []
                for i in take:
                    rows.append({"clip_id": ids[i], "protocol": p, "label": int(y[i]), "prediction": int(pred[i]),
                                 "cell": cc, "score": float(s[i]), "n_in_cell": int(len(idx))})
        K = pd.DataFrame(rows)
        K.insert(0, "item_id", [f"E{n:04d}" for n in rng.permutation(len(K)) + 1])
        K["path"] = [resolve_path(c, c.split(":")[0], ROOT) for c in K.clip_id]
        clips = ROOT / "scratch/error_clips"  # gitignored, local only (never committed or shared)
        clips.mkdir(parents=True, exist_ok=True)
        files = []
        for iid, c, rel in zip(K.item_id, K.clip_id, K.path):
            src = ROOT / "data/raw" / c.split(":")[0] / rel
            dst = clips / f"{iid}{src.suffix.lower()}"
            shutil.copyfile(src, dst)
            files.append(str(dst.relative_to(ROOT)))
        K["file"] = files
        K.sort_values("item_id").to_csv(OUT / "key.csv", index=False)
        base = K[["item_id", "file"]].assign(category="", notes="")
        base.iloc[rng.permutation(len(base))].to_csv(OUT / "sheet_rater1.csv", index=False)
        base.iloc[rng.permutation(len(base))].to_csv(OUT / "sheet_rater2.csv", index=False)
        (OUT / "codebook.md").write_text(CODEBOOK)
        files = ("codebook.md", "sheet_rater1.csv", "sheet_rater2.csv", "key.csv")
        summary = K.groupby(["protocol", "cell"]).agg(sampled=("item_id", "size"), in_cell=("n_in_cell", "first"))
        summ = {f"{p}|{c}": {"sampled": int(r.sampled), "in_cell": int(r.in_cell)} for (p, c), r in summary.iterrows()}
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": "post-error-sheet", "kind": "post_error_sheet",
                      "status": "failed", "start": t0, "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "error": f"{type(e).__name__}: {str(e)[:400]}"})
        raise
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": "post-error-sheet", "kind": "post_error_sheet", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": {"per_cell": a.per_cell, "seed": SEED},
        "outputs": {f"results/post/error_taxonomy/{f}": sha256_file(OUT / f) for f in files},
        "result": {"n_items": int(len(K)), "per_protocol_cell": summ}})
    print(json.dumps({"n_items": int(len(K)), "per_protocol_cell": summ}))


if __name__ == "__main__":
    main()
