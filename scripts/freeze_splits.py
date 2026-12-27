"""Freeze the computed source-validation partitions as committed, hashed files (SAP amendment A-001, 2026-12-24).

Before this, vio.data.protocols recomputed two partitions at run time with StratifiedGroupKFold(shuffle=True), whose
output changed between scikit-learn 1.7.2 and 1.8.0 (results/audit/sgkf_1.7.2_vs_1.8.0.diff). The canonical partition is
the one every laptop run used (scikit-learn 1.9.1; results/audit/split_diff_skl191_vs_skl152.json).
Writes (from the CURRENT environment, which must be scikit-learn >= 1.8):
  manifests/splits/lodo_source_partition.csv   dataset, clip_id, role (train|val) for rlvs, hockey, scvd as LODO sources
  manifests/splits/rlvs_inner_partition.csv    repeat, fold, clip_id, role (train|val) inside each RLVS outer-train fold
  manifests/splits/SPLITS.json                 sha256 of both files + combined sha256 (the frozen split hash)
Reads training labels of non-sealed clips only (as protocol_split always did); no test labels.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.data.sealing import open_labels, read_manifest  # noqa: E402
from vio.data.splits import SPLIT_SEED  # noqa: E402


def main():
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    assert (major, minor) >= (1, 8), f"needs scikit-learn >= 1.8 (fixed StratifiedGroupKFold), got {sklearn.__version__}"
    out = ROOT / "manifests/splits"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in ("rlvs", "hockey", "scvd"):
        m = read_manifest(ds, ROOT)
        m = m[m.decode_ok].reset_index(drop=True)
        y = open_labels(m.clip_id, ds, ROOT).to_numpy()
        tr_i, va_i = next(iter(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SPLIT_SEED)
                               .split(m, y, groups=m.group_id)))
        rows += [(ds, c, "train") for c in m.clip_id.iloc[tr_i]] + [(ds, c, "val") for c in m.clip_id.iloc[va_i]]
    pd.DataFrame(rows, columns=["dataset", "clip_id", "role"]).to_csv(out / "lodo_source_partition.csv", index=False)
    rows = []
    folds = pd.read_csv(ROOT / "manifests/rlvs_folds.csv")
    for r in sorted(folds.repeat.unique()):
        for f in sorted(folds.fold.unique()):
            tr = folds[(folds.repeat == r) & (folds.fold == f) & (folds.role == "train")].clip_id
            m = read_manifest("rlvs", ROOT).set_index("clip_id").loc[list(tr)].reset_index()
            m = m[m.decode_ok].reset_index(drop=True)
            y = open_labels(m.clip_id, "rlvs", ROOT).to_numpy()
            tr_i, va_i = next(iter(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED + int(r))
                                   .split(m, y, groups=m.group_id)))
            rows += [(r, f, c, "train") for c in m.clip_id.iloc[tr_i]] + [(r, f, c, "val") for c in m.clip_id.iloc[va_i]]
    pd.DataFrame(rows, columns=["repeat", "fold", "clip_id", "role"]).to_csv(out / "rlvs_inner_partition.csv", index=False)
    files = {f: hashlib.sha256((out / f).read_bytes()).hexdigest()
             for f in ("lodo_source_partition.csv", "rlvs_inner_partition.csv")}
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    (out / "SPLITS.json").write_text(json.dumps({"files": files, "split_sha256": combined,
                                                 "made_with": {"scikit-learn": sklearn.__version__},
                                                 "amendment": "A-001 (docs/SAP_AMENDMENTS.md)"}, indent=1) + "\n")
    print(json.dumps({"split_sha256": combined, **files}))


if __name__ == "__main__":
    main()
