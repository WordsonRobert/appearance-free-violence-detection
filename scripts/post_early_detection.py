"""POST HOC (after unblinding; exploratory, Family 4): early detection (F11).

python scripts/post_early_detection.py [--part geom|pixel|all]

Pre-declared (2026-12-27, before any result): a model sees only the first fraction f in {0.25, 0.50, 0.75} of each
test clip (f = 1.0 is the full clip = the sealed test predictions / the clean corruption pass).
- Geometric (CIGN-3D, selected configuration, all seeds 0-2): the clip's sampled frame list is truncated to its first
  ceil(f*n) frames before the frozen graph builder and the MotionBERT lift (post_geom_common transform trunc:<f>);
  the model's T = 32 temporal slots are re-sampled uniformly over the shorter span (padding as for short clips).
- Pixel (VideoMAE-B, X3D-S, MobileNetV2-BiLSTM, selected configuration): only the first ceil(f*n) of the n cached
  frames are sampled (post_corruptions dataset, spec trunc:<f>); SUBSET: seed-0 checkpoint per cell (as T9).
Protocols: RWF official test + the 4 LODO target sets; seed-averaged AUROC with percentile 95% CI
(class-stratified dedup-group bootstrap) and P2 (mean over LODO). Outputs results/post/early_detection/; one ledger
entry (kind post_early_detection) when both parts are done. Resumable.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import post_corruptions as PC  # noqa: E402
import post_geom_common as P  # noqa: E402

FRACS = [0.25, 0.5, 0.75]
PROTOS = PC.PROTOS
OUT = ROOT / "results/post/early_detection"
OUT.mkdir(parents=True, exist_ok=True)


def geom(n_boot, workers):
    from vio.data.protocols import protocol_test
    from vio.eval.assemble import cells
    C = {(c.family, c.protocol): c for c in cells(families=["cign3d"]) if c.selected}
    pid = {p: protocol_test(p) for p in PROTOS}
    for f in FRACS:
        spec = f"trunc:{f}"
        out = OUT / f"cign3d__{spec.replace(':', '_')}.json"
        if out.exists():
            continue
        st = time.time()
        res, rows = {}, []
        for p in PROTOS:
            ids = pid[p]
            G, Z = P.rebuild(ids, spec, need3d=True, workers=workers)
            df = P.score_cell(C[("cign3d", p)], G, Z, ids)
            S = df.pivot_table(index="clip_id", columns="seed", values="prob").loc[ids]
            res[p] = {**P.auroc_ci(P.test_labels(ids), S.mean(axis=1).to_numpy(), P.groups_of(ids), n_boot),
                      "k_seeds": int(S.shape[1])}
            rows.append(df.assign(protocol=p))
            del G, Z
        res["P2_mean_lodo_auroc"] = float(np.mean([res[p]["auroc"] for p in PROTOS[1:]]))
        pd.concat(rows).to_parquet(out.with_suffix(".parquet"), index=False)
        P.dump(out, {"model": "cign3d", "spec": spec, "results": res, "seconds": round(time.time() - st, 1),
                     "note": "POST HOC, exploratory (Family 4; early detection)"})
        print(json.dumps({"model": "cign3d", "spec": spec, "rwf": round(res["rwf"]["auroc"], 4),
                          "P2": round(res["P2_mean_lodo_auroc"], 4)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["geom", "pixel", "all"], default="all")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--models", nargs="*", default=PC.MODELS, help="pixel models")
    a = ap.parse_args()
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if a.part in ("geom", "all"):
        geom(a.n_boot, a.workers)
    if a.part in ("pixel", "all"):
        for m in a.models:
            PC.run_grid([m], [f"trunc:{f}" for f in FRACS], OUT, a.batch, a.workers, a.n_boot, "early detection")
    need = [OUT / f"{m}__trunc_{f}.json" for m in ["cign3d"] + PC.MODELS for f in FRACS]
    if all(f.exists() for f in need):
        from vio.integrity import ledger
        from vio.integrity.hashing import sha256_file
        P.dump(OUT / "summary.json", {f.stem: json.loads(f.read_text())["results"] for f in need})
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": "post-early-detection", "kind": "post_early_detection", "status": "ok", "start": t0,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": {"fractions": FRACS, "models": ["cign3d"] + PC.MODELS, "protocols": PROTOS,
                       "pixel_subset": "seed-0 checkpoint per cell", "post_hoc": True},
            "outputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(OUT.glob("*")) if p.is_file()}})


if __name__ == "__main__":
    main()
