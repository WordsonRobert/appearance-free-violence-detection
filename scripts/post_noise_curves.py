"""POST HOC (after unblinding; exploratory, Family 4): pose-noise curves (F5) and geometric corruptions (T9).

python scripts/post_noise_curves.py [--specs ...] [--n-boot 1000]

Re-scores the saved checkpoints of the selected cells of CIGN-3D, pg-L3 and pg-L4 on the test sets (RWF official
test + the 4 LODO target sets) after a deterministic corruption of the cached extraction inputs, rebuilding graphs
and 3D lifts with the frozen builders (scripts/post_geom_common.py; transform definitions there, fixed before any
result was looked at). Specs: none (cached inputs, = the sealed test predictions), jitter:{0.1,0.2,0.3,0.4},
dropout:{0.1,0.2,0.3,0.4} (keypoint noise "0-40%"), conf:{0.4,0.6} (detector-confidence filtering).
Per spec, family, protocol: seed-averaged AUROC + percentile 95% CI (class-stratified dedup-group bootstrap) and P2
(mean over the 4 LODO targets). Resumable: one JSON per spec in results/post/noise_curves/; seed-level predictions in
preds_<spec>.parquet. One ledger entry (kind post_noise_curves) when all specs are done. L0-fixed is not included
(different input pipeline, scripts/train_l0.py; not cheap to rebuild).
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
import post_geom_common as P  # noqa: E402
from vio.data.protocols import load_graphs, load_lift, protocol_test  # noqa: E402
from vio.eval.assemble import cells  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

FAMS = ["cign3d", "pg-L3", "pg-L4"]
PROTOS = ["rwf", "lodo:rwf2000", "lodo:rlvs", "lodo:hockey", "lodo:scvd"]
SPECS = (["none"] + [f"jitter:{p}" for p in (0.1, 0.2, 0.3, 0.4)] + [f"dropout:{p}" for p in (0.1, 0.2, 0.3, 0.4)]
         + ["conf:0.4", "conf:0.6"])
OUT = ROOT / "results/post/noise_curves"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", nargs="*", default=SPECS)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    C = {(c.family, c.protocol): c for c in cells(families=FAMS) if c.selected}
    pid = {p: protocol_test(p) for p in PROTOS}
    lab = {p: P.test_labels(pid[p]) for p in PROTOS}
    grp = {p: P.groups_of(pid[p]) for p in PROTOS}
    for spec in a.specs:
        f = OUT / f"spec_{spec.replace(':', '_')}.json"
        if f.exists():
            print("done", spec)
            continue
        st = time.time()
        res, preds = {fam: {} for fam in FAMS}, []
        for p in PROTOS:  # one protocol at a time (host RAM)
            ids = pid[p]
            if spec == "none":
                G, _ = load_graphs(ids)
                Z, _ = load_lift(ids)
            else:
                G, Z = P.rebuild(ids, spec, need3d=True, workers=a.workers)
            for fam in FAMS:
                df = P.score_cell(C[(fam, p)], G, Z, ids)
                S = df.pivot_table(index="clip_id", columns="seed", values="prob").loc[ids]
                res[fam][p] = {**P.auroc_ci(lab[p], S.mean(axis=1).to_numpy(), grp[p], a.n_boot),
                               "k_seeds": int(S.shape[1])}
                preds.append(df.assign(family=fam, protocol=p, spec=spec))
            del G, Z
        for fam in FAMS:
            res[fam]["P2_mean_lodo_auroc"] = float(np.mean([res[fam][p]["auroc"] for p in PROTOS[1:]]))
        pd.concat(preds).to_parquet(OUT / f"preds_{spec.replace(':', '_')}.parquet", index=False)
        P.dump(f, {"spec": spec, "results": res, "seconds": round(time.time() - st, 1),
                   "note": "POST HOC, exploratory (Family 4); transform definitions in scripts/post_geom_common.py"})
        print(json.dumps({"spec": spec, "seconds": round(time.time() - st, 1),
                          **{fam: round(res[fam]["P2_mean_lodo_auroc"], 4) for fam in FAMS},
                          **{f"{fam}_rwf": round(res[fam]["rwf"]["auroc"], 4) for fam in FAMS}}), flush=True)
    done = [s for s in SPECS if (OUT / f"spec_{s.replace(':', '_')}.json").exists()]
    if len(done) == len(SPECS):
        summ = {s: json.loads((OUT / f"spec_{s.replace(':', '_')}.json").read_text())["results"] for s in SPECS}
        P.dump(OUT / "summary.json", summ)
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": "post-noise-curves", "kind": "post_noise_curves", "status": "ok", "start": t0,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": {"families": FAMS, "protocols": PROTOS, "specs": SPECS, "n_boot": a.n_boot, "post_hoc": True},
            "outputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(OUT.glob("*")) if p.is_file()}})


if __name__ == "__main__":
    main()
