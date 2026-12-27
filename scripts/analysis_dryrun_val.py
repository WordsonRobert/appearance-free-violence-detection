"""Dry run of the confirmatory machinery on VALIDATION predictions (open labels) - a code check before unblinding,
not a result. H1 shape: CIGN-3D vs a pixel model on the 4 LODO protocols (pooled source validation as stand-in for
the targets); H2 shape: CIGN-3D vs a pixel model on RWF val. Writes results/dryrun/val_confirmatory.json.

python scripts/analysis_dryrun_val.py --pixel x3d_s --n-boot 2000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.data.sealing import read_manifest  # noqa: E402
from vio.eval.assemble import cells, val_preds  # noqa: E402
from vio.stats.confirmatory import Target, bootstrap, delong_combined, permutation  # noqa: E402


def groups_for(ids):
    g = {}
    for ds in {c.split(":")[0] for c in ids}:
        m = read_manifest(ds, ROOT)
        g.update(dict(zip(m.clip_id, ds + ":" + m.group_id.astype(str))))
    return np.array([g[c] for c in ids])


def target(name, ca, cb):
    va, vb = val_preds(ca), val_preds(cb)
    ids = sorted(set(va.clip_id) & set(vb.clip_id))
    assert len(ids) == va.clip_id.nunique() == vb.clip_id.nunique(), "validation clip sets differ"
    A = va.pivot(index="seed", columns="clip_id", values="prob")[ids].to_numpy()
    B = vb.pivot(index="seed", columns="clip_id", values="prob")[ids].to_numpy()
    y = va.drop_duplicates("clip_id").set_index("clip_id").loc[ids, "label"].to_numpy()
    _, codes = np.unique(groups_for(ids), return_inverse=True)
    return Target(name, y, codes, A, B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixel", default="x3d_s")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    C = {(c.family, c.protocol): c for c in cells(families=["cign3d", a.pixel])}
    out = {"note": "VALIDATION DRY RUN (code check, not a result; no test data)", "pixel": a.pixel}
    for label, protos in (("H1_shape_lodo", [f"lodo:{d}" for d in ("rwf2000", "rlvs", "hockey", "scvd")]),
                          ("H2_shape_rwf", ["rwf"])):
        if any(C[(a.pixel, p)].selected is None for p in protos):
            out[label] = "pixel family not selected on every protocol yet"
            continue
        T = [target(p, C[("cign3d", p)], C[(a.pixel, p)]) for p in protos]
        t0 = time.time()
        out[label] = {"targets": [t.name for t in T], "n_clips": [int(len(t.y)) for t in T],
                      "bootstrap": bootstrap(T, n_boot=a.n_boot, seed=20261213),
                      "permutation": permutation(T, n_perm=a.n_boot, seed=20261213),
                      "delong": delong_combined(T), "seconds": round(time.time() - t0, 1)}
    (ROOT / "results/dryrun/val_confirmatory.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: (v if isinstance(v, str) else {"est": v["bootstrap"]["estimate"],
                                                        "ci": v["bootstrap"]["ci"], "m": v["bootstrap"]["ci_method"], "s": v["seconds"]})
                      for k, v in out.items() if k.startswith("H")}))


if __name__ == "__main__":
    main()
