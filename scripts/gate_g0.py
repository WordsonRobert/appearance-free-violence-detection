"""Gate G0 (person coverage) on full detection caches. Labels: open (non-sealed) only.

python scripts/gate_g0.py --det rwf2000=caches/det/<key> --det scvd=caches/det/<key> [--conf 0.25]

Writes results/gates/g0.json (generated) and a ledger entry (kind gate_g0) with the decision.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402

from vio.data.sealing import read_manifest  # noqa: E402
from vio.eval.coverage import FRAC_FRAMES, clip_coverage, g0_decision, wilson_ci  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", action="append", required=True, help="dataset=cache_dir")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    rows, inputs = [], {}
    for spec in a.det:
        ds, d = spec.split("=")
        d = ROOT / d
        inputs[ds] = sha256_file(d / "meta.json") if (d / "meta.json").exists() else str(d)
        man = read_manifest(ds, ROOT).set_index("clip_id")
        for p in sorted(d.glob("*.parquet")):
            info = json.loads(p.with_suffix(".json").read_text())
            cid = info["clip_id"]
            c = clip_coverage(pd.read_parquet(p), info["frame_idx"], a.conf)
            rows.append({"dataset": ds, "clip_id": cid, "label": int(man.loc[cid, "label"]),
                         "split": man.loc[cid, "split"], **c})
    cov = pd.DataFrame(rows)
    assert (cov[cov.split == "test"].label == -1).all(), "sealed labels must be -1 in the open manifest"
    dec = g0_decision(cov)
    for ds, v in dec["per_dataset_ge1"].items():
        g = cov[cov.dataset == ds]
        v["wilson95"] = wilson_ci(int((g.frac_ge1 >= FRAC_FRAMES).sum()), len(g))
    if "rwf_violent_open_ge2" in dec:
        v = cov[(cov.dataset == "rwf2000") & (cov.label == 1)]
        dec["rwf_violent_open_ge2"]["wilson95"] = wilson_ci(int((v.frac_ge2 >= FRAC_FRAMES).sum()), len(v))
    dec["conf"] = a.conf
    out = ROOT / "results/gates"
    out.mkdir(parents=True, exist_ok=True)
    (out / "g0.json").write_text(json.dumps(dec, indent=1))
    cov.to_csv(out / "g0_per_clip.csv", index=False)
    t = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"gate-g0-{t}", "kind": "gate_g0", "status": "ok", "start": t, "end": t,
        "config": {"conf": a.conf, "det_caches": inputs},
        "outputs": {"g0.json": sha256_file(out / "g0.json"), "g0_per_clip.csv": sha256_file(out / "g0_per_clip.csv")},
        "result": dec})
    print(json.dumps(dec, indent=1))


if __name__ == "__main__":
    main()
