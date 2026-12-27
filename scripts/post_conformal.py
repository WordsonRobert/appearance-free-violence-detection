"""Post hoc (after unblinding; Family 4, exploratory) — SAP §9 conformal false-alarm control, figure F6.

python scripts/post_conformal.py --score cign3d [videomae_b x3d_s mnv2_bilstm]   (bank scores, cached)
python scripts/post_conformal.py --analyze                                         (thresholds + realised FPR)

Bank for LODO target t (SAP §9, D-032): every open-label non-violent clip of t's three source datasets (RWF:
train+val only), one score per clip (seed-averaged over the selected members of the cell lodo:t). Note: the bank
contains source training clips (as frozen in the SAP), whose scores are optimistic. Targets alpha in {0.14%, 0.7%}
(~1 and ~5 false alarms per camera-hour at 720 clips/h). Variants: marginal CRC (needs n >= 1/alpha - 1) and RCPS /
Clopper-Pearson at delta = 0.1 (zero-exceedance feasibility n >= ln(delta)/ln(1-alpha)); infeasible cells are
reported "not attainable", never relaxed. Reported per target: threshold, realised FPR on the target's negatives,
realised alarms per camera-hour, recall on the target's positives at that threshold. The weighted (density-ratio)
CRC variant is not computed (labelled heuristic in the SAP; not done).
"""
import argparse
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from post_common import CorrectData  # noqa: E402  (D-054: tcfg-filtered sealed scores)
sys.path.insert(0, str(ROOT / "scripts"))
from vio.data.protocols import DATASETS  # noqa: E402
from vio.data.sealing import read_manifest  # noqa: E402
from vio.eval.assemble import cells  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.stats.conformal import alarms_per_hour, crc_threshold, rcps_threshold, realized_fpr  # noqa: E402

LODO = ["lodo:rwf2000", "lodo:rlvs", "lodo:hockey", "lodo:scvd"]
ALPHAS = {"1_per_hour": 1 / 720, "5_per_hour": 5 / 720}
DELTA = 0.1
OUT = ROOT / "results/post/conformal"


def bank_ids(target: str) -> list[str]:
    ids = []
    for ds in DATASETS:
        if ds == target:
            continue
        m = read_manifest(ds, ROOT)
        m = m[m.decode_ok]
        if ds == "rwf2000":
            m = m[m.split.isin(["train", "val"])]
        ids += list(m[m.label == 0].clip_id)
    return ids


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def score_geometric(cell, ids):
    import post_geom_common as G
    from vio.data.protocols import load_graphs, load_lift

    g, _ = load_graphs(ids)
    z, _ = load_lift(ids) if cell.family == "cign3d" or cell.family in ("pg-L5", "pg-L7", "pg-L8") else (None, None)
    return G.score_cell(cell, g, z, ids)


def score_pixel(cell, ids):
    import torch

    tp = _load("train_pixel", ROOT / "scripts/train_pixel.py")
    from vio.integrity.rundirs import find_run_dir

    rows = []
    for m in cell.members:
        run = find_run_dir(ROOT, m.run_id)
        for s in m.seeds:
            st = torch.load(run / f"ckpt_seed{s}.pt", map_location="cpu", weights_only=True)
            p = tp.score(cell.family, st, ids, "cuda", 4, 4)
            rows += [{"clip_id": c, "seed": s, "prob": float(v)} for c, v in zip(ids, p)]
            torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def do_score(families):
    OUT.mkdir(parents=True, exist_ok=True)
    C = {(c.family, c.protocol): c for c in cells() if c.selected and c.members}
    for fam in families:
        for p in LODO:
            f = OUT / f"bank_{fam}_{p.replace(':', '_')}.parquet"
            if f.exists():
                continue
            ids = bank_ids(p[5:])
            df = (score_pixel if fam in ("videomae_b", "x3d_s", "mnv2_bilstm") else score_geometric)(C[(fam, p)], ids)
            df.to_parquet(f, index=False)
            print(f"scored {fam} {p}: {df.clip_id.nunique()} bank clips", flush=True)


def analyze():
    D = CorrectData(False)
    C = {(c.family, c.protocol): c for c in cells() if c.selected and c.members}
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for f in sorted(OUT.glob("bank_*.parquet")):
        fam, p = f.stem[5:].rsplit("_lodo_", 1)
        p = "lodo:" + p
        bank = pd.read_parquet(f).groupby("clip_id").prob.mean().to_numpy()
        S = D.scores(C[(fam, p)])
        ids = list(S.columns)
        y = D.labels(ids)
        s = S.mean(axis=0).to_numpy()
        n = len(bank)
        for name, a in ALPHAS.items():
            for variant in ("crc", "rcps"):
                need = (1 / a - 1) if variant == "crc" else math.log(DELTA) / math.log(1 - a)
                lam = crc_threshold(bank, a) if variant == "crc" else rcps_threshold(bank, a, DELTA)
                r = {"family": fam, "protocol": p, "alpha_name": name, "alpha": a, "variant": variant, "bank_n": n,
                     "bank_n_needed": need, "attainable": bool(np.isfinite(lam) and n >= need)}
                if r["attainable"]:
                    fpr = realized_fpr(s[y == 0], lam)
                    r.update({"threshold": float(lam), "realised_fpr": fpr, "realised_alarms_per_hour": alarms_per_hour(fpr),
                              "recall": float((s[y == 1] >= lam).mean()), "target_alarms_per_hour": alarms_per_hour(a),
                              "coverage_break": bool(fpr > a)})
                rows.append(r)
    (OUT / "conformal.json").write_text(json.dumps({"note": "post hoc (after unblinding), Family 4 exploratory",
                                                    "delta": DELTA, "rows": rows}, indent=1))
    pd.DataFrame(rows).to_csv(OUT / "conformal_table.csv", index=False)
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"post-conformal-{t0[:10]}", "kind": "post_conformal", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": {"alphas": ALPHAS, "delta": DELTA},
        "outputs": {str(q.relative_to(ROOT)): sha256_file(q) for q in sorted(OUT.iterdir())},
        "result": {"n_rows": len(rows)}})
    df = pd.DataFrame(rows)
    cols = ["family", "protocol", "alpha_name", "variant", "bank_n", "attainable", "realised_alarms_per_hour", "recall"]
    print(df[[c for c in cols if c in df]].round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", nargs="*")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if not (ROOT / "UNBLINDED.lock").exists():
        raise SystemExit("post hoc analysis: runs only after unblinding")
    if a.score:
        do_score(a.score)
    if a.analyze:
        analyze()


if __name__ == "__main__":
    main()
