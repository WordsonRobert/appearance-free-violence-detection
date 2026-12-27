"""Post hoc (after unblinding; Family 4, exploratory) — A-004 Q9 variance decomposition (F10) and learning curves (F12).

python scripts/post_vd_lc.py   -> results/post/variance_decomposition/vd.json, results/post/learning_curves/lc.json

Variance decomposition (CIGN-3D, RWF, selected configuration c3; one model per run; one source varied at a time over
10 levels, all others at 0; runs tagged -vd<source><level>, ledger config vd_source/vd_level): per source, the SD and
variance of the RWF test AUROC (and validation AUROC) over its 10 levels, and each source's share of the summed
variance (one-at-a-time design: shares describe sensitivity, not an additive decomposition). The hardware comparison
(A-004 Q10 b) is descriptive only and lives elsewhere.
Learning curves (CIGN-3D, selected configuration per protocol, seeds 0-2): test AUROC (seed-averaged) at training
fractions 0.1/0.25/0.5 (runs with train_frac, test_scores.parquet) and 1.0 (the main selected runs' sealed test
predictions), per protocol, with 95% hierarchical-bootstrap CIs (2,000 replicates; descriptive).
"""
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from post_common import CorrectData  # noqa: E402  (D-054: tcfg-filtered sealed scores)
from vio.eval.assemble import cells  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.integrity.ledger import live_entries  # noqa: E402
from vio.integrity.rundirs import find_run_dir  # noqa: E402
from vio.stats.bootstrap import hierarchical_bootstrap  # noqa: E402

PROTOS = ["rwf", "lodo:rwf2000", "lodo:rlvs", "lodo:hockey", "lodo:scvd"]


def _unblind():
    spec = importlib.util.spec_from_file_location("unblind", ROOT / "scripts/unblind.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ci(D, ids, S):
    y = D.labels(ids)
    b = hierarchical_bootstrap(y, {"m": S}, lambda yy, d: auroc(yy, d["m"]), groups=D.groups(ids), n_boot=2000,
                               seed=20261213)
    return float(auroc(y, S.mean(0))), [float(b["pct_ci"][0]), float(b["pct_ci"][1])]  # percentile CI (descriptive)


def main():
    if not (ROOT / "UNBLINDED.lock").exists():
        raise SystemExit("post hoc analysis: runs only after unblinding")
    D = CorrectData(False)
    E = live_entries(ROOT / "ledger/ledger.jsonl")
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ok = [e for e in E if e.get("kind") == "train_pg" and e.get("status") == "ok"]

    # --- variance decomposition
    vd_rows = []
    for e in ok:
        c = e.get("config") or {}
        if "vd_source" not in c:
            continue
        t = pd.read_parquet(find_run_dir(ROOT, e["job_id"]) / "test_scores.parquet")
        ids = list(t.clip_id)
        vd_rows.append({"source": c["vd_source"], "level": int(c["vd_level"]), "run_id": e["job_id"],
                        "test_auroc": float(auroc(D.labels(ids), t.prob.to_numpy())),
                        "val_auroc": float(e["result"]["val_auroc_mean"])})
    vd = pd.DataFrame(vd_rows).sort_values(["source", "level"]).drop_duplicates(["source", "level"], keep="last")
    per = {}
    for s, g in vd.groupby("source"):
        per[s] = {"n_levels": int(len(g)), "test_auroc_mean": float(g.test_auroc.mean()),
                  "test_auroc_sd": float(g.test_auroc.std(ddof=1)), "test_auroc_var": float(g.test_auroc.var(ddof=1)),
                  "val_auroc_sd": float(g.val_auroc.std(ddof=1)), "levels": g[["level", "test_auroc", "val_auroc"]].to_dict("records")}
    tot = sum(v["test_auroc_var"] for v in per.values())
    for v in per.values():
        v["share_of_summed_test_variance"] = v["test_auroc_var"] / tot if tot else float("nan")
    d1 = ROOT / "results/post/variance_decomposition"
    d1.mkdir(parents=True, exist_ok=True)
    (d1 / "vd.json").write_text(json.dumps({"note": "post hoc, Family 4 exploratory; one-at-a-time (A-004 Q9)",
                                            "model": "cign3d", "protocol": "rwf", "sources": per}, indent=1))
    vd.to_csv(d1 / "vd_runs.csv", index=False)

    # --- learning curves
    C = {(c.family, c.protocol): c for c in cells(families=["cign3d"]) if c.selected and c.members}
    lc = []
    for e in ok:
        c = e.get("config") or {}
        if "train_frac" not in c or c.get("vd_source"):
            continue
        t = pd.read_parquet(find_run_dir(ROOT, e["job_id"]) / "test_scores.parquet")
        S = t.pivot_table(index="seed", columns="clip_id", values="prob")
        ids = list(S.columns)
        a, cint = ci(D, ids, S.to_numpy())
        lc.append({"protocol": c["protocol"], "train_frac": float(c["train_frac"]), "n_train": int(e["result"]["n_train"]),
                   "test_auroc": a, "ci95": cint, "run_id": e["job_id"]})
    for p in PROTOS:
        S = D.scores(C[("cign3d", p)])
        ids = list(S.columns)
        a, cint = ci(D, ids, S.to_numpy())
        lc.append({"protocol": p, "train_frac": 1.0, "n_train": None, "test_auroc": a, "ci95": cint,
                   "run_id": [m.run_id for m in C[("cign3d", p)].members]})
    lcd = pd.DataFrame(lc).sort_values(["protocol", "train_frac"]).drop_duplicates(["protocol", "train_frac"], keep="last")
    d2 = ROOT / "results/post/learning_curves"
    d2.mkdir(parents=True, exist_ok=True)
    (d2 / "lc.json").write_text(json.dumps({"note": "post hoc, Family 4 exploratory", "model": "cign3d",
                                            "rows": lcd.to_dict("records")}, indent=1, default=str))
    outs = {str(p.relative_to(ROOT)): sha256_file(p) for d in (d1, d2) for p in sorted(d.iterdir())}
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"post-vd-lc-{t0[:16]}", "kind": "post_vd_lc", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": {}, "outputs": outs,
        "result": {"vd_runs": int(len(vd)), "lc_rows": int(len(lcd))}})
    print(json.dumps({s: {k: round(v[k], 4) for k in ("test_auroc_mean", "test_auroc_sd", "share_of_summed_test_variance")}
                      for s, v in per.items()}))
    print(lcd[["protocol", "train_frac", "n_train", "test_auroc"]].round(4).to_string())


if __name__ == "__main__":
    main()
