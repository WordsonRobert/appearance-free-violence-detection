"""Post hoc (after unblinding; Family 4, exploratory, BH q = 0.10) — A-002 Q7 reduced multiverse, figure F4.

python scripts/post_multiverse.py [--n-boot 10000]  -> results/post/multiverse/multiverse.json + ledger (post_multiverse)

Specs = detector confidence tau in {0.25, 0.40, 0.50} x edge rule in {complete, kNN-3, radius} (9 specs; CIGN-3D,
selected configuration per protocol, seeds 0-2; sealed test predictions of the 45 multiverse runs). Per spec: test
AUROC per protocol (seed-averaged), P2 = mean over the 4 LODO targets, and the P2 contrast vs the H1 comparator
(VideoMAE-B, fixed) with the same hierarchical bootstrap / permutation machinery as H1. BH q = 0.10 over the 9
one-sided permutation p-values. SAP §10 robustness criterion: P2 contrast positive in >= 80% of specs and the median
spec significant. Partial variance decomposition (A-002 Q7): per-seed LODO AUROC ~ tau + edge + target (OLS, type-II
sums of squares), share of variance by factor. The main specification (selected runs) is reported as a reference.
"""
import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from post_common import CorrectData  # noqa: E402  (D-054: tcfg-filtered sealed scores)
from vio.eval.assemble import Cell, Member, cells  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.integrity.ledger import live_entries  # noqa: E402

LODO = ["lodo:rwf2000", "lodo:rlvs", "lodo:hockey", "lodo:scvd"]
PROTOS = ["rwf"] + LODO


def _unblind():
    spec = importlib.util.spec_from_file_location("unblind", ROOT / "scripts/unblind.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bh(ps, q=0.10):
    ps = np.asarray(ps)
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m)
    running = 1.0
    for k in range(m - 1, -1, -1):
        i = order[k]
        running = min(running, ps[i] * m / (k + 1))
        adj[i] = running
    return adj.tolist(), (adj <= q).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()
    if not (ROOT / "UNBLINDED.lock").exists():
        raise SystemExit("post hoc analysis: runs only after unblinding")
    U = _unblind()
    D = CorrectData(False)
    E = live_entries(ROOT / "ledger/ledger.jsonl")
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    comp = json.loads((ROOT / "results/audit/h1_comparator.json").read_text())["h1_comparator"]
    CELLS = {(c.family, c.protocol): c for c in cells() if c.selected and c.members}
    mv = [e for e in E if e.get("kind") == "train_pg" and e.get("status") == "ok" and "mv_conf" in (e.get("config") or {})]
    specs = {}
    for e in mv:
        c = e["config"]
        key = (float(c["mv_conf"]), c.get("mv_edge", "complete"))
        specs.setdefault(key, {})[c["protocol"]] = Cell("cign3d", c["protocol"], c["tcfg"],
                                                        [Member(e["job_id"], c["seeds"], c["tcfg"], "train_pg")])
    rows, per_seed = [], []
    for key in sorted(specs):
        sp = specs[key]
        if set(sp) != set(PROTOS):
            raise SystemExit(f"spec {key} incomplete: {sorted(sp)}")
        au = {}
        for p in PROTOS:
            S = D.scores(sp[p])
            y = D.labels(list(S.columns))
            au[p] = auroc(y, S.mean(axis=0).to_numpy())
            if p in LODO:
                for s in S.index:
                    per_seed.append({"tau": key[0], "edge": key[1], "target": p, "seed": int(s),
                                     "auroc": auroc(y, S.loc[s].to_numpy())})
        r = U.contrast([U.make_target(D, sp[p], CELLS[(comp, p)]) for p in LODO], a.n_boot, 0.0)
        rows.append({"tau": key[0], "edge": key[1], "auroc": au, "P2": float(np.mean([au[p] for p in LODO])),
                     "contrast_vs_comparator": r["bootstrap"]["estimate"], "ci": r["bootstrap"]["ci"],
                     "p_one_sided": r["permutation"]["p_one_sided"], "runs": {p: sp[p].members[0].run_id for p in PROTOS}})
    adj, rej = bh([r["p_one_sided"] for r in rows])
    for r, q, k in zip(rows, adj, rej):
        r["p_bh"], r["significant_bh_q10"] = q, bool(k)
    pos = np.mean([r["contrast_vs_comparator"] > 0 for r in rows])
    med = sorted(rows, key=lambda r: r["contrast_vs_comparator"])[len(rows) // 2]
    crit = {"share_specs_contrast_positive": float(pos), "median_spec": [med["tau"], med["edge"]],
            "median_spec_significant": med["significant_bh_q10"],
            "robust_per_sap10": bool(pos >= 0.8 and med["significant_bh_q10"])}
    # partial variance decomposition (type-II SS, OLS with categorical factors)
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    df = pd.DataFrame(per_seed)
    d0 = ROOT / "results/post/multiverse"
    d0.mkdir(parents=True, exist_ok=True)
    (d0 / "specs_partial.json").write_text(json.dumps(rows, indent=1, default=float))  # keep bootstrap work if later fails
    for col in ("tau", "edge", "target"):
        df[col] = df[col].astype(str).astype("category")  # categorical factors without patsy's C() (name clashes)
    fit = ols("auroc ~ tau + edge + target", data=df).fit()
    an = sm.stats.anova_lm(fit, typ=2)
    vd = {k: float(v) for k, v in (an["sum_sq"] / an["sum_sq"].sum()).items()}
    main_ref = {p: auroc(D.labels(list(D.scores(CELLS[("cign3d", p)]).columns)),
                         D.scores(CELLS[("cign3d", p)]).mean(axis=0).to_numpy()) for p in PROTOS}
    out = {"note": "post hoc (after unblinding), Family 4 exploratory, BH q=0.10", "comparator": comp,
           "n_boot": a.n_boot, "specs": rows, "robustness_criterion": crit, "variance_share": vd,
           "main_specification_reference": {"auroc": main_ref, "P2": float(np.mean([main_ref[p] for p in LODO]))}}
    d = ROOT / "results/post/multiverse"
    d.mkdir(parents=True, exist_ok=True)
    (d / "multiverse.json").write_text(json.dumps(out, indent=1, default=float))
    df.to_csv(d / "per_seed_lodo_auroc.csv", index=False)
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"post-multiverse-{t0[:10]}", "kind": "post_multiverse", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": {"n_boot": a.n_boot},
        "outputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(d.iterdir())},
        "result": {"n_specs": len(rows), **crit}})
    for r in rows:
        print(f"tau {r['tau']:.2f} {r['edge']:8s} P2 {r['P2']:.4f} rwf {r['auroc']['rwf']:.4f} "
              f"vs {comp} {r['contrast_vs_comparator']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] p_bh {r['p_bh']:.4f}")
    print(json.dumps({"criterion": crit, "variance_share": vd, "main_P2": out["main_specification_reference"]["P2"]}))


if __name__ == "__main__":
    main()
