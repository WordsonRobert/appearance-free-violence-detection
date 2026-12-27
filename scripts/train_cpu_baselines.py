"""CPU baselines on validation (MASTER_PLAN 2.4): majority, logistic regression and LightGBM on handcrafted
interaction statistics (vio.baselines.interaction_stats). Same protocols as the GNNs (vio.data.protocols).

python scripts/train_cpu_baselines.py --protocol rwf --seeds 0-19

Fixed hyper-parameters (no tuning; D-022): LR C=1.0 on standardised features (deterministic, seed-free);
LightGBM 300 trees, lr 0.05, 15 leaves, min_child_samples 20, bagging 0.8/1, feature_fraction 0.8, seed per run.
Features per dataset are cached in caches/feat_stats/<graph_pg key>.parquet (derived from the graph cache).
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vio.baselines.interaction_stats import clip_features  # noqa: E402
from vio.data.protocols import graph_cache, labels_for, protocol_split  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import config_hash, sha256_file  # noqa: E402

CFG = {"lr_C": 1.0, "lgb": {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 20,
                            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "verbose": -1,
                            "n_jobs": 4}}


def features(ds: str) -> pd.DataFrame:
    g = graph_cache(ds)
    out = ROOT / "caches/feat_stats" / f"{g.name}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    z = np.load(g / "graphs.npz")
    node, edge, nm, tm = z["node"], z["edge"], z["nmask"], z["tmask"]  # load each array once
    rows = [{"clip_id": c, **clip_features(node[i], edge[i], nm[i], tm[i])} for i, c in enumerate(z["clip_ids"])]
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.rename(out)
    return df


def predict_sealed(a, cfg, seeds, F, Xtr, ytr, Xva, va_ids, Xte, te_ids):
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from vio.data.sealing import write_sealed_preds
    from vio.eval import sealed_predict as sp

    rid = a.predict_sealed
    resolved = {"models": ["majority", "stats_lr", "stats_lgbm"], "protocol": a.protocol, **cfg, "seeds": seeds,
                "features": list(F.columns)}
    try:
        ent, run = sp.source_run(ROOT, rid, ("train_cpu_baselines",), resolved, ("val_preds.parquet",))
        t0 = sp.now()
        members = [("majority", 0, lambda X: np.full(len(X), ytr.mean()))]
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["lr_C"], max_iter=5000)).fit(Xtr, ytr)
        members.append(("stats_lr", 0, lambda X: lr.predict_proba(X)[:, 1]))
        for s in seeds:
            m = lgb.LGBMClassifier(**cfg["lgb"], random_state=s).fit(Xtr, ytr)
            members.append(("stats_lgbm", s, (lambda mm: lambda X: mm.predict_proba(X)[:, 1])(m)))
        vp = pd.read_parquet(run / "val_preds.parquet")
        diffs, rows = [], []
        for name, s, f in members:
            ref = vp[(vp.model == name) & (vp.seed == s)].set_index("clip_id").loc[va_ids, "prob"].to_numpy()
            diffs.append(float(np.max(np.abs(f(Xva) - ref))))
            rows += [{"clip_id": c, "model": name, "seed": s, "prob": float(v)} for c, v in zip(te_ids, f(Xte))]
        vdiff = max(diffs)
        print(json.dumps({"val_reproduction_max_abs_diff": vdiff}))
        if vdiff > 1e-6:
            raise SystemExit(f"refit does not reproduce {rid}'s validation predictions (max abs diff {vdiff})")
        path, h = write_sealed_preds(rid, pd.DataFrame(rows), ROOT)
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": f"pred-{rid}", "kind": "predict_sealed", "status": "ok", "start": t0, "end": sp.now(),
            "source_run": rid, "config": resolved, "outputs": {str(path.relative_to(ROOT)): h},
            "result": {"n_test": len(te_ids), "n_members": len(members), "val_reproduction_max_abs_diff": vdiff,
                       "val_reproduction_tol": 1e-6, "method": "deterministic refit (no stored model)"}})
        print(json.dumps({"sealed": str(path.relative_to(ROOT)), "n_test": len(te_ids)}))
    except BaseException as e:
        sp.failed(ROOT, rid, resolved, e)
        raise


def parse_seeds(s):
    a, b = s.split("-") if "-" in s else (s, s)
    return list(range(int(a), int(b) + 1))


def main():
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        _main(t0)
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": f"cpu-baselines-{' '.join(sys.argv[1:])}-{t0}", "kind": "train_cpu_baselines",
            "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise


def _main(t0):
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="rwf")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--tcfg", default="c1", choices=["c1", "c2", "c3", "c4"], help="SAP §3 tuning config")
    ap.add_argument("--predict-sealed", metavar="RUN_ID",
                    help="no new run: refit RUN_ID's models (deterministic: same data, config, seeds), check they "
                         "reproduce its stored val_preds, then score the sealed test set (no labels) -> sealed/preds/")
    a = ap.parse_args()
    import copy

    import yaml

    tun = yaml.safe_load((ROOT / "configs/tuning.yaml").read_text())
    cfg = copy.deepcopy(CFG)
    cfg["lr_C"] *= tun["lr"][a.tcfg]["C"]
    cfg["lgb"]["learning_rate"] *= tun["lgbm"][a.tcfg]["learning_rate"]
    cfg["lgb"]["min_child_samples"] = int(round(cfg["lgb"]["min_child_samples"] * tun["lgbm"][a.tcfg]["min_child_samples"]))
    cfg["tcfg"] = a.tcfg
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    seeds = parse_seeds(a.seeds)
    ds, tr_ids, va_ids = protocol_split(a.protocol)
    dss = sorted({c.split(":")[0] for c in tr_ids + va_ids})
    F = pd.concat([features(d) for d in dss]).set_index("clip_id")
    Xtr, Xva = F.loc[tr_ids].to_numpy(), F.loc[va_ids].to_numpy()
    if a.predict_sealed:
        from vio.data.protocols import protocol_test

        te_ids = protocol_test(a.protocol)
        Ft = pd.concat([features(d) for d in sorted({c.split(":")[0] for c in te_ids})]).set_index("clip_id")
        Xte = Ft.loc[te_ids, list(F.columns)].to_numpy()
    ytr, yva = labels_for(tr_ids), labels_for(va_ids)
    if a.predict_sealed:
        return predict_sealed(a, cfg, seeds, F, Xtr, ytr, Xva, va_ids, Xte, te_ids)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    st = time.time()
    preds, result = [], {}
    # majority: constant score = training prevalence
    p = np.full(len(va_ids), ytr.mean())
    preds += [{"model": "majority", "seed": 0, "clip_id": c, "prob": float(v), "label": int(y)}
              for c, v, y in zip(va_ids, p, yva)]
    result["majority"] = [round(auroc(yva, p), 6)]
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["lr_C"], max_iter=5000)).fit(Xtr, ytr)
    p = lr.predict_proba(Xva)[:, 1]
    preds += [{"model": "stats_lr", "seed": 0, "clip_id": c, "prob": float(v), "label": int(y)}
              for c, v, y in zip(va_ids, p, yva)]
    result["stats_lr"] = [round(auroc(yva, p), 6)]
    result["stats_lgbm"] = []
    for s in seeds:
        m = lgb.LGBMClassifier(**cfg["lgb"], random_state=s).fit(Xtr, ytr)
        p = m.predict_proba(Xva)[:, 1]
        preds += [{"model": "stats_lgbm", "seed": s, "clip_id": c, "prob": float(v), "label": int(y)}
                  for c, v, y in zip(va_ids, p, yva)]
        result["stats_lgbm"].append(round(auroc(yva, p), 6))
    resolved = {"models": ["majority", "stats_lr", "stats_lgbm"], "protocol": a.protocol, **cfg, "seeds": seeds,
                "features": list(F.columns)}
    chash = config_hash(commit, resolved, {f"graphs_{d}": sha256_file(graph_cache(d) / "meta.json") for d in dss},
                        sha256_file(ROOT / "env/laptop.lock"))
    run = ROOT / "runs" / f"cpu-baselines-{a.protocol.replace(':', '_')}{'' if a.tcfg == 'c1' else '-' + a.tcfg}-{chash[:12]}"
    run.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(preds).to_parquet(run / "val_preds.parquet", index=False)
    (run / "config.json").write_text(json.dumps({"config_hash": chash, "git_commit": commit, **resolved}, indent=1))
    result = {k: {"per_seed": v, "mean": round(float(np.mean(v)), 6)} for k, v in result.items()}
    result.update({"n_train": len(tr_ids), "n_val": len(va_ids), "seconds": round(time.time() - st, 1)})
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": run.name, "kind": "train_cpu_baselines", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash, "config": resolved,
        "outputs": {f: sha256_file(run / f) for f in ["val_preds.parquet", "config.json"]}, "result": result})
    print(json.dumps({k: (v["mean"] if isinstance(v, dict) else v) for k, v in result.items()}))


if __name__ == "__main__":
    main()
