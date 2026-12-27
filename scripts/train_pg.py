"""Train PersonGraphNet ladder rungs L1-L4 (validation only; D-021).

python scripts/train_pg.py --rung L2 --protocol rwf --seeds 0-19
python scripts/train_pg.py --rung L2 --protocol rlvs:r0f0 --seeds 0-19

Protocols (validation only, never test/OOD targets):
  rwf        : RWF official-train split 'train' -> 'val' (manifest split column; excluded_leak dropped).
  rlvs:rRfF  : RLVS repeat R fold F training portion (manifests/rlvs_folds.csv role=train), inner validation =
               StratifiedGroupKFold(5, shuffle, seed 20261213+R) fold 0 over group_id inside it. The fold's
               outer 'test' portion is not loaded.
Standardisation statistics come from the training clips only. Fixed hyper-parameters (no tuning, D-021).
Writes runs/<run_id>/{config.json, val_preds.parquet, params.pt, curves.npy} + ledger entry.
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

from vio.data.protocols import (  # noqa: E402
    labels_for, load_graphs, load_lift, load_obj, protocol_eval, protocol_split, protocol_test)
from vio.eval.metrics import auroc  # noqa: E402
from vio.graphs.lift_blocks import RUNG3D, build_3d_inputs  # noqa: E402
from vio.graphs.person_graph import rung_columns  # noqa: E402
from vio.data.sealing import read_manifest  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import config_hash, sha256_file  # noqa: E402

CFG = {"epochs": 40, "batch": 32, "lr": 1e-3, "lr_start": 1e-4, "warmup": 3, "weight_decay": 1e-4, "clip": 1.0,
       "d": 64, "de": 16, "layers": 2, "heads": 4, "dropout": 0.2}


def parse_seeds(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def masked_stats(x: np.ndarray, mask: np.ndarray):
    v = x[mask].astype(np.float64)
    mu = v.mean(0) if len(v) else np.zeros(x.shape[-1])
    sd = v.std(0) if len(v) else np.ones(x.shape[-1])
    sd = np.where(sd > 1e-6, sd, 1.0)
    return mu.astype(np.float32), sd.astype(np.float32)


def predict_sealed(a, resolved, make, arrays, n_fit, test_ids, va_ids):
    """Score sealed test clips with a finished run's saved packs. Verifies the run's ledger entry, its config and
    the params.pt hash; writes predictions without labels via vio.data.sealing.write_sealed_preds. Failed attempts
    are ledgered (kind predict_sealed, status failed)."""
    rid = a.predict_sealed
    try:
        return _predict_sealed(a, resolved, make, arrays, n_fit, test_ids, va_ids)
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": f"pred-{rid}", "kind": "predict_sealed", "status": "killed" if isinstance(e, KeyboardInterrupt)
            else "failed", "source_run": rid, "config": resolved, "error": f"{type(e).__name__}: {str(e)[:300]}",
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        raise


def _predict_sealed(a, resolved, make, arrays, n_fit, test_ids, va_ids):
    import torch

    from vio.data.sealing import write_sealed_preds
    from vio.integrity.ledger import read_entries
    from vio.integrity.rundirs import find_run_dir
    from vio.train.vmap_trainer import predict_pack

    rid = a.predict_sealed
    ents = [e for e in read_entries(ROOT / "ledger/ledger.jsonl") if e.get("job_id") == rid
            and e.get("status") == "ok" and e.get("kind") in ("train_pg", "tune_pg")]
    if not ents:
        raise SystemExit(f"no ok train_pg/tune_pg ledger entry for {rid}")
    ent = ents[-1]
    diff = {k: (ent["config"].get(k), v) for k, v in resolved.items() if ent["config"].get(k) != v}
    if diff:
        raise SystemExit(f"arguments do not reproduce {rid}'s config: {diff}")
    run = find_run_dir(ROOT, rid)
    if sha256_file(run / "params.pt") != ent["outputs"]["params.pt"]:
        raise SystemExit(f"params.pt hash mismatch for {rid}")
    ck = torch.load(run / "params.pt", map_location="cpu", weights_only=True)
    # reproduction check: re-score the validation clips and compare with the run's stored val_preds.parquet
    if sha256_file(run / "val_preds.parquet") != ent["outputs"]["val_preds.parquet"]:
        raise SystemExit(f"val_preds.parquet hash mismatch for {rid}")
    val = tuple(torch.from_numpy(np.ascontiguousarray(x[n_fit - len(va_ids):n_fit])) for x in arrays)
    vprob = np.concatenate([predict_pack(make, pk["best_params"], pk["buffers"], val, device="cuda", chunk=64)
                            for pk in ck["packs"]])
    vp = pd.read_parquet(run / "val_preds.parquet")
    ref = np.stack([vp[(vp.seed == s) & (vp.tcfg == ck["member_cfg"][k])].set_index("clip_id").loc[va_ids, "prob"]
                    .to_numpy() for k, s in enumerate(ck["seeds"])])
    vdiff = float(np.max(np.abs(vprob - ref)))
    print(json.dumps({"val_reproduction_max_abs_diff": vdiff}))
    if a.repro_only:  # audit: reproduction check only, nothing written to sealed/
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": f"repro-{rid}", "kind": "verify_repro", "status": "ok", "source_run": rid,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "result": {"val_reproduction_max_abs_diff": vdiff, "n_val": len(va_ids)}})
        return
    if vdiff > 1e-3:
        raise SystemExit(f"checkpoint does not reproduce {rid}'s validation predictions (max abs diff {vdiff})")
    test = tuple(torch.from_numpy(np.ascontiguousarray(x[n_fit:])) for x in arrays)
    assert len(test[0]) == len(test_ids)
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    prob = np.concatenate([predict_pack(make, pk["best_params"], pk["buffers"], test, device="cuda", chunk=64)
                           for pk in ck["packs"]])
    assert prob.shape == (len(ck["seeds"]), len(test_ids))
    df = pd.DataFrame([{"clip_id": test_ids[j], "seed": s, "tcfg": ck["member_cfg"][k], "prob": float(prob[k, j])}
                       for k, s in enumerate(ck["seeds"]) for j in range(len(test_ids))])
    path, h = write_sealed_preds(rid, df, ROOT)
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"pred-{rid}", "kind": "predict_sealed", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source_run": rid,
        "source_params_sha256": ent["outputs"]["params.pt"], "config": resolved,
        "outputs": {str(path.relative_to(ROOT)): h}, "result": {"n_test": len(test_ids), "n_members": len(ck["seeds"]),
                                                       "val_reproduction_max_abs_diff": vdiff}})
    print(json.dumps({"sealed": str(path.relative_to(ROOT)), "n_test": len(test_ids), "members": len(ck["seeds"])}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", choices=["L1", "L2", "L3", "L4", "L5", "L7", "L8"], required=True)
    ap.add_argument("--model", choices=["pgn", "cign2d", "cign3d", "deepsets"], default="pgn",
                    help="cign2d requires --rung L4 (D-025); cign3d requires --rung L8 (D-030)")
    ap.add_argument("--protocol", default="rwf")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--tcfg", default="c1", choices=["c1", "c2", "c3", "c4"], help="SAP §3 tuning config")
    ap.add_argument("--pack-size", type=int, default=4,
                    help="models per vmap pack (GPU memory); results are concatenated over packs")
    ap.add_argument("--tune", action="store_true",
                    help="SAP §3 selection pack: c1..c4 x seeds 0-2 in one vmap pack (same init per seed)")
    ap.add_argument("--repro-only", action="store_true",
                    help="with --predict-sealed: only re-score validation and ledger the reproduction check")
    ap.add_argument("--predict-sealed", metavar="RUN_ID",
                    help="no training: score the protocol's sealed test set (vio.data.protocols.protocol_test) with "
                         "the saved checkpoints of the finished run RUN_ID (same arguments as that run) and write "
                         "sealed/preds/RUN_ID/test_preds.parquet (no labels) + a ledger entry (kind predict_sealed)")
    ap.add_argument("--mv-conf", type=float, help="A-002 multiverse: mask person-frames with det conf < tau (cign3d)")
    ap.add_argument("--mv-edge", choices=["complete", "knn3", "radius"], default="complete",
                    help="A-002 multiverse: edge rule of the interaction layers (cign3d)")
    ap.add_argument("--vd-source", choices=["init", "order", "dropout", "split"],
                    help="A-004 Q9 variance decomposition (post hoc): one model; only this source varies, at --vd-level")
    ap.add_argument("--vd-level", type=int, default=0)
    ap.add_argument("--train-frac", type=float, help="learning curve (post hoc): seeded dedup-group subset of train")
    ap.add_argument("--score-test", action="store_true",
                    help="post-unblinding: also score the protocol's test clips with the final checkpoint "
                         "(scores only, test_scores.parquet; labels are not read here)")
    a = ap.parse_args()
    import torch

    from vio.models.cign2d import CIGN2D
    from vio.models.cign3d import CIGN3D
    from vio.models.person_graph_net import NodeDeepSets, PersonGraphNet
    from vio.train.determinism import set_determinism
    from vio.train.vmap_trainer import TrainCfg, predict_pack, train_pack

    if a.model == "cign2d" and a.rung != "L4":
        raise SystemExit("cign2d needs --rung L4")
    if a.model == "cign3d" and a.rung != "L8":
        raise SystemExit("cign3d needs --rung L8")
    cfg = dict(CFG)
    import yaml

    mult = yaml.safe_load((ROOT / "configs/tuning.yaml").read_text())["gnn"][a.tcfg]
    cfg["lr"] *= mult["lr"]
    cfg["lr_start"] *= mult["lr"]
    cfg["weight_decay"] *= mult["weight_decay"]
    cfg["tcfg"] = a.tcfg
    # D-025: CIGN-2D on multi-source (LODO) protocols trains with group-DRO over source datasets
    if a.model == "cign3d":
        cfg["layers"] = 3  # v2 §B1: 3 message-passing layers (D-030)
    cfg["group_dro_eta"] = 0.01 if (a.model in ("cign2d", "cign3d") and a.protocol.startswith("lodo:")) else 0.0
    if a.epochs:
        cfg["epochs"] = a.epochs
    if (a.mv_conf is not None or a.mv_edge != "complete") and a.model != "cign3d":
        raise SystemExit("--mv-conf/--mv-edge are defined for cign3d only (A-002)")
    if a.mv_conf is not None:  # keys only when set: the main specification's config (and hash) is unchanged
        cfg["mv_conf"] = a.mv_conf
    if a.mv_edge != "complete":
        cfg["mv_edge"] = a.mv_edge
    seeds = parse_seeds(a.seeds)
    if a.vd_source:  # one model per run; every source fixed at 0 except the varied one (keys only when set)
        if a.tune or a.predict_sealed or a.train_frac:
            raise SystemExit("--vd-source is a plain single-model run")
        seeds, a.pack_size = [0], 1
        cfg["vd_source"], cfg["vd_level"] = a.vd_source, a.vd_level
    if a.train_frac:
        cfg["train_frac"] = a.train_frac
    if a.score_test:
        cfg["score_test"] = True
    TCFGS = ["c1", "c2", "c3", "c4"]
    grid = yaml.safe_load((ROOT / "configs/tuning.yaml").read_text())["gnn"]
    if a.tune:
        if a.tcfg != "c1":
            raise SystemExit("--tune uses c1..c4 itself")
        seeds = [0, 1, 2] * 4
        cfg["tcfg"] = "tune:c1-c4"
    member_cfg = [TCFGS[i // 3] for i in range(12)] if a.tune else [a.tcfg] * len(seeds)
    ds, tr_ids, va_ids = protocol_split(a.protocol)
    if a.vd_source == "split":  # A-004 Q9: re-draw the RWF train/val partition (group-aware, stratified) with seed+L
        if a.protocol != "rwf":
            raise SystemExit("--vd-source split is defined for protocol rwf")
        from sklearn.model_selection import StratifiedGroupKFold

        m = read_manifest("rwf2000", ROOT)
        m = m[m.decode_ok & m.split.isin(["train", "val"])].reset_index(drop=True)
        sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=20261213 + 1000 + a.vd_level)
        tri, vai = next(sgkf.split(m, m.label, m.group_id))
        tr_ids, va_ids = list(m.clip_id[tri]), list(m.clip_id[vai])
    if a.train_frac:  # learning curve: whole dedup groups, seeded, until the fraction of training clips is reached
        g = read_manifest_groups(tr_ids)
        order = np.random.default_rng(20261213).permutation(sorted(set(g.values())))
        keep, n_target = set(), a.train_frac * len(tr_ids)
        for grp in order:
            if sum(1 for c in tr_ids if g[c] in keep) >= n_target:
                break
            keep.add(grp)
        tr_ids = [c for c in tr_ids if g[c] in keep]
    ev_ids = protocol_eval(a.protocol)  # inner-LODO evaluation part (G1); never used for training or selection
    if a.predict_sealed or a.score_test:
        ev_ids = protocol_test(a.protocol)  # test clips: appended after train+val, labels never read here
    ids = tr_ids + va_ids + ev_ids
    nva = len(va_ids)
    G, gdirs = load_graphs(ids)
    ldirs = {}
    if a.rung in RUNG3D:
        blocks3d, with_contact = RUNG3D[a.rung]
        ncol, ecol = rung_columns("L4")
        Z, ldirs = load_lift(ids)
        if "obj" in blocks3d:
            Z["obj"], odirs = load_obj(ids)
            ldirs = {**ldirs, **{f"obj_{d}": g for d, g in odirs.items()}}
        node, edge = build_3d_inputs(G, Z, ncol, ecol, blocks3d, with_contact)  # D-039: chunked, identical values
        ncol = np.arange(node.shape[-1])
        ecol = np.arange(edge.shape[-1])
        del Z
    else:
        ncol, ecol = rung_columns(a.rung)
        node = np.ascontiguousarray(G["node"][..., ncol])
        edge = np.ascontiguousarray(G["edge"][..., ecol])
    nmask, tmask = G["nmask"], G["tmask"]
    if a.mv_conf is not None:  # A-002: node box column 4 = detection confidence (person_graph NODE_BLOCKS 'box')
        nmask = nmask & (G["node"][..., 4].astype(np.float32) >= a.mv_conf)
    del G
    y = (np.concatenate([labels_for(tr_ids + va_ids), np.zeros(len(ev_ids), np.int64)])
         if (a.predict_sealed or a.score_test) else labels_for(ids))
    ntr = len(tr_ids)
    nm_tr = nmask[:ntr] & tmask[:ntr, :, None]
    n_mu, n_sd = masked_stats(node[:ntr], nm_tr)
    K = nmask.shape[-1]
    pair = nm_tr[..., :, None] & nm_tr[..., None, :] & ~np.eye(K, dtype=bool)
    e_mu, e_sd = masked_stats(edge[:ntr], pair)
    def make():
        cls = {"pgn": PersonGraphNet, "cign2d": CIGN2D, "cign3d": CIGN3D, "deepsets": NodeDeepSets}[a.model]
        kw = {"edge_rule": a.mv_edge} if a.model == "cign3d" else {}
        return cls(len(ncol), len(ecol), n_mu, n_sd, e_mu, e_sd, d=cfg["d"], de=cfg["de"],
                   layers=cfg["layers"], heads=cfg["heads"], p=cfg["dropout"], **kw)

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    resolved = {"model": {"pgn": "PersonGraphNet", "cign2d": "CIGN2D", "cign3d": "CIGN3D", "deepsets": "NodeDeepSets"}[a.model], "rung": a.rung,
                "pack_size": a.pack_size,
                "protocol": a.protocol, **cfg, "seeds": seeds,
                "pack_seed": "first seed of each pack", "n_node_feat": int(len(ncol)), "n_edge_feat": int(len(ecol))}
    if a.predict_sealed:
        return predict_sealed(a, resolved, make, (node, edge, nmask, tmask), len(tr_ids) + nva, ev_ids, va_ids)
    chash = config_hash(commit, resolved, {**{f"graphs_{d}": sha256_file(g / "meta.json") for d, g in sorted(gdirs.items())},
                                           **{f"lift_{d}": sha256_file(g / "meta.json") for d, g in sorted(ldirs.items())},
                                           **{f"manifest_{d}": sha256_file(ROOT / f"manifests/{d}_manifest.csv")
                                              for d in sorted(gdirs)}},
                        sha256_file(ROOT / "env/laptop.lock"))
    run_id = f"{a.model + '-' + a.rung if a.model != 'pgn' else 'pg-' + a.rung}-{a.protocol.replace(':', '_')}{'-tune' if a.tune else ('' if a.tcfg == 'c1' else '-' + a.tcfg)}{a.tag}-{chash[:12]}"
    run = ROOT / "runs" / run_id
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({"config_hash": chash, "git_commit": commit, **resolved,
                                                 "graph_caches": {d: g.name for d, g in gdirs.items()},
                                                 "lift_caches": {d: g.name for d, g in ldirs.items()}}, indent=1))
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    try:
        set_determinism(seeds[0])
        dev = "cuda"
        inputs = (torch.from_numpy(node).to(dev), torch.from_numpy(edge).to(dev), torch.from_numpy(nmask).to(dev),
                  torch.from_numpy(tmask).to(dev))
        yt = torch.from_numpy(y).long().to(dev)

        dom = sorted({c.split(":")[0] for c in ids})
        groups = torch.tensor([dom.index(c.split(":")[0]) for c in ids], device=dev)
        parts = []
        for c0 in range(0, len(seeds), a.pack_size):
            sl = slice(c0, c0 + a.pack_size)
            mc = member_cfg[sl]
            tc = TrainCfg(epochs=cfg["epochs"], batch=cfg["batch"], lr=cfg["lr"], lr_start=cfg["lr_start"],
                          warmup=cfg["warmup"], weight_decay=cfg["weight_decay"], clip=cfg["clip"],
                          pack_seed=(a.vd_level if a.vd_source == "dropout" else seeds[sl][0]),
                          extra={"eval_chunk": 16, "group_dro_eta": cfg["group_dro_eta"],
                                 **({"init_seeds": [a.vd_level]} if a.vd_source == "init" else {}),
                                 **({"order_seeds": [a.vd_level]} if a.vd_source == "order" else {}),
                                 **({"lr_mult": [grid[c]["lr"] for c in mc],
                                     "wd_mult": [grid[c]["weight_decay"] for c in mc]} if a.tune else {})})
            parts.append(train_pack(make, seeds[sl], inputs, yt, np.arange(ntr), np.arange(ntr, ntr + nva), tc,
                                    device=dev, groups=groups))
            if ev_ids:
                r = parts[-1]
                r["eval_prob"] = predict_pack(make, r["best_params"], r["buffers"],
                                              tuple(x[ntr + nva:] for x in inputs), device=dev,
                                              **({"chunk": 16} if a.score_test else {}))  # D-055: GPU memory
            torch.cuda.empty_cache()
        res = {"best_val_auc": np.concatenate([r["best_val_auc"] for r in parts]),
               "best_epoch": np.concatenate([r["best_epoch"] for r in parts]),
               "val_prob": np.concatenate([r["val_prob"] for r in parts]),
               "curves": np.concatenate([r["curves"] for r in parts], axis=1),
               "best_params": [r["best_params"] for r in parts], "buffers": [r["buffers"] for r in parts]}
        if ev_ids:
            res["eval_prob"] = np.concatenate([r["eval_prob"] for r in parts])
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": run_id, "kind": "train_pg",
                      "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
                      "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash,
                      "config": resolved, "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    rows = [{"clip_id": va_ids[j], "seed": s, "tcfg": member_cfg[k], "prob": float(res["val_prob"][k, j]),
             "label": int(y[ntr + j])} for k, s in enumerate(seeds) for j in range(len(va_ids))]
    pd.DataFrame(rows).to_parquet(run / "val_preds.parquet", index=False)
    outs = ["val_preds.parquet", "params.pt", "curves.npy", "config.json"]
    ev_auc = []
    if ev_ids and a.score_test:  # post hoc test scores only (labels read later by the analysis script)
        pd.DataFrame([{"clip_id": ev_ids[j], "seed": s, "prob": float(res["eval_prob"][k, j])}
                      for k, s in enumerate(seeds) for j in range(len(ev_ids))]).to_parquet(run / "test_scores.parquet",
                                                                                          index=False)
        outs.append("test_scores.parquet")
    elif ev_ids:
        yev = y[ntr + nva:]
        pd.DataFrame([{"clip_id": ev_ids[j], "seed": s, "tcfg": member_cfg[k], "prob": float(res["eval_prob"][k, j]),
                       "label": int(yev[j])} for k, s in enumerate(seeds) for j in range(len(ev_ids))]
                     ).to_parquet(run / "eval_preds.parquet", index=False)
        outs.append("eval_preds.parquet")
        ev_auc = [auroc(yev, res["eval_prob"][k]) for k in range(len(seeds))]
    torch.save({"packs": [{"best_params": bp, "buffers": bf} for bp, bf in zip(res["best_params"], res["buffers"])],
                "seeds": seeds, "member_cfg": member_cfg, "pack_size": a.pack_size}, run / "params.pt")
    np.save(run / "curves.npy", res["curves"])
    result = {"val_auroc_per_seed": [round(float(v), 6) for v in res["best_val_auc"]],
              "val_auroc_mean": round(float(np.mean(res["best_val_auc"])), 6),
              "best_epoch_per_seed": [int(v) for v in res["best_epoch"]], "n_train": ntr, "n_val": len(va_ids),
              "seconds": round(time.time() - st, 1),
              "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
              "n_params": int(sum(p.numel() for p in make().parameters()))}
    if ev_ids and not a.score_test:
        result.update({"n_eval": len(ev_ids), "eval_auroc_per_seed": [round(float(v), 6) for v in ev_auc],
                       "eval_auroc_mean": round(float(np.mean(ev_auc)), 6)})
    if a.tune:
        per = {c: float(np.mean([res["best_val_auc"][k] for k in range(12) if member_cfg[k] == c])) for c in TCFGS}
        best = max(TCFGS, key=lambda c: (round(per[c], 12), c == "c1"))  # ties -> c1
        result["tune_mean_val_auroc"] = {c: round(v, 6) for c, v in per.items()}
        result["tune_selected"] = best
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": run_id, "kind": "tune_pg" if a.tune else "train_pg", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash, "config": resolved,
        "outputs": {f: sha256_file(run / f) for f in outs},
        "result": result})
    print(json.dumps(result))


def read_manifest_groups(ids):
    """clip_id -> 'dataset:group_id' (dedup groups) for the given clips."""
    out = {}
    for ds in sorted({c.split(":")[0] for c in ids}):
        m = read_manifest(ds, ROOT)
        out.update(dict(zip(m.clip_id, ds + ":" + m.group_id.astype(str))))
    return {c: out[c] for c in ids}


if __name__ == "__main__":
    main()
