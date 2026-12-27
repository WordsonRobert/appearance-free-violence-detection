"""Train L0 (original GAT-LSTM) on RWF-2000 train, select on val. Two variants (D-010):

python scripts/train_l0.py --variant as_submitted --det-dir caches/det/<key> --seeds 0-4
python scripts/train_l0.py --variant fixed        --det-dir caches/det/<key> --seeds 0-4
python scripts/train_l0.py --variant fixed --protocol ilodo:hockey:rlvs --seeds 0-4   (any vio.data.protocols protocol;
    det caches found per dataset as for graph_pg; inner-LODO eval part scored with the selected checkpoint)

Writes runs/<run_id>/{config.json, val_preds.parquet, params.pt, curves.npy}; ledger entry (ok/failed) with hashes.
Never reads test labels (open_labels raises on sealed clips); test inference happens only after SAP freeze, by a
separate script writing to sealed/preds/.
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

from vio.data.protocols import ds_of, labels_for, protocol_eval, protocol_split, protocol_test  # noqa: E402
from vio.data.sealing import read_manifest  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402
from vio.graphs.build_l0 import build_dataset  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.cache import CacheWriter, cache_dir  # noqa: E402
from vio.integrity.hashing import config_hash, sha256_file  # noqa: E402

CFG = {
    "as_submitted": {"t": 5, "conf": 0.25, "batch": 1, "lr": 1e-4, "lr_start": 2e-5, "warmup": 5,
                     "weight_decay": 1e-4, "clip": 1.0, "epochs": 30},
    "fixed": {"t": 32, "conf": 0.25, "batch": 32, "lr": 1e-4, "lr_start": 2e-5, "warmup": 5,
              "weight_decay": 1e-4, "clip": 1.0, "epochs": 30},
}


def parse_seeds(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def graphs(det_dir: Path, clip_ids: list[str], variant: str, t: int, conf: float, dataset: str = "rwf2000",
           subset: str | None = None):
    key = {"stage": "graph_l0", "extractor": "vio.graphs.build_l0", "version": "l0-v1", "weights_sha256": "none",
           "config": {"variant": variant, "t": t, "conf": conf}, "input_hash": sha256_file(det_dir / "meta.json"),
           "env_hash": "n/a", "dataset": dataset}
    if subset:  # separate cache (per-clip features; existing train/val cache keys unchanged)
        key["subset"] = subset
    d = cache_dir(ROOT / "caches", key)
    if not (d / "graphs.npz").exists():
        g = build_dataset(det_dir, clip_ids, variant, t, conf)
        with CacheWriter(ROOT / "caches", key) as w:
            np.savez_compressed(w.path / "graphs.npz", **{k: v for k, v in g.items() if isinstance(v, np.ndarray)})
            (w.path / "info.json").write_text(json.dumps({k: v for k, v in g.items() if not isinstance(v, np.ndarray)}))
    z = np.load(d / "graphs.npz")
    return z, sha256_file(d / "meta.json"), json.loads((d / "info.json").read_text())


def predict_sealed(a, resolved, z, ntr, nva, ids, seeds):
    import torch

    from vio.eval import sealed_predict as sp
    from vio.models.l0_gat_lstm import L0GatLstm
    from vio.train.vmap_trainer import predict_pack

    rid = a.predict_sealed
    try:
        ent, run = sp.source_run(ROOT, rid, ("train_l0",), resolved, ("params.pt", "val_preds.parquet"))
        ck = torch.load(run / "params.pt", map_location="cpu", weights_only=True)
        assert list(ck["seeds"]) == seeds
        x = tuple(torch.from_numpy(np.ascontiguousarray(z[k])) for k in ("x", "adj", "mask"))
        t0 = sp.now()
        vprob = predict_pack(L0GatLstm, ck["best_params"], ck["buffers"], tuple(t[ntr:ntr + nva] for t in x), chunk=64)
        vdiff = sp.val_diff(run, ids[ntr:ntr + nva], seeds, vprob)
        print(json.dumps({"val_reproduction_max_abs_diff": vdiff}))
        prob = predict_pack(L0GatLstm, ck["best_params"], ck["buffers"], tuple(t[ntr + nva:] for t in x), chunk=64)
        print(json.dumps(sp.finish(ROOT, rid, resolved, ent, ids[ntr + nva:], seeds, prob, vdiff, t0)))
    except BaseException as e:
        sp.failed(ROOT, rid, resolved, e)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(CFG), required=True)
    ap.add_argument("--det-dir", help="RWF det cache (protocol rwf); other datasets: found automatically")
    ap.add_argument("--protocol", default="rwf")
    ap.add_argument("--tcfg", default="c1", choices=["c1", "c2", "c3", "c4"], help="SAP §3 tuning config (gnn block)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--predict-sealed", metavar="RUN_ID",
                    help="no training: score the protocol's sealed test set with RUN_ID's saved params (same "
                         "arguments as that run); writes sealed/preds/RUN_ID/test_preds.parquet + ledger")
    a = ap.parse_args()
    import torch

    from vio.models.l0_gat_lstm import L0GatLstm
    from vio.train.determinism import set_determinism
    from vio.train.vmap_trainer import TrainCfg, predict_pack, train_pack

    sys.path.insert(0, str(ROOT / "scripts"))
    from build_person_graphs import find_caches

    cfg = dict(CFG[a.variant])
    if a.tcfg != "c1":  # c1 = defaults: config hash of existing runs unchanged
        import yaml
        mult = yaml.safe_load((ROOT / "configs/tuning.yaml").read_text())["gnn"][a.tcfg]
        cfg["lr"] *= mult["lr"]
        cfg["lr_start"] *= mult["lr"]
        cfg["weight_decay"] *= mult["weight_decay"]
        cfg["tcfg"] = a.tcfg
    if a.epochs:
        cfg["epochs"] = a.epochs
    seeds = parse_seeds(a.seeds)
    _, tr_ids, va_ids = protocol_split(a.protocol)
    ev_ids = protocol_eval(a.protocol)
    if a.predict_sealed:
        ev_ids = protocol_test(a.protocol)  # sealed test clips: appended after train+val, labels never read
    ids = tr_ids + va_ids + ev_ids
    ntr, nva = len(tr_ids), len(va_ids)
    y = (np.concatenate([labels_for(tr_ids + va_ids), np.zeros(len(ev_ids), np.int64)]) if a.predict_sealed
         else labels_for(ids))
    z, ghash, ginfo = {}, {}, {}
    pos = {c: i for i, c in enumerate(ids)}
    for ds in sorted({ds_of(c) for c in ids}):
        if ds == "rwf2000":
            det_dir = ROOT / a.det_dir if a.det_dir else find_caches(ds)[0]
            m = read_manifest(ds, ROOT)
            cl = list(m[m.split.isin(["train", "val"]) & m.decode_ok].clip_id)  # never the official test
        else:
            det_dir = find_caches(ds)[0]
            m = read_manifest(ds, ROOT)
            cl = list(m[m.decode_ok].clip_id)
        parts = [(cl, graphs(det_dir, cl, a.variant, cfg["t"], cfg["conf"], ds))]
        ghash[ds], ginfo[ds] = parts[0][1][1], parts[0][1][2]
        if a.predict_sealed and ds == "rwf2000":  # sealed prediction only: official test clips' graphs (no labels)
            te = list(m[(m.official_split == "test") & m.decode_ok].clip_id)  # whole official test (fixed list)
            if any(c in pos for c in te):
                parts.append((te, graphs(det_dir, te, a.variant, cfg["t"], cfg["conf"], ds, subset="official_test")))
        for cl, (zz, _, _) in parts:
            assert list(zz["clip_ids"]) == cl
            rows = [i for i, c in enumerate(cl) if c in pos]
            if not rows:  # e.g. RWF train/val when RWF is only the LODO target
                continue
            dst = np.array([pos[cl[i]] for i in rows])
            for k in ("x", "adj", "mask"):
                if k not in z:
                    z[k] = np.zeros((len(ids),) + zz[k].shape[1:], zz[k].dtype)
                z[k][dst] = zz[k][rows]
    graph_hash = ghash["rwf2000"] if list(ghash) == ["rwf2000"] else ghash
    ginfo = ginfo["rwf2000"] if list(ginfo) == ["rwf2000"] else ginfo
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    resolved = {"model": "L0GatLstm", "variant": a.variant, **cfg, "seeds": seeds, "pack_seed": seeds[0]}
    if a.protocol != "rwf":  # keeps the config hash of the existing RWF runs unchanged
        resolved["protocol"] = a.protocol
    if a.predict_sealed:
        return predict_sealed(a, resolved, z, ntr, nva, ids, seeds)
    chash = config_hash(commit, resolved, {"graphs": graph_hash, "manifest": sha256_file(ROOT / "manifests/rwf2000_manifest.csv")},
                        sha256_file(ROOT / "env/laptop.lock"))
    run_id = (f"l0-{a.variant}{'' if a.protocol == 'rwf' else '-' + a.protocol.replace(':', '_')}"
              f"{'' if a.tcfg == 'c1' else '-' + a.tcfg}{a.tag}-{chash[:12]}")
    run = ROOT / "runs" / run_id
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({"config_hash": chash, "git_commit": commit, **resolved,
                                                 "graph_info": ginfo}, indent=1))
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    try:
        set_determinism(seeds[0])
        dev = "cuda"
        inputs = (torch.from_numpy(z["x"]).to(dev), torch.from_numpy(z["adj"]).to(dev),
                  torch.from_numpy(z["mask"]).to(dev))
        yt = torch.from_numpy(y).long().to(dev)
        tr_idx = np.arange(ntr)
        va_idx = np.arange(ntr, ntr + nva)
        tc = TrainCfg(epochs=cfg["epochs"], batch=cfg["batch"], lr=cfg["lr"], lr_start=cfg["lr_start"],
                      warmup=cfg["warmup"], weight_decay=cfg["weight_decay"], clip=cfg["clip"], pack_seed=seeds[0])
        res = train_pack(L0GatLstm, seeds, inputs, yt, tr_idx, va_idx, tc, device=dev)
        if ev_ids:
            res["eval_prob"] = predict_pack(L0GatLstm, res["best_params"], res["buffers"],
                                            tuple(x[ntr + nva:] for x in inputs), device=dev)
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": run_id, "kind": "train_l0",
                      "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
                      "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash,
                      "config": resolved, "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    rows = []
    for k, s in enumerate(seeds):
        for j, i in enumerate(va_idx):
            rows.append({"clip_id": ids[i], "seed": s, "prob": float(res["val_prob"][k, j]), "label": int(y[i])})
    pd.DataFrame(rows).to_parquet(run / "val_preds.parquet", index=False)
    torch.save({"best_params": res["best_params"], "buffers": res["buffers"], "seeds": seeds}, run / "params.pt")
    np.save(run / "curves.npy", res["curves"])
    outs = ["val_preds.parquet", "params.pt", "curves.npy", "config.json"]
    ev = {}
    if ev_ids:
        yev = y[ntr + nva:]
        pd.DataFrame([{"clip_id": ev_ids[j], "seed": s, "prob": float(res["eval_prob"][k, j]), "label": int(yev[j])}
                      for k, s in enumerate(seeds) for j in range(len(ev_ids))]).to_parquet(run / "eval_preds.parquet",
                                                                                         index=False)
        outs.append("eval_preds.parquet")
        aucs = [auroc(yev, res["eval_prob"][k]) for k in range(len(seeds))]
        ev = {"n_eval": len(ev_ids), "eval_auroc_per_seed": [round(float(v), 6) for v in aucs],
              "eval_auroc_mean": round(float(np.mean(aucs)), 6)}
    peak = torch.cuda.max_memory_allocated() / 2**20
    result = {"val_auroc_per_seed": [round(float(v), 6) for v in res["best_val_auc"]],
              "best_epoch_per_seed": [int(v) for v in res["best_epoch"]], "n_train": int(len(tr_idx)),
              "n_val": int(len(va_idx)), "seconds": round(time.time() - st, 1), "peak_vram_mib": round(peak, 1),
              "truncated_frames": (ginfo.get("truncated_frames") if "truncated_frames" in ginfo
                                   else {d: g.get("truncated_frames") for d, g in ginfo.items()}), **ev}
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": run_id, "kind": "train_l0", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash, "config": resolved,
        "outputs": {f: sha256_file(run / f) for f in outs},
        "result": result})
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
