"""Pixel baselines on validation protocols (reference models; D-027). Laptop or Colab (via the queue worker).

python scripts/train_pixel.py --model mnv2_bilstm --protocol rwf --seeds 0-4 [--tcfg c1] [--limit 50 --epochs 1]

Same protocols as every model (vio.data.protocols). Family defaults (c1, declared before any result, D-027):
AdamW, 10 epochs, 1 warm-up epoch then cosine to 0, grad-norm clip 1.0, bf16 autocast on CUDA;
mnv2_bilstm / x3d_s: lr 1e-4, wd 1e-2, batch 16; videomae_b: lr 5e-5, wd 0.05, batch 8.
Tuning configs c2-c4 scale lr / weight decay (configs/tuning.yaml 'pixel'). DG parity: strong augmentation +
MixStyle always; group-DRO (eta 0.01) over source datasets in LODO protocols. Checkpoint = best validation AUROC
epoch per seed. Writes runs/<run_id>/{config.json, val_preds.parquet, ckpt_seed<k>.pt (fp16), curves.json} + ledger.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HOME", str(ROOT / "caches/weights/hf"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "caches/weights/torch"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vio.data.protocols import protocol_test, labels_for, protocol_eval, protocol_split  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import config_hash, sha256_file  # noqa: E402

DEFAULTS = {"mnv2_bilstm": {"lr": 1e-4, "weight_decay": 1e-2, "batch": 16},
            "x3d_s": {"lr": 1e-4, "weight_decay": 1e-2, "batch": 16},
            "videomae_b": {"lr": 5e-5, "weight_decay": 0.05, "batch": 8}}
COMMON = {"epochs": 10, "warmup_epochs": 1, "clip": 1.0, "group_dro_eta": 0.01}


def parse_seeds(s):
    a, b = s.split("-") if "-" in s else (s, s)
    return list(range(int(a), int(b) + 1))


def run_seed(model_name, cfg, seed, tr_ids, va_ids, ytr, yva, dev, workers, log, ev_ids=(), yev=()):
    import torch

    from vio.pixel.data import ClipFrames
    from vio.pixel.models import SPECS, build

    torch.manual_seed(seed)
    np.random.seed(seed)
    sp = SPECS[model_name]
    net = build(model_name).to(dev)
    dtr = ClipFrames(ROOT, tr_ids, ytr, sp["t"], sp["size"], sp["mean"], sp["std"], train=True, seed=seed)
    dva = ClipFrames(ROOT, va_ids, yva, sp["t"], sp["size"], sp["mean"], sp["std"], train=False)
    g = torch.Generator().manual_seed(seed)
    ltr = torch.utils.data.DataLoader(dtr, batch_size=cfg["batch"], shuffle=True, generator=g, num_workers=workers,
                                      drop_last=True, persistent_workers=False, pin_memory=True)
    lva = torch.utils.data.DataLoader(dva, batch_size=cfg["batch"], shuffle=False, num_workers=workers)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(ltr)
    warm = cfg["warmup_epochs"] * len(ltr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))
    doms = sorted({c.split(":")[0] for c in tr_ids})
    dom_of = torch.tensor([doms.index(c.split(":")[0]) for c in tr_ids], device=dev)
    dro = cfg["dro"] and len(doms) > 1
    q = torch.full((len(doms),), 1.0 / len(doms), device=dev)
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
    best, best_ep, best_prob, best_state, curve = -1.0, -1, None, None, []
    for ep in range(cfg["epochs"]):
        dtr.epoch = ep
        net.train()
        for x, y, i in ltr:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            with torch.autocast(**amp):
                logit = net(x)
            ce = torch.nn.functional.cross_entropy(logit.float(), y, reduction="none")
            if dro:
                gi = dom_of[i.to(dev)]
                oh = (gi.unsqueeze(-1) == torch.arange(len(doms), device=dev)).float()
                gl = (oh * ce.unsqueeze(-1)).sum(0) / oh.sum(0).clamp_min(1.0)
                loss = (q * gl).sum()
                with torch.no_grad():
                    q = q * torch.exp(cfg["group_dro_eta"] * gl)
                    q = q / q.sum()
            else:
                loss = ce.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
            opt.step()
            sched.step()
        net.eval()
        probs = np.zeros(len(va_ids))
        with torch.no_grad():
            for x, y, i in lva:
                with torch.autocast(**amp):
                    p = torch.softmax(net(x.to(dev)).float(), -1)[:, 1]
                probs[i.numpy()] = p.cpu().numpy()
        a = auroc(yva, probs)
        curve.append(a)
        log(f"[pixel] {model_name} seed {seed} epoch {ep + 1}/{cfg['epochs']} val AUROC {a:.4f}")
        if a > best:
            best, best_ep, best_prob = a, ep, probs.copy()
            best_state = {k: v.detach().to("cpu", torch.float16) for k, v in net.state_dict().items()}
    ev_prob = None
    if len(ev_ids):  # inner-LODO evaluation part, scored once with the selected (best-val) checkpoint
        net.load_state_dict({k: v.to(dev, dtype=net.state_dict()[k].dtype) for k, v in best_state.items()})
        net.eval()
        dev_ = ClipFrames(ROOT, list(ev_ids), yev, sp["t"], sp["size"], sp["mean"], sp["std"], train=False)
        lev = torch.utils.data.DataLoader(dev_, batch_size=cfg["batch"], shuffle=False, num_workers=workers)
        ev_prob = np.zeros(len(ev_ids))
        with torch.no_grad():
            for x, y, i in lev:
                with torch.autocast(**amp):
                    ev_prob[i.numpy()] = torch.softmax(net(x.to(dev)).float(), -1)[:, 1].cpu().numpy()
    return best, best_ep, best_prob, best_state, curve, ev_prob


# D-040: pixel checkpoints are stored in fp16 (training scored validation with the fp32 weights), so re-scoring
# from the checkpoint differs by weight rounding. Reproduction check: mean |diff| <= 0.01 and max |diff| <= 0.1
# (vmap GNN/L0 families: max <= 1e-3). A-003 (2026-12-27, approved before unblinding): pixel max limit 0.1 -> 0.2,
# mean limit unchanged (explained exception: deterministic fp16 rounding amplified through the BiLSTM; audit table
# in docs/SAP_AMENDMENTS.md A-003, produced by scripts/rescore_val.py + scripts/write_a003.py).
PIXEL_VAL_MAX, PIXEL_VAL_MEAN = 0.2, 0.01


def score(model_name, state, ids, dev, batch, workers):
    import torch

    from vio.pixel.data import ClipFrames
    from vio.pixel.models import SPECS, build

    sp = SPECS[model_name]
    net = build(model_name).to(dev)
    net.load_state_dict({k: v.to(dev, dtype=net.state_dict()[k].dtype) for k, v in state.items()})
    net.eval()
    ds = ClipFrames(ROOT, list(ids), np.zeros(len(ids), int), sp["t"], sp["size"], sp["mean"], sp["std"], train=False)
    ld = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
    out = np.zeros(len(ids))
    with torch.no_grad():
        for x, _, i in ld:
            with torch.autocast(**amp):
                out[i.numpy()] = torch.softmax(net(x.to(dev)).float(), -1)[:, 1].cpu().numpy()
    return out


def predict_sealed(a, resolved, seeds, va_ids, test_ids, dev, cfg):
    import torch

    from vio.eval import sealed_predict as sp

    rid = a.predict_sealed
    try:
        ent, run = sp.source_run(ROOT, rid, ("train_pixel",), resolved,
                                 ("val_preds.parquet",) + tuple(f"ckpt_seed{s}.pt" for s in seeds))
        t0 = sp.now()
        vprob, prob = [], []
        for s in seeds:
            st = torch.load(run / f"ckpt_seed{s}.pt", map_location="cpu", weights_only=True)
            bs = a.pred_batch or cfg["batch"]
            vprob.append(score(a.model, st, va_ids, dev, bs, a.workers))
            prob.append(score(a.model, st, test_ids, dev, bs, a.workers))
        vdiff, vmean = sp.val_diff(run, va_ids, seeds, np.stack(vprob), mean=True)
        print(json.dumps({"val_reproduction_max_abs_diff": vdiff, "val_reproduction_mean_abs_diff": vmean}))
        if vmean > PIXEL_VAL_MEAN:
            raise SystemExit(f"checkpoints do not reproduce {rid}'s validation predictions (mean abs diff {vmean})")
        print(json.dumps(sp.finish(ROOT, rid, resolved, ent, test_ids, seeds, np.stack(prob), vdiff, t0,
                                   tol=PIXEL_VAL_MAX, extra_result={"val_reproduction_mean_abs_diff": vmean,
                                                                    "val_reproduction_mean_tol": PIXEL_VAL_MEAN})))
    except BaseException as e:
        sp.failed(ROOT, rid, resolved, e)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(DEFAULTS), required=True)
    ap.add_argument("--protocol", default="rwf")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--tcfg", default="c1", choices=["c1", "c2", "c3", "c4"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int, help="pilot: first N train and N val clips")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--predict-sealed", metavar="RUN_ID",
                    help="no training: score the protocol's sealed test set with RUN_ID's ckpt_seed*.pt (same "
                         "arguments as that run); writes sealed/preds/RUN_ID/test_preds.parquet + ledger")
    ap.add_argument("--pred-batch", type=int, help="inference batch size for --predict-sealed (memory only)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import torch
    import yaml

    from vio.train.determinism import set_determinism

    mult = yaml.safe_load((ROOT / "configs/tuning.yaml").read_text())["pixel"][a.tcfg]
    cfg = {**COMMON, **DEFAULTS[a.model]}
    cfg["lr"] *= mult["lr"]
    cfg["weight_decay"] *= mult["weight_decay"]
    if a.epochs:
        cfg["epochs"] = a.epochs
    cfg["dro"] = a.protocol.startswith("lodo:")
    cfg["tcfg"] = a.tcfg
    seeds = parse_seeds(a.seeds)
    _, tr_ids, va_ids = protocol_split(a.protocol)
    ev_ids = protocol_eval(a.protocol)
    if a.limit:
        tr_ids, va_ids, ev_ids = tr_ids[: a.limit], va_ids[: a.limit], ev_ids[: a.limit]
    ytr, yva = labels_for(tr_ids), labels_for(va_ids)
    yev = labels_for(ev_ids) if ev_ids else np.zeros(0, int)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    resolved = {"model": a.model, "protocol": a.protocol, **cfg, "seeds": seeds, "limit": a.limit, "cudnn_deterministic": False}
    if os.environ.get("GATV_GRAD_CKPT") == "1":  # activation checkpointing (memory only; recorded for traceability)
        resolved["grad_ckpt"] = True
    frames_meta = {}
    from vio.pixel.data import frames_cache

    for d in sorted({c.split(":")[0] for c in tr_ids + va_ids + ev_ids}):
        frames_meta[f"frames_{d}"] = sha256_file(frames_cache(ROOT, d) / "meta.json")
    if a.predict_sealed:
        return predict_sealed(a, resolved, seeds, va_ids, protocol_test(a.protocol), dev, cfg)
    env_lock = ROOT / "env/laptop.lock"
    chash = config_hash(commit, resolved, frames_meta, sha256_file(env_lock) if env_lock.exists() else "na")
    run_id = (f"px-{a.model}-{a.protocol.replace(':', '_')}{'' if a.tcfg == 'c1' else '-' + a.tcfg}{a.tag}"
              f"-{chash[:12]}")
    run = ROOT / "runs" / run_id
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({"config_hash": chash, "git_commit": commit, **resolved}, indent=1))
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    rows, per_seed, best_eps, curves, ev_rows, ev_auc = [], [], [], {}, [], []
    try:
        # seeds fixed per run; bitwise determinism is not required for the pixel references (cuDNN LSTM/3D conv)
        set_determinism(seeds[0])
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False  # D-034: documented nondeterministic cuDNN conv (rule 11)
        torch.backends.cudnn.benchmark = False
        for s in seeds:
            b, be, prob, state, curve, evp = run_seed(a.model, cfg, s, tr_ids, va_ids, ytr, yva, dev, a.workers, print,
                                                      ev_ids, yev)
            if evp is not None:
                ev_auc.append(auroc(yev, evp))
                ev_rows += [{"clip_id": c, "seed": s, "prob": float(p), "label": int(t)}
                            for c, p, t in zip(ev_ids, evp, yev)]
            per_seed.append(b)
            best_eps.append(be)
            curves[s] = curve
            torch.save(state, run / f"ckpt_seed{s}.pt")
            rows += [{"clip_id": c, "seed": s, "prob": float(p), "label": int(y)} for c, p, y in zip(va_ids, prob, yva)]
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": run_id, "kind": "train_pixel",
                      "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
                      "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash,
                      "config": resolved, "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    pd.DataFrame(rows).to_parquet(run / "val_preds.parquet", index=False)
    (run / "curves.json").write_text(json.dumps(curves))
    secs = time.time() - st
    result = {"val_auroc_per_seed": [round(float(v), 6) for v in per_seed],
              "val_auroc_mean": round(float(np.mean(per_seed)), 6), "best_epoch_per_seed": best_eps,
              "n_train": len(tr_ids), "n_val": len(va_ids), "seconds": round(secs, 1),
              "train_clips_per_s": round(len(tr_ids) * cfg["epochs"] * len(seeds) / secs, 2),
              "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
              "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == "cuda" else 0}
    outs = ["val_preds.parquet", "config.json", "curves.json"] + [f"ckpt_seed{s}.pt" for s in seeds]
    if ev_ids:
        pd.DataFrame(ev_rows).to_parquet(run / "eval_preds.parquet", index=False)
        outs.append("eval_preds.parquet")
        result.update({"n_eval": len(ev_ids), "eval_auroc_per_seed": [round(float(v), 6) for v in ev_auc],
                       "eval_auroc_mean": round(float(np.mean(ev_auc)), 6)})
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": run_id, "kind": "train_pixel", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash, "config": resolved,
        "outputs": {f: sha256_file(run / f) for f in outs}, "result": result})
    print(json.dumps(result))


if __name__ == "__main__":
    main()
