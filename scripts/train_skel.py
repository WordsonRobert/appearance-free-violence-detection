"""Skeleton baselines ST-GCN++ and CTR-GCN (pyskl backbones, vendored) on validation protocols.

python scripts/train_skel.py --model stgcnpp --protocol rwf --seeds 0-4 [--tcfg c1] [--limit 50 --epochs 1]

Family defaults (c1) = pyskl NTU-120 2D 'j' configs at f2bf3a6: SGD lr 0.1, momentum 0.9, Nesterov, wd 5e-4,
per-iteration cosine to 0, 80 epochs (16 x RepeatDataset 5), batch 128 (16/GPU x 8 GPUs), GCNHead dropout 0,
init std 0.01, cross-entropy; ST-GCN++ = STGCN(gcn_adaptive='init', gcn_with_res=True, tcn_type='mstcn'),
CTR-GCN = CTRGCN(); COCO spatial graph; M=2 persons, T=32 (see build_skeletons.py). Tuning configs c2-c4 scale
lr / weight decay ('pixel' block of configs/tuning.yaml, which covers skeleton baselines). DG parity with the
other baselines: MixStyle on backbone features always; group-DRO (eta 0.01) over sources in LODO.
Checkpoint = best validation AUROC epoch per seed. Writes runs/<run_id>/{config.json, val_preds.parquet,
ckpt_seed<k>.pt, curves.json} + ledger (kind train_skel).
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

from vio.data.protocols import ds_of, labels_for, protocol_split, protocol_test  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import config_hash, sha256_file  # noqa: E402

DEFAULTS = {"lr": 0.1, "weight_decay": 5e-4, "momentum": 0.9, "nesterov": True, "epochs": 80, "batch": 128,
            "group_dro_eta": 0.01, "head_dropout": 0.0, "head_init_std": 0.01}
MODELS = ("stgcnpp", "ctrgcn")


def skel_cache(ds: str) -> Path:
    c = []
    for m in (ROOT / "caches/skel2d").glob("*/meta.json"):
        j = json.loads(m.read_text())
        if j.get("dataset") == ds and (m.parent / "skel.npz").exists():
            c.append((j["created_at"], m.parent))
    if not c:
        raise FileNotFoundError(f"no skel2d cache for {ds}")
    return sorted(c)[-1][1]


def load_skel(ids):
    by, out, dirs = {}, None, {}
    for i, c in enumerate(ids):
        by.setdefault(ds_of(c), []).append(i)
    for ds, idx in by.items():
        d = skel_cache(ds)
        dirs[ds] = d
        z = np.load(d / "skel.npz")
        pos = {c: i for i, c in enumerate(z["clip_ids"])}
        arr = z["x"][np.array([pos[ids[i]] for i in idx])]
        if out is None:
            out = np.zeros((len(ids),) + arr.shape[1:], np.float32)
        out[idx] = arr
    return out, dirs


def build(name):
    import torch.nn as nn

    from vio.baselines.pyskl_gcn import CTRGCN, STGCN
    from vio.pixel.models import mixstyle
    g = dict(layout="coco", mode="spatial")
    bb = (STGCN(graph_cfg=g, gcn_adaptive="init", gcn_with_res=True, tcn_type="mstcn") if name == "stgcnpp"
          else CTRGCN(graph_cfg=g))
    bb.init_weights()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.bb = bb
            self.fc = nn.Linear(256, 2)
            nn.init.normal_(self.fc.weight, 0, DEFAULTS["head_init_std"])
            nn.init.zeros_(self.fc.bias)

        def forward(self, x):
            f = self.bb(x)  # [N, M, C, T, V]
            N, M, C, T, V = f.shape
            if self.training:  # MixStyle over per-sample channel statistics (DG parity)
                f = mixstyle(f.permute(0, 1, 3, 4, 2).reshape(N, M * T * V, C)).reshape(N, M, T, V, C)
                f = f.permute(0, 1, 4, 2, 3)
            return self.fc(f.mean((3, 4)).mean(1))  # pyskl GCNHead: avg-pool T,V, mean over M

    return Net()


def parse_seeds(s):
    a, b = s.split("-") if "-" in s else (s, s)
    return list(range(int(a), int(b) + 1))


def run_seed(name, cfg, seed, X, y, ntr, dom, dev, log):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = build(name).to(dev)
    Xt = torch.from_numpy(X).to(dev)
    yt = torch.from_numpy(y).long().to(dev)
    domt = torch.from_numpy(dom).to(dev)
    nd = int(dom.max()) + 1
    dro = cfg["dro"] and nd > 1
    q = torch.full((nd,), 1.0 / nd, device=dev)
    opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=cfg["momentum"], nesterov=cfg["nesterov"],
                          weight_decay=cfg["weight_decay"])
    bs = min(cfg["batch"], ntr)
    iters = ntr // bs
    total = cfg["epochs"] * iters
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=0)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_ep, best_prob, best_state, curve = -1.0, -1, None, None, []
    yva = y[ntr:]
    for ep in range(cfg["epochs"]):
        net.train()
        perm = torch.randperm(ntr, generator=g).to(dev)
        for it in range(iters):
            i = perm[it * bs:(it + 1) * bs]
            ce = torch.nn.functional.cross_entropy(net(Xt[i]), yt[i], reduction="none")
            if dro:
                oh = (domt[i].unsqueeze(-1) == torch.arange(nd, device=dev)).float()
                gl = (oh * ce.unsqueeze(-1)).sum(0) / oh.sum(0).clamp_min(1.0)
                loss = (q * gl).sum()
                with torch.no_grad():
                    q = q * torch.exp(cfg["group_dro_eta"] * gl)
                    q = q / q.sum()
            else:
                loss = ce.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            probs = torch.cat([torch.softmax(net(Xt[j:j + 256]), -1)[:, 1]
                               for j in range(ntr, len(X), 256)]).cpu().numpy()
        a = auroc(yva, probs)
        curve.append(a)
        if (ep + 1) % 10 == 0 or ep == cfg["epochs"] - 1:
            log(f"[skel] {name} seed {seed} epoch {ep + 1}/{cfg['epochs']} val AUROC {a:.4f}")
        if a > best:
            best, best_ep, best_prob = a, ep, probs.copy()
            best_state = {k: v.detach().to("cpu", torch.float16) for k, v in net.state_dict().items()}
    return best, best_ep, best_prob, best_state, curve


SKEL_VAL_MAX, SKEL_VAL_MEAN = 0.1, 0.01  # D-040 (fp16 checkpoints, as the pixel baselines)


def predict_sealed(a, resolved, seeds, va_ids, te_ids, X, dirs, dev):
    import torch

    from vio.eval import sealed_predict as sp

    rid = a.predict_sealed
    try:
        ent, run = sp.source_run(ROOT, rid, ("train_skel",), resolved,
                                 ("val_preds.parquet", "config.json") + tuple(f"ckpt_seed{s}.pt" for s in seeds))
        src = json.loads((run / "config.json").read_text())["skel_caches"]
        for d in {ds_of(c) for c in te_ids}:
            if src.get(d, dirs[d].name) != dirs[d].name:
                raise SystemExit(f"skeleton cache for {d} differs from {rid}'s ({src[d]} vs {dirs[d].name})")
        t0 = sp.now()
        Xt = torch.from_numpy(X)
        out = []
        for s in seeds:
            net = build(a.model).to(dev)
            st = torch.load(run / f"ckpt_seed{s}.pt", map_location="cpu", weights_only=True)
            net.load_state_dict({k: v.to(dev, dtype=net.state_dict()[k].dtype) for k, v in st.items()})
            net.eval()
            with torch.no_grad():
                out.append(torch.cat([torch.softmax(net(Xt[j:j + 256].to(dev)), -1)[:, 1].cpu()
                                      for j in range(0, len(X), 256)]).numpy())
        out = np.stack(out)
        nva = len(va_ids)
        vdiff, vmean = sp.val_diff(run, va_ids, seeds, out[:, :nva], mean=True)
        print(json.dumps({"val_reproduction_max_abs_diff": vdiff, "val_reproduction_mean_abs_diff": vmean}))
        if vmean > SKEL_VAL_MEAN:
            raise SystemExit(f"checkpoints do not reproduce {rid}'s validation predictions (mean abs diff {vmean})")
        print(json.dumps(sp.finish(ROOT, rid, resolved, ent, te_ids, seeds, out[:, nva:], vdiff, t0, tol=SKEL_VAL_MAX,
                                   extra_result={"val_reproduction_mean_abs_diff": vmean,
                                                 "val_reproduction_mean_tol": SKEL_VAL_MEAN})))
    except BaseException as e:
        sp.failed(ROOT, rid, resolved, e)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--protocol", default="rwf")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--tcfg", default="c1", choices=["c1", "c2", "c3", "c4"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int, help="pilot: first N train and N val clips")
    ap.add_argument("--tag", default="")
    ap.add_argument("--predict-sealed", metavar="RUN_ID",
                    help="no training: score the protocol's sealed test set with RUN_ID's ckpt_seed*.pt (same "
                         "arguments as that run); writes sealed/preds/RUN_ID/test_preds.parquet + ledger")
    a = ap.parse_args()
    import torch
    import yaml

    from vio.train.determinism import set_determinism
    mult = yaml.safe_load((ROOT / "configs/tuning.yaml").read_text())["pixel"][a.tcfg]
    cfg = dict(DEFAULTS)
    cfg["lr"] *= mult["lr"]
    cfg["weight_decay"] *= mult["weight_decay"]
    if a.epochs:
        cfg["epochs"] = a.epochs
    cfg["dro"] = a.protocol.startswith("lodo:")
    cfg["tcfg"] = a.tcfg
    seeds = parse_seeds(a.seeds)
    _, tr_ids, va_ids = protocol_split(a.protocol)
    if a.limit:
        tr_ids, va_ids = tr_ids[: a.limit], va_ids[: a.limit]
    ids = tr_ids + va_ids
    if a.predict_sealed:  # sealed prediction: validation (reproduction check) + test clips only; labels not read
        te_ids = protocol_test(a.protocol)
        X, dirs = load_skel(va_ids + te_ids)
        y = None
    else:
        X, dirs = load_skel(ids)
        y = labels_for(ids)
    doms = sorted({ds_of(c) for c in tr_ids})
    dom = np.array([doms.index(ds_of(c)) for c in tr_ids])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    resolved = {"model": a.model, "protocol": a.protocol, **cfg, "seeds": seeds, "limit": a.limit, "cudnn_deterministic": False,
                "pyskl_commit": "f2bf3a6b08e2e8dec744692d64efdb187fd6719a"}
    if a.predict_sealed:
        return predict_sealed(a, resolved, seeds, va_ids, te_ids, X, dirs, dev)
    env_lock = ROOT / "env/laptop.lock"
    chash = config_hash(commit, resolved, {f"skel_{d}": sha256_file(p / "meta.json") for d, p in sorted(dirs.items())},
                        sha256_file(env_lock) if env_lock.exists() else "na")
    run_id = f"sk-{a.model}-{a.protocol.replace(':', '_')}{'' if a.tcfg == 'c1' else '-' + a.tcfg}{a.tag}-{chash[:12]}"
    run = ROOT / "runs" / run_id
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({"config_hash": chash, "git_commit": commit, **resolved,
                                                 "skel_caches": {d: p.name for d, p in dirs.items()}}, indent=1))
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    rows, per_seed, best_eps, curves = [], [], [], {}
    try:
        set_determinism(seeds[0])
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False  # D-034: documented nondeterministic cuDNN conv (rule 11)
        for s in seeds:
            b, be, prob, state, curve = run_seed(a.model, cfg, s, X, y, len(tr_ids), dom, dev, print)
            per_seed.append(b)
            best_eps.append(be)
            curves[s] = curve
            torch.save(state, run / f"ckpt_seed{s}.pt")
            rows += [{"clip_id": c, "seed": s, "prob": float(p), "label": int(t)}
                     for c, p, t in zip(va_ids, prob, y[len(tr_ids):])]
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": run_id, "kind": "train_skel",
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
              "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
              "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == "cuda" else 0}
    outs = ["val_preds.parquet", "config.json", "curves.json"] + [f"ckpt_seed{s}.pt" for s in seeds]
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": run_id, "kind": "train_skel", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash, "config": resolved,
        "outputs": {f: sha256_file(run / f) for f in outs}, "result": result})
    print(json.dumps(result))


if __name__ == "__main__":
    main()
