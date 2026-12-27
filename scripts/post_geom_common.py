"""Shared helpers for the post-unblinding geometric robustness analyses (post hoc, exploratory; Family 4).

Rebuilds the person-graph inputs (and the MotionBERT 3D lifts for the 3D rungs) of a set of clips from the cached
det/track/pose extractions after a deterministic input TRANSFORM, then re-scores saved checkpoints of selected cells.
The builders are the frozen ones (vio.graphs.person_graph.build_clip, vio.extract.lift3d.*); only their inputs change.

Transforms (fixed before any result was looked at):
  none                 : identity (sanity: must reproduce the cached inputs / sealed test predictions)
  jitter:<p>           : every pose keypoint (all 133 whole-body points) of every pose detection is, independently with
                         probability p, displaced by Gaussian noise N(0, (0.10*h)^2) in x and in y, where h = the
                         person's height = vertical extent of the 17 COCO body keypoints with score > 0.3 (fallback:
                         extent of all keypoints with score > 0; else 1 px). Scores unchanged.
  dropout:<p>          : every pose keypoint independently with probability p gets score 0 (and coordinates 0), i.e.
                         is treated as missing by the builders.
  conf:<tau>           : person detections (track rows) with detector confidence < tau are removed before building
                         (geometric analogue of a weaker detector).
  trunc:<f>            : early detection: only the first ceil(f * n) of the clip's sampled frames are available.
RNG: numpy default_rng([20261213, crc32(clip_id), crc32(transform)]) per clip -> reproducible, independent of order.
"""
from __future__ import annotations

import json
import math
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CLAMP = 1e4
SEED = 20261213
GPU_CAP_MB = 2000  # coordinator limit 2.5 GB (21:30): this process never holds more than 2 GB
GPU_MIN_FREE_MB = 2500  # start a GPU step only when need (<= 2 GB) + 500 MB is free


def wait_gpu():
    """Block until the GPU has >= GPU_MIN_FREE_MB free, then cap this process at GPU_CAP_MB."""
    import subprocess
    import time as _t

    import torch
    while True:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
        try:
            free = int(r.stdout.strip().splitlines()[0])
        except Exception:
            free = 0
        if free >= GPU_MIN_FREE_MB:
            break
        _t.sleep(60)
    tot = torch.cuda.get_device_properties(0).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_CAP_MB / tot), 0)


def _rng(cid: str, spec: str):
    return np.random.default_rng([SEED, zlib.crc32(cid.encode()), zlib.crc32(spec.encode())])


def person_height(kp: np.ndarray, sc: np.ndarray) -> float:
    m = sc[:17] > 0.3
    y = kp[:17, 1][m]
    if len(y) < 2:
        y = kp[:, 1][sc > 0]
    return float(y.max() - y.min()) if len(y) >= 2 and y.max() > y.min() else 1.0


def apply_transform(spec: str, cid: str, info: dict, track: pd.DataFrame, pose: dict | None):
    if spec == "none":
        return info, track, pose
    kind, val = spec.split(":")
    v = float(val)
    rng = _rng(cid, spec)
    if kind == "trunc":
        fi = list(info["frame_idx"])
        info = {**info, "frame_idx": fi[:max(1, math.ceil(v * len(fi)))]}
        return info, track, pose
    if kind == "conf":
        return info, track[track.conf >= v].reset_index(drop=True), pose
    if pose is None or not len(pose["det_row"]):
        return info, track, pose
    kp = pose["kpts"].astype(np.float32).copy()
    sc = pose["scores"].astype(np.float32).copy()
    hit = rng.random(sc.shape) < v
    if kind == "jitter":
        h = np.array([person_height(kp[i], sc[i]) for i in range(len(kp))], np.float32)
        noise = rng.normal(0.0, 1.0, kp.shape).astype(np.float32) * (0.10 * h)[:, None, None]
        kp = np.where(hit[..., None], kp + noise, kp)
    elif kind == "dropout":
        sc = np.where(hit, 0.0, sc).astype(np.float32)
        kp = np.where(hit[..., None], 0.0, kp).astype(np.float32)
    else:
        raise ValueError(spec)
    return info, track, {**pose, "kpts": kp, "scores": sc}


_G = {}


def _init(caches, spec, t, k, need3d):
    _G.update(caches=caches, spec=spec, t=t, k=k, need3d=need3d)


def _one(cid):
    from vio.extract import lift3d as L
    from vio.graphs.person_graph import build_clip, load_clip_inputs

    det, track, pose = _G["caches"][cid.split(":")[0]]
    info, tr, ps = load_clip_inputs(det, track, pose, cid)
    info, tr, ps = apply_transform(_G["spec"], cid, info, tr, ps)
    n, e, nm, tm, _ = build_clip(info, tr, ps, _G["t"], _G["k"])
    out = {"node": np.clip(n, -CLAMP, CLAMP).astype(np.float16), "edge": np.clip(e, -CLAMP, CLAMP).astype(np.float16),
           "nmask": nm, "tmask": tm}
    if _G["need3d"]:
        kp, sc, hp, nm2 = L.slot_pose2d(info, tr, ps, _G["t"], _G["k"])
        out["seqs"] = [L.prep_sequence(kp[:, j], sc[:, j], hp[:, j]) for j in range(_G["k"])]
        out["hp"], out["nm2"], out["tsec"] = hp, nm2, L.sample_times(info, _G["t"])
    return out


def rebuild(ids: list[str], spec: str, need3d: bool, workers: int = 2, t: int = 32, k: int = 6, batch: int = 16):
    """Inputs for ids after transform spec: G {node, edge, nmask, tmask} (as load_graphs) and, if need3d, Z {j3d,
    traj, rep, ok, tsec} (as load_lift; MotionBERT on GPU, flip-TTA, same canonicalisation as scripts/lift3d.py)."""
    from build_person_graphs import find_caches

    caches = {ds: find_caches(ds) for ds in sorted({c.split(":")[0] for c in ids})}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(caches, spec, t, k, need3d)) as ex:
        res = list(ex.map(_one, ids, chunksize=16))
    G = {key: np.stack([r[key] for r in res]) for key in ("node", "edge", "nmask", "tmask")}
    if not need3d:
        return G, None
    import torch

    from vio.extract import lift3d as L
    N = len(ids)
    Z = {"j3d": np.zeros((N, t, k, 51), np.float16), "traj": np.zeros((N, t, k, 3), np.float16),
         "rep": np.zeros((N, t, k, 512), np.float16), "ok": np.zeros((N, t, k), bool),
         "tsec": np.stack([r["tsec"] for r in res]).astype(np.float32)}
    wait_gpu()
    model = _mb_model()
    jobs = [(i, j, s) for i, r in enumerate(res) for j, s in enumerate(r["seqs"]) if s is not None]
    for b in range(0, len(jobs), batch):
        chunk = jobs[b:b + batch]
        x = torch.tensor(np.stack([c[2] for c in chunk]), device="cuda")
        p, rr = L.lift(model, x)
        p, rr = p.float().cpu().numpy(), rr.float().cpu().numpy()
        for q, (i, j, _) in enumerate(chunk):
            hp, nm = res[i]["hp"][:, j], res[i]["nm2"][:, j]
            jj, tt, _H = L.canonical(p[q], hp)
            m = nm[:, None]
            Z["j3d"][i, :, j] = np.clip(jj * m, -1e4, 1e4)
            Z["traj"][i, :, j] = np.clip(tt * m, -1e4, 1e4)
            Z["rep"][i, :, j] = rr[q] * m
            Z["ok"][i, :, j] = nm
    del model
    _MB.clear()
    torch.cuda.empty_cache()
    return G, Z


_MB = {}


def _mb_model():
    from vio.extract import lift3d as L
    from vio.integrity.hashing import sha256_file
    if "m" not in _MB:
        ckpt = (ROOT / "caches/weights/hf/hub" / f"models--{L.MB_HF_REPO.replace('/', '--')}" / "snapshots"
                / L.MB_HF_REV / L.MB_CKPT)
        if sha256_file(ckpt) != L.MB_CKPT_SHA256:
            raise SystemExit("MotionBERT checkpoint hash mismatch")
        _MB["m"] = L.load_model(ROOT / "caches/third_party/MotionBERT", ckpt, "cuda")
    return _MB["m"]


def run_config(run_id: str) -> dict:
    from vio.integrity.ledger import live_entries
    es = [e for e in live_entries(ROOT / "ledger/ledger.jsonl") if e.get("job_id") == run_id and e.get("status") == "ok"
          and e.get("kind") in ("train_pg", "tune_pg")]
    return es[-1]["config"]


def model_inputs(cfg: dict, G: dict, Z: dict | None, ids: list[str]):
    from vio.data.protocols import load_obj
    from vio.graphs.lift_blocks import RUNG3D, build_3d_inputs
    from vio.graphs.person_graph import rung_columns
    rung = cfg["rung"]
    if rung in RUNG3D:
        blocks, wc = RUNG3D[rung]
        ncol, ecol = rung_columns("L4")
        Zc = dict(Z)
        if "obj" in blocks:
            Zc["obj"], _ = load_obj(ids)
        node, edge = build_3d_inputs(G, Zc, ncol, ecol, blocks, wc)
    else:
        ncol, ecol = rung_columns(rung)
        node, edge = np.ascontiguousarray(G["node"][..., ncol]), np.ascontiguousarray(G["edge"][..., ecol])
    return node, edge, G["nmask"], G["tmask"]


def score_cell(cell, G: dict, Z: dict | None, ids: list[str]) -> pd.DataFrame:
    """Seed-level probabilities (clip_id, seed, prob) of a GNN cell's selected members on the given inputs."""
    import torch

    from vio.integrity.rundirs import find_run_dir
    from vio.models.cign3d import CIGN3D
    from vio.models.person_graph_net import PersonGraphNet
    from vio.train.vmap_trainer import predict_pack
    rows = []
    for m in cell.members:
        cfg = run_config(m.run_id)
        node, edge, nmask, tmask = model_inputs(cfg, G, Z, ids)
        cls = {"PersonGraphNet": PersonGraphNet, "CIGN3D": CIGN3D}[cfg["model"]]
        fn, fe = node.shape[-1], edge.shape[-1]

        def make():
            return cls(fn, fe, np.zeros(fn), np.ones(fn), np.zeros(fe), np.ones(fe), d=cfg["d"], de=cfg["de"],
                       layers=cfg["layers"], heads=cfg["heads"], p=cfg["dropout"])
        wait_gpu()
        ck = torch.load(find_run_dir(ROOT, m.run_id) / "params.pt", map_location="cpu", weights_only=True)
        x = tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (node, edge, nmask, tmask))
        prob = np.concatenate([predict_pack(make, pk["best_params"], pk["buffers"], x, device="cuda", chunk=16)
                               for pk in ck["packs"]])
        for kk, (s, mc) in enumerate(zip(ck["seeds"], ck["member_cfg"])):
            if mc == m.tcfg and s in m.seeds:
                rows += [{"clip_id": c, "seed": s, "prob": float(prob[kk, j])} for j, c in enumerate(ids)]
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def test_labels(ids: list[str]) -> np.ndarray:
    """Post-unblinding test labels: RWF official test via the age identity (as scripts/unblind.py), others open."""
    import importlib.util
    from vio.data.sealing import read_manifest
    spec = importlib.util.spec_from_file_location("unblind_mod", ROOT / "scripts/unblind.py")
    u = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(u)
    rwf = None
    man = {}
    out = []
    for c in ids:
        ds = c.split(":")[0]
        if ds not in man:
            man[ds] = read_manifest(ds, ROOT).set_index("clip_id")
        lab = int(man[ds].at[c, "label"])
        if lab == -1:
            rwf = u.sealed_rwf_labels() if rwf is None else rwf
            lab = int(rwf.loc[c])
        out.append(lab)
    return np.array(out)


def groups_of(ids: list[str]) -> np.ndarray:
    from vio.data.sealing import read_manifest
    man = {}
    g = []
    for c in ids:
        ds = c.split(":")[0]
        if ds not in man:
            man[ds] = read_manifest(ds, ROOT).set_index("clip_id")
        g.append(f"{ds}:{man[ds].at[c, 'group_id']}")
    return np.unique(np.array(g), return_inverse=True)[1]


def auroc_ci(y, s, groups, n_boot: int = 1000, seed: int = SEED):
    """Seed-averaged AUROC with a percentile 95% CI from a class-stratified dedup-group bootstrap (exploratory)."""
    from vio.eval.metrics import auroc
    rng = np.random.default_rng(seed)
    est = auroc(y, s)
    idx_by = {}
    for i, (gg, yy) in enumerate(zip(groups, y)):
        idx_by.setdefault((yy, gg), []).append(i)
    keys = {c: [k for k in idx_by if k[0] == c] for c in (0, 1)}
    bs = []
    for _ in range(n_boot):
        ii = []
        for c in (0, 1):
            pick = rng.integers(0, len(keys[c]), len(keys[c]))
            for p in pick:
                ii += idx_by[keys[c][p]]
        ii = np.array(ii)
        bs.append(auroc(y[ii], s[ii]))
    return {"auroc": float(est), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n": int(len(y)), "n_boot": n_boot}


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))
