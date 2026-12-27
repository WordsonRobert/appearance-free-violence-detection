"""Scene-only probe (MASTER_PLAN 2.4; shortcut diagnostic, appearance reference - NOT an admissible model).

python scripts/scene_probe.py embed --dataset rwf2000          # person-masked frame embeddings (CPU)
python scripts/scene_probe.py fit --protocol rwf               # LR on validation protocols

embed: 8 frames per clip chosen uniformly among the det cache's sampled frames; every person box with conf >= 0.25
(dilated by 10% of its size) is filled with the ImageNet mean colour; frozen DINOv2-S/14 (pinned commit) CLS
embeddings, L2-normalised and averaged -> one 384-d vector per clip. Stored in caches/scene_probe/<key>/emb.npz.
fit: logistic regression (C=1, standardised; fixed, no tuning) on the same protocols as every other model.
If a scene-only model predicts violence well, the dataset carries scene shortcuts that geometry-only models may
also exploit indirectly (e.g. via person count, camera distance).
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

from vio.data.embed_dedup import DINOV2_COMMIT, clip_embedding, load_dinov2  # noqa: E402
from vio.data.protocols import labels_for, protocol_split  # noqa: E402
from vio.data.sealing import SEALED_PATH, read_manifest  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402
from vio.extract.frames import read_frames, sample_indices  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.cache import CacheWriter, cache_dir  # noqa: E402
from vio.integrity.hashing import config_hash, sha256_file  # noqa: E402

K = 8
CONF = 0.25
FILL_BGR = (104, 116, 124)  # ImageNet mean (B, G, R)


def det_dir_for(ds: str) -> Path:
    c = []
    for m in (ROOT / "caches/det").glob("*/meta.json"):
        try:
            j = json.loads(m.read_text())
        except json.JSONDecodeError:  # truncated write (e.g. host crash): never a valid cache
            continue
        if j.get("dataset") == ds and j["config"].get("imgsz") == 640 and j["config"].get("max_frames") == 64:
            c.append((j["created_at"], m.parent))
    return sorted(c)[-1][1]


def mask_persons(frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    f = frame.copy()
    H, W = f.shape[:2]
    for x1, y1, x2, y2 in boxes:
        dw, dh = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        a, b = int(max(0, x1 - dw)), int(max(0, y1 - dh))
        c, d = int(min(W, x2 + dw + 1)), int(min(H, y2 + dh + 1))
        f[b:d, a:c] = FILL_BGR
    return f


def embed(ds: str):
    det = det_dir_for(ds)
    man = read_manifest(ds, ROOT)
    man = man[man.decode_ok].reset_index(drop=True)
    pm_file = ROOT / f"sealed/{ds}_pathmap.csv"
    pm = pd.read_csv(pm_file).set_index("clip_id").relpath if pm_file.exists() else pd.Series(dtype=str)
    key = {"stage": "scene_probe", "extractor": "dinov2_vits14-person-masked", "version": "sp-v1",
           "weights_sha256": DINOV2_COMMIT, "config": {"k": K, "conf": CONF, "dilate": 0.1, "fill": FILL_BGR},
           "input_hash": sha256_file(det / "meta.json"), "env_hash": sha256_file(ROOT / "env/laptop.lock"),
           "dataset": ds}
    d = cache_dir(ROOT / "caches", key)
    if (d / "emb.npz").exists():
        print("exists", d)
        return
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    model = load_dinov2(device="cpu")
    raw = ROOT / "data/raw" / ds
    embs, masked_frac = [], []
    try:
        for i, r in enumerate(man.itertuples()):
            rel = r.relpath if r.relpath != SEALED_PATH else pm[r.clip_id]
            stem = r.clip_id.replace(":", "__")
            info = json.loads((det / f"{stem}.json").read_text())
            dets = pd.read_parquet(det / f"{stem}.parquet")
            sampled = np.asarray(info["frame_idx"])
            want = sampled[sample_indices(len(sampled), K)]
            frames, got, _, _ = read_frames(str(raw / rel), want)
            out, mf = [], []
            for fr, fi in zip(frames, got):
                b = dets[(dets.frame_idx == fi) & (dets.cls == 0) & (dets.conf >= CONF)][["x1", "y1", "x2", "y2"]]
                m = mask_persons(fr, b.to_numpy())
                mf.append(float((m == np.array(FILL_BGR, m.dtype)).all(-1).mean()))
                out.append(m)
            embs.append(clip_embedding(model, out, "cpu") if out else np.zeros(384, np.float32))
            masked_frac.append(float(np.mean(mf)) if mf else 0.0)
            if (i + 1) % 250 == 0:
                print(f"[scene] {i + 1}/{len(man)} {(i + 1) / (time.time() - st):.1f} clips/s", flush=True)
        with CacheWriter(ROOT / "caches", key) as w:
            np.savez(w.path / "emb.npz", emb=np.stack(embs).astype(np.float32), clip_ids=np.array(man.clip_id, dtype=str),
                     masked_frac=np.array(masked_frac, np.float32))
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": f"scene-embed-{ds}-{t0}", "kind": "scene_probe_embed",
            "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "error": f"{type(e).__name__}: {e}"[:500]})
        raise
    res = {"clips": len(man), "seconds": round(time.time() - st, 1),
           "clips_per_s": round(len(man) / (time.time() - st), 2), "masked_frac_mean": float(np.mean(masked_frac))}
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": f"scene-embed-{ds}-{d.name[:12]}", "kind": "scene_probe_embed", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": key["config"],
        "outputs": {"meta.json": sha256_file(d / "meta.json")}, "result": res})
    print(json.dumps(res), d)


def emb_for(ds: str):
    c = []
    for m in (ROOT / "caches/scene_probe").glob("*/meta.json"):
        try:
            j = json.loads(m.read_text())
        except json.JSONDecodeError:  # truncated write (e.g. host crash): never a valid cache
            continue
        if j.get("dataset") == ds and (m.parent / "emb.npz").exists():
            c.append((j["created_at"], m.parent))
    d = sorted(c)[-1][1]
    z = np.load(d / "emb.npz", allow_pickle=True)  # own ledger-hashed cache; early caches stored ids as objects
    return pd.DataFrame(z["emb"], index=z["clip_ids"].astype(str)), d


def fit(protocol: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _, tr, va = protocol_split(protocol)
    dss = sorted({c.split(":")[0] for c in tr + va})
    parts = {d: emb_for(d) for d in dss}
    E = pd.concat([p[0] for p in parts.values()])
    ytr, yva = labels_for(tr), labels_for(va)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(E.loc[tr].to_numpy(), ytr)
    p = clf.predict_proba(E.loc[va].to_numpy())[:, 1]
    a = auroc(yva, p)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = {"model": "scene_probe_lr", "C": 1.0, "protocol": protocol}
    chash = config_hash(commit, cfg, {f"emb_{d}": sha256_file(parts[d][1] / "meta.json") for d in dss},
                        sha256_file(ROOT / "env/laptop.lock"))
    run = ROOT / "runs" / f"scene-probe-{protocol.replace(':', '_')}-{chash[:12]}"
    run.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"clip_id": va, "seed": 0, "prob": p, "label": yva}).to_parquet(run / "val_preds.parquet", index=False)
    (run / "config.json").write_text(json.dumps({"config_hash": chash, "git_commit": commit, **cfg}, indent=1))
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": run.name, "kind": "scene_probe_fit", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_hash": chash, "config": cfg,
        "outputs": {f: sha256_file(run / f) for f in ["val_preds.parquet", "config.json"]},
        "result": {"val_auroc": round(a, 6), "n_train": len(tr), "n_val": len(va)}})
    print(json.dumps({"protocol": protocol, "scene_probe_val_auroc": round(a, 4)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "fit"])
    ap.add_argument("--dataset")
    ap.add_argument("--protocol")
    a = ap.parse_args()
    embed(a.dataset) if a.cmd == "embed" else fit(a.protocol)


if __name__ == "__main__":
    main()
