"""Post hoc (after unblinding; Family 4, exploratory): dataset/scene-identity leakage probe (T7, F8; A-004 Q11).

python scripts/post_privacy.py [--per-dataset 400]

Question: how well can the SOURCE DATASET of a clip (a proxy for scene/background identity: the four datasets come
from different camera set-ups) be predicted from each representation? No gender / re-ID probes (descoped, A-004).
Representations (one vector per clip):
  cign3d_penult  frozen penultimate features (input of the MLP head) of the selected CIGN-3D RWF model, seed 0
  pgL4_penult    same for the selected pg-L4 (2D person-graph) RWF model, seed 0
  geom_input     non-learned summary of the 2D geometric input (mean and std over valid person-frames of the
                 L4 node columns) - what any geometric model is given
  scene_pixels   person-masked DINOv2-S scene embedding (scripts/scene_probe.py cache) - pixel reference
Probe: standardised multinomial logistic regression (C=1, fixed), 5-fold StratifiedGroupKFold over dedup groups
(seed 20261213); balanced accuracy (chance 0.25) and macro one-vs-rest AUROC on out-of-fold predictions.
Clip sample: up to N decodable clips per dataset (seeded); no violence labels are used.
Utility axis for the privacy-utility frontier: P2 (mean LODO AUROC) of the model from
results/unblinded/confirmatory_corrected.json (P2_primary; confirmatory per A-006); the geometric-input and scene rows have no model -> utility n/a.
Writes results/post/privacy/{privacy.json, frontier.csv} and a ledger entry (kind post_privacy).
"""
import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.data.sealing import read_manifest  # noqa: E402
from vio.eval.assemble import cells  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.integrity.rundirs import find_run_dir  # noqa: E402

SEED = 20261213
DATASETS = ["rwf2000", "rlvs", "hockey", "scvd"]
OUT = ROOT / "results/post/privacy"


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sample_clips(n):
    rng = np.random.default_rng(SEED)
    ids, groups = [], []
    for ds in DATASETS:
        m = read_manifest(ds, ROOT)
        m = m[m.decode_ok].reset_index(drop=True)
        take = np.sort(rng.choice(len(m), size=min(n, len(m)), replace=False))
        ids += list(m.clip_id[take])
        groups += [f"{ds}:{g}" for g in m.group_id[take]]
    return ids, np.array(groups)


def penultimate(family, ids):
    """Penultimate (head-input) features of the selected RWF model of a GNN family, member (selected cfg, seed 0)."""
    import torch

    tp = _mod("train_pg_mod", "scripts/train_pg.py")
    cell = [c for c in cells(families=[family]) if c.protocol == "rwf"][0]
    rid = cell.members[0].run_id
    run = find_run_dir(ROOT, rid)
    cfg = json.loads((run / "config.json").read_text())
    ck = torch.load(run / "params.pt", map_location="cpu", weights_only=True)
    k = [i for i, (c, s) in enumerate(zip(ck["member_cfg"], ck["seeds"])) if c == cell.selected and s == 0][0]
    ps = ck["pack_size"]
    pk = ck["packs"][k // ps]
    j = k % ps
    params = {n: v[j] for n, v in pk["best_params"].items()}
    bufs = {n: v[j] for n, v in pk["buffers"].items()}
    G, _ = tp.load_graphs(ids)
    if cfg["rung"] in tp.RUNG3D:
        blocks3d, with_contact = tp.RUNG3D[cfg["rung"]]
        ncol, ecol = tp.rung_columns("L4")
        Z, _ = tp.load_lift(ids)
        if "obj" in blocks3d:
            Z["obj"], _ = tp.load_obj(ids)
        node, edge = tp.build_3d_inputs(G, Z, ncol, ecol, blocks3d, with_contact)
        del Z
    else:
        ncol, ecol = tp.rung_columns(cfg["rung"])
        node, edge = np.ascontiguousarray(G["node"][..., ncol]), np.ascontiguousarray(G["edge"][..., ecol])
    nmask, tmask = G["nmask"], G["tmask"]
    del G
    from vio.models.cign3d import CIGN3D
    from vio.models.person_graph_net import PersonGraphNet

    cls = {"CIGN3D": CIGN3D, "PersonGraphNet": PersonGraphNet}[cfg["model"]]
    net = cls(node.shape[-1], edge.shape[-1], bufs["node_mu"].numpy(), bufs["node_sd"].numpy(),
              bufs["edge_mu"].numpy(), bufs["edge_sd"].numpy(), d=cfg["d"], de=cfg["de"], layers=cfg["layers"],
              heads=cfg["heads"], p=cfg["dropout"])
    net.load_state_dict({**params, **bufs}, strict=True)
    net.eval()
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2.5e9 else "cpu"
    net.to(dev)
    feats, probs = [], []
    hook = net.head.register_forward_pre_hook(lambda mod, inp: feats.append(inp[0].detach().float().cpu()))
    with torch.no_grad():
        for s in range(0, len(ids), 64):
            xs = [torch.from_numpy(np.ascontiguousarray(x[s:s + 64])).to(dev) for x in (node, edge, nmask, tmask)]
            xs[0], xs[1] = xs[0].float(), xs[1].float()
            probs.append(torch.softmax(net(*xs).float(), -1)[:, 1].cpu())
    hook.remove()
    # self-check: the extracted model reproduces this member's stored validation predictions on overlapping clips
    vp = pd.read_parquet(run / "val_preds.parquet")
    vp = vp[(vp.seed == 0) & (vp.tcfg == cell.selected)].set_index("clip_id").prob
    pr = pd.Series(torch.cat(probs).numpy(), index=ids)
    ov = [c for c in ids if c in vp.index]
    diff = float(np.max(np.abs(pr.loc[ov].to_numpy() - vp.loc[ov].to_numpy()))) if ov else None
    if diff is not None and diff > 1e-3:
        raise SystemExit(f"{rid}: extracted model does not reproduce val preds (max |diff| {diff})")
    return torch.cat(feats).numpy(), {"run_id": rid, "tcfg": cell.selected, "seed": 0, "device": dev,
                                      "params_sha256": sha256_file(run / "params.pt"),
                                      "val_repro_n_overlap": len(ov), "val_repro_max_abs_diff": diff}


def geom_input(ids):
    tp = _mod("train_pg_mod", "scripts/train_pg.py")
    G, _ = tp.load_graphs(ids)
    ncol, _ = tp.rung_columns("L4")
    x = G["node"][..., ncol].astype(np.float32)
    m = (G["nmask"] & G["tmask"][..., None])[..., None]
    n = np.maximum(m.sum((1, 2)), 1)
    mu = (x * m).sum((1, 2)) / n
    sd = np.sqrt(np.maximum(((x - mu[:, None, None]) ** 2 * m).sum((1, 2)) / n, 0))
    return np.concatenate([mu, sd], 1)


def scene_pixels(ids):
    sp = _mod("scene_probe_mod", "scripts/scene_probe.py")
    E = pd.concat([sp.emb_for(ds)[0] for ds in DATASETS])
    return E.loc[ids].to_numpy()


def probe(X, y, groups):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    P = np.zeros((len(y), len(DATASETS)))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in cv.split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        clf.fit(X[tr], y[tr])
        P[te] = clf.predict_proba(X[te])
    return {"balanced_accuracy": float(balanced_accuracy_score(y, P.argmax(1))), "chance": 1.0 / len(DATASETS),
            "auroc_macro_ovr": float(roc_auc_score(y, P, multi_class="ovr", average="macro")), "n": int(len(y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", type=int, default=400)
    a = ap.parse_args()
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        ids, groups = sample_clips(a.per_dataset)
        y = np.array([DATASETS.index(c.split(":")[0]) for c in ids])
        conf = json.loads((ROOT / "results/unblinded/confirmatory_corrected.json").read_text())
        reps, meta = {}, {}
        reps["cign3d_penult"], meta["cign3d_penult"] = penultimate("cign3d", ids)
        reps["pgL4_penult"], meta["pgL4_penult"] = penultimate("pg-L4", ids)
        reps["geom_input"] = geom_input(ids)
        reps["scene_pixels"] = scene_pixels(ids)
        res = {k: {**probe(X, y, groups), "dim": int(X.shape[1])} for k, X in reps.items()}
        util = {"cign3d_penult": conf["P2_primary"]["cign3d"]["mean"], "pgL4_penult": conf["P2_primary"]["pg-L4"]["mean"]}
        rows = [{"representation": k, "dataset_id_balanced_acc": v["balanced_accuracy"],
                 "dataset_id_auroc": v["auroc_macro_ovr"], "utility_P2": util.get(k, float("nan"))}
                for k, v in res.items()]
        pd.DataFrame(rows).to_csv(OUT / "frontier.csv", index=False)
        out = {"label": "post hoc, exploratory (Family 4); after unblinding", "n_per_dataset": a.per_dataset,
               "probe": "StandardScaler + LogisticRegression(C=1), 5-fold StratifiedGroupKFold over dedup groups",
               "results": res, "models": meta, "utility_source": "results/unblinded/confirmatory_corrected.json P2_primary",
               "seconds": round(time.time() - st, 1)}
        (OUT / "privacy.json").write_text(json.dumps(out, indent=1))
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": "post-privacy", "kind": "post_privacy", "status": "failed",
                      "start": t0, "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "config": {"per_dataset": a.per_dataset}, "error": f"{type(e).__name__}: {str(e)[:400]}"})
        raise
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": "post-privacy", "kind": "post_privacy", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": {"per_dataset": a.per_dataset},
        "outputs": {f"results/post/privacy/{f}": sha256_file(OUT / f) for f in ("privacy.json", "frontier.csv")},
        "result": {k: round(v["balanced_accuracy"], 4) for k, v in res.items()}})
    print(json.dumps({k: {m: round(v[m], 4) for m in ("balanced_accuracy", "auroc_macro_ovr")} for k, v in res.items()}))


if __name__ == "__main__":
    main()
