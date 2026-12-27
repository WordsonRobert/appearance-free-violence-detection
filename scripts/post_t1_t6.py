"""Post hoc table data for T1 (datasets, dedup groups, protocols) and T6 (efficiency). No test metric is computed.

python scripts/post_t1_t6.py [--no-latency]

T1: per dataset from manifests/ - clips, decodable clips, ignored files, label counts (RWF official test labels are
read through the age key after unblinding, as scripts/unblind.py does), official split counts, train-side leak
exclusions, dedup groups (group_id), confirmed duplicate links within and across datasets
(manifests/dedup/links.csv, cross_dataset_links.csv); per protocol: train / validation / test (target) sizes,
including the A-005 G1-clean target sizes.
T6: per family (selected RWF cell): trainable parameters (from the saved checkpoints: GNN/L0 best_params of one
member; pixel/skeleton state dict minus BatchNorm running statistics), FLOPs per clip (torch FlopCounterMode, one
forward, batch 1, full masks = upper bound for the graph models; n/a where the model cannot be rebuilt here) and CPU
latency per clip (batch 1, median of 10 timed forwards after 2 warm-ups, torch threads = 4); extractor cost per clip
from the ledger (seconds / clips of the ok extraction entries: frames, detection, tracking, 2D pose, 3D lift, graph
build, object features, skeletons; median over datasets). Writes results/post/t1_t6/{t1.json, t6.json} and a ledger
entry (kind post_t1_t6).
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
from vio.data.protocols import lodo_source_split, protocol_split, protocol_test  # noqa: E402
from vio.data.sealing import read_manifest  # noqa: E402
from vio.eval.assemble import cells  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.integrity.rundirs import find_run_dir  # noqa: E402

DATASETS = ["rwf2000", "rlvs", "hockey", "scvd"]
OUT = ROOT / "results/post/t1_t6"


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def t1():
    ub = _mod("unblind_mod", "scripts/unblind.py")
    rwf_test = ub.sealed_rwf_labels()
    links = pd.read_csv(ROOT / "manifests/dedup/links.csv")
    cross = pd.read_csv(ROOT / "manifests/dedup/cross_dataset_links.csv")
    out = {"datasets": {}, "protocols": {}}
    for ds in DATASETS:
        m = read_manifest(ds, ROOT)
        lab = m.label.copy()
        if (lab == -1).any():
            lab.loc[lab == -1] = m.clip_id[lab == -1].map(rwf_test).to_numpy()
        ign = ROOT / f"manifests/{ds}_ignored_files.txt"
        dec = m[m.decode_ok]
        out["datasets"][ds] = {
            "clips": int(len(m)), "decodable": int(len(dec)),
            "ignored_files": int(len([x for x in ign.read_text().splitlines() if x.strip()])) if ign.exists() else 0,
            "violent": int((lab[m.decode_ok] == 1).sum()), "non_violent": int((lab[m.decode_ok] == 0).sum()),
            "official_split": {str(k): int(v) for k, v in m.official_split.value_counts().items()},
            "split": {str(k): int(v) for k, v in m.split.value_counts().items()},
            "dedup_groups": int(m.group_id.nunique()),
            "within_dataset_links": int(sum(1 for a, b in zip(links.iloc[:, 0], links.iloc[:, 1])
                                            if str(a).startswith(ds + ":") and str(b).startswith(ds + ":"))),
            "cross_dataset_links": int(sum(1 for a, b in zip(cross.clip_a, cross.clip_b)
                                           if str(a).startswith(ds + ":") or str(b).startswith(ds + ":")))}
    g1 = pd.read_csv(ROOT / "manifests/g1_clean_exclusions.csv")
    _, tr, va = protocol_split("rwf")
    out["protocols"]["rwf"] = {"train": len(tr), "val": len(va), "test": len(protocol_test("rwf"))}
    rl = pd.read_csv(ROOT / "manifests/rlvs_folds.csv")
    for (r, f), g in rl.groupby(["repeat", "fold"]):
        _, tr, va = protocol_split(f"rlvs:r{r}f{f}")
        out["protocols"][f"rlvs:r{r}f{f}"] = {"train": len(tr), "val": len(va), "test": int((g.role == "test").sum())}
    for t in DATASETS:
        tr, va = lodo_source_split(t)
        te = protocol_test(f"lodo:{t}")
        out["protocols"][f"lodo:{t}"] = {"source_train": len(tr), "source_val": len(va), "target": len(te),
                                        "target_g1_clean": len(set(te) - set(g1.clip_id))}
    return out


def _count(state, skip=("running_mean", "running_var", "num_batches_tracked")):
    return int(sum(v.numel() for k, v in state.items() if not any(s in k for s in skip) and v.is_floating_point()))


def _timeit(fn, reps=10):
    for _ in range(2):
        fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def t6(latency=True):
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    torch.set_num_threads(4)
    rows = {}
    for c in cells():
        if c.protocol != "rwf" or not c.selected or not c.members:
            continue
        run = find_run_dir(ROOT, c.members[0].run_id)
        cfg = json.loads((run / "config.json").read_text())
        r = {"run_id": c.members[0].run_id, "tcfg": c.selected, "flops_per_clip": None, "cpu_latency_s": None}
        net, x = None, None
        if (run / "params.pt").exists():
            ck = torch.load(run / "params.pt", map_location="cpu", weights_only=True)
            pk = ck["packs"][0] if "packs" in ck else {"best_params": ck["best_params"], "buffers": ck.get("buffers", {})}
            r["params"] = int(sum(v[0].numel() for v in pk["best_params"].values()))
            mods = {"CIGN3D": "vio.models.cign3d:CIGN3D", "PersonGraphNet": "vio.models.person_graph_net:PersonGraphNet",
                    "CIGN2D": "vio.models.cign2d:CIGN2D", "NodeDeepSets": "vio.models.person_graph_net:NodeDeepSets"}
            if cfg.get("model") in mods:
                mod, cls = mods[cfg["model"]].split(":")
                b = {k: v[0] for k, v in pk["buffers"].items()}
                emu = b["edge_mu"].numpy() if "edge_mu" in b else np.zeros(cfg["n_edge_feat"], np.float32)
                esd = b["edge_sd"].numpy() if "edge_sd" in b else np.ones(cfg["n_edge_feat"], np.float32)
                net = getattr(importlib.import_module(mod), cls)(
                    cfg["n_node_feat"], cfg["n_edge_feat"], b["node_mu"].numpy(), b["node_sd"].numpy(),
                    emu, esd, d=cfg["d"], de=cfg["de"], layers=cfg["layers"],
                    heads=cfg["heads"], p=cfg["dropout"])
                net.load_state_dict({**{k: v[0] for k, v in pk["best_params"].items()}, **b}, strict=True)
                T, K = 32, 6
                x = (torch.zeros(1, T, K, cfg["n_node_feat"]), torch.zeros(1, T, K, K, cfg["n_edge_feat"]),
                     torch.ones(1, T, K, dtype=torch.bool), torch.ones(1, T, dtype=torch.bool))
        else:
            st = torch.load(run / "ckpt_seed0.pt", map_location="cpu", weights_only=True)
            r["params"] = _count(st)
            if c.family in ("mnv2_bilstm", "x3d_s", "videomae_b"):
                try:
                    from vio.pixel.models import SPECS, build

                    net = build(c.family)
                    net.load_state_dict({k: v.float() for k, v in st.items()}, strict=False)
                    sp = SPECS[c.family]
                    x = (torch.zeros(1, sp["t"], 3, sp["size"], sp["size"]),)
                except Exception as e:  # rebuild failed here (e.g. weights not cached) -> FLOPs/latency n/a
                    r["rebuild_error"] = f"{type(e).__name__}: {str(e)[:120]}"
                    net = None
        if net is not None:
            net.eval()
            try:
                with torch.no_grad():
                    fc = FlopCounterMode(display=False)
                    with fc:
                        net(*x)
                    r["flops_per_clip"] = int(fc.get_total_flops())
                    if latency:
                        r["cpu_latency_s"] = _timeit(lambda: net(*x))
            except Exception as e:
                r["forward_error"] = f"{type(e).__name__}: {str(e)[:160]}"
        rows[c.family] = r
    E = [e for e in ledger.read_entries(ROOT / "ledger/ledger.jsonl") if e.get("status") == "ok"]
    ext = {}
    for k in ("extract_frames", "extract_det", "extract_track", "extract_pose", "lift3d", "graph_pg", "objfeat",
              "skel2d"):
        per = [e["result"]["seconds"] / e["result"]["clips"] for e in E if e.get("kind") == k
               and (e.get("result") or {}).get("clips") and (e.get("result") or {}).get("seconds")]
        ext[k] = {"seconds_per_clip_median": float(np.median(per)) if per else None, "n_entries": len(per)}
    return {"models": rows, "extractors": ext, "latency_device": "cpu (torch threads 4), batch 1",
            "flops_note": "graph models: full person/time masks (upper bound); FlopCounterMode counts matmul/conv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-latency", action="store_true")
    a = ap.parse_args()
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        (OUT / "t1.json").write_text(json.dumps(t1(), indent=1))
        (OUT / "t6.json").write_text(json.dumps(t6(not a.no_latency), indent=1))
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": "post-t1-t6", "kind": "post_t1_t6", "status": "failed",
                      "start": t0, "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "error": f"{type(e).__name__}: {str(e)[:400]}"})
        raise
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": "post-t1-t6", "kind": "post_t1_t6", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "outputs": {f"results/post/t1_t6/{f}": sha256_file(OUT / f) for f in ("t1.json", "t6.json")}})
    t6j = json.loads((OUT / "t6.json").read_text())
    print(json.dumps({f: {k: v.get(k) for k in ("params", "flops_per_clip", "cpu_latency_s")} for f, v in
                      t6j["models"].items()}))


if __name__ == "__main__":
    main()
