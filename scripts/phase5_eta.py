"""Phase 5 status and ETA to "all tables T1-T9 and figures F1-F12 generated" (MASTER_PLAN 5.1-5.5, v2 §E3).

python scripts/phase5_eta.py   -> prints the table, writes results/audit/phase5_eta.json

Status is detected from the repo (code files, result files, ledger kinds). Compute hours come from ledger-measured
durations (medians of comparable runs) times the planned run counts. Build hours (writing + testing the analysis
code) are Claude's ESTIMATES, declared below, not measurements. Schedule model: one builder (Claude) works the items in
order without breaks; each item's compute starts when its code is built and its lane (laptop GPU / CPU) is free;
post-unblinding items wait for unblind.py; unblinding is asked for as soon as the required items (req) are done and
happens immediately (user assumption); validation-side items (val: MASTER_PLAN 5.1-5.2) run in parallel."""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity.ledger import live_entries  # noqa: E402

E = live_entries(ROOT / "ledger/ledger.jsonl")


def dur(e):
    try:
        return (datetime.fromisoformat(e["end"]) - datetime.fromisoformat(e["start"])).total_seconds()
    except Exception:
        return None


def med_h(f):
    d = [dur(e) for e in E if f(e) and dur(e)]
    return float(np.median(d)) / 3600 if d else None


def cfg(e):
    return e.get("config") or {}


M = {  # ledger-measured medians (hours per run)
    "cign3d_rwf_3seed": med_h(lambda e: e.get("kind") == "train_pg" and e.get("status") == "ok"
                              and "mv_conf" in cfg(e) and cfg(e).get("protocol") == "rwf"),
    "cign3d_lodo_3seed": med_h(lambda e: e.get("kind") == "train_pg" and e.get("status") == "ok"
                               and "mv_conf" in cfg(e) and cfg(e).get("protocol") != "rwf"),
    "lift3d_per_dataset": med_h(lambda e: e.get("kind") == "lift3d" and e.get("status") == "ok"),
    "graph_build_per_dataset": med_h(lambda e: e.get("kind") == "graph_pg" and e.get("status") == "ok"),
    "vmae_laptop_train": med_h(lambda e: e.get("kind") == "train_pixel" and e.get("status") == "ok"
                               and cfg(e).get("model") == "videomae_b" and cfg(e).get("grad_ckpt")),
}
X = lambda p: (ROOT / p).exists()  # noqa: E731
has_kind = lambda k: any(e.get("kind") == k and e.get("status") == "ok" for e in E)  # noqa: E731

# id, deliverables, phase ("pre"|"post"), status, build_h (ESTIMATE), compute_h (measured-derived), lane, note
cign_set = M["cign3d_rwf_3seed"] + 4 * M["cign3d_lodo_3seed"]  # one CIGN-3D config on rwf + 4 LODO, 3 seeds
ITEMS = [
    ("finish-runs", "inputs", "req", "done", 0.0, 0.0, "laptop_gpu",
     "VideoMAE lodo:scvd c3 on laptop (measured scvd c4: 4.3 h, started 10:09) + Colab c2/audit/5 preds"),
    ("preds-h1-g1-merkle", "T5 inputs", "req", "done", 0.0, 0.0, "laptop_gpu",
     "4 VideoMAE scvd sealed preds, A-003 text, h1_comparator, gate_g1, merkle --commit"),
    ("unblind.py", "T2-T5,F2,F3,F6", "req", "done (ran once 2026-12-27)", 0.0, 0.0,
     "cpu", "label decryption, ledger+Merkle checks, all SAP §6 analyses wired (confirmatory.py/bootstrap/conformal "
            "modules exist), UNBLINDED.lock"),
    ("UNBLIND (user OK)", "-", "gate", "done" if X("UNBLINDED.lock") else "waiting", 0.0, 0.0, "cpu",
     "run once: bootstrap 10k x cells, permutations, DeLong, GLMM MCMC (compute = estimate)"),
    ("calibration", "F7 (+T2 cols)", "post", "module exists" if X("src/vio/stats/calibration.py") else "not built",
     1.5, 0.1, "cpu", "temperature on source val, ECE/Brier, reliability, ID->OOD gap"),
    ("conformal", "F6", "post", "module exists" if X("src/vio/stats/conformal.py") else "not built", 3.0, 2.0,
     "laptop_gpu", "CRC + RCPS per target, 'not attainable' cells per SAP §9; needs new scoring of the source-negative "
                   "calibration banks (1.5-2.3k clips per target) for CIGN-3D + pixel models (compute = estimate)"),
    ("multiverse analysis", "F4", "post", "runs done (45/45)", 1.5, 0.1, "cpu",
     "BH q=0.10 Family 4, spec curve, partial variance decomposition (A-002 Q7)"),
    ("variance decomposition (flagship, 4 sources)", "F10", "val", "not run", 2.0, 4 * 10 * M["cign3d_rwf_3seed"],
     "laptop_gpu", "seed/data order/aug RNG/split x 10 levels on RWF (one-at-a-time); extractor-TTA, hardware and "
                   "the VideoMAE half are NOT in this ETA (see blockers)"),
    ("learning curves (flagship)", "F12", "val", "not run", 1.0, 3 * cign_set, "laptop_gpu",
     "train fractions 0.1/0.25/0.5 (+1.0 existing) on rwf + 4 LODO, 3 seeds"),
    ("interpretability suite", "T8, F9", "val", "not built", 8.0, 3.0, "laptop_gpu",
     "attention vs Saliency/IG/GNNExplainer/PGExplainer; fidelity+-, deletion/insertion AUC vs random; Adebayo "
     "randomization; planted-signal synthetic check (method comparison on val; test numbers post-unblinding)"),
    ("pose-noise curves", "F5, T9", "post", "not built", 3.0,
     4 * 5 * (M["lift3d_per_dataset"] + M["graph_build_per_dataset"]) + 0.3, "laptop_gpu",
     "keypoint noise 0-40% (5 levels) -> rebuild 2D/3D inputs per dataset -> re-infer geometric models"),
    ("robustness corruptions (pixel + geometric)", "T9", "post", "not built", 4.0, 4.0, "laptop_gpu",
     "blur/noise/JPEG/occlusion x 3 severities; pixel models re-inferred on the laptop (estimate)"),
    ("privacy probes (scene-ID from features)", "T7, F8", "post", "partial (scene probe code exists)", 2.0, 0.5,
     "laptop_gpu", "linear probes on frozen features; gender-proxy and re-ID need labels we do not have (blocker)"),
    ("early detection", "F11", "post", "not built", 2.0, 1.0, "laptop_gpu",
     "scores on truncated windows (first 25/50/75/100% of the clip) for flagship + baselines"),
    ("subgroups", "T2/T3 supp.", "post", "not built", 2.0, 0.2, "cpu",
     "persons count, person height, keypoint confidence, detector failure"),
    ("error taxonomy (sheet)", "supp.", "post", "not built", 1.0, 0.0, "cpu",
     "seeded random sample per cell -> review sheet; categories need a human look at the clips (blocker)"),
    ("T1 / T6 / F1", "T1, T6, F1", "post", "inputs exist", 3.5, 0.5, "laptop_gpu",
     "datasets/dedup/protocols table; params, FLOPs, latency, extractor cost; pipeline figure"),
    ("make results + REFORMS", "T1-T9, F1-F12", "post", "skeleton" if X("scripts/make_results.py") else "not built",
     4.0, 0.3, "cpu", "results_manifest.yaml, \\res macros with hashes, all tables/figures, REFORMS checklist"),
]
BLOCKERS = [
    "Variance decomposition, VideoMAE half (SAP §10): 60 single-seed VideoMAE runs ~ "
    f"{60 * M['vmae_laptop_train'] / 3:.0f} laptop GPU-h (measured {M['vmae_laptop_train']:.2f} h per 3-seed run) or "
    "~80 CU on Colab -> not attainable on the remaining budget; needs a user decision (descope amendment).",
    "Variance decomposition, extractor stochasticity (flip-TTA re-extraction) and hardware (A100/L4 vs laptop): "
    "re-extraction / Colab time not budgeted -> user decision.",
    "Privacy: gender-proxy and re-ID probes need gender / identity labels that none of the four datasets provide -> "
    "user decision (descope, or an external labelled set).",
    "Error taxonomy: categorising errors needs a human look at the clips (Claude cannot watch videos reliably) -> "
    "the sheet is prepared; the user (or an annotator) fills it.",
]


def main():
    now = datetime.now()
    t_builder = now
    lane_free = {"laptop_gpu": now, "cpu": now}
    unblind_done = None
    rows = []
    order = sorted(range(len(ITEMS)), key=lambda k: {"req": 0, "gate": 1, "val": 2, "post": 3}[ITEMS[k][2]])
    for k in order:
        iid, deliv, ph, st, b, c, lane, note = ITEMS[k]
        start_b = t_builder if ph != "gate" else max(t_builder, max(r["done"] for r in rows if r["phase"] == "req"))
        if ph == "post":
            start_b = max(start_b, unblind_done) if b == 0 else start_b  # code can be written before unblinding
        built = start_b + timedelta(hours=b)
        t_builder = built if ph != "gate" else t_builder
        ready = built if ph != "post" else max(built, unblind_done)
        cstart = max(ready, lane_free[lane])
        done = cstart + timedelta(hours=c)
        lane_free[lane] = done
        if ph == "gate":
            unblind_done = done
        rows.append({"item": iid, "deliverables": deliv, "phase": ph, "status": st, "build_h_estimate": b,
                     "compute_h": round(c, 2), "lane": lane, "done": done, "note": note})
    final = max(r["done"] for r in rows)
    out = {"generated": now.isoformat(timespec="minutes"), "measured_medians_h": {k: round(v, 3) for k, v in M.items()},
           "items": [{**r, "done": r["done"].isoformat(timespec="minutes")} for r in rows],
           "eta_all_T1_T9_F1_F12": final.isoformat(timespec="minutes"),
           "eta_hours_from_now": round((final - now).total_seconds() / 3600, 1),
           "build_h_total_estimate": sum(r["build_h_estimate"] for r in rows),
           "unblind_ask_at": max(r["done"] for r in rows if r["phase"] == "req").isoformat(timespec="minutes"),
           "excluded_blockers": BLOCKERS}
    (ROOT / "results/audit").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/audit/phase5_eta.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"{r['item'][:44]:44s} {r['deliverables'][:14]:14s} {r['phase']:4s} {r['status'][:26]:26s} "
              f"build {r['build_h_estimate']:4.1f}h  compute {r['compute_h']:5.2f}h  done {r['done']:%a %H:%M}")
    print(f"ask for unblinding at ~{out['unblind_ask_at']}; ETA all T1-T9/F1-F12: {out['eta_all_T1_T9_F1_F12']} "
          f"({out['eta_hours_from_now']} h from now; build total {out['build_h_total_estimate']} h = estimate)")


if __name__ == "__main__":
    main()
