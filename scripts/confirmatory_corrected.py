"""ERRATUM computation (D-054; after unblinding): the confirmatory analysis of scripts/unblind.py, identical steps and
functions, with ONE change: sealed test scores of GNN-family cells are filtered to the selected configuration
(scripts/post_common.CorrectData). unblind.py averaged all four tuning configurations of the sealed tuning-pack files.
Writes results/unblinded/confirmatory_corrected.json (confirmatory.json is kept unchanged) + ledger entry
(kind confirmatory_corrected). Which result is reported as confirmatory is the user's decision (amendment).

python scripts/confirmatory_corrected.py
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from post_common import U, CorrectData  # noqa: E402
from vio.eval.assemble import cells  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

LODO, PIXEL, SEED, G1CLEAN, LOCK = U.LODO, U.PIXEL, U.SEED, U.G1CLEAN, U.LOCK
sh, cell_metrics, make_target, contrast, mcnemar_pair, family3, p2 = (U.sh, U.cell_metrics, U.make_target, U.contrast,
                                                                    U.mcnemar_pair, U.family3, U.p2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()
    dry = False
    if not LOCK.exists():
        raise SystemExit("erratum computation: only after unblinding")
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    checks = {"erratum": "D-054: sealed tuning-pack rows filtered by the selected tcfg (unblind.py Data.scores bug)",
              "ledger": sh(sys.executable, "scripts/verify_ledger.py").stdout.strip().splitlines()[-1],
              "unblinded_lock": json.loads(LOCK.read_text())}
    h1c = json.loads((ROOT / "results/audit/h1_comparator.json").read_text())
    D = CorrectData(dry)
    C = {(c.family, c.protocol): c for c in cells() if c.selected is not None and c.members}
    out = {"mode": "unblinded-corrected (erratum D-054)", "started": t0, "checks": checks,
           "h1_comparator": h1c.get("h1_comparator"), "h2_best_pixel_rwf": h1c.get("h2_best_pixel_rwf")}
    table, skipped = [], []
    for (fam, prot), c in sorted(C.items()):
        try:
            table.append(cell_metrics(D, c))
        except (SystemExit, FileNotFoundError, KeyError) as e:
            skipped.append({"family": fam, "protocol": prot, "reason": str(e)[:200]})
    out["cells"], out["cells_skipped"] = table, skipped

    comp = h1c.get("h1_comparator") or ("x3d_s" if dry else None)
    T = [make_target(D, C[("cign3d", p)], C[(comp, p)]) for p in LODO]
    out["H1"] = {"comparator": comp, **contrast(T, a.n_boot, 0.0)}
    out["H1"]["mcnemar"] = {p: mcnemar_pair(D, C[("cign3d", p)], C[(comp, p)])[p] for p in LODO}
    iut = {}
    for px in PIXEL:
        if all((px, p) in C for p in LODO):
            iut[px] = contrast([make_target(D, C[("cign3d", p)], C[(px, p)]) for p in LODO], a.n_boot, 0.0)
    out["H1_IUT_sensitivity"] = {"per_pixel_model": iut, "beats_all": bool(iut) and all(v["passes"] for v in iut.values())}
    h1_pass = out["H1"]["passes"]

    best_rwf = h1c.get("h2_best_pixel_rwf") or ("x3d_s" if dry else None)
    # all results are computed and written whether or not a gate passes (user instruction 2026-12-27); the gatekeeping
    # status says which ones are confirmatory tests and which are descriptive only
    out["H2"] = {"comparator": best_rwf, **contrast([make_target(D, C[("cign3d", "rwf")], C[(best_rwf, "rwf")])],
                                                    a.n_boot, -0.05)}
    out["H2"]["mcnemar"] = mcnemar_pair(D, C[("cign3d", "rwf")], C[(best_rwf, "rwf")])
    out["H2"]["gatekeeping_status"] = ("confirmatory (H1 passed)" if h1_pass else
                                       "descriptive only: not a confirmatory test (H1 did not pass)")
    h2_pass = h1_pass and out["H2"]["passes"]

    fam3 = family3(D, C, a.n_boot)
    out["Family3"] = {"estimand": "P2 statistic (mean over 4 LODO targets), two-sided permutation p, Holm over 8 "
                                  "(amendment A-004, Q8 a)", "contrasts": fam3,
                      "gatekeeping_status": ("confirmatory (H1 or H2 passed)" if (h1_pass or h2_pass) else
                                             "descriptive only: not confirmatory tests (neither H1 nor H2 passed)")}

    fams_lodo = sorted({f for (f, p) in C if p in LODO and all((f, q) in C for q in LODO)})
    out["P2_primary"] = {f: p2(D, C, f) for f in fams_lodo}

    # A-005: pre-declared G1-clean sensitivity (primary decides; disagreement is reported, no decision switched)
    exc = frozenset(pd.read_csv(G1CLEAN).clip_id)
    if dry:  # validation stand-in targets are exactly the source-val parts the list removes: use a seeded 15% instead
        rng = np.random.default_rng(SEED)
        exc = frozenset(c for p in LODO for c in D.scores(C[("cign3d", p)]).columns if rng.random() < 0.15)
    sens = {"excluded_clips": len(exc), "exclusion_sha256": sha256_file(G1CLEAN) if not dry else "dry-run stand-in",
            "rule": "primary analysis decides H1/H2; a pass/fail disagreement is reported and discussed, never switched"}
    sens["H1"] = {"comparator": comp, **contrast([make_target(D, C[("cign3d", p)], C[(comp, p)], exc) for p in LODO],
                                                 a.n_boot, 0.0)}
    sens["H1"]["agrees_with_primary"] = bool(sens["H1"]["passes"] == out["H1"]["passes"])
    sens["P2"] = {f: p2(D, C, f, exc) for f in fams_lodo}
    sens["Family3"] = family3(D, C, a.n_boot, exc)
    out["G1_clean_sensitivity"] = sens

    dest = ROOT / "results/unblinded/confirmatory_corrected.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    dest.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"mode": out["mode"], "H1": {k: out["H1"][k] for k in ("comparator", "passes")} | {
        "estimate": out["H1"]["bootstrap"]["estimate"], "ci": out["H1"]["bootstrap"]["ci"]},
        "H2": {"passes": out["H2"]["passes"], "status": out["H2"]["gatekeeping_status"]},
        "cells": len(table), "skipped": len(skipped), "out": str(dest.relative_to(ROOT))}, default=float))
    ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": f"confirmatory-corrected-{t0[:16]}",
                  "kind": "confirmatory_corrected", "status": "ok", "start": t0, "end": out["finished"],
                  "config": {"n_boot": a.n_boot, "erratum": "D-054"},
                  "outputs": {str(dest.relative_to(ROOT)): sha256_file(dest)}})


if __name__ == "__main__":
    main()
