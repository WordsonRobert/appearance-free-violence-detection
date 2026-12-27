"""SAP §12 unblinding: run EXACTLY ONCE, after the user confirms (RED). Everything after it is post hoc.

python scripts/unblind.py --dry-run-val                 code check on VALIDATION predictions + open labels (no test
                                                        data, no decryption, no lock); writes results/dryrun/unblind_dryrun.json
python scripts/unblind.py --confirm YYYY-MM-DD          the real run (date = today = the user's approval date)

Real run, in order: refuses if UNBLINDED.lock exists; verifies the ledger hash chain; recomputes the Merkle root of
all sealed test predictions and requires it to equal the committed results/sealed/merkle.json (and that file to be
committed in git); requires the SAP-v2.0 tag, A-003 in docs/SAP_AMENDMENTS.md and a complete
results/audit/h1_comparator.json; decrypts the RWF test labels (age identity outside the repo); then computes the
confirmatory analyses and writes results/unblinded/confirmatory.json and UNBLINDED.lock (hashes of inputs/outputs),
and a ledger entry (kind unblind).

Analyses (SAP §5-§6, A-002, A-003): (A) per-cell metrics for every selected cell (seed-averaged scores; threshold
chosen on the cell's own validation predictions by the SAP §8 rule; per-seed AUROC mean/SD; n, k); (B) H1 = mean over
the 4 LODO targets of AUROC(CIGN-3D) - AUROC(comparator), hierarchical bootstrap 10,000 (BCa, percentile fallback),
decision lower bound > 0, with the permutation and DeLong-Stouffer checks and the intersection-union sensitivity
against each pixel model; (C) H2 (confirmatory only if H1 passes; always computed and written, labelled): RWF, lower bound > -0.05 vs the best pixel model on RWF
validation; (D) Family 3 (confirmatory only if H1 or H2 passes; always computed and written, labelled): the 8 adjacent ladder contrasts (A-002 Q1) on the P2 statistic,
two-sided paired-permutation p-values, Holm (amendment A-004);
(E) exact McNemar on hard predictions for the H1/H2 pairs; (F) P2 per family; (G) A-005 G1-clean sensitivity: H1, P2
and Family 3 on the LODO target sets minus the 490 clips scored by the G1 inner-LODO cells (primary decides). Family-4 analyses (calibration, conformal, subgroups,
multiverse, robustness) are separate scripts run after this one.
"""
import argparse
import io
import json
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.data.protocols import protocol_test  # noqa: E402
from vio.data.sealing import KEY_PATH, read_manifest  # noqa: E402
from vio.eval.assemble import cells, sealed_paths, val_preds  # noqa: E402
from vio.eval.metrics import auroc, compute_all  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.stats.calibration import balanced_accuracy_threshold  # noqa: E402
from vio.stats.confirmatory import Target, bootstrap, delong_combined, permutation  # noqa: E402
from vio.stats.inference import mcnemar_exact  # noqa: E402

SEED = 20261213
LODO = [f"lodo:{d}" for d in ("rwf2000", "rlvs", "hockey", "scvd")]
PIXEL = ("mnv2_bilstm", "x3d_s", "videomae_b")
LADDER = ["l0-fixed", "pg-L1", "pg-L2", "pg-L3", "pg-L4", "pg-L5", "pg-L7", "pg-L8", "cign3d"]  # A-002 Q1 (L9=CIGN-3D)
LOCK = ROOT / "UNBLINDED.lock"
G1CLEAN = ROOT / "manifests/g1_clean_exclusions.csv"  # A-005: 490 target clips scored by the G1 inner-LODO cells
G1CLEAN_SHA = "a269664dd7009e3e792629fb5b43200336afec9d6908c226e00f51e48aaefe1a"
TAG = "pre-unblind"


def sh(*cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def pre_checks() -> dict:
    if LOCK.exists():
        raise SystemExit("UNBLINDED.lock exists: unblind.py runs exactly once")
    r = sh(sys.executable, "scripts/verify_ledger.py")
    if r.returncode or "ledger OK" not in r.stdout:
        raise SystemExit(f"ledger verification failed: {r.stdout[-300:]} {r.stderr[-300:]}")
    m = ROOT / "results/sealed/merkle.json"
    if not m.exists():
        raise SystemExit("results/sealed/merkle.json missing: run scripts/merkle_sealed.py --commit and commit it")
    if sh("git", "ls-files", "--error-unmatch", "results/sealed/merkle.json").returncode:
        raise SystemExit("merkle.json is not committed in git")
    if sh("git", "diff", "--quiet", "HEAD", "--", "results/sealed/merkle.json").returncode:
        raise SystemExit("merkle.json differs from the committed version")
    committed = json.loads(m.read_text())["root"]
    chk = sh(sys.executable, "scripts/merkle_sealed.py", "--check")
    now = json.loads([x for x in chk.stdout.splitlines() if x.startswith("{")][-1])
    if now["root"] != committed or now["problems"]:
        raise SystemExit(f"Merkle mismatch: committed {committed} vs recomputed {now['root']} ({now['problems']})")
    if "SAP-v2.0" not in sh("git", "tag").stdout.split():
        raise SystemExit("git tag SAP-v2.0 missing")
    if "## A-003" not in (ROOT / "docs/SAP_AMENDMENTS.md").read_text():
        raise SystemExit("A-003 not in docs/SAP_AMENDMENTS.md")
    h1 = json.loads((ROOT / "results/audit/h1_comparator.json").read_text())
    if h1.get("status") != "complete":
        raise SystemExit("h1_comparator.json is not complete")
    if sha256_file(G1CLEAN) != G1CLEAN_SHA or G1CLEAN_SHA not in (ROOT / "docs/SAP_AMENDMENTS.md").read_text():
        raise SystemExit("G1-clean exclusion list does not match the SHA-256 committed in A-005")
    if TAG not in sh("git", "tag").stdout.split():
        raise SystemExit(f"git tag {TAG} missing")
    frozen = ["scripts", "src", "configs", "manifests", "results/audit/h1_comparator.json", "results/sealed/merkle.json"]
    if sh("git", "diff", "--quiet", TAG, "--", *frozen).returncode or sh("git", "diff", "--quiet", "--", *frozen).returncode:
        raise SystemExit(f"analysis code/inputs differ from tag {TAG}")
    return {"ledger": r.stdout.strip().splitlines()[-1], "merkle_root": committed, "n_leaves": now["n_leaves"],
            "tag": TAG, "tag_commit": sh("git", "rev-list", "-n", "1", TAG).stdout.strip(),
            "head": sh("git", "rev-parse", "HEAD").stdout.strip(), "g1_clean_sha256": G1CLEAN_SHA}


def sealed_rwf_labels() -> pd.Series:
    import pyrage

    ident = pyrage.x25519.Identity.from_str(KEY_PATH.read_text().strip())
    raw = pyrage.decrypt((ROOT / "sealed/rwf2000_labels.parquet.age").read_bytes(), [ident])
    df = pd.read_parquet(io.BytesIO(raw))
    return df.set_index("clip_id")["label"].astype(int)


class Data:
    """Evaluation clips, labels and per-seed scores of a cell: test (real) or validation (dry run)."""

    def __init__(self, dry: bool):
        self.dry = dry
        self._rwf = None if dry else sealed_rwf_labels()
        self._groups = {}

    def labels(self, ids):
        out = []
        for c in ids:
            ds = c.split(":")[0]
            m = self._man(ds)
            lab = int(m.at[c, "label"])
            if lab == -1:
                if self.dry:
                    raise RuntimeError("dry run touched a sealed clip")
                lab = int(self._rwf.loc[c])
            out.append(lab)
        return np.array(out)

    def _man(self, ds):
        if ds not in self._groups:
            self._groups[ds] = read_manifest(ds, ROOT).set_index("clip_id")
        return self._groups[ds]

    def groups(self, ids):
        g = np.array([c.split(":")[0] + ":" + str(self._man(c.split(":")[0]).at[c, "group_id"]) for c in ids])
        return np.unique(g, return_inverse=True)[1]

    def scores(self, cell) -> pd.DataFrame:
        """clip_id x seed matrix (DataFrame, rows seeds)."""
        if self.dry:
            v = val_preds(cell)
            return v.pivot_table(index="seed", columns="clip_id", values="prob")
        parts = [pd.read_parquet(p) for p in sealed_paths(cell)]
        t = pd.concat(parts, ignore_index=True)
        mem = {s for m in cell.members for s in m.seeds}
        t = t[t.seed.isin(mem)]
        S = t.pivot_table(index="seed", columns="clip_id", values="prob")
        ids = protocol_test(cell.protocol)
        missing = set(ids) - set(S.columns)
        if missing:
            raise SystemExit(f"{cell.family} {cell.protocol}: {len(missing)} test clips without predictions")
        return S[ids]


def threshold(cell):
    v = val_preds(cell)
    s = v.groupby("clip_id").agg(prob=("prob", "mean"), label=("label", "first"))
    return float(balanced_accuracy_threshold(s.label.to_numpy(), s.prob.to_numpy()))


def cell_metrics(D, cell):
    S = D.scores(cell)
    ids = list(S.columns)
    y = D.labels(ids)
    p = S.mean(axis=0).to_numpy()
    out = compute_all(y, p, threshold(cell))
    per = [auroc(y, S.loc[s].to_numpy()) for s in S.index]
    out.update({"family": cell.family, "protocol": cell.protocol, "tcfg": cell.selected, "k_seeds": len(per),
                "auroc_per_seed": per, "auroc_seed_mean": float(np.mean(per)),
                "auroc_seed_sd": float(np.std(per, ddof=1)) if len(per) > 1 else 0.0,
                "members": [m.run_id for m in cell.members]})
    return out


def make_target(D, ca, cb, exclude=frozenset()):
    Sa, Sb = D.scores(ca), D.scores(cb)
    ids = sorted(set(Sa.columns) & set(Sb.columns))
    if len(ids) != Sa.shape[1] or len(ids) != Sb.shape[1]:
        raise SystemExit(f"clip sets differ: {ca.family} vs {cb.family} on {ca.protocol}")
    ids = [c for c in ids if c not in exclude]  # A-005 G1-clean sensitivity: identical reduced set for both models
    return Target(ca.protocol, D.labels(ids), D.groups(ids), Sa[ids].to_numpy(), Sb[ids].to_numpy())


def p2(D, C, fam, exclude=frozenset()):
    """P2: equal-weighted mean over the 4 LODO targets of the seed-averaged AUROC (optionally on G1-clean sets)."""
    per = {}
    for p in LODO:
        S = D.scores(C[(fam, p)])
        ids = [c for c in S.columns if c not in exclude]
        per[p] = {"auroc": auroc(D.labels(ids), S[ids].mean(axis=0).to_numpy()), "n": len(ids)}
    return {"mean": float(np.mean([v["auroc"] for v in per.values()])), "per_target": per}


def contrast(T, n_boot, lower_ok):
    t0 = time.time()
    b = bootstrap(T, n_boot=n_boot, seed=SEED)
    out = {"targets": [t.name for t in T], "n_clips": [int(len(t.y)) for t in T], "bootstrap": b,
           "permutation": permutation(T, n_perm=n_boot, seed=SEED), "delong": delong_combined(T),
           "passes": bool(b["ci"][0] > lower_ok), "decision_bound": lower_ok, "seconds": round(time.time() - t0, 1)}
    pb, pp = out["bootstrap"]["ci"][0] > lower_ok, out["permutation"]["p_one_sided"] < 0.025
    out["checks_agree_with_bootstrap"] = bool(pb == pp)
    return out


def mcnemar_pair(D, ca, cb):
    res = {}
    for prot_a, prot_b in [(ca, cb)]:
        Sa, Sb = D.scores(prot_a), D.scores(prot_b)
        ids = sorted(set(Sa.columns) & set(Sb.columns))
        y = D.labels(ids)
        pa = (Sa[ids].mean(axis=0).to_numpy() >= threshold(prot_a)).astype(int)
        pb = (Sb[ids].mean(axis=0).to_numpy() >= threshold(prot_b)).astype(int)
        res[ca.protocol] = mcnemar_exact(pa == y, pb == y)
    return res


def family3(D, C, n_boot, exclude=frozenset()):
    fam3 = []
    for lo, hi in zip(LADDER[:-1], LADDER[1:]):
        r = contrast([make_target(D, C[(hi, p)], C[(lo, p)], exclude) for p in LODO], n_boot, 0.0)
        p1 = r["permutation"]["p_one_sided"]
        r.update({"contrast": f"{lo} -> {hi}", "p_two_sided": float(min(1.0, 2 * min(p1, 1 - p1 + 1 / (n_boot + 1))))})
        fam3.append(r)
    for r, q in zip(fam3, holm([r["p_two_sided"] for r in fam3])):
        r["p_holm"] = q
        r["significant_fwer05"] = bool(q < 0.05)
    return fam3


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * ps[i]))
        adj[i] = running
    return adj.tolist()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run-val", action="store_true")
    g.add_argument("--confirm", help="today's date (YYYY-MM-DD): the user's approval date")
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()
    dry = a.dry_run_val
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if not dry:
        if a.confirm != date.today().isoformat():
            raise SystemExit("--confirm must be today's date (the user's approval)")
        checks = pre_checks()
    else:
        checks = {"note": "DRY RUN on validation predictions and open labels (code check, not a result)"}
    h1c = json.loads((ROOT / "results/audit/h1_comparator.json").read_text())
    D = Data(dry)
    C = {(c.family, c.protocol): c for c in cells() if c.selected is not None and c.members}
    out = {"mode": "dry-run-val" if dry else "unblinded", "started": t0, "checks": checks,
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

    dest = ROOT / ("results/dryrun/unblind_dryrun.json" if dry else "results/unblinded/confirmatory.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    out["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    dest.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"mode": out["mode"], "H1": {k: out["H1"][k] for k in ("comparator", "passes")} | {
        "estimate": out["H1"]["bootstrap"]["estimate"], "ci": out["H1"]["bootstrap"]["ci"]},
        "H2": {"passes": out["H2"]["passes"], "status": out["H2"]["gatekeeping_status"]},
        "cells": len(table), "skipped": len(skipped), "out": str(dest.relative_to(ROOT))}, default=float))
    if not dry:
        lock = {"unblinded_at": out["finished"], "user_approval_date": a.confirm, "checks": checks,
                "output": {str(dest.relative_to(ROOT)): sha256_file(dest)}}
        LOCK.write_text(json.dumps(lock, indent=1))
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": f"unblind-{a.confirm}", "kind": "unblind",
                      "status": "ok", "start": t0, "end": out["finished"], "config": {"n_boot": a.n_boot},
                      "outputs": {str(dest.relative_to(ROOT)): sha256_file(dest), "UNBLINDED.lock": sha256_file(LOCK)}})


if __name__ == "__main__":
    main()
