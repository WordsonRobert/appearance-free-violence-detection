"""Post hoc exploratory analyses behind the paper's argument (D-060): missed people, pretraining, late fusion, SCVD
subsets, perturbed perception and container metadata. CPU only; no model is trained on video.

PYTHONPATH=src python scripts/post_explore.py [--n-boot 2000]

Needs the tables bundle (sealed/, runs/, release/labels/; see README). Every quantity was defined after unblinding.
Intervals: 95% BCa bootstrap; per target, near-duplicate groups are resampled within class, then seeds within model
(the scheme of src/vio/stats/bootstrap.py, extended to statistics over several targets). Writes
results/post/explore/exploratory.json (scalars: [value]; intervals: [estimate, lo, hi]; counts: int) and a ledger entry.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402
from vio.stats.bootstrap import _group_index  # noqa: E402

OUT = ROOT / "results/post/explore"
DS = ["rwf2000", "rlvs", "hockey", "scvd"]
T = [f"lodo:{d}" for d in DS]
FAM = ["cign3d", "mnv2_bilstm", "x3d_s", "videomae_b"]
LAD = ["pg-L2", "pg-L3", "pg-L4", "deepsets"]
META = ["duration_s", "n_frames", "fps", "width", "height"]
_JOBS = {}


def auc(y, s):
    p = y == 1
    n1, n0 = int(p.sum()), int((~p).sum())
    if not n1 or not n0:
        return np.nan
    return (rankdata(s)[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


class Tgt:
    """One evaluation set: labels, groups, {model: seeds x clips}, optional covariates."""

    def __init__(self, y, g, sc, **cov):
        self.y = np.asarray(y).astype(int)
        self.g = np.asarray(g)
        self.s = {k: np.asarray(v, float) for k, v in sc.items()}
        self.c = {k: np.asarray(v) for k, v in cov.items()}
        self.bc = _group_index(self.g, self.y)


class Job:
    """A queued bootstrap."""

    def __init__(self, *a):
        self.a = a


def boot(tg, stat, seed=0):
    """Queue one bootstrap; main() runs the queue in parallel."""
    return Job(tg, stat, seed)


def bca(tg, stat, seed=0, n_boot=2000):
    """tg: list of Tgt; stat(list of (y, {model: mean score}, cov)) -> float. BCa interval."""
    rng = np.random.default_rng(seed)

    def mean(t, idx, draw):
        m = {}
        for k, v in t.s.items():
            m[k] = (v[rng.integers(0, len(v), len(v))] if draw else v).mean(0)[idx]
        return t.y[idx], m, {k: v[idx] for k, v in t.c.items()}
    full_in = [mean(t, np.arange(len(t.y)), False) for t in tg]
    full = stat(full_in)
    b = np.empty(n_boot)
    for i in range(n_boot):
        z = []
        for t in tg:
            idx = np.concatenate([gl[j] for gl in t.bc.values() for j in rng.integers(0, len(gl), len(gl))])
            z.append(mean(t, idx, True))
        b[i] = stat(z)
    b = b[np.isfinite(b)]
    z0 = stats.norm.ppf(np.clip((b < full).mean() + .5 * (b == full).mean(), 1e-6, 1 - 1e-6))
    num = den = 0.0  # acceleration summed over targets, group jackknife within each
    for k, t in enumerate(tg):
        J = []
        for g in np.unique(t.g):
            z = list(full_in)
            z[k] = mean(t, np.where(t.g != g)[0], False)
            J.append(stat(z))
        J = np.array(J)
        d = (J.mean() - J) * (len(J) - 1)
        num += np.nansum(d ** 3) / len(J) ** 3
        den += np.nansum(d ** 2) / len(J) ** 2
    a = num / (6 * den ** 1.5) if den > 0 else 0.0
    za = stats.norm.ppf([.025, .975])
    lo, hi = np.quantile(b, stats.norm.cdf(z0 + (z0 + za) / (1 - a * (z0 + za))))
    return [float(full), float(lo), float(hi)]


def gap(a, b):
    """Mean over targets of AUROC(a) - AUROC(b)."""
    return lambda z: float(np.mean([auc(y, m[a]) - auc(y, m[b]) for y, m, _ in z]))


def analyses():
    """All quantities as {name: Job | [value] | int}, in reporting order."""
    from post_common import test_scores
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedGroupKFold

    from vio.eval.assemble import cells

    man = pd.concat([pd.read_csv(ROOT / f"manifests/{d}_manifest.csv") for d in DS]).set_index("clip_id")
    rwf = pd.read_parquet(ROOT / "release/labels/rwf2000_test_labels.parquet").set_index("clip_id")["label"]
    lab = man["label"].astype(float).copy()
    lab.loc[rwf.index] = rwf.astype(float)
    cs = pd.read_csv(ROOT / "results/post/subgroups/clip_stats.csv").set_index("clip_id")
    S = {(c.family, c.protocol): test_scores(c) for c in cells(families=FAM + LAD)
         if c.selected and c.protocol in ["rwf"] + T}
    out = {}

    def put(k, v):
        out[k] = v

    def tgt(p, fam=FAM, mask=None):
        ids = S["cign3d", p].columns
        c = cs.loc[ids]
        cov = {"cov": ~c.detfail.astype(bool), "sub": man.relpath[ids].str.split("/").str[-2],
               "dur": man.duration_s[ids], "cnt": c.persons.astype(str)}
        if mask is not None:
            m = np.asarray(mask(cov))
            ids, cov = ids[m], {k: np.asarray(v)[m] for k, v in cov.items()}
        return Tgt(lab[ids], man.group_id[ids], {f: S[f, p][ids] for f in fam}, **cov)

    V = ("cign3d", "videomae_b")
    A = {p: tgt(p, V) for p in T}
    put("check_primary", boot(list(A.values()), gap(*V)))  # must agree with the confirmatory H1 estimate
    # --- (1) coverage: gap where people are found and where they are not
    C = {p: tgt(p, V, lambda c: c["cov"]) for p in T}
    F = {p: tgt(p, V, lambda c: ~np.asarray(c["cov"])) for p in T}
    for d, p in zip(DS, T):
        put(f"gap_all_{d}", boot([A[p]], gap(*V)))
        put(f"gap_found_{d}", boot([C[p]], gap(*V)))
        put(f"n_found_{d}", int(len(C[p].y)))
        put(f"n_miss_{d}", int(len(F[p].y)))
        put(f"viol_miss_{d}", [float(F[p].y.mean())])
        put(f"viol_found_{d}", [float(C[p].y.mean())])
        if d != "hockey":  # 7 clips
            put(f"gap_miss_{d}", boot([F[p]], gap(*V)))
        for nm, Q in (("found", C), ("miss", F)):
            for f in V:
                put(f"auc_{f}_{nm}_{d}", [float(auc(Q[p].y, Q[p].s[f].mean(0)))])
    put("gap_found_mean", boot(list(C.values()), gap(*V)))
    put("gap_three_mean", boot([A[p] for p in T[:3]], gap(*V)))

    def cov_cost(z):  # gap on all clips minus gap on clips with people
        r = []
        for y, m, c in z:
            k = c["cov"].astype(bool)
            r.append(auc(y, m[V[0]]) - auc(y, m[V[1]]) - auc(y[k], m[V[0]][k]) + auc(y[k], m[V[1]][k]))
        return float(np.mean(r))

    put("cov_cost_mean", boot(list(A.values()), cov_cost))
    put("cov_cost_scvd", boot([A[T[3]]], cov_cost))

    def same_count(z):  # pairs matched on the detected number of people
        y, m, c = z[0]
        P, N = np.where(y == 1)[0], np.where(y == 0)[0]
        eq = c["cnt"][P][:, None] == c["cnt"][N][None]
        k = [((m[f][P][:, None] > m[f][N][None]) + .5 * (m[f][P][:, None] == m[f][N][None]))[eq].mean() for f in V]
        return float(k[0] - k[1])

    a3 = A[T[3]]
    put("gap_samecount_scvd", [same_count([(a3.y, {f: v.mean(0) for f, v in a3.s.items()}, a3.c)])])
    # --- (2) SCVD: video-pretrained vs not; armed vs unarmed
    full = tgt(T[3])
    put("scvd_cign_minus_mnv2", boot([full], gap("cign3d", "mnv2_bilstm")))
    put("scvd_x3d_minus_mnv2", boot([full], gap("x3d_s", "mnv2_bilstm")))
    for k, cl in (("unarmed", "Violence"), ("armed", "Weaponized")):
        q = tgt(T[3], FAM, lambda c: np.isin(np.asarray(c["sub"]), [cl, "Normal"]))
        put(f"n_{k}", int((q.y == 1).sum()))
        put(f"gap_{k}_scvd", boot([q], gap(*V)))
        for f in FAM:
            put(f"auc_{f}_{k}_scvd", [float(auc(q.y, q.s[f].mean(0)))])
    # --- (3) SCVD duration and container metadata
    q = tgt(T[3], FAM, lambda c: (np.asarray(c["dur"]) > 3) & (np.asarray(c["dur"]) <= 6))
    put("n_dur36", int(len(q.y)))
    put("npos_dur36", int((q.y == 1).sum()))
    put("gap_dur36_scvd", boot([q], gap(*V)))
    for f in FAM:
        put(f"auc_{f}_dur36_scvd", [float(auc(q.y, q.s[f].mean(0)))])
    y3 = lab[S["cign3d", T[3]].columns]
    for k, v in (("pos", 1), ("neg", 0)):
        put(f"dur_median_{k}_scvd", [float(man.duration_s[y3.index[y3 == v]].median())])
    for d in DS:
        m = man[man.dataset == d]
        y = lab[m.index].to_numpy().astype(int)
        o = np.zeros(len(m))
        for r in range(5):
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=r).split(m, y, m.group_id):
                # class-balanced: otherwise an uninformative model returns the training-fold prevalence, which is
                # anti-correlated with the test fold and biases the pooled AUROC below 0.5 (Hockey)
                h = HistGradientBoostingClassifier(max_depth=3, max_iter=100, class_weight="balanced", random_state=0)
                o[te] += h.fit(m[META].iloc[tr], y[tr]).predict_proba(m[META].iloc[te])[:, 1] / 5
        fr = pd.DataFrame([o.round(9), m.duration_s], columns=m.index)
        t = Tgt(y, m.group_id, {"meta": fr.iloc[[0]], "dur": fr.iloc[[1]]})
        put(f"meta_{d}", boot([t], lambda z: float(auc(z[0][0], z[0][1]["meta"]))))
        if d == "scvd":
            put("dur_scvd", boot([t], lambda z: float(auc(z[0][0], z[0][1]["dur"]))))
    # --- (4) late fusion: equal-weight mean of the two seed-averaged probabilities
    G = [tgt(p) for p in T]
    for f in ("mnv2_bilstm", "x3d_s", "videomae_b"):
        fus = lambda z, f=f: float(np.mean([auc(y, m["cign3d"] + m[f]) for y, m, _ in z]))  # noqa: E731
        put(f"fuse_{f}", boot(G, fus))
        put(f"fuse_minus_{f}", boot(G, lambda z, f=f: float(np.mean(
            [auc(y, m["cign3d"] + m[f]) - auc(y, m[f]) for y, m, _ in z]))))
    put("fuse_minus_cign3d_mnv2_bilstm", boot(G, lambda z: float(np.mean(
        [auc(y, m["cign3d"] + m["mnv2_bilstm"]) - auc(y, m["cign3d"]) for y, m, _ in z]))))
    # --- (4b) pretraining at fixed input type; body pose versus everything after it; relations at fixed input
    put("x3d_minus_mnv2", boot(G, gap("x3d_s", "mnv2_bilstm")))
    put("vmae_minus_mnv2", boot(G, gap("videomae_b", "mnv2_bilstm")))
    H = [tgt(p, ["cign3d"] + LAD) for p in T]
    put("cign_minus_ltwo", boot(H, gap("cign3d", "pg-L2")))
    put("lfour_minus_ltwo", boot(H, gap("pg-L4", "pg-L2")))
    put("lfour_minus_deepsets", boot(H, gap("pg-L4", "deepsets")))
    for d, t in zip(DS, H):
        put(f"kin_{d}", boot([t], gap("pg-L3", "pg-L2")))
    # --- (5) perturbed perception: paired change from the unperturbed input
    N = {s: pd.read_parquet(ROOT / f"results/post/noise_curves/preds_{s}.parquet") for s in ("none", "jitter_0.4", "conf_0.6")}
    for fam, nm in (("cign3d", "cign"), ("pg-L4", "lfour")):
        P = {(s, p): n[(n.family == fam) & (n.protocol == p)].pivot(index="seed", columns="clip_id", values="prob")
             for s, n in N.items() for p in T}
        for s, k in (("jitter_0.4", "jitter"), ("conf_0.6", "conf")):
            Q = []
            for p in T:
                ids = P["none", p].columns
                Q.append(Tgt(lab[ids], man.group_id[ids], {"a": P[s, p][ids], "b": P["none", p]}))
            # the same trained seeds enter both arms, so seeds are paired: difference on the per-seed level
            for t in Q:
                t.s = {"ab": np.stack([t.s["a"], t.s["b"]], -1)}

            def st(z):
                return float(np.mean([auc(y, m["ab"][:, 0]) - auc(y, m["ab"][:, 1]) for y, m, _ in z]))
            put(f"{k}_{nm}_mean", boot(Q, st))
            for d, t in zip(DS, Q):
                put(f"{k}_{nm}_{d}", boot([t], st))
    return out


def _run(k):
    j, n = _JOBS[k]
    return k, bca(*j.a, n_boot=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    n = ap.parse_args().n_boot
    led = ROOT / "ledger/ledger.jsonl"
    t0, st = datetime.now(timezone.utc).isoformat(timespec="seconds"), time.time()
    base = {"job_id": "post-explore", "kind": "post_explore", "start": t0, "config": {"n_boot": n, "seed": 0}}
    try:
        res = analyses()
        _JOBS.update({k: (v, n) for k, v in res.items() if isinstance(v, Job)})
        with mp.get_context("fork").Pool(mp.cpu_count()) as pool:
            for k, v in pool.imap_unordered(_run, list(_JOBS)):
                res[k] = v
                print(k, np.round(v, 3).tolist(), flush=True)
        h1 = json.loads((ROOT / "results/unblinded/confirmatory_corrected.json").read_text())["H1"]["bootstrap"]
        assert abs(h1["estimate"] - res["check_primary"][0]) < 1e-9, "does not reproduce the confirmatory H1 estimate"
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "exploratory.json").write_text(json.dumps(res, indent=1) + "\n")
    except BaseException as e:
        ledger.append(led, {**base, "status": "failed", "error": f"{type(e).__name__}: {str(e)[:400]}",
                            "end": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        raise
    import sklearn

    ledger.append(led, {**base, "status": "ok", "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "outputs": {"results/post/explore/exploratory.json": sha256_file(OUT / "exploratory.json")},
                        "result": {"label": "post hoc, exploratory; after unblinding", "n_quantities": len(res),
                                   "check_primary": res["check_primary"], "seconds": round(time.time() - st, 1),
                                   "numpy": np.__version__, "scikit_learn": sklearn.__version__}})


if __name__ == "__main__":
    main()
