"""Post hoc (after unblinding; Family 4, exploratory, BH q = 0.10): subgroup analyses and automatic error strata
(MASTER_PLAN 5.4; A-004 Q12 b).

python scripts/post_subgroups.py

Per test clip (RWF official test + the 4 LODO target sets), label-free clip statistics from the existing caches:
  persons     median number of persons (COCO person, conf >= 0.25) per sampled frame (det cache): 0 / 1 / 2 / 3+
  height      median person-box height / frame height over all such boxes: tertiles of the pooled test clips
  kpconf      mean body-keypoint confidence over valid person-frames (graph cache, pose17 scores): tertiles of the
              pooled test clips; clips without keypoints -> "none"
  detfail     detector failure = fewer than 50% of sampled frames with >= 1 person (SAP §7 G0 rule, per clip)
Stratum boundaries are fixed from the pooled test clips' statistics (no labels, no scores) and written out.
Models: CIGN-3D, VideoMAE-B, X3D-S, selected cells; seed-averaged sealed test scores; threshold = SAP §8 rule on the
cell's own validation predictions (same code as scripts/unblind.py). Per protocol x model x stratum: n, positives,
AUROC (if >= 5 of each class), error rate, FPR, FNR. Tests: chi-square (Fisher exact for 2x2) of correct vs stratum
per protocol x model x variable; Benjamini-Hochberg over all such tests (q = 0.10). Descriptive: CIGN-3D minus
VideoMAE-B error rate per stratum. Writes results/post/subgroups/{clip_stats.csv, strata.json, subgroups.json} and a
ledger entry (kind post_subgroups).
"""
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
sys.path.insert(0, str(ROOT / "scripts"))
from post_common import CorrectData  # noqa: E402  (D-054: tcfg-filtered sealed scores)
from vio.data.protocols import load_graphs, protocol_test  # noqa: E402
from vio.eval.assemble import cells  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

OUT = ROOT / "results/post/subgroups"
PROTOCOLS = ["rwf", "lodo:rwf2000", "lodo:rlvs", "lodo:hockey", "lodo:scvd"]
MODELS = ["cign3d", "videomae_b", "x3d_s"]
CONF = 0.25
SC = slice(6 + 34, 6 + 51)  # node feature columns: box (6) | pose17 = rel xy (34) + scores (17) + flag (1)
FLAG = 6 + 51


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def clip_stats(ids):
    sp = _mod("scene_probe_mod", "scripts/scene_probe.py")
    rows = {}
    for ds in sorted({c.split(":")[0] for c in ids}):
        d = sp.det_dir_for(ds)
        for c in [c for c in ids if c.startswith(ds + ":")]:
            stem = c.replace(":", "__")
            info = json.loads((d / f"{stem}.json").read_text())
            det = pd.read_parquet(d / f"{stem}.parquet")
            det = det[(det.cls == 0) & (det.conf >= CONF)]
            fr = list(info["frame_idx"])
            per = det.groupby("frame_idx").size().reindex(fr, fill_value=0)
            h = ((det.y2 - det.y1) / float(info["height"])).to_numpy()
            rows[c] = {"persons_median": float(np.median(per.to_numpy())) if len(fr) else 0.0,
                       "frac_frames_with_person": float((per > 0).mean()) if len(fr) else 0.0,
                       "height_median": float(np.median(h)) if len(h) else np.nan}
    G, _ = load_graphs(ids, keys=("node", "nmask", "tmask"))
    ok = G["nmask"] & G["tmask"][..., None] & (G["node"][..., FLAG].astype(np.float32) > 0.5)
    sc = G["node"][..., SC].astype(np.float32).mean(-1)
    kp = np.where(ok.sum((1, 2)) > 0, (sc * ok).sum((1, 2)) / np.maximum(ok.sum((1, 2)), 1), np.nan)
    df = pd.DataFrame.from_dict(rows, orient="index").loc[ids]
    df["kpconf_mean"] = kp
    df["detfail"] = df.frac_frames_with_person < 0.5
    df.index.name = "clip_id"
    return df


def strata(df):
    hq = np.nanquantile(df.height_median, [1 / 3, 2 / 3]).tolist()
    kq = np.nanquantile(df.kpconf_mean, [1 / 3, 2 / 3]).tolist()

    def tert(x, q, names):
        return np.where(np.isnan(x), "none", np.where(x <= q[0], names[0], np.where(x <= q[1], names[1], names[2])))
    S = pd.DataFrame(index=df.index)
    p = df.persons_median.to_numpy()
    S["persons"] = np.where(p < 0.5, "0", np.where(p < 1.5, "1", np.where(p < 2.5, "2", "3+")))
    S["height"] = tert(df.height_median.to_numpy(), hq, ["small", "medium", "large"])
    S["kpconf"] = tert(df.kpconf_mean.to_numpy(), kq, ["low", "mid", "high"])
    S["detfail"] = np.where(df.detfail, "yes", "no")
    return S, {"height_tertiles": hq, "kpconf_tertiles": kq, "persons_bins": "median persons/frame <0.5,<1.5,<2.5,>=2.5",
               "detfail": "fraction of sampled frames with >=1 person < 0.5"}


def test_correct(correct, groups):
    from scipy import stats

    t = pd.crosstab(groups, correct)
    t = t.loc[t.sum(1) > 0]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return None
    if t.shape == (2, 2):
        return float(stats.fisher_exact(t.to_numpy())[1])
    return float(stats.chi2_contingency(t.to_numpy())[1])


def bh(ps):
    ps = np.asarray(ps, float)
    m = len(ps)
    order = np.argsort(ps)
    q = np.empty(m)
    prev = 1.0
    for k in range(m - 1, -1, -1):
        i = order[k]
        prev = min(prev, ps[i] * m / (k + 1))
        q[i] = prev
    return q


def main():
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        ub = _mod("unblind_mod", "scripts/unblind.py")
        D = CorrectData(False)  # after unblinding: decrypts the RWF test labels (same code as unblind.py)
        C = {(c.family, c.protocol): c for c in cells(families=MODELS) if c.selected and c.members}
        all_ids = sorted({c for p in PROTOCOLS for c in protocol_test(p)})
        df = clip_stats(all_ids)
        S, bounds = strata(df)
        df.join(S, rsuffix="_stratum").to_csv(OUT / "clip_stats.csv")
        (OUT / "strata.json").write_text(json.dumps(bounds, indent=1))
        res, tests = [], []
        for p in PROTOCOLS:
            for m in MODELS:
                c = C[(m, p)]
                sc = D.scores(c)
                ids = list(sc.columns)
                y = D.labels(ids)
                s = sc.mean(axis=0).to_numpy()
                pred = (s >= ub.threshold(c)).astype(int)
                corr = pred == y
                for var in S.columns:
                    g = S.loc[ids, var].to_numpy()
                    for lev in sorted(set(g)):
                        k = g == lev
                        yk, sk, pk = y[k], s[k], pred[k]
                        npos, nneg = int(yk.sum()), int((1 - yk).sum())
                        res.append({"protocol": p, "model": m, "variable": var, "stratum": lev, "n": int(k.sum()),
                                    "n_pos": npos, "n_neg": nneg,
                                    "auroc": float(auroc(yk, sk)) if npos >= 5 and nneg >= 5 else None,
                                    "error_rate": float(1 - corr[k].mean()),
                                    "fpr": float((pk[yk == 0] == 1).mean()) if nneg else None,
                                    "fnr": float((pk[yk == 1] == 0).mean()) if npos else None})
                    pv = test_correct(corr, g)
                    if pv is not None:
                        tests.append({"protocol": p, "model": m, "variable": var, "p": pv})
        q = bh([t["p"] for t in tests])
        for t, qq in zip(tests, q):
            t["q_bh"] = float(qq)
            t["significant_q10"] = bool(qq < 0.10)
        R = pd.DataFrame(res)
        diff = []
        for (p, var, lev), g in R.groupby(["protocol", "variable", "stratum"]):
            e = g.set_index("model").error_rate
            if {"cign3d", "videomae_b"} <= set(e.index):
                diff.append({"protocol": p, "variable": var, "stratum": lev, "n": int(g.n.iloc[0]),
                             "err_cign3d_minus_videomae": float(e["cign3d"] - e["videomae_b"])})
        out = {"label": "post hoc, exploratory (Family 4, BH q = 0.10); after unblinding", "strata": bounds,
               "per_stratum": res, "tests": tests, "cign3d_minus_videomae_error": diff,
               "n_clips": len(all_ids), "seconds": round(time.time() - st, 1)}
        (OUT / "subgroups.json").write_text(json.dumps(out, indent=1, default=float))
    except BaseException as e:
        ledger.append(ROOT / "ledger/ledger.jsonl", {"job_id": "post-subgroups", "kind": "post_subgroups",
                      "status": "failed", "start": t0, "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "error": f"{type(e).__name__}: {str(e)[:400]}"})
        raise
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": "post-subgroups", "kind": "post_subgroups", "status": "ok", "start": t0,
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "outputs": {f"results/post/subgroups/{f}": sha256_file(OUT / f) for f in ("clip_stats.csv", "strata.json",
                                                                                  "subgroups.json")},
        "result": {"n_tests": len(tests), "n_significant_q10": int(sum(t["significant_q10"] for t in tests))}})
    print(json.dumps({"n_clips": len(all_ids), "n_tests": len(tests),
                      "significant_q10": [(t["protocol"], t["model"], t["variable"], round(t["q_bh"], 4))
                                          for t in tests if t["significant_q10"]]}))


if __name__ == "__main__":
    main()
