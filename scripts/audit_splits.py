"""Split audit (2026-12-24, before unblinding; reads no test labels). By code, with evidence files in results/audit/.

dump    --out F.json  : per protocol, the clip-ID sets train/val/eval/test as computed by vio.data.protocols under the
                        CURRENT environment (records scikit-learn/numpy versions). Test sets via protocol_test (no labels).
compare A.json B.json --out F.json : per protocol and set: sizes, sha256 of the sorted ID list, |A-B|, |B-A|.
ledger  --split NAME=F.json ... --out F.json : for every ledger entry, which split it used, fingerprinted by the
                        validation clip-ID set of its stored val_preds (the val set determines the partition: train =
                        source pool minus val), cross-checked with result.n_train / n_val.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PROTOCOLS = (["rwf"] + [f"rlvs:r{r}f{f}" for r in (0, 1) for f in range(5)]
             + [f"lodo:{d}" for d in ("rwf2000", "rlvs", "hockey", "scvd")]
             + [f"ilodo:{t}:{s}" for t in ("rwf2000", "rlvs", "hockey", "scvd")
                for s in ("rwf2000", "rlvs", "hockey", "scvd") if s != t])


def h(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def dump(a):
    import numpy
    import sklearn

    from vio.data.protocols import protocol_eval, protocol_split, protocol_test
    out = {"sklearn": sklearn.__version__, "numpy": numpy.__version__, "protocols": {}}
    for p in PROTOCOLS:
        _, tr, va = protocol_split(p)
        sets = {"train": tr, "val": va, "eval": protocol_eval(p)}
        if not p.startswith("ilodo:"):
            sets["test"] = protocol_test(p)
        out["protocols"][p] = {k: {"n": len(v), "sha256": h(v), "ids": sorted(v)} for k, v in sets.items()}
    Path(a.out).write_text(json.dumps(out))
    print(json.dumps({"sklearn": out["sklearn"], "protocols": len(out["protocols"])}))


def compare(a):
    A, B = (json.loads(Path(f).read_text()) for f in (a.a, a.b))
    rows, summary = {}, {}
    for p in PROTOCOLS:
        rows[p] = {}
        for k in A["protocols"][p]:
            x, y = set(A["protocols"][p][k]["ids"]), set(B["protocols"][p][k]["ids"])
            rows[p][k] = {"n_a": len(x), "n_b": len(y), "sha256_a": A["protocols"][p][k]["sha256"],
                          "sha256_b": B["protocols"][p][k]["sha256"], "a_minus_b": len(x - y), "b_minus_a": len(y - x),
                          "identical": x == y}
            summary.setdefault(k, {"identical": 0, "different": 0})["identical" if x == y else "different"] += 1
    res = {"a": {"file": a.a, "sklearn": A["sklearn"]}, "b": {"file": a.b, "sklearn": B["sklearn"]},
           "summary_by_set": summary, "per_protocol": rows}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(summary))
    for p in PROTOCOLS:
        print(p.ljust(22), "  ".join(f"{k}:{'=' if v['identical'] else 'DIFF(' + str(v['a_minus_b']) + ')'}"
                                     for k, v in rows[p].items()))


def ledger_audit(a):
    import pandas as pd

    from vio.integrity.ledger import read_entries
    from vio.integrity.rundirs import find_run_dir
    splits = {}
    for s in a.split:
        name, f = s.split("=", 1)
        splits[name] = json.loads(Path(f).read_text())["protocols"]
    E = read_entries(ROOT / "ledger/ledger.jsonl")
    out, counts = [], {}
    for i, e in enumerate(E):
        c = e.get("config") or {}
        kind, st, jid = e.get("kind"), e.get("status"), e.get("job_id")
        rec = {"i": i, "job_id": jid, "kind": kind, "status": st}
        proto = c.get("protocol", "rwf") if isinstance(c, dict) else None
        if "val_preds.parquet" not in (e.get("outputs") or {}):
            rec["split"] = "n/a (no val_preds output: " + ("not ok" if st != "ok" else "non-training entry") + ")"
        else:
            rec["protocol"] = proto
            try:
                run = find_run_dir(ROOT, jid)
                vp = pd.read_parquet(run / "val_preds.parquet", columns=["clip_id"])
                vh = h(set(vp.clip_id))
                rec["val_sha256"] = vh
                if c.get("limit"):
                    rec["split"] = "pilot (--limit subset)"
                elif proto not in splits[next(iter(splits))]:
                    rec["split"] = f"unknown protocol {proto}"
                else:
                    m = [n for n, S in splits.items() if S[proto]["val"]["sha256"] == vh]
                    rec["split"] = "+".join(m) if m else "NONE (matches no audited split)"
                    r = e.get("result") or {}
                    if m and "n_train" in r:
                        rec["n_train_matches"] = all(r["n_train"] == splits[n][proto]["train"]["n"] for n in m)
            except Exception as ex:  # noqa: BLE001
                rec["split"] = f"ERROR {type(ex).__name__}: {str(ex)[:120]}"
        out.append(rec)
        key = rec["split"] if not rec["split"].startswith("n/a") else "n/a"
        counts[key] = counts.get(key, 0) + 1
    off = [r for r in out if "protocol" in r and r["split"] not in ("laptop", "laptop+colab")
           and not r["split"].startswith("pilot")]
    Path(a.out).write_text(json.dumps({"n_entries": len(E), "counts": counts, "not_on_laptop_split": off,
                                       "entries": out}, indent=1))
    print(json.dumps({"n_entries": len(E), "counts": counts}, indent=1))
    for r in off:
        print(r["i"], r["job_id"], r["kind"], r["protocol"], r["split"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--out", required=True)
    p = sub.add_parser("ledger")
    p.add_argument("--split", action="append", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"dump": dump, "compare": compare, "ledger": ledger_audit}[a.cmd](a)
