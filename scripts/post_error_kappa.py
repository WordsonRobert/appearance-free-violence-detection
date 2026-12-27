"""Inter-rater agreement for the error-taxonomy sheets (A-004 Q12 a). Run once both raters have filled `category`.

python scripts/post_error_kappa.py

Reads results/post/error_taxonomy/{sheet_rater1.csv, sheet_rater2.csv, key.csv, codebook.md}; checks that both sheets
contain exactly the same items and only codes from the codebook; computes Cohen's kappa (unweighted) overall and per
protocol and per confusion cell, the rater-by-rater category table, and the category distribution per cell for items
where the raters agree. Writes results/post/error_taxonomy/kappa.json and a ledger entry (kind post_error_kappa).
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

D = ROOT / "results/post/error_taxonomy"


def codes():
    return re.findall(r"^\| ([A-Z]+) \|", (D / "codebook.md").read_text(), flags=re.M)


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(a, b)) if len(a) > 1 and len(set(a) | set(b)) > 1 else None


def main():
    r1 = pd.read_csv(D / "sheet_rater1.csv", dtype=str).set_index("item_id")
    r2 = pd.read_csv(D / "sheet_rater2.csv", dtype=str).set_index("item_id")
    key = pd.read_csv(D / "key.csv").set_index("item_id")
    if set(r1.index) != set(r2.index) or set(r1.index) != set(key.index):
        raise SystemExit("rater sheets and key do not contain the same items")
    valid = set(codes())
    for n, r in (("rater1", r1), ("rater2", r2)):
        bad = r.category.fillna("").str.strip()
        if (bad == "").any():
            raise SystemExit(f"{n}: {(bad == '').sum()} items without a category")
        if not set(bad) <= valid:
            raise SystemExit(f"{n}: codes not in the codebook: {sorted(set(bad) - valid)}")
    ids = sorted(key.index)
    a, b = r1.loc[ids, "category"].str.strip(), r2.loc[ids, "category"].str.strip()
    k = key.loc[ids]
    out = {"n_items": len(ids), "kappa_overall": kappa(list(a), list(b)),
           "percent_agreement": float((a.to_numpy() == b.to_numpy()).mean()),
           "kappa_by_protocol": {p: kappa(list(a[k.protocol == p]), list(b[k.protocol == p])) for p in sorted(set(k.protocol))},
           "kappa_by_cell": {c: kappa(list(a[k.cell == c]), list(b[k.cell == c])) for c in sorted(set(k.cell))},
           "rater_table": pd.crosstab(a.rename("rater1"), b.rename("rater2")).to_dict(),
           "agreed_category_by_cell": pd.crosstab(k.cell[a.to_numpy() == b.to_numpy()],
                                                  a[a.to_numpy() == b.to_numpy()]).to_dict()}
    (D / "kappa.json").write_text(json.dumps(out, indent=1))
    ledger.append(ROOT / "ledger/ledger.jsonl", {
        "job_id": "post-error-kappa", "kind": "post_error_kappa", "status": "ok",
        "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "outputs": {f"results/post/error_taxonomy/{f}": sha256_file(D / f)
                    for f in ("sheet_rater1.csv", "sheet_rater2.csv", "key.csv", "kappa.json")},
        "result": {"kappa_overall": out["kappa_overall"], "n_items": out["n_items"]}})
    print(json.dumps({k2: out[k2] for k2 in ("n_items", "kappa_overall", "percent_agreement")}))


if __name__ == "__main__":
    main()
