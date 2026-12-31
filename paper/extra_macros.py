"""Derived values from released files -> appended to explore_macros.tex.  python extra_macros.py <repo> <exploratory.json> <tex>"""
import json
import sys
from pathlib import Path

import pandas as pd

R, EX, OUT = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
lc = pd.DataFrame(json.loads((R / "results/post/learning_curves/lc.json").read_text())["rows"])
g = lambda f: lc[(lc.protocol == "lodo:scvd") & (lc.train_frac == f)].test_auroc.iloc[0]  # noqa: E731
gaps = {d: EX[f"gap_all_{d}"][0] for d in ("rwf2000", "rlvs", "hockey", "scvd")}
T = 32
med = {d: pd.read_csv(R / f"manifests/{d}_manifest.csv").duration_s.median() for d in ("rwf2000", "hockey")}
dt = {d: med[d] / (T - 1) for d in med}
dp, dn = EX["dur_median_pos_scvd"][0] / (T - 1), EX["dur_median_neg_scvd"][0] / (T - 1)
cv = json.loads((R / "results/post/interpretability/curves.json").read_text())
rows = [("xLcTenth", f"{g(0.1):.3f}", "learning curve, SCVD, 10%"), ("xLcHalf", f"{g(0.5):.3f}", "50%"),
        ("xLcFull", f"{g(1.0):.3f}", "100%"),
        ("xScvdSharePct", f"{100 * gaps['scvd'] / sum(gaps.values()):.0f}", "SCVD share of the summed gap"),
        ("xDtRwf", f"{dt['rwf2000']:.2f}", "median frame spacing, s"), ("xDtHockey", f"{dt['hockey']:.2f}", "s"),
        ("xJerkRatio", f"{(dt['rwf2000'] / dt['hockey']) ** 3:.0f}", "(dt_rwf/dt_hockey)^3"),
        ("xDtPosScvd", f"{dp:.2f}", "s"), ("xDtNegScvd", f"{dn:.2f}", "s"), ("xDtRatio", f"{dp / dn:.1f}", "ratio")]
OUT.write_text(OUT.read_text() + "".join(f"\\newcommand{{\\{a}}}{{{b}}}% {c}\n" for a, b, c in rows))
print(rows)
