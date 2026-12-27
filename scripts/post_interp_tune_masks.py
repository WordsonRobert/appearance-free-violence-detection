"""Explainer mask-penalty sweep on the synthetic planted-signal task only (D-053); never on real data."""
import importlib.util
import sys
import json
sys.argv=["x"]
spec=importlib.util.spec_from_file_location("pi",str(__import__("pathlib").Path(__file__).resolve().parent / "post_interpretability.py"))
pi=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi)
pi.patch_gat_capture()

for sc, ec in [(0.005,0.1),(0.05,0.1),(0.2,0.1),(0.5,0.1),(0.2,0.0),(1.0,0.1)]:
    pi.SIZE_COEF, pi.ENT_COEF = sc, ec
    r=pi.planted_check("cuda")
    print(json.dumps({"size":sc,"ent":ec, **{m:(round(v["recovery_auroc_mean"],3), round(v["precision_at_k_mean"],3)) for m,v in r["methods"].items() if m in ("gnnexp","pgexp","random")}}), flush=True)
