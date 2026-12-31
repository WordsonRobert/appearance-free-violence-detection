"""Extra LaTeX macros for numbers the repository does not already expose as \\res... macros.

Every value is read from a generated file of release v1.0.1 (or the hash-chained ledger) and written
with its source next to it. Derived values (means, shares, counts) are computed here, by code.
Usage: python paper_macros.py <repo_root> <out.tex>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(sys.argv[1])
R = REPO / "results"
out = []
WORD = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
        "8": "eight", "9": "nine"}


def name(s):
    return "".join(WORD.get(ch, ch) for ch in s if ch.isalnum())


def put(n, v, src, fmt="{:.3f}"):
    txt = v if isinstance(v, str) else fmt.format(v)
    txt = "\\ensuremath{-}" + txt[1:] if txt.startswith("-") else txt
    out.append(f"\\newcommand{{\\pap{name(n)}}}{{{txt}}}% source: {src}")


# ---------------------------------------------------------------- LODO for CPU baselines and the VLM
cpu = pd.read_csv(R / "tables/T3_cpu_vlm_lodo.csv")
TG = [("Rwf", "lodo:rwf2000"), ("Rlvs", "lodo:rlvs"), ("Hockey", "lodo:hockey"), ("Scvd", "lodo:scvd")]
for m, nm in [("vlm", "Vlm"), ("stats_lgbm", "Lgbm"), ("stats_lr", "Lr")]:
    sub = cpu[cpu.model == m].set_index("protocol")
    for t, p in TG:
        put(nm + t, float(sub.loc[p, "auroc"]), f"results/tables/T3_cpu_vlm_lodo.csv model={m} protocol={p} auroc")
    put(nm + "Ptwo", float(np.mean([sub.loc[p, "auroc"] for _, p in TG])),
        f"results/tables/T3_cpu_vlm_lodo.csv model={m}: mean of the 4 LODO AUROCs (computed)")

# ---------------------------------------------------------------- protocol sizes
pr = pd.read_csv(R / "tables/T1_protocols.csv").set_index("protocol")
put("RwfTrain", int(pr.loc["rwf", "train"]), "results/tables/T1_protocols.csv rwf train", "{:d}")
put("RwfVal", int(pr.loc["rwf", "val"]), "results/tables/T1_protocols.csv rwf val", "{:d}")
put("RwfTest", int(pr.loc["rwf", "test"]), "results/tables/T1_protocols.csv rwf test", "{:d}")
for t, p in TG:
    put("Target" + t, int(pr.loc[p, "target"]), f"results/tables/T1_protocols.csv {p} target", "{:d}")
    put("Clean" + t, int(pr.loc[p, "target_g1_clean"]), f"results/tables/T1_protocols.csv {p} target_g1_clean", "{:d}")
    put("SrcTrain" + t, int(pr.loc[p, "source_train"]), f"results/tables/T1_protocols.csv {p} source_train", "{:d}")
    put("SrcVal" + t, int(pr.loc[p, "source_val"]), f"results/tables/T1_protocols.csv {p} source_val", "{:d}")
put("RlvsFolds", int(sum(1 for i in pr.index if i.startswith("rlvs:"))), "results/tables/T1_protocols.csv count rlvs:* rows", "{:d}")

# RWF official-split leakage (manifest; D-013 rule)
man = pd.read_csv(REPO / "manifests/rwf2000_manifest.csv")
leak = man[man.split == "excluded_leak"]
test_groups = set(man[man.split == "test"].group_id)
leak_test = man[(man.split == "test") & man.group_id.isin(set(leak.group_id))]
put("RwfExcludedLeak", len(leak), "manifests/rwf2000_manifest.csv split==excluded_leak (count)", "{:d}")
put("RwfTestLeakClips", len(leak_test), "manifests/rwf2000_manifest.csv test clips sharing a group with excluded_leak clips (count)", "{:d}")
assert set(leak.group_id) <= test_groups
rwf_groups = man.group_id.nunique()
put("RwfGroups", rwf_groups, "manifests/rwf2000_manifest.csv distinct group_id", "{:d}")

# ---------------------------------------------------------------- gates
g0 = json.load(open(R / "gates/g0.json"))
for d, nm in [("rwf2000", "Rwf"), ("rlvs", "Rlvs"), ("scvd", "Scvd")]:
    put("GzeroOne" + nm, g0["per_dataset_ge1"][d]["rate"], f"results/gates/g0.json per_dataset_ge1.{d}.rate")
put("GzeroTwoRwf", g0["rwf_violent_open_ge2"]["rate"], "results/gates/g0.json rwf_violent_open_ge2.rate")
g1 = json.load(open(R / "gates/g1.json"))
put("GonePost", g1["p_L3_minus_bestpixel_gt0"], "results/gates/g1.json p_L3_minus_bestpixel_gt0", "{:.4f}")
put("GoneLthreeMinusPix", g1["mean_L3_minus_bestpixel"], "results/gates/g1.json mean_L3_minus_bestpixel")
put("GoneLthreeMinusLzero", g1["mean_L3_minus_L0"], "results/gates/g1.json mean_L3_minus_L0")

# ---------------------------------------------------------------- erratum D-054 (original file)
orig = json.load(open(R / "unblinded/confirmatory.json"))
put("OrigHoneEst", orig["H1"]["bootstrap"]["estimate"], "results/unblinded/confirmatory.json H1.bootstrap.estimate")
put("OrigHoneLo", orig["H1"]["bootstrap"]["ci"][0], "results/unblinded/confirmatory.json H1.bootstrap.ci[0]")
put("OrigHoneHi", orig["H1"]["bootstrap"]["ci"][1], "results/unblinded/confirmatory.json H1.bootstrap.ci[1]")
put("OrigPtwoCign", orig["P2_primary"]["cign3d"]["mean"], "results/unblinded/confirmatory.json P2_primary.cign3d.mean")
cor = json.load(open(R / "unblinded/confirmatory_corrected.json"))
for t, p in TG:
    dl = cor["H1"]["delong"]["per_target"][p]
    put("DelongDiff" + t, dl["diff"], f"confirmatory_corrected.json H1.delong.per_target.{p}.diff")
put("HoneBound", cor["H1"]["bootstrap"]["one_sided_lower"], "confirmatory_corrected.json H1.bootstrap.one_sided_lower")
put("HtwoLo", cor["H2"]["bootstrap"]["ci"][0], "confirmatory_corrected.json H2.bootstrap.ci[0]")
put("HtwoEst", cor["H2"]["bootstrap"]["estimate"], "confirmatory_corrected.json H2.bootstrap.estimate")
put("HoneNboot", cor["H1"]["bootstrap"]["n_boot"], "confirmatory_corrected.json H1.bootstrap.n_boot", "{:,d}")
put("HoneNperm", cor["H1"]["permutation"]["n_perm"], "confirmatory_corrected.json H1.permutation.n_perm", "{:,d}")
put("CellsTotal", len(cor["cells"]), "confirmatory_corrected.json len(cells)", "{:d}")

# ---------------------------------------------------------------- scene-only probe (ledger, validation only, pre-freeze)
led = [json.loads(line) for line in open(REPO / "ledger/ledger.jsonl")]
sp = {e["config"]["protocol"]: e["result"]["val_auroc"] for e in led if e.get("kind") == "scene_probe_fit"}
rl = [v for k, v in sp.items() if k.startswith("rlvs:")]
put("SceneRwf", sp["rwf"], "ledger/ledger.jsonl kind=scene_probe_fit protocol=rwf result.val_auroc")
put("SceneRlvsMin", min(rl), "ledger/ledger.jsonl kind=scene_probe_fit protocol=rlvs:* min val_auroc")
put("SceneRlvsMax", max(rl), "ledger/ledger.jsonl kind=scene_probe_fit protocol=rlvs:* max val_auroc")
put("SceneRlvsN", len(rl), "ledger/ledger.jsonl kind=scene_probe_fit protocol=rlvs:* count", "{:d}")

# ---------------------------------------------------------------- subgroups / detector failure
cs = pd.read_csv(R / "post/subgroups/clip_stats.csv")
cs["ds"] = cs.clip_id.str.split(":").str[0]
for d, nm in [("rwf2000", "Rwf"), ("rlvs", "Rlvs"), ("hockey", "Hockey"), ("scvd", "Scvd")]:
    put("Detfail" + nm, cs[cs.ds == d].detfail.mean(), f"results/post/subgroups/clip_stats.csv mean(detfail) dataset={d}", "{:.2f}")
    put("DetfailN" + nm, int(cs[cs.ds == d].detfail.sum()), f"clip_stats.csv sum(detfail) dataset={d}", "{:d}")
sg = json.load(open(R / "post/subgroups/subgroups.json"))


def st(prot, model, var, s, key="auroc"):
    return [r for r in sg["per_stratum"] if r["protocol"] == prot and r["model"] == model
            and r["variable"] == var and r["stratum"] == s][0][key]


for m, nm in [("cign3d", "Cign"), ("videomae_b", "Vmae"), ("x3d_s", "Xthreed")]:
    put("ScvdOk" + nm, st("lodo:scvd", m, "detfail", "no"), f"subgroups.json lodo:scvd {m} detfail=no auroc")
    put("ScvdFail" + nm, st("lodo:scvd", m, "detfail", "yes"), f"subgroups.json lodo:scvd {m} detfail=yes auroc")
put("ScvdOkN", st("lodo:scvd", "cign3d", "detfail", "no", "n"), "subgroups.json lodo:scvd detfail=no n", "{:d}")

# ---------------------------------------------------------------- conformal
cf = pd.read_csv(R / "post/conformal/conformal_table.csv")
c5 = cf[(cf.alpha_name == "5_per_hour") & (cf.variant == "crc")]
for f, nm in [("cign3d", "Cign"), ("videomae_b", "Vmae")]:
    for t, p in TG:
        r = c5[(c5.family == f) & (c5.protocol == p)].iloc[0]
        put("Alarm" + nm + t, r.realised_alarms_per_hour, f"conformal_table.csv {f} {p} 5_per_hour crc realised_alarms_per_hour", "{:.1f}")
put("AlarmBreaks", int(c5.coverage_break.sum()), "conformal_table.csv 5_per_hour crc sum(coverage_break)", "{:d}")
put("AlarmCells", len(c5), "conformal_table.csv 5_per_hour crc rows", "{:d}")

# ---------------------------------------------------------------- calibration (CIGN-3D, raw ECE)
cal = pd.read_csv(R / "post/calibration/calibration_table.csv")
cc = cal[cal.family == "cign3d"].set_index("protocol")
put("EceCignRwf", cc.loc["rwf", "test_ece15_raw"], "calibration_table.csv cign3d rwf test_ece15_raw")
put("EceCignScvd", cc.loc["lodo:scvd", "test_ece15_raw"], "calibration_table.csv cign3d lodo:scvd test_ece15_raw")
put("EceCignHockey", cc.loc["lodo:hockey", "test_ece15_raw"], "calibration_table.csv cign3d lodo:hockey test_ece15_raw")

# ---------------------------------------------------------------- multiverse, variance decomposition, early detection
mv = json.load(open(R / "post/multiverse/multiverse.json"))
put("MvSpecs", len(mv["specs"]), "multiverse.json len(specs)", "{:d}")
put("MvPositive", sum(s["contrast_vs_comparator"] > 0 for s in mv["specs"]), "multiverse.json count(contrast>0)", "{:d}")
put("MvContrastMin", min(s["contrast_vs_comparator"] for s in mv["specs"]), "multiverse.json min contrast")
put("MvContrastMax", max(s["contrast_vs_comparator"] for s in mv["specs"]), "multiverse.json max contrast")
put("MvTargetShare", mv["variance_share"]["target"], "multiverse.json variance_share.target", "{:.2f}")
vd = json.load(open(R / "post/variance_decomposition/vd.json"))["sources"]
for k, nm in [("init", "Init"), ("dropout", "Dropout"), ("order", "Order"), ("split", "Split")]:
    put("Vd" + nm + "Sd", vd[k]["test_auroc_sd"], f"vd.json sources.{k}.test_auroc_sd")
put("VdLevels", vd["init"]["n_levels"], "vd.json sources.init.n_levels", "{:d}")
ed = json.load(open(R / "post/early_detection/summary.json"))
for m, nm in [("cign3d", "Cign"), ("videomae_b", "Vmae")]:
    put("Early" + nm, ed[f"{m}__trunc_0.25"]["P2_mean_lodo_auroc"], f"early_detection/summary.json {m}__trunc_0.25 P2_mean_lodo_auroc")

# ---------------------------------------------------------------- error taxonomy
kp = json.load(open(R / "post/error_taxonomy/kappa.json"))
put("Kappa", kp["kappa_overall"], "error_taxonomy/kappa.json kappa_overall")
put("KappaAgree", kp["percent_agreement"], "error_taxonomy/kappa.json percent_agreement")
put("KappaN", kp["n_items"], "error_taxonomy/kappa.json n_items", "{:d}")

# ---------------------------------------------------------------- interpretability CI (CIGN-3D attention, test)
it = json.load(open(R / "post/interpretability/summary.json"))
a = it["faithfulness"]["cign3d"]["test"]["attn_gat"]
put("AttnDelLo", a["del_auc_minus_random"]["ci95"][0], "interpretability/summary.json cign3d test attn_gat del_auc_minus_random ci95[0]")
put("AttnDelHi", a["del_auc_minus_random"]["ci95"][1], "interpretability/summary.json cign3d test attn_gat del_auc_minus_random ci95[1]")

# per-dataset perception statistics on the evaluation clips (medians over clips)
for d, nm in [("rwf2000", "Rwf"), ("rlvs", "Rlvs"), ("hockey", "Hockey"), ("scvd", "Scvd")]:
    sub = cs[cs.ds == d]
    put("FracPerson" + nm, sub.frac_frames_with_person.median(), f"clip_stats.csv median(frac_frames_with_person) dataset={d}", "{:.2f}")
    put("Persons" + nm, sub.persons_median.median(), f"clip_stats.csv median(persons_median) dataset={d}", "{:.1f}")
    put("Kpconf" + nm, sub.kpconf_mean.median(), f"clip_stats.csv median(kpconf_mean) dataset={d}", "{:.2f}")
put("DetfailScvdPct", 100 * cs[cs.ds == "scvd"].detfail.mean(), "clip_stats.csv 100*mean(detfail) dataset=scvd", "{:.0f}")
put("EceTsCignScvd", cc.loc["lodo:scvd", "test_ece15_ts"], "calibration_table.csv cign3d lodo:scvd test_ece15_ts")
g1x = pd.read_csv(REPO / "manifests/g1_clean_exclusions.csv").target.value_counts()
for d, nm in [("rlvs", "Rlvs"), ("hockey", "Hockey"), ("scvd", "Scvd")]:
    put("GoneX" + nm, int(g1x[d]), f"manifests/g1_clean_exclusions.csv count target={d}", "{:d}")
mk = json.load(open(R / "sealed/merkle.json"))
put("MerkleLeaves", mk["n_leaves"], "results/sealed/merkle.json n_leaves", "{:d}")
put("LedgerEntries", len(led), "ledger/ledger.jsonl line count", "{:,d}")

open(sys.argv[2], "w").write("% generated by scripts/paper_macros.py from release v1.0.1 files; do not edit\n" + "\n".join(out) + "\n")
print(len(out), "macros")
