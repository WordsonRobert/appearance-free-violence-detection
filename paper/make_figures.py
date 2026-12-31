"""Supplementary figures generated from the public repository's result files only.

Every plotted value is read from a generated file of the release; nothing is typed by hand.
Usage: python make_figures.py <repo_root> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
R = REPO / "results"

MM = 1 / 25.4
COL_W, TXT_W = 76 * MM, 160 * MM          # sn-jnl [iicol]: column 76 mm, text 160 mm
BLUE, ORANGE, AQUA = "#1d5fbf", "#e8681f", "#0f9f86"   # validated (all pairs, light)
GRAY, INK, INK2, GRID = "#8a8a8a", "#1f2328", "#5b616b", "#e6e8eb"
BLUE_L = "#8fb3e8"

mpl.rcParams.update({
    "font.family": "Fira Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.dpi": 600, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.titlepad": 4,
})

T2 = pd.read_csv(R / "tables/T2.csv").set_index("model")
T3 = pd.read_csv(R / "tables/T3.csv").set_index("model")
T4 = pd.read_csv(R / "tables/T4.csv")
T5 = pd.read_csv(R / "tables/T5.csv")
CPU = pd.read_csv(R / "tables/T3_cpu_vlm_lodo.csv")

NAME = {"cign3d": "CIGN-3D", "pg-L1": "Ladder L1", "pg-L2": "Ladder L2", "pg-L3": "Ladder L3",
        "pg-L4": "Ladder L4", "pg-L5": "Ladder L5", "pg-L7": "Ladder L7", "pg-L8": "Ladder L8",
        "cign2d": "CIGN-2D", "deepsets": "Node DeepSets", "l0-fixed": "L0", "videomae_b": "VideoMAE-B",
        "x3d_s": "X3D-S", "mnv2_bilstm": "MobileNetV2-BiLSTM", "stgcnpp": "ST-GCN++",
        "stats_lgbm": "LightGBM, interaction stats", "stats_lr": "LR, interaction stats",
        "vlm": "Qwen2.5-VL-7B zero-shot (ref.)"}
FAMILY = {k: "geo" for k in ["cign3d", "pg-L1", "pg-L2", "pg-L3", "pg-L4", "pg-L5", "pg-L7", "pg-L8",
                              "cign2d", "deepsets", "l0-fixed"]}
FAMILY.update({"videomae_b": "pix", "x3d_s": "pix", "mnv2_bilstm": "pix", "stgcnpp": "skel",
               "stats_lgbm": "cpu", "stats_lr": "cpu", "vlm": "vlm"})
FCOL = {"geo": BLUE, "pix": ORANGE, "skel": AQUA, "cpu": GRAY, "vlm": GRAY}
FMARK = {"geo": "o", "pix": "s", "skel": "D", "cpu": "^", "vlm": "*"}
TARGETS = ["RWF", "RLVS", "Hockey", "SCVD"]
PROTO = {"RWF": "lodo:rwf2000", "RLVS": "lodo:rlvs", "Hockey": "lodo:hockey", "SCVD": "lodo:scvd"}


def light_axes(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ Supplement: conformal false-alarm control
conf = pd.read_csv(R / "post/conformal/conformal_table.csv")
FAM = [("cign3d", "CIGN-3D", BLUE, "o", False), ("mnv2_bilstm", "MNv2-BiLSTM", ORANGE, "^", True),
       ("x3d_s", "X3D-S", ORANGE, "s", True), ("videomae_b", "VideoMAE-B", ORANGE, "s", False)]
fig, axs = plt.subplots(2, 4, figsize=(TXT_W, 82 * MM), sharex=True)
for j, t in enumerate(TARGETS):
    for row, (alpha, tgt) in enumerate([("1_per_hour", 1), ("5_per_hour", 5)]):
        ax = axs[row, j]
        for k, (f, nm, c, mk, hollow) in enumerate(FAM):
            for v, dx, ls in [("crc", -0.12, "o"), ("rcps", 0.12, "o")]:
                r = conf[(conf.family == f) & (conf.protocol == PROTO[t]) & (conf.alpha_name == alpha) & (conf.variant == v)]
                if r.empty or not bool(r.attainable.iloc[0]):
                    ax.text(k + dx, 0.35, "n/a", ha="center", va="bottom", fontsize=4.8, color=INK2, rotation=90)
                    continue
                val = max(float(r.realised_alarms_per_hour.iloc[0]), 0.3)
                ax.plot(k + dx, val, mk, color=c, mfc="white" if v == "rcps" else c, mec=c, mew=0.8, ms=3.2)
        ax.axhspan(tgt, 400, color="#fdebdc", lw=0, zorder=0)
        ax.axhline(tgt, color=INK, lw=0.7, ls=(0, (3, 2)))
        ax.set_yscale("log")
        ax.set_ylim(0.25, 400)
        ax.set_yticks([0.3, 1, 5, 20, 100])
        ax.set_yticklabels(["0", "1", "5", "20", "100"])
        ax.set_xticks(range(len(FAM)))
        ax.set_xticklabels([f[1] for f in FAM], rotation=45, ha="right", rotation_mode="anchor", fontsize=5.6)
        light_axes(ax, "y")
        if row == 0:
            ax.set_title({"RWF": "RWF-2000"}.get(t, t), loc="center")
        if j == 0:
            ax.set_ylabel(f"alarms per hour\n(target {tgt}/h)")
fig.text(0.5, -0.02, "filled: marginal conformal risk control; open: high-probability (RCPS) variant; "
         "n/a: calibration bank too small; shaded: above the target", ha="center", fontsize=5.8, color=INK2)
fig.tight_layout(w_pad=0.6, h_pad=0.4)
save(fig, "figS_conformal")
print("conformal ok")

# ================================================================== Supplementary figures
POST = R / "post"
LODO = ["lodo:rwf2000", "lodo:rlvs", "lodo:hockey", "lodo:scvd"]
TN = {"rwf": "RWF-2000 test", "lodo:rwf2000": "RWF-2000", "lodo:rlvs": "RLVS", "lodo:hockey": "Hockey",
      "lodo:scvd": "SCVD"}
MCOL = {"cign3d": BLUE, "pg-L3": "#5a8fd9", "pg-L4": "#9cbcec", "videomae_b": ORANGE, "x3d_s": "#f2a26e",
        "mnv2_bilstm": "#b44a0c"}


def spec_rows(folder, pattern):
    out = []
    for f in sorted((POST / folder).glob(pattern)):
        j = json.loads(f.read_text())
        s = j["spec"]
        k, v = ("none", 0.0) if s == "none" else (s.split(":")[0], float(s.split(":")[1]))
        res = j["results"]
        if "model" in j:
            res = {j["model"]: res}
        for fam, r in res.items():
            out.append({"fam": fam, "kind": k, "level": v, "rwf": r["rwf"]["auroc"], "P2": r["P2_mean_lodo_auroc"]})
    return pd.DataFrame(out)


# S: multiverse
d = json.loads((POST / "multiverse/multiverse.json").read_text())
sp_ = sorted(d["specs"], key=lambda r: r["contrast_vs_comparator"])
fig, ax = plt.subplots(figsize=(TXT_W * 0.8, 50 * MM))
x = np.arange(len(sp_))
for i, r in enumerate(sp_):
    ax.plot([i, i], r["ci"], color=BLUE, lw=1.1)
    ax.plot(i, r["contrast_vs_comparator"], "o", color=BLUE, ms=4, mec="white", mew=0.6)
ax.axhline(0, color=INK, lw=0.7)
EDGE = {"complete": "all pairs", "knn3": "3 nearest", "radius": "radius"}
ax.set_xticks(x, [f"conf. {r['tau']:.2f}\n{EDGE.get(r['edge'], r['edge'])}" for r in sp_], fontsize=5.6)
ax.set_ylabel("CIGN-3D minus VideoMAE-B\n(transfer AUROC, 95% CI)")
light_axes(ax, "y")
save(fig, "figS_multiverse")

# S: keypoint and detection perturbations
nz = spec_rows("noise_curves", "spec_*.json")
fig, axs = plt.subplots(1, 3, figsize=(TXT_W, 50 * MM), sharey=True)
TT = {"jitter": "Keypoint jitter (probability)", "dropout": "Joints moved to corner (probability)",
      "conf": "Detector-confidence filter"}
for ax, kind in zip(axs, ("jitter", "dropout", "conf")):
    for fam in ["cign3d", "pg-L3", "pg-L4"]:
        g = nz[nz.fam == fam]
        sub = pd.concat([g[g.kind == "none"], g[g.kind == kind]]).sort_values("level")
        ax.plot(sub.level, sub.rwf, "o-", color=MCOL[fam], ms=2.8, lw=1.1, label=f"{NAME[fam]}, RWF-2000 test")
        ax.plot(sub.level, sub.P2, "o--", color=MCOL[fam], ms=2.8, lw=0.9, mfc="white", label=f"{NAME[fam]}, transfer")
    ax.set_title(TT[kind])
    ax.set_xlabel("level (0 = unperturbed)")
    light_axes(ax, "y")
axs[0].set_ylabel("AUROC")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=5.8)
fig.tight_layout()
save(fig, "figS_noise")

# S: early detection
ed = spec_rows("early_detection", "*__*.json")
full = spec_rows("corruptions", "*__none.json")
full = pd.concat([full, nz[(nz.fam == "cign3d") & (nz.kind == "none")]])
full["level"] = 1.0
df = pd.concat([ed, full])
fig, axs = plt.subplots(1, 2, figsize=(TXT_W * 0.8, 48 * MM), sharey=True)
for fam in ["cign3d", "mnv2_bilstm", "x3d_s", "videomae_b"]:
    g = df[df.fam == fam].sort_values("level")
    for ax, col in zip(axs, ("rwf", "P2")):
        ax.plot(g.level, g[col], "o-", color=MCOL[fam], ms=3, lw=1.1, label=NAME[fam])
axs[0].set_title("RWF-2000 test")
axs[1].set_title("Transfer AUROC")
for ax in axs:
    ax.set_xlabel("fraction of the clip observed")
    ax.set_xticks([0.25, 0.5, 0.75, 1.0])
    light_axes(ax, "y")
axs[0].set_ylabel("AUROC")
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=5.8)
fig.tight_layout()
save(fig, "figS_early")

# S: calibration
rel = json.loads((POST / "calibration/calibration.json").read_text())["reliability"]
protos = ["rwf"] + LODO
fig, axs = plt.subplots(1, 5, figsize=(TXT_W, 40 * MM), sharey=True)
for ax, p in zip(axs, protos):
    ax.plot([0, 1], [0, 1], color=GRAY, lw=0.6, ls=(0, (2, 2)))
    for m in ["cign3d", "videomae_b", "x3d_s", "mnv2_bilstm"]:
        r = rel.get(f"{m}|{p}")
        if r:
            ax.plot([b["mean_pred"] for b in r["raw"]], [b["frac_pos"] for b in r["raw"]], "o-", ms=2, lw=0.9,
                    color=MCOL[m], label=NAME[m])
    ax.set_title(TN[p] if p == "rwf" else f"held out: {TN[p]}", fontsize=6.5)
    ax.set_xlabel("predicted probability")
    ax.set_aspect("equal")
    light_axes(ax, "both")
axs[0].set_ylabel("observed share violent")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=5.8)
fig.tight_layout()
save(fig, "figS_calibration")

# S: deletion and insertion curves
cv = json.loads((POST / "interpretability/curves.json").read_text())
MN = {"attn_gat": "graph attention", "attn_pool": "pooling attention", "saliency": "saliency",
      "ig": "integrated gradients", "gnnexp": "GNNExplainer", "pgexp": "PGExplainer"}
MC = {"attn_gat": BLUE, "attn_pool": BLUE_L, "saliency": AQUA, "ig": "#6c4ab6", "gnnexp": ORANGE, "pgexp": "#b44a0c"}
fig, axs = plt.subplots(1, 2, figsize=(TXT_W * 0.8, 48 * MM), sharey=True)
for k in [k for k in cv if k.startswith("cign3d|test|")]:
    meth = k.split("|")[-1]
    for ax, curve in zip(axs, ("deletion", "insertion")):
        if curve not in cv[k]:
            continue
        if meth.startswith("random"):
            ax.plot(cv[k]["fracs"], cv[k][curve], color=GRAY, lw=0.7, ls=(0, (2, 1.5)),
                    label="random ranking" if meth == "random0" else None)
        else:
            ax.plot(cv[k]["fracs"], cv[k][curve], color=MC[meth], lw=1.0, label=MN[meth])
axs[0].set_title("Deletion (lower = more faithful)")
axs[1].set_title("Insertion (higher = more faithful)")
for ax in axs:
    ax.set_xlabel("fraction of person-frame nodes")
    light_axes(ax, "y")
axs[0].set_ylabel("score of the true class")
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=5.8)
fig.tight_layout()
save(fig, "figS_deletion")

# S: variance decomposition and learning curves
v = json.loads((POST / "variance_decomposition/vd.json").read_text())
lc = pd.DataFrame(json.loads((POST / "learning_curves/lc.json").read_text())["rows"])
SRC = {"init": "initial-\nisation", "dropout": "dropout\nRNG", "order": "data\norder", "split": "validation\nsplit"}
fig, axs = plt.subplots(1, 2, figsize=(TXT_W, 50 * MM), gridspec_kw={"width_ratios": [1, 1.3]})
for i, s_ in enumerate(["init", "dropout", "order", "split"]):
    lv = [r["test_auroc"] for r in v["sources"][s_]["levels"]]
    axs[0].plot(np.full(len(lv), i) + np.linspace(-0.12, 0.12, len(lv)), lv, "o", color=BLUE, ms=2.6, alpha=0.85)
axs[0].set_xticks(range(4), [SRC[s] for s in ["init", "dropout", "order", "split"]], fontsize=6)
axs[0].set_ylabel("RWF-2000 test AUROC (one model)")
axs[0].set_title("a  One source of randomness varied at a time")
light_axes(axs[0], "y")
LCOL = {"rwf": INK, "lodo:rwf2000": BLUE, "lodo:rlvs": AQUA, "lodo:hockey": GRAY, "lodo:scvd": ORANGE}
for p, g in lc.groupby("protocol"):
    g = g.sort_values("train_frac")
    lo = np.array([c[0] for c in g.ci95])
    hi = np.array([c[1] for c in g.ci95])
    axs[1].fill_between(g.train_frac, lo, hi, color=LCOL.get(p, INK), alpha=0.12, lw=0)
    axs[1].plot(g.train_frac, g.test_auroc, "o-", color=LCOL.get(p, INK), ms=2.6, lw=1.0,
                label=TN.get(p, p) if p == "rwf" else f"held out: {TN[p]}")
axs[1].set_xscale("log")
axs[1].set_xlabel("fraction of training clips")
axs[1].set_ylabel("test AUROC")
axs[1].set_title("b  CIGN-3D learning curves")
axs[1].legend(frameon=False, fontsize=5.6, loc="center left", bbox_to_anchor=(1.0, 0.5))
light_axes(axs[1], "y")
fig.tight_layout()
save(fig, "figS_variance_lc")
print("supplement figures ok")
