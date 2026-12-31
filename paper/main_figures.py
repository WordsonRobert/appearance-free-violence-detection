"""Figures 2-4 of the manuscript, drawn from the public repository's result files only.

python main_figures.py <repository root> <output folder> <exploratory.json>
Every plotted value is read from a generated file; nothing is typed by hand.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
EX = json.loads(Path(sys.argv[3]).read_text())  # data/exploratory.json
R = REPO / "results"
MM = 1 / 25.4
COL_W, TXT_W = 76 * MM, 160 * MM

BLUE, BLUE_L, ORANGE, AQUA = "#1d5fbf", "#7fa3db", "#e8681f", "#0f9f86"
GRAY, INK, INK2, GRID = "#8a8a8a", "#1f2328", "#5b616b", "#e6e8eb"
ORANGE_TXT = "#a6470f"   # darker shade of ORANGE for text (4.5:1 on white)

plt.rcParams.update({"font.family": "Fira Sans", "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK, "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "font.size": 8})
FS_S = 7

T2 = pd.read_csv(R / "tables/T2.csv").set_index("model")
T3 = pd.read_csv(R / "tables/T3.csv").set_index("model")
T4 = pd.read_csv(R / "tables/T4.csv")
T5 = pd.read_csv(R / "tables/T5.csv")
CPU = pd.read_csv(R / "tables/T3_cpu_vlm_lodo.csv")
NAME = {"cign3d": "CIGN-3D", "pg-L1": "Ladder L1", "pg-L2": "Ladder L2", "pg-L3": "Ladder L3",
        "pg-L4": "Ladder L4", "pg-L5": "Ladder L5", "pg-L7": "Ladder L7", "pg-L8": "Ladder L8",
        "cign2d": "CIGN-2D", "deepsets": "Node DeepSets", "l0-fixed": "L0", "videomae_b": "VideoMAE-B",
        "x3d_s": "X3D-S", "mnv2_bilstm": "MobileNetV2-BiLSTM", "stgcnpp": "ST-GCN++",
        "stats_lgbm": "LightGBM, interaction stats", "stats_lr": "Logistic reg., interaction stats",
        "vlm": "Qwen2.5-VL-7B, zero-shot"}
FAMILY = {k: "geo" for k in ["cign3d", "pg-L1", "pg-L2", "pg-L3", "pg-L4", "pg-L5", "pg-L7", "pg-L8",
                              "cign2d", "deepsets", "l0-fixed"]}
FAMILY.update({"videomae_b": "pix", "x3d_s": "pix", "mnv2_bilstm": "pix", "stgcnpp": "skel",
               "stats_lgbm": "cpu", "stats_lr": "cpu", "vlm": "vlm"})
FCOL = {"geo": BLUE, "pix": ORANGE, "skel": AQUA, "cpu": GRAY, "vlm": GRAY}
FMARK = {"geo": "o", "pix": "s", "skel": "D", "cpu": "^", "vlm": "*"}
TARGETS = ["RWF", "RLVS", "Hockey", "SCVD"]
TLAB = {"RWF": "RWF-2000", "RLVS": "RLVS", "Hockey": "Hockey", "SCVD": "SCVD"}
PROTO = {"RWF": "lodo:rwf2000", "RLVS": "lodo:rlvs", "Hockey": "lodo:hockey", "SCVD": "lodo:scvd"}
# model glyphs shared by every panel that shows these three models
MG = {"cign3d": dict(marker="o", color=BLUE, mfc=BLUE), "x3d_s": dict(marker="s", color=ORANGE, mfc="white"),
      "videomae_b": dict(marker="s", color=ORANGE, mfc=ORANGE), "vlm": dict(marker="*", color=GRAY, mfc="white")}


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def letter(ax, s, dx=-0.02, dy=1.05, fig=None):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)


# ================================================================== Fig. 2: transfer
rows = []
for m in T3.index:
    rows.append(dict(model=m, p2=T3.loc[m, "P2"], lo=T3.loc[m, "P2_lo"], hi=T3.loc[m, "P2_hi"],
                     **{t: T3.loc[m, t] for t in TARGETS}))
for m in ["stats_lgbm", "stats_lr", "vlm"]:
    sub = CPU[CPU.model == m].set_index("protocol")
    pt = {t: float(sub.loc[PROTO[t], "auroc"]) for t in TARGETS}
    rows.append(dict(model=m, p2=float(np.mean(list(pt.values()))), lo=np.nan, hi=np.nan, **pt))  # plain mean
P2 = pd.DataFrame(rows).set_index("model")
# glyph = input, fill = pretraining of the classifier
STY = {"geo": dict(marker="o", color=BLUE, mfc=BLUE, ms=4.2), "img": dict(marker="s", color=ORANGE, mfc="white", ms=4.4),
       "vid": dict(marker="s", color=ORANGE, mfc=ORANGE, ms=4.4), "vlm": dict(marker="*", color=GRAY, mfc="white", ms=7)}
KIND = {m: "geo" for m in P2.index} | {"mnv2_bilstm": "img", "x3d_s": "vid", "videomae_b": "vid", "vlm": "vlm"}
SHORT = {"stats_lgbm": "LightGBM, statistics", "stats_lr": "Logistic reg., statistics", "vlm": "Qwen2.5-VL-7B",
         "mnv2_bilstm": "MobileNetV2-BiLSTM"}
nm = lambda m: SHORT.get(m, NAME[m])  # noqa: E731


def pt_(ax, x, y, m, **k):
    g = {**STY[KIND[m]], **({"marker": "D", "ms": 3.8} if m == "x3d_s" else {}), **k}
    ax.plot(x, y, g["marker"], color=g["color"], mfc=g["mfc"], mec=g["color"], mew=0.9, ms=g["ms"], ls="", zorder=3)


fig2 = plt.figure(figsize=(TXT_W - 0.15, 55 * MM), layout="constrained")
fig2.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.05)
gs = fig2.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.1])
axA = fig2.add_subplot(gs[0])
order = [m for m in P2.sort_values("p2").index if not m.startswith("pg-")]  # ladder rungs: Fig. 3
for yi, m in enumerate(order):
    if m == "cign3d":
        axA.axhspan(yi - 0.46, yi + 0.46, color="#e8f0fb", zorder=0, lw=0)
    if not np.isnan(P2.loc[m, "lo"]):
        axA.plot([P2.loc[m, "lo"], P2.loc[m, "hi"]], [yi, yi], color=STY[KIND[m]]["color"], lw=1.2,
                 solid_capstyle="round", zorder=2)
    pt_(axA, P2.loc[m, "p2"], yi, m)
axA.set_yticks(range(len(order)), [nm(m) for m in order])
for lab, m in zip(axA.get_yticklabels(), order):
    if m == "cign3d":
        lab.set_fontweight("bold")
axA.set_xlabel("Transfer AUROC")
axA.set_xlim(0.6, 1.0)
axA.set_ylim(-0.7, len(order) - 0.3)
axA.tick_params(axis="y", length=0)
grid(axA)
handles = [Line2D([], [], ls="", marker=STY[k]["marker"], color=STY[k]["color"], mfc=STY[k]["mfc"], ms=STY[k]["ms"],
                  label=t) for k, t in (("geo", "geometry, no video pretraining"), ("img", "pixels, image pretraining"),
                                        ("vid", "pixels, video pretraining"), ("vlm", "zero-shot VLM"))]
fig2.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, handletextpad=0.2,
            columnspacing=1.4, handlelength=1.0)
letter(axA, "a", dx=-0.62)

axB = fig2.add_subplot(gs[1])
ORDER_B = sorted(TARGETS, key=lambda t: -(P2.loc["cign3d", t] - P2.loc["videomae_b", t]))
OFF = {"cign3d": -0.24, "mnv2_bilstm": -0.08, "x3d_s": 0.08, "videomae_b": 0.24}
for m, dx in OFF.items():
    pt_(axB, np.arange(4) + dx, [P2.loc[m, t] for t in ORDER_B], m)
for i in range(3):
    axB.axvline(i + 0.5, color=GRID, lw=0.7, zorder=0)
axB.set_xticks(range(4), [TLAB[t] for t in ORDER_B], fontsize=6.0)
axB.tick_params(axis="x", length=0)
axB.set_ylabel("Held-out AUROC")
axB.set_ylim(0.62, 1.0)
axB.set_xlim(-0.5, 3.5)
grid(axB, "y")
axB.text(-0.42, 0.63, "left to right: CIGN-3D,\nMobileNetV2-BiLSTM,\nX3D-S, VideoMAE-B", fontsize=6.3, color=INK2, va="bottom",
         bbox=dict(fc="white", ec="none", pad=0.6), zorder=1.5)
letter(axB, "b", dx=-0.17)

axC = fig2.add_subplot(gs[2])
oth = P2[["RWF", "RLVS", "Hockey"]].mean(axis=1)
axC.plot([0.5, 1], [0.5, 1], color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
for m in P2.index:
    pt_(axC, oth[m], P2.loc[m, "SCVD"], m)
for m, dx, dy, ha, t in (("cign3d", 0.012, 0.022, "left", None), ("mnv2_bilstm", 0.013, -0.016, "left", "MobileNetV2-\nBiLSTM"),
                         ("x3d_s", -0.014, 0.0, "right", None), ("videomae_b", -0.012, 0.008, "right", None),
                         ("stgcnpp", 0.012, 0.0, "left", None), ("l0-fixed", 0.012, 0.0, "left", None),
                         ("vlm", 0.024, -0.05, "right", None)):
    axC.text(oth[m] + dx, P2.loc[m, "SCVD"] + dy, t or nm(m), fontsize=6.3, ha=ha, va="center", color=INK2,
             linespacing=0.95, bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.8), zorder=1.5)
axC.set_xlabel("Mean AUROC on the other three datasets")
axC.set_ylabel("AUROC on SCVD")
axC.set_xlim(0.63, 1.0)
axC.set_ylim(0.5, 1.0)
grid(axC, "both")
letter(axC, "c", dx=-0.15)
save(fig2, "fig2_transfer")

# ================================================================== Fig. 3: ladder
rungs = ["l0-fixed", "pg-L1", "pg-L2", "pg-L3", "pg-L4", "pg-L5", "pg-L7", "pg-L8", "cign3d"]
rlab = ["L0", "L1", "L2", "L3", "L4", "L5", "L7", "L8", "CIGN-3D"]
fig3, ax = plt.subplots(figsize=(COL_W, 50 * MM), layout="constrained")
x = np.arange(len(rungs))
rwf, p2 = T2.loc[rungs], T3.loc[rungs]
ax.axhline(T2.loc["videomae_b", "auroc"], color=ORANGE, lw=0.9, ls=(0, (1, 1.5)), zorder=1)
ax.axhline(T3.loc["videomae_b", "P2"], color=ORANGE, lw=0.9, ls=(0, (3, 2)), zorder=1)
ax.fill_between(x, rwf.ci_lo, rwf.ci_hi, color=BLUE_L, alpha=0.22, lw=0)
ax.plot(x, rwf.auroc, "-o", color=BLUE_L, ms=3.6, lw=1.3, mfc="white", mew=1.0, label="RWF-2000 test (in-domain)")
ax.fill_between(x, p2.P2_lo, p2.P2_hi, color=BLUE, alpha=0.14, lw=0)
ax.plot(x, p2.P2, "-o", color=BLUE, ms=3.8, lw=1.6, label="Transfer AUROC")
# label only the steps whose bootstrap 95% CI excludes zero (the others are read off the curve; values in Table S3)
for i, r in T4.iterrows():
    if (r.lo > 0) or (r.hi < 0):
        ymin = min(p2.P2.iloc[i], p2.P2.iloc[i + 1])
        s = f"{r.est:+.3f}".replace("-", "\u2212")
        ax.text(i + 0.5, ymin - 0.03, s, ha="center", va="top", fontsize=FS_S, color=INK, fontweight="semibold")
ax.set_xticks(x, rlab, rotation=40, ha="right", rotation_mode="anchor")
ax.set_ylabel("AUROC")
ax.set_ylim(0.5, 1.0)
ax.set_xlim(-0.45, len(rungs) - 0.55)
grid(ax, "y")
hh, ll = ax.get_legend_handles_labels()
hh += [Line2D([], [], color=ORANGE, lw=0.9, ls=(0, (1, 1.5))), Line2D([], [], color=ORANGE, lw=0.9, ls=(0, (3, 2)))]
ll += ["VideoMAE-B, in-domain", "VideoMAE-B, transfer"]
ax.legend(hh, ll, loc="lower right", frameon=False, borderaxespad=0.1, handlelength=1.8, labelspacing=0.3)
save(fig3, "fig3_ladder")

# ================================================================== Fig. 4: missing people, imprecise joints, alarms
conf = pd.read_csv(R / "post/conformal/conformal_table.csv")
models = ["cign3d", "x3d_s", "videomae_b"]
D4 = ["rwf2000", "rlvs", "hockey", "scvd"]
L4 = ["RWF-2000", "RLVS", "Hockey", "SCVD"]
fig4 = plt.figure(figsize=(TXT_W, 46 * MM), layout="constrained")
fig4.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.06)
gs = fig4.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0])


def bars(ax, spec, dx, label, color, mfc):
    for i, k in enumerate(spec):
        if k is None or k not in EX:
            continue
        e, lo, hi = EX[k]
        ax.plot([i + dx] * 2, [lo, hi], color=color, lw=1.1, solid_capstyle="round", zorder=2)
        ax.plot(i + dx, e, "o", color=color, mfc=mfc, mec=color, mew=1.0, ms=4.4, zorder=3)
    return Line2D([], [], marker="o", color=color, mfc=mfc, mec=color, ls="", ms=4.4, label=label)


a = fig4.add_subplot(gs[0])
h = [bars(a, [f"gap_found_{d}" for d in D4], -0.13, "people found", BLUE, BLUE),
     bars(a, [f"gap_miss_{d}" for d in D4], 0.13, "people missed", BLUE, "white")]
a.axhline(0, color=INK2, lw=0.7)
a.set_ylabel("CIGN-3D minus VideoMAE-B")
a.set_ylim(-0.66, 0.1)
a.legend(handles=h, loc="lower right", frameon=False, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25)
letter(a, "a", dx=-0.2, dy=1.03)
b = fig4.add_subplot(gs[1])
h = [bars(b, [f"jitter_cign_{d}" for d in D4], -0.13, "40% of joints displaced", AQUA, AQUA),
     bars(b, [f"conf_cign_{d}" for d in D4], 0.13, "detector threshold 0.6", INK, "white")]
b.axhline(0, color=INK2, lw=0.7)
b.set_ylabel("Change in AUROC, CIGN-3D")
b.set_ylim(-0.19, 0.06)
b.legend(handles=h, loc="lower left", frameon=False, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25)
letter(b, "b", dx=-0.2, dy=1.03)
c3 = fig4.add_subplot(gs[2])
cc = conf[(conf.alpha_name == "5_per_hour") & (conf.variant == "crc")]
FLOOR = 0.3   # zero alarms are drawn at the axis floor of the log scale, labelled "0"
MK = {"cign3d": STY["geo"], "x3d_s": {**STY["vid"], "marker": "D", "ms": 3.8}, "videomae_b": STY["vid"]}
for j, f in enumerate(models):
    sub = cc[cc.family == f].set_index("protocol")
    v = [max(sub.loc[PROTO[t], "realised_alarms_per_hour"], FLOOR) for t in TARGETS]
    g = MK[f]
    c3.plot(np.arange(4) + (j - 1) * 0.2, v, g["marker"], color=g["color"], mfc=g["mfc"], mec=g["color"],
            mew=0.9, ms=g["ms"], ls="", zorder=3)
c3.axhspan(5, 900, color="#fdebdc", lw=0, zorder=0)
c3.axhline(5, color=INK, lw=0.8, ls=(0, (3, 2)))
c3.set_yscale("log")
c3.set_ylim(0.22, 900)
c3.yaxis.set_major_locator(FixedLocator([FLOOR, 1, 5, 20, 100]))
c3.set_yticklabels(["0", "1", "5", "20", "100"])
c3.yaxis.set_minor_formatter(NullFormatter())
c3.minorticks_off()
c3.set_ylabel("False alarms per hour")
c3.legend(handles=[Line2D([], [], marker=MK[m]["marker"], color=MK[m]["color"], mfc=MK[m]["mfc"], ls="", ms=4.2,
                          label=NAME[m]) for m in models], loc="lower left", frameon=False, handletextpad=0.1,
          borderaxespad=0.1, labelspacing=0.25)
letter(c3, "c", dx=-0.17, dy=1.03)
for ax in (a, b, c3):
    ax.set_xticks(range(4), L4)
    ax.set_xlim(-0.5, 3.5)
    ax.tick_params(axis="x", length=0)
    grid(ax, "y")
save(fig4, "fig4_limits")
print("figures 2-4 written")
