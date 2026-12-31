# Figures, tables and numbers of the paper

`bash paper/build.sh [output folder]` regenerates, from the result files in this repository, everything the paper and its
supplement print: Figs. 2-4, the supplementary figures and tables, and the LaTeX macros that carry the numbers in the
text. No number is typed by hand. It needs Python 3.11 with `numpy`, `pandas` and `matplotlib`; no GPU and no bundle.

| script | output | reads |
|---|---|---|
| `main_figures.py` | Figs. 2-4 | `results/`, `results/post/explore/exploratory.json` |
| `make_figures.py` | supplementary figures | `results/post/`, `results/unblinded/` |
| `make_supp_tables.py`, `relabel_tables.py` | supplementary tables | `results/tables/`, `results/post/`, `results/unblinded/` |
| `paper_macros.py`, `explore_macros.py`, `extra_macros.py` | numbers in the text | `results/`, `ledger/`, `manifests/` |

Names: L0 in the paper is the family `pg-L0-fixed` in the code and in `results/`; L1-L8 are `pg-L1` to `pg-L8`, and CIGN-3D
is `cign3d`. The exploratory analyses are computed by `scripts/post_explore.py`, which needs the per-clip
predictions of the tables bundle on Zenodo (see the main `README.md`).
