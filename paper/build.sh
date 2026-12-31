#!/usr/bin/env bash
# Regenerates the figures, tables and LaTeX number macros of the paper from the result files in this repository.
# Usage: bash paper/build.sh [output folder]      (needs matplotlib, numpy, pandas; no GPU, no bundles)
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
O="${1:-$R/paper/build}"
X="$R/results/post/explore/exploratory.json"
mkdir -p "$O/figures" "$O/tables"
cd "$R/paper"
python main_figures.py "$R" "$O/figures" "$X"          # Figs. 2-4
python make_figures.py "$R" "$O/figures"               # supplementary figures
python make_supp_tables.py "$R" "$O/tables"            # supplementary tables
python relabel_tables.py "$O/tables"                   # captions as printed in the paper
cp "$R/results/tables/macros.tex" "$O/macros.tex"
python paper_macros.py "$R" "$O/paper_macros.tex"
python explore_macros.py "$X" "$O/explore_macros.tex"
python extra_macros.py "$R" "$X" "$O/explore_macros.tex"
