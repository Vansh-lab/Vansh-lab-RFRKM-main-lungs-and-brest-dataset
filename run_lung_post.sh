#!/usr/bin/env bash
# Refresh only paper-locked Lung artifacts. Does not rerun experiments or re-extract outside numbers.
cd "$(dirname "$0")"
python src/summarize_lung.py
python src/stats_lung.py
python src/lung_clean_subset.py
python src/make_tables_lung.py          # results/tables/TL1-TL3
python src/figures_lung.py              # figures/FL1-FL3
