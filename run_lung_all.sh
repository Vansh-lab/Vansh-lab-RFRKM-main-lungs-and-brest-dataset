#!/usr/bin/env bash
# Regenerate Lung analysis outputs from saved test predictions. Does not rerun feature extraction or model training.
cd "$(dirname "$0")"
python src/summarize_lung.py
python src/stats_lung.py
python src/lung_clean_subset.py
python src/make_tables_lung.py
python src/figures_lung.py
echo LUNG_FINAL_OUTPUTS_SYNCED
