#!/usr/bin/env bash
# After run_lung_all.sh finishes (LUNG_CHAIN_DONE in results/run_lung_all.log). Lightweight; safe to run while nothing heavy is active.
cd "$(dirname "$0")"
python src/extract_reported_lung.py     # Lung_notebook_output.csv, Lung_paper_reported.csv (reads notebooks + PDF)
python src/lung_dupcheck.py             # exact (md5) + near (aHash, Hamming <= 8) duplicates test vs train+val, per split seed (hashes cached in results/lung_hash_chunks)
python src/summarize_lung.py            # Lung_summary.csv, Lung_ranks.csv, Lung_rfrkm_choice.csv
python src/stats_lung.py                # Friedman/CD/Wilcoxon over 9 blocks + per-image bootstrap on seed 42
python src/lung_clean_subset.py         # POST-HOC sensitivity: accuracy on the test images without a duplicate in train+val (re-scores saved predictions only)
python src/make_tables_lung.py          # results/tables/TL1-TL3
python src/figures_lung.py              # figures/FL1-FL3
