#!/usr/bin/env bash
# Reproduces the BI study end to end (CPU-only, resumable: every script skips work that is already stored).
# Run from the rfrkm_medical/ folder in Git Bash. Heavy jobs run ONE AT A TIME (measured on an i5-13500H, 15.7 GB RAM).
# The BreakHis and Lung stages follow below (they need the datasets under data/, see ../DATA_NEEDED.md).
set -e
cd "$(dirname "$0")"
python -m pip install timm scikit-posthocs pypdf          # versions used are listed in README.md
python src/extract_features.py --dataset BI --backbones resnet50 efficientnet_b0 densenet121      # ~6 min
python src/verify_rfrkm.py                                                                         # RFRKM vs original code
python src/run_experiments.py --protocol paper  --jobs 14                                          # frozen, 5 seeds   (~1.5 h)
python src/run_experiments.py --protocol robust --jobs 14                                          # frozen, 5x2 CV    (~2 h)
python src/finetune.py --backbone resnet50                                                         # paper-style fine-tuning, ~9 min
python src/finetune.py --backbone densenet121                                                      # ~15 min
python src/run_experiments.py --protocol paper --backbones ft-resnet50 ft-densenet121 --jobs 14    # fine-tuned, paper-style
python src/run_ft_robust.py                                                                        # fine-tuned, 5x2 CV with per-fold fine-tuning (~2.7 h)
python src/summarize_bi.py                                                                         # frozen summaries   -> results/BI_summary.csv ...
python src/summarize_bi.py --ft                                                                    # fine-tuned summaries -> results/BI_ft_*.csv
python src/extract_reported_resq.py                                                                # ResQ reported numbers (needs ../Paper3_ResQ.pdf)
python src/extract_reported_lung.py                                                                # Distill-FusionNet / notebook numbers
python src/stats.py                                                                                # Friedman, Nemenyi, Holm, bootstrap
python src/ablation_kernel.py                                                                      # kernel-part ablation
python src/timing.py                                                                               # controlled timing (run with nothing else active)
python src/make_bi_full_tables.py; PYTHONIOENCODING=utf-8 python src/make_bi_ft_tables.py paper; PYTHONIOENCODING=utf-8 python src/make_bi_ft_tables.py robust
python src/make_tables.py                                                                          # T1-T10
python src/figures.py                                                                              # F1-F18 (F13 needs results/timing_models.csv)
python paper/build_paper.py                                                                        # paper/main.pdf (needs pdflatex)
python src/audit.py                                                                                # numbers, leakage, claims

# ---- BreakHis (Stage 5; data in data/archive (1)/BreaKHis_v1/...). Long: ~24 h on CPU, resumable (re-run the script to continue).
python src/breakhis_dupcheck.py                                                                    # duplicate / patient-overlap check
python src/extract_reported_resq.py                                                                # ResQ reported BreakHis numbers
bash run_breakhis_all.sh                                                                           # features, frozen patient-wise (3 backbones x 4 mags x 5 splits), fine-tuned ResNet-50, image-level
bash run_breakhis_post.sh                                                                          # ablation, timing, stats, tables T4/T6b-T10b, figures FB3-FB18
python paper/build_paper.py                                                                        # paper/main.pdf with BreakHis sections
python src/audit.py; python src/write_audit_md.py                                                  # audit incl. BreakHis checks

# ---- Lung (frozen features only, own 35/35/30 split; the released teacher's split is unrecoverable so teacher features are excluded). Long: ~31 h on CPU in total (10 h per seed, measured), resumable.
python src/lung_verify_split.py listdir                                                            # teacher fingerprint test vs notebook (documents the split mismatch)
bash run_lung_all.sh                                                                               # frozen features (3 backbones) + 9 models x 60 configs x seeds 42/70/165
bash run_lung_post.sh                                                                              # reported numbers, duplicate check, summaries, stats, post-hoc clean subset, tables TL1-TL6, figures FL1-FL3
python paper/patch_lung.py; python paper/build_paper.py                                            # add the Lung section (ONCE) and rebuild main.pdf + supplement.pdf
python src/audit.py; python src/write_audit_md.py
