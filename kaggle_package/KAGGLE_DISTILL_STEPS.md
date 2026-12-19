# Distill-FusionNet re-run on our splits (Kaggle)

Goal: train Distill-FusionNet ourselves on the SAME train/val/test images as RFRKM (seeds 42, 70, 165; 35/35/30), so that
both models are compared on identical test images.

1. Kaggle -> New notebook -> Settings: Accelerator GPU (P100 or T4), Internet ON.
2. Add the data set `lung-cancer-two-class-dataset-combined-4` (Tomal's combined set; the folder that contains `lung-cancerous/` and `lung-non-cancerous/`).
3. Upload this `kaggle_package/` folder (or clone the repo) and run:
   ```
   !python run_distill_faithful.py --quick --data_root /kaggle/input/<dataset>/<folder-with-lung-cancerous>     # ~10 min smoke test
   !python run_distill_faithful.py --full  --data_root /kaggle/input/<dataset>/<folder-with-lung-cancerous>     # about 3 h; resumable
   ```
   Optional, to reproduce the paper's own setting (notebook split, seed 42): add `--split_mode notebook --seeds 42 --out results_distill_nb`.
4. Download `results_distill/lung_distill_metrics.csv` and `results_distill/lung_distill_preds.csv` and send them back (or put them in this folder).
5. `python compare_distill_vs_rfrkm.py` gives the paired comparison (identical test images, exact McNemar, bootstrap CI).

Students trained: CNN3 (10,967 parameters, the architecture of the public KD notebook) and CNN4 (105,344 parameters, the size quoted in the paper),
each with the loss of the public notebook (KL + cross-entropy) and with the loss described in the paper (KL + class-balanced focal; beta = 0.9999 and gamma = 2 are our assumption).
