"""export_rfrkm_preds.py — Export RFRKM-final predictions to CSV files.

Reads existing score NPZ files and rfrkm_choice CSVs (which model per run was
selected on val). No retuning; uses cached features + existing fitted params.

Outputs:
  results/Lung_rfrkm_preds.csv
  results/BI_rfrkm_preds.csv
  results/BreakHis_rfrkm_preds.csv

Columns: backbone, run_id, [mag for BreakHis], filepath, y_true, y_pred, score
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
SCORES_DIR  = os.path.join(ROOT, "results", "scores")
RESULTS_DIR = os.path.join(ROOT, "results")
SPLITS_DIR  = os.path.join(ROOT, "kaggle_package", "splits")
sys.path.insert(0, os.path.join(ROOT, "src"))


# ── Lung ──────────────────────────────────────────────────────────────────────
def export_lung():
    from lung_data import build_index
    df_full = build_index(order="sorted")
    row2path  = dict(zip(df_full.row.values, df_full.path.values))
    row2y     = dict(zip(df_full.row.values, df_full.y.values))

    choice = pd.read_csv(os.path.join(RESULTS_DIR, "Lung_rfrkm_choice.csv"))
    rows_out = []
    for _, c in choice.iterrows():
        backbone = c["backbone"]
        run_id   = c["run"]     # e.g. "split42"
        picked   = c["picked"]  # "RFRKM" or "RFRKM-scaled"
        npz_name = f"Lung_frozen_{backbone}_{run_id}_{picked}.npz"
        npz_path = os.path.join(SCORES_DIR, npz_name)
        if not os.path.exists(npz_path):
            print(f"  SKIP (missing): {npz_name}")
            continue
        d = np.load(npz_path, allow_pickle=True)
        npz_rows  = d["rows"]
        y_true    = d["y"]
        y_pred    = d["pred"]
        score     = d["score"]
        filepaths = [row2path[r] for r in npz_rows]
        y_check   = np.array([row2y[r] for r in npz_rows])
        assert (y_check == y_true).all(), f"y mismatch in {npz_name}"
        for fp, yt, yp, s in zip(filepaths, y_true, y_pred, score):
            rows_out.append(dict(backbone=backbone, run_id=run_id,
                                 filepath=fp, y_true=int(yt),
                                 y_pred=int(yp), score=float(s)))
        print(f"  Lung {backbone} {run_id}: {len(y_true)} test images")

    out = os.path.join(RESULTS_DIR, "Lung_rfrkm_preds.csv")
    pd.DataFrame(rows_out).to_csv(out, index=False)
    print(f"Saved: {out} ({len(rows_out)} rows)")


# ── BI ────────────────────────────────────────────────────────────────────────
def export_bi():
    bi_split = pd.read_csv(os.path.join(SPLITS_DIR, "bi_split.csv"))
    test_bi  = bi_split[bi_split["part"] == "test"].reset_index(drop=True)
    filepaths_bi = test_bi["filepath"].values

    choice = pd.read_csv(os.path.join(RESULTS_DIR, "BI_rfrkm_choice.csv"))
    # Keep only "paper" protocol (seeds 0-4); "robust" uses 10-fold CV, different test sets
    choice = choice[choice["protocol"] == "paper"]
    rows_out = []
    for _, c in choice.iterrows():
        protocol = c["protocol"]  # "paper" or "robust"
        backbone = c["backbone"]
        run_id   = c["run"]       # e.g. "seed0"
        picked   = c["picked"]
        npz_name = f"BI_{protocol}_{backbone}_{run_id}_{picked}.npz"
        npz_path = os.path.join(SCORES_DIR, npz_name)
        if not os.path.exists(npz_path):
            print(f"  SKIP (missing): {npz_name}")
            continue
        d = np.load(npz_path, allow_pickle=True)
        y_true = d["y"]
        y_pred = d["pred"]
        score  = d["score"]
        assert len(y_true) == len(test_bi), (
            f"BI size mismatch: NPZ={len(y_true)}, split={len(test_bi)}")
        assert (y_true == test_bi["label"].values).all(), (
            f"BI label mismatch in {npz_name}")
        for fp, yt, yp, s in zip(filepaths_bi, y_true, y_pred, score):
            rows_out.append(dict(protocol=protocol, backbone=backbone,
                                 run_id=run_id, filepath=fp,
                                 y_true=int(yt), y_pred=int(yp), score=float(s)))
        print(f"  BI {protocol} {backbone} {run_id}: {len(y_true)} test images")

    out = os.path.join(RESULTS_DIR, "BI_rfrkm_preds.csv")
    pd.DataFrame(rows_out).to_csv(out, index=False)
    print(f"Saved: {out} ({len(rows_out)} rows)")


# ── BreakHis (patient split) ───────────────────────────────────────────────────
def export_breakhis():
    bh_idx   = pd.read_csv(os.path.join(RESULTS_DIR, "breakhis_index.csv"))
    row2path = dict(zip(bh_idx.row.values, bh_idx.path.values))
    row2y    = dict(zip(bh_idx.row.values, bh_idx.label.values))

    choice = pd.read_csv(os.path.join(RESULTS_DIR, "BreakHis_rfrkm_choice.csv"))
    # Keep only patient protocol rows
    if "protocol" in choice.columns:
        choice = choice[choice["protocol"] == "patient"]
    rows_out = []
    for _, c in choice.iterrows():
        backbone = c["backbone"]
        run_id   = c["run"]   # e.g. "100X_split0"
        mag      = c.get("mag", run_id.split("_")[0]) if "mag" in c else run_id.split("_")[0]
        picked   = c["picked"]
        npz_name = f"BreakHis_patient_{backbone}_{run_id}_{picked}.npz"
        npz_path = os.path.join(SCORES_DIR, npz_name)
        if not os.path.exists(npz_path):
            print(f"  SKIP (missing): {npz_name}")
            continue
        d = np.load(npz_path, allow_pickle=True)
        npz_rows  = d["rows"]
        y_true    = d["y"]
        y_pred    = d["pred"]
        score     = d["score"]
        filepaths = [row2path[r] for r in npz_rows]
        y_check   = np.array([row2y[r] for r in npz_rows])
        assert (y_check == y_true).all(), f"y mismatch in {npz_name}"
        for fp, yt, yp, s in zip(filepaths, y_true, y_pred, score):
            rows_out.append(dict(backbone=backbone, run_id=run_id, mag=mag,
                                 filepath=fp, y_true=int(yt),
                                 y_pred=int(yp), score=float(s)))
        print(f"  BreakHis {backbone} {run_id}: {len(y_true)} test images")

    out = os.path.join(RESULTS_DIR, "BreakHis_rfrkm_preds.csv")
    pd.DataFrame(rows_out).to_csv(out, index=False)
    print(f"Saved: {out} ({len(rows_out)} rows)")


if __name__ == "__main__":
    print("=== Exporting RFRKM-final predictions ===")
    print("\n--- Lung ---")
    export_lung()
    print("\n--- BI ---")
    export_bi()
    print("\n--- BreakHis (patient) ---")
    export_breakhis()
    print("\nDone.")
