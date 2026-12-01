"""Kernel-part ablation on BreakHis (RFRKM-rbfonly, -rbfonly-scaled, -linonly), same protocol/budget as the main runs.
Frozen ResNet-50 features, patient-wise splits 0-4, 4 magnifications (20 runs) + fine-tuned ResNet-50 (split 0, 4 runs). The 'sum' rows come from the main results.
Output: results/ablation_breakhis_{frozen|ft}.csv. Resumable. Run after the main BreakHis chain (one heavy job at a time)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", ""); sys.path.insert(0, HERE)
import json, time
import numpy as np, pandas as pd
from baselines import ABLATION_MODELS
from tuning import tune, final_eval
from breakhis_data import load_index, split_rows, MAGS
df = load_index()
for setting in ("frozen", "ft"):
    out = f"{ROOT}/results/ablation_breakhis_{setting}.csv"; done = set(map(tuple, pd.read_csv(out)[["run", "model"]].values)) if os.path.exists(out) else set()
    for mag in MAGS:
        if setting == "frozen": X = np.load(f"{ROOT}/features/BreakHis_resnet50_all.npy").astype(np.float64); off = 0
        else:
            fp = f"{ROOT}/features/BreakHis_ft-resnet50_{mag}.npy"
            if not os.path.exists(fp): continue
            X = np.load(fp).astype(np.float64); off = int(df[df.mag == mag].row.min())
        for s in (range(5) if setting == "frozen" else [0]):
            run = f"{mag}_split{s}" if setting == "frozen" else f"{mag}_split0_seed0"; sr = split_rows(df, "patient", mag, s)
            Xtr, Xva, Xte = (X[sr[k] - off] for k in ("train", "val", "test")); ytr, yva, yte = (df.label.values[sr[k]] for k in ("train", "val", "test"))
            for name in ABLATION_MODELS:
                if (run, name) in done: continue
                t0 = time.time(); best, tdf = tune(name, Xtr, ytr, s, protocol="val", Xval=Xva, yval=yva, n_jobs=14, run=run); sel = tdf[tdf.selected].iloc[0]
                m = final_eval(name, best, Xtr, ytr, Xte, yte, s); m.update(protocol="patient", backbone="resnet50" if setting == "frozen" else "ft-resnet50", mag=mag, run=run, seed=s, model=name, best_params=json.dumps(best), val_acc=float(sel.val_acc), val_auc=float(sel.val_auc), tune_seconds=round(time.time() - t0, 1))
                pd.DataFrame([m]).to_csv(out, mode="a", header=not os.path.exists(out), index=False); print(setting, run, name, round(m["accuracy"], 2), flush=True)
print("ALL DONE")
