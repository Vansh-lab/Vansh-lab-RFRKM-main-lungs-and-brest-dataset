"""Step-3 dry run: BI + ResNet-50, ONE seed (0). 5-fold CV tuning on train, then a single test evaluation per model."""
import os, sys, json, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from baselines import MODELS, describe_spaces
from tuning import tune, final_eval

bb, seed = (sys.argv[1] if len(sys.argv) > 1 else "resnet50"), 0
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
tag = sys.argv[3] if len(sys.argv) > 3 else "dryrun"
F = lambda s: np.load(f"{ROOT}/features/BI_{bb}_{s}.npy").astype(np.float64)
L = lambda s: np.load(f"{ROOT}/features/BI_{bb}_{s}_labels.npy")
Xtr, ytr, Xte, yte = F("train"), L("train"), F("test"), L("test")
log = f"{ROOT}/results/tuning_BI_{bb}_{tag}_seed{seed}.csv"
if os.path.exists(log): os.remove(log)
pd.DataFrame(describe_spaces()).to_csv(f"{ROOT}/results/search_spaces.csv", index=False)
rows = []
for name in (only or MODELS):
    t0 = time.time()
    best, df = tune(name, Xtr, ytr, seed, protocol="cv", log_path=log)
    sel = df[df.selected].iloc[0]
    r = final_eval(name, best, Xtr, ytr, Xte, yte, seed)       # single test evaluation
    r.update(model=name, backbone=bb, seed=seed, protocol="dryrun_given_split", best_params=json.dumps(best),
             cv_val_acc=sel.val_acc, tune_seconds=round(time.time() - t0, 1), n_configs=len(df))
    rows.append(r); print(f"{name:13s} cv_acc={sel.val_acc:.2f}  test_acc={r['accuracy']:.2f} auc={r['roc_auc']:.3f} tune={r['tune_seconds']}s {best}", flush=True)
pd.DataFrame(rows).to_csv(f"{ROOT}/results/{tag}_BI_{bb}_seed{seed}.csv", index=False)
