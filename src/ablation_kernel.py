"""Stage 7 ablation: kernel parts of RFRKM (RBF only / linear only / sum) with and without 1/sqrt(d) scaling, BI, frozen and fine-tuned features,
paper-style (5 seeds) and robust (10 folds, fine-tuned: per-fold features cached by run_ft_robust.py). Same protocol and 60-config budget as the main runs.
'sum' rows (RFRKM, RFRKM-scaled) are NOT recomputed here; they come from the main results (a consistency check re-computes one and compares).
Outputs: results/ablation_kernel_{protocol}_{backbone}.csv (backbone 'ft-...' for fine-tuned). Resumable."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", ""); sys.path.insert(0, HERE)
import json, time
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from baselines import ABLATION_MODELS
from tuning import tune, final_eval

def feats(bb, split): return np.load(f"{ROOT}/features/BI_{bb}_{split}.npy").astype(np.float64), np.load(f"{ROOT}/features/BI_{bb}_{split}_labels.npy")

def runs(protocol, bb):
    if protocol == "paper":
        Xtr, ytr = feats(bb, "train"); Xte, yte = feats(bb, "test")
        for s in range(5): yield f"seed{s}", s, Xtr, ytr, Xte, yte
        return
    Xtr, ytr = feats(bb.replace("ft-", ""), "train") if bb.startswith("ft-") is False else (None, None)
    # labels pooled in the order train, test (identical to run_experiments / run_ft_robust)
    base = bb.replace("ft-", ""); _, ya = feats(base, "train"); _, yb = feats(base, "test"); y = np.concatenate([ya, yb])
    folds = list(RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=0).split(np.zeros(len(y)), y))
    if bb.startswith("ft-"): F = lambda k: np.load(f"{ROOT}/features/ft_robust/BI_{bb}_fold{k}.npy").astype(np.float64)
    else:
        X = np.vstack([feats(bb, "train")[0], feats(bb, "test")[0]]); F = lambda k: X
    for k, (tr, te) in enumerate(folds):
        X = F(k); yield f"fold{k}", k // 2, X[tr], y[tr], X[te], y[te]

for protocol in ("paper", "robust"):
    for bb in ["resnet50", "efficientnet_b0", "densenet121", "ft-resnet50", "ft-densenet121"]:
        if protocol == "paper" and False: continue
        if bb.startswith("ft-") and protocol == "robust" and not os.path.exists(f"{ROOT}/features/ft_robust/BI_{bb}_fold0.npy"): continue
        out = f"{ROOT}/results/ablation_kernel_{protocol}_{bb}.csv"
        done = set(map(tuple, pd.read_csv(out)[["run", "model"]].values)) if os.path.exists(out) else set()
        for run, seed, Xtr, ytr, Xte, yte in runs(protocol, bb):
            for name in ABLATION_MODELS:
                if (run, name) in done: continue
                t0 = time.time(); best, df = tune(name, Xtr, ytr, seed, protocol="cv", n_jobs=14, run=run); sel = df[df.selected].iloc[0]
                m = final_eval(name, best, Xtr, ytr, Xte, yte, seed)
                m.update(protocol=protocol, backbone=bb, run=run, seed=seed, model=name, best_params=json.dumps(best), val_acc=float(sel.val_acc), val_auc=float(sel.val_auc), tune_seconds=round(time.time() - t0, 1))
                pd.DataFrame([m]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
                print(f"{protocol} {bb} {run} {name:22s} val={sel.val_acc:.3f} test_acc={m['accuracy']:.2f}", flush=True)
# consistency check: recompute the original 'sum' RFRKM for one run and compare with the stored main result
from tuning import tune as _t
Xtr, ytr = feats("resnet50", "train"); Xte, yte = feats("resnet50", "test")
best, df = _t("RFRKM", Xtr, ytr, 0, protocol="cv", n_jobs=14, run="seed0"); m = final_eval("RFRKM", best, Xtr, ytr, Xte, yte, 0)
old = pd.read_csv(f"{ROOT}/results/BI_paper_resnet50.csv"); old = old[(old.run == "seed0") & (old.model == "RFRKM")].iloc[0]
print("consistency (main run vs recomputed RFRKM, paper resnet50 seed0): accuracy", old.accuracy, m["accuracy"], "| auc", old.roc_auc, m["roc_auc"], "| same config:", json.loads(old.best_params) == best, flush=True)
print("ALL DONE", flush=True)
