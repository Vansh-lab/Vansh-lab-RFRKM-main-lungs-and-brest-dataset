"""Lung experiments, FROZEN ImageNet features only, OUR OWN 35/35/30 stratified split (same code and sizes as the Distill-FusionNet notebooks, but NOT the notebooks' image assignment:
the notebook split depends on Kaggle's os.listdir order and could not be reproduced, see results/lung_verify_listdir.json). Split seeds 42 (the notebook's seed), 70 and 165 (the paper's seeds).
Resumable: 9 models x 60 configs, hyperparameters tuned on the VALIDATION part, test part used once per run. Positive class = cancerous (y = 1).
No teacher / distilled features are used (they would leak: the released teacher was trained on the notebook's training part, which differs from ours).
Outputs: results/Lung_frozen_{backbone}.csv, results/tuning_Lung_frozen_{backbone}.csv, results/scores/Lung_*.npz. Usage: python src/run_lung.py --backbones resnet50 --seeds 42 --jobs 4"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", ""); sys.path.insert(0, HERE)
import argparse, json, time
import numpy as np, pandas as pd
from baselines import MODELS
from tuning import tune, final_eval
from lung_data import build_index, notebook_split
ap = argparse.ArgumentParser(); ap.add_argument("--backbones", nargs="+", default=["resnet50", "efficientnet_b0", "densenet121"]); ap.add_argument("--seeds", nargs="+", type=int, default=[42, 70, 165])
ap.add_argument("--models", nargs="+", default=MODELS); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args()
removed = [m for m in a.models if "svm" in m.lower()]
if removed:
    print("Ignoring retired classifier(s): " + ", ".join(removed), flush=True)
    a.models = [m for m in a.models if "svm" not in m.lower()]
df = build_index("listdir"); os.makedirs(f"{ROOT}/results/scores", exist_ok=True)
for s in a.seeds:
    sr = notebook_split(df, s)
    for bb in a.backbones:
        X = np.load(f"{ROOT}/features/Lung_{bb}_all.npy").astype(np.float64); assert len(X) == len(df)
        res_p = f"{ROOT}/results/Lung_frozen_{bb}.csv"; tun_p = f"{ROOT}/results/tuning_Lung_frozen_{bb}.csv"; run = f"split{s}"
        done = set(map(tuple, pd.read_csv(res_p)[["run", "model"]].values)) if os.path.exists(res_p) else set()
        if all((run, m) in done for m in a.models): continue
        Xtr, Xva, Xte = (X[sr[k]] for k in ("train", "val", "test")); ytr, yva, yte = (df.y.values[sr[k]] for k in ("train", "val", "test"))
        info = dict(n_train=len(ytr), n_val=len(yva), n_test=len(yte), pos_train=int(ytr.sum()), pos_test=int(yte.sum()))
        # memory guard: a kernel on ~6100 samples is ~300 MB per matrix; cap parallelism for large kernel models to avoid OOM.
        heavy = {"RFRKM", "RFRKM-scaled"}
        for name in a.models:
            if (run, name) in done: continue
            jobs = min(a.jobs, 2) if (name in heavy and len(ytr) > 3000) else a.jobs
            t0 = time.time(); best, tdf = tune(name, Xtr, ytr, s, protocol="val", Xval=Xva, yval=yva, n_jobs=jobs, run=run); sel = tdf[tdf.selected].iloc[0]
            m = final_eval(name, best, Xtr, ytr, Xte, yte, s, return_scores=True); sc = m.pop("_score"); pr = m.pop("_pred")
            m.update(protocol="own_split_35_35_30", backbone=bb, run=run, seed=s, split_seed=s, model=name, best_params=json.dumps(best), val_acc=float(sel.val_acc), val_auc=float(sel.val_auc), tune_seconds=round(time.time() - t0, 1), n_configs=len(tdf), **info)
            np.savez_compressed(f"{ROOT}/results/scores/Lung_frozen_{bb}_{run}_{name}.npz", y=yte, score=sc, pred=pr, rows=sr["test"])
            tdf.to_csv(tun_p, mode="a", header=not os.path.exists(tun_p), index=False); pd.DataFrame([m]).to_csv(res_p, mode="a", header=not os.path.exists(res_p), index=False)
            print(f"lung {bb} {run} {name:13s} val={sel.val_acc:.4f} test_acc={m['accuracy']:.2f} auc={m['roc_auc']:.4f} ({m['tune_seconds']}s)", flush=True)
print("ALL DONE", flush=True)
