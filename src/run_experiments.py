"""BI experiments (resumable). Protocols:
  paper  : given 249/36 split; for each seed 0..4: 5-fold CV tuning on train (fold split depends on seed), then ONE test evaluation.
  robust : train+test pooled (285); RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=0) = 10 outer folds, same folds for all
           models/backbones; inside each outer-train: 5-fold CV tuning (nested), then ONE evaluation on the outer-test fold.
Usage: python src/run_experiments.py --protocol paper --backbones resnet50 efficientnet_b0 densenet121 [--models ...] [--jobs 12]
Outputs: results/BI_{protocol}_{backbone}.csv, results/tuning_BI_{protocol}_{backbone}.csv, results/scores/*.npz. Done runs are skipped."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"                      # single-thread BLAS everywhere (also in joblib workers) -> comparable timings
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, HERE)
import argparse, json, time
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from baselines import MODELS
from tuning import tune, final_eval

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", required=True, choices=["paper", "robust"])
ap.add_argument("--backbones", nargs="+", default=["resnet50", "efficientnet_b0", "densenet121"])
ap.add_argument("--models", nargs="+", default=MODELS)
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--jobs", type=int, default=12)
ap.add_argument("--max_runs", type=int, default=None, help="debug: only first N runs")
a = ap.parse_args()
os.makedirs(f"{ROOT}/results/scores", exist_ok=True)


def load(bb):
    F = lambda s: np.load(f"{ROOT}/features/BI_{bb}_{s}.npy").astype(np.float64)
    L = lambda s: np.load(f"{ROOT}/features/BI_{bb}_{s}_labels.npy")
    return F("train"), L("train"), F("test"), L("test")


def runs(bb):
    Xtr, ytr, Xte, yte = load(bb)
    if a.protocol == "paper":
        for s in a.seeds:
            yield dict(run=f"seed{s}", seed=s, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    else:
        X, y = np.vstack([Xtr, Xte]), np.concatenate([ytr, yte])
        rs = RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=0)
        for k, (i, j) in enumerate(rs.split(X, y)):
            yield dict(run=f"fold{k}", seed=k // 2, Xtr=X[i], ytr=y[i], Xte=X[j], yte=y[j])


for bb in a.backbones:
    res_p = f"{ROOT}/results/BI_{a.protocol}_{bb}.csv"; tun_p = f"{ROOT}/results/tuning_BI_{a.protocol}_{bb}.csv"
    done = set(map(tuple, pd.read_csv(res_p)[["run", "model"]].values)) if os.path.exists(res_p) else set()
    for n, r in enumerate(runs(bb)):
        if a.max_runs is not None and n >= a.max_runs: break
        for name in a.models:
            if (r["run"], name) in done:
                print(f"[skip] {bb} {r['run']} {name}"); continue
            t0 = time.time()
            best, df = tune(name, r["Xtr"], r["ytr"], r["seed"], protocol="cv", n_jobs=a.jobs, run=r["run"])
            sel = df[df.selected].iloc[0]
            m = final_eval(name, best, r["Xtr"], r["ytr"], r["Xte"], r["yte"], r["seed"], return_scores=True)   # single test evaluation
            scores = m.pop("_score"); pred = m.pop("_pred")
            m.update(protocol=a.protocol, backbone=bb, run=r["run"], seed=r["seed"], model=name, best_params=json.dumps(best),
                     val_acc=float(sel.val_acc), val_auc=float(sel.val_auc), tune_seconds=round(time.time() - t0, 1),
                     n_configs=len(df), n_train=len(r["ytr"]), n_test=len(r["yte"]))
            np.savez_compressed(f"{ROOT}/results/scores/BI_{a.protocol}_{bb}_{r['run']}_{name}.npz", y=r["yte"], score=scores, pred=pred)
            df.to_csv(tun_p, mode="a", header=not os.path.exists(tun_p), index=False)
            pd.DataFrame([m]).to_csv(res_p, mode="a", header=not os.path.exists(res_p), index=False)   # written last = run is done
            print(f"{a.protocol} {bb} {r['run']} {name:13s} val={sel.val_acc:.3f} test_acc={m['accuracy']:.2f} auc={m['roc_auc']:.3f} ({m['tune_seconds']}s)", flush=True)
