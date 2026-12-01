"""Controlled timing on BreakHis (T7): BreakHis 100X, patient split 0 (about 1,290 training images), each model's OWN selected config (run 100X_split0), standardize on train,
time fit() and predict()+decision_function() on the test images, REPEATS repeats, one process, single BLAS thread. Run when no other heavy job is active.
Output: results/timing_breakhis.csv"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, HERE)
import json, time, platform
import numpy as np, pandas as pd
from baselines import MODELS, make
from rfrkm import standardize
from breakhis_data import load_index, split_rows
REPEATS = 3; df = load_index(); sr = split_rows(df, "patient", "100X", 0); rows = []
def n_params(name, m, X):
    n, d = X.shape
    if name in ("RFRKM", "RFRKM-scaled"): return int(m.beta_.size + m.X_.size)
    if name in ("SVM-RBF", "SVM-linear"): return int(m.support_vectors_.size + m.dual_coef_.size + m.intercept_.size)
    if name in ("LogReg", "Ridge"): return int(m.coef_.size + m.intercept_.size)
    if name == "KNN": return int(X.size)
    if name == "RandomForest": return int(sum(2 * (t.tree_.node_count - t.tree_.n_leaves) + t.tree_.n_leaves for t in m.m.estimators_))
    if name == "RVFL": return int(m.W_.size + m.b_.size + m.beta_.size)
for bb in ["resnet50", "efficientnet_b0", "densenet121"]:
    X = np.load(f"{ROOT}/features/BreakHis_{bb}_all.npy").astype(np.float64); Xs, Xts = standardize(X[sr["train"]], X[sr["test"]]); ytr = df.label.values[sr["train"]]
    res = pd.read_csv(f"{ROOT}/results/BreakHis_patient_{bb}.csv"); res = res[res.run == "100X_split0"]
    for name in MODELS:
        p = json.loads(res[res.model == name].iloc[0].best_params); make(name, p, 0).fit(Xs, ytr); ft, it = [], []
        for _ in range(REPEATS):
            m = make(name, p, 0); t0 = time.perf_counter(); m.fit(Xs, ytr); ft.append(time.perf_counter() - t0); t0 = time.perf_counter(); m.predict(Xts); m.decision_function(Xts); it.append(time.perf_counter() - t0)
        rows.append(dict(backbone=bb, model=name, n_train=len(ytr), n_test=len(Xts), dim=Xs.shape[1], fit_s_median=np.median(ft), fit_s_min=min(ft), fit_s_max=max(ft), infer_ms_per_image=1000 * np.median(it) / len(Xts), params_kept_at_inference=n_params(name, m, Xs), repeats=REPEATS, config=json.dumps(p)))
        print(bb, name, round(np.median(ft), 3), flush=True)
pd.DataFrame(rows).to_csv(f"{ROOT}/results/timing_breakhis.csv", index=False)
