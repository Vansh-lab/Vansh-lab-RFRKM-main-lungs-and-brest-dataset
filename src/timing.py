"""Stage 7 (T7): controlled re-timing of every model on the SAME machine in ONE process, single BLAS thread, nothing else heavy running.
For each frozen backbone (BI, given train/test split, paper-style seed 0): take each model's OWN selected config from results/BI_paper_{backbone}.csv (run seed0),
standardize on train, time fit() and predict()+decision_function() REPEATS times (median and min/max), and count the numbers the fitted model must keep for inference.
RFRKM variants: stored = beta (N x 2) + the N x d training matrix (kernel evaluations at test time). 'Parameter count' definitions are in PARAM_NOTE.
Also writes feature-extraction cost per image (results/extraction_log.csv) and fine-tuning time (results/finetune_log_*.csv) for context.
Output: results/timing_models.csv, results/timing_context.csv. Run when no other heavy job is active: python src/timing.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, HERE)
import json, time, platform
import numpy as np, pandas as pd, sklearn, scipy
from baselines import MODELS, make
from rfrkm import standardize

REPEATS = 7
PARAM_NOTE = ("Numbers kept at inference: RFRKM/RFRKM-scaled = beta (N x 2) + stored training matrix (N x d); SVM = support vectors x d + dual coefficients + bias; "
              "SVM-linear/LogReg/Ridge = d weights + bias (SVM-linear via SVC keeps its support vectors too, counted as SVM); KNN = stored training matrix; "
              "RandomForest = 2 numbers (feature, threshold) per split node + 1 value per leaf; RVFL = W (d x h) + b (h) + readout (d + h + 1).")


def n_params(name, m, X):
    n, d = X.shape
    if name in ("RFRKM", "RFRKM-scaled"): return int(m.beta_.size + m.X_.size)
    if name in ("SVM-RBF", "SVM-linear"): s = m; return int(s.support_vectors_.size + s.dual_coef_.size + s.intercept_.size)
    if name in ("LogReg", "Ridge"): return int(m.coef_.size + m.intercept_.size)
    if name == "KNN": return int(X.size)
    if name == "RandomForest":
        rf = m.m; return int(sum(2 * (t.tree_.node_count - t.tree_.n_leaves) + t.tree_.n_leaves for t in rf.estimators_))
    if name == "RVFL": return int(m.W_.size + m.b_.size + m.beta_.size)
    return -1


rows = []
for bb in ["resnet50", "efficientnet_b0", "densenet121"]:
    Xtr = np.load(f"{ROOT}/features/BI_{bb}_train.npy").astype(np.float64); ytr = np.load(f"{ROOT}/features/BI_{bb}_train_labels.npy")
    Xte = np.load(f"{ROOT}/features/BI_{bb}_test.npy").astype(np.float64)
    Xs, Xts = standardize(Xtr, Xte)
    res = pd.read_csv(f"{ROOT}/results/BI_paper_{bb}.csv"); res = res[res.run == "seed0"]
    for name in MODELS:
        p = json.loads(res[res.model == name].iloc[0].best_params)
        make(name, p, 0).fit(Xs, ytr)                      # warm-up (BLAS / allocator), not timed
        ft, it = [], []
        for _ in range(REPEATS):
            m = make(name, p, 0)
            t0 = time.perf_counter(); m.fit(Xs, ytr); ft.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); m.predict(Xts); m.decision_function(Xts); it.append(time.perf_counter() - t0)
        rows.append(dict(backbone=bb, model=name, n_train=len(ytr), n_test=len(Xts), dim=Xs.shape[1], fit_s_median=np.median(ft), fit_s_min=min(ft), fit_s_max=max(ft),
                         infer_s_median_36_images=np.median(it), infer_ms_per_image=1000 * np.median(it) / len(Xts), params_kept_at_inference=n_params(name, m, Xs), repeats=REPEATS,
                         iterative_training="no (closed form)" if name in ("RFRKM", "RFRKM-scaled", "Ridge", "RVFL") else ("no training (lazy)" if name == "KNN" else "yes (solver/ensemble)"),
                         backprop="no", config=json.dumps(p)))
        print(bb, name, round(np.median(ft), 4), "s fit", flush=True)
df = pd.DataFrame(rows); df["note"] = PARAM_NOTE
df["machine"] = f"{platform.processor()} | Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | sklearn {sklearn.__version__} | single BLAS thread"
df.to_csv(f"{ROOT}/results/timing_models.csv", index=False)
ex = pd.read_csv(f"{ROOT}/results/extraction_log.csv"); ex["seconds_per_image"] = ex.seconds / ex.n; ex.to_csv(f"{ROOT}/results/timing_context.csv", index=False)
print(df[["backbone", "model", "fit_s_median", "infer_ms_per_image", "params_kept_at_inference"]].round(5).to_string(index=False))
