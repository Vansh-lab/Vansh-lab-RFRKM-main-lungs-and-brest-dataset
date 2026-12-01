"""Verify src/rfrkm.py against the ORIGINAL RFRKM-main/.../RVFL_RKM.py. Writes results/verify_rfrkm.csv and .json"""
import os, sys, json, importlib.util
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from rfrkm import RFRKM, standardize
from metrics import compute_metrics

ORIG_DIR = os.path.join(os.path.dirname(ROOT), "RFRKM-main", "RFRKM-main")
spec = importlib.util.spec_from_file_location("RVFL_RKM_orig", os.path.join(ORIG_DIR, "RVFL_RKM.py"))
orig = importlib.util.module_from_spec(spec); spec.loader.exec_module(orig)

captured = {}
_orig_eval = orig.Evaluate
def _wrap(actual, pred):
    captured["pred"] = np.array(pred); return _orig_eval(actual, pred)
orig.Evaluate = _wrap                      # capture the original's hard predictions, math untouched


def run_orig(Xtr, ytr, Xte, yte, C, c1, sig):
    ev, t = orig.RVFL_RKM(np.hstack([Xtr, ytr[:, None]]), np.hstack([Xte, yte[:, None]]), C, c1, sig)
    return ev, captured["pred"]


def orig_scores(Xtr, ytr, Xte, C, c1, sig):
    """The original lines of RVFL_RKM re-executed (with np.linalg.inv) to get rawScore, which the original does not return."""
    Y = orig.one_hot(ytr, 2)
    X = orig.calculate_kA(Xtr, Xtr, sig) + Xtr @ Xtr.T
    beta = np.dot(np.linalg.inv((1 / C) * X + c1 * np.eye(X.shape[1])), Y)
    return (1 / C) * np.dot(orig.calculate_kA(Xte, Xtr, sig) + Xte @ Xtr.T, beta)


rows = []
# (a) synthetic data
CONFIGS = [(1e-5, 1e-5, 4.0), (1.0, 1.0, 4.0), (10.0, 1e-2, 16.0), (1e3, 1e-3, 2.0), (1e-2, 1e-4, 0.5)]
for ds in range(6):
    rng = np.random.RandomState(100 + ds)
    n, d = int(rng.randint(80, 300)), int(rng.randint(10, 60))
    y = (rng.rand(n) < 0.45).astype(float)
    X = rng.randn(n, d) + 0.6 * y[:, None] * rng.randn(1, d)
    k = int(0.7 * n)
    Xtr, Xte = standardize(X[:k], X[k:]); ytr, yte = y[:k], y[k:]
    for (C, c1, sig) in CONFIGS:
        ev, p_o = run_orig(Xtr, ytr, Xte, yte, C, c1, sig)
        m = RFRKM(C, c1, sig).fit(Xtr, ytr)
        p_n = m.predict(Xte)
        s_o = orig_scores(Xtr, ytr, Xte, C, c1, sig); s_n = m.raw_scores(Xte)
        rel = float(np.max(np.abs(s_o - s_n)) / max(np.max(np.abs(s_o)), 1e-300))
        rows.append(dict(kind="synthetic", dataset=f"syn{ds}(n={n},d={d})", C=C, c1=c1, sig=sig,
                         pred_identical=bool(np.array_equal(p_o, p_n)), n_pred_diff=int((p_o != p_n).sum()),
                         max_rel_score_diff=rel, acc_orig=ev[0], acc_new=compute_metrics(yte, p_n)["accuracy"]))

# (b) aus.csv: exact copy of main.py preprocessing, then original vs new
d = np.loadtxt(os.path.join(ORIG_DIR, "aus.csv"), delimiter=",")
m_, n_ = d.shape
d[d[:, n_ - 1] == -1, n_ - 1] = 0
np.random.seed(0)
d = d[np.random.permutation(m_)]
A_tr, A_te = d[0:int(m_ * 0.7)], d[int(m_ * 0.7):]
A_tr = A_tr[np.random.permutation(A_tr.shape[0])]
x1, y1, xt, yt = A_tr[:, :-1], A_tr[:, -1], A_te[:, :-1], A_te[:, -1]
x1n = (x1 - np.tile(x1.mean(0), (x1.shape[0], 1))) / np.tile(x1.std(0), (x1.shape[0], 1))   # main.py normalisation
xtn = (xt - np.tile(x1.mean(0), (xt.shape[0], 1))) / np.tile(x1.std(0), (xt.shape[0], 1))
a1, a2 = standardize(x1, xt)
print("aus: main.py normalisation == standardize():", bool(np.allclose(x1n, a1) and np.allclose(xtn, a2)))
for (C, c1, sig) in [(1e-5, 1e-5, 4.0), (1e-5, 1e-5, 2.0)]:
    ev, p_o = run_orig(x1n, y1, xtn, yt, C, c1, sig)
    m = RFRKM(C, c1, sig).fit(a1, y1); p_n = m.predict(a2)
    rows.append(dict(kind="aus.csv", dataset=f"aus(train={len(y1)},test={len(yt)})", C=C, c1=c1, sig=sig,
                     pred_identical=bool(np.array_equal(p_o, p_n)), n_pred_diff=int((p_o != p_n).sum()),
                     max_rel_score_diff=float(np.max(np.abs(orig_scores(x1n, y1, xtn, C, c1, sig) - m.raw_scores(a2)))
                                              / np.max(np.abs(orig_scores(x1n, y1, xtn, C, c1, sig)))),
                     acc_orig=ev[0], acc_new=compute_metrics(yt, p_n)["accuracy"]))
    # metrics.py cross-check against the original Evaluate (acc, sens, spec, prec, f1, gmean, tp, tn, fp, fn)
    mm = compute_metrics(yt, p_n, m.decision_function(a2))
    mine = [mm["accuracy"], mm["sensitivity"], mm["specificity"], mm["precision"], mm["recall"], mm["f1"], mm["gmean"], mm["tp"], mm["tn"], mm["fp"], mm["fn"]]
    rows[-1]["metrics_vs_Evaluate_allclose"] = bool(np.allclose(mine, ev))

# (c) label mapping: {-1,1} and strings give the same predictions as {0,1}
ref = RFRKM(1.0, 1.0, 4.0).fit(a1, y1).predict(a2)
m2 = RFRKM(1.0, 1.0, 4.0).fit(a1, np.where(y1 == 1, 1, -1)); p2 = m2.predict(a2)
m3 = RFRKM(1.0, 1.0, 4.0).fit(a1, np.where(y1 == 1, "M", "B")); p3 = m3.predict(a2)
label_ok = bool(np.array_equal(np.where(p2 == 1, 1.0, 0.0), ref) and np.array_equal(np.where(p3 == "M", 1.0, 0.0), ref))

df = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
df.to_csv(os.path.join(ROOT, "results", "verify_rfrkm.csv"), index=False)
summary = dict(n_checks=len(df), all_pred_identical=bool(df.pred_identical.all()), max_rel_score_diff=float(df.max_rel_score_diff.max()),
               label_mapping_ok=label_ok, aus=df[df.kind == "aus.csv"][["C", "c1", "sig", "acc_orig", "acc_new"]].to_dict("records"))
json.dump(summary, open(os.path.join(ROOT, "results", "verify_rfrkm.json"), "w"), indent=1)
print(df.to_string()); print(json.dumps(summary, indent=1))
