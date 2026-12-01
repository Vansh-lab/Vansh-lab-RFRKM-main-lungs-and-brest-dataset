"""Equal-budget tuning protocol. NEVER touches test data.

tune(): every config of a model is scored on validation data only:
  protocol 'cv'  : stratified K-fold on the TRAIN set (BI has no validation split); standardizer fit on each fold's train part
  protocol 'val' : a given validation set (BreakHis / Lung); standardizer fit on train
Selection: highest mean validation accuracy; ties broken by higher mean ROC-AUC, then by earlier config index.
final_eval(): refit best config on the full train set (standardizer on train only), evaluate on test ONCE.
"""
import time, json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from baselines import configs, make
from rfrkm import standardize
from metrics import compute_metrics


def _score(name, p, Xa, ya, Xb, yb, seed):
    Xa, Xb = standardize(Xa, Xb)
    m = make(name, p, seed).fit(Xa, ya)
    pred = m.predict(Xb)
    s = m.decision_function(Xb)
    return float(np.mean(pred == yb)), float(roc_auc_score(yb, s))


def _eval_cfg(name, p, Xtr, ytr, splits, Xval, yval, seed):
    """Validation score of ONE config (runs in a worker process). Returns (acc, auc, params_with_optional_error)."""
    accs, aucs = [], []
    try:
        if splits is not None:
            for a, b in splits:
                r = _score(name, p, Xtr[a], ytr[a], Xtr[b], ytr[b], seed); accs.append(r[0]); aucs.append(r[1])
        else:
            r = _score(name, p, Xtr, ytr, Xval, yval, seed); accs.append(r[0]); aucs.append(r[1])
        return float(np.mean(accs)), float(np.mean(aucs)), p
    except Exception as e:                       # a failing config counts as worst, and is logged
        return -1.0, -1.0, dict(p, error=str(e)[:100])


def tune(name, Xtr, ytr, seed, protocol="cv", Xval=None, yval=None, folds=5, n_iter=60, log_path=None, n_jobs=1, run=""):
    from joblib import Parallel, delayed
    cfgs = configs(name, n_iter)
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(Xtr, ytr)) if protocol == "cv" else None
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs)(delayed(_eval_cfg)(name, p, Xtr, ytr, splits, Xval, yval, seed) for p in cfgs)
    rows = [dict(model=name, seed=seed, run=run, protocol=protocol, cfg_idx=i, params=json.dumps(r[2], default=str),
                 val_acc=r[0], val_auc=r[1]) for i, r in enumerate(res)]
    df = pd.DataFrame(rows)
    order = df.sort_values(["val_acc", "val_auc", "cfg_idx"], ascending=[False, False, True])
    best_idx = int(order.iloc[0].cfg_idx)
    df["selected"] = df.cfg_idx == best_idx
    df["tune_seconds_total"] = time.time() - t0
    if log_path:
        df.to_csv(log_path, mode="a", header=not __import__("os").path.exists(log_path), index=False)
    return cfgs[best_idx], df


def final_eval(name, params, Xtr, ytr, Xte, yte, seed, return_scores=False):
    """Single test evaluation with the already-selected config."""
    Xtr_s, Xte_s = standardize(Xtr, Xte)
    m = make(name, params, seed)
    t0 = time.time(); m.fit(Xtr_s, ytr); tt = time.time() - t0
    t0 = time.time(); pred = m.predict(Xte_s); s = m.decision_function(Xte_s); it = time.time() - t0
    out = compute_metrics(yte, pred, s, train_time=tt, infer_time=it)
    if return_scores: out["_score"], out["_pred"] = np.asarray(s), np.asarray(pred)
    return out


# Pre-registered rule (Step 3c, confirmed by user): final "RFRKM" = RFRKM or RFRKM-scaled, chosen on VALIDATION data only.
TIE_TOL = 0.005   # 0.5 accuracy points (val_acc is stored as a fraction)

def select_final_rfrkm(sel_plain, sel_scaled):
    """sel_* = the selected row (val_acc, val_auc) of each variant's tuning log. Returns 'RFRKM' or 'RFRKM-scaled'.
    Higher mean validation accuracy wins; if the accuracies differ by <= 0.5 points, higher validation ROC-AUC wins;
    exact tie on both -> the original (unscaled) RFRKM. Test results are never an input."""
    da = sel_scaled["val_acc"] - sel_plain["val_acc"]
    if abs(da) > TIE_TOL:
        return "RFRKM-scaled" if da > 0 else "RFRKM"
    if sel_scaled["val_auc"] != sel_plain["val_auc"]:
        return "RFRKM-scaled" if sel_scaled["val_auc"] > sel_plain["val_auc"] else "RFRKM"
    return "RFRKM"
