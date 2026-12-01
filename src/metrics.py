"""Binary metrics. Positive class = malignant / cancerous = label 1; negative = benign / non-cancerous = 0.
Percent-valued metrics (x100) follow RVFL_RKM.Evaluate; MCC, AUC, PR-AUC are in [0,1].
PR-AUC = average precision (sklearn.average_precision_score). Log-loss is skipped (RFRKM scores are not probabilities).
Times (training/inference) are measured by the caller and passed in."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve


def confusion(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def compute_metrics(y_true, y_pred, score=None, train_time=np.nan, infer_time=np.nan):
    tp, tn, fp, fn = confusion(y_true, y_pred)
    P, N = tp + fn, tn + fp
    tpr = tp / P if P else 0.0
    tnr = tn / N if N else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * tpr / (prec + tpr) if (prec + tpr) else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    out = dict(
        accuracy=100 * (tp + tn) / (P + N), balanced_acc=100 * (tpr + tnr) / 2,
        precision=100 * prec, recall=100 * tpr, sensitivity=100 * tpr, specificity=100 * tnr,
        f1=100 * f1, gmean=100 * np.sqrt(tpr * tnr), mcc=mcc,
        roc_auc=np.nan, pr_auc=np.nan, tp=tp, tn=tn, fp=fp, fn=fn,
        train_time=train_time, infer_time=infer_time)
    if score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, score)
        out["pr_auc"] = average_precision_score(y_true, score)
    return out


def curves(y_true, score):
    """Raw curve points for figures."""
    fpr, tpr, _ = roc_curve(y_true, score)
    p, r, _ = precision_recall_curve(y_true, score)
    return dict(fpr=fpr, tpr=tpr, precision=p, recall=r)
