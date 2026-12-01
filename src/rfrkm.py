"""Clean sklearn-style RFRKM, preserving the math of RFRKM-main/RVFL_RKM.py.

Original math (RVFL_RKM.py):
    K      = RBF(X, X; sig) + X X^T,  RBF(a,b;sig) = exp(-||a-b||^2 / (2*sig))
    beta   = (K / C + c1 * I)^-1 @ Y_onehot          (Y_onehot columns = [label 0, label 1])
    score  = (1 / C) * (RBF(Xt, X; sig) + Xt X^T) @ beta
    label  = argmax(score, axis=1)                    (ties -> column 0)

Allowed changes vs original (and only these):
  1. scipy.linalg.solve(A, Y) instead of inv(A) @ Y   (same solution, better numerics)
  2. arbitrary two labels are mapped to {0,1}; classes_[1] is the positive class
  3. raw scores are returned (decision_function = score[:,1] - score[:,0])
  4. kernel blocks are built row-block-wise into one preallocated matrix (memory only)
Convention: positive class = classes_[1] = malignant / cancerous (label 1).
"""
import time
import numpy as np
from scipy.linalg import solve


def rbf_kernel(A, B, sig):
    """Same formula as calculate_kA in RVFL_RKM.py (sig plays the role of sigma^2)."""
    norm_A = np.linalg.norm(A, axis=1)[:, np.newaxis]
    norm_B = np.linalg.norm(B, axis=1)
    return np.exp(-(1 / (2 * sig)) * (np.power(norm_A, 2) - 2 * np.dot(A, B.T) + np.power(norm_B, 2)))


def combined_kernel(A, B, sig, block=2048):
    """RBF(A,B;sig) + A B^T, computed in row blocks into one preallocated float64 matrix."""
    out = np.empty((A.shape[0], B.shape[0]), dtype=np.float64)
    for i in range(0, A.shape[0], block):
        a = A[i:i + block]
        out[i:i + block] = rbf_kernel(a, B, sig) + np.dot(a, B.T)
    return out


def standardize(X_train, *others, eps_std=1.0):
    """Z-score with TRAIN statistics only. Zero-std columns use std=eps_std (=1) to avoid NaN
    (deviation from main.py, which would divide by 0). Returns (X_train_std, *others_std)."""
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd == 0, eps_std, sd)
    return tuple((X - mu) / sd for X in (X_train,) + others)


class RFRKM:
    def __init__(self, C=1e-5, c1=1e-5, sig=4.0, block=2048):
        self.C, self.c1, self.sig, self.block = C, c1, sig, block

    def fit(self, X, y):
        t0 = time.time()
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(f"RFRKM is binary only, got classes {self.classes_}")
        y01 = (y == self.classes_[1]).astype(int)          # classes_[1] -> 1 (positive)
        Y = np.zeros((len(y01), 2))
        Y[np.arange(len(y01)), y01] = 1.0                  # columns = [class 0, class 1], as one_hot()
        self.X_ = X
        A = combined_kernel(X, X, self.sig, self.block)
        A /= self.C
        A[np.diag_indices_from(A)] += self.c1              # (1/C) K + c1 I
        self.beta_ = solve(A, Y, overwrite_a=True, check_finite=False)
        self.fit_time_ = time.time() - t0
        return self

    def raw_scores(self, X):
        """(n, 2) score matrix = original rawScore."""
        X = np.asarray(X, dtype=np.float64)
        out = np.empty((X.shape[0], 2))
        for i in range(0, X.shape[0], self.block):
            Kt = combined_kernel(X[i:i + self.block], self.X_, self.sig, self.block)
            out[i:i + self.block] = (1 / self.C) * np.dot(Kt, self.beta_)
        return out

    def decision_function(self, X):
        """score[:,1] - score[:,0]; > 0 means positive class (classes_[1]). Used for ROC/PR-AUC."""
        s = self.raw_scores(X)
        return s[:, 1] - s[:, 0]

    def predict(self, X):
        t0 = time.time()
        idx = np.argmax(self.raw_scores(X), axis=1)        # ties -> class 0, like the original
        self.predict_time_ = time.time() - t0
        return self.classes_[idx]

    def predict_proba_like(self, X):
        """NOT calibrated probabilities: softmax over raw scores, only a monotone score in [0,1]."""
        s = self.raw_scores(X)
        s = s - s.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=1, keepdims=True)


class RFRKMScaled(RFRKM):
    """RFRKM on features multiplied by 1/sqrt(d) (d = number of features). Same math, same solver; only the input scale changes,
    so that the linear term X X^T (diag ~ 1 for standardized X) and the RBF term (values in [0,1]) have comparable size.
    Not part of the original RFRKM code: reported as a separate, labelled variant ("RFRKM-scaled")."""
    def fit(self, X, y):
        self.scale_ = 1.0 / np.sqrt(np.asarray(X).shape[1])
        return super().fit(np.asarray(X, dtype=np.float64) * self.scale_, y)

    def raw_scores(self, X):
        return super().raw_scores(np.asarray(X, dtype=np.float64) * self.scale_)


class RFRKMKernel(RFRKM):
    """Ablation: kernel = RBF only, linear (X X^T) only, or the sum (original). scaled=True multiplies features by 1/sqrt(d) first.
    mode='sum' reproduces RFRKM / RFRKMScaled exactly. Everything else (solver, label mapping, scores) is inherited."""
    def __init__(self, C=1e-5, c1=1e-5, sig=4.0, block=2048, mode="sum", scaled=False):
        super().__init__(C, c1, sig, block); self.mode, self.scaled = mode, scaled

    def _k(self, A, B):
        out = np.empty((A.shape[0], B.shape[0]), dtype=np.float64)
        for i in range(0, A.shape[0], self.block):
            a = A[i:i + self.block]
            out[i:i + self.block] = ((rbf_kernel(a, B, self.sig) if self.mode in ("rbf", "sum") else 0.0) + (np.dot(a, B.T) if self.mode in ("linear", "sum") else 0.0))
        return out

    def fit(self, X, y):
        t0 = time.time(); X = np.asarray(X, dtype=np.float64)
        if self.scaled: self.scale_ = 1.0 / np.sqrt(X.shape[1]); X = X * self.scale_
        y = np.asarray(y); self.classes_ = np.unique(y)
        if len(self.classes_) != 2: raise ValueError("binary only")
        y01 = (y == self.classes_[1]).astype(int); Y = np.zeros((len(y01), 2)); Y[np.arange(len(y01)), y01] = 1.0
        self.X_ = X; A = self._k(X, X); A /= self.C; A[np.diag_indices_from(A)] += self.c1
        self.beta_ = solve(A, Y, overwrite_a=True, check_finite=False); self.fit_time_ = time.time() - t0
        return self

    def raw_scores(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.scaled: X = X * self.scale_
        out = np.empty((X.shape[0], 2))
        for i in range(0, X.shape[0], self.block): out[i:i + self.block] = (1 / self.C) * np.dot(self._k(X[i:i + self.block], self.X_), self.beta_)
        return out
