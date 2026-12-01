"""Baselines + search spaces. All models see the SAME standardized features and the SAME budget (N_ITER random configs).

Every model exposes fit(X, y), predict(X), decision_function(X) (positive class = label 1 = malignant/cancerous).
Search spaces: RFRKM uses the grid given by the user for C and c1; sig grid WIDENED from 2^[-4..8] to 2^[-4..14] (Step 3 finding: RBF is ~identity for sig<=64 on 1000+ dim standardized features); baselines get comparable ranges.
Configs are sampled with sklearn ParameterSampler (without replacement for discrete grids) using SEARCH_SEED,
so every model is evaluated on exactly N_ITER configurations and the sets do not depend on the data seed.
"""
import numpy as np
from scipy.stats import loguniform
from sklearn.model_selection import ParameterSampler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from rfrkm import RFRKM, RFRKMScaled, RFRKMKernel

N_ITER = 60
SEARCH_SEED = 12345


class RVFL:
    """Original RVFL: random hidden layer + direct input links + closed-form ridge to targets {-1,+1}.
    W ~ U(-1,1)/sqrt(d) (scaled so activations do not saturate on 1000+ standardized features), b ~ U(-1,1)."""
    def __init__(self, n_hidden=256, activation="sigmoid", lam=1.0, seed=0):
        self.n_hidden, self.activation, self.lam, self.seed = n_hidden, activation, lam, seed

    def _H(self, X):
        Z = X @ self.W_ + self.b_
        if self.activation == "sigmoid": Z = 1 / (1 + np.exp(-np.clip(Z, -50, 50)))
        elif self.activation == "tanh": Z = np.tanh(Z)
        else: Z = np.maximum(Z, 0)
        return np.hstack([X, Z, np.ones((X.shape[0], 1))])

    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)
        self.W_ = rng.uniform(-1, 1, (X.shape[1], self.n_hidden)) / np.sqrt(X.shape[1])
        self.b_ = rng.uniform(-1, 1, self.n_hidden)
        H = self._H(X); t = 2.0 * (np.asarray(y) == 1) - 1.0
        n, p = H.shape
        if n <= p:   # dual form (same ridge solution), cheaper when features > samples
            self.beta_ = H.T @ np.linalg.solve(H @ H.T + self.lam * np.eye(n), t)
        else:
            self.beta_ = np.linalg.solve(H.T @ H + self.lam * np.eye(p), H.T @ t)
        return self

    def decision_function(self, X): return self._H(X) @ self.beta_
    def predict(self, X): return (self.decision_function(X) > 0).astype(int)


class _Proba:
    """Wrap sklearn models without decision_function (RF, KNN): score = P(class 1)."""
    def __init__(self, m): self.m = m
    def fit(self, X, y): self.m.fit(X, y); return self
    def decision_function(self, X): return self.m.predict_proba(X)[:, 1]
    def predict(self, X): return self.m.predict(X)


# name -> (parameter space for ParameterSampler, factory(params, seed))
SPACES = {
    "RFRKM": (dict(C=[10.0 ** e for e in range(-6, 5)], c1=[10.0 ** e for e in range(-6, 3)], sig=[2.0 ** e for e in range(-4, 15)]),
              lambda p, s: RFRKM(**p)),
    "RFRKM-scaled": (dict(C=[10.0 ** e for e in range(-6, 5)], c1=[10.0 ** e for e in range(-6, 3)], sig=[2.0 ** e for e in range(-4, 15)]),
                     lambda p, s: RFRKMScaled(**p)),
    "SVM-RBF": (dict(C=loguniform(1e-2, 1e4), gamma=loguniform(1e-6, 1e-1)),
                lambda p, s: SVC(kernel="rbf", **p)),
    "SVM-linear": (dict(C=loguniform(1e-6, 1e2)),
                   lambda p, s: SVC(kernel="linear", **p)),
    "LogReg": (dict(C=loguniform(1e-6, 1e2)),
               lambda p, s: LogisticRegression(max_iter=5000, **p)),
    "RandomForest": (dict(n_estimators=[100, 200, 300, 500], max_depth=[None, 5, 10, 20, 40],
                          max_features=["sqrt", "log2", 0.1, 0.3], min_samples_leaf=[1, 2, 4]),
                     lambda p, s: _Proba(RandomForestClassifier(random_state=s, n_jobs=1, **p))),
    "KNN": (dict(n_neighbors=list(range(1, 32, 2)), weights=["uniform", "distance"], metric=["euclidean", "manhattan"]),
            lambda p, s: _Proba(KNeighborsClassifier(**p))),
    "Ridge": (dict(alpha=loguniform(1e-3, 1e6)),
              lambda p, s: RidgeClassifier(**p)),
    "RVFL": (dict(n_hidden=[64, 128, 256, 512, 1024, 2048], activation=["sigmoid", "tanh", "relu"], lam=[10.0 ** e for e in range(-6, 5)]),
             lambda p, s: RVFL(seed=s, **p)),
}
MODELS = list(SPACES)          # the 9 main models (ablation variants below are NOT part of MODELS)

# ---- kernel-part ablation variants (Stage 7, same grid, same 60-config budget) ----
_ABL_SPACE = dict(C=[10.0 ** e for e in range(-6, 5)], c1=[10.0 ** e for e in range(-6, 3)], sig=[2.0 ** e for e in range(-4, 15)])
SPACES["RFRKM-rbfonly"] = (_ABL_SPACE, lambda p, s: RFRKMKernel(mode="rbf", scaled=False, **p))
SPACES["RFRKM-rbfonly-scaled"] = (_ABL_SPACE, lambda p, s: RFRKMKernel(mode="rbf", scaled=True, **p))
SPACES["RFRKM-linonly"] = (_ABL_SPACE, lambda p, s: RFRKMKernel(mode="linear", scaled=False, **p))
ABLATION_MODELS = ["RFRKM-rbfonly", "RFRKM-rbfonly-scaled", "RFRKM-linonly"]


def configs(name, n_iter=N_ITER):
    space, _ = SPACES[name]
    return [{k: (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, np.integer) else v)) for k, v in d.items()}
            for d in ParameterSampler(space, n_iter=n_iter, random_state=SEARCH_SEED)]


def make(name, params, seed=0):
    return SPACES[name][1](params, seed)


def describe_spaces():
    rows = []
    for n, (sp, _) in SPACES.items():
        parts = []
        for k, v in sp.items():
            if hasattr(v, "dist"): parts.append(f"{k}: loguniform[{v.args[0]:.0e}, {v.args[1]:.0e}]")
            else: parts.append(f"{k}: {v}")
        rows.append(dict(model=n, space="; ".join(parts), n_configs_evaluated=len(configs(n))))
    return rows
