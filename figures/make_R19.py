"""R19: Sensitivity heatmaps — C×sigma val_acc, val_AUC, C*c1 effect, training-size sensitivity."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


# ---------------------------------------------------------------------------
# Panel (d) helpers
# ---------------------------------------------------------------------------

def _rfrkm_kernel(X, Xref, sig):
    """RBF(X, Xref) + X @ Xref.T  (RFRKM kernel)."""
    # RBF
    X2 = np.sum(X**2, axis=1, keepdims=True)
    Xr2 = np.sum(Xref**2, axis=1, keepdims=True)
    sq = X2 + Xr2.T - 2 * X @ Xref.T
    sq = np.maximum(sq, 0.0)
    K_rbf = np.exp(-sq / (2 * sig**2))
    # linear
    K_lin = X @ Xref.T
    return K_rbf + K_lin


def _fit_rfrkm_scaled(X_tr, y_tr, C, sig, c1):
    """Fit RFRKM-scaled; return (beta, X_tr, sig)."""
    n = len(y_tr)
    # feature-scale (zero-mean, unit-std on train)
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0) + 1e-8
    X_sc = (X_tr - mu) / sd
    K = _rfrkm_kernel(X_sc, X_sc, sig)
    Y = np.where(y_tr == 1, 1.0, -1.0)
    reg = np.eye(n) * (1.0 / C + c1)
    beta = np.linalg.solve(K / C + reg, Y)
    return beta, mu, sd, X_sc, sig


def _predict_rfrkm_scaled(X_te, beta, mu, sd, X_tr_sc, sig):
    X_sc = (X_te - mu) / sd
    K = _rfrkm_kernel(X_sc, X_tr_sc, sig)
    scores = K @ beta
    return (scores > 0).astype(int)


def _run_trainsize_experiment():
    """Run training-size sensitivity; return DataFrame."""
    cache = os.path.join(ROOT, 'results', 'trainsize_sensitivity.csv')
    if os.path.exists(cache):
        return pd.read_csv(cache)

    from sklearn.svm import SVC
    from sklearn.model_selection import StratifiedShuffleSplit

    X_tr = np.load(os.path.join(ROOT, 'features', 'BI_densenet121_train.npy'))
    y_tr = np.load(os.path.join(ROOT, 'features', 'BI_densenet121_train_labels.npy'))
    X_te = np.load(os.path.join(ROOT, 'features', 'BI_densenet121_test.npy'))
    y_te = np.load(os.path.join(ROOT, 'features', 'BI_densenet121_test_labels.npy'))

    # Best hyperparams selected on FULL train/val (seed-specific, frozen — no re-tuning)
    rfrkm_params = {
        0: {"sig": 0.125, "c1": 100.0,  "C": 0.001},
        1: {"sig": 0.5,   "c1": 1.0,    "C": 1.0},
        2: {"sig": 0.125, "c1": 100.0,  "C": 0.001},
        3: {"sig": 0.125, "c1": 1e-5,   "C": 0.0001},
        4: {"sig": 0.5,   "c1": 0.001,  "C": 0.1},
    }
    svm_params = {
        0: {"C": 25.489,    "gamma": 9.500e-4},
        1: {"C": 6.436,     "gamma": 1.981e-4},
        2: {"C": 81.913,    "gamma": 3.682e-4},
        3: {"C": 76.590,    "gamma": 8.093e-4},
        4: {"C": 4701.441,  "gamma": 4.636e-4},
    }

    fractions = [0.10, 0.25, 0.50, 0.75, 1.00]
    seeds = [0, 1, 2, 3, 4]
    rows = []

    for seed in seeds:
        rng = np.random.RandomState(seed)
        rp = rfrkm_params[seed]
        sp = svm_params[seed]
        for frac in fractions:
            # Stratified subsample of train set
            if frac >= 1.0:
                idx = np.arange(len(y_tr))
            else:
                sss = StratifiedShuffleSplit(
                    n_splits=1,
                    train_size=frac,
                    random_state=rng.randint(0, 2**31 - 1)
                )
                idx, _ = next(sss.split(X_tr, y_tr))

            Xs, ys = X_tr[idx], y_tr[idx]

            # RFRKM-scaled
            beta, mu, sd, Xs_sc, sig = _fit_rfrkm_scaled(
                Xs, ys, C=rp['C'], sig=rp['sig'], c1=rp['c1'])
            pred_rf = _predict_rfrkm_scaled(X_te, beta, mu, sd, Xs_sc, sig)
            acc_rf = np.mean(pred_rf == y_te)

            # SVM-RBF — same hypers, no re-tuning
            clf = SVC(C=sp['C'], gamma=sp['gamma'], kernel='rbf')
            clf.fit(Xs, ys)
            acc_svm = np.mean(clf.predict(X_te) == y_te)

            rows.append({
                'seed': seed,
                'fraction': frac,
                'n_train': len(ys),
                'rfrkm_acc': acc_rf,
                'svm_acc': acc_svm,
            })
            print(f"  seed={seed} frac={frac:.0%} n={len(ys):3d} "
                  f"RFRKM={acc_rf:.3f} SVM={acc_svm:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


# ---------------------------------------------------------------------------
# Main figure
# ---------------------------------------------------------------------------

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    # --- load tuning data for panels a/b/c ---
    df = pd.read_csv(os.path.join(ROOT, 'results', 'tuning_BI_paper_resnet50.csv'))
    rfrkm = df[df['model'] == 'RFRKM'].copy()

    def parse(p):
        try: return json.loads(p)
        except: return {}

    rfrkm['_params'] = rfrkm['params'].apply(parse)
    rfrkm['C']   = rfrkm['_params'].apply(lambda p: p.get('C',   np.nan))
    rfrkm['sig'] = rfrkm['_params'].apply(lambda p: p.get('sig', np.nan))
    rfrkm['c1']  = rfrkm['_params'].apply(lambda p: p.get('c1',  np.nan))
    rfrkm['Cc1'] = rfrkm['C'] * rfrkm['c1']

    pivot_acc = rfrkm.groupby(['C', 'sig'])['val_acc'].mean().unstack(fill_value=np.nan)
    pivot_auc = rfrkm.groupby(['C', 'sig'])['val_auc'].mean().unstack(fill_value=np.nan)
    cc1_df = rfrkm.dropna(subset=['Cc1']).copy()
    cc1_df = cc1_df[cc1_df['Cc1'] > 0]
    cc1_grouped = cc1_df.groupby('Cc1')['val_acc'].agg(['mean', 'std']).reset_index()
    cc1_grouped = cc1_grouped.sort_values('Cc1')

    # --- panel (d): run / load training-size experiment ---
    print("Running training-size sensitivity experiment...")
    ts_df = _run_trainsize_experiment()
    agg = ts_df.groupby('fraction').agg(
        rfrkm_mean=('rfrkm_acc', 'mean'),
        rfrkm_std=('rfrkm_acc', 'std'),
        svm_mean=('svm_acc', 'mean'),
        svm_std=('svm_acc', 'std'),
        n_train=('n_train', 'mean'),
    ).reset_index()

    # --- figure layout ---
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    fig.suptitle(
        'Hyperparameter Sensitivity — RFRKM on BI Dataset (ResNet-50, Paper Protocol)',
        fontsize=10, fontweight='bold', fontfamily='serif')

    # (a) val_acc heatmap
    ax = axes[0][0]
    if not pivot_acc.empty:
        C_vals   = [np.log10(c) for c in pivot_acc.index]
        sig_vals = [np.log10(s) for s in pivot_acc.columns]
        im = ax.imshow(pivot_acc.values * 100, aspect='auto', cmap='YlOrRd',
                       origin='lower', vmin=70, vmax=100)
        ax.set_xticks(range(len(sig_vals)))
        ax.set_xticklabels([f'{v:.1f}' for v in sig_vals], fontsize=6.5, rotation=45)
        ax.set_yticks(range(len(C_vals)))
        ax.set_yticklabels([f'{v:.1f}' for v in C_vals], fontsize=6.5)
        ax.set_xlabel('log₁₀(σ)', fontsize=8.5)
        ax.set_ylabel('log₁₀(C)', fontsize=8.5)
        ax.set_title('(a) Val Accuracy (%)', fontsize=9, fontfamily='serif')
        plt.colorbar(im, ax=ax, shrink=0.85)
    else:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)

    # (b) val_auc heatmap
    ax = axes[0][1]
    if not pivot_auc.empty:
        im = ax.imshow(pivot_auc.values, aspect='auto', cmap='YlGnBu',
                       origin='lower', vmin=0.7, vmax=1.0)
        ax.set_xticks(range(len(sig_vals)))
        ax.set_xticklabels([f'{v:.1f}' for v in sig_vals], fontsize=6.5, rotation=45)
        ax.set_yticks(range(len(C_vals)))
        ax.set_yticklabels([f'{v:.1f}' for v in C_vals], fontsize=6.5)
        ax.set_xlabel('log₁₀(σ)', fontsize=8.5)
        ax.set_ylabel('log₁₀(C)', fontsize=8.5)
        ax.set_title('(b) Val AUC', fontsize=9, fontfamily='serif')
        plt.colorbar(im, ax=ax, shrink=0.85)
    else:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)

    # (c) C*c1 effect
    ax = axes[1][0]
    if not cc1_grouped.empty:
        ax.semilogx(cc1_grouped['Cc1'], cc1_grouped['mean'] * 100, 'o-',
                    color='#2471A3', linewidth=1.3, markersize=4)
        ax.fill_between(cc1_grouped['Cc1'],
                        (cc1_grouped['mean'] - cc1_grouped['std'].fillna(0)) * 100,
                        (cc1_grouped['mean'] + cc1_grouped['std'].fillna(0)) * 100,
                        alpha=0.2, color='#2471A3')
        ax.set_xlabel('C × c₁ (regularisation)', fontsize=8.5)
        ax.set_ylabel('Val Accuracy (%)', fontsize=8.5)
        ax.set_title('(c) Effect of Regularisation (C×c₁)', fontsize=9, fontfamily='serif')
        ax.tick_params(labelsize=8)
        ax.grid(linestyle='--', alpha=0.4, linewidth=0.6)
    else:
        ax.text(0.5, 0.5, 'No C×c₁ data', ha='center', va='center', transform=ax.transAxes)

    # (d) Training-set size sensitivity — real data
    ax = axes[1][1]
    pct = agg['fraction'] * 100
    ax.errorbar(pct, agg['rfrkm_mean'] * 100, yerr=agg['rfrkm_std'] * 100,
                fmt='o-', color='#C0392B', linewidth=1.4, markersize=5,
                capsize=3, label='RFRKM-final', zorder=3)
    ax.errorbar(pct, agg['svm_mean'] * 100,   yerr=agg['svm_std'] * 100,
                fmt='s--', color='#2471A3', linewidth=1.2, markersize=4,
                capsize=3, label='SVM-RBF', zorder=2)
    ax.set_xlabel('Training subset (%)', fontsize=8.5)
    ax.set_ylabel('Test Accuracy (%)', fontsize=8.5)
    ax.set_title('(d) Training-set Size Sensitivity\n(BI, DenseNet-121, frozen)',
                 fontsize=9, fontfamily='serif')
    ax.set_xticks(pct)
    ax.set_xticklabels([f'{int(p)}%' for p in pct], fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, loc='lower right')
    ax.grid(linestyle='--', alpha=0.4, linewidth=0.6)
    ax.set_ylim(50, 105)

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R19_sensitivity.png')
    out_pdf = os.path.join(HERE, 'R19_sensitivity.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R19 saved: {out_png}')


if __name__ == '__main__':
    make()
