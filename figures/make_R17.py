"""R17: Accuracy vs fit-time (log) and vs parameters (log), 10 models, RFRKM highlighted."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    timing = pd.read_csv(os.path.join(ROOT, 'results', 'timing_models.csv'))
    bi = pd.read_csv(os.path.join(ROOT, 'results', 'BI_summary.csv'))
    bi_paper_res = bi[(bi['protocol'] == 'paper') & (bi['backbone'] == 'resnet50')]

    # Merge timing (resnet50) with BI paper results
    timing_res = timing[timing['backbone'] == 'resnet50'].copy()
    merged = timing_res.merge(
        bi_paper_res[['model', 'accuracy_mean', 'accuracy_std']],
        on='model', how='inner'
    )

    # For RFRKM-final use RFRKM row (best variant)
    rfrkm_row = merged[merged['model'].isin(['RFRKM', 'RFRKM-scaled'])].copy()
    if not rfrkm_row.empty:
        # pick the one with higher accuracy
        rfrkm_best = rfrkm_row.loc[rfrkm_row['accuracy_mean'].idxmax()].copy()
        rfrkm_best['model'] = 'RFRKM-final'
        merged = pd.concat([merged, rfrkm_best.to_frame().T], ignore_index=True)

    # Remove raw RFRKM/RFRKM-scaled to avoid clutter
    plot_df = merged[~merged['model'].isin(['RFRKM', 'RFRKM-scaled'])].copy()
    plot_df['fit_s_median'] = pd.to_numeric(plot_df['fit_s_median'], errors='coerce')
    plot_df['accuracy_mean'] = pd.to_numeric(plot_df['accuracy_mean'], errors='coerce')
    plot_df['params_kept_at_inference'] = pd.to_numeric(plot_df['params_kept_at_inference'], errors='coerce')
    plot_df = plot_df.dropna(subset=['fit_s_median', 'accuracy_mean'])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    fig.suptitle('Efficiency Analysis — RFRKM-final vs Baselines (ResNet-50 features, BI Dataset)',
                 fontsize=9.5, fontweight='bold', fontfamily='serif')

    # Manual y-offsets to avoid overlapping labels (positive=above, negative=below)
    _label_offsets = {
        'RFRKM-final': 0.55,
        'LogReg':      -0.55,
        'SVM-RBF':      0.45,
        'SVM-Linear':  -0.45,
        'KNN':          0.35,
        'GaussianNB':  -0.35,
        'RandomForest': 0.45,
        'GradBoost':   -0.45,
        'AdaBoost':     0.35,
        'DecisionTree': -0.35,
    }

    for ax, (xcol, xlabel) in zip(axes, [
        ('fit_s_median', 'Fit time (s, log scale)'),
        ('params_kept_at_inference', 'Parameters kept (log scale)')
    ]):
        for _, row in plot_df.iterrows():
            is_rf = row['model'] == 'RFRKM-final'
            x_val = float(row[xcol]) if pd.notna(row[xcol]) else 0.001
            y_val = float(row['accuracy_mean'])
            ax.scatter(x_val, y_val,
                       s=120 if is_rf else 60,
                       color='#CC2222' if is_rf else '#5B9BD5',
                       zorder=4 if is_rf else 3,
                       alpha=0.9, edgecolors='white', linewidths=0.5)
            offset = _label_offsets.get(row['model'], 0.3 if is_rf else -0.3)
            va = 'bottom' if offset > 0 else 'top'
            ax.annotate(row['model'], (x_val, y_val + offset),
                        fontsize=6.5, fontfamily='serif', ha='center', va=va,
                        color='#CC2222' if is_rf else '#333')

        ax.set_xscale('log')
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_ylabel('Accuracy (%)', fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.grid(linestyle='--', alpha=0.4, linewidth=0.6)

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R17_efficiency.png')
    out_pdf = os.path.join(HERE, 'R17_efficiency.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R17 saved: {out_png}')

if __name__ == '__main__':
    make()
