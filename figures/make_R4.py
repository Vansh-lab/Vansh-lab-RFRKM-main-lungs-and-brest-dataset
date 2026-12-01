"""R4: BreakHis per-magnification grouped bars (Accuracy, F1, Precision, Recall)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    df = pd.read_csv(os.path.join(ROOT, 'results', 'BreakHis_summary.csv'))
    df = df[(df['protocol'] == 'patient') & (df['model'] == 'RFRKM-final')]

    mags = ['40X', '100X', '200X', '400X']
    backbones = ['resnet50', 'densenet121', 'efficientnet_b0']
    bb_labels = {'resnet50': 'ResNet-50', 'densenet121': 'DenseNet-121', 'efficientnet_b0': 'EfficientNet-B0'}
    metrics = [('accuracy', 'Accuracy (%)'), ('f1', 'F1 (%)'), ('precision', 'Precision (%)'), ('recall', 'Recall (%)')]

    colors = ['#5B9BD5', '#CC2222', '#70AD47']
    x = np.arange(len(metrics))
    width = 0.25

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharey=False)
    fig.suptitle('BreakHis Per-magnification Performance (RFRKM-final, Patient Protocol)',
                 fontsize=10, fontweight='bold', fontfamily='serif')

    for idx, mag in enumerate(mags):
        ax = axes[idx // 2][idx % 2]
        sub = df[df['mag'] == mag]

        for bi, bb in enumerate(backbones):
            row = sub[sub['backbone'] == bb]
            if row.empty:
                vals = [0, 0, 0, 0]
                stds = [0, 0, 0, 0]
            else:
                vals = [float(row[m + '_mean'].iloc[0]) for m, _ in metrics]
                stds = [float(row[m + '_std'].iloc[0]) for m, _ in metrics]
            offset = (bi - 1) * width
            bars = ax.bar(x + offset, vals, width, yerr=stds,
                          label=bb_labels[bb], color=colors[bi], alpha=0.85,
                          capsize=3, error_kw={'linewidth': 0.8})

        ax.set_title(f'{mag}', fontsize=9, fontfamily='serif')
        ax.set_xticks(x)
        ax.set_xticklabels([m[1].split(' ')[0] for m in metrics], fontsize=8)
        ax.set_ylabel('%', fontsize=8)
        ax.set_ylim(60, 105)
        ax.yaxis.set_tick_params(labelsize=8)
        ax.grid(axis='y', linestyle='--', alpha=0.4, linewidth=0.6)
        if idx == 0:
            ax.legend(fontsize=7, framealpha=0.7)

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R4_breakhis_mag.png')
    out_pdf = os.path.join(HERE, 'R4_breakhis_mag.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R4 saved: {out_png}')

if __name__ == '__main__':
    make()
