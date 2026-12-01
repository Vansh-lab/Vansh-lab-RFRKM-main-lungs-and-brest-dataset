"""R16: Backbone comparison bars — Accuracy, F1, MCC, Specificity (2×2) for RFRKM-final."""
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

    df = pd.read_csv(os.path.join(ROOT, 'results', 'BI_summary.csv'))
    df = df[(df['model'] == 'RFRKM-final') & (df['protocol'] == 'paper')]

    backbones = ['resnet50', 'densenet121', 'efficientnet_b0']
    bb_labels = ['ResNet-50', 'DenseNet-121', 'EfficientNet-B0']
    metrics = [
        ('accuracy', 'Accuracy (%)'),
        ('f1', 'F1 (%)'),
        ('mcc', 'MCC'),
        ('specificity', 'Specificity (%)')
    ]
    colors = ['#5B9BD5', '#CC2222', '#70AD47']

    x = np.arange(len(backbones))
    width = 0.6

    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    fig.suptitle('Backbone Comparison — RFRKM-final, BI Dataset (Paper Protocol, 5 Seeds)',
                 fontsize=10, fontweight='bold', fontfamily='serif')

    for idx, (metric, ylabel) in enumerate(metrics):
        ax = axes[idx // 2][idx % 2]
        vals, stds = [], []
        for bb in backbones:
            row = df[df['backbone'] == bb]
            if row.empty:
                vals.append(0)
                stds.append(0)
            else:
                vals.append(float(row[metric + '_mean'].iloc[0]))
                stds.append(float(row[metric + '_std'].iloc[0]))

        for bi, (v, s) in enumerate(zip(vals, stds)):
            ax.bar(bi, v, width, yerr=s, color=colors[bi], alpha=0.85,
                   capsize=4, error_kw={'linewidth': 0.9}, label=bb_labels[bi])

        ax.set_xticks(x)
        ax.set_xticklabels(bb_labels, fontsize=7.5, rotation=10)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(ylabel.split(' ')[0], fontsize=9, fontfamily='serif')
        ax.tick_params(labelsize=8)
        ax.grid(axis='y', linestyle='--', alpha=0.4, linewidth=0.6)
        # metric-aware ylim: MCC is [-1, 1], others are %
        if metric == 'mcc':
            vmin = max(-1.0, min(vals) - max(stds) * 2 - 0.05)
            vmax = min(1.05, max(vals) + max(stds) * 2 + 0.05)
        else:
            vmin = max(0, min(vals) - max(stds) * 2 - 1)
            vmax = min(100, max(vals) + max(stds) * 2 + 1)
        ax.set_ylim(vmin, vmax)

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R16_backbone_bars.png')
    out_pdf = os.path.join(HERE, 'R16_backbone_bars.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R16 saved: {out_png}')

if __name__ == '__main__':
    make()
