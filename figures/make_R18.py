"""R18: Reported-in-papers vs our-run horizontal bars (BI dataset)."""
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

    reported = pd.read_csv(os.path.join(ROOT, 'results', 'BI_paper_reported.csv'))
    reported = reported[reported['label'] == 'reported_in_paper']

    bi = pd.read_csv(os.path.join(ROOT, 'results', 'BI_summary.csv'))
    our = bi[(bi['protocol'] == 'paper') & (bi['model'] == 'RFRKM-final')].copy()
    bb_labels = {'resnet50': 'RFRKM-final\n(ResNet-50)',
                 'densenet121': 'RFRKM-final\n(DenseNet-121)',
                 'efficientnet_b0': 'RFRKM-final\n(EffNet-B0)'}

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(
        'Accuracy Comparison — BI Dataset\n'
        'Note: Protocols differ — not directly comparable',
        fontsize=10, fontweight='bold', fontfamily='serif')

    # Panel (a): Reported in papers
    ax = axes[0]
    rdf = reported.sort_values('acc_mean', ascending=True)
    colors_rep = ['#5B9BD5'] * len(rdf)
    bars = ax.barh(range(len(rdf)), rdf['acc_mean'], xerr=rdf['acc_std'],
                   color=colors_rep, alpha=0.8, capsize=3,
                   error_kw={'linewidth': 0.8}, height=0.6)
    ax.set_yticks(range(len(rdf)))
    ax.set_yticklabels(rdf['model'], fontsize=8, fontfamily='serif')
    ax.set_xlabel('Accuracy (%)', fontsize=9)
    ax.set_title('(a) Reported in Papers\n(ResQ, Distill-FusionNet; protocol differs)',
                 fontsize=8.5, fontfamily='serif')
    ax.tick_params(labelsize=8)
    ax.set_xlim(60, 105)
    ax.grid(axis='x', linestyle='--', alpha=0.4, linewidth=0.6)
    ax.axvline(90, color='#888', lw=0.8, linestyle=':')

    # Panel (b): Our run
    ax2 = axes[1]
    our_data = []
    for bb, lbl in bb_labels.items():
        row = our[our['backbone'] == bb]
        if not row.empty:
            our_data.append((lbl, float(row['accuracy_mean'].iloc[0]),
                             float(row['accuracy_std'].iloc[0])))
    our_data.sort(key=lambda x: x[1])

    lbls = [d[0] for d in our_data]
    vals = [d[1] for d in our_data]
    stds = [d[2] for d in our_data]
    bar_colors = ['#CC2222' if 'DenseNet' in l else '#5B9BD5' for l in lbls]

    ax2.barh(range(len(lbls)), vals, xerr=stds, color=bar_colors, alpha=0.85,
             capsize=3, error_kw={'linewidth': 0.8}, height=0.6)
    ax2.set_yticks(range(len(lbls)))
    ax2.set_yticklabels(lbls, fontsize=8, fontfamily='serif')
    ax2.set_xlabel('Accuracy (%)', fontsize=9)
    ax2.set_title('(b) Our Run — RFRKM-final\n(paper protocol, 5 seeds)',
                  fontsize=8.5, fontfamily='serif')
    ax2.tick_params(labelsize=8)
    ax2.set_xlim(60, 105)
    ax2.grid(axis='x', linestyle='--', alpha=0.4, linewidth=0.6)

    for ax in axes:
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R18_comparison.png')
    out_pdf = os.path.join(HERE, 'R18_comparison.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R18 saved: {out_png}')

if __name__ == '__main__':
    make()
