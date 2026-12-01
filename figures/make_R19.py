"""R19: Sensitivity heatmaps — C×sigma val_acc, val_AUC, C*c1 effect, training-size placeholder."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    df = pd.read_csv(os.path.join(ROOT, 'results', 'tuning_BI_paper_resnet50.csv'))
    rfrkm = df[df['model'] == 'RFRKM'].copy()

    def parse(p):
        try: return json.loads(p)
        except: return {}

    rfrkm['_params'] = rfrkm['params'].apply(parse)
    rfrkm['C'] = rfrkm['_params'].apply(lambda p: p.get('C', np.nan))
    rfrkm['sig'] = rfrkm['_params'].apply(lambda p: p.get('sig', np.nan))
    rfrkm['c1'] = rfrkm['_params'].apply(lambda p: p.get('c1', np.nan))
    rfrkm['Cc1'] = rfrkm['C'] * rfrkm['c1']

    # Pivot: mean val_acc over seeds for C × sig
    pivot_acc = rfrkm.groupby(['C', 'sig'])['val_acc'].mean().unstack(fill_value=np.nan)
    pivot_auc = rfrkm.groupby(['C', 'sig'])['val_auc'].mean().unstack(fill_value=np.nan)

    # C*c1 effect: mean val_acc vs log(C*c1)
    cc1_df = rfrkm.dropna(subset=['Cc1']).copy()
    cc1_df = cc1_df[cc1_df['Cc1'] > 0]
    cc1_grouped = cc1_df.groupby('Cc1')['val_acc'].agg(['mean', 'std']).reset_index()
    cc1_grouped = cc1_grouped.sort_values('Cc1')

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    fig.suptitle('Hyperparameter Sensitivity — RFRKM on BI Dataset (ResNet-50, Paper Protocol)',
                 fontsize=10, fontweight='bold', fontfamily='serif')

    # (a) val_acc heatmap
    ax = axes[0][0]
    if not pivot_acc.empty:
        C_vals = [np.log10(c) for c in pivot_acc.index]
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
                        (cc1_grouped['mean'] - cc1_grouped['std']) * 100,
                        (cc1_grouped['mean'] + cc1_grouped['std']) * 100,
                        alpha=0.2, color='#2471A3')
        ax.set_xlabel('C × c₁ (regularisation)', fontsize=8.5)
        ax.set_ylabel('Val Accuracy (%)', fontsize=8.5)
        ax.set_title('(c) Effect of Regularisation (C×c₁)', fontsize=9, fontfamily='serif')
        ax.tick_params(labelsize=8)
        ax.grid(linestyle='--', alpha=0.4, linewidth=0.6)
    else:
        ax.text(0.5, 0.5, 'No C×c₁ data', ha='center', va='center', transform=ax.transAxes)

    # (d) Training-set size placeholder
    ax = axes[1][1]
    ax.set_facecolor('#F8F9FA')
    ax.text(0.5, 0.6, '(d) Training-set Size Sensitivity',
            ha='center', va='center', transform=ax.transAxes, fontsize=9,
            fontweight='bold', fontfamily='serif')
    ax.text(0.5, 0.35,
            'Not computed — requires re-running\non dataset subsets.\nSee figures/SKIPPED.md.',
            ha='center', va='center', transform=ax.transAxes, fontsize=8,
            fontstyle='italic', fontfamily='serif', color='#777',
            multialignment='center')
    ax.axis('off')

    # Update SKIPPED.md
    skipped_path = os.path.join(HERE, 'SKIPPED.md')
    with open(skipped_path, 'a') as f:
        f.write('\n## R19d: Training-set size sensitivity\n')
        f.write('Panel (d) of R19 not computed — requires re-running on dataset size subsets.\n')
        f.write('All other R19 panels use validation-only tuning data as required.\n')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R19_sensitivity.png')
    out_pdf = os.path.join(HERE, 'R19_sensitivity.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R19 saved: {out_png}')

if __name__ == '__main__':
    make()
