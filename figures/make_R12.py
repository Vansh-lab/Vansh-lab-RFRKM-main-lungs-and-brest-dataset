"""R12: Confusion matrix for Lung RFRKM-final (DenseNet-121), 3 seeds."""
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

    choice = pd.read_csv(os.path.join(ROOT, 'results', 'Lung_rfrkm_choice.csv'))
    frozen = pd.read_csv(os.path.join(ROOT, 'results', 'Lung_frozen_densenet121.csv'))

    # Map run -> picked model variant
    run_to_variant = dict(zip(choice['run'], choice['picked']))

    seeds = ['split42', 'split70', 'split165']
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5))
    fig.suptitle('Confusion Matrices — Lung RFRKM-final, DenseNet-121 (3 Seeds)',
                 fontsize=10, fontweight='bold', fontfamily='serif')

    for ax, run in zip(axes, seeds):
        variant = run_to_variant.get(run, 'RFRKM')
        row = frozen[(frozen['run'] == run) & (frozen['model'] == variant)]
        if row.empty:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9)
            continue
        tp = int(row['tp'].iloc[0])
        tn = int(row['tn'].iloc[0])
        fp = int(row['fp'].iloc[0])
        fn = int(row['fn'].iloc[0])
        cm = np.array([[tn, fp], [fn, tp]])
        sens = tp / (tp + fn) * 100
        spec = tn / (tn + fp) * 100

        im = ax.imshow(cm, cmap='Blues', vmin=0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Non-\ncancerous', 'Cancerous'], fontsize=8)
        ax.set_yticklabels(['Non-\ncancerous', 'Cancerous'], fontsize=8)
        ax.set_xlabel('Predicted', fontsize=8.5)
        ax.set_ylabel('True', fontsize=8.5)
        seed_num = run.replace('split', 'Seed ')
        acc = (tp + tn) / (tp + tn + fp + fn) * 100
        ax.set_title(f'{seed_num} ({variant})\nAcc={acc:.2f}%', fontsize=8, fontfamily='serif')

        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                total = cm[r, :].sum()
                pct = val / total * 100
                ax.text(c, r, f'{val}\n({pct:.1f}%)',
                        ha='center', va='center', fontsize=8,
                        color='white' if val > cm.max() * 0.6 else 'black',
                        fontfamily='serif')

        ax.text(0.5, -0.38, f'Sens={sens:.2f}%  Spec={spec:.2f}%',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=7.5, fontstyle='italic', fontfamily='serif')

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)
    out_png = os.path.join(HERE, 'R12_confusion.png')
    out_pdf = os.path.join(HERE, 'R12_confusion.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R12 saved: {out_png}')

if __name__ == '__main__':
    make()
