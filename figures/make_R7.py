"""R7: Fine-tune loss curves for ResNet-50 and DenseNet-121 (paper protocol, seed 0)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

    for ax, (bb, title) in zip(axes, [('resnet50', 'ResNet-50'), ('densenet121', 'DenseNet-121')]):
        csv = os.path.join(ROOT, 'results', f'finetune_log_{bb}_paper_seed0.csv')
        df = pd.read_csv(csv)
        ax.plot(df['epoch'], df['train_loss'], label='Training loss', color='#2471A3', linewidth=1.3)
        ax.plot(df['epoch'], df['val_loss'], label='Validation loss', color='#E67E22',
                linewidth=1.3, linestyle='--')
        ax.set_xlabel('Epoch', fontsize=9)
        ax.set_ylabel('Loss', fontsize=9)
        ax.set_title(f'({chr(97 + list(axes).index(ax))}) {title}', fontsize=9, fontfamily='serif')
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7.5, framealpha=0.7)
        ax.grid(linestyle='--', alpha=0.4, linewidth=0.6)

    fig.suptitle(
        'Training and Validation Loss — Fine-tuned Backbones (Paper Protocol, Seed 0)\n'
        'Note: RFRKM uses a closed-form solution; no loss curve applies to it.',
        fontsize=9, fontfamily='serif', fontweight='bold')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R7_loss_curves.png')
    out_pdf = os.path.join(HERE, 'R7_loss_curves.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R7 saved: {out_png}')

if __name__ == '__main__':
    make()
