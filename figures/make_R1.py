"""R1: RFRKM Pipeline Flowchart."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

HERE = os.path.dirname(os.path.abspath(__file__))

def make():
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 6)
    ax.axis('off')

    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    def box(x, y, w, h, label, color, fs=8.5, style='round,pad=0.1'):
        patch = FancyBboxPatch((x - w/2, y - h/2), w, h,
                               boxstyle=style, facecolor=color,
                               edgecolor='#444444', linewidth=1.0, zorder=3)
        ax.add_patch(patch)
        ax.text(x, y, label, ha='center', va='center', fontsize=fs,
                fontfamily='serif', zorder=4, wrap=True,
                multialignment='center')

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='->', color='#333333', lw=1.2),
                    zorder=2)

    # Nodes
    box(1.4, 3.0, 2.2, 1.0, 'Dataset\n(BI / BreakHis\n/ Lung)', '#AED6F1', fs=7.5)
    # Dashed split box
    split_rect = mpatches.FancyBboxPatch((3.0, 1.9), 3.5, 2.2,
                                          boxstyle='round,pad=0.1',
                                          facecolor='#EBF5FB', edgecolor='#666', linewidth=1.0,
                                          linestyle='dashed', zorder=1)
    ax.add_patch(split_rect)
    ax.text(4.75, 4.3, 'Data Split', ha='center', va='center', fontsize=7,
            fontstyle='italic', fontfamily='serif', color='#555')
    box(4.0, 3.4, 1.8, 0.7, 'Train + Val\nSplit', '#D6EAF8', fs=7)
    box(6.0, 3.4, 1.7, 0.7, 'Test\nSplit', '#D6EAF8', fs=7)

    box(8.2, 3.0, 2.0, 0.9, 'Preprocessing\n(resize 256 → crop\n224, normalise)', '#FFF9C4', fs=7)
    box(10.8, 3.0, 2.2, 0.9, 'Frozen\nBackbone\n(ResNet/DenseNet\n/EffNet)', '#FFF9C4', fs=7)
    box(13.5, 3.0, 2.2, 0.9, 'RFRKM\nClosed-form β\n= (K/C+c₁I)⁻¹Y', '#FADBD8', fs=7)
    box(16.2, 4.0, 2.2, 0.75, 'Benign', '#D5F5E3', fs=8)
    box(16.2, 2.0, 2.2, 0.75, 'Malignant', '#FDECEA', fs=8)
    # Evaluation box below
    box(13.5, 1.0, 4.5, 0.75, 'Evaluation: Acc · Prec · Rec · F1 · AUC · MCC', '#E8DAEF', fs=7.5)

    # Arrows
    arrow(2.5, 3.0, 3.0, 3.4)   # dataset to train split
    arrow(2.5, 3.0, 4.6, 3.4)   # dataset to test split (goes to right box inside dashed)
    arrow(6.5, 3.4, 7.2, 3.0)   # split to preprocessing
    arrow(9.2, 3.0, 9.7, 3.0)
    arrow(11.9, 3.0, 12.4, 3.0)
    arrow(14.6, 3.35, 15.1, 3.65)  # RFRKM to benign
    arrow(14.6, 2.65, 15.1, 2.35)  # RFRKM to malignant
    arrow(13.5, 2.55, 13.5, 1.38)  # RFRKM to eval

    # Title
    ax.text(9, 5.5, 'RFRKM Medical Image Classification Pipeline',
            ha='center', va='center', fontsize=10, fontweight='bold', fontfamily='serif')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R1_pipeline.png')
    out_pdf = os.path.join(HERE, 'R1_pipeline.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R1 saved: {out_png}')

if __name__ == '__main__':
    make()
