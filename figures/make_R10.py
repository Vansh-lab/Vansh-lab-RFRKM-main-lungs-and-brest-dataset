"""R10: RFRKM Architecture Diagram."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os

HERE = os.path.dirname(os.path.abspath(__file__))

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 5.5)
    ax.axis('off')

    def box(x, y, w, h, label, color, fs=8, ls='solid'):
        p = FancyBboxPatch((x - w/2, y - h/2), w, h,
                           boxstyle='round,pad=0.12', facecolor=color,
                           edgecolor='#444', linewidth=1.0, linestyle=ls, zorder=3)
        ax.add_patch(p)
        ax.text(x, y, label, ha='center', va='center', fontsize=fs,
                fontfamily='serif', zorder=4, multialignment='center')

    def arrow(x0, x1, y=2.75):
        ax.annotate('', xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=1.2), zorder=2)

    # Input
    box(1.2, 2.75, 1.8, 1.4, 'Input\nImage\n224×224', '#D6EAF8', fs=7.5)
    # Backbone (wider, with layers inside)
    p_bb = FancyBboxPatch((2.4, 1.0), 5.5, 3.5,
                           boxstyle='round,pad=0.12', facecolor='#FFF9C4',
                           edgecolor='#888', linewidth=1.2, linestyle='dashed', zorder=2)
    ax.add_patch(p_bb)
    ax.text(5.15, 4.3, 'Frozen Pre-trained Backbone', ha='center', fontsize=8,
            fontfamily='serif', color='#555', fontstyle='italic', zorder=3)
    for ci, (clabel, cx) in enumerate([('Conv\n+ReLU', 3.3), ('Conv\n+ReLU', 4.5),
                                        ('Max\nPool', 5.6), ('...', 6.5), ('GAP', 7.5)]):
        box(cx, 2.75, 0.92, 1.4, clabel, '#FFF9C4', fs=6.0)
        if ci < 4:
            ax.annotate('', xy=(cx + 0.5, 2.75), xytext=(cx - 0.5 + 0.9, 2.75),
                        arrowprops=dict(arrowstyle='->', color='#777', lw=0.8), zorder=4)

    # Feature vector
    box(10.0, 2.75, 1.8, 1.0, 'Features\nx ∈ ℝᵈ', '#D5F5E3', fs=8)
    # Kernel computation
    box(13.0, 2.75, 2.8, 1.4, 'Kernel Matrix\nK = RBF(X,X)\n   + XXᵀ', '#FFF9C4', fs=7.5)
    # Beta solve
    box(16.5, 2.75, 2.8, 1.4, 'Solve:\nβ=(K/C+c₁I)⁻¹Y\n(one matrix op.)', '#FADBD8', fs=7.5)
    # Score
    box(19.5, 2.75, 2.2, 1.0, 'Score:\ns=K_test β', '#E8DAEF', fs=8)
    # Output
    box(21.5, 3.6, 1.8, 0.75, 'Benign', '#D5F5E3', fs=8)
    box(21.5, 1.9, 1.8, 0.75, 'Malignant', '#FADBD8', fs=8)

    # Arrows
    arrow(2.1, 2.45)      # input to backbone start
    arrow(7.95, 9.1)      # backbone to features
    arrow(10.9, 11.6)     # features to kernel
    arrow(14.4, 15.1)     # kernel to beta
    arrow(17.9, 18.4)     # beta to score
    ax.annotate('', xy=(20.6, 3.25), xytext=(20.4, 3.0),
                arrowprops=dict(arrowstyle='->', color='#333', lw=1.0))
    ax.annotate('', xy=(20.6, 2.25), xytext=(20.4, 2.5),
                arrowprops=dict(arrowstyle='->', color='#333', lw=1.0))

    ax.text(11, 5.2, 'RFRKM Architecture: Frozen Backbone + Kernel-based Closed-form Classifier',
            ha='center', va='center', fontsize=10, fontweight='bold', fontfamily='serif')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R10_architecture.png')
    out_pdf = os.path.join(HERE, 'R10_architecture.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R10 saved: {out_png}')

if __name__ == '__main__':
    make()
