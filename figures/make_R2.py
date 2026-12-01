"""R2: Frozen vs Fine-tuned Architecture Diagram."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import os

HERE = os.path.dirname(os.path.abspath(__file__))

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))

    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 5)
        ax.axis('off')

    def box(ax, x, y, w, h, label, color, ls='solid', fs=8):
        p = FancyBboxPatch((x - w/2, y - h/2), w, h,
                           boxstyle='round,pad=0.12', facecolor=color,
                           edgecolor='#444', linewidth=1.0, linestyle=ls, zorder=3)
        ax.add_patch(p)
        ax.text(x, y, label, ha='center', va='center', fontsize=fs,
                fontfamily='serif', zorder=4, multialignment='center')

    def arrow(ax, x0, x1, y=2.5):
        ax.annotate('', xy=(x1 - 0.05, y), xytext=(x0 + 0.05, y),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=1.2), zorder=2)

    # --- Panel (a): Frozen backbone + RFRKM ---
    ax = axes[0]
    ax.set_title('(a) Frozen Backbone + RFRKM', fontsize=9, fontfamily='serif', pad=4)
    box(ax, 1.1, 2.5, 1.8, 0.85, 'Input\nImage', '#AED6F1', fs=8)
    box(ax, 3.5, 2.5, 2.4, 0.85, 'ImageNet\nBackbone\n(frozen)', '#FFF9C4', ls='dashed', fs=7.5)
    ax.text(3.5, 1.3, '🔒 weights fixed', ha='center', fontsize=7, color='#777', fontfamily='serif')
    box(ax, 6.4, 2.5, 1.5, 0.85, 'Features\nx ∈ ℝᵈ', '#D5F5E3', fs=7.5)
    box(ax, 8.9, 2.5, 1.9, 0.85, 'RFRKM\nclosed-form β', '#FADBD8', fs=7.5)
    arrow(ax, 2.0, 2.3)
    arrow(ax, 4.7, 5.65)
    arrow(ax, 7.15, 7.95)
    ax.text(5.0, 4.4, 'No gradient\nthrough backbone', ha='center', fontsize=7,
            color='#888', fontstyle='italic', fontfamily='serif')

    # --- Panel (b): Fine-tuned backbone + linear head ---
    ax = axes[1]
    ax.set_title('(b) Fine-tuned Backbone + Linear Head', fontsize=9, fontfamily='serif', pad=4)
    box(ax, 1.1, 2.5, 1.8, 0.85, 'Input\nImage', '#AED6F1', fs=8)
    box(ax, 3.5, 2.5, 2.4, 0.85, 'Backbone\n(fine-tuned)', '#FFF9C4', ls='solid', fs=7.5)
    ax.text(3.5, 1.3, '↺ weights updated', ha='center', fontsize=7, color='#555', fontfamily='serif')
    box(ax, 6.4, 2.5, 1.5, 0.85, 'Features\nx ∈ ℝᵈ', '#D5F5E3', fs=7.5)
    box(ax, 8.9, 2.5, 1.9, 0.85, 'Linear Head\n(gradient desc.)', '#E8DAEF', fs=7.5)
    arrow(ax, 2.0, 2.3)
    arrow(ax, 4.7, 5.65)
    arrow(ax, 7.15, 7.95)
    ax.text(5.0, 4.4, 'Gradient flows\nthrough backbone', ha='center', fontsize=7,
            color='#888', fontstyle='italic', fontfamily='serif')

    fig.suptitle('Architecture Comparison: Frozen vs Fine-tuned', fontsize=10,
                 fontweight='bold', fontfamily='serif', y=1.01)
    plt.tight_layout()
    out_png = os.path.join(HERE, 'R2_architectures.png')
    out_pdf = os.path.join(HERE, 'R2_architectures.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R2 saved: {out_png}')

if __name__ == '__main__':
    make()
