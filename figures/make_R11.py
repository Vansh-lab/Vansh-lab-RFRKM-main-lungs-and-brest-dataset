"""R11: RFRKM Training Framework (3-track: train/val/test)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

HERE = os.path.dirname(os.path.abspath(__file__))

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 8)
    ax.axis('off')

    def box(x, y, w, h, label, color, fs=8, ls='solid'):
        p = FancyBboxPatch((x - w/2, y - h/2), w, h,
                           boxstyle='round,pad=0.12', facecolor=color,
                           edgecolor='#444', linewidth=1.0, linestyle=ls, zorder=3)
        ax.add_patch(p)
        ax.text(x, y, label, ha='center', va='center', fontsize=fs,
                fontfamily='serif', zorder=4, multialignment='center')

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=1.2), zorder=2)

    # --- Row labels ---
    ax.text(0.4, 6.7, 'Train\nData', ha='center', va='center', fontsize=8,
            fontfamily='serif', color='#2471A3', fontweight='bold')
    ax.text(0.4, 4.0, 'Val\nData', ha='center', va='center', fontsize=8,
            fontfamily='serif', color='#E67E22', fontweight='bold')
    ax.text(0.4, 1.4, 'Test\nData', ha='center', va='center', fontsize=8,
            fontfamily='serif', color='#1ABC9C', fontweight='bold')

    # --- Train track ---
    box(2.5, 6.7, 2.4, 0.9, 'Feature\nextraction\n(frozen bb)', '#AED6F1', fs=7.5)
    box(6.0, 6.7, 2.8, 0.9, 'Build kernel K\n= RBF + XXᵀ', '#FFF9C4', fs=7.5)
    box(9.8, 6.7, 3.0, 0.9, 'Closed-form solve:\nβ=(K/C + c₁I)⁻¹Y', '#FADBD8', fs=7.5)
    ax.text(13.5, 6.7, 'β (model)', ha='center', va='center', fontsize=8.5,
            fontfamily='serif', fontweight='bold', color='#CC2222')
    arrow(0.9, 6.7, 1.3, 6.7)
    arrow(3.7, 6.7, 4.6, 6.7)
    arrow(7.4, 6.7, 8.3, 6.7)
    arrow(11.3, 6.7, 12.5, 6.7)

    ax.text(9.0, 7.95, 'No backpropagation · No epochs · One matrix solve',
            ha='center', fontsize=7.5, fontstyle='italic', color='#555', fontfamily='serif')

    # --- Val track ---
    box(2.5, 4.0, 2.4, 0.9, 'Feature\nextraction', '#FDEBD0', fs=7.5)
    box(6.0, 4.0, 2.8, 0.9, 'Build K_val\n(test kernel)', '#FDEBD0', fs=7.5)
    box(9.8, 4.0, 2.4, 0.9, 'Score = K_val β\n→ val_acc/AUC', '#FDEBD0', fs=7.5)
    box(13.5, 4.0, 3.0, 0.9, 'Hyperparameter\nselection\n(C, c₁, σ)', '#FFF9C4', fs=7.5)
    arrow(0.9, 4.0, 1.3, 4.0)
    arrow(3.7, 4.0, 4.6, 4.0)
    arrow(7.4, 4.0, 8.6, 4.0)
    arrow(11.0, 4.0, 12.0, 4.0)
    # Arrow from val selection back to train (re-fit)
    ax.annotate('', xy=(9.8, 7.25), xytext=(13.5, 4.45),
                arrowprops=dict(arrowstyle='->', color='#E67E22', lw=1.0,
                                connectionstyle='arc3,rad=-0.3'), zorder=2)
    ax.text(13.0, 5.6, 'best config\n→ re-fit', ha='center', fontsize=7,
            color='#E67E22', fontstyle='italic', fontfamily='serif')

    ax.text(9.0, 2.9, 'Validation data only — test data not visible during tuning',
            ha='center', fontsize=7.5, fontstyle='italic', color='#E67E22', fontfamily='serif')

    # --- Test track ---
    box(2.5, 1.4, 2.4, 0.9, 'Feature\nextraction', '#D5F5E3', fs=7.5)
    box(6.0, 1.4, 2.8, 0.9, 'K_test\n(test kernel)', '#D5F5E3', fs=7.5)
    box(9.8, 1.4, 2.4, 0.9, 'Score = K_test β\n→ Predictions', '#D5F5E3', fs=7.5)
    box(14.0, 1.4, 3.6, 0.9, 'Final Evaluation\nAcc · F1 · AUC · MCC\n(reported once)', '#B2EBF2', fs=7.5)
    arrow(0.9, 1.4, 1.3, 1.4)
    arrow(3.7, 1.4, 4.6, 1.4)
    arrow(7.4, 1.4, 8.6, 1.4)
    arrow(11.0, 1.4, 12.2, 1.4)

    ax.text(9.0, 0.3, 'Test set accessed once — final reporting only',
            ha='center', fontsize=7.5, fontstyle='italic', color='#1ABC9C', fontfamily='serif')

    # Arrow from beta to test
    ax.annotate('', xy=(9.8, 1.85), xytext=(13.5, 6.25),
                arrowprops=dict(arrowstyle='->', color='#CC2222', lw=1.0,
                                connectionstyle='arc3,rad=0.4'), zorder=2)

    ax.text(11, 7.7, 'RFRKM Training and Evaluation Framework',
            ha='center', va='center', fontsize=10, fontweight='bold', fontfamily='serif')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R11_framework.png')
    out_pdf = os.path.join(HERE, 'R11_framework.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R11 saved: {out_png}')

if __name__ == '__main__':
    make()
