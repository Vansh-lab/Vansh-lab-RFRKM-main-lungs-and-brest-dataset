"""R3: RFRKM Closed-form Solve Diagram vs Iterative Pipeline."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

HERE = os.path.dirname(os.path.abspath(__file__))

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 7)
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

    # ----- RFRKM path (top) -----
    ax.text(0.3, 6.5, 'RFRKM (closed-form):', fontsize=9, fontweight='bold',
            fontfamily='serif', va='center', color='#CC2222')

    box(1.8, 5.3, 2.8, 0.9, 'Training data\nX ∈ ℝⁿˣᵈ, Y', '#AED6F1', fs=8)
    box(5.5, 5.3, 3.2, 0.9,
        'Kernel: K = RBF(X,X)\n       + XXᵀ', '#FFF9C4', fs=7.8)
    box(9.5, 5.3, 3.2, 0.9,
        'Solve: β = (K/C + c₁I)⁻¹ Y', '#FADBD8', fs=7.8)
    box(13.6, 5.3, 2.4, 0.9, 'Score:\ns = K_test β', '#D5F5E3', fs=8)
    box(16.5, 5.3, 2.0, 0.9, 'Predict\nclass', '#D5F5E3', fs=8)

    arrow(3.2, 5.3, 3.9, 5.3)
    arrow(7.1, 5.3, 7.9, 5.3)
    arrow(11.1, 5.3, 11.8, 5.3)
    arrow(14.8, 5.3, 15.5, 5.3)

    ax.text(9.5, 4.3, 'One matrix solve — no iterations, no backpropagation',
            ha='center', va='center', fontsize=7.5, fontstyle='italic',
            color='#555', fontfamily='serif')

    # ----- Iterative path (bottom) -----
    ax.text(0.3, 3.3, 'Iterative methods (SVM, LogReg, etc.):', fontsize=9,
            fontweight='bold', fontfamily='serif', va='center', color='#2471A3')

    box(1.8, 2.2, 2.8, 0.9, 'Training data\nX, Y', '#AED6F1', fs=8)
    box(5.5, 2.2, 3.4, 0.9, 'Initialise\nweights / alphas', '#E8DAEF', fs=7.8)
    box(9.5, 2.2, 3.4, 0.9, 'Gradient step /\noptimisation iter.', '#E8DAEF', fs=7.8)
    box(13.6, 2.2, 2.4, 0.9, 'Converged?\n(loss < ε)', '#FFF9C4', fs=7.8)
    box(16.6, 2.2, 1.8, 0.9, 'Predict', '#D5F5E3', fs=8)

    arrow(3.2, 2.2, 3.8, 2.2)
    arrow(7.2, 2.2, 7.8, 2.2)
    arrow(11.2, 2.2, 11.9, 2.2)
    arrow(14.8, 2.2, 15.7, 2.2)
    # loop back arrow
    ax.annotate('', xy=(9.5, 1.55), xytext=(13.6, 1.55),
                arrowprops=dict(arrowstyle='<-', color='#555', lw=1.0,
                                connectionstyle='arc3,rad=0'))
    ax.plot([9.5, 9.5], [1.55, 1.75], color='#555', lw=1.0)
    ax.plot([13.6, 13.6], [1.55, 1.75], color='#555', lw=1.0)
    ax.text(11.55, 1.3, 'No → repeat', ha='center', fontsize=7, color='#555', fontfamily='serif')

    ax.text(9.5, 1.0, 'May require many iterations; memory proportional to dataset size',
            ha='center', va='center', fontsize=7.5, fontstyle='italic',
            color='#555', fontfamily='serif')

    ax.text(9, 6.9, 'RFRKM Closed-form Solution vs Iterative Methods',
            ha='center', va='center', fontsize=10, fontweight='bold', fontfamily='serif')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R3_closed_form.png')
    out_pdf = os.path.join(HERE, 'R3_closed_form.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R3 saved: {out_png}')

if __name__ == '__main__':
    make()
