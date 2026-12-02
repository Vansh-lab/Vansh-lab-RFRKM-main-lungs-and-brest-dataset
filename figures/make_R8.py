"""R8: 5-panel End-to-End Framework (numbered circles 1-5)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import os

HERE = os.path.dirname(os.path.abspath(__file__))

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 7)
    ax.axis('off')

    colors = ['#AED6F1', '#FFF9C4', '#D5F5E3', '#FADBD8', '#E8DAEF']
    titles = [
        '① Input Images',
        '② Preprocessing',
        '③ Dataset Prep.',
        '④ RFRKM Fit',
        '⑤ Predict + Analyse'
    ]
    contents = [
        'CT scans\nHistopathology\nimages',
        'BI/BreakHis:\nResize 256×256\nCentre-crop 224×224\nLung:\nResize 224×224\nImageNet normalise',
        'Stratified split\n35% train / 35% val\n30% test\nVal: hyperpar. tuning',
        'K = RBF(X,X) + XXᵀ\nβ = (K/C + c₁I)⁻¹ Y\n(one matrix solve)',
        'score = K_test β\nBenign / Malignant\nAcc · F1 · AUC · MCC'
    ]

    xs = [2.0, 6.5, 11.0, 15.5, 20.5]
    w, h = 3.6, 4.6
    box_top = 5.6

    for i, (x, title, content, color) in enumerate(zip(xs, titles, contents, colors)):
        # Main box
        p = FancyBboxPatch((x - w/2, 1.2), w, h,
                           boxstyle='round,pad=0.15', facecolor=color,
                           edgecolor='#444', linewidth=1.1, zorder=2)
        ax.add_patch(p)
        # Number circle — sits above the box top so it doesn't overlap text
        circ = Circle((x, box_top + 0.1), 0.38, facecolor='#2C3E50', edgecolor='white',
                       linewidth=1.5, zorder=4)
        ax.add_patch(circ)
        ax.text(x, box_top + 0.1, str(i + 1), ha='center', va='center', fontsize=10,
                fontweight='bold', color='white', fontfamily='serif', zorder=5)
        # Title — just below circle, clearly inside box
        ax.text(x, box_top - 0.55, title.split(' ', 1)[1], ha='center', va='center',
                fontsize=9, fontweight='bold', fontfamily='serif', zorder=3)
        # Content
        ax.text(x, 3.0, content, ha='center', va='center', fontsize=7.8,
                fontfamily='serif', multialignment='center', zorder=3)

    # Arrows between boxes
    for i in range(len(xs) - 1):
        ax.annotate('', xy=(xs[i+1] - w/2 - 0.08, 3.3),
                    xytext=(xs[i] + w/2 + 0.08, 3.3),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=1.4), zorder=6)

    ax.text(12, 6.7, 'RFRKM Medical Image Classification: End-to-End Framework',
            ha='center', va='center', fontsize=11, fontweight='bold', fontfamily='serif')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R8_framework.png')
    out_pdf = os.path.join(HERE, 'R8_framework.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R8 saved: {out_png}')

if __name__ == '__main__':
    make()
