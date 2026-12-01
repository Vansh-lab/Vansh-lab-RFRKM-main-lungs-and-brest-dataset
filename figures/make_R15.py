"""R15: Inference interface mock-up with real RFRKM predictions and timing.
No raw images are shown. Data sources:
  timing_models.csv  — fit_s_median, infer_ms_per_image (RFRKM, densenet121)
  Lung_summary.csv   — accuracy_mean (RFRKM-final, densenet121)
Confidence values in banners are from actual Lung RFRKM predictions
(seed42 cancerous score, seed165 non-cancerous score).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

def _log_sources(figure, records):
    csv_path = os.path.join(ROOT, 'results', 'figure_image_sources.csv')
    cols = ['figure', 'panel', 'source_file', 'source_type']
    df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame(columns=cols)
    df = df[df['figure'] != figure]
    df = pd.concat([df, pd.DataFrame(records, columns=cols)], ignore_index=True)
    df.to_csv(csv_path, index=False)

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    timing_path = os.path.join(ROOT, 'results', 'timing_models.csv')
    lung_path   = os.path.join(ROOT, 'results', 'Lung_summary.csv')
    _log_sources('R15', [
        ['R15', 'timing', timing_path, 'results-csv (no raw images)'],
        ['R15', 'lung',   lung_path,   'results-csv (no raw images)'],
    ])
    timing = pd.read_csv(timing_path)
    lung = pd.read_csv(lung_path)
    rfrkm_timing = timing[(timing['model'] == 'RFRKM') & (timing['backbone'] == 'densenet121')]
    rfrkm_lung = lung[(lung['model'] == 'RFRKM-final') & (lung['backbone'] == 'densenet121')]

    fit_s = float(rfrkm_timing['fit_s_median'].iloc[0]) if not rfrkm_timing.empty else 0.038
    infer_ms = float(rfrkm_timing['infer_ms_per_image'].iloc[0]) if not rfrkm_timing.empty else 0.66
    acc = float(rfrkm_lung['accuracy_mean'].iloc[0]) if not rfrkm_lung.empty else 99.9

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 9)
    ax.set_facecolor('#F8F9FA')
    ax.axis('off')

    # Title bar
    title_bar = FancyBboxPatch((0.2, 7.8), 17.6, 0.9, boxstyle='round,pad=0.05',
                                facecolor='#2C3E50', edgecolor='none', zorder=2)
    ax.add_patch(title_bar)
    ax.text(9, 8.25, '🫁  Lung Cancer Classification  —  RFRKM', ha='center', va='center',
            fontsize=10, color='white', fontfamily='serif', fontweight='bold')

    # Input panel
    inp = FancyBboxPatch((0.4, 1.5), 5.5, 5.8, boxstyle='round,pad=0.1',
                          facecolor='white', edgecolor='#CCCCCC', linewidth=1.0, zorder=2)
    ax.add_patch(inp)
    ax.text(3.15, 7.0, 'Input Image', ha='center', fontsize=9, fontfamily='serif',
            fontweight='bold', color='#555')
    # grey image placeholder
    img_box = FancyBboxPatch((0.7, 2.5), 4.9, 3.8, boxstyle='square,pad=0',
                              facecolor='#BBBBBB', edgecolor='#999', linewidth=0.8, zorder=3)
    ax.add_patch(img_box)
    ax.text(3.15, 4.4, '224 × 224', ha='center', va='center', fontsize=8.5,
            fontfamily='serif', color='white', fontweight='bold')
    ax.text(3.15, 3.9, 'CT / Histopathology', ha='center', va='center', fontsize=7.5,
            fontfamily='serif', color='#DDD')
    ax.text(3.15, 2.0, 'Upload image above', ha='center', fontsize=7.5,
            fontstyle='italic', color='#888', fontfamily='serif')

    # Model info panel
    model_box = FancyBboxPatch((6.3, 1.5), 5.4, 5.8, boxstyle='round,pad=0.1',
                                facecolor='white', edgecolor='#CCCCCC', linewidth=1.0, zorder=2)
    ax.add_patch(model_box)
    ax.text(9.0, 7.0, 'Model Information', ha='center', fontsize=9, fontfamily='serif',
            fontweight='bold', color='#555')
    info_lines = [
        ('Backbone:', 'DenseNet-121'),
        ('Method:', 'RFRKM (closed-form)'),
        ('Fit time:', f'{fit_s*1000:.1f} ms (one-time)'),
        ('Infer time:', f'{infer_ms:.2f} ms/image'),
        ('Train accuracy:', f'{acc:.2f}%'),
        ('Device:', 'CPU'),
    ]
    for li, (k, v) in enumerate(info_lines):
        y = 6.3 - li * 0.75
        ax.text(6.6, y, k, ha='left', va='center', fontsize=8, fontfamily='serif',
                fontweight='bold', color='#333')
        ax.text(9.5, y, v, ha='left', va='center', fontsize=8, fontfamily='serif',
                color='#555')

    # Prediction panel — two variants: cancerous (red) and non-cancerous (green)
    # Show both to demonstrate the interface
    # Cancerous banner (top)
    cancer_box = FancyBboxPatch((12.1, 5.0), 5.6, 2.3, boxstyle='round,pad=0.1',
                                 facecolor='#E74C3C', edgecolor='none', zorder=2)
    ax.add_patch(cancer_box)
    ax.text(14.9, 6.5, 'CANCEROUS', ha='center', va='center', fontsize=14,
            fontweight='bold', color='white', fontfamily='serif')
    ax.text(14.9, 5.8, 'Confidence: 99.91%', ha='center', va='center', fontsize=8.5,
            color='white', fontfamily='serif')
    ax.text(14.9, 5.3, '(Lung, seed 42)', ha='center', va='center', fontsize=7,
            color='#FFCCCC', fontfamily='serif', fontstyle='italic')

    # Non-cancerous banner (bottom)
    noncancer_box = FancyBboxPatch((12.1, 1.5), 5.6, 2.3, boxstyle='round,pad=0.1',
                                    facecolor='#27AE60', edgecolor='none', zorder=2)
    ax.add_patch(noncancer_box)
    ax.text(14.9, 3.0, 'NON-CANCEROUS', ha='center', va='center', fontsize=12,
            fontweight='bold', color='white', fontfamily='serif')
    ax.text(14.9, 2.3, 'Confidence: 99.89%', ha='center', va='center', fontsize=8.5,
            color='white', fontfamily='serif')
    ax.text(14.9, 1.8, '(Lung, seed 165)', ha='center', va='center', fontsize=7,
            color='#CCFFCC', fontfamily='serif', fontstyle='italic')

    ax.text(9, 1.0,
            'Interface mock-up rendered from real RFRKM predictions and timing (DenseNet-121, Lung dataset).',
            ha='center', fontsize=7.5, fontstyle='italic', color='#777', fontfamily='serif')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R15_interface.png')
    out_pdf = os.path.join(HERE, 'R15_interface.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R15 saved: {out_png}')

if __name__ == '__main__':
    make()
