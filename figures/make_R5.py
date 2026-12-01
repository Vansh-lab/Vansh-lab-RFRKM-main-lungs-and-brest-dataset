"""R5: Sample images grid — BreakHis (benign/malignant × 4 mags) + BI (benign/malignant).
All images loaded from real on-disk files; no fallback / synthetic generation.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd
import os, glob, random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

BI_TEST = r"C:\Users\VANSH SACHAN\Downloads\Bioimaging2015 breast cancer dataseT\Bioimaging2015\test"
BREAKHIS_BREAST = os.path.join(ROOT, 'data', 'archive (1)',
                                'BreaKHis_v1', 'BreaKHis_v1',
                                'histology_slides', 'breast')

def pick_fixed(files, seed=42, idx=0):
    rng = random.Random(seed)
    f = files.copy()
    rng.shuffle(f)
    return f[idx % len(f)]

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

    mags = ['40X', '100X', '200X', '400X']

    bh_benign, bh_malign = {}, {}
    for m in mags:
        bh_benign[m] = glob.glob(
            os.path.join(BREAKHIS_BREAST, 'benign', '**', m, '*.png'), recursive=True)
        bh_malign[m] = glob.glob(
            os.path.join(BREAKHIS_BREAST, 'malignant', '**', m, '*.png'), recursive=True)

    bi_b_files = sorted(glob.glob(os.path.join(BI_TEST, 'B', '*.png')))
    bi_m_files = sorted(glob.glob(os.path.join(BI_TEST, 'M', '*.png')))

    # Pre-compute all file picks (deterministic), crash if any class is missing
    picked = {}
    for cls, bh_dict in [('Benign', bh_benign), ('Malignant', bh_malign)]:
        for m in mags:
            assert bh_dict[m], \
                f"No BreakHis {cls} {m} images found in {BREAKHIS_BREAST}"
            picked[('BH', cls, m)] = pick_fixed(bh_dict[m], seed=42, idx=0)
    assert bi_b_files, f"No BI Benign images in {BI_TEST}/B"
    assert bi_m_files, f"No BI Malignant images in {BI_TEST}/M"
    picked[('BI', 'Benign', '')] = pick_fixed(bi_b_files, seed=42, idx=0)
    picked[('BI', 'Malignant', '')] = pick_fixed(bi_m_files, seed=42, idx=0)

    # Log source paths
    sources = []
    for cls in ['Benign', 'Malignant']:
        for m in mags:
            sources.append(['R5', f'BH {cls} {m}', picked[('BH', cls, m)], 'BreakHis-disk'])
    sources.append(['R5', 'BI Benign',    picked[('BI', 'Benign', '')],    'BI-test'])
    sources.append(['R5', 'BI Malignant', picked[('BI', 'Malignant', '')], 'BI-test'])
    _log_sources('R5', sources)
    for s in sources:
        print(f"  R5 source: {s[1]} -> {s[2]}")

    fig = plt.figure(figsize=(9, 7))
    fig.suptitle('Sample Images (Fixed Seed 42, Deterministic Index; Not Cherry-picked)',
                 fontsize=9, fontfamily='serif', fontweight='bold')

    for ri, cls in enumerate(['Benign', 'Malignant']):
        for ci, mag in enumerate(mags):
            ax = fig.add_subplot(3, 4, ri * 4 + ci + 1)
            img = mpimg.imread(picked[('BH', cls, mag)])
            ax.imshow(img, cmap='gray' if img.ndim == 2 else None)
            ax.set_title(f'{cls}\n{mag}', fontsize=7, fontfamily='serif')
            ax.axis('off')

    fig.add_subplot(3, 4, 9).axis('off')
    for ci, cls in enumerate(['Benign', 'Malignant']):
        ax = fig.add_subplot(3, 4, 10 + ci)
        img = mpimg.imread(picked[('BI', cls, '')])
        ax.imshow(img, cmap='gray' if img.ndim == 2 else None)
        ax.set_title(f'BI {cls}', fontsize=7, fontfamily='serif')
        ax.axis('off')
    fig.add_subplot(3, 4, 12).axis('off')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R5_samples.png')
    out_pdf = os.path.join(HERE, 'R5_samples.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R5 saved: {out_png}')

if __name__ == '__main__':
    make()
