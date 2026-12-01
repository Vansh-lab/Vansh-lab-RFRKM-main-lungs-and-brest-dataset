"""R5: Sample images grid — BreakHis (benign/malignant × 4 mags) + BI (benign/malignant)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import os, glob, random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

BI_TEST = r"C:\Users\VANSH SACHAN\Downloads\Bioimaging2015 breast cancer dataseT\Bioimaging2015\test"
# BreakHis dataset — actual on-disk location
BREAKHIS_BREAST = os.path.join(ROOT, 'data', 'archive (1)',
                                'BreaKHis_v1', 'BreaKHis_v1',
                                'histology_slides', 'breast')

def load_or_raise(path, label):
    img = mpimg.imread(path)
    return img, label

def pick_fixed(files, seed=42, idx=0):
    rng = random.Random(seed)
    rng.shuffle(files)
    if not files:
        return None
    return files[idx % len(files)]

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    mags = ['40X', '100X', '200X', '400X']

    # BreakHis images from actual on-disk location
    bh_benign = {}
    bh_malign = {}
    for m in mags:
        bh_benign[m] = glob.glob(
            os.path.join(BREAKHIS_BREAST, 'benign', '**', m, '*.png'), recursive=True)
        bh_malign[m] = glob.glob(
            os.path.join(BREAKHIS_BREAST, 'malignant', '**', m, '*.png'), recursive=True)

    # BI images
    bi_b_files = sorted(glob.glob(os.path.join(BI_TEST, 'B', '*.png')))
    bi_m_files = sorted(glob.glob(os.path.join(BI_TEST, 'M', '*.png')))

    # Build figure: 3 rows × 4 cols for BreakHis + 1 row × 2 cols for BI
    fig = plt.figure(figsize=(9, 7))
    fig.suptitle('Sample Images (Fixed Seed 42, Deterministic Index; Not Cherry-picked)',
                 fontsize=9, fontfamily='serif', fontweight='bold')

    # BreakHis rows — real images required; crash if any magnification is missing
    for ri, (cls, bh_dict) in enumerate([('Benign', bh_benign), ('Malignant', bh_malign)]):
        for ci, mag in enumerate(mags):
            ax = fig.add_subplot(3, 4, ri * 4 + ci + 1)
            files = bh_dict[mag]
            assert files, f"No BreakHis {cls} {mag} images found in {BREAKHIS_BREAST}"
            f = pick_fixed(files.copy(), seed=42, idx=0)
            img, _ = load_or_raise(f, f'BH {cls}\n{mag}')
            ax.imshow(img, cmap='gray' if img.ndim == 2 else None)
            ax.set_title(f'{cls}\n{mag}', fontsize=7, fontfamily='serif')
            ax.axis('off')

    # BI row — centered: use cols 1 and 2 (positions 10 and 11), hide 9 and 12
    assert bi_b_files and bi_m_files, f"No BI images found in {BI_TEST}"
    fig.add_subplot(3, 4, 9).axis('off')   # left spacer
    for ci, (cls, files) in enumerate([('Benign', bi_b_files), ('Malignant', bi_m_files)]):
        ax = fig.add_subplot(3, 4, 10 + ci)
        f = pick_fixed(files.copy(), seed=42, idx=0)
        img, _ = load_or_raise(f, f'BI {cls}')
        ax.imshow(img, cmap='gray' if img.ndim == 2 else None)
        ax.set_title(f'BI {cls}', fontsize=7, fontfamily='serif')
        ax.axis('off')
    fig.add_subplot(3, 4, 12).axis('off')  # right spacer

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R5_samples.png')
    out_pdf = os.path.join(HERE, 'R5_samples.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R5 saved: {out_png}')

if __name__ == '__main__':
    make()
