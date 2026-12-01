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
# BreakHis dataset — scan known path
BREAKHIS_ROOT = os.path.join(ROOT, 'data', 'BreakHis') if os.path.isdir(os.path.join(ROOT, 'data', 'BreakHis')) else None

def placeholder(label, color='#CCCCCC', size=(224, 224)):
    img = np.ones((*size, 3), dtype=np.uint8)
    img[:, :] = [int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)]
    return img, label

def load_or_placeholder(path, label):
    try:
        img = mpimg.imread(path)
        return img, label
    except Exception:
        return placeholder(label)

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

    # Try to find BreakHis images
    bh_benign = {m: [] for m in mags}
    bh_malign = {m: [] for m in mags}
    # Search a few candidate roots
    candidate_roots = [
        os.path.join(ROOT, '..', 'BreakHis'),
        r"C:\Users\VANSH SACHAN\Downloads\BreakHis",
        r"C:\Users\VANSH SACHAN\Downloads\RFRKM-main lungs and brest dataset",
    ]
    for croot in candidate_roots:
        if os.path.isdir(croot):
            for m in mags:
                found_b = glob.glob(os.path.join(croot, '**', f'*{m}*', 'B*', '*.png'), recursive=True)[:3]
                found_m = glob.glob(os.path.join(croot, '**', f'*{m}*', 'M*', '*.png'), recursive=True)[:3]
                if found_b: bh_benign[m] = found_b
                if found_m: bh_malign[m] = found_m
            if any(bh_benign[m] for m in mags):
                break

    # BI images
    bi_b_files = sorted(glob.glob(os.path.join(BI_TEST, 'B', '*.png')))
    bi_m_files = sorted(glob.glob(os.path.join(BI_TEST, 'M', '*.png')))

    # Build figure: 3 rows × 4 cols for BreakHis + 1 row × 2 cols for BI
    fig = plt.figure(figsize=(9, 7))
    fig.suptitle('Sample Images (Fixed Seed 42, Deterministic Index; Not Cherry-picked)',
                 fontsize=9, fontfamily='serif', fontweight='bold')

    # BreakHis rows
    for ri, (cls, bh_dict) in enumerate([('Benign', bh_benign), ('Malignant', bh_malign)]):
        for ci, mag in enumerate(mags):
            ax = fig.add_subplot(3, 4, ri * 4 + ci + 1)
            files = bh_dict[mag]
            if files:
                f = pick_fixed(files.copy(), seed=42, idx=0)
                img, _ = load_or_placeholder(f, f'BH {cls}\n{mag}')
            else:
                color = '#B0C4DE' if cls == 'Benign' else '#F4A7A7'
                img, _ = placeholder(f'BH {cls}\n{mag}', color=color)
            ax.imshow(img, cmap='gray' if img.ndim == 2 else None)
            ax.set_title(f'{cls}\n{mag}', fontsize=7, fontfamily='serif')
            ax.axis('off')

    # BI row — centered: use cols 1 and 2 (positions 10 and 11), hide 9 and 12
    fig.add_subplot(3, 4, 9).axis('off')   # left spacer
    for ci, (cls, files) in enumerate([('Benign', bi_b_files), ('Malignant', bi_m_files)]):
        ax = fig.add_subplot(3, 4, 10 + ci)
        if files:
            f = pick_fixed(files.copy(), seed=42, idx=0)
            img, _ = load_or_placeholder(f, f'BI {cls}')
        else:
            color = '#B0C4DE' if cls == 'Benign' else '#F4A7A7'
            img, _ = placeholder(f'BI {cls}', color=color)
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
