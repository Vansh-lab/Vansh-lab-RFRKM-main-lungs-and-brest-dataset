"""R9: Preprocessing — Original vs Transformed (Lung cancerous + non-cancerous).
All images loaded from real on-disk files; no fallback / placeholder / synthetic generation.
Crashes if any image file fails to load.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import os, glob, random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

LUNG_CANCER    = r"C:\Users\VANSH SACHAN\Downloads\archive\lung-cancer-two-class-dataset-combined-4\lung-cancerous"
LUNG_NONCANCER = r"C:\Users\VANSH SACHAN\Downloads\archive\lung-cancer-two-class-dataset-combined-4\lung-non-cancerous"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD  = np.array([0.229, 0.224, 0.225])

def transform_img(arr):
    """Resize 256→centre-crop 224→ImageNet normalise (display-safe)."""
    from PIL import Image
    img = Image.fromarray(arr if arr.dtype == np.uint8 else (arr * 255).clip(0, 255).astype(np.uint8))
    img = img.resize((256, 256), Image.BILINEAR)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    arr256 = np.array(img).astype(np.float32) / 255.0
    offset = (256 - 224) // 2
    cropped = arr256[offset:offset+224, offset:offset+224, :]
    normed = (cropped - IMAGENET_MEAN) / IMAGENET_STD
    return np.clip((normed * IMAGENET_STD + IMAGENET_MEAN), 0, 1)

def pick_fixed_files(folder, exts=('*.png', '*.jpg', '*.jpeg'), n=5, seed=42):
    files = []
    for ext in exts:
        files += glob.glob(os.path.join(folder, ext))
    files.sort()
    rng = random.Random(seed)
    rng.shuffle(files)
    return files[:n]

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

    n_per_class = 5
    cancer_files    = pick_fixed_files(LUNG_CANCER,    n=n_per_class)
    noncancer_files = pick_fixed_files(LUNG_NONCANCER, n=n_per_class)
    assert len(cancer_files) == n_per_class, \
        f"R9: only {len(cancer_files)} cancerous images found in {LUNG_CANCER}"
    assert len(noncancer_files) == n_per_class, \
        f"R9: only {len(noncancer_files)} non-cancerous images found in {LUNG_NONCANCER}"

    # Log sources
    sources = []
    for ci, f in enumerate(cancer_files):
        sources.append(['R9', f'cancerous_orig_{ci}',    f, 'Lung-cancerous'])
        sources.append(['R9', f'cancerous_trans_{ci}',   f, 'Lung-cancerous'])
    for ci, f in enumerate(noncancer_files):
        sources.append(['R9', f'noncancerous_orig_{ci}', f, 'Lung-noncancerous'])
        sources.append(['R9', f'noncancerous_trans_{ci}', f, 'Lung-noncancerous'])
    _log_sources('R9', sources)
    for f in cancer_files + noncancer_files:
        print(f"  R9 source: {f}")

    row_labels = ['Cancerous\n(Original)', 'Cancerous\n(Transformed)',
                  'Non-cancerous\n(Original)', 'Non-cancerous\n(Transformed)']

    fig, axes = plt.subplots(4, n_per_class, figsize=(9, 7))
    fig.suptitle(
        'Preprocessing: Original vs Transformed (Lung Dataset, Fixed Seed 42)\n'
        'Resize 256 → Centre-crop 224 → ImageNet normalisation',
        fontsize=9, fontfamily='serif', fontweight='bold')

    for ri in range(4):
        cls_idx  = ri // 2
        is_trans = ri % 2 == 1
        files = cancer_files if cls_idx == 0 else noncancer_files
        for ci in range(n_per_class):
            ax = axes[ri][ci]
            # Hard load — no fallback; crash if read fails
            arr = mpimg.imread(files[ci])
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            if arr.dtype != np.uint8:
                arr = (arr * 255).clip(0, 255).astype(np.uint8)
            if is_trans:
                img = transform_img(arr)
            else:
                from PIL import Image
                img = np.array(Image.fromarray(arr).convert('RGB')).astype(np.float32) / 255.0
            ax.imshow(img)
            ax.axis('off')

    plt.tight_layout()
    plt.subplots_adjust(left=0.20, top=0.88)

    row_y_positions = [0.76, 0.57, 0.37, 0.17]
    for label, ypos in zip(row_labels, row_y_positions):
        fig.text(0.01, ypos, label, fontsize=7, fontfamily='serif',
                 rotation=0, ha='left', va='center')

    out_png = os.path.join(HERE, 'R9_preprocessing.png')
    out_pdf = os.path.join(HERE, 'R9_preprocessing.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R9 saved: {out_png}')

if __name__ == '__main__':
    make()
