"""R9: Preprocessing — Original vs Transformed (Lung cancerous + non-cancerous)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import os, glob, random

HERE = os.path.dirname(os.path.abspath(__file__))

LUNG_CANCER = r"C:\Users\VANSH SACHAN\Downloads\archive\lung-cancer-two-class-dataset-combined-4\lung-cancerous"
LUNG_NONCANCER = r"C:\Users\VANSH SACHAN\Downloads\archive\lung-cancer-two-class-dataset-combined-4\lung-non-cancerous"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD  = np.array([0.229, 0.224, 0.225])

def transform_img(arr):
    """Resize to 256x256, centre-crop 224x224, ImageNet normalize (display-safe)."""
    from PIL import Image
    img = Image.fromarray(arr if arr.dtype == np.uint8 else (arr * 255).clip(0, 255).astype(np.uint8))
    img = img.resize((256, 256), Image.BILINEAR)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    arr256 = np.array(img).astype(np.float32) / 255.0
    # centre crop 224
    offset = (256 - 224) // 2
    cropped = arr256[offset:offset+224, offset:offset+224, :]
    # normalize
    normed = (cropped - IMAGENET_MEAN) / IMAGENET_STD
    # clip back to [0,1] for display
    display = np.clip((normed * IMAGENET_STD + IMAGENET_MEAN), 0, 1)
    return display

def pick_fixed_files(folder, exts=('*.png', '*.jpg', '*.jpeg'), n=5, seed=42):
    files = []
    for ext in exts:
        files += glob.glob(os.path.join(folder, ext))
    files.sort()
    rng = random.Random(seed)
    rng.shuffle(files)
    return files[:n]

def placeholder(label, color='#CCCCCC', size=(100, 100)):
    img = np.ones((size[0], size[1], 3), dtype=np.float32)
    r, g, b = int(color[1:3], 16)/255, int(color[3:5], 16)/255, int(color[5:7], 16)/255
    img[:, :] = [r, g, b]
    return img

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    n_per_class = 5
    cancer_files = pick_fixed_files(LUNG_CANCER, n=n_per_class)
    noncancer_files = pick_fixed_files(LUNG_NONCANCER, n=n_per_class)

    # 4 rows: cancer-original, cancer-transformed, noncancer-original, noncancer-transformed
    fig, axes = plt.subplots(4, n_per_class, figsize=(9, 7))
    fig.suptitle(
        'Preprocessing: Original vs Transformed (Lung Dataset, Fixed Seed 42)\n'
        'Resize 256 → Centre-crop 224 → ImageNet normalisation',
        fontsize=9, fontfamily='serif', fontweight='bold')

    row_labels = ['Cancerous\n(Original)', 'Cancerous\n(Transformed)',
                  'Non-cancerous\n(Original)', 'Non-cancerous\n(Transformed)']

    for ri in range(4):
        cls_idx = ri // 2  # 0=cancer, 1=noncancer
        is_trans = ri % 2 == 1
        files = cancer_files if cls_idx == 0 else noncancer_files
        for ci in range(n_per_class):
            ax = axes[ri][ci]
            if ci < len(files):
                try:
                    arr = mpimg.imread(files[ci])
                    if arr.ndim == 2:
                        arr = np.stack([arr, arr, arr], axis=-1)
                    if arr.dtype != np.uint8:
                        arr = (arr * 255).clip(0, 255).astype(np.uint8)
                    if is_trans:
                        img = transform_img(arr)
                    else:
                        from PIL import Image
                        img_pil = Image.fromarray(arr)
                        img_pil = img_pil.convert('RGB')
                        img = np.array(img_pil).astype(np.float32) / 255.0
                    ax.imshow(img)
                except Exception:
                    color = '#F4A7A7' if cls_idx == 0 else '#AED6F1'
                    ax.imshow(placeholder(row_labels[ri], color=color))
            else:
                ax.imshow(placeholder(row_labels[ri]))
            ax.axis('off')

    plt.tight_layout()
    plt.subplots_adjust(left=0.20, top=0.88)

    # Row labels via fig.text so they're never clipped by tight_layout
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
