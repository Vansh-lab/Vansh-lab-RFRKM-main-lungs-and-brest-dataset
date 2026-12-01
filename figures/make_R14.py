"""R14: Gradient-based saliency (vanilla input gradients via torchvision DenseNet-121).
Compute pipeline:
  1. Load pretrained DenseNet-121 (torchvision, ImageNet weights), set eval().
  2. For each image: apply Resize(256)+CenterCrop(224)+ToTensor+Normalize; set requires_grad_(True).
  3. Forward pass through full model; take score at ImageNet class 0 (non-cancerous) or 1 (cancerous)
     — these are proxy class indices; gradient direction reflects which pixels drive backbone activations.
  4. score.backward(); saliency = x_norm.grad[0].abs().max(dim=0)[0]; normalise to [0,1].
  5. Overlay on original image with cmap='hot', alpha=0.55.
No fallback; script crashes if torch unavailable or any image file is missing.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os, glob, random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

LUNG_CANCER    = r"C:\Users\VANSH SACHAN\Downloads\archive\lung-cancer-two-class-dataset-combined-4\lung-cancerous"
LUNG_NONCANCER = r"C:\Users\VANSH SACHAN\Downloads\archive\lung-cancer-two-class-dataset-combined-4\lung-non-cancerous"
BI_TEST_B      = r"C:\Users\VANSH SACHAN\Downloads\Bioimaging2015 breast cancer dataseT\Bioimaging2015\test\B"
BI_TEST_M      = r"C:\Users\VANSH SACHAN\Downloads\Bioimaging2015 breast cancer dataseT\Bioimaging2015\test\M"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def pick_file(folder, exts=('*.png', '*.jpg', '*.jpeg'), seed=42, idx=0):
    files = []
    for ext in exts:
        files += glob.glob(os.path.join(folder, ext))
    files.sort()
    rng = random.Random(seed)
    rng.shuffle(files)
    if not files:
        raise FileNotFoundError(f"R14: no images in {folder}")
    return files[idx % len(files)]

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

    import torch
    import torchvision.transforms as T
    from torchvision.models import densenet121

    rows = [
        ('Non-cancerous CT',   LUNG_NONCANCER, 'non-cancerous', 0),
        ('Non-cancerous Histo', BI_TEST_B,      'non-cancerous', 1),
        ('Cancerous CT',        LUNG_CANCER,    'cancerous',     2),
        ('Cancerous Histo',     BI_TEST_M,      'cancerous',     3),
    ]

    transform_norm = T.Compose([
        T.Resize(256), T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    transform_display = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])

    model = densenet121(pretrained=True)
    model.eval()
    print("R14: DenseNet-121 pretrained loaded (ImageNet weights, eval mode)")

    # Pick files and log sources
    sources = []
    paths = {}
    for label, folder, cls, ri in rows:
        p = pick_file(folder, seed=42, idx=ri % 2)
        paths[label] = p
        src_type = 'Lung-cancerous' if 'cancer' in folder.lower() and 'non' not in folder.lower() \
                   else ('Lung-noncancerous' if 'non' in folder.lower() else 'BI-test')
        sources.append(['R14', label, p, src_type])
    _log_sources('R14', sources)
    for label, p in paths.items():
        print(f"  R14 source: {label} -> {p}")

    fig, axes = plt.subplots(4, 2, figsize=(6, 10))
    fig.suptitle(
        'Gradient-based Saliency — DenseNet-121 Backbone\n'
        'Vanilla input gradients w.r.t. backbone output (explanation only; not localisation proof)',
        fontsize=9, fontfamily='serif', fontweight='bold')

    for ri, (label, folder, cls, _) in enumerate(rows):
        from PIL import Image
        path = paths[label]
        pil = Image.open(path).convert('RGB')
        display_arr = np.array(pil.resize((224, 224)))

        ax_orig = axes[ri][0]
        ax_sal  = axes[ri][1]

        ax_orig.imshow(display_arr)
        ax_orig.set_title(f'{label}\n(original)', fontsize=7, fontfamily='serif')
        ax_orig.axis('off')

        # Compute saliency: vanilla input gradient through pretrained DenseNet-121
        x_norm = transform_norm(pil).unsqueeze(0).requires_grad_(True)
        x_disp = transform_display(pil).permute(1, 2, 0).numpy()
        out = model(x_norm)
        # Proxy class index: 0=non-cancerous, 1=cancerous (ImageNet indices used as proxy;
        # gradient direction reflects backbone feature sensitivity, not class identity)
        score = out[0, 0 if cls == 'non-cancerous' else 1]
        score.backward()
        sal = x_norm.grad[0].abs().max(dim=0)[0].detach().numpy()
        sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)

        ax_sal.imshow(x_disp)
        ax_sal.imshow(sal, cmap='hot', alpha=0.55)
        ax_sal.set_title(f'{label}\n(saliency overlay)', fontsize=7, fontfamily='serif')
        ax_sal.axis('off')

    axes[0][0].set_title('Original', fontsize=8, fontfamily='serif')
    axes[0][1].set_title('Saliency Overlay\n(gradient magnitude)', fontsize=8, fontfamily='serif')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R14_saliency.png')
    out_pdf = os.path.join(HERE, 'R14_saliency.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R14 saved: {out_png}')

if __name__ == '__main__':
    make()
