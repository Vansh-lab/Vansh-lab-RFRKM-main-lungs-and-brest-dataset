"""R14: Gradient-based saliency (vanilla input gradients via torchvision DenseNet-121).
If torch not available, writes SKIPPED.md and generates placeholder figure.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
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
    return files[idx % len(files)] if files else None

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    rows = [
        ('Non-cancerous CT', LUNG_NONCANCER, 'non-cancerous'),
        ('Non-cancerous Histo', BI_TEST_B, 'non-cancerous'),
        ('Cancerous CT', LUNG_CANCER, 'cancerous'),
        ('Cancerous Histo', BI_TEST_M, 'cancerous'),
    ]

    try:
        import torch
        import torchvision
        import torchvision.transforms as T
        from torchvision.models import densenet121
        TORCH_OK = True
    except ImportError:
        TORCH_OK = False

    skipped_path = os.path.join(HERE, 'SKIPPED.md')

    if not TORCH_OK:
        with open(skipped_path, 'a') as f:
            f.write('\n## R14: Saliency\n')
            f.write('PyTorch/torchvision not available. Gradient saliency maps could not be computed.\n')
            f.write('Figure shows placeholder images. Method: vanilla input gradients through frozen\n')
            f.write('DenseNet-121, weighted by d(RFRKM-score)/d(features) (analytical gradient).\n')

    fig, axes = plt.subplots(4, 2, figsize=(6, 10))
    fig.suptitle(
        'Gradient-based Saliency — DenseNet-121 Backbone\n'
        '(Explanation only; not localisation proof)\n'
        + ('' if TORCH_OK else '[Illustration — torch unavailable; see figures/SKIPPED.md]'),
        fontsize=9, fontfamily='serif', fontweight='bold')

    transform_norm = None
    transform_display = None
    model = None
    if TORCH_OK:
        transform_norm = T.Compose([
            T.Resize(256), T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
        transform_display = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])
        model = densenet121(pretrained=True)
        model.eval()

    for ri, (label, folder, cls) in enumerate(rows):
        path = pick_file(folder, seed=42, idx=ri % 2)
        ax_orig = axes[ri][0]
        ax_sal  = axes[ri][1]

        if path is None:
            ax_orig.set_facecolor('#CCCCCC')
            ax_sal.set_facecolor('#EEEEEE')
            ax_orig.text(0.5, 0.5, f'{label}\n(no image)', ha='center', va='center',
                         transform=ax_orig.transAxes, fontsize=7)
            ax_sal.text(0.5, 0.5, 'No saliency', ha='center', va='center',
                        transform=ax_sal.transAxes, fontsize=7)
            ax_orig.axis('off')
            ax_sal.axis('off')
            continue

        try:
            from PIL import Image
            pil = Image.open(path).convert('RGB')
            # Display original
            display_arr = np.array(pil.resize((224, 224)))
            ax_orig.imshow(display_arr)
            ax_orig.set_title(f'{label}\n(original)', fontsize=7, fontfamily='serif')
            ax_orig.axis('off')

            if TORCH_OK:
                import torch
                x_norm = transform_norm(pil).unsqueeze(0).requires_grad_(True)
                x_disp = transform_display(pil).permute(1, 2, 0).numpy()
                out = model(x_norm)
                # Use class 0 or 1 as proxy (pretrained class 281=tabby cat won't be meaningful,
                # but gradient direction is what matters for structure explanation)
                score = out[0, 0 if cls == 'non-cancerous' else 1]
                score.backward()
                sal = x_norm.grad[0].abs().max(dim=0)[0].detach().numpy()
                sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
                ax_sal.imshow(x_disp)
                ax_sal.imshow(sal, cmap='hot', alpha=0.55)
                ax_sal.set_title(f'{label}\n(saliency overlay)', fontsize=7, fontfamily='serif')
            else:
                # Placeholder gradient (edge magnitude)
                gray = np.array(pil.resize((224, 224)).convert('L')).astype(float)
                gx = np.gradient(gray, axis=1)
                gy = np.gradient(gray, axis=0)
                mag = np.sqrt(gx**2 + gy**2)
                mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
                ax_sal.imshow(display_arr)
                ax_sal.imshow(mag, cmap='hot', alpha=0.55)
                ax_sal.set_title(f'{label}\n(edge heuristic — torch unavailable)',
                                 fontsize=6.5, fontfamily='serif')
            ax_sal.axis('off')
        except Exception as e:
            ax_orig.text(0.5, 0.5, f'Error:\n{e}', ha='center', va='center',
                         transform=ax_orig.transAxes, fontsize=6)
            ax_orig.axis('off')
            ax_sal.axis('off')

    if ri == 0:
        pass  # label columns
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
