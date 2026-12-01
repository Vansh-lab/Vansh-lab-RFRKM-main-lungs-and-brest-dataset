"""R14: Gradient saliency — RFRKM class score (NOT ImageNet head).
Compute pipeline:
  1. Load pretrained DenseNet-121 (torchvision IMAGENET1K_V1), set eval().
     Replace classifier with Identity so output = 1024-d backbone features.
     Disable inplace ReLU to avoid autograd issues.
  2. For each image: apply Resize(224,224)+ToTensor+Normalize (matches extract_lung.py).
     Set requires_grad_(True) on the normalised 224x224 tensor.
  3. Forward: x_norm -> backbone -> feat (1024-d) -> standardise with X_train mean/std
     -> RFRKM decision function (score[:,1] - score[:,0]).
     All kernel ops in torch (differentiable). Beta pre-computed in numpy (constant).
  4. decision.backward(); saliency = x_norm.grad[0].abs().max(dim=0)[0]; normalise [0,1].
  5. Overlay with cmap='hot', alpha=0.55.
Model: RFRKM-scaled (picked by select_final_rfrkm on val, seed=42).
       Params: sig=1.0 (sigma^2), c1=10.0, C=1e-5 from Lung_frozen_densenet121.csv.
       Kernel: K = exp(-||a-b||^2/(2*sig)) + a.b^T  (sig = sigma^2 as in rfrkm.py).
Images: 4 from Lung TEST split (seed=42), determined by LC25000 filename heuristic:
  - non-cancerous CT-like, non-cancerous histopathology (LC25000)
  - cancerous CT-like,     cancerous histopathology (LC25000)
No fallback; script crashes (ImportError/FileNotFoundError/AssertionError) if anything missing.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os, json, random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

LUNG_ROOT          = os.path.join(ROOT, 'data', 'Lung', 'lung-cancer-two-class-dataset-combined-4')
LUNG_CANCER_DIR    = os.path.join(LUNG_ROOT, 'lung-cancerous')
LUNG_NONCANCER_DIR = os.path.join(LUNG_ROOT, 'lung-non-cancerous')
FEAT_PATH          = os.path.join(ROOT, 'features', 'Lung_densenet121_all.npy')
RESULTS_CSV        = os.path.join(ROOT, 'results', 'Lung_frozen_densenet121.csv')

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def _log_sources(figure, records):
    csv_path = os.path.join(ROOT, 'results', 'figure_image_sources.csv')
    cols = ['figure', 'panel', 'source_file', 'source_type']
    df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame(columns=cols)
    df = df[df['figure'] != figure]
    df = pd.concat([df, pd.DataFrame(records, columns=cols)], ignore_index=True)
    df.to_csv(csv_path, index=False)

def build_lung_split(seed=42):
    """Build Lung file list in listdir order (identical to feature extraction) and apply 35/35/30 split."""
    from sklearn.model_selection import train_test_split
    cancer_files    = os.listdir(LUNG_CANCER_DIR)
    noncancer_files = os.listdir(LUNG_NONCANCER_DIR)
    # row index preserves listdir order: cancerous block first, then non-cancerous
    files  = [(f, 1) for f in cancer_files] + [(f, 0) for f in noncancer_files]
    n      = len(files)
    labels = np.array([lab for _, lab in files])
    idx    = np.arange(n)
    tr, te, _, _  = train_test_split(idx, labels, test_size=0.30, stratify=labels, random_state=seed)
    tr, va, _, _  = train_test_split(tr, labels[tr], test_size=0.50, stratify=labels[tr], random_state=seed)
    return {'train': tr, 'val': va, 'test': te}, labels, files

def compute_beta(X_train, y_train, params):
    """Pre-compute RFRKM-scaled beta from training data (numpy, constant).
    Kernel: K = exp(-||a-b||^2 / (2*sig)) + a.b^T  where sig = sigma^2 (rfrkm.py convention).
    Y: two-column one-hot {0,1}; raw_scores = (1/C)*K_test@beta; decision = score[:,1]-score[:,0].
    """
    sig = params['sig']   # sigma^2 (NOT sigma)
    C   = params['C']
    c1  = params['c1']
    n, d = X_train.shape
    # Pairwise sq distances via BLAS trick: ||x-y||^2 = ||x||^2 + ||y||^2 - 2 x.y^T
    norms  = np.sum(X_train**2, axis=1)
    sq_dist = norms[:, None] + norms[None, :] - 2.0 * (X_train @ X_train.T)
    sq_dist = np.maximum(sq_dist, 0.0)
    K = np.exp(-sq_dist / (2.0 * sig)) + X_train @ X_train.T   # (n, n)
    # Two-column one-hot Y: col0 = non-cancerous, col1 = cancerous
    Y = np.zeros((n, 2), dtype=np.float64)
    Y[np.arange(n), y_train.astype(int)] = 1.0
    # Solve: (K/C + c1*I) @ beta = Y  (scipy.linalg.solve is more stable)
    from scipy.linalg import solve as sp_solve
    A = K / C
    A[np.diag_indices_from(A)] += c1   # (K/C + c1*I)
    beta = sp_solve(A, Y, overwrite_a=True, check_finite=False)
    return beta  # (n, 2)

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.transforms as T
    from torchvision.models import densenet121, DenseNet121_Weights
    from PIL import Image

    # Load RFRKM-final params for Lung seed=42 (picked=RFRKM-scaled)
    res_df = pd.read_csv(RESULTS_CSV)
    rfrkm_row = res_df[(res_df['model'] == 'RFRKM-scaled') & (res_df['seed'] == 42)].iloc[0]
    params = json.loads(rfrkm_row['best_params'])
    print(f"R14: Lung RFRKM-scaled params (seed42, final): {params}")

    # Build split (listdir order = same as feature extraction)
    split, labels, files = build_lung_split(seed=42)
    X_all   = np.load(FEAT_PATH).astype(np.float64)      # (17461, 1024)
    X_train = X_all[split['train']]
    y_train = labels[split['train']]
    test_indices   = split['test']
    test_labels    = labels[test_indices]
    test_files_lst = [files[i] for i in test_indices]
    print(f"R14: train={len(X_train)}, test={len(test_indices)}")

    # Standardise with train statistics (RFRKM-scaled)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    X_train_std = (X_train - mu) / sd

    # Pre-compute beta (expensive, done once)
    print(f"R14: computing RFRKM beta on {len(X_train_std)} training samples ...")
    beta_np = compute_beta(X_train_std, y_train, params)   # (n_train, 2)
    # decision_weight = beta[:,1] - beta[:,0]  (for decision = K_test @ dw / C)
    dw_np = (beta_np[:, 1] - beta_np[:, 0])               # (n_train,)

    # Convert to torch
    X_tr_t = torch.tensor(X_train_std, dtype=torch.float32)   # (n_train, 1024)
    dw_t   = torch.tensor(dw_np,       dtype=torch.float32)   # (n_train,)
    mu_t   = torch.tensor(mu,          dtype=torch.float32)
    sd_t   = torch.tensor(sd,          dtype=torch.float32)
    C      = params['C']
    sig    = params['sig']   # sigma^2

    # Build backbone: DenseNet-121 with Identity classifier (output = 1024-d)
    full_model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    full_model.classifier = nn.Identity()
    full_model.eval()
    # Disable inplace ReLU to avoid autograd issues with dense connections
    for m in full_model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False

    def backbone_fwd(x_in):
        """DenseNet-121 1024-d feature extraction matching extract_lung.py."""
        out = full_model.features(x_in)
        out = F.relu(out)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        return torch.flatten(out, 1)   # (1, 1024)

    def rfrkm_decision(feat_std):
        """Differentiable RFRKM-scaled decision = (1/C) * K_test @ dw.
        feat_std: (1, D) standardised feature tensor.
        K formula: exp(-||a-b||^2 / (2*sig)) + a.b^T  (sig = sigma^2).
        """
        diff    = feat_std - X_tr_t                              # (n, D)
        sq_dist = (diff ** 2).sum(dim=1)                         # (n,)
        K_row   = torch.exp(-sq_dist / (2.0 * sig)) + (feat_std @ X_tr_t.T).squeeze(0)  # (n,)
        return (K_row @ dw_t) / C

    # Preprocessing matching extract_lung.py: Resize(224,224), ToTensor, Normalize
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # Select 4 test images: (y, is_lc25k) for each of 4 target types
    target_types = [
        ('Non-cancerous CT\n(non-LC25000)', 0, False),
        ('Non-cancerous Histo\n(LC25000)', 0, True),
        ('Cancerous CT\n(non-LC25000)', 1, False),
        ('Cancerous Histo\n(LC25000)', 1, True),
    ]
    rows_to_show = []
    rng = random.Random(42)
    for label_desc, y_target, is_lc in target_types:
        candidates = []
        for local_i, (tf, ty) in enumerate(test_files_lst):
            if ty != y_target:
                continue
            has_lc = 'LC25000' in tf
            if has_lc != is_lc:
                continue
            fname   = tf.split('/')[-1]
            abs_dir = LUNG_CANCER_DIR if ty == 1 else LUNG_NONCANCER_DIR
            abs_path = os.path.join(abs_dir, fname)
            if os.path.exists(abs_path):
                candidates.append((local_i, tf, abs_path))
        assert candidates, f"R14: no test images for {label_desc!r} (y={y_target}, lc={is_lc})"
        rng.shuffle(candidates)
        rows_to_show.append((label_desc, candidates[0][1], candidates[0][2], y_target))

    # Log sources
    sources = []
    for label_desc, rel_path, abs_path, y_target in rows_to_show:
        st = 'Lung-cancerous' if y_target == 1 else 'Lung-noncancerous'
        sources.append(['R14', label_desc.split('\n')[0], abs_path, st])
    _log_sources('R14', sources)
    for _, _, abs_path, _ in rows_to_show:
        print(f"  R14 source: {abs_path}")

    # Build figure
    fig, axes = plt.subplots(4, 2, figsize=(6, 11))
    fig.suptitle(
        'Gradient Saliency — RFRKM Class Score (Lung, DenseNet-121 backbone)\n'
        'Pipeline: input px → backbone → standardise (train stats) → RFRKM-scaled decision function\n'
        'CT-like vs histopathology: LC25000 filename heuristic (caption)',
        fontsize=7.5, fontfamily='serif', fontweight='bold')

    for ri, (label_desc, rel_path, abs_path, y_target) in enumerate(rows_to_show):
        pil = Image.open(abs_path).convert('RGB')
        x_norm  = transform(pil).unsqueeze(0)
        x_grad  = x_norm.detach().requires_grad_(True)   # gradient node

        # Forward: backbone → standardise → RFRKM decision
        feat_raw = backbone_fwd(x_grad)                   # (1, 1024)
        feat_std = (feat_raw - mu_t) / sd_t               # standardise with train stats
        decision = rfrkm_decision(feat_std)               # scalar

        decision.backward()
        sal = x_grad.grad[0].abs().max(dim=0)[0].detach().numpy()
        sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)

        display_arr = np.array(pil.resize((224, 224)))
        ax_orig = axes[ri][0]
        ax_sal  = axes[ri][1]

        ax_orig.imshow(display_arr)
        ax_orig.axis('off')
        ax_orig.set_title(label_desc, fontsize=7, fontfamily='serif', pad=2)

        ax_sal.imshow(display_arr)
        ax_sal.imshow(sal, cmap='hot', alpha=0.55)
        ax_sal.axis('off')
        pred_lbl = 'Cancerous' if decision.item() >= 0 else 'Non-cancerous'
        ax_sal.set_title(f'decision={decision.item():.3f} → {pred_lbl}',
                         fontsize=6.5, fontfamily='serif', pad=2)
        print(f"  R14 {label_desc!r}: decision={decision.item():.4f}, pred={pred_lbl}")

    axes[0][0].set_title('Original', fontsize=8, fontfamily='serif')
    axes[0][1].set_title('Saliency Overlay\n(RFRKM decision gradient)', fontsize=8, fontfamily='serif')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R14_saliency.png')
    out_pdf = os.path.join(HERE, 'R14_saliency.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R14 saved: {out_png}')

if __name__ == '__main__':
    make()
