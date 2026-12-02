"""R15: Inference interface mock-up — RFRKM predictions on two real Lung test images.
No grey placeholder: each example panel shows a real 224x224 test image from the Lung TEST split.
Confidence = sigmoid(decision_function) for the predicted class, computed live.
Decision function: RFRKM-scaled (Lung, seed=42, same params as R14).
  Pipeline: image file → Resize(224,224)+ToTensor+Normalize → backbone (DenseNet-121)
            → standardise (train stats) → RFRKM kernel → decision = (1/C)*K_test@dw.
  Confidence = 1/(1+exp(-|decision|)) for the predicted class (high when |score| is large).
No hard-coded values except layout coordinates. All numbers come from results CSV or live compute.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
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
    from sklearn.model_selection import train_test_split
    cancer_files    = os.listdir(LUNG_CANCER_DIR)
    noncancer_files = os.listdir(LUNG_NONCANCER_DIR)
    files  = [(f, 1) for f in cancer_files] + [(f, 0) for f in noncancer_files]
    labels = np.array([lab for _, lab in files])
    idx    = np.arange(len(files))
    tr, te, _, _ = train_test_split(idx, labels, test_size=0.30, stratify=labels, random_state=seed)
    tr, va, _, _ = train_test_split(tr, labels[tr], test_size=0.50, stratify=labels[tr], random_state=seed)
    return {'train': tr, 'val': va, 'test': te}, labels, files

def compute_decision_weights(X_train_std, y_train, params):
    """Pre-compute RFRKM-scaled decision weight vector dw = beta[:,1] - beta[:,0]."""
    sig = params['sig']
    C   = params['C']
    c1  = params['c1']
    n   = X_train_std.shape[0]
    norms   = np.sum(X_train_std ** 2, axis=1)
    sq_dist = norms[:, None] + norms[None, :] - 2.0 * (X_train_std @ X_train_std.T)
    sq_dist = np.maximum(sq_dist, 0.0)
    K = np.exp(-sq_dist / (2.0 * sig)) + X_train_std @ X_train_std.T
    Y = np.zeros((n, 2), dtype=np.float64)
    Y[np.arange(n), y_train.astype(int)] = 1.0
    from scipy.linalg import solve as sp_solve
    A = K / C
    A[np.diag_indices_from(A)] += c1
    beta = sp_solve(A, Y, overwrite_a=True, check_finite=False)
    return beta[:, 1] - beta[:, 0]   # (n,) decision weight vector

def predict_one(feat_1d, X_train_std, dw, params):
    """Compute RFRKM-scaled decision function for a single 1024-d feature vector (numpy)."""
    sig = params['sig']
    C   = params['C']
    diff    = feat_1d[None, :] - X_train_std       # (n, D)
    sq_dist = np.maximum((diff ** 2).sum(axis=1), 0.0)   # (n,)
    K_row   = np.exp(-sq_dist / (2.0 * sig)) + feat_1d @ X_train_std.T  # (n,)
    return float((K_row @ dw) / C)

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    import torch
    import torch.nn as nn
    import torch.nn.functional as F_torch
    import torchvision.transforms as T
    from torchvision.models import densenet121, DenseNet121_Weights
    from PIL import Image

    # Load RFRKM-scaled params (Lung, seed=42, RFRKM-final)
    res_df    = pd.read_csv(RESULTS_CSV)
    rfrkm_row = res_df[(res_df['model'] == 'RFRKM-scaled') & (res_df['seed'] == 42)].iloc[0]
    params    = json.loads(rfrkm_row['best_params'])
    acc_mean  = float(rfrkm_row['accuracy'])  # from results CSV

    # Load timing
    timing_path = os.path.join(ROOT, 'results', 'timing_models.csv')
    lung_path   = os.path.join(ROOT, 'results', 'Lung_summary.csv')
    _log_sources('R15', [
        ['R15', 'timing', timing_path, 'results-csv (no raw images)'],
        ['R15', 'lung',   lung_path,   'results-csv (no raw images)'],
    ])
    timing   = pd.read_csv(timing_path)
    lung_sum = pd.read_csv(lung_path)
    rfrkm_t  = timing[(timing['model'] == 'RFRKM') & (timing['backbone'] == 'densenet121')]
    rfrkm_l  = lung_sum[(lung_sum['model'] == 'RFRKM-final') & (lung_sum['backbone'] == 'densenet121')]
    fit_s    = float(rfrkm_t['fit_s_median'].iloc[0]) if not rfrkm_t.empty else float('nan')
    infer_ms = float(rfrkm_t['infer_ms_per_image'].iloc[0]) if not rfrkm_t.empty else float('nan')
    acc_disp = float(rfrkm_l['accuracy_mean'].iloc[0]) if not rfrkm_l.empty else acc_mean

    # Build Lung train split + features
    split, labels, files = build_lung_split(seed=42)
    X_all   = np.load(FEAT_PATH).astype(np.float64)
    X_train = X_all[split['train']]
    y_train = labels[split['train']]
    mu = X_train.mean(axis=0)
    sd = np.where(X_train.std(axis=0) == 0, 1.0, X_train.std(axis=0))
    X_train_std = (X_train - mu) / sd

    print("R15: computing decision weights...")
    dw = compute_decision_weights(X_train_std, y_train, params)

    # Pick test images: 1 cancerous, 1 non-cancerous (first valid file in test split)
    test_files_lst = [files[i] for i in split['test']]
    rng = random.Random(42)

    def pick_test(y_target):
        candidates = []
        for tf, ty in test_files_lst:
            if ty != y_target:
                continue
            fname    = tf.split('/')[-1]
            abs_dir  = LUNG_CANCER_DIR if ty == 1 else LUNG_NONCANCER_DIR
            abs_path = os.path.join(abs_dir, fname)
            if os.path.exists(abs_path):
                candidates.append(abs_path)
        assert candidates, f"R15: no test image for y={y_target}"
        rng.shuffle(candidates)
        return candidates[0]

    cancer_img    = pick_test(1)
    noncancer_img = pick_test(0)

    # Backbone for feature extraction
    full_model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    full_model.classifier = nn.Identity()
    full_model.eval()
    transform = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])

    def extract_feat(img_path):
        pil  = Image.open(img_path).convert('RGB')
        x    = transform(pil).unsqueeze(0)
        with torch.no_grad():
            out = full_model.features(x)
            out = F_torch.relu(out)
            out = F_torch.adaptive_avg_pool2d(out, (1, 1))
            feat = torch.flatten(out, 1).numpy()[0].astype(np.float64)
        feat_std = (feat - mu) / sd
        return pil, feat_std

    pil_c, feat_c    = extract_feat(cancer_img)
    pil_nc, feat_nc  = extract_feat(noncancer_img)

    score_c   = predict_one(feat_c,  X_train_std, dw, params)
    score_nc  = predict_one(feat_nc, X_train_std, dw, params)

    # Confidence: sigmoid of |score| (high when model is far from decision boundary)
    def conf_pct(score, y_target):
        """Confidence = sigmoid(|decision|)*100 for the predicted class."""
        return 100.0 / (1.0 + np.exp(-abs(score)))

    conf_c  = conf_pct(score_c,  1)
    conf_nc = conf_pct(score_nc, 0)
    pred_c  = 'CANCEROUS'     if score_c  >= 0 else 'NON-CANCEROUS'
    pred_nc = 'NON-CANCEROUS' if score_nc <  0 else 'CANCEROUS'

    print(f"R15 cancerous   img: score={score_c:.4f} -> {pred_c}, conf={conf_c:.2f}%")
    print(f"R15 noncancerous img: score={score_nc:.4f} -> {pred_nc}, conf={conf_nc:.2f}%")

    # Log image sources
    sources_extra = [
        ['R15', 'cancer_example',    cancer_img,    'Lung-cancerous (test split)'],
        ['R15', 'noncancer_example', noncancer_img, 'Lung-noncancerous (test split)'],
    ]
    # append to existing R15 sources
    csv_path = os.path.join(ROOT, 'results', 'figure_image_sources.csv')
    cols = ['figure', 'panel', 'source_file', 'source_type']
    df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame(columns=cols)
    df = df[df['figure'] != 'R15']
    rows_extra = [
        ['R15', 'timing', timing_path, 'results-csv (no raw images)'],
        ['R15', 'lung',   lung_path,   'results-csv (no raw images)'],
    ] + sources_extra
    df = pd.concat([df, pd.DataFrame(rows_extra, columns=cols)], ignore_index=True)
    df.to_csv(csv_path, index=False)

    # ---- Figure ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.5))
    fig.patch.set_facecolor('#F8F9FA')

    titles = ['Cancerous Example', 'Non-cancerous Example']
    imgs   = [pil_c, pil_nc]
    scores = [score_c, score_nc]
    confs  = [conf_c, conf_nc]
    preds  = [pred_c, pred_nc]
    banner_colors = ['#E74C3C', '#27AE60']
    text_colors   = ['white', 'white']

    for col, ax in enumerate(axes):
        ax.set_facecolor('#F8F9FA')
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 11)
        ax.axis('off')

        # Title
        title_box = FancyBboxPatch((0.1, 9.6), 9.8, 1.0, boxstyle='round,pad=0.05',
                                    facecolor='#2C3E50', edgecolor='none', zorder=2)
        ax.add_patch(title_box)
        ax.text(5, 10.1, f'Lung Cancer RFRKM — {titles[col]}',
                ha='center', va='center', fontsize=8.5, color='white',
                fontfamily='serif', fontweight='bold', clip_on=False)

        # Real image
        img_ax = ax.inset_axes([0.05, 0.42, 0.9, 0.52])
        img_arr = np.array(imgs[col].resize((224, 224)))
        img_ax.imshow(img_arr)
        img_ax.axis('off')
        img_ax.set_title('Input image (Lung test split, 224×224)', fontsize=7,
                          fontfamily='serif', pad=2)

        # Prediction banner
        pred_box = FancyBboxPatch((0.5, 0.2), 9.0, 3.5, boxstyle='round,pad=0.1',
                                   facecolor=banner_colors[col], edgecolor='none', zorder=2)
        ax.add_patch(pred_box)
        ax.text(5.0, 2.6, preds[col], ha='center', va='center',
                fontsize=15, fontweight='bold', color='white', fontfamily='serif')
        ax.text(5.0, 1.75, f'Confidence: {confs[col]:.2f}%',
                ha='center', va='center', fontsize=9, color='white', fontfamily='serif')
        ax.text(5.0, 1.0, f'RFRKM-scaled decision = {scores[col]:.4f}',
                ha='center', va='center', fontsize=7.5, color='white',
                fontstyle='italic', fontfamily='serif')
        ax.text(5.0, 0.4, f'conf = sigmoid(|score|) = {confs[col]:.2f}%',
                ha='center', va='center', fontsize=6.5, color='white',
                fontstyle='italic', fontfamily='serif')

    # Shared model info row (bottom)
    fig.text(0.5, 0.02,
             f'Backbone: DenseNet-121 | RFRKM-scaled (sig={params["sig"]}, c1={params["c1"]}, C={params["C"]}) | '
             f'Fit: {fit_s*1000:.1f} ms | Infer: {infer_ms:.2f} ms/img | Lung test acc: {acc_disp:.2f}%',
             ha='center', va='bottom', fontsize=7, fontstyle='italic',
             color='#777', fontfamily='serif')

    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    out_png = os.path.join(HERE, 'R15_interface.png')
    out_pdf = os.path.join(HERE, 'R15_interface.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R15 saved: {out_png}')

if __name__ == '__main__':
    make()
