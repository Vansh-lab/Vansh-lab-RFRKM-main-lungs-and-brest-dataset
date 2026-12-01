"""R13: t-SNE of DenseNet-121 features (Lung dataset, all split).
Panel (a): cancerous vs non-cancerous class labels.
Panel (b): CT-like vs histopathology image type (heuristic: 'LC25000' in filename → histopathology;
           otherwise CT-like, e.g. adenocarcinoma-*.png or bengin-IQ-OTHNCCD_*.jpg).
Source: features/Lung_densenet121_all.npy (17461 samples, listdir order).
Labels: derived from folder structure (lung-cancerous → y=1, lung-non-cancerous → y=0).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

LUNG_ROOT = os.path.join(ROOT, 'data', 'Lung', 'lung-cancer-two-class-dataset-combined-4')
LUNG_CANCER_DIR    = os.path.join(LUNG_ROOT, 'lung-cancerous')
LUNG_NONCANCER_DIR = os.path.join(LUNG_ROOT, 'lung-non-cancerous')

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

    feat_path = os.path.join(ROOT, 'features', 'Lung_densenet121_all.npy')
    assert os.path.exists(feat_path), f"R13: features not found: {feat_path}"

    # Build labels + image-type labels in listdir order (matches feature extraction)
    cancer_files    = os.listdir(LUNG_CANCER_DIR)
    noncancer_files = os.listdir(LUNG_NONCANCER_DIR)
    all_fnames = cancer_files + noncancer_files
    # y=1 cancerous, y=0 non-cancerous
    y = np.array([1] * len(cancer_files) + [0] * len(noncancer_files), dtype=np.int32)
    # image type: 'LC25000' in filename → histopathology (H&E stain); else CT-like
    is_histo = np.array(['LC25000' in f for f in all_fnames], dtype=bool)

    n_cancer    = len(cancer_files)
    n_noncancer = len(noncancer_files)
    n_histo_c   = int(np.sum(is_histo[:n_cancer]))
    n_histo_nc  = int(np.sum(is_histo[n_cancer:]))
    print(f"R13 Lung: {n_cancer} cancerous ({n_histo_c} histopathology, {n_cancer-n_histo_c} CT-like)")
    print(f"R13 Lung: {n_noncancer} non-cancerous ({n_histo_nc} histopathology, {n_noncancer-n_histo_nc} CT-like)")

    _log_sources('R13', [
        ['R13', 'features', feat_path, 'feature-npy Lung all (no raw images)'],
        ['R13', 'labels',   LUNG_ROOT, 'folder-based labels (listdir order)'],
    ])

    X = np.load(feat_path).astype(np.float32)
    assert len(X) == len(y), f"R13: feature/label mismatch: {len(X)} vs {len(y)}"
    print(f"  R13 source: {feat_path}  ({len(X)} samples)")

    # Subsample for t-SNE speed: up to 500 total, stratified by class×type (4 strata)
    rng = np.random.RandomState(42)
    strata = {
        (1, True):  np.where((y == 1) & is_histo)[0],
        (1, False): np.where((y == 1) & ~is_histo)[0],
        (0, True):  np.where((y == 0) & is_histo)[0],
        (0, False): np.where((y == 0) & ~is_histo)[0],
    }
    n_per_stratum = 125  # 4 × 125 = 500 total
    sel_idx = []
    for key, candidates in strata.items():
        if len(candidates) == 0:
            print(f"  R13 warning: no samples for stratum {key}")
            continue
        n_pick = min(n_per_stratum, len(candidates))
        sel_idx.append(rng.choice(candidates, n_pick, replace=False))
    sel_idx = np.concatenate(sel_idx)

    X_sub    = X[sel_idx]
    y_sub    = y[sel_idx]
    histo_sub = is_histo[sel_idx]
    print(f"  R13 t-SNE on {len(X_sub)} subsampled points")

    from sklearn.manifold import TSNE
    tsne = TSNE(n_components=2, perplexity=min(30, len(X_sub) - 1),
                random_state=42, max_iter=1000)
    Z = tsne.fit_transform(X_sub)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.suptitle(
        't-SNE of DenseNet-121 Features — Lung Dataset (all split, 500 subsampled)\n'
        'LC25000 filename heuristic: histopathology (H&E) vs CT-like images',
        fontsize=9, fontweight='bold', fontfamily='serif')

    # Panel (a): class label — cancerous vs non-cancerous
    ax = axes[0]
    cls_colors = {1: '#CC2222', 0: '#2471A3'}
    cls_labels  = {1: 'Cancerous', 0: 'Non-cancerous'}
    for cls in [1, 0]:
        mask = y_sub == cls
        ax.scatter(Z[mask, 0], Z[mask, 1],
                   c=cls_colors[cls], label=cls_labels[cls],
                   alpha=0.65, s=14, linewidths=0.2, edgecolors='white')
    ax.set_title('(a) Class Label', fontsize=9, fontfamily='serif')
    ax.set_xlabel('t-SNE dim 1', fontsize=8)
    ax.set_ylabel('t-SNE dim 2', fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, framealpha=0.7)
    ax.grid(linestyle='--', alpha=0.3, linewidth=0.5)

    # Panel (b): image type — CT-like vs histopathology
    ax2 = axes[1]
    type_colors = {True: '#9B59B6', False: '#E67E22'}  # purple=histo, orange=CT-like
    type_labels  = {True: 'Histopathology (LC25000)', False: 'CT-like (non-LC25000)'}
    for is_h in [True, False]:
        mask = histo_sub == is_h
        ax2.scatter(Z[mask, 0], Z[mask, 1],
                    c=type_colors[is_h], label=type_labels[is_h],
                    alpha=0.65, s=14, linewidths=0.2, edgecolors='white')
    ax2.set_title('(b) Image Type (filename heuristic)', fontsize=9, fontfamily='serif')
    ax2.set_xlabel('t-SNE dim 1', fontsize=8)
    ax2.set_ylabel('t-SNE dim 2', fontsize=8)
    ax2.tick_params(labelsize=8)
    ax2.legend(fontsize=8, framealpha=0.7, loc='best')
    ax2.grid(linestyle='--', alpha=0.3, linewidth=0.5)

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R13_tsne.png')
    out_pdf = os.path.join(HERE, 'R13_tsne.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R13 saved: {out_png}')

if __name__ == '__main__':
    make()
