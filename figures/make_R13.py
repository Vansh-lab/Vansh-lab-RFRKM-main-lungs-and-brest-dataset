"""R13: t-SNE of DenseNet-121 features (BI train). Panel (a) class, (b) density.
No raw images loaded; source data: features/BI_densenet121_train.npy.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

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

    feat_path   = os.path.join(ROOT, 'features', 'BI_densenet121_train.npy')
    labels_path = os.path.join(ROOT, 'features', 'BI_densenet121_train_labels.npy')
    X = np.load(feat_path)
    y = np.load(labels_path)
    _log_sources('R13', [
        ['R13', 'features', feat_path,   'feature-npy (no raw images)'],
        ['R13', 'labels',   labels_path, 'feature-npy (no raw images)'],
    ])
    print(f"  R13 source: {feat_path}  ({len(X)} samples)")

    # Subsample if large (max 500 for speed)
    rng = np.random.RandomState(42)
    if len(X) > 500:
        idx = rng.choice(len(X), 500, replace=False)
        X = X[idx]
        y = y[idx]

    from sklearn.manifold import TSNE
    tsne = TSNE(n_components=2, perplexity=min(30, len(X) - 1), random_state=42, max_iter=1000)
    Z = tsne.fit_transform(X)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    fig.suptitle('t-SNE of DenseNet-121 Features (BI Dataset, Train Split)',
                 fontsize=10, fontweight='bold', fontfamily='serif')

    # Panel (a): class label
    ax = axes[0]
    colors = {0: '#2471A3', 1: '#CC2222'}
    labels = {0: 'Benign', 1: 'Malignant'}
    for cls in [0, 1]:
        mask = y == cls
        ax.scatter(Z[mask, 0], Z[mask, 1], c=colors[cls], label=labels[cls],
                   alpha=0.65, s=18, linewidths=0.3, edgecolors='white')
    ax.set_title('(a) Class Labels', fontsize=9, fontfamily='serif')
    ax.set_xlabel('t-SNE dim 1', fontsize=8)
    ax.set_ylabel('t-SNE dim 2', fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, framealpha=0.7)
    ax.grid(linestyle='--', alpha=0.3, linewidth=0.5)

    # Panel (b): distance from class centroid (shows within-class structure)
    ax2 = axes[1]
    dist_from_centroid = np.zeros(len(Z))
    for cls in [0, 1]:
        mask = y == cls
        centroid = Z[mask].mean(axis=0)
        dist_from_centroid[mask] = np.linalg.norm(Z[mask] - centroid, axis=1)
    sc = ax2.scatter(Z[:, 0], Z[:, 1], c=dist_from_centroid, cmap='viridis',
                     alpha=0.65, s=18, linewidths=0.3, edgecolors='none')
    plt.colorbar(sc, ax=ax2, label='Dist. from class centroid', shrink=0.8)
    ax2.set_title('(b) Within-class Structure', fontsize=9, fontfamily='serif')
    ax2.set_xlabel('t-SNE dim 1', fontsize=8)
    ax2.set_ylabel('t-SNE dim 2', fontsize=8)
    ax2.tick_params(labelsize=8)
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
