"""R6: Prediction table — RFRKM vs SVM-RBF on 12 BI test images (6 B + 6 M stratified).
Images: BI test split, features/BI_densenet121_test_files.csv (fixed stratified order).
Predictions: re-computed from BI_densenet121_{train,test}.npy with best_params from
             results/BI_paper_densenet121.csv (run = first row; see printed run/seed).
No try/except fallback; script crashes if any image file is missing.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

BI_TEST = r"C:\Users\VANSH SACHAN\Downloads\Bioimaging2015 breast cancer dataseT\Bioimaging2015\test"

def rfrkm_predict(X_train, y_train, X_test, params):
    from scipy.spatial.distance import cdist
    sig = params.get('sig', 1.0)
    C   = params.get('C', 1.0)
    c1  = params.get('c1', 1.0)
    n = X_train.shape[0]
    sq_dist = cdist(X_train, X_train, 'sqeuclidean')
    K = np.exp(-sq_dist / (2 * sig**2)) + X_train @ X_train.T
    Y = (y_train == 1).astype(float) * 2 - 1
    beta = np.linalg.solve(K / C + c1 * np.eye(n), Y)
    sq_test = cdist(X_test, X_train, 'sqeuclidean')
    K_test = np.exp(-sq_test / (2 * sig**2)) + X_test @ X_train.T
    return (K_test @ beta >= 0).astype(int)

def svm_predict(X_train, y_train, X_test, params):
    from sklearn.svm import SVC
    C     = params.get('C', 1.0)
    gamma = params.get('gamma', 'scale')
    if gamma == 'scale':
        gamma = 1.0 / (X_train.shape[1] * X_train.var())
    clf = SVC(C=C, gamma=gamma, kernel='rbf')
    clf.fit(X_train, y_train)
    return clf.predict(X_test)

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

    feat_dir = os.path.join(ROOT, 'features')
    X_train = np.load(os.path.join(feat_dir, 'BI_densenet121_train.npy'))
    y_train = np.load(os.path.join(feat_dir, 'BI_densenet121_train_labels.npy'))
    X_test  = np.load(os.path.join(feat_dir, 'BI_densenet121_test.npy'))
    y_test  = np.load(os.path.join(feat_dir, 'BI_densenet121_test_labels.npy'))
    test_files = pd.read_csv(os.path.join(feat_dir, 'BI_densenet121_test_files.csv'))

    # Load best params — first run in BI_paper_densenet121.csv
    res = pd.read_csv(os.path.join(ROOT, 'results', 'BI_paper_densenet121.csv'))
    rfrkm_row = res[res['model'] == 'RFRKM'].iloc[0]
    svm_row   = res[res['model'] == 'SVM-RBF'].iloc[0]
    rfrkm_params = json.loads(rfrkm_row['best_params'])
    svm_params   = json.loads(svm_row['best_params'])
    run_name = rfrkm_row.get('run', 'unknown')
    print(f"R6 predictions: run={run_name}, RFRKM params={rfrkm_params}, SVM params={svm_params}")

    rfrkm_preds = rfrkm_predict(X_train, y_train, X_test, rfrkm_params)
    svm_preds   = svm_predict(X_train, y_train, X_test, svm_params)

    # Stratified selection: 6 Benign (label=0) + 6 Malignant (label=1), interleaved
    df_B = test_files[test_files['label'] == 0].iloc[:6].reset_index()
    df_M = test_files[test_files['label'] == 1].iloc[:6].reset_index()
    n_per = 6
    # interleave B, M, B, M, ... (positions 0,2,4,6,8,10 = B; 1,3,5,7,9,11 = M)
    sel_indices = []  # original indices into X_test/y_test
    sel_rows    = []  # corresponding test_files rows
    for i in range(n_per):
        sel_indices.append(df_B['index'].iloc[i])
        sel_rows.append(df_B.iloc[i])
        sel_indices.append(df_M['index'].iloc[i])
        sel_rows.append(df_M.iloc[i])

    n_show = len(sel_indices)   # 12
    n_cols = 4

    # Verify all 12 image files exist before drawing anything
    img_paths = []
    for row in sel_rows:
        rel = row['file']
        p = os.path.join(BI_TEST, rel.replace('/', os.sep))
        if not os.path.exists(p):
            raise FileNotFoundError(f"R6: test image missing: {p}")
        img_paths.append(p)

    # Count ✓/✗ for report
    rf_correct = sum(rfrkm_preds[si] == y_test[si] for si in sel_indices)
    sv_correct = sum(svm_preds[si]   == y_test[si] for si in sel_indices)
    n_B = sum(y_test[si] == 0 for si in sel_indices)
    n_M = sum(y_test[si] == 1 for si in sel_indices)
    print(f"R6 shown: {n_B} Benign + {n_M} Malignant = {n_show} images")
    print(f"R6 RFRKM: {rf_correct}/{n_show} correct | SVM-RBF: {sv_correct}/{n_show} correct")

    # Log sources
    sources = []
    for i, (p, row) in enumerate(zip(img_paths, sel_rows)):
        cls_str = 'BI-test-B' if row['label'] == 0 else 'BI-test-M'
        sources.append(['R6', f'img_{i:02d}_{row["class_name"]}', p, cls_str])
    sources.append(['R6', 'features_train',
                    os.path.join(feat_dir, 'BI_densenet121_train.npy'), 'feature-npy'])
    sources.append(['R6', 'features_test',
                    os.path.join(feat_dir, 'BI_densenet121_test.npy'), 'feature-npy'])
    sources.append(['R6', 'best_params',
                    os.path.join(ROOT, 'results', 'BI_paper_densenet121.csv'),
                    f'results-csv run={run_name}'])
    _log_sources('R6', sources)
    for p in img_paths:
        print(f"  R6 image: {p}")

    fig = plt.figure(figsize=(9, 7.5))
    fig.suptitle(
        f'Sample Test Images: RFRKM vs SVM-RBF Predictions (BI dataset, DenseNet-121 features)\n'
        f'6 Benign + 6 Malignant from test split (run={run_name}, stratified fixed order); '
        f'RFRKM: {rf_correct}/{n_show} OK, SVM: {sv_correct}/{n_show} OK',
        fontsize=8, fontfamily='serif', fontweight='bold')

    for i, (si, row, p) in enumerate(zip(sel_indices, sel_rows, img_paths)):
        block = i // n_cols
        col   = i % n_cols
        ax_img = fig.add_subplot(6, n_cols, block * 2 * n_cols + col + 1)
        img = mpimg.imread(p)
        ax_img.imshow(img, cmap='gray' if img.ndim == 2 else None)
        ax_img.axis('off')
        true_lbl = 'B' if y_test[si] == 0 else 'M'
        ax_img.set_title(f'True: {true_lbl}', fontsize=7, fontfamily='serif', pad=1)

        ax_ann = fig.add_subplot(6, n_cols, (block * 2 + 1) * n_cols + col + 1)
        ax_ann.axis('off')
        rf_ok = rfrkm_preds[si] == y_test[si]
        sv_ok = svm_preds[si]   == y_test[si]
        ax_ann.text(0.3, 0.6, f'RFRKM: {"OK" if rf_ok else "WRONG"}',
                    ha='center', va='center', fontsize=9,
                    color='#1A8C1A' if rf_ok else '#CC2222',
                    fontfamily='serif', fontweight='bold',
                    transform=ax_ann.transAxes)
        ax_ann.text(0.3, 0.1, f'SVM:   {"OK" if sv_ok else "WRONG"}',
                    ha='center', va='center', fontsize=9,
                    color='#1A8C1A' if sv_ok else '#CC2222',
                    fontfamily='serif', fontweight='bold',
                    transform=ax_ann.transAxes)

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R6_predictions.png')
    out_pdf = os.path.join(HERE, 'R6_predictions.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R6 saved: {out_png}')

if __name__ == '__main__':
    make()
