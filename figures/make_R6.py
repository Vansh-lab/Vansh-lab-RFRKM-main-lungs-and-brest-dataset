"""R6: Prediction tick/cross table — RFRKM vs SVM-RBF on first 12 BI test images."""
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
    C = params.get('C', 1.0)
    c1 = params.get('c1', 1.0)
    n = X_train.shape[0]
    # RBF kernel
    sq_dist = cdist(X_train, X_train, 'sqeuclidean')
    K_rbf = np.exp(-sq_dist / (2 * sig**2))
    # Linear kernel
    K_lin = X_train @ X_train.T
    K = K_rbf + K_lin
    Y = (y_train == 1).astype(float) * 2 - 1  # +1/-1
    beta = np.linalg.solve(K / C + c1 * np.eye(n), Y)
    # Test kernel
    sq_test = cdist(X_test, X_train, 'sqeuclidean')
    K_rbf_test = np.exp(-sq_test / (2 * sig**2))
    K_lin_test = X_test @ X_train.T
    K_test = K_rbf_test + K_lin_test
    scores = K_test @ beta
    return (scores >= 0).astype(int)

def svm_predict(X_train, y_train, X_test, params):
    from sklearn.svm import SVC
    C = params.get('C', 1.0)
    gamma = params.get('gamma', 'scale')
    if gamma == 'scale':
        gamma = 1.0 / (X_train.shape[1] * X_train.var())
    clf = SVC(C=C, gamma=gamma, kernel='rbf')
    clf.fit(X_train, y_train)
    return clf.predict(X_test)

def make():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = ['DejaVu Serif']

    # Load features
    X_train = np.load(os.path.join(ROOT, 'features', 'BI_densenet121_train.npy'))
    y_train = np.load(os.path.join(ROOT, 'features', 'BI_densenet121_train_labels.npy'))
    X_test = np.load(os.path.join(ROOT, 'features', 'BI_densenet121_test.npy'))
    y_test = np.load(os.path.join(ROOT, 'features', 'BI_densenet121_test_labels.npy'))
    test_files = pd.read_csv(os.path.join(ROOT, 'features', 'BI_densenet121_test_files.csv'))

    # Get best params
    res = pd.read_csv(os.path.join(ROOT, 'results', 'BI_paper_densenet121.csv'))
    rfrkm_row = res[res['model'] == 'RFRKM'].iloc[0]
    rfrkm_params = json.loads(rfrkm_row['best_params'])

    svm_row = res[res['model'] == 'SVM-RBF'].iloc[0]
    svm_params = json.loads(svm_row['best_params'])

    # Predict
    rfrkm_preds = rfrkm_predict(X_train, y_train, X_test, rfrkm_params)
    svm_preds = svm_predict(X_train, y_train, X_test, svm_params)

    # First 12 test images
    n_show = 12
    n_cols = 4
    n_blocks = 3  # 3 blocks of 4

    fig = plt.figure(figsize=(9, 7.5))
    fig.suptitle(
        'Sample Test Images: RFRKM vs SVM-RBF Predictions (BI dataset, DenseNet-121 features)\n'
        'First 12 test images in fixed order; ✓ = correct, ✗ = incorrect',
        fontsize=8.5, fontfamily='serif', fontweight='bold')

    for i in range(n_show):
        ax = fig.add_subplot(4, n_cols, i + 1)
        # Load image
        rel_path = test_files['file'].iloc[i]
        img_path = os.path.join(BI_TEST, rel_path.replace('/', os.sep))
        try:
            img = mpimg.imread(img_path)
            ax.imshow(img, cmap='gray' if img.ndim == 2 else None)
        except Exception:
            color = '#B0C4DE' if y_test[i] == 0 else '#F4A7A7'
            ax.set_facecolor(color)
            ax.text(0.5, 0.5, 'B' if y_test[i] == 0 else 'M', ha='center', va='center',
                    transform=ax.transAxes, fontsize=12, fontfamily='serif')

        ax.axis('off')
        true_lbl = 'B' if y_test[i] == 0 else 'M'
        ax.set_title(f'True: {true_lbl}', fontsize=7, fontfamily='serif')

    # Build a combined annotation row under each image — re-do as a text annotation grid
    fig.clf()
    fig.suptitle(
        'Sample Test Images: RFRKM vs SVM-RBF Predictions (BI dataset, DenseNet-121 features)\n'
        'First 12 test images in fixed order; ✓ = correct, ✗ = incorrect',
        fontsize=8.5, fontfamily='serif', fontweight='bold')

    rows_per_block = 2  # image row + annotation row
    for i in range(n_show):
        block = i // n_cols
        col = i % n_cols
        # image subplot: rows 1,3,5 (for blocks 0,1,2)
        ax_img = fig.add_subplot(6, n_cols, block * 2 * n_cols + col + 1)
        rel_path = test_files['file'].iloc[i]
        img_path = os.path.join(BI_TEST, rel_path.replace('/', os.sep))
        try:
            img = mpimg.imread(img_path)
            ax_img.imshow(img, cmap='gray' if img.ndim == 2 else None)
        except Exception:
            color = '#AED6F1' if y_test[i] == 0 else '#F1948A'
            ax_img.set_facecolor(color)
            ax_img.text(0.5, 0.5, 'Benign' if y_test[i] == 0 else 'Malignant',
                        ha='center', va='center', transform=ax_img.transAxes,
                        fontsize=7, fontfamily='serif')
        ax_img.axis('off')
        ax_img.set_title(f'BI  True: {"B" if y_test[i]==0 else "M"}',
                         fontsize=7, fontfamily='serif', pad=1)

        # annotation subplot
        ax_ann = fig.add_subplot(6, n_cols, (block * 2 + 1) * n_cols + col + 1)
        ax_ann.axis('off')
        rf_ok = rfrkm_preds[i] == y_test[i]
        sv_ok = svm_preds[i] == y_test[i]
        rf_sym = 'OK' if rf_ok else 'WRONG'
        sv_sym = 'OK' if sv_ok else 'WRONG'
        rf_col = '#1A8C1A' if rf_ok else '#CC2222'
        sv_col = '#1A8C1A' if sv_ok else '#CC2222'
        ax_ann.text(0.3, 0.6, f'RFRKM: {rf_sym}', ha='center', va='center',
                    fontsize=9, color=rf_col, fontfamily='serif',
                    transform=ax_ann.transAxes, fontweight='bold')
        ax_ann.text(0.3, 0.1, f'SVM:   {sv_sym}', ha='center', va='center',
                    fontsize=9, color=sv_col, fontfamily='serif',
                    transform=ax_ann.transAxes, fontweight='bold')

    plt.tight_layout()
    out_png = os.path.join(HERE, 'R6_predictions.png')
    out_pdf = os.path.join(HERE, 'R6_predictions.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'R6 saved: {out_png}')

if __name__ == '__main__':
    make()
