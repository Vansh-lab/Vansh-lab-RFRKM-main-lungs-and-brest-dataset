"""Lung dataset index and the notebook split (Distill-FusionNet repo, notebooks 01-03).
Notebook logic reproduced exactly: classes = ['lung-cancerous', 'lung-non-cancerous'] (label 0, 1), file order from os.listdir per class folder,
train_test_split(test_size=0.30, stratify=y, random_state=42) then test_size=0.50 on the 70% part (-> 35% train / 35% val / 30% test).
Note: label 1 = lung-non-cancerous (the notebook prints the class names 'Non-Cancerous', 'Cancerous' for labels 0, 1, which looks swapped; we keep folder names).
The notebook's os.listdir order was produced on Kaggle (Linux); order='listdir' uses the local file system order, order='sorted' uses sorted names."""
import os
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
LUNG_ROOT = f"{ROOT}/data/Lung/lung-cancer-two-class-dataset-combined-4"
CLASSES = ["lung-cancerous", "lung-non-cancerous"]
SEED = 42


def build_index(order="listdir"):
    rows = []
    for i, c in enumerate(CLASSES):
        names = os.listdir(f"{LUNG_ROOT}/{c}")
        if order == "sorted": names = sorted(names)
        for n in names: rows.append((f"{c}/{n}", i, c))
    df = pd.DataFrame(rows, columns=["path", "label", "cls"]); df["row"] = np.arange(len(df)); df["y"] = 1 - df.label  # y = 1 for cancerous (positive class), as everywhere else in this project
    return df


def notebook_split(df, seed=SEED):
    idx, y = df.row.values, df.label.values
    tr, te, ytr, yte = train_test_split(idx, y, test_size=0.30, stratify=y, random_state=seed)
    tr, va, ytr, yva = train_test_split(tr, ytr, test_size=0.50, stratify=ytr, random_state=seed)
    s = {"train": tr, "val": va, "test": te}
    assert len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0 and len(tr) + len(va) + len(te) == len(df)
    return s


if __name__ == "__main__":
    for order in ("listdir", "sorted"):
        df = build_index(order); s = notebook_split(df)
        print(order, len(df), {k: (len(v), int((df.label.values[v] == 0).sum()), int((df.label.values[v] == 1).sum())) for k, v in s.items()})
    d1, d2 = build_index("listdir"), build_index("sorted"); print("listdir order == sorted order:", (d1.path.values == d2.path.values).all())
