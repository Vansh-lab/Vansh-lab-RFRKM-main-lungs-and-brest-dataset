"""Duplicate / leakage check for the lung split: exact (md5 of file bytes) and perceptual (16x16 average hash, Hamming distance <= 8 of 256, same rule as breakhis_dupcheck.py)
matches between TEST images and TRAIN+VALIDATION images, for each split seed (42, 70, 165), plus dataset-level exact duplicates (also across the two classes = label conflicts).
Light job (single process, hashes cached in chunks so a crash resumes). Output: results/lung_duplicates.csv, results/lung_duplicates_dataset.csv, results/lung_hash_chunks/*.npz.
Usage: python src/lung_dupcheck.py"""
import os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from PIL import Image
from lung_data import build_index, notebook_split, LUNG_ROOT

CH = f"{ROOT}/results/lung_hash_chunks"; os.makedirs(CH, exist_ok=True); STEP = 1000
df = build_index("listdir"); n = len(df); md5, ah = [], []
for s in range(0, n, STEP):
    fp = f"{CH}/chunk_{s:06d}.npz"
    if not os.path.exists(fp):
        m, a = [], []
        for p in df.path.values[s:s + STEP]:
            f = f"{LUNG_ROOT}/{p}"; m.append(hashlib.md5(open(f, "rb").read()).hexdigest())
            im = Image.open(f).convert("L").resize((16, 16), Image.LANCZOS); x = np.asarray(im, float); a.append((x > x.mean()).flatten())
        np.savez_compressed(fp, md5=np.array(m), ah=np.array(a)); print(f"hashed {min(s + STEP, n)}/{n}", flush=True)
    z = np.load(fp); md5.append(z["md5"]); ah.append(z["ah"])
md5 = np.concatenate(md5); ah = np.concatenate(ah); assert len(md5) == n == len(ah)

# dataset-level exact duplicates
cls = df.cls.values; ds = pd.DataFrame({"md5": md5, "cls": cls}); g = ds.groupby("md5").cls.agg(["size", "nunique"])
dsum = dict(n_images=n, n_unique_md5=int(len(g)), n_images_in_exact_duplicate_groups=int(g[g["size"] > 1]["size"].sum()), n_exact_duplicate_groups=int((g["size"] > 1).sum()),
            n_groups_spanning_both_classes=int((g["nunique"] > 1).sum()))
pd.DataFrame([dsum]).to_csv(f"{ROOT}/results/lung_duplicates_dataset.csv", index=False); print("dataset-level:", dsum)

rows = []
for seed in (42, 70, 165):
    sr = notebook_split(df, seed); te = sr["test"]; trv = np.concatenate([sr["train"], sr["val"]])
    A = ah[trv].astype(np.float32); y = df.label.values; mn = np.empty(len(te), int); nn_lab = np.empty(len(te), int)
    for s in range(0, len(te), 1000):  # chunked Hamming distances (memory ~50 MB per chunk)
        B = ah[te[s:s + 1000]].astype(np.float32); ham = B.shape[1] - (B @ A.T + (1 - B) @ (1 - A).T)
        mn[s:s + 1000] = ham.min(1).round().astype(int); nn_lab[s:s + 1000] = y[trv][ham.argmin(1)]
    trv_md5 = set(md5[trv]); ex_img = int(sum(m in trv_md5 for m in md5[te])); near = mn <= 8
    rows.append(dict(seed=seed, n_test=len(te), n_trainval=len(trv), exact_dup_test_images_in_trainval=ex_img, exact_dup_unique_hashes=len(set(md5[te]) & trv_md5),
                     near_dup_test_images_hamming_le8=int(near.sum()), near_dup_fraction_pct=round(100 * float(near.mean()), 2), min_hamming=int(mn.min()),
                     near_dup_nearest_label_agrees=int((nn_lab[near] == y[te][near]).sum()), near_dup_nearest_label_conflicts=int((nn_lab[near] != y[te][near]).sum())))
    np.save(f"{ROOT}/results/lung_neardup_mask_split{seed}.npy", np.stack([te, near.astype(int), mn]))  # rows = [test row ids, near-dup flag, min Hamming]; used for the dedup-filtered robustness check
out = pd.DataFrame(rows); out.to_csv(f"{ROOT}/results/lung_duplicates.csv", index=False); print(out.to_string())
