"""Duplicate / leakage check for BreakHis splits: exact (md5 of file bytes) and perceptual (16x16 average hash, Hamming distance <= 8 of 256) matches between test images and
train+validation images, for each magnification, for the patient-wise split (seeds 0-4) and for the image-level split (seeds 0-4); also counts patient overlap.
Output: results/breakhis_duplicates.csv, results/breakhis_hashes.npz (cache)."""
import os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from PIL import Image
from breakhis_data import load_index, split_rows, BH_ROOT, MAGS

df = load_index(); cache = f"{ROOT}/results/breakhis_hashes.npz"
if os.path.exists(cache): z = np.load(cache, allow_pickle=True); md5, ah = z["md5"], z["ah"]
else:
    md5, ah = [], []
    for p in df.path.values:
        fp = f"{BH_ROOT}/{p}"; md5.append(hashlib.md5(open(fp, "rb").read()).hexdigest())
        a = np.asarray(Image.open(fp).convert("L").resize((16, 16), Image.LANCZOS), float); ah.append((a > a.mean()).flatten())
    md5, ah = np.array(md5), np.array(ah); np.savez_compressed(cache, md5=md5, ah=ah)
print("images hashed:", len(md5), "| exact duplicate files inside the whole dataset:", len(md5) - len(set(md5)))
rows = []
for protocol in ("patient", "image"):
    for mag in MAGS:
        for seed in range(5):
            sr = split_rows(df, protocol, mag, seed); te = ah[sr["test"]].astype(np.float32); trv = ah[np.concatenate([sr["train"], sr["val"]])].astype(np.float32)
            ham = te.shape[1] - (te @ trv.T + (1 - te) @ (1 - trv).T)
            ex = len(set(md5[sr["test"]]) & set(md5[np.concatenate([sr["train"], sr["val"]])]))
            po = len(set(df.patient_id.values[sr["test"]]) & set(df.patient_id.values[np.concatenate([sr["train"], sr["val"]])]))
            rows.append(dict(protocol=protocol, mag=mag, seed=seed, n_test=len(sr["test"]), exact_dup_test_vs_trainval=ex, near_dup_test_images_hamming_le8=int((ham.min(1) <= 8).sum()),
                             min_hamming=int(ham.min()), patients_overlapping_test_vs_trainval=po))
out = pd.DataFrame(rows); out.to_csv(f"{ROOT}/results/breakhis_duplicates.csv", index=False)
print(out.groupby("protocol")[["exact_dup_test_vs_trainval", "near_dup_test_images_hamming_le8", "patients_overlapping_test_vs_trainval"]].agg(["sum", "max"]).to_string())
