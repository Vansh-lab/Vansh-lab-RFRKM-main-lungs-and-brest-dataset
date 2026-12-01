"""BreakHis index, patient parsing and splits.

Original BreakHis file name: SOB_<B|M>_<tumor type letters>-<year>-<slide id>-<magnification>-<sequence>.png
  e.g. SOB_B_A-14-22549AB-40-001.png  -> class B, tumor type A, patient/slide id '14-22549AB'.
patient_id = '<type>-<year>-<slide id>' (e.g. 'A-14-22549AB'). In BreakHis each patient has one slide; the script asserts that every patient has one class only.

Splits (3:1:1 = 60/20/20 %):
  patient-wise : patients are split (stratified by class at patient level) with a seed; ALL magnifications use the same patient assignment; the code asserts that no patient
                 occurs in more than one of train/validation/test. This split differs from the ResQ authors' own split (which we do not have).
  image-level  : images of each magnification are split at random (stratified by class) with the seed; patients overlap across splits (this is the leakage that the patient-wise
                 protocol removes); reported separately and labelled 'image-level'.
Run `python src/breakhis_data.py` to build results/breakhis_index.csv and check counts / splits / duplicates.
"""
import os, re, glob, sys, hashlib
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
BH_ROOT = os.path.join(ROOT, "data", "archive (1)", "BreaKHis_v1", "BreaKHis_v1", "histology_slides", "breast")
PAT = re.compile(r"^SOB_(B|M)_([A-Z]+)-(\d+)-(\d+[A-Za-z]*)-(40|100|200|400)-(\d+)\.png$")
MAGS = ["40X", "100X", "200X", "400X"]
INDEX = os.path.join(ROOT, "results", "breakhis_index.csv")


def build_index():
    rows = []
    for dp, _, fn in os.walk(BH_ROOT):
        for f in fn:
            if not f.lower().endswith(".png"): continue
            m = PAT.match(f)
            if not m: raise ValueError(f"unparsed BreakHis file name: {f}")
            cls, typ, yr, sid, mag, seq = m.groups()
            rows.append(dict(path=os.path.relpath(os.path.join(dp, f), BH_ROOT).replace("\\", "/"), file=f, label=int(cls == "M"), cls="malignant" if cls == "M" else "benign", tumor_type=typ,
                             patient_id=f"{typ}-{yr}-{sid}", mag=f"{mag}X", seq=int(seq)))
    df = pd.DataFrame(rows).sort_values(["mag", "patient_id", "seq"]).reset_index(drop=True)
    df["row"] = np.arange(len(df)); os.makedirs(os.path.dirname(INDEX), exist_ok=True); df.to_csv(INDEX, index=False); return df


def load_index():
    return pd.read_csv(INDEX) if os.path.exists(INDEX) else build_index()


def patient_split(df, seed):
    """-> dict row_index -> 'train'|'val'|'test'. Stratified by class at patient level, 60/20/20 patients; asserts zero patient overlap."""
    pt = df.drop_duplicates("patient_id")[["patient_id", "label"]].reset_index(drop=True)
    tr, rest = train_test_split(pt, test_size=0.4, stratify=pt.label, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=seed)
    assign = {p: "train" for p in tr.patient_id}; assign.update({p: "val" for p in va.patient_id}); assign.update({p: "test" for p in te.patient_id})
    s = df.patient_id.map(assign)
    sets = {k: set(df[s == k].patient_id) for k in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"]), "patient overlap between splits!"
    assert s.notna().all() and sum(len(v) for v in sets.values()) == df.patient_id.nunique()
    for k in sets: assert df[s == k].label.nunique() == 2, f"split {k} lacks a class"
    return s.values


def image_split(df, mag, seed):
    """Random stratified 60/20/20 image split inside one magnification (patients overlap)."""
    sub = df[df.mag == mag]; idx = sub.row.values; y = sub.label.values
    tr, rest = train_test_split(np.arange(len(sub)), test_size=0.4, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    s = np.array(["?"] * len(df), dtype=object); s[idx[tr]] = "train"; s[idx[va]] = "val"; s[idx[te]] = "test"; return s


def split_rows(df, protocol, mag, seed):
    """Return dict split -> array of row indices (rows of the index file) for one magnification."""
    s = patient_split(df, seed) if protocol == "patient" else image_split(df, mag, seed)
    m = (df.mag == mag).values
    return {k: df.row.values[m & (s == k)] for k in ("train", "val", "test")}


if __name__ == "__main__":
    df = build_index() if "--rebuild" in sys.argv or not os.path.exists(INDEX) else load_index()
    print("images", len(df), "| patients", df.patient_id.nunique())
    print(df.groupby(["mag", "cls"]).size().unstack().to_string())
    one = df.groupby("patient_id").label.nunique(); assert (one == 1).all(), "a patient has two classes"
    print("patients by class:", df.drop_duplicates("patient_id").cls.value_counts().to_dict())
    print("images per patient: min", df.groupby("patient_id").size().min(), "max", df.groupby("patient_id").size().max())
    for seed in range(5):
        s = patient_split(df, seed)
        pc = {k: (df[s == k].patient_id.nunique(), int(df[s == k].drop_duplicates('patient_id').label.sum())) for k in ("train", "val", "test")}
        print(f"seed {seed}: patients (n, malignant) {pc} | images", {k: int((s == k).sum()) for k in ("train", "val", "test")})
