"""Frozen-backbone feature extraction (ImageNet weights, no fine-tuning).

Preprocessing (identical for every split): Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize(ImageNet).
Output per (dataset, backbone, split):
  features/{dataset}_{backbone}_{split}.npy          float32 (N, D)
  features/{dataset}_{backbone}_{split}_labels.npy   int64 (N,)  (0 = benign/non-cancerous, 1 = malignant/cancerous)
  features/{dataset}_{backbone}_{split}_files.csv    filename, label, class_name
Existing outputs are skipped (resume support). Files are written atomically.

Usage: python src/extract_features.py --dataset BI --backbones resnet50 efficientnet_b0 densenet121
"""
import argparse, os, sys, time, json
import numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import models, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FEAT_DIR = os.path.join(ROOT, "features")
RES_DIR = os.path.join(ROOT, "results")

# dataset -> {split: (folder, {class_folder: label})}. Positive class (1) = malignant / cancerous.
BI_ROOT = os.path.join(os.path.dirname(ROOT), "Bioimaging2015 breast cancer dataseT", "Bioimaging2015")
DATASETS = {
    "BI": {s: (os.path.join(BI_ROOT, s), {"B": 0, "M": 1}) for s in ("train", "test")},
}
EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

TFM = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_backbone(name):
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1); m.fc = torch.nn.Identity()
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1); m.classifier = torch.nn.Identity()
    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1); m.classifier = torch.nn.Identity()
    else:
        raise ValueError(name)
    return m.eval()


def list_split(dataset, split):
    folder, cmap = DATASETS[dataset][split]
    rows = []
    for cname, lab in cmap.items():
        d = os.path.join(folder, cname)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(EXTS):
                rows.append((os.path.join(d, f), f"{cname}/{f}", lab, cname))
    return rows


def atomic_save(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def extract(dataset, backbone, split, model, bs):
    base = os.path.join(FEAT_DIR, f"{dataset}_{backbone}_{split}")
    paths = [base + ".npy", base + "_labels.npy", base + "_files.csv"]
    if all(os.path.exists(p) for p in paths):
        print(f"[skip] {dataset} {backbone} {split} already extracted"); return None
    rows = list_split(dataset, split)
    feats = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            batch = torch.stack([TFM(Image.open(r[0]).convert("RGB")) for r in rows[i:i + bs]])
            feats.append(model(batch).numpy().astype(np.float32))
            print(f"  {dataset} {backbone} {split}: {min(i + bs, len(rows))}/{len(rows)}", end="\r")
    X = np.concatenate(feats); y = np.array([r[2] for r in rows], dtype=np.int64)
    secs = time.time() - t0
    atomic_save(paths[0], X); atomic_save(paths[1], y)
    pd.DataFrame({"file": [r[1] for r in rows], "label": y, "class_name": [r[3] for r in rows]}).to_csv(paths[2] + ".tmp", index=False)
    os.replace(paths[2] + ".tmp", paths[2])
    print(f"\n  done {dataset} {backbone} {split}: X{X.shape} in {secs:.1f}s")
    return dict(dataset=dataset, backbone=backbone, split=split, n=len(rows), dim=int(X.shape[1]), seconds=round(secs, 2), device="cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--backbones", nargs="+", default=["resnet50"])
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(FEAT_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log = os.path.join(RES_DIR, "extraction_log.csv")
    for bb in a.backbones:
        model = build_backbone(bb).to(dev)
        for split in DATASETS[a.dataset]:
            rec = extract(a.dataset, bb, split, model, a.bs)
            if rec:
                rec["device"] = dev
                pd.DataFrame([rec]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)


if __name__ == "__main__":
    main()
