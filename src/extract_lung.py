"""Frozen ImageNet features for ALL 17461 Lung images (one pass per backbone; splits index into this matrix).
Preprocessing as in the Distill-FusionNet notebooks: RGBA->RGB, Resize((224,224)) -> ImageNet normalise, no augmentation. Resumable (chunks of 512 images are cached).
Output: features/Lung_{backbone}_all.npy (N x D, float32, rows = src/lung_data.build_index() 'row', file-system order), results/extraction_log_lung.csv.
Usage: python src/extract_breakhis.py --backbones resnet50 efficientnet_b0 densenet121 [--limit 128 for a timing test (nothing is saved)]"""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, torch
from PIL import Image
from extract_features import build_backbone, atomic_save
from lung_data import build_index, LUNG_ROOT
from torchvision import transforms
TFM = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

ap = argparse.ArgumentParser(); ap.add_argument("--backbones", nargs="+", default=["resnet50", "efficientnet_b0", "densenet121"]); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--threads", type=int, default=12); a = ap.parse_args()
torch.set_num_threads(a.threads)
df = build_index('listdir'); N = len(df) if not a.limit else a.limit
FD = f"{ROOT}/features"; CH = f"{FD}/lung_chunks"; os.makedirs(CH, exist_ok=True)
for bb in a.backbones:
    out = f"{FD}/Lung_{bb}_all.npy"
    if os.path.exists(out) and not a.limit: print("[skip]", bb); continue
    model = build_backbone(bb); t_all = time.time(); parts = []
    for c0 in range(0, N, 512):
        cp = f"{CH}/{bb}_{c0}.npy"
        if os.path.exists(cp) and not a.limit: parts.append(np.load(cp)); continue
        feats = []; t0 = time.time()
        with torch.no_grad():
            for i in range(c0, min(c0 + 512, N), a.bs):
                x = torch.stack([TFM(Image.open(f"{LUNG_ROOT}/{p}").convert("RGB")) for p in df.path.values[i:min(i + a.bs, c0 + 512, N)]])
                feats.append(model(x).numpy().astype(np.float32))
        F = np.concatenate(feats); parts.append(F)
        if not a.limit: atomic_save(cp, F)
        print(f"  {bb} images {c0}-{c0 + len(F)} of {N}: {time.time() - t0:.0f}s", flush=True)
    X = np.concatenate(parts); secs = time.time() - t_all
    print(f"{bb}: {X.shape}, nan={int(np.isnan(X).sum())}, {secs:.0f}s total, {1000 * secs / N:.1f} ms/image", flush=True)
    if not a.limit:
        atomic_save(out, X)
        pd.DataFrame([dict(backbone=bb, n=N, dim=X.shape[1], seconds=round(secs, 1), seconds_per_image=secs / N, device="cpu")]).to_csv(f"{ROOT}/results/extraction_log_lung.csv", mode="a", header=not os.path.exists(f"{ROOT}/results/extraction_log_lung.csv"), index=False)
