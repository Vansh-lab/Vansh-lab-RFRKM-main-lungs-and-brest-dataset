"""Resumable fine-tuning of an ImageNet CNN on BI TRAIN data only, then penultimate-layer feature extraction.

Settings (user spec, ResQ-style): full network trainable, SGD lr 1e-3 momentum 0.9, StepLR(7, 0.1), CrossEntropy, max 30 epochs,
early stopping on validation loss (patience 5, best weights restored). Augmentation on train only: RandomResizedCrop(224)+HorizontalFlip.
Validation = stratified 20% of the TRAIN set (random_state=seed). The test set is not read until training has finished.
Deviations from ResQ (documented in REPORT.md): batch size 16 (ResQ 64; only ~200 training images, CPU); train/val images are cached at
short side 512 (instead of decoding 2048x1536 PNGs each epoch) before RandomResizedCrop / Resize(256)+CenterCrop.
Feature extraction afterwards uses the ORIGINAL files with exactly the Step-1 transform (Resize 256 -> CenterCrop 224 -> Normalize).
Checkpoint every epoch (features/finetune/{name}/last.pt); rerun the same command to resume.
Usage: python src/finetune.py --backbone resnet50
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision import models, transforms
from extract_features import list_split, TFM, atomic_save, FEAT_DIR
from metrics import compute_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", required=True, choices=["resnet50", "densenet121"])
ap.add_argument("--tag", default="paper"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--max_epochs", type=int, default=30)
ap.add_argument("--patience", type=int, default=5); ap.add_argument("--threads", type=int, default=12)
a = ap.parse_args()
torch.set_num_threads(a.threads)
name = f"{a.backbone}_{a.tag}_seed{a.seed}"
CK = os.path.join(FEAT_DIR, "finetune", name); os.makedirs(CK, exist_ok=True)
LOG = f"{ROOT}/results/finetune_log_{name}.csv"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
T_TRAIN = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

rows = list_split("BI", "train")                      # (path, name, label, class)
y_all = np.array([r[2] for r in rows])
tr_idx, va_idx = train_test_split(np.arange(len(rows)), test_size=0.2, stratify=y_all, random_state=a.seed)
print(f"train {len(tr_idx)} (B/M {np.bincount(y_all[tr_idx]).tolist()}), val {len(va_idx)} (B/M {np.bincount(y_all[va_idx]).tolist()})", flush=True)

cache = os.path.join(FEAT_DIR, "finetune", "BI_train_s512.npy")
if not os.path.exists(cache):
    t0 = time.time(); arr = np.stack([np.asarray(transforms.Resize(512)(Image.open(r[0]).convert("RGB"))) for r in rows]); atomic_save(cache, arr)
    print(f"cached train images {arr.shape} in {time.time()-t0:.0f}s", flush=True)
IMG = np.load(cache)


class DS(torch.utils.data.Dataset):
    def __init__(self, idx, tfm): self.idx, self.tfm = idx, tfm
    def __len__(self): return len(self.idx)
    def __getitem__(self, i): j = self.idx[i]; return self.tfm(Image.fromarray(IMG[j])), int(y_all[j])


def build():
    if a.backbone == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1); m.fc = nn.Linear(2048, 2)
    else:
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1); m.classifier = nn.Linear(1024, 2)
    return m


torch.manual_seed(a.seed)
model = build()
opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=7, gamma=0.1)
crit = nn.CrossEntropyLoss()
state = dict(epoch=0, best_val=float("inf"), best_epoch=0, bad=0, hist=[], done=False)
last = os.path.join(CK, "last.pt")
if os.path.exists(last):
    ck = torch.load(last, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); state = ck["state"]
    print(f"resumed after epoch {state['epoch']} (best val loss {state['best_val']:.4f} at epoch {state['best_epoch']}, done={state['done']})", flush=True)
vloader = torch.utils.data.DataLoader(DS(va_idx, TFM), batch_size=32, shuffle=False)

while not state["done"] and state["epoch"] < a.max_epochs:
    ep = state["epoch"] + 1; t0 = time.time()
    g = torch.Generator().manual_seed(a.seed * 1000 + ep); torch.manual_seed(a.seed * 1000 + ep)
    ds = DS(tr_idx, T_TRAIN)
    loader = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, generator=g, drop_last=(len(ds) % a.bs == 1))
    model.train(); tl, n = 0.0, 0
    for x, y in loader:
        opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step(); tl += loss.item() * len(y); n += len(y)
    sched.step()
    model.eval(); vl, vc, vn = 0.0, 0, 0
    with torch.no_grad():
        for x, y in vloader:
            o = model(x); vl += crit(o, y).item() * len(y); vc += (o.argmax(1) == y).sum().item(); vn += len(y)
    vl /= vn; sec = time.time() - t0
    if vl < state["best_val"]:
        state.update(best_val=vl, best_epoch=ep, bad=0); torch.save(model.state_dict(), os.path.join(CK, "best.pt"))
    else:
        state["bad"] += 1
    state["epoch"] = ep
    state["hist"].append(dict(epoch=ep, train_loss=tl / n, val_loss=vl, val_acc=100 * vc / vn, lr=opt.param_groups[0]["lr"], seconds=round(sec, 1)))
    if state["bad"] >= a.patience or ep >= a.max_epochs: state["done"] = True
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), state=state), last + ".tmp"); os.replace(last + ".tmp", last)
    pd.DataFrame(state["hist"]).to_csv(LOG, index=False)
    print(f"[{a.backbone}] epoch {ep:2d} train_loss {tl/n:.4f} val_loss {vl:.4f} val_acc {100*vc/vn:.1f}% best_epoch {state['best_epoch']} bad {state['bad']} time {sec:.0f}s", flush=True)

# ---- training finished: restore best weights, extract penultimate features (original files, Step-1 transform) ----
print(f"training finished: {state['epoch']} epochs, best val loss {state['best_val']:.4f} at epoch {state['best_epoch']}", flush=True)
model.load_state_dict(torch.load(os.path.join(CK, "best.pt"), map_location="cpu")); model.eval()
head = model.fc if a.backbone == "resnet50" else model.classifier
if a.backbone == "resnet50": model.fc = nn.Identity()
else: model.classifier = nn.Identity()
W, b = head.weight.detach().numpy().astype(np.float64), head.bias.detach().numpy().astype(np.float64)
bbname = f"ft-{a.backbone}"
ref = []
for split in ("train", "test"):
    base = os.path.join(FEAT_DIR, f"BI_{bbname}_{split}"); rs = list_split("BI", split); feats = []; t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(rs), 16):
            feats.append(model(torch.stack([TFM(Image.open(r[0]).convert("RGB")) for r in rs[i:i + 16]])).numpy().astype(np.float32))
    X = np.concatenate(feats); y = np.array([r[2] for r in rs], dtype=np.int64)
    atomic_save(base + ".npy", X); atomic_save(base + "_labels.npy", y)
    pd.DataFrame({"file": [r[1] for r in rs], "label": y, "class_name": [r[3] for r in rs]}).to_csv(base + "_files.csv", index=False)
    z = X.astype(np.float64) @ W.T + b; s = z[:, 1] - z[:, 0]
    m = compute_metrics(y, (s > 0).astype(int), s); m.update(backbone=bbname, split=split, n=len(y), note="fine-tuned CNN with its own linear head (reference, not an RFRKM/baseline result)")
    ref.append(m); print(f"  features {split}: {X.shape} nan={int(np.isnan(X).sum())} in {time.time()-t0:.0f}s; own-head acc {m['accuracy']:.2f}", flush=True)
pd.DataFrame(ref).to_csv(f"{ROOT}/results/BI_ft_cnn_head_{a.backbone}.csv", index=False)
print("done", flush=True)
