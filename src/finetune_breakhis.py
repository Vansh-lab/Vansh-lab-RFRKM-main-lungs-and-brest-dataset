"""Resumable ResNet-50 fine-tuning on BreakHis (ResQ-style), then penultimate features for all images of that magnification.
Patient-wise split seed 0 (train / validation / test patients). Train on TRAIN-patient images only, early stopping on the VALIDATION-patient images (given validation split, no test).
Settings as ResQ's data.py/training.py where stated there: ImageNet ResNet-50, full network trainable, RandomResizedCrop(224) + horizontal flip on train, Resize(256)+CenterCrop(224) on validation,
SGD lr 1e-3 momentum 0.9, StepLR(7, 0.1), cross-entropy; early stopping on validation loss (patience 5), max 30 epochs (user spec). Batch size 16 (ResQ: 64; CPU, limited RAM).
Per-epoch checkpoint in features/finetune_breakhis/{mag}_split0/ ; rerun the same command to resume.
Outputs: features/BreakHis_ft-{backbone}_{mag}.npy (rows of that magnification in index order), results/finetune_log_breakhis_{backbone}_{mag}.csv, results/BreakHis_ft_cnn_head_{backbone}_{mag}.csv
Usage: python src/finetune_breakhis.py --mag 100X [--backbone resnet50] [--max_epochs 30] [--time_only 1]"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from breakhis_data import load_index, split_rows, BH_ROOT
from extract_features import TFM, atomic_save
from metrics import compute_metrics

ap = argparse.ArgumentParser(); ap.add_argument("--mag", required=True); ap.add_argument("--backbone", default="resnet50", choices=["resnet50"]); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--max_epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=5); ap.add_argument("--threads", type=int, default=12); ap.add_argument("--time_only", type=int, default=0)
a = ap.parse_args(); torch.set_num_threads(a.threads)
df = load_index(); sr = split_rows(df, "patient", a.mag, 0)
CK = f"{ROOT}/features/finetune_breakhis/{a.mag}_split0"; os.makedirs(CK, exist_ok=True); LOG = f"{ROOT}/results/finetune_log_breakhis_{a.backbone}_{a.mag}.csv"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
T_TRAIN = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, tfm): self.rows, self.tfm = rows, tfm
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): r = self.rows[i]; return self.tfm(Image.open(f"{BH_ROOT}/{df.path.values[r]}").convert("RGB")), int(df.label.values[r])


torch.manual_seed(0); model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1); model.fc = nn.Linear(2048, 2)
opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9); sched = torch.optim.lr_scheduler.StepLR(opt, step_size=7, gamma=0.1); crit = nn.CrossEntropyLoss()
st = dict(epoch=0, best_val=float("inf"), best_epoch=0, bad=0, hist=[], done=False); last = f"{CK}/last.pt"
if os.path.exists(last):
    c = torch.load(last, map_location="cpu", weights_only=False); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); st = c["state"]; print(f"resumed after epoch {st['epoch']}", flush=True)
print(f"{a.mag}: train {len(sr['train'])} images ({len(set(df.patient_id.values[sr['train']]))} patients), val {len(sr['val'])}, test {len(sr['test'])} (held out)", flush=True)
vloader = torch.utils.data.DataLoader(DS(sr["val"], TFM), batch_size=32, shuffle=False)
while not st["done"] and st["epoch"] < a.max_epochs:
    ep = st["epoch"] + 1; t0 = time.time(); g = torch.Generator().manual_seed(ep); torch.manual_seed(ep)
    ld = torch.utils.data.DataLoader(DS(sr["train"], T_TRAIN), batch_size=a.bs, shuffle=True, generator=g, drop_last=True)
    model.train(); tl, n = 0.0, 0
    for k, (x, y) in enumerate(ld):
        opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step(); tl += loss.item() * len(y); n += len(y)
        if a.time_only and k == 19: print(f"TIMING: 20 train batches of {a.bs} took {time.time() - t0:.1f}s -> {(time.time() - t0) / (20 * a.bs):.3f} s/image", flush=True); sys.exit(0)
    sched.step(); model.eval(); vl, vc, vn = 0.0, 0, 0
    with torch.no_grad():
        for x, y in vloader: o = model(x); vl += crit(o, y).item() * len(y); vc += (o.argmax(1) == y).sum().item(); vn += len(y)
    vl /= vn
    if vl < st["best_val"]: st.update(best_val=vl, best_epoch=ep, bad=0); torch.save(model.state_dict(), f"{CK}/best.pt")
    else: st["bad"] += 1
    st["epoch"] = ep; st["hist"].append(dict(epoch=ep, train_loss=tl / n, val_loss=vl, val_acc=100 * vc / vn, seconds=round(time.time() - t0, 1)))
    if st["bad"] >= a.patience or ep >= a.max_epochs: st["done"] = True
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), state=st), last + ".tmp"); os.replace(last + ".tmp", last); pd.DataFrame(st["hist"]).to_csv(LOG, index=False)
    print(f"[{a.mag}] epoch {ep:2d} train_loss {tl/n:.4f} val_loss {vl:.4f} val_acc {100*vc/vn:.1f}% best_epoch {st['best_epoch']} time {time.time()-t0:.0f}s", flush=True)
print(f"training finished: {st['epoch']} epochs, best val loss {st['best_val']:.4f} at epoch {st['best_epoch']}", flush=True)
model.load_state_dict(torch.load(f"{CK}/best.pt", map_location="cpu")); model.eval(); W, b = model.fc.weight.detach().numpy().astype(np.float64), model.fc.bias.detach().numpy().astype(np.float64); model.fc = nn.Identity()
rows_mag = df[df.mag == a.mag].row.values; F = []; t0 = time.time()
with torch.no_grad():
    for i in range(0, len(rows_mag), 32): F.append(model(torch.stack([TFM(Image.open(f"{BH_ROOT}/{df.path.values[r]}").convert("RGB")) for r in rows_mag[i:i + 32]])).numpy().astype(np.float32))
F = np.concatenate(F); atomic_save(f"{ROOT}/features/BreakHis_ft-{a.backbone}_{a.mag}.npy", F); print(f"features {F.shape} nan={int(np.isnan(F).sum())} in {time.time()-t0:.0f}s", flush=True)
off = rows_mag.min(); out = []
for k in ("val", "test"):
    r = sr[k]; z = F[r - off].astype(np.float64) @ W.T + b; s = z[:, 1] - z[:, 0]; y = df.label.values[r]
    m = compute_metrics(y, (s > 0).astype(int), s); m.update(split=k, mag=a.mag, note="fine-tuned CNN with its own linear head (reference only)"); out.append(m)
pd.DataFrame(out).to_csv(f"{ROOT}/results/BreakHis_ft_cnn_head_{a.backbone}_{a.mag}.csv", index=False); print("done", flush=True)
