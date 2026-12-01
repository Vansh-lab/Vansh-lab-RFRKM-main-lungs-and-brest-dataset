"""Robust 5x2 CV with PER-FOLD fine-tuning (BI, pooled 285 images). Resumable at three levels: fine-tuning checkpoints (every epoch),
fold features (cached .npy), and per-(fold, model) result rows.

For every outer fold k (same RepeatedStratifiedKFold(2, 5, random_state=0) as the frozen robust run, so folds are identical):
  1. fine-tune the CNN on that fold's OUTER-TRAIN images only (inner stratified 20% validation for early stopping, random_state=k),
     same settings as src/finetune.py (SGD 1e-3, momentum .9, StepLR(7,.1), max 30 epochs, patience 5, batch 16, RandomResizedCrop+flip);
  2. extract penultimate features of all 285 images with that fold's best model (Step-1 eval transform);
  3. run the 9 models: 5-fold CV tuning inside outer-train (60 configs), one evaluation on the outer-test fold.
The outer-test images are never used for fine-tuning, early stopping or tuning.
Usage: python src/run_ft_robust.py --backbones resnet50 densenet121
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, HERE)
import argparse, json, time, shutil
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from torchvision import models, transforms
from extract_features import list_split, TFM, atomic_save, FEAT_DIR
from baselines import MODELS
from tuning import tune, final_eval

ap = argparse.ArgumentParser()
ap.add_argument("--backbones", nargs="+", default=["resnet50", "densenet121"])
ap.add_argument("--folds", nargs="+", type=int, default=list(range(10)))
ap.add_argument("--jobs", type=int, default=14); ap.add_argument("--threads", type=int, default=12)
ap.add_argument("--max_epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=5); ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()
FT_DIR = os.path.join(FEAT_DIR, "ft_robust"); os.makedirs(FT_DIR, exist_ok=True); os.makedirs(f"{ROOT}/results/scores", exist_ok=True)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
T_TRAIN = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

rows = list_split("BI", "train") + list_split("BI", "test")      # pooled order = frozen robust run (train, then test)
y = np.array([r[2] for r in rows]); N = len(rows)
# ---- caches: images at short side 512 (for fine-tuning) and Step-1 eval tensors (for feature extraction) ----
c512 = os.path.join(FT_DIR, "BI_all_s512.npy"); cev = os.path.join(FT_DIR, "BI_all_eval224.npy")
if not os.path.exists(c512):
    t0 = time.time(); atomic_save(c512, np.stack([np.asarray(transforms.Resize(512)(Image.open(r[0]).convert("RGB"))) for r in rows])); print(f"cached 512 images {time.time()-t0:.0f}s", flush=True)
if not os.path.exists(cev):
    t0 = time.time(); atomic_save(cev, np.stack([TFM(Image.open(r[0]).convert("RGB")).numpy() for r in rows])); print(f"cached eval tensors {time.time()-t0:.0f}s", flush=True)
IMG = np.load(c512); EV = np.load(cev)
folds = list(RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=0).split(np.zeros(N), y))


class DS(torch.utils.data.Dataset):
    def __init__(self, idx, tfm): self.idx, self.tfm = idx, tfm
    def __len__(self): return len(self.idx)
    def __getitem__(self, i): j = self.idx[i]; return self.tfm(Image.fromarray(IMG[j])), int(y[j])


def build(bb):
    if bb == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1); m.fc = nn.Linear(2048, 2)
    else:
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1); m.classifier = nn.Linear(1024, 2)
    return m


def finetune_fold(bb, k, tr):
    """Fine-tune on outer-train indices `tr` (inner stratified 20% val). Returns (model with best weights, info dict)."""
    torch.set_num_threads(a.threads)
    ck = os.path.join(FT_DIR, f"ck_{bb}_fold{k}"); os.makedirs(ck, exist_ok=True)
    tr_i, va_i = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=k)
    torch.manual_seed(k); model = build(bb)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9); sched = torch.optim.lr_scheduler.StepLR(opt, step_size=7, gamma=0.1); crit = nn.CrossEntropyLoss()
    st = dict(epoch=0, best_val=float("inf"), best_epoch=0, bad=0, hist=[], done=False); last = os.path.join(ck, "last.pt")
    if os.path.exists(last):
        c = torch.load(last, map_location="cpu", weights_only=False); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); st = c["state"]
        print(f"  resumed {bb} fold{k} after epoch {st['epoch']}", flush=True)
    vloader = torch.utils.data.DataLoader(DS(va_i, TFM), batch_size=32, shuffle=False)
    while not st["done"] and st["epoch"] < a.max_epochs:
        ep = st["epoch"] + 1; t0 = time.time(); g = torch.Generator().manual_seed(k * 1000 + ep); torch.manual_seed(k * 1000 + ep)
        ds = DS(tr_i, T_TRAIN); loader = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, generator=g, drop_last=(len(ds) % a.bs == 1))
        model.train(); tl, n = 0.0, 0
        for x, t in loader:
            opt.zero_grad(); loss = crit(model(x), t); loss.backward(); opt.step(); tl += loss.item() * len(t); n += len(t)
        sched.step(); model.eval(); vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for x, t in vloader:
                o = model(x); vl += crit(o, t).item() * len(t); vc += (o.argmax(1) == t).sum().item(); vn += len(t)
        vl /= vn
        if vl < st["best_val"]: st.update(best_val=vl, best_epoch=ep, bad=0); torch.save(model.state_dict(), os.path.join(ck, "best.pt"))
        else: st["bad"] += 1
        st["epoch"] = ep; st["hist"].append(dict(epoch=ep, train_loss=tl / n, val_loss=vl, val_acc=100 * vc / vn, seconds=round(time.time() - t0, 1)))
        if st["bad"] >= a.patience or ep >= a.max_epochs: st["done"] = True
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), state=st), last + ".tmp"); os.replace(last + ".tmp", last)
        print(f"  [{bb} fold{k}] epoch {ep:2d} train {tl/n:.4f} val_loss {vl:.4f} val_acc {100*vc/vn:.1f}% best_epoch {st['best_epoch']} time {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(st["hist"]).to_csv(f"{ROOT}/results/finetune_log_{bb}_robust_fold{k}.csv", index=False)
    model.load_state_dict(torch.load(os.path.join(ck, "best.pt"), map_location="cpu")); model.eval()
    return model, dict(ft_epochs=st["epoch"], ft_best_epoch=st["best_epoch"], ft_seconds=round(sum(h["seconds"] for h in st["hist"]), 1), ck=ck)


def fold_features(bb, k, tr):
    p = os.path.join(FT_DIR, f"BI_ft-{bb}_fold{k}.npy"); jp = p + ".json"
    if os.path.exists(p) and os.path.exists(jp): return np.load(p).astype(np.float64), json.load(open(jp))
    model, info = finetune_fold(bb, k, tr)
    if bb == "resnet50": model.fc = nn.Identity()
    else: model.classifier = nn.Identity()
    t0 = time.time(); out = []
    with torch.no_grad():
        for i in range(0, N, 32): out.append(model(torch.from_numpy(EV[i:i + 32])).numpy().astype(np.float32))
    F = np.concatenate(out); info["extract_seconds"] = round(time.time() - t0, 1)
    ck = info.pop("ck"); atomic_save(p, F); json.dump(info, open(jp, "w")); shutil.rmtree(ck, ignore_errors=True)    # checkpoints no longer needed
    print(f"  features {bb} fold{k}: {F.shape} nan={int(np.isnan(F).sum())} extract {info['extract_seconds']}s", flush=True)
    return F.astype(np.float64), info


for bb in a.backbones:
    res_p = f"{ROOT}/results/BI_robust_ft-{bb}.csv"; tun_p = f"{ROOT}/results/tuning_BI_robust_ft-{bb}.csv"
    done = set(map(tuple, pd.read_csv(res_p)[["run", "model"]].values)) if os.path.exists(res_p) else set()
    for k in a.folds:
        tr, te = folds[k]; assert len(set(tr) & set(te)) == 0
        run = f"fold{k}"
        if all((run, m) in done for m in MODELS): print(f"[skip] {bb} {run}"); continue
        t0 = time.time(); F, info = fold_features(bb, k, tr); print(f"{bb} {run}: fine-tune+features ready in {time.time()-t0:.0f}s ({info})", flush=True)
        Xtr, ytr, Xte, yte = F[tr], y[tr], F[te], y[te]
        for name in MODELS:
            if (run, name) in done: continue
            t1 = time.time(); best, df = tune(name, Xtr, ytr, k // 2, protocol="cv", n_jobs=a.jobs, run=run); sel = df[df.selected].iloc[0]
            m = final_eval(name, best, Xtr, ytr, Xte, yte, k // 2, return_scores=True); scores = m.pop("_score"); pred = m.pop("_pred")
            m.update(protocol="robust", backbone=f"ft-{bb}", run=run, seed=k // 2, model=name, best_params=json.dumps(best), val_acc=float(sel.val_acc), val_auc=float(sel.val_auc),
                     tune_seconds=round(time.time() - t1, 1), n_configs=len(df), n_train=len(ytr), n_test=len(yte), ft_epochs=info["ft_epochs"], ft_best_epoch=info["ft_best_epoch"], ft_seconds=info["ft_seconds"])
            np.savez_compressed(f"{ROOT}/results/scores/BI_robust_ft-{bb}_{run}_{name}.npz", y=yte, score=scores, pred=pred)
            df.to_csv(tun_p, mode="a", header=not os.path.exists(tun_p), index=False)
            pd.DataFrame([m]).to_csv(res_p, mode="a", header=not os.path.exists(res_p), index=False)
            print(f"robust ft-{bb} {run} {name:13s} val={sel.val_acc:.3f} test_acc={m['accuracy']:.2f} auc={m['roc_auc']:.3f} ({m['tune_seconds']}s)", flush=True)
print("ALL DONE", flush=True)
