"""breast2.py - GPU jobs for the breast paper (Kaggle). One script, three tasks:

  --task resq_classical : ResQ's classical ResNet-50 (fc 2048-1000-ReLU-2)               -> metrics + per-image predictions
  --task resq_quantum   : ResQ-50 hybrid (fc 2048-1000-ReLU-1 -> 1-qubit layer, FastQuantum)  -> metrics + per-image predictions
  --task ft             : fine-tune ResNet-50 / DenseNet-121 (variant Va = --aug base, Va+c = --aug strong),
                          then save penultimate features of ALL images of the run (train/val/test) for RFRKM + 7 baselines (run locally on CPU)

  --dataset breakhis : kaggle_breast2/breakhis_patient_splits.csv (patient-wise, seeds 0-4, mags 40X..400X)
  --dataset bi       : kaggle_breast2/bi_5fold_splits.csv (285 images, StratifiedKFold(5, seed 0), 20% of train = val)

Everything is resumable per run (existing rows in the output CSV are skipped; rows are APPENDED, nothing is overwritten).
Model selection / early stopping uses VALIDATION loss only. The test split is read once, after training, to write predictions.
See results/BREAST_VARIANTS.md for the pre-registered protocol and deviations.
"""
import os, sys, time, argparse, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models, transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef, confusion_matrix
from quantum_fast import FastQuantum

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
MAGS = ["40X", "100X", "200X", "400X"]


# ----------------------------------------------------------------------------- data
class Rot90:
    def __call__(self, img): return img.rotate(90 * int(np.random.randint(4)))


def tf_train(aug):
    if aug == "base":   # ResQ data.py style
        return T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), Rot90(),
                      T.ColorJitter(0.2, 0.2, 0.2, 0.02), T.ToTensor(), T.Normalize(MEAN, STD)])


TF_EVAL = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


class DS(Dataset):
    def __init__(self, df, root, tfm): self.df, self.root, self.tfm = df.reset_index(drop=True), root, tfm
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tfm(Image.open(os.path.join(self.root, r.filepath)).convert("RGB")), int(r.label), r.filepath


def _collate(b):
    x, y, p = zip(*b); return torch.stack(x), torch.tensor(y), list(p)


def resolve_root(root, first_path):
    """Find the folder that makes `root/first_path` exist (Kaggle mounts differ)."""
    if os.path.exists(os.path.join(root, first_path)): return root
    head = first_path.split("/")[0]
    for dp, dn, _ in os.walk(root):
        if head in dn and os.path.exists(os.path.join(dp, first_path)): return dp
    raise SystemExit(f"cannot find '{first_path}' under {root}. Check --data_root (BreakHis: the 'breast' folder; BI: the folder with train/ and test/).")


def enumerate_runs(a):
    if a.dataset == "breakhis":
        sp = pd.read_csv(os.path.join(HERE, "breakhis_patient_splits.csv"))
        for seed in a.seeds:
            for mag in a.mags:
                yield seed, mag, sp[(sp.seed == seed) & (sp.mag == mag)]
    else:
        sp = pd.read_csv(os.path.join(HERE, "bi_5fold_splits.csv"))
        for fold in a.seeds:
            yield fold, "BI", sp[sp.fold == fold]


def quick_subsample(sub, n_tr=48, n_va=24, n_te=24):
    out = []
    for k, n in (("train", n_tr), ("val", n_va), ("test", n_te)):
        s = sub[sub.split == k]; out.append(pd.concat([s[s.label == 0].head(n // 2), s[s.label == 1].head(n // 2)]))
    return pd.concat(out)


# ----------------------------------------------------------------------------- models
class ResQClassical(nn.Module):
    def __init__(self, amp):
        super().__init__(); self.amp = amp
        self.m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.m.fc = nn.Sequential(nn.Linear(2048, 1000), nn.ReLU(), nn.Linear(1000, 2))
    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp): o = self.m(x)
        return o.float()


class ResQHybrid(nn.Module):
    def __init__(self, amp):
        super().__init__(); self.amp = amp
        self.m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.m.fc = nn.Sequential(nn.Linear(2048, 1000), nn.ReLU(), nn.Linear(1000, 1))
        self.q = FastQuantum(shots=100)
    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp): c = self.m(x)
        return self.q(c.float())


class FTNet(nn.Module):
    def __init__(self, backbone, amp):
        super().__init__(); self.amp, self.backbone = amp, backbone
        if backbone == "resnet50":
            self.m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1); self.m.fc = nn.Linear(2048, 2)
        elif backbone == "densenet121":
            self.m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1); self.m.classifier = nn.Linear(1024, 2)
        else: raise ValueError(backbone)
    def head(self): return self.m.fc if self.backbone == "resnet50" else self.m.classifier
    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp): o = self.m(x)
        return o.float()


# ----------------------------------------------------------------------------- training
def fit(model, loaders, device, max_epochs, patience, min_delta, amp, tag):
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=7, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_state, best_ep, bad, hist = float("inf"), None, 0, 0, []
    for ep in range(1, max_epochs + 1):
        t0 = time.time(); model.train(); tl, n = 0.0, 0
        for xb, yb, _ in loaders["train"]:
            if len(yb) < 2: continue
            xb, yb = xb.to(device, non_blocking=True), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(F.log_softmax(model(xb), 1), yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(yb); n += len(yb)
        sched.step(); model.eval(); vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb, _ in loaders["val"]:
                xb, yb = xb.to(device), yb.to(device); o = model(xb)
                vl += F.cross_entropy(F.log_softmax(o, 1), yb, reduction="sum").item(); vc += (o.argmax(1) == yb).sum().item(); vn += len(yb)
        vl /= vn; hist.append(dict(epoch=ep, train_loss=tl / max(n, 1), val_loss=vl, val_acc=100 * vc / vn, sec=round(time.time() - t0, 1)))
        if vl < best - min_delta: best, best_ep, bad = vl, ep, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: bad += 1
        print(f"  [{tag}] ep {ep} train {tl/max(n,1):.4f} val {vl:.4f} vacc {100*vc/vn:.1f} best_ep {best_ep} {time.time()-t0:.0f}s", flush=True)
        if bad >= patience: break
    model.load_state_dict(best_state); model.to(device).eval()
    return dict(best_epoch=best_ep, epochs_run=len(hist), best_val_loss=best, val_acc_at_best=hist[best_ep - 1]["val_acc"])


@torch.no_grad()
def predict(model, loader, device):
    model.eval(); ys, ss, ps, fp = [], [], [], []
    for xb, yb, f in loader:
        o = model(xb.to(device)); s = torch.softmax(o, 1)[:, 1].cpu().numpy()
        ys += yb.tolist(); ss += s.tolist(); ps += o.argmax(1).cpu().tolist(); fp += f
    return np.array(ys), np.array(ps), np.array(ss), fp


@torch.no_grad()
def extract(feat_model, df, root, device, bs=64, workers=2):
    ld = DataLoader(DS(df, root, TF_EVAL), batch_size=bs, shuffle=False, num_workers=workers, collate_fn=_collate)
    out = []
    for xb, _, _ in ld: out.append(feat_model(xb.to(device)).float().cpu().numpy())
    return np.concatenate(out)


def metrics(y, p, s):
    cm = confusion_matrix(y, p, labels=[0, 1]); spec = cm[0, 0] / cm[0].sum() if cm[0].sum() else float("nan")
    return dict(accuracy=round(float((y == p).mean()) * 100, 4), f1=round(float(f1_score(y, p, average="macro", zero_division=0)), 6),
                mcc=round(float(matthews_corrcoef(y, p)), 6), auc=round(float(roc_auc_score(y, s)), 6) if len(set(y)) > 1 else float("nan"),
                specificity=round(float(spec), 6), n_test=len(y))


def append(path, df):
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["resq_classical", "resq_quantum", "ft"])
    ap.add_argument("--dataset", required=True, choices=["breakhis", "bi"])
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", default="results_breast2")
    ap.add_argument("--backbone", default="resnet50", choices=["resnet50", "densenet121"], help="only for --task ft")
    ap.add_argument("--aug", default="base", choices=["base", "strong"], help="only for --task ft (base = Va, strong = Va+c)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="BreakHis: split seeds 0-4; BI: fold ids 0-4")
    ap.add_argument("--mags", nargs="+", default=MAGS)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="smoke test: tiny subsample, 2 epochs, results go to <out_dir>/quick")
    a = ap.parse_args()
    a.seeds = a.seeds if a.seeds is not None else list(range(5))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    workers = a.workers if a.workers is not None else (min(4, os.cpu_count() or 1) if dev.type == "cuda" else 0)
    if a.task == "ft": max_ep, pat, md, bs = 30, 5, 0.0, a.bs or 16          # existing RFRKM fine-tuning recipe (max 30, patience 5)
    else: max_ep, pat, md, bs = 100, 20, 1e-4, a.bs or 64                      # ResQ models: early stopping, see BREAST_VARIANTS.md
    if a.quick: max_ep, pat = 2, 2
    out_dir = os.path.join(a.out_dir, "quick") if a.quick else a.out_dir; os.makedirs(out_dir, exist_ok=True)
    name = {"resq_classical": "ClassicalResNet50", "resq_quantum": "ResQ-50", "ft": f"ft-{a.backbone}-{a.aug}"}[a.task]
    res_csv = os.path.join(out_dir, f"breast2_{a.dataset}_{name}.csv"); pred_csv = os.path.join(out_dir, f"breast2_{a.dataset}_{name}_preds.csv")
    first = pd.read_csv(os.path.join(HERE, "breakhis_patient_splits.csv" if a.dataset == "breakhis" else "bi_5fold_splits.csv")).filepath.iloc[0]
    root = resolve_root(a.data_root, first)
    print(f"device={dev} amp={amp} workers={workers} task={a.task} name={name} dataset={a.dataset} root={root} bs={bs} max_ep={max_ep} pat={pat}", flush=True)
    done = set(map(tuple, pd.read_csv(res_csv)[["seed", "mag"]].values)) if os.path.exists(res_csv) else set()
    for seed, mag, sub in enumerate_runs(a):
        if (seed, mag) in done: print(f"SKIP {name} seed={seed} mag={mag}"); continue
        if a.quick: sub = quick_subsample(sub)
        for k in ("train", "val", "test"):
            assert (sub.split == k).sum() > 0
        trp, tep = set(sub[sub.split == "train"].filepath), set(sub[sub.split == "test"].filepath); assert not (trp & tep), "train/test overlap"
        if a.dataset == "breakhis":
            pt = {k: set(sub[sub.split == k].patient_id) for k in ("train", "val", "test")}
            assert not (pt["train"] & pt["val"]) and not (pt["train"] & pt["test"]) and not (pt["val"] & pt["test"]), "patient overlap"
        torch.manual_seed(1000 + seed); np.random.seed(1000 + seed)
        mk = lambda k, tf, sh: DataLoader(DS(sub[sub.split == k], root, tf), batch_size=bs, shuffle=sh, num_workers=workers, pin_memory=amp, collate_fn=_collate, drop_last=False)
        trf = tf_train(a.aug if a.task == "ft" else "base")
        loaders = dict(train=mk("train", trf, True), val=mk("val", TF_EVAL, False), test=mk("test", TF_EVAL, False))
        model = ResQClassical(amp) if a.task == "resq_classical" else ResQHybrid(amp) if a.task == "resq_quantum" else FTNet(a.backbone, amp)
        print(f"\n=== {name} seed={seed} mag={mag} train={ (sub.split=='train').sum()} val={(sub.split=='val').sum()} test={(sub.split=='test').sum()} ===", flush=True)
        t0 = time.time(); info = fit(model, loaders, dev, max_ep, pat, md, amp, f"{name} s{seed} {mag}")
        y, p, s, fps = predict(model, loaders["test"], dev); m = metrics(y, p, s)
        row = dict(seed=seed, mag=mag, model=name, dataset=a.dataset, protocol="same_split_patient_wise" if a.dataset == "breakhis" else "5fold_cv_stratified_seed0",
                   note="same-protocol rerun (our split)", **m, **info, train_seconds=round(time.time() - t0, 1), device=str(dev))
        if a.task == "ft":
            fm = model.m; (setattr(fm, "fc", nn.Identity()) if a.backbone == "resnet50" else setattr(fm, "classifier", nn.Identity()))
            fm.eval(); t1 = time.time(); X = extract(fm, sub, root, dev, workers=workers)
            fd = os.path.join(out_dir, "feats"); os.makedirs(fd, exist_ok=True)
            np.savez_compressed(os.path.join(fd, f"feat_{a.dataset}_{name}_{seed}_{mag}.npz"), X=X.astype(np.float16), filepath=sub.filepath.values.astype(str), split=sub.split.values.astype(str), label=sub.label.values)
            row["feat_dim"] = X.shape[1]; row["extract_seconds"] = round(time.time() - t1, 1)
        append(pred_csv, pd.DataFrame(dict(filepath=fps, y_true=y, y_pred=p, score=s, seed=seed, mag=mag, model=name)))
        append(res_csv, pd.DataFrame([row]))     # row written LAST: a run counts as done only if its preds+features exist
        print(f"DONE {name} seed={seed} mag={mag}: test acc {m['accuracy']:.2f}% (val-selected epoch {info['best_epoch']}, {row['train_seconds']/60:.1f} min)", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
