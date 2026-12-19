"""run_distill_faithful.py -- Distill-FusionNet re-run on OUR splits, following the public notebooks of
https://github.com/talatmcc/advanced-lung-cancer-detection  (01 teacher, 02 students CNN1-CNN5, 03 KD).

What it does (per seed in 42, 70, 165, on the SAME 35/35/30 image lists as the RFRKM study):
  1. fine-tunes the EfficientNet-B0 teacher            (notebook 01: Adam 1e-3, ReduceLROnPlateau, <=50 epochs, patience 5 on val loss,
                                                         flip + rotation(10) + contrast(0.2) augmentation, batch 48, best-val-loss weights)
  2. distils it into the student(s)                    (notebook 03: T=2, alpha=0.5, Adam 1e-3 wd 1e-4, <=100 epochs, patience 5, flip only)
       --students cnn3  : CustomCNN  of notebook 03 (10,967 parameters)  <- the architecture the public KD notebook really uses
       --students cnn4  : CustomCNN4 of notebook 02 (105,344 parameters) <- the size quoted in the paper text
       --losses  public : alpha*KL + (1-alpha)*CrossEntropy            (as coded in notebook 03)
       --losses  paper  : alpha*KL + (1-alpha)*class-balanced focal     (as described in the paper; beta, gamma are OUR assumption: 0.9999, 2.0)
  3. writes per-image predictions so that the comparison with RFRKM can be done on IDENTICAL test images (McNemar, bootstrap).

Faithfulness notes
  * Notebook 03 returns the LAST-epoch student (after early stopping), not the best-val checkpoint; we do the same unless --reload_best.
  * Label convention of the splits file: label 0 = lung-cancerous, 1 = lung-non-cancerous (folder order, as in the notebooks).
    Outputs use y = 1 for CANCEROUS (positive class), as everywhere else in this project.
  * --split_mode notebook rebuilds the notebooks' own split (os.listdir order, random_state=seed) to reproduce the paper's setting.

Usage (Kaggle GPU notebook, internet ON for the torchvision weights):
  !python run_distill_faithful.py --quick   --data_root /kaggle/input/<lung-dataset>/<folder that contains lung-cancerous/>
  !python run_distill_faithful.py --full    --data_root ...
Resumable: finished (seed, student, loss) rows are skipped; teacher checkpoints are kept in --out.
"""
import os, sys, time, json, argparse, random
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef, confusion_matrix
from sklearn.model_selection import train_test_split

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CLASSES = ["lung-cancerous", "lung-non-cancerous"]


# ----------------------------------------------------------------------------- students (copied from the notebooks)
class CustomCNN3(nn.Module):          # notebook 03 (KD student) = CNN3 of notebook 02, 10,967 parameters
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(2, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(4, 6, 3, padding=1), nn.ReLU(), nn.MaxPool2d(4, 4))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(6 * 14 * 14, 9), nn.ReLU(), nn.Linear(9, num_classes))
    def forward(self, x): return self.classifier(self.features(x))


class CustomCNN4(nn.Module):          # notebook 02, 105,344 parameters
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(4, 4),
            nn.Conv2d(16, 40, 3, padding=1), nn.ReLU(), nn.MaxPool2d(4, 4))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(40 * 7 * 7, 50), nn.ReLU(), nn.Linear(50, num_classes))
    def forward(self, x): return self.classifier(self.features(x))


STUDENTS = {"cnn3": CustomCNN3, "cnn4": CustomCNN4}


def build_teacher(pretrained=True):
    m = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    return m


# ----------------------------------------------------------------------------- losses
class KDLoss(nn.Module):
    def __init__(self, T_=2.0, alpha=0.5, hard="ce", beta=0.9999, gamma=2.0, class_counts=None):
        super().__init__()
        self.T, self.alpha, self.hard, self.gamma = T_, alpha, hard, gamma
        if hard == "cbfocal":
            n = torch.tensor(class_counts, dtype=torch.float)
            w = (1.0 - beta) / (1.0 - torch.pow(beta, n)); w = w / w.sum() * len(n)   # Cui et al. 2019, normalised
            self.register_buffer("w", w)
    def forward(self, s_logits, t_logits, y):
        soft = F.kl_div(F.log_softmax(s_logits / self.T, 1), F.softmax(t_logits / self.T, 1), reduction="batchmean")
        if self.hard == "ce":
            h = F.cross_entropy(s_logits, y)
        else:
            logp = F.log_softmax(s_logits, 1).gather(1, y[:, None])[:, 0]
            h = (-self.w[y] * (1 - logp.exp()) ** self.gamma * logp).mean()
        return self.alpha * soft + (1 - self.alpha) * h


# ----------------------------------------------------------------------------- data
class DS(Dataset):
    def __init__(self, paths, labels, tf): self.p, self.y, self.tf = list(paths), list(labels), tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert("RGB")), int(self.y[i]), i


def tfm(kind):
    ev = [T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)]
    if kind == "eval": return T.Compose(ev)
    if kind == "teacher": return T.Compose([T.Resize((224, 224)), T.RandomHorizontalFlip(), T.RandomRotation(10), T.ColorJitter(contrast=0.2), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize((224, 224)), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])   # student


def get_split(args, seed):
    if args.split_mode == "notebook":                      # the notebooks' own split, os.listdir order (Linux/Kaggle)
        paths, labels = [], []
        for i, c in enumerate(CLASSES):
            for n in os.listdir(os.path.join(args.data_root, c)): paths.append(f"{c}/{n}"); labels.append(i)
        paths, labels = np.array(paths), np.array(labels)
        a, te, ya, yte = train_test_split(paths, labels, test_size=0.30, stratify=labels, random_state=seed)
        tr, va, ytr, yva = train_test_split(a, ya, test_size=0.50, stratify=ya, random_state=seed)
        return {"train": (tr, ytr), "val": (va, yva), "test": (te, yte)}
    sp = pd.read_csv(args.splits); sp = sp[sp.seed == seed]
    return {k: (sp[sp.split == k].filepath.values, sp[sp.split == k].label.values) for k in ("train", "val", "test")}


def loaders(args, sp, kind, shuffle_train=True):
    out = {}
    for k, (p, y) in sp.items():
        if args.quick: p, y = p[:args.quick_n], y[:args.quick_n]
        full = [os.path.join(args.data_root, q) for q in p]
        out[k] = DataLoader(DS(full, y, tfm(kind if k == "train" else "eval")), batch_size=48, shuffle=(k == "train" and shuffle_train),
                            num_workers=args.workers, pin_memory=torch.cuda.is_available())
    return out


# ----------------------------------------------------------------------------- training
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def run_epoch_ce(model, dl, dev, opt=None):
    train = opt is not None; model.train(train); tot = cor = 0; ls = 0.0
    with torch.set_grad_enabled(train):
        for x, y, _ in dl:
            x, y = x.to(dev), y.to(dev); o = model(x); l = F.cross_entropy(o, y)
            if train: opt.zero_grad(); l.backward(); opt.step()
            ls += l.item() * len(y); tot += len(y); cor += (o.argmax(1) == y).sum().item()
    return ls / tot, cor / tot


def train_teacher(sp_loaders, dev, seed, out, epochs):
    ck = os.path.join(out, f"teacher_seed{seed}.pth"); m = build_teacher().to(dev)
    if os.path.exists(ck):
        m.load_state_dict(torch.load(ck, map_location=dev)); return m
    opt = torch.optim.Adam(m.parameters(), lr=1e-3); sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.1, patience=5)
    best, cnt = 1e9, 0
    for ep in range(epochs):
        trl, tra = run_epoch_ce(m, sp_loaders["train"], dev, opt); vl, va = run_epoch_ce(m, sp_loaders["val"], dev)
        print(f"  teacher ep {ep+1}: train {trl:.4f}/{tra:.4f}  val {vl:.4f}/{va:.4f}", flush=True); sch.step(vl)
        if vl < best: best, cnt = vl, 0; torch.save(m.state_dict(), ck)
        else:
            cnt += 1
            if cnt >= 5: break
    m.load_state_dict(torch.load(ck, map_location=dev)); return m


def train_student(student, teacher, sp_loaders, dev, loss_fn, epochs, reload_best, tag, out):
    opt = torch.optim.Adam(student.parameters(), lr=1e-3, weight_decay=1e-4); teacher.eval()
    best, cnt = 1e9, 0; ck = os.path.join(out, f"best_{tag}.pth")
    for ep in range(epochs):
        student.train(); n = 0; ls = 0.0
        for x, y, _ in sp_loaders["train"]:
            x, y = x.to(dev), y.to(dev)
            with torch.no_grad(): tl = teacher(x)
            l = loss_fn(student(x), tl, y); opt.zero_grad(); l.backward(); opt.step(); ls += l.item() * len(y); n += len(y)
        student.eval(); vl = vn = 0
        with torch.no_grad():
            for x, y, _ in sp_loaders["val"]:
                x, y = x.to(dev), y.to(dev); vl += loss_fn(student(x), teacher(x), y).item() * len(y); vn += len(y)
        vl /= vn; print(f"  {tag} ep {ep+1}: train {ls/n:.4f}  val {vl:.4f}", flush=True)
        if vl < best: best, cnt = vl, 0; torch.save(student.state_dict(), ck)
        else:
            cnt += 1
            if cnt >= 5: break
    if reload_best: student.load_state_dict(torch.load(ck, map_location=dev))
    return student


@torch.no_grad()
def predict(model, dl, dev):
    model.eval(); sc, ys, idx = [], [], []; t0 = time.time()
    for x, y, i in dl:
        p = F.softmax(model(x.to(dev)), 1)[:, 0]          # label 0 = cancerous -> score of the cancerous class
        sc.append(p.cpu().numpy()); ys.append(y.numpy()); idx.append(i.numpy())
    return np.concatenate(sc), np.concatenate(ys), np.concatenate(idx), time.time() - t0


def metrics(score, y_lab):
    y = 1 - np.asarray(y_lab)                                # y = 1 cancerous
    pred = (score >= 0.5).astype(int); tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=100 * (tp + tn) / len(y), sensitivity=100 * tp / (tp + fn), specificity=100 * tn / (tn + fp), f1=100 * f1_score(y, pred),
                mcc=matthews_corrcoef(y, pred), auc=roc_auc_score(y, score), tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn), n_test=len(y))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="folder that contains lung-cancerous/ and lung-non-cancerous/")
    ap.add_argument("--splits", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits", "lung_splits.csv"))
    ap.add_argument("--split_mode", choices=["ours", "notebook"], default="ours")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 70, 165])
    ap.add_argument("--students", nargs="+", default=["cnn3", "cnn4"], choices=list(STUDENTS))
    ap.add_argument("--losses", nargs="+", default=["public", "paper"], choices=["public", "paper"])
    ap.add_argument("--out", default="results_distill"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--teacher_epochs", type=int, default=50); ap.add_argument("--student_epochs", type=int, default=100)
    ap.add_argument("--reload_best", action="store_true"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--quick_n", type=int, default=96)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    if args.quick: args.teacher_epochs = args.student_epochs = 1; args.seeds = args.seeds[:1]
    os.makedirs(args.out, exist_ok=True); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device", dev)
    mpath, ppath = os.path.join(args.out, "lung_distill_metrics.csv"), os.path.join(args.out, "lung_distill_preds.csv")
    done = pd.read_csv(mpath) if os.path.exists(mpath) else pd.DataFrame()
    rows = done.to_dict("records") if len(done) else []; preds = [pd.read_csv(ppath)] if os.path.exists(ppath) else []
    key = lambda s, st, lo: any(r["seed"] == s and r["model"] == st and r["loss"] == lo for r in rows)
    for seed in args.seeds:
        seed_all(seed); sp = get_split(args, seed)
        counts = [int((sp["train"][1] == c).sum()) for c in (0, 1)]
        print(f"=== seed {seed}: train/val/test = {len(sp['train'][1])}/{len(sp['val'][1])}/{len(sp['test'][1])}, train class counts {counts}")
        tdl = loaders(args, sp, "teacher"); teacher = train_teacher(tdl, dev, seed, args.out, args.teacher_epochs)
        edl = loaders(args, sp, "eval"); sc, yl, ix, tt = predict(teacher, edl["test"], dev)
        tp_ = sp["test"][0][:len(yl)] if not args.quick else sp["test"][0][:args.quick_n]
        if not key(seed, "teacher_efficientnet_b0", "ce"):
            m = metrics(sc, yl); m.update(seed=seed, model="teacher_efficientnet_b0", loss="ce", params=sum(p.numel() for p in teacher.parameters()), test_seconds=tt, split_mode=args.split_mode); rows.append(m)
            preds.append(pd.DataFrame(dict(seed=seed, model="teacher_efficientnet_b0", loss="ce", filepath=tp_[ix], y_true=1 - yl, score=sc)))
        sdl = loaders(args, sp, "student")
        for st in args.students:
            for lo in args.losses:
                if key(seed, st, lo): continue
                seed_all(seed); student = STUDENTS[st]().to(dev); npar = sum(p.numel() for p in student.parameters())
                lf = KDLoss(2.0, 0.5, "ce" if lo == "public" else "cbfocal", class_counts=counts).to(dev)
                t0 = time.time(); student = train_student(student, teacher, sdl, dev, lf, args.student_epochs, args.reload_best, f"{st}_{lo}_s{seed}", args.out)
                trt = time.time() - t0; sc, yl, ix, tt = predict(student, edl["test"], dev)
                m = metrics(sc, yl); m.update(seed=seed, model=st, loss=lo, params=npar, train_seconds=trt, test_seconds=tt, split_mode=args.split_mode); rows.append(m)
                preds.append(pd.DataFrame(dict(seed=seed, model=st, loss=lo, filepath=tp_[ix], y_true=1 - yl, score=sc)))
                print(f"  >>> seed {seed} {st}/{lo}: params {npar}, acc {m['accuracy']:.2f}, sens {m['sensitivity']:.2f}, spec {m['specificity']:.2f}, errors {m['fp']+m['fn']}", flush=True)
                pd.DataFrame(rows).to_csv(mpath, index=False); pd.concat(preds).to_csv(ppath, index=False)
    pd.DataFrame(rows).to_csv(mpath, index=False); pd.concat(preds).to_csv(ppath, index=False)
    print(pd.DataFrame(rows)[["seed", "model", "loss", "params", "accuracy", "sensitivity", "specificity", "mcc", "auc", "fp", "fn"]].to_string(index=False))


if __name__ == "__main__":
    main()
