# WARNING (added 2026-12-20): the "CNN3" below is NOT the CNN3 of the Distill-FusionNet repo. The repo's KD notebook (03) distils into
# CustomCNN (3->2->4->6 channels, 10,967 parameters), the paper text quotes 105,344 parameters (CNN4 of notebook 02). Use
# run_distill_faithful.py, which copies both architectures and the training recipe from the public notebooks.
"""run_distill.py — Distill-FusionNet (teacher EfficientNet-B0 + CNN3 student KD) on our Lung splits.

Based on Distill-FusionNet paper: teacher EfficientNet-B0 fine-tuned on train; student CNN3
trained with knowledge distillation (T=2, alpha=0.5). Same splits as our RFRKM experiments
(seeds 42, 70, 165; 35/35/30; listdir order).

Student model: CNN3 (repo implementation). Parameter count is printed at startup.
Note: the paper's CNN4 architecture (~105K params) is a separate, larger model.
      CNN3 is the compact 3-conv student from the Distill-FusionNet repository.

Usage:
  !python run_distill.py --data_root /kaggle/input/lung-dataset/ --splits splits/lung_splits.csv

Output:
  results/lung_distill.csv (seed, model, accuracy, f1, mcc, auc, specificity, n_test)
  results/lung_distill_preds.csv (seed, model, filepath, y_true, y_pred, score)
  - model='Teacher_EfficientNet-B0': fine-tuned teacher (our rerun, NOT the published Distill-FusionNet number)
  - model='Distill-FusionNet (repo implementation)': CNN3 student trained with KD
"""
import os, sys, time, argparse
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef, confusion_matrix

TEACHER_EPOCHS = 30
STUDENT_EPOCHS = 30
BATCH  = 32
LR_T   = 1e-4
LR_S   = 1e-3
KD_T   = 2.0    # temperature
KD_A   = 0.5    # alpha (weight on KD loss)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ── Dataset ────────────────────────────────────────────────────────────────────
class LungDataset(Dataset):
    def __init__(self, df, data_root, transform):
        self.df = df.reset_index(drop=True)
        self.root = data_root
        self.transform = transform
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        path = os.path.join(self.root, row["filepath"])
        img = Image.open(path).convert("RGB")
        return self.transform(img), int(row["label"]), row["filepath"]


def _collate(batch):
    imgs, labels, paths = zip(*batch)
    return torch.stack(imgs), torch.tensor(labels), list(paths)


def make_loaders(splits_df, seed, data_root, batch):
    sub = splits_df[splits_df["seed"] == seed]
    tfm_train = T.Compose([T.Resize((224,224)), T.RandomHorizontalFlip(),
                            T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    tfm_eval  = T.Compose([T.Resize((224,224)),
                            T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    loaders = {}
    for spl, tfm, sh in [("train", tfm_train, True), ("val", tfm_eval, False), ("test", tfm_eval, False)]:
        ds = LungDataset(sub[sub["split"] == spl], data_root, tfm)
        loaders[spl] = DataLoader(ds, batch_size=batch, shuffle=sh,
                                  num_workers=4, pin_memory=True, collate_fn=_collate)
    return loaders


# ── Teacher model: EfficientNet-B0 ────────────────────────────────────────────
def build_teacher():
    m = models.efficientnet_b0(weights="IMAGENET1K_V1")
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    return m


# ── Student model: CNN3 (Distill-FusionNet repo implementation) ───────────────
class CNN3(nn.Module):
    """Compact 3-conv student CNN (Distill-FusionNet repo implementation).

    Three convolutional blocks with decreasing spatial resolution followed by
    a small fully-connected head. Designed for knowledge distillation from
    EfficientNet-B0 teacher. Architecture matches the compact CNN3 student
    from the Distill-FusionNet codebase.
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 2)
        )
    def forward(self, x): return self.classifier(self.features(x))


# ── Training ───────────────────────────────────────────────────────────────────
def train_teacher(model, loaders, device, seed, out_dir, epochs=TEACHER_EPOCHS):
    model = model.to(device)
    crit  = nn.CrossEntropyLoss()
    opt   = torch.optim.Adam(model.parameters(), lr=LR_T)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val_acc = -1.0; best_state = None
    ckpt = os.path.join(out_dir, f"teacher_seed{seed}.ckpt")
    start_ep = 0
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_ep = ck["epoch"] + 1; best_val_acc = ck["best_val_acc"]
        best_state = ck.get("best_state"); print(f"  Teacher: resuming from epoch {start_ep}")
    for ep in range(start_ep, epochs):
        model.train()
        for xb, yb, _ in loaders["train"]:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
        sched.step()
        model.eval(); correct = total = 0
        with torch.no_grad():
            for xb, yb, _ in loaders["val"]:
                xb, yb = xb.to(device), yb.to(device)
                p = model(xb).argmax(1); correct += (p == yb).sum().item(); total += len(yb)
        val_acc = correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        torch.save({"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
                    "best_val_acc": best_val_acc, "best_state": best_state}, ckpt)
        if (ep+1) % 5 == 0: print(f"  Teacher ep {ep+1}/{epochs} val_acc={val_acc:.4f}")
    return best_state


def train_student_kd(student, teacher_state, loaders, device, seed, out_dir, epochs=STUDENT_EPOCHS):
    teacher = build_teacher().to(device)
    teacher.load_state_dict({k: v.to(device) for k, v in teacher_state.items()})
    teacher.eval()
    student = student.to(device)
    crit_ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(student.parameters(), lr=LR_S)
    best_val_acc = -1.0; best_state = None
    ckpt = os.path.join(out_dir, f"student_seed{seed}.ckpt")
    start_ep = 0
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=device)
        student.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_ep = ck["epoch"] + 1; best_val_acc = ck["best_val_acc"]
        best_state = ck.get("best_state"); print(f"  Student: resuming from epoch {start_ep}")
    for ep in range(start_ep, epochs):
        student.train()
        for xb, yb, _ in loaders["train"]:
            xb, yb = xb.to(device), yb.to(device)
            with torch.no_grad():
                t_logits = teacher(xb)
            s_logits = student(xb)
            loss_ce = crit_ce(s_logits, yb)
            soft_t = F.softmax(t_logits / KD_T, dim=1)
            soft_s = F.log_softmax(s_logits / KD_T, dim=1)
            loss_kd = F.kl_div(soft_s, soft_t, reduction="batchmean") * (KD_T ** 2)
            loss = KD_A * loss_kd + (1 - KD_A) * loss_ce
            opt.zero_grad(); loss.backward(); opt.step()
        student.eval(); correct = total = 0
        with torch.no_grad():
            for xb, yb, _ in loaders["val"]:
                xb, yb = xb.to(device), yb.to(device)
                p = student(xb).argmax(1); correct += (p == yb).sum().item(); total += len(yb)
        val_acc = correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
        torch.save({"epoch": ep, "model": student.state_dict(), "opt": opt.state_dict(),
                    "best_val_acc": best_val_acc, "best_state": best_state}, ckpt)
        if (ep+1) % 5 == 0: print(f"  Student ep {ep+1}/{epochs} val_acc={val_acc:.4f}")
    return best_state


def evaluate(model, state, loader, device):
    model.load_state_dict({k: v.to(device) for k, v in state.items()})
    model.eval(); model.to(device)
    all_y, all_p, all_s, all_fp = [], [], [], []
    with torch.no_grad():
        for xb, yb, fps in loader:
            xb = xb.to(device)
            out = model(xb)
            probs = torch.softmax(out, 1)[:, 1].cpu().numpy()
            preds = out.argmax(1).cpu().numpy()
            all_y.extend(yb.numpy()); all_p.extend(preds)
            all_s.extend(probs); all_fp.extend(fps)
    y, p, s = np.array(all_y), np.array(all_p), np.array(all_s)
    acc  = float((y == p).mean())
    f1   = float(f1_score(y, p, average="macro", zero_division=0))
    mcc  = float(matthews_corrcoef(y, p))
    auc  = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")
    cm   = confusion_matrix(y, p, labels=[0,1])
    spec = float(cm[0,0] / cm[0].sum()) if cm[0].sum() > 0 else float("nan")
    metrics = dict(accuracy=round(acc*100,4), f1=round(f1,6), mcc=round(mcc,6),
                   auc=round(auc,6), specificity=round(spec,6), n_test=len(y))
    preds_df = pd.DataFrame({"filepath": all_fp, "y_true": y, "y_pred": p, "score": s})
    return metrics, preds_df


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True,
                    help="Root dir of Lung dataset (contains lung-cancerous/ and lung-non-cancerous/)")
    ap.add_argument("--splits", default="splits/lung_splits.csv")
    ap.add_argument("--out",    default="results/lung_distill.csv")
    ap.add_argument("--preds_out", default="results/lung_distill_preds.csv",
                    help="Per-test-image predictions CSV (filepath,y_true,y_pred,score)")
    ap.add_argument("--seeds",  nargs="+", type=int, default=[42, 70, 165])
    ap.add_argument("--teacher_epochs", type=int, default=TEACHER_EPOCHS)
    ap.add_argument("--student_epochs", type=int, default=STUDENT_EPOCHS)
    args = ap.parse_args()

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    student_params = sum(p.numel() for p in CNN3().parameters())
    print(f"CNN3 (Distill-FusionNet repo implementation) parameters: {student_params:,}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ckpt_dir = "ckpts_distill"; os.makedirs(ckpt_dir, exist_ok=True)
    existing   = pd.read_csv(args.out) if os.path.exists(args.out) else pd.DataFrame()
    existing_p = pd.read_csv(args.preds_out) if os.path.exists(args.preds_out) else pd.DataFrame()

    splits_df = pd.read_csv(args.splits)
    rows, pred_rows = [], []

    for seed in args.seeds:
        print(f"\n{'='*60}\nSeed {seed}\n{'='*60}")
        loaders = make_loaders(splits_df, seed, args.data_root, BATCH)

        teacher_done = (not existing.empty and
                        len(existing[(existing.seed==seed) & (existing.model=="Teacher_EfficientNet-B0")]) > 0)
        teacher = build_teacher()
        t0 = time.time()
        if not teacher_done:
            print(f"[Teacher] Training... (expected ~{args.teacher_epochs*0.5:.0f}-{args.teacher_epochs:.0f} min on GPU)")
            best_t = train_teacher(teacher, loaders, device, seed, ckpt_dir, args.teacher_epochs)
            metrics_t, preds_t = evaluate(teacher, best_t, loaders["test"], device)
            elapsed = time.time() - t0
            row_t = dict(seed=seed, model="Teacher_EfficientNet-B0",
                         protocol="same_split_35_35_30",
                         note="same-protocol rerun (our split); NOT the published Distill-FusionNet number",
                         **metrics_t, train_seconds=round(elapsed,1))
            rows.append(row_t); pd.DataFrame(rows).to_csv(args.out, index=False)
            preds_t["seed"] = seed; preds_t["model"] = "Teacher_EfficientNet-B0"
            pred_rows.append(preds_t)
            pd.concat([existing_p] + pred_rows, ignore_index=True).to_csv(args.preds_out, index=False)
            print(f"  Teacher acc={metrics_t['accuracy']:.2f}% in {elapsed/60:.1f} min")
        else:
            print(f"  Teacher exists, loading checkpoint...")
            ckpt = os.path.join(ckpt_dir, f"teacher_seed{seed}.ckpt")
            if os.path.exists(ckpt):
                ck = torch.load(ckpt, map_location=device)
                teacher.load_state_dict(ck["best_state"] or ck["model"])
                best_t = ck["best_state"] or ck["model"]
            else:
                raise FileNotFoundError(f"Teacher checkpoint missing: {ckpt}. Delete result row and re-run.")

        student_done = (not existing.empty and
                        len(existing[(existing.seed==seed) &
                                     (existing.model=="Distill-FusionNet (repo implementation)")]) > 0)
        if not student_done:
            print(f"[CNN3 Student KD] Training (T={KD_T}, alpha={KD_A})...")
            student = CNN3()
            t0 = time.time()
            best_s = train_student_kd(student, best_t, loaders, device, seed, ckpt_dir, args.student_epochs)
            metrics_s, preds_s = evaluate(student, best_s, loaders["test"], device)
            elapsed = time.time() - t0
            row_s = dict(seed=seed, model="Distill-FusionNet (repo implementation)",
                         protocol="same_split_35_35_30",
                         note=(f"same-protocol rerun (our split); CNN3 ({student_params:,} params); "
                               f"KD from Teacher_EfficientNet-B0; NOT published Distill-FusionNet"),
                         **metrics_s, train_seconds=round(elapsed,1))
            rows.append(row_s); pd.DataFrame(rows).to_csv(args.out, index=False)
            preds_s["seed"] = seed; preds_s["model"] = "Distill-FusionNet (repo implementation)"
            pred_rows.append(preds_s)
            pd.concat([existing_p] + pred_rows, ignore_index=True).to_csv(args.preds_out, index=False)
            print(f"  CNN3 student acc={metrics_s['accuracy']:.2f}% in {elapsed/60:.1f} min")
        else:
            print(f"  Student exists, skipping.")

    print(f"\nAll done. Metrics: {args.out}  Predictions: {args.preds_out}")


if __name__ == "__main__":
    main()
