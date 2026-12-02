"""run_resq.py — ResQ-50 and ClassicalResNet50 on our exact BreakHis patient-wise splits.

Usage (Kaggle GPU notebook):
  !python run_resq.py --data_root /kaggle/input/breakhis-dataset/ --splits splits/breakhis_patient_splits.csv
  # Quantum circuit is CPU-bound (Qiskit Aer); use --no_quantum to skip it and run only ClassicalResNet50.
  # Resumable: existing rows in results/breakhis_resq.csv are skipped.

NOTE on quantum time:
  1-qubit Aer simulator: ~0.5-5ms per circuit call. Each training batch (size 64) needs
  64 × 3 = 192 circuit calls (1 forward + 2 backward parameter-shift per sample).
  Estimated: 1 epoch ≈ 15-150s per magnification. With 500 epochs × 5 seeds × 4 mags → 40-400 hours.
  RECOMMENDATION: use --no_quantum (ClassicalResNet50 only) unless a GPU cluster with fast
  CPU cores is available. The classical head is what most papers compare against anyway.
"""
import os, sys, time, json, argparse
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef, confusion_matrix

EPOCHS = 500
BATCH  = 64
LR     = 0.001
MAGS   = ["40X", "100X", "200X", "400X"]


# ── Dataset ────────────────────────────────────────────────────────────────────
class BreaKHisDataset(Dataset):
    def __init__(self, df, data_root, transform):
        self.df = df.reset_index(drop=True)
        self.root = data_root
        self.transform = transform
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        path = os.path.join(self.root, row["filepath"])
        img = Image.open(path).convert("RGB")
        return self.transform(img), int(row["label"])


def make_loaders(splits_df, seed, mag, data_root, batch):
    sub = splits_df[(splits_df["seed"] == seed) & (splits_df["mag"] == mag)]
    tfm_train = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(),
                            T.ToTensor(), T.Normalize([.485,.456,.406],[.229,.224,.225])])
    tfm_eval  = T.Compose([T.Resize(256), T.CenterCrop(224),
                            T.ToTensor(), T.Normalize([.485,.456,.406],[.229,.224,.225])])
    loaders = {}
    for spl, tfm, sh in [("train", tfm_train, True), ("val", tfm_eval, False), ("test", tfm_eval, False)]:
        ds = BreaKHisDataset(sub[sub["split"] == spl], data_root, tfm)
        loaders[spl] = DataLoader(ds, batch_size=batch, shuffle=sh, num_workers=2, pin_memory=True)
    return loaders


# ── Models ─────────────────────────────────────────────────────────────────────
class ClassicalResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = models.resnet50(weights="IMAGENET1K_V1")
        self.model.fc = nn.Sequential(
            nn.Linear(self.model.fc.in_features, self.model.fc.out_features),
            nn.ReLU(), nn.Linear(self.model.fc.out_features, 2))
    def forward(self, x): return self.model(x)


def build_quantum_model():
    """Import and build ResQ hybrid model (requires qiskit + qiskit-aer)."""
    try:
        import qiskit
        from qiskit_aer import Aer
        from qiskit.circuit import Parameter
        import qiskit.circuit
    except ImportError:
        raise ImportError("qiskit and qiskit-aer must be installed: pip install qiskit qiskit-aer")
    # Inline quantum circuit (matches ResQ_model.py exactly)
    import qiskit as qk
    class _QC:
        def __init__(self, n_qubits, backend, shots):
            circ = qk.QuantumCircuit(n_qubits)
            self.theta = Parameter("theta")
            circ.h(range(n_qubits)); circ.barrier()
            circ.ry(self.theta, range(n_qubits)); circ.measure_all()
            self._circuit = circ; self.backend = backend; self.shots = shots
        def run(self, thetas):
            from qiskit import transpile; from qiskit_aer import AerSimulator
            tc = transpile(self._circuit, self.backend)
            job = self.backend.run(tc, shots=self.shots,
                                   parameter_binds=[{self.theta: t} for t in thetas])
            result = job.result().get_counts()
            counts = np.array(list(result.values()))
            states = np.array(list(result.keys())).astype(float)
            return np.array([np.sum(states * counts / self.shots)])

    class _HybridFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp, qc, shift):
            ctx.shift = shift; ctx.qc = qc
            exp = qc.run(inp.tolist())
            res = torch.tensor([exp]); ctx.save_for_backward(inp, res); return res
        @staticmethod
        def backward(ctx, grad):
            inp, _ = ctx.saved_tensors; inp = np.array(inp.tolist())
            grads = []
            for val in inp:
                r = ctx.qc.run([val + ctx.shift])
                l = ctx.qc.run([val - ctx.shift])
                grads.append(0.5 * (r - l))
            g = torch.tensor([grads]).float() * grad.float()
            return g.reshape_as(torch.tensor([grads]).float()), None, None

    class _Hybrid(nn.Module):
        def __init__(self, n_qubits, backend, shots, shift):
            super().__init__(); self.qc = _QC(n_qubits, backend, shots); self.shift = shift
        def forward(self, x): return _HybridFn.apply(x, self.qc, self.shift)

    class _Quantum(nn.Module):
        def __init__(self):
            super().__init__()
            backend = Aer.get_backend("aer_simulator")
            self.hybrid = _Hybrid(1, backend, 100, np.pi/2)
        def forward(self, x):
            out = torch.zeros(x.shape[0], 2)
            for i in range(x.shape[0]):
                q = self.hybrid(x[i:i+1])
                out[i] = torch.cat([q, 1 - q], -1)
            return out

    class _ResQ(nn.Module):
        def __init__(self):
            super().__init__()
            base = models.resnet50(weights="IMAGENET1K_V1")
            base.fc = nn.Sequential(nn.Linear(base.fc.in_features, base.fc.out_features),
                                    nn.ReLU(), nn.Linear(base.fc.out_features, 1))
            self.classical = base; self.quantum = _Quantum()
        def forward(self, x):
            c = self.classical(x); return self.quantum(c)
    return _ResQ()


# ── Training ───────────────────────────────────────────────────────────────────
def train_one(model, loaders, device, out_path, epochs=EPOCHS):
    model = model.to(device)
    crit = nn.CrossEntropyLoss()
    opt  = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=7, gamma=0.1)
    best_val_loss = float("inf"); best_state = None

    ckpt_path = out_path.replace(".tmp", "") + ".ckpt"
    start_ep = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_ep = ck["epoch"] + 1; best_val_loss = ck["best_val_loss"]
        best_state = ck.get("best_state"); print(f"  Resuming from epoch {start_ep}")

    for ep in range(start_ep, epochs):
        model.train()
        for xb, yb in loaders["train"]:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); out = model(xb)
            loss = crit(F.log_softmax(out, 1), yb); loss.backward(); opt.step()
        sched.step()
        # Validation
        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for xb, yb in loaders["val"]:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += crit(model(xb), yb).item()
        val_loss /= len(loaders["val"])
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        torch.save({"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
                    "best_val_loss": best_val_loss, "best_state": best_state}, ckpt_path)
        if (ep+1) % 50 == 0: print(f"  ep {ep+1}/{epochs} val_loss={val_loss:.4f}")
    return best_state


def evaluate(model, state, loader, device):
    model.load_state_dict(state); model.eval(); model.to(device)
    all_y, all_p, all_s = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb)
            probs = torch.softmax(out, 1)[:, 1].cpu().numpy()
            preds = out.argmax(1).cpu().numpy()
            all_y.extend(yb.numpy()); all_p.extend(preds); all_s.extend(probs)
    y, p, s = np.array(all_y), np.array(all_p), np.array(all_s)
    acc  = float((y == p).mean())
    f1   = float(f1_score(y, p, average="macro", zero_division=0))
    mcc  = float(matthews_corrcoef(y, p))
    auc  = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")
    cm   = confusion_matrix(y, p, labels=[0,1])
    spec = float(cm[0,0] / cm[0].sum()) if cm[0].sum() > 0 else float("nan")
    return dict(accuracy=round(acc*100,4), f1=round(f1,6), mcc=round(mcc,6),
                auc=round(auc,6), specificity=round(spec,6), n_test=len(y))


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="Path to BreaKHis_v1/.../breast/")
    ap.add_argument("--splits",    default="splits/breakhis_patient_splits.csv")
    ap.add_argument("--out",       default="results/breakhis_resq.csv")
    ap.add_argument("--mags",      nargs="+", default=MAGS)
    ap.add_argument("--seeds",     nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--epochs",    type=int, default=EPOCHS)
    ap.add_argument("--no_quantum", action="store_true", help="Skip 1-qubit VQC (runs ClassicalResNet50 only)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if not torch.cuda.is_available():
        print("WARNING: no GPU. ClassicalResNet50 will be slow; quantum VQC will be VERY slow.")
        if not args.no_quantum:
            print("Strongly recommend --no_quantum on CPU-only machines (quantum sim is CPU-bound).")

    splits_df = pd.read_csv(args.splits)
    out_path  = args.out; os.makedirs(os.path.dirname(out_path), exist_ok=True)
    existing  = pd.read_csv(out_path) if os.path.exists(out_path) else pd.DataFrame()

    model_names = ["ClassicalResNet50"] + ([] if args.no_quantum else ["ResQ-50"])

    rows = []
    for seed in args.seeds:
        for mag in args.mags:
            for mname in model_names:
                key = f"seed={seed} mag={mag} model={mname}"
                if not existing.empty and len(existing[(existing.seed==seed) & (existing.mag==mag) & (existing.model==mname)]) > 0:
                    print(f"  SKIP (exists): {key}"); continue
                print(f"\n=== {key} ===")
                loaders = make_loaders(splits_df, seed, mag, args.data_root, BATCH)
                t0 = time.time()
                if mname == "ClassicalResNet50":
                    model = ClassicalResNet50()
                else:
                    model = build_quantum_model()
                    if not torch.cuda.is_available():
                        print(f"  QUANTUM on CPU: estimated >>24h for all seeds/mags. Consider --no_quantum.")
                ckpt_prefix = f"ckpt_{mname}_{seed}_{mag}"
                best_state = train_one(model, loaders, device, ckpt_prefix, args.epochs)
                metrics = evaluate(model, best_state, loaders["test"], device)
                elapsed = time.time() - t0
                row = dict(seed=seed, mag=mag, model=mname, protocol="same_split_patient_wise",
                           note="same-protocol rerun (our split)", **metrics, train_seconds=round(elapsed,1))
                rows.append(row)
                pd.DataFrame(rows).to_csv(out_path, index=False)
                print(f"  Done: acc={metrics['accuracy']:.2f}% in {elapsed/60:.1f} min")
    print(f"\nAll done. Results in {out_path}")


if __name__ == "__main__":
    main()
