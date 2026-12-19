"""run_breast2.py - RFRKM + final-paper baseline classifiers on BI and BreakHis (CPU). See deliverables/final_paper.pdf.

Feature sets (variant ids):
  V0-R50 / V0-E0 / V0-D121 : frozen ImageNet features (existing runs are reused by the stats script, not recomputed here)  [not run here]
  Va-R50, Va-D121          : fine-tuned (augmentation 'base')   features from kaggle_breast2 (features/breast2/feats/...)
  Vac-R50, Vac-D121        : fine-tuned (augmentation 'strong')
  Vb                       : frozen ResNet-50 + EfficientNet-B0 + DenseNet-121 concatenated
  Vab                      : fine-tuned ResNet-50 + fine-tuned DenseNet-121 + frozen EfficientNet-B0 (aug chosen on VALIDATION, see --aug)
Datasets: breakhis (kaggle_breast2/breakhis_patient_splits.csv) and bi (kaggle_breast2/bi_5fold_splits.csv).
Per run: every model is tuned on the VALIDATION split only (60 configs, same budget), refit on train, test used once.
RFRKM-final = RFRKM or RFRKM-scaled picked by the existing validation-only rule (tuning.select_final_rfrkm).
Outputs (append-only, resumable): results/breast2_{dataset}_{variant}.csv, results/breast2_{dataset}_{variant}_choice.csv, results/scores_breast2/*.npz
Usage: python src/run_breast2.py --dataset breakhis --variant Va-R50 [--models ...] [--seeds 0 1] [--mags 100X] [--jobs 14] [--quick]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", ""); sys.path.insert(0, HERE)
import argparse, json, time
import numpy as np, pandas as pd
from baselines import MODELS
from tuning import tune, final_eval, select_final_rfrkm

KB = f"{ROOT}/kaggle_breast2"; FEATDIR = f"{ROOT}/features/breast2/feats"
FAST_MODELS = [m for m in MODELS if m != "RandomForest"]
BBNAME = {"R50": "resnet50", "D121": "densenet121", "E0": "efficientnet_b0"}


def frozen_lookup(dataset, bb):
    """filepath -> feature row for frozen features."""
    if dataset == "breakhis":
        idx = pd.read_csv(f"{ROOT}/results/breakhis_index.csv"); X = np.load(f"{ROOT}/features/BreakHis_{bb}_all.npy").astype(np.float64)
        return X, dict(zip(idx.path.values, idx.row.values))
    parts, mp = [], {}
    for sp in ("train", "test"):
        X = np.load(f"{ROOT}/features/BI_{bb}_{sp}.npy").astype(np.float64); f = pd.read_csv(f"{ROOT}/features/BI_{bb}_{sp}_files.csv")
        for i, name in enumerate(f.file.values): mp[f"{sp}/{name}"] = sum(len(p) for p in parts) + i
        parts.append(X)
    return np.concatenate(parts), mp


def ft_lookup(dataset, name, seed, mag, fps):
    z = np.load(f"{FEATDIR}/feat_{dataset}_{name}_{seed}_{mag}.npz", allow_pickle=False)
    m = {p: i for i, p in enumerate(z["filepath"])}; X = z["X"].astype(np.float64)
    return np.stack([X[m[p]] for p in fps])


def build_X(dataset, variant, seed, mag, fps, aug):
    """Feature matrix for the file paths `fps` (rows aligned with fps)."""
    def frozen(bb):
        X, mp = _FROZEN.setdefault((dataset, bb), frozen_lookup(dataset, BBNAME[bb])); return X[[mp[p] for p in fps]]
    def ft(bb, a): return ft_lookup(dataset, f"ft-{BBNAME[bb]}-{a}", seed, mag, fps)
    if variant == "Vb": return np.concatenate([frozen("R50"), frozen("E0"), frozen("D121")], 1)
    if variant == "Vab": return np.concatenate([ft("R50", aug), ft("D121", aug), frozen("E0")], 1)
    kind, bb = variant.split("-")
    if kind == "V0": return frozen(bb)
    a = "base" if kind == "Va" else "strong"
    return ft(bb, a)


_FROZEN = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["breakhis", "bi"]); ap.add_argument("--variant", required=True)
    ap.add_argument("--models", nargs="+", default=FAST_MODELS); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--mags", nargs="+", default=["40X", "100X", "200X", "400X"]); ap.add_argument("--jobs", type=int, default=14)
    ap.add_argument("--aug", default=None, choices=["base", "strong"], help="Vab only: augmentation setting chosen on validation")
    ap.add_argument("--quick", action="store_true", help="tiny test: n_iter=3 configs, results to results/quick_breast2/")
    ap.add_argument("--n_iter", type=int, default=60)
    a = ap.parse_args()
    if a.variant == "Vab" and not a.aug: raise SystemExit("Vab needs --aug base|strong (chosen on validation, see results/breast2_vab_aug_choice.json)")
    out = f"{ROOT}/results/quick_breast2" if a.quick else f"{ROOT}/results"; os.makedirs(f"{out}/scores_breast2", exist_ok=True)
    tag = a.variant + (f"_{a.aug}" if a.variant == "Vab" else "")
    res_p, ch_p, tun_p = (f"{out}/breast2_{a.dataset}_{tag}{s}.csv" for s in ("", "_choice", "_tuning"))
    done = set(map(tuple, pd.read_csv(res_p)[["seed", "mag", "model"]].values)) if os.path.exists(res_p) else set()
    sp = pd.read_csv(f"{KB}/{'breakhis_patient_splits' if a.dataset == 'breakhis' else 'bi_5fold_splits'}.csv")
    runs = [(s, m) for s in a.seeds for m in (a.mags if a.dataset == "breakhis" else ["BI"])]
    for seed, mag in runs:
        sub = sp[(sp.seed == seed) & (sp.mag == mag)] if a.dataset == "breakhis" else sp[sp.fold == seed]
        if a.quick: sub = pd.concat([sub[(sub.split == k) & (sub.label == c)].head(30) for k in ("train", "val", "test") for c in (0, 1)])
        need = [m for m in a.models + ["RFRKM-final"] if (seed, mag, m) not in done]
        if not need: continue
        g = {k: sub[sub.split == k] for k in ("train", "val", "test")}
        X = {k: build_X(a.dataset, a.variant, seed, mag, g[k].filepath.values, a.aug) for k in g}
        y = {k: g[k].label.values.astype(int) for k in g}
        if a.dataset == "breakhis":
            pt = {k: set(g[k].patient_id) for k in g}; assert not (pt["train"] & pt["test"]) and not (pt["train"] & pt["val"]) and not (pt["val"] & pt["test"])
        sel = {}; run = f"{mag}_split{seed}"
        for name in a.models:
            if (seed, mag, name) in done: continue
            t0 = time.time(); best, tdf = tune(name, X["train"], y["train"], seed, protocol="val", Xval=X["val"], yval=y["val"], n_jobs=a.jobs, n_iter=a.n_iter, run=run)
            s = tdf[tdf.selected].iloc[0]; sel[name] = s
            m = final_eval(name, best, X["train"], y["train"], X["test"], y["test"], seed, return_scores=True); sc = m.pop("_score"); pr = m.pop("_pred")
            m.update(picked="", dataset=a.dataset, variant=tag, mag=mag, seed=seed, model=name, best_params=json.dumps(best), val_acc=float(s.val_acc), val_auc=float(s.val_auc),
                     tune_seconds=round(time.time() - t0, 1), n_train=len(y["train"]), n_val=len(y["val"]), n_test=len(y["test"]), feat_dim=X["train"].shape[1])
            np.savez_compressed(f"{out}/scores_breast2/{a.dataset}_{tag}_{seed}_{mag}_{name}.npz", y=y["test"], score=sc, pred=pr, filepath=g["test"].filepath.values.astype(str))
            tdf.to_csv(tun_p, mode="a", header=not os.path.exists(tun_p), index=False)
            pd.DataFrame([m]).to_csv(res_p, mode="a", header=not os.path.exists(res_p), index=False)
            print(f"{a.dataset} {tag} {run} {name:13s} val={s.val_acc:.3f} test_acc={m['accuracy']:.2f} ({m['tune_seconds']}s)", flush=True)
        if "RFRKM-final" in need and "RFRKM" in a.models and "RFRKM-scaled" in a.models:
            if "RFRKM" not in sel or "RFRKM-scaled" not in sel:   # resumed: read selected rows back from the tuning log
                tl = pd.read_csv(tun_p); tl = tl[(tl.run == run) & tl.selected]; sel = {r.model: r for r in tl.itertuples() if r.model in ("RFRKM", "RFRKM-scaled")}
                sel = {k: dict(val_acc=v.val_acc, val_auc=v.val_auc) for k, v in sel.items()}
            pick = select_final_rfrkm(sel["RFRKM"], sel["RFRKM-scaled"])
            src = pd.read_csv(res_p); r = src[(src.seed == seed) & (src.mag == mag) & (src.model == pick)].iloc[0].to_dict(); r["model"] = "RFRKM-final"; r["picked"] = pick
            pd.DataFrame([r]).to_csv(res_p, mode="a", header=False, index=False)
            z = np.load(f"{out}/scores_breast2/{a.dataset}_{tag}_{seed}_{mag}_{pick}.npz"); np.savez_compressed(f"{out}/scores_breast2/{a.dataset}_{tag}_{seed}_{mag}_RFRKM-final.npz", **{k: z[k] for k in z})
            pd.DataFrame([dict(dataset=a.dataset, variant=tag, seed=seed, mag=mag, picked=pick, val_acc_plain=sel["RFRKM"]["val_acc"], val_auc_plain=sel["RFRKM"]["val_auc"],
                               val_acc_scaled=sel["RFRKM-scaled"]["val_acc"], val_auc_scaled=sel["RFRKM-scaled"]["val_auc"])]).to_csv(ch_p, mode="a", header=not os.path.exists(ch_p), index=False)
            print(f"  RFRKM-final = {pick} (val rule)", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
