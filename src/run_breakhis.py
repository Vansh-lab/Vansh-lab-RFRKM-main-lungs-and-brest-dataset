"""BreakHis experiments (resumable): 9 models x 60 configs, tuning on the given VALIDATION split, one test evaluation per run.
Runs are named  {mag}_split{s}  (frozen: split seed s = model seed s, s = 0..4)  or  {mag}_split0_seed{s}  (fine-tuned: the CNN was fine-tuned on the split-0 patient split only; seeds vary only
the model/tuning randomness).  Protocols: patient (patient-wise 3:1:1, zero patient overlap asserted) and image (random image-level 3:1:1, patients overlap) - always stored in separate files.
Outputs: results/BreakHis_{protocol}_{backbone}.csv (backbone 'ft-resnet50' for fine-tuned), results/tuning_BreakHis_{protocol}_{backbone}.csv, results/scores/BreakHis_*.npz.
Usage: python src/run_breakhis.py --setting frozen --protocol patient --backbones resnet50 ... [--mags 40X ...] [--seeds 0 1 2 3 4]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "1"
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", ""); sys.path.insert(0, HERE)
import argparse, json, time
import numpy as np, pandas as pd
from baselines import MODELS
from tuning import tune, final_eval
from breakhis_data import load_index, split_rows, MAGS

ap = argparse.ArgumentParser()
ap.add_argument("--setting", choices=["frozen", "ft"], default="frozen"); ap.add_argument("--protocol", choices=["patient", "image"], default="patient")
ap.add_argument("--backbones", nargs="+", default=["resnet50", "efficientnet_b0", "densenet121"]); ap.add_argument("--mags", nargs="+", default=MAGS)
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4]); ap.add_argument("--models", nargs="+", default=MODELS); ap.add_argument("--jobs", type=int, default=14)
a = ap.parse_args()
df = load_index(); os.makedirs(f"{ROOT}/results/scores", exist_ok=True)


def feats(bb, mag):
    if a.setting == "frozen": return np.load(f"{ROOT}/features/BreakHis_{bb}_all.npy").astype(np.float64), 0
    X = np.load(f"{ROOT}/features/BreakHis_ft-{bb}_{mag}.npy").astype(np.float64); return X, int(df[df.mag == mag].row.min())


for bb in a.backbones:
    name_bb = bb if a.setting == "frozen" else "ft-" + bb
    res_p = f"{ROOT}/results/BreakHis_{a.protocol}_{name_bb}.csv"; tun_p = f"{ROOT}/results/tuning_BreakHis_{a.protocol}_{name_bb}.csv"
    done = set(map(tuple, pd.read_csv(res_p)[["run", "model"]].values)) if os.path.exists(res_p) else set()
    for mag in a.mags:
        X, off = feats(bb, mag)
        for s in a.seeds:
            split_seed = s if a.setting == "frozen" else 0
            if a.setting == "ft" and a.protocol != "patient": raise SystemExit("fine-tuned BreakHis runs exist only for the patient-wise split")
            run = f"{mag}_split{s}" if a.setting == "frozen" else f"{mag}_split0_seed{s}"
            if all((run, m) in done for m in a.models): continue
            sr = split_rows(df, a.protocol, mag, split_seed)
            g = lambda k: X[sr[k] - off]
            Xtr, Xva, Xte = g("train"), g("val"), g("test"); ytr, yva, yte = (df.label.values[sr[k]] for k in ("train", "val", "test"))
            if a.protocol == "patient":
                pt = {k: set(df.patient_id.values[sr[k]]) for k in sr}; assert not (pt["train"] & pt["val"]) and not (pt["train"] & pt["test"]) and not (pt["val"] & pt["test"])
            info = dict(n_train=len(ytr), n_val=len(yva), n_test=len(yte), patients_test=len(set(df.patient_id.values[sr["test"]])), patients_overlap_train_test=len(set(df.patient_id.values[sr["train"]]) & set(df.patient_id.values[sr["test"]])))
            for name in a.models:
                if (run, name) in done: continue
                t0 = time.time(); best, tdf = tune(name, Xtr, ytr, s, protocol="val", Xval=Xva, yval=yva, n_jobs=a.jobs, run=run); sel = tdf[tdf.selected].iloc[0]
                m = final_eval(name, best, Xtr, ytr, Xte, yte, s, return_scores=True); sc = m.pop("_score"); pr = m.pop("_pred")
                m.update(protocol=a.protocol, backbone=name_bb, mag=mag, run=run, seed=s, split_seed=split_seed, model=name, best_params=json.dumps(best), val_acc=float(sel.val_acc), val_auc=float(sel.val_auc),
                         tune_seconds=round(time.time() - t0, 1), n_configs=len(tdf), **info)
                np.savez_compressed(f"{ROOT}/results/scores/BreakHis_{a.protocol}_{name_bb}_{run}_{name}.npz", y=yte, score=sc, pred=pr, rows=sr["test"])
                tdf.to_csv(tun_p, mode="a", header=not os.path.exists(tun_p), index=False)
                pd.DataFrame([m]).to_csv(res_p, mode="a", header=not os.path.exists(res_p), index=False)
                print(f"{a.protocol} {name_bb} {run} {name:13s} val={sel.val_acc:.3f} test_acc={m['accuracy']:.2f} auc={m['roc_auc']:.3f} ({m['tune_seconds']}s)", flush=True)
print("ALL DONE", flush=True)
