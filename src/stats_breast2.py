"""stats_breast2.py - same-split RFRKM vs ResQ (BreakHis patient-wise, BI 5-fold) with the rules of results/SAMEPROTOCOL_RULES.md.

Differences to kaggle_package/ingest_baselines.py (which is NOT used here): predictions are PAIRED by (seed, mag, filepath) and only RFRKM-final of ONE variant
is compared (the old script paired by array position and pooled RFRKM over backbones).
Steps
  --choose_aug   : choose the augmentation of variant Vab from VALIDATION accuracy of Va vs Vac (writes results/breast2_vab_aug_choice.json)
  (default)      : variant table, headline variant (highest mean VALIDATION accuracy of RFRKM-final), paired tests vs ResQ models and vs same-feature baselines.
Tests (pooled over all runs of the dataset): paired bootstrap of accuracy difference, 10,000 resamples, 95% CI; exact McNemar; Holm across comparators.
  Condition ii uses Holm on the one-sided bootstrap p-values with threshold 0.025 (= 95% two-sided CI strictly above zero, Holm-corrected).
Usage: python src/stats_breast2.py --dataset breakhis --kaggle_dir results/breast2_kaggle [--n_boot 10000]"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from scipy.stats import binom
from statsmodels.stats.multitest import multipletests

EXPECTED = {"breakhis": 20, "bi": 5}
RESQ = ["ClassicalResNet50", "ResQ-50"]
BASELINES = ["KNN", "LogReg", "RVFL", "RandomForest", "Ridge", "SVM-RBF", "SVM-linear"]
VARIANTS = ["V0-R50", "V0-E0", "V0-D121", "Va-R50", "Va-D121", "Vac-R50", "Vac-D121", "Vb"]
OLD_BB = {"R50": "resnet50", "E0": "efficientnet_b0", "D121": "densenet121"}


def tag_list(dataset):
    t = list(VARIANTS)
    for aug in ("base", "strong"): t.append(f"Vab_{aug}")
    return t


def load_new(dataset, tag):
    p = f"{ROOT}/results/breast2_{dataset}_{tag}.csv"
    if not os.path.exists(p): return None
    d = pd.read_csv(p); d["variant"] = tag; return d


def npz_new(dataset, tag, seed, mag, model):
    z = np.load(f"{ROOT}/results/scores_breast2/{dataset}_{tag}_{seed}_{mag}_{model}.npz", allow_pickle=False)
    return pd.DataFrame(dict(seed=seed, mag=mag, filepath=z["filepath"], y_true=z["y"], y_pred=z["pred"]))


def load_v0_breakhis(tag):
    """Existing frozen patient-wise runs (reused, not recomputed): results/BreakHis_patient_{bb}.csv + choice + scores npz."""
    bb = OLD_BB[tag.split("-")[1]]; res = pd.read_csv(f"{ROOT}/results/BreakHis_patient_{bb}.csv"); ch = pd.read_csv(f"{ROOT}/results/BreakHis_rfrkm_choice.csv")
    ch = ch[(ch.protocol == "patient") & (ch.backbone == bb)]; rows = []
    for c in ch.itertuples():
        r = res[(res.run == c.run) & (res.model == c.picked)].iloc[0].to_dict(); r["model"] = "RFRKM-final"; rows.append(r)
    for r in res.itertuples():
        if r.model not in ("RFRKM", "RFRKM-scaled"): rows.append(r._asdict())
    d = pd.DataFrame(rows); d["variant"] = tag; d["seed"] = d["seed"].astype(int); return d, bb


def npz_v0_breakhis(bb, seed, mag, model, picked_map, idx):
    m = picked_map[(seed, mag)] if model == "RFRKM-final" else model
    z = np.load(f"{ROOT}/results/scores/BreakHis_patient_{bb}_{mag}_split{seed}_{m}.npz", allow_pickle=True)
    return pd.DataFrame(dict(seed=seed, mag=mag, filepath=idx.loc[z["rows"], "path"].values, y_true=z["y"], y_pred=z["pred"]))


def holm_p(p):
    return multipletests(p, method="holm")[1] if len(p) else np.array([])


def bootstrap(diff, n_boot, seed=42):
    rng = np.random.default_rng(seed); n = len(diff); out = np.empty(n_boot); B = 250
    for i in range(0, n_boot, B):
        k = min(B, n_boot - i); out[i:i + k] = diff[rng.integers(0, n, size=(k, n))].mean(1)
    return out


def mcnemar_exact(b, c):
    return 1.0 if b + c == 0 else float(min(1.0, 2.0 * binom.cdf(min(b, c), b + c, 0.5)))


def pair(a, b):
    m = a.merge(b, on=["seed", "mag", "filepath"], suffixes=("_a", "_b"))
    assert (m.y_true_a == m.y_true_b).all(), "label mismatch between paired predictions"
    return m


def test_vs(rf, comps, n_boot):
    """rf: DataFrame of headline predictions; comps: {name: DataFrame}. Returns list of dict + Holm-adjusted fields."""
    out = []
    for name, cd in comps.items():
        m = pair(rf, cd); n_exp = len(rf)
        assert len(m) == n_exp, f"{name}: only {len(m)} of {n_exp} test instances paired (missing predictions)"
        ca, cb = (m.y_pred_a == m.y_true_a).values, (m.y_pred_b == m.y_true_a).values
        bs = bootstrap(ca.astype(float) - cb.astype(float), n_boot)
        b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
        out.append(dict(comparator=name, n=len(m), acc_rfrkm=100 * ca.mean(), acc_comp=100 * cb.mean(), diff_pts=100 * (ca.mean() - cb.mean()),
                        ci_lo=100 * np.percentile(bs, 2.5), ci_hi=100 * np.percentile(bs, 97.5), p_boot_one_sided=float((bs <= 0).mean()),
                        mcnemar_b=b, mcnemar_c=c, p_mcnemar=mcnemar_exact(b, c)))
    if out:
        pb = holm_p([o["p_boot_one_sided"] for o in out]); pm = holm_p([o["p_mcnemar"] for o in out])
        for o, x, y in zip(out, pb, pm): o["p_boot_holm"], o["p_mcnemar_holm"] = float(x), float(y)
    return out


def rule1(rows, rf_mean, comp_means):
    """SAMEPROTOCOL_RULES Rule 1 on a list of test rows (one per comparator)."""
    c1 = all(rf_mean > m for m in comp_means.values())
    c2 = all(o["p_boot_holm"] < 0.025 and o["ci_lo"] > 0 for o in rows) if rows else False
    c3 = all(o["p_mcnemar_holm"] < 0.05 and o["diff_pts"] > 0 for o in rows) if rows else False
    return dict(cond1_highest_mean=bool(c1), cond2_bootstrap=bool(c2), cond3_mcnemar=bool(c3), BEST_ALLOWED=bool(c1 and c2 and c3))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=["breakhis", "bi"]); ap.add_argument("--kaggle_dir", default=f"{ROOT}/results/breast2_kaggle")
    ap.add_argument("--n_boot", type=int, default=10000); ap.add_argument("--choose_aug", action="store_true"); a = ap.parse_args()
    ds = a.dataset
    if a.choose_aug:
        v = {}
        for kind in ("Va", "Vac"):
            vals = [load_new(ds, f"{kind}-{b}") for b in ("R50", "D121")]
            assert all(x is not None for x in vals), f"missing {kind} results"
            v[kind] = float(np.mean([x[x.model == "RFRKM-final"].val_acc.mean() for x in vals]))
        pick = "strong" if v["Vac"] > v["Va"] else "base"      # tie -> base (simpler)
        json.dump(dict(dataset=ds, mean_val_acc_RFRKM_final=v, aug=pick), open(f"{ROOT}/results/breast2_{ds}_vab_aug_choice.json", "w"), indent=1); print(v, "->", pick); return
    idx = pd.read_csv(f"{ROOT}/results/breakhis_index.csv") if ds == "breakhis" else None
    n_exp = EXPECTED[ds]; tabs, tags_ok = [], []
    for tag in tag_list(ds):
        if tag.startswith("V0") and ds == "breakhis": d, bb = load_v0_breakhis(tag)
        else: d = load_new(ds, tag); bb = None
        if d is None: print("missing", tag); continue
        rf = d[d.model == "RFRKM-final"]
        if len(rf) < n_exp: print(f"incomplete {tag}: {len(rf)}/{n_exp} RFRKM-final runs -> excluded"); continue
        tabs.append(d); tags_ok.append(tag)
    allr = pd.concat(tabs, ignore_index=True)
    vt = (allr.groupby(["variant", "model"]).agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"), val_acc_mean=("val_acc", "mean"), n_runs=("accuracy", "size")).reset_index())
    vt.to_csv(f"{ROOT}/results/breast2_{ds}_variant_table.csv", index=False)
    sel = vt[vt.model == "RFRKM-final"].sort_values("val_acc_mean", ascending=False); print(sel.to_string())
    head = sel.iloc[0].variant; print("HEADLINE variant (highest mean val acc of RFRKM-final):", head)

    def preds(tag, model):
        d = allr[(allr.variant == tag) & (allr.model == model)]
        if tag.startswith("V0") and ds == "breakhis":
            _, bb = load_v0_breakhis(tag); ch = pd.read_csv(f"{ROOT}/results/BreakHis_rfrkm_choice.csv"); ch = ch[(ch.protocol == "patient") & (ch.backbone == bb)]
            pm = {(int(c.run.split("split")[1]), c.mag): c.picked for c in ch.itertuples()}
            return pd.concat([npz_v0_breakhis(bb, int(r.seed), r.mag, model, pm, idx) for r in d.itertuples()], ignore_index=True)
        return pd.concat([npz_new(ds, tag, int(r.seed), r.mag, model) for r in d.itertuples()], ignore_index=True)

    rf = preds(head, "RFRKM-final"); comps, means = {}, {}
    for name in RESQ:
        pth = f"{a.kaggle_dir}/breast2_{ds}_{name}_preds.csv"; rp = f"{a.kaggle_dir}/breast2_{ds}_{name}.csv"
        if not os.path.exists(pth): print("ResQ results missing:", name); continue
        p = pd.read_csv(pth).drop_duplicates(["seed", "mag", "filepath"]).rename(columns={"y_true": "y_true", "y_pred": "y_pred"})
        comps[name] = p[["seed", "mag", "filepath", "y_true", "y_pred"]]; r = pd.read_csv(rp); assert len(r) == n_exp, f"{name}: {len(r)} runs, expected {n_exp}"
        means[name] = float(r.accuracy.mean()); allr = pd.concat([allr, r.assign(variant="ResQ", acc=r.accuracy)], ignore_index=True)
    rf_mean = float(allr[(allr.variant == head) & (allr.model == "RFRKM-final")].accuracy.mean())
    resq_rows = test_vs(rf, comps, a.n_boot)
    base_comps, base_means = {}, {}
    for b in BASELINES:
        d = allr[(allr.variant == head) & (allr.model == b)]
        if len(d) == n_exp: base_comps[b] = preds(head, b); base_means[b] = float(d.accuracy.mean())
        else: print(f"baseline {b} not run for headline variant ({len(d)}/{n_exp})")
    base_rows = test_vs(rf, base_comps, a.n_boot)
    out = dict(dataset=ds, headline_variant=head, rfrkm_final_mean_acc=rf_mean, resq_means=means, baseline_means=base_means,
               vs_resq=resq_rows, vs_baselines=base_rows,
               rule1_vs_resq=rule1(resq_rows, rf_mean, means) if len(means) == len(RESQ) else dict(BEST_ALLOWED=False, note="ResQ results incomplete"),
               rule1_vs_resq_and_baselines=rule1(resq_rows + base_rows, rf_mean, {**means, **base_means}) if len(means) == len(RESQ) and len(base_means) == len(BASELINES) else dict(BEST_ALLOWED=False, note="not all comparators available"))
    json.dump(out, open(f"{ROOT}/results/breast2_{ds}_stats.json", "w"), indent=1, default=float)
    pd.DataFrame(resq_rows + [dict(o, comparator="[same-feature] " + o["comparator"]) for o in base_rows]).to_csv(f"{ROOT}/results/breast2_{ds}_stats.csv", index=False)
    print(json.dumps({k: out[k] for k in ("headline_variant", "rfrkm_final_mean_acc", "resq_means", "rule1_vs_resq", "rule1_vs_resq_and_baselines")}, indent=1, default=float))
    for o in resq_rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()})


if __name__ == "__main__":
    main()
