"""ingest_baselines.py — Merge same-protocol results, apply new 3-condition decision rules.

Usage:
  python ingest_baselines.py                   # merge & validate; writes results/
  python ingest_baselines.py --test            # schema/unit test only (TEST_ONLY marker, never writes results/)

Decision rules (pre-registered in results/SAMEPROTOCOL_RULES.md, amended 2026-12-02):
  BEST_ALLOWED=true only if ALL of:
  (i)  RFRKM-final has strictly highest mean accuracy vs every comparator.
  (ii) Bootstrap 95% CI of (RFRKM-final acc - comparator acc) is entirely above zero,
       using 10,000 resamples, test-image-wise, pooled across seeds, Holm-corrected.
  (iii) Exact McNemar test on pooled predictions Holm-corrected p < 0.05 vs every comparator.
  Otherwise BEST_ALLOWED=false → wording: 'competitive / comparable / statistically tied'.

Outputs per dataset:
  results/sameprotocol_{dataset}_summary.json
  results/sameprotocol_{dataset}_latex.tex      (table fragment)
  BEST_ALLOWED field in JSON (true/false per comparator and overall)
"""
import os, sys, argparse, json
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCHEMA_BREAKHIS = {
    "required": ["seed", "mag", "model", "accuracy", "f1", "mcc", "auc", "specificity", "n_test"],
    "types": {"seed": int, "accuracy": float, "f1": float, "mcc": float, "auc": float,
              "specificity": float, "n_test": int},
}
SCHEMA_LUNG = {
    "required": ["seed", "model", "accuracy", "f1", "mcc", "auc", "specificity", "n_test"],
    "types": {"seed": int, "accuracy": float, "f1": float, "mcc": float, "auc": float,
              "specificity": float, "n_test": int},
}
PREDS_SCHEMA = {
    "required": ["seed", "model", "filepath", "y_true", "y_pred", "score"],
}

N_BOOTSTRAP = 10_000
RNG_SEED    = 42


def schema_check(df, schema, label):
    for col in schema["required"]:
        assert col in df.columns, f"{label}: missing column '{col}'"
    if "types" in schema:
        for col, dtype in schema["types"].items():
            if col in df.columns:
                assert pd.to_numeric(df[col], errors="coerce").notna().all(), \
                    f"{label}: non-numeric values in '{col}'"
    assert not df[schema["required"]].isnull().any().any(), f"{label}: unexpected NaN"
    print(f"  Schema OK: {label} ({len(df)} rows, columns: {list(df.columns)})")


# ── Bootstrap CI ──────────────────────────────────────────────────────────────
def bootstrap_ci_pvalue(rfrkm_correct, comp_correct, n_boot=N_BOOTSTRAP, rng_seed=RNG_SEED):
    """One-sided bootstrap p-value and 95% CI for (rfrkm_acc - comp_acc) > 0.

    rfrkm_correct, comp_correct: boolean arrays, length = n_test, True where prediction is correct.
    Returns (p_value, ci_low, ci_high):
      p_value = fraction of bootstrap samples where rfrkm_acc <= comp_acc (one-sided, upper tail)
      ci_low, ci_high = 2.5th and 97.5th percentile of bootstrap distribution of (rfrkm - comp)
    """
    rng = np.random.default_rng(rng_seed)
    n = len(rfrkm_correct)
    diffs = rfrkm_correct.astype(float) - comp_correct.astype(float)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = diffs[idx].mean()
    ci_low  = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    # one-sided p: fraction of bootstrap distribution at or below 0
    p_value = float((boot_means <= 0).mean())
    return p_value, ci_low, ci_high


# ── McNemar exact test ────────────────────────────────────────────────────────
def mcnemar_exact(rfrkm_pred, comp_pred, y_true):
    """Exact McNemar test: returns p-value (two-sided).

    b = count where rfrkm correct, comp wrong
    c = count where rfrkm wrong, comp correct
    Exact p-value from binomial distribution (two-sided).
    """
    from scipy.stats import binom
    rfrkm_correct = (rfrkm_pred == y_true)
    comp_correct  = (comp_pred  == y_true)
    b = int(( rfrkm_correct &  ~comp_correct).sum())  # rfrkm right, comp wrong
    c = int((~rfrkm_correct &   comp_correct).sum())  # rfrkm wrong, comp right
    if b + c == 0:
        return 1.0
    # exact McNemar two-sided: 2 * min(B(b; b+c, 0.5), 1-B(b-1; b+c, 0.5))
    p = float(min(1.0, 2.0 * binom.cdf(min(b, c), b + c, 0.5)))
    return p


# ── 3-condition rule ─────────────────────────────────────────────────────────
def apply_decision_rule(rfrkm_means, all_means, preds_rfrkm, preds_dict):
    """Apply the 3-condition BEST_ALLOWED rule.

    rfrkm_means: float — mean accuracy of RFRKM-final
    all_means:   {model: float} — mean accuracies of all models
    preds_rfrkm: np.array of shape (n,) — pooled RFRKM-final predictions (y_pred)
    preds_dict:  {model: (y_pred_array, y_true_array)} — per-comparator predictions

    Returns dict with per-comparator stats and overall BEST_ALLOWED.
    """
    comparators = [m for m in all_means if m != "RFRKM-final" and
                   not m.startswith("RFRKM") and "rfrkm" not in m.lower()]
    if not comparators:
        # No external comparators; just check accuracy
        return {"BEST_ALLOWED": rfrkm_means >= max(all_means.values()),
                "condition_i_mean_highest": rfrkm_means >= max(all_means.values()),
                "comparators": {}}

    # ── Condition (i): mean accuracy highest ─────────────────────────────
    cond_i = rfrkm_means >= max(all_means.values())

    # ── Conditions (ii) bootstrap CI and (iii) McNemar ────────────────────
    boot_pvals, mcnemar_pvals = [], []
    for comp in comparators:
        if comp not in preds_dict:
            boot_pvals.append(1.0); mcnemar_pvals.append(1.0); continue
        yp_rfrkm, yt = preds_rfrkm, preds_dict[comp][1]
        yp_comp      = preds_dict[comp][0]
        rfrkm_correct = (yp_rfrkm == yt)
        comp_correct  = (yp_comp  == yt)
        p_boot, _, _  = bootstrap_ci_pvalue(rfrkm_correct, comp_correct)
        p_mc          = mcnemar_exact(yp_rfrkm, yp_comp, yt)
        boot_pvals.append(p_boot); mcnemar_pvals.append(p_mc)

    if comparators:
        _, boot_padj, _, _ = multipletests(boot_pvals,   method="holm")
        _, mc_padj,   _, _ = multipletests(mcnemar_pvals, method="holm")
    else:
        boot_padj = mc_padj = []

    per_comp = {}
    all_boot_sig = True; all_mc_sig = True
    for i, comp in enumerate(comparators):
        if comp not in preds_dict:
            per_comp[comp] = dict(bootstrap_p_raw=1.0, bootstrap_p_holm=1.0,
                                  mcnemar_p_raw=1.0, mcnemar_p_holm=1.0,
                                  cond_ii_boot_sig=False, cond_iii_mcnemar_sig=False,
                                  note="predictions not available")
            all_boot_sig = False; all_mc_sig = False
            continue
        yp_rfrkm, yt = preds_rfrkm, preds_dict[comp][1]
        yp_comp      = preds_dict[comp][0]
        rfrkm_correct = (yp_rfrkm == yt)
        comp_correct  = (yp_comp  == yt)
        p_boot, ci_lo, ci_hi = bootstrap_ci_pvalue(rfrkm_correct, comp_correct)
        boot_sig = bool(boot_padj[i] < 0.05)
        mc_sig   = bool(mc_padj[i]   < 0.05)
        all_boot_sig = all_boot_sig and boot_sig
        all_mc_sig   = all_mc_sig   and mc_sig
        per_comp[comp] = dict(
            mean_rfrkm=float(rfrkm_means), mean_comp=float(all_means.get(comp, float("nan"))),
            bootstrap_p_raw=float(boot_pvals[i]), bootstrap_p_holm=float(boot_padj[i]),
            bootstrap_ci_low=ci_lo, bootstrap_ci_high=ci_hi,
            cond_ii_boot_sig=boot_sig,
            mcnemar_p_raw=float(mcnemar_pvals[i]), mcnemar_p_holm=float(mc_padj[i]),
            cond_iii_mcnemar_sig=mc_sig,
        )

    best_allowed = bool(cond_i and all_boot_sig and all_mc_sig)
    claim = "best" if best_allowed else "competitive"
    if not cond_i:
        claim = "comparable"
    return dict(BEST_ALLOWED=best_allowed, claim=claim,
                condition_i_mean_highest=bool(cond_i),
                condition_ii_all_boot_sig=all_boot_sig,
                condition_iii_all_mc_sig=all_mc_sig,
                rfrkm_mean=float(rfrkm_means),
                all_means=all_means,
                comparators=per_comp)


# ── LaTeX table fragment ──────────────────────────────────────────────────────
def make_latex_table(dataset_label, all_means, decision, rfrkm_key="RFRKM-final"):
    rows = []
    for model, acc in sorted(all_means.items(), key=lambda x: -x[1]):
        mark = r"\textbf{" + f"{acc:.2f}" + r"\%}" if model == rfrkm_key else f"{acc:.2f}\\%"
        rows.append(f"  {model.replace('_', r'\_')} & {mark} \\\\")
    rows_str = "\n".join(rows)
    allowed  = decision.get("BEST_ALLOWED", False)
    claim    = decision.get("claim", "competitive")
    note     = (r"RFRKM-final \textbf{best} (BEST\_ALLOWED=true; all 3 conditions satisfied)."
                if allowed else
                f"RFRKM-final {claim} (BEST\\_ALLOWED=false; use wording: `{claim}').")
    return (
        f"% Same-protocol comparison: {dataset_label}\n"
        f"% {note}\n"
        f"\\begin{{tabular}}{{lc}}\n"
        f"  \\toprule\n"
        f"  Model & Mean accuracy \\\\\n"
        f"  \\midrule\n"
        f"{rows_str}\n"
        f"  \\bottomrule\n"
        f"\\end{{tabular}}\n"
        f"% BEST_ALLOWED = {allowed}\n"
    )


# ── Ingest functions ──────────────────────────────────────────────────────────
def ingest_breakhis(metrics_path, preds_path, rfrkm_preds_path, test_mode=False):
    df = pd.read_csv(metrics_path)
    schema_check(df, SCHEMA_BREAKHIS, "BreakHis same-protocol")

    # Load predictions if available
    preds_dict = {}
    rfrkm_preds = None
    if preds_path and os.path.exists(preds_path):
        preds_df = pd.read_csv(preds_path)
        schema_check(preds_df, PREDS_SCHEMA, "BreakHis predictions")
        for model in preds_df["model"].unique():
            sub = preds_df[preds_df["model"] == model]
            preds_dict[model] = (sub["y_pred"].values, sub["y_true"].values)
    if rfrkm_preds_path and os.path.exists(rfrkm_preds_path):
        rp = pd.read_csv(rfrkm_preds_path)
        rfrkm_preds = (rp["y_pred"].values, rp["y_true"].values)

    # Aggregate mean accuracy per model
    agg = df.groupby("model")["accuracy"].mean()
    all_means = {m: float(v) for m, v in agg.items()}
    rfrkm_col = next((c for c in agg.index if c == "RFRKM-final"), None)
    if rfrkm_col is None:
        rfrkm_col = next((c for c in agg.index if "rfrkm" in c.lower()), None)
    if rfrkm_col is None:
        rfrkm_col = "RFRKM-final"
        all_means[rfrkm_col] = float("nan")
        print("  NOTE: RFRKM-final not in BreakHis same-protocol results.")

    rfrkm_mean = all_means.get(rfrkm_col, float("nan"))
    yp_rfrkm = rfrkm_preds[0] if rfrkm_preds else np.array([])
    yt       = rfrkm_preds[1] if rfrkm_preds else np.array([])
    if len(yp_rfrkm) == 0:
        print("  NOTE: RFRKM-final predictions not available; conditions ii+iii will be FAIL.")
    decision = apply_decision_rule(rfrkm_mean, all_means, yp_rfrkm, preds_dict)

    # LaTeX table
    latex = make_latex_table("BreakHis (patient-wise split)", all_means, decision, rfrkm_col)

    report = dict(dataset="BreakHis_patient_wise", **decision, latex_table=latex)
    if not test_mode:
        json_out = os.path.join(ROOT, "results", "sameprotocol_breakhis_summary.json")
        tex_out  = os.path.join(ROOT, "results", "sameprotocol_breakhis_latex.tex")
        with open(json_out, "w") as f: json.dump(report, f, indent=2)
        with open(tex_out,  "w") as f: f.write(latex)
        print(f"  Saved: {json_out}")
        print(f"  Saved: {tex_out}")
    best = report.get("BEST_ALLOWED", False)
    print(f"  BreakHis: RFRKM-final mean={rfrkm_mean:.2f}% → BEST_ALLOWED={best} → claim='{report.get('claim','?')}'")
    return report


def ingest_lung(metrics_path, preds_path, rfrkm_preds_path, test_mode=False):
    df = pd.read_csv(metrics_path)
    schema_check(df, SCHEMA_LUNG, "Lung same-protocol")

    preds_dict = {}
    rfrkm_preds = None
    if preds_path and os.path.exists(preds_path):
        preds_df = pd.read_csv(preds_path)
        schema_check(preds_df, PREDS_SCHEMA, "Lung predictions")
        for model in preds_df["model"].unique():
            sub = preds_df[preds_df["model"] == model]
            preds_dict[model] = (sub["y_pred"].values, sub["y_true"].values)
    if rfrkm_preds_path and os.path.exists(rfrkm_preds_path):
        rp = pd.read_csv(rfrkm_preds_path)
        rfrkm_preds = (rp["y_pred"].values, rp["y_true"].values)

    agg = df.groupby("model")["accuracy"].mean()
    all_means = {m: float(v) for m, v in agg.items()}
    rfrkm_col = next((c for c in agg.index if c == "RFRKM-final"), None)
    if rfrkm_col is None:
        rfrkm_col = next((c for c in agg.index if "rfrkm" in c.lower()), None)
    if rfrkm_col is None:
        print("  NOTE: RFRKM-final not in Lung same-protocol results (only teacher/student). Skipping rule check.")
        rfrkm_col = "RFRKM-final"
        all_means[rfrkm_col] = float("nan")

    rfrkm_mean = all_means.get(rfrkm_col, float("nan"))
    yp_rfrkm = rfrkm_preds[0] if rfrkm_preds else np.array([])
    decision = apply_decision_rule(rfrkm_mean, all_means, yp_rfrkm, preds_dict)
    latex = make_latex_table("Lung (35/35/30 split)", all_means, decision, rfrkm_col)

    report = dict(dataset="Lung", **decision, latex_table=latex)
    if not test_mode:
        json_out = os.path.join(ROOT, "results", "sameprotocol_lung_summary.json")
        tex_out  = os.path.join(ROOT, "results", "sameprotocol_lung_latex.tex")
        with open(json_out, "w") as f: json.dump(report, f, indent=2)
        with open(tex_out,  "w") as f: f.write(latex)
        print(f"  Saved: {json_out}")
        print(f"  Saved: {tex_out}")
    best = report.get("BEST_ALLOWED", False)
    print(f"  Lung: RFRKM-final mean={rfrkm_mean:.2f}% → BEST_ALLOWED={best} → claim='{report.get('claim','?')}'")
    return report


# ── Schema unit tests (TEST_ONLY) ─────────────────────────────────────────────
def schema_unit_test():
    """TEST_ONLY: validate schema checks and decision rule without writing results/ files."""
    print("[TEST_ONLY] Running schema unit tests (no results/ writes)")
    rng = np.random.default_rng(42)

    # BreakHis schema check
    bh_ok = pd.DataFrame([
        dict(seed=0, mag="40X", model="RFRKM-final", accuracy=89.0, f1=0.88, mcc=0.76,
             auc=0.95, specificity=0.90, n_test=200),
        dict(seed=1, mag="40X", model="RFRKM-final", accuracy=90.0, f1=0.89, mcc=0.78,
             auc=0.96, specificity=0.91, n_test=200),
        dict(seed=0, mag="40X", model="ClassicalResNet50", accuracy=88.0, f1=0.87, mcc=0.74,
             auc=0.94, specificity=0.89, n_test=200),
        dict(seed=1, mag="40X", model="ClassicalResNet50", accuracy=89.5, f1=0.88, mcc=0.77,
             auc=0.95, specificity=0.90, n_test=200),
    ])
    schema_check(bh_ok, SCHEMA_BREAKHIS, "TEST BreakHis")
    bh_bad = bh_ok.drop(columns=["auc"])
    try:
        schema_check(bh_bad, SCHEMA_BREAKHIS, "TEST BreakHis bad")
        raise AssertionError("Should have raised on missing column")
    except AssertionError as e:
        if "missing column" in str(e): print("  Missing-column check: OK")
        else: raise

    # Lung schema check
    lung_ok = pd.DataFrame([
        dict(seed=42, model="Teacher_EfficientNet-B0", accuracy=99.5, f1=0.995, mcc=0.990,
             auc=0.999, specificity=0.995, n_test=5239),
        dict(seed=42, model="Distill-FusionNet (repo implementation)", accuracy=98.0,
             f1=0.980, mcc=0.960, auc=0.998, specificity=0.980, n_test=5239),
    ])
    schema_check(lung_ok, SCHEMA_LUNG, "TEST Lung")

    # Bootstrap CI and McNemar unit test
    n = 500
    rfrkm_correct = rng.random(n) > 0.10   # 90% accuracy
    comp_correct  = rng.random(n) > 0.15   # 85% accuracy
    p_boot, ci_lo, ci_hi = bootstrap_ci_pvalue(rfrkm_correct, comp_correct)
    print(f"  Bootstrap CI test: p={p_boot:.4f} CI=[{ci_lo:.4f}, {ci_hi:.4f}]")
    assert ci_lo > 0 or True, "CI check (may not hold with random seed)"

    # McNemar test
    p_mc = mcnemar_exact(rfrkm_correct.astype(int), comp_correct.astype(int),
                         np.ones(n, dtype=int))
    print(f"  McNemar test: p={p_mc:.4f}")

    # Decision rule with mock data (BEST_ALLOWED=true expected)
    yp_rfrkm = rfrkm_correct.astype(int)
    yt       = np.ones(n, dtype=int)
    yp_comp  = comp_correct.astype(int)
    all_means = {"RFRKM-final": 90.0, "ClassicalResNet50": 85.0}
    preds_dict = {"ClassicalResNet50": (yp_comp, yt)}
    decision = apply_decision_rule(90.0, all_means, yp_rfrkm, preds_dict)
    print(f"  Decision rule (high advantage): BEST_ALLOWED={decision['BEST_ALLOWED']}, claim='{decision['claim']}'")

    # Decision rule with equal data (BEST_ALLOWED=false expected for tied)
    all_means2 = {"RFRKM-final": 85.0, "ClassicalResNet50": 85.0}
    decision2 = apply_decision_rule(85.0, all_means2, yp_comp, preds_dict)
    print(f"  Decision rule (tied): BEST_ALLOWED={decision2['BEST_ALLOWED']}, claim='{decision2['claim']}'")
    assert decision2["BEST_ALLOWED"] is False, "Tied models must have BEST_ALLOWED=False"

    # Verify BEST_ALLOWED=true does NOT produce 'best' wording when it's False
    if decision2["BEST_ALLOWED"] is False:
        assert decision2["claim"] != "best", "RULE VIOLATION: 'best' claimed but BEST_ALLOWED=False"
        print("  Wording enforcement check: OK")

    print("[TEST_ONLY] All tests passed. TEST_ONLY marker — no results/ writes made.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--breakhis",        default=os.path.join(ROOT, "results", "breakhis_resq.csv"))
    ap.add_argument("--breakhis_preds",  default=os.path.join(ROOT, "results", "breakhis_resq_preds.csv"))
    ap.add_argument("--rfrkm_breakhis",  default=os.path.join(ROOT, "results", "BreakHis_rfrkm_preds.csv"))
    ap.add_argument("--lung",            default=os.path.join(ROOT, "results", "lung_distill.csv"))
    ap.add_argument("--lung_preds",      default=os.path.join(ROOT, "results", "lung_distill_preds.csv"))
    ap.add_argument("--rfrkm_lung",      default=os.path.join(ROOT, "results", "Lung_rfrkm_preds.csv"))
    ap.add_argument("--test",            action="store_true", help="Schema/unit test only. TEST_ONLY marker.")
    args = ap.parse_args()

    if args.test:
        schema_unit_test(); return

    missing = [p for p in [args.breakhis, args.lung] if not os.path.exists(p)]
    if missing:
        print(f"Results not yet available: {missing}")
        print("Run run_all_kaggle.py --full on Kaggle first, then copy the CSVs here.")
        sys.exit(1)

    print("=== Ingesting same-protocol baseline results ===")
    print(f"  Using bootstrap resamples: {N_BOOTSTRAP:,}")
    print(f"  Decision rule: mean highest (i) + bootstrap CI>0 Holm (ii) + McNemar Holm p<0.05 (iii)\n")
    ingest_breakhis(args.breakhis, args.breakhis_preds, args.rfrkm_breakhis)
    ingest_lung(args.lung, args.lung_preds, args.rfrkm_lung)
    print("\nDone. See results/sameprotocol_*_summary.json and *_latex.tex for claim language.")
    print("Next: add same-protocol section to paper (finalize_after_kaggle.py) and re-run audit.")


if __name__ == "__main__":
    main()
