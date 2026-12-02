"""ingest_baselines.py — Merge same-protocol results, run Wilcoxon+Holm, apply B0 decision rules.

Usage:
  python ingest_baselines.py                   # merge & validate
  python ingest_baselines.py --test            # schema/unit test only (TEST_ONLY marker, never writes results/)

B0 decision rules (pre-registered in results/SAMEPROTOCOL_RULES.md):
  'best'/'highest' only if RFRKM-final has highest mean AND Holm-corrected Wilcoxon p<0.05 vs every other model.
  Wording is auto-checked; script exits with error if unsatisfied rule would emit banned word.
"""
import os, sys, argparse
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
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


def schema_check(df, schema, label):
    for col in schema["required"]:
        assert col in df.columns, f"{label}: missing column '{col}'"
    for col, dtype in schema["types"].items():
        if col in df.columns:
            assert pd.to_numeric(df[col], errors="coerce").notna().all(), \
                f"{label}: non-numeric values in '{col}'"
    assert not df[schema["required"]].isnull().any().any(), f"{label}: unexpected NaN"
    print(f"  Schema OK: {label} ({len(df)} rows, columns: {list(df.columns)})")


def holm_wilcoxon(df_acc, rfrkm_col, other_cols):
    """Paired Wilcoxon + Holm. df_acc: rows=runs (seeds/folds), columns=models."""
    pvals, pairs = [], []
    r = df_acc[rfrkm_col].values
    for col in other_cols:
        try:
            _, p = wilcoxon(r, df_acc[col].values, alternative="greater", zero_method="wilcox")
        except Exception:
            p = 1.0
        pvals.append(p); pairs.append(col)
    if pvals:
        reject, padj, _, _ = multipletests(pvals, method="holm")
    else:
        reject, padj = [], []
    return {col: {"p_raw": float(pvals[i]), "p_holm": float(padj[i]), "sig": bool(reject[i])}
            for i, col in enumerate(pairs)}


def apply_b0_rule(rfrkm_mean, all_means, holm_results, model_name="RFRKM-final"):
    """Return (claim_word, all_sig). claim_word: 'best'/'competitive'. Errors if rule violated."""
    is_best = rfrkm_mean >= max(all_means.values())
    all_sig = all(v["sig"] for v in holm_results.values()) if holm_results else False
    if is_best and all_sig:
        claim = "best"
    else:
        claim = "competitive"
    # Safety check: never produce "best" text if rule not satisfied
    if claim == "best" and not (is_best and all_sig):
        raise RuntimeError("B0 RULE VIOLATION: 'best' claimed but rule not satisfied. Check data.")
    return claim, all_sig


def ingest_breakhis(path, test_mode=False):
    df = pd.read_csv(path)
    schema_check(df, SCHEMA_BREAKHIS, "BreakHis same-protocol")
    # Aggregate: mean accuracy per seed per model across magnifications
    agg = df.groupby(["seed", "model"])["accuracy"].mean().unstack()
    rfrkm_col = "RFRKM-final" if "RFRKM-final" in agg.columns else None
    if rfrkm_col is None:
        # Look for closest match
        for c in agg.columns:
            if "rfrkm" in c.lower(): rfrkm_col = c; break
    assert rfrkm_col, "RFRKM-final column not found in same-protocol BreakHis results"
    other_cols = [c for c in agg.columns if c != rfrkm_col]
    holm_res   = holm_wilcoxon(agg, rfrkm_col, other_cols)
    all_means  = {c: float(agg[c].mean()) for c in agg.columns}
    claim, all_sig = apply_b0_rule(all_means[rfrkm_col], all_means, holm_res)
    report = dict(dataset="BreakHis_patient_wise", rfrkm_mean=round(all_means[rfrkm_col],4),
                  claim=claim, all_holm_sig=all_sig, model_means=all_means,
                  holm_results=holm_res)
    if not test_mode:
        out = os.path.join(ROOT, "results", "sameprotocol_breakhis_summary.json")
        import json
        with open(out, "w") as f: json.dump(report, f, indent=2)
        print(f"  Saved: {out}")
    print(f"  BreakHis same-protocol: RFRKM-final mean={all_means[rfrkm_col]:.2f}% → claim='{claim}'")
    return report


def ingest_lung(path, test_mode=False):
    df = pd.read_csv(path)
    schema_check(df, SCHEMA_LUNG, "Lung same-protocol")
    agg = df.groupby(["seed", "model"])["accuracy"].mean().unstack()
    rfrkm_col = "RFRKM-final" if "RFRKM-final" in agg.columns else None
    if rfrkm_col is None:
        for c in agg.columns:
            if "rfrkm" in c.lower(): rfrkm_col = c; break
    if rfrkm_col is None:
        print("  NOTE: RFRKM-final not in lung same-protocol results (only teacher/student). Skipping B0 check.")
        return None
    other_cols = [c for c in agg.columns if c != rfrkm_col]
    holm_res   = holm_wilcoxon(agg, rfrkm_col, other_cols)
    all_means  = {c: float(agg[c].mean()) for c in agg.columns}
    claim, all_sig = apply_b0_rule(all_means[rfrkm_col], all_means, holm_res)
    report = dict(dataset="Lung", rfrkm_mean=round(all_means[rfrkm_col],4),
                  claim=claim, all_holm_sig=all_sig, model_means=all_means, holm_results=holm_res)
    if not test_mode:
        out = os.path.join(ROOT, "results", "sameprotocol_lung_summary.json")
        import json
        with open(out, "w") as f: json.dump(report, f, indent=2)
        print(f"  Saved: {out}")
    print(f"  Lung same-protocol: RFRKM-final mean={all_means[rfrkm_col]:.2f}% → claim='{claim}'")
    return report


def schema_unit_test():
    """TEST_ONLY: validate schema checks without writing any results/ files."""
    print("[TEST_ONLY] Running schema unit tests (no results/ writes)")
    # Minimal valid BreakHis dataframe
    bh_ok = pd.DataFrame([
        dict(seed=0, mag="40X", model="RFRKM-final", accuracy=89.0, f1=0.88, mcc=0.76,
             auc=0.95, specificity=0.90, n_test=200),
        dict(seed=1, mag="40X", model="RFRKM-final", accuracy=90.0, f1=0.89, mcc=0.78,
             auc=0.96, specificity=0.91, n_test=200),
        dict(seed=0, mag="40X", model="SVM-RBF", accuracy=88.0, f1=0.87, mcc=0.74,
             auc=0.94, specificity=0.89, n_test=200),
        dict(seed=1, mag="40X", model="SVM-RBF", accuracy=89.5, f1=0.88, mcc=0.77,
             auc=0.95, specificity=0.90, n_test=200),
    ])
    schema_check(bh_ok, SCHEMA_BREAKHIS, "TEST BreakHis")
    # Missing column → should raise
    bh_bad = bh_ok.drop(columns=["auc"])
    try:
        schema_check(bh_bad, SCHEMA_BREAKHIS, "TEST BreakHis bad")
        raise AssertionError("Should have raised on missing column")
    except AssertionError as e:
        if "missing column" in str(e): print("  Missing-column check: OK")
        else: raise
    # Minimal valid Lung dataframe
    lung_ok = pd.DataFrame([
        dict(seed=42, model="Teacher_EfficientNet-B0", accuracy=99.5, f1=0.995, mcc=0.990,
             auc=0.999, specificity=0.995, n_test=5239),
    ])
    schema_check(lung_ok, SCHEMA_LUNG, "TEST Lung")
    print("[TEST_ONLY] All schema unit tests passed. TEST_ONLY marker — no results/ writes made.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--breakhis", default=os.path.join(ROOT, "results", "breakhis_resq.csv"))
    ap.add_argument("--lung",     default=os.path.join(ROOT, "results", "lung_distill.csv"))
    ap.add_argument("--test",     action="store_true", help="Schema/unit test only. TEST_ONLY marker.")
    args = ap.parse_args()

    if args.test:
        schema_unit_test(); return

    missing = [p for p in [args.breakhis, args.lung] if not os.path.exists(p)]
    if missing:
        print(f"Results not yet available: {missing}")
        print("Run run_resq.py and run_distill.py on Kaggle first, then copy the CSVs here.")
        sys.exit(1)

    print("=== Ingesting same-protocol baseline results ===")
    ingest_breakhis(args.breakhis)
    ingest_lung(args.lung)
    print("\nDone. See results/sameprotocol_*_summary.json for claim language.")
    print("Next: add same-protocol section to paper and re-run audit.")


if __name__ == "__main__":
    main()
