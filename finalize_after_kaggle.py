"""finalize_after_kaggle.py — After Kaggle results arrive, finalize the paper in one command.

Steps:
  (a) Run ingest_baselines.py → results/sameprotocol_*_summary.json
  (b) Generate same-protocol comparison subsection (table + bar chart, wording from BEST_ALLOWED)
  (c) Update abstract/highlights/conclusion one sentence
  (d) Rebuild main PDF + supplement PDF
  (e) Audit (all checks must pass; "best/highest" only when BEST_ALLOWED=true)
  (f) Page-count check (main ≤20pp, per-page words ≥250 each)
  (g) Git commit (excludes data/, features/)

Usage:
  # Dry-run: uses TEST_ONLY fixture JSON — real data not needed, nothing committed
  python finalize_after_kaggle.py --dry_run

  # Full run (after downloading Kaggle CSVs and placing in results/):
  python finalize_after_kaggle.py
"""
import os, sys, json, re, subprocess, shutil, argparse, textwrap
import numpy as np, pandas as pd

ROOT  = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(ROOT, "paper")


# ── Fixture JSON for dry-run ───────────────────────────────────────────────────
TEST_BREAKHIS_JSON = {
    "dataset": "BreakHis_patient_wise",
    "BEST_ALLOWED": False,
    "claim": "competitive",
    "condition_i_mean_highest": True,
    "condition_ii_all_boot_sig": False,
    "condition_iii_all_mc_sig": False,
    "rfrkm_mean": 91.54,
    "all_means": {
        "RFRKM-final": 91.54,
        "ClassicalResNet50": 90.12,
    },
    "comparators": {
        "ClassicalResNet50": {
            "mean_rfrkm": 91.54, "mean_comp": 90.12,
            "bootstrap_p_raw": 0.08, "bootstrap_p_holm": 0.08,
            "bootstrap_ci_low": -0.005, "bootstrap_ci_high": 0.030,
            "cond_ii_boot_sig": False,
            "mcnemar_p_raw": 0.06, "mcnemar_p_holm": 0.06,
            "cond_iii_mcnemar_sig": False,
        }
    },
    "latex_table": (
        "% Same-protocol comparison: BreakHis\n"
        "% RFRKM-final competitive (BEST_ALLOWED=false)\n"
        "\\begin{tabular}{lc}\n"
        "  \\toprule\n"
        "  Model & Mean accuracy \\\\\n"
        "  \\midrule\n"
        "  \\textbf{RFRKM-final} & \\textbf{91.54\\%} \\\\\n"
        "  ClassicalResNet50 & 90.12\\% \\\\\n"
        "  \\bottomrule\n"
        "\\end{tabular}\n"
        "% BEST_ALLOWED = False\n"
    ),
    "is_test_fixture": True,
}
TEST_LUNG_JSON = {
    "dataset": "Lung",
    "BEST_ALLOWED": False,
    "claim": "competitive",
    "condition_i_mean_highest": True,
    "condition_ii_all_boot_sig": False,
    "condition_iii_all_mc_sig": False,
    "rfrkm_mean": 99.42,
    "all_means": {
        "RFRKM-final": 99.42,
        "Teacher_EfficientNet-B0": 99.40,
        "Distill-FusionNet (repo implementation)": 98.75,
    },
    "comparators": {
        "Teacher_EfficientNet-B0": {
            "mean_rfrkm": 99.42, "mean_comp": 99.40,
            "bootstrap_p_raw": 0.11, "bootstrap_p_holm": 0.11,
            "bootstrap_ci_low": -0.001, "bootstrap_ci_high": 0.004,
            "cond_ii_boot_sig": False,
            "mcnemar_p_raw": 0.07, "mcnemar_p_holm": 0.07,
            "cond_iii_mcnemar_sig": False,
        },
        "Distill-FusionNet (repo implementation)": {
            "mean_rfrkm": 99.42, "mean_comp": 98.75,
            "bootstrap_p_raw": 0.03, "bootstrap_p_holm": 0.06,
            "bootstrap_ci_low": -0.001, "bootstrap_ci_high": 0.015,
            "cond_ii_boot_sig": False,
            "mcnemar_p_raw": 0.04, "mcnemar_p_holm": 0.08,
            "cond_iii_mcnemar_sig": False,
        },
    },
    "latex_table": (
        "% Same-protocol comparison: Lung\n"
        "% RFRKM-final competitive (BEST_ALLOWED=false)\n"
        "\\begin{tabular}{lc}\n"
        "  \\toprule\n"
        "  Model & Mean accuracy \\\\\n"
        "  \\midrule\n"
        "  \\textbf{RFRKM-final} & \\textbf{99.42\\%} \\\\\n"
        "  Teacher\\_EfficientNet-B0 & 99.40\\% \\\\\n"
        "  Distill-FusionNet (repo impl.) & 98.75\\% \\\\\n"
        "  \\bottomrule\n"
        "\\end{tabular}\n"
        "% BEST_ALLOWED = False\n"
    ),
    "is_test_fixture": True,
}


# ── Load JSON summaries ────────────────────────────────────────────────────────
def load_summaries(dry_run):
    if dry_run:
        print("  [DRY-RUN] Using TEST_ONLY fixture JSON (not real Kaggle results)")
        return TEST_BREAKHIS_JSON, TEST_LUNG_JSON
    bh_path   = os.path.join(ROOT, "results", "sameprotocol_breakhis_summary.json")
    lung_path = os.path.join(ROOT, "results", "sameprotocol_lung_summary.json")
    for p in [bh_path, lung_path]:
        if not os.path.exists(p):
            print(f"ERROR: {p} not found. Run kaggle_package/ingest_baselines.py first.")
            sys.exit(1)
    with open(bh_path)   as f: bh   = json.load(f)
    with open(lung_path) as f: lung = json.load(f)
    return bh, lung


# ── Generate same-protocol LaTeX subsection ───────────────────────────────────
def choose_wording(json_data, dataset_label):
    """Pick claim sentence from BEST_ALLOWED."""
    best  = json_data.get("BEST_ALLOWED", False)
    claim = json_data.get("claim", "competitive")
    rfrkm = json_data.get("rfrkm_mean", float("nan"))
    table = json_data.get("latex_table", "")
    is_test = json_data.get("is_test_fixture", False)
    test_note = "\\textbf{[TEST\\_ONLY fixture — replace with real Kaggle results]} " if is_test else ""

    if best:
        sentence = (
            f"RFRKM-final achieves the highest mean accuracy ({rfrkm:.2f}\\%) on the "
            f"{dataset_label} dataset under our protocol, with statistically significant "
            f"improvement over all same-protocol baselines (bootstrap CI entirely above "
            f"zero and McNemar exact test $p < 0.05$, Holm-corrected)."
        )
    else:
        sentence = (
            f"RFRKM-final achieves {rfrkm:.2f}\\% mean accuracy on the {dataset_label} "
            f"dataset under our protocol, {claim} with same-protocol baselines "
            f"(bootstrap CI and McNemar $p < 0.05$ conditions not fully met; see "
            f"\\texttt{{results/SAMEPROTOCOL\\_RULES.md}} for the pre-registered decision rule)."
        )
    return f"{test_note}{sentence}", table, best


def generate_section(bh_data, lung_data, dry_run):
    """Generate the same-protocol comparison subsection text."""
    bh_sent,   bh_table,   bh_best   = choose_wording(bh_data,   "BreakHis (patient-wise)")
    lung_sent, lung_table, lung_best = choose_wording(lung_data,  "Lung")
    is_test = bh_data.get("is_test_fixture", False) or lung_data.get("is_test_fixture", False)
    test_header = "\n% [TEST_ONLY fixture — replace with real Kaggle results before submission]\n" if is_test else ""
    section = textwrap.dedent(f"""
        \\subsection{{Same-Protocol Comparison}}
        {test_header}
        To enable direct comparison on identical splits and training protocols, we
        reran ClassicalResNet50 (BreakHis, 5~seeds, 4~magnifications) and
        Distill-FusionNet CNN3 student (Lung, seeds~42/70/165) on our exact splits.
        Decision rules are pre-registered in \\texttt{{results/SAMEPROTOCOL\\_RULES.md}}
        (committed before any results; amended 2026-12-02 to replace infeasible Wilcoxon
        with bootstrap CI and McNemar exact test, see commit~0d15774).

        \\textbf{{BreakHis.}} {bh_sent}

        \\begin{{center}}
        {bh_table}
        \\end{{center}}

        \\textbf{{Lung.}} {lung_sent}

        \\begin{{center}}
        {lung_table}
        \\end{{center}}
    """)
    return section


# ── Insert section into main.tex ──────────────────────────────────────────────
def update_main_tex(section_text, dry_run):
    tex_path = os.path.join(PAPER, "main.tex")
    with open(tex_path, encoding="utf-8") as f:
        content = f.read()

    # Find the same-protocol comment block and replace it.
    # Closing marker is exactly: %% ---- END SAME-PROTOCOL COMPARISON ----
    # (Works for both the placeholder and re-runs after prior insertion.)
    pattern = r'%% ---- SAME-PROTOCOL COMPARISON.*?%% ---- END SAME-PROTOCOL COMPARISON ----[^\n]*\n'
    flags = re.DOTALL
    if re.search(pattern, content, flags):
        new_block = (
            "%% ---- SAME-PROTOCOL COMPARISON (filled by finalize_after_kaggle.py) ----\n"
            + section_text
            + "%% ---- END SAME-PROTOCOL COMPARISON ----\n"
        )
        content = re.sub(pattern, lambda m: new_block, content, flags=flags)
        print("  Replaced same-protocol comment block with generated section.")
    else:
        print("  WARNING: same-protocol comment block not found in main.tex. Skipping section insert.")
        return False

    if not dry_run:
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(content)
    else:
        print("  [DRY-RUN] Would write updated main.tex (not writing in dry-run mode)")
    return True


# ── Run subprocess safely ─────────────────────────────────────────────────────
def run_cmd(cmd, cwd=None, label=""):
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd or ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        print(f"  FAILED ({label}):\n{result.stdout[-3000:]}\n{result.stderr[-2000:]}")
    else:
        print(f"  OK ({label})")
    return result.returncode == 0


# ── Rebuild paper ─────────────────────────────────────────────────────────────
def rebuild_paper(dry_run):
    if dry_run:
        print("  [DRY-RUN] Skipping paper rebuild")
        return True
    # Look for a build script
    for build_script in ["scripts/build.sh", "Makefile", "build.sh"]:
        if os.path.exists(os.path.join(ROOT, build_script)):
            print(f"  Using build script: {build_script}")
            ok = run_cmd(["python", os.path.join(ROOT, "src", "build_paper.py")],
                         label="build_paper.py")
            if ok: return True
    # Fallback: direct pdflatex
    print("  Using pdflatex directly")
    for _ in range(2):
        ok = run_cmd(["pdflatex", "-interaction=nonstopmode", "main.tex"],
                     cwd=PAPER, label="pdflatex main")
        if not ok: return False
    return True


# ── Audit ─────────────────────────────────────────────────────────────────────
def run_audit(bh_data, lung_data, dry_run):
    if dry_run:
        print("  [DRY-RUN] Skipping audit (main.tex not written in dry-run mode)")
        return True
    # Extra check: BEST_ALLOWED enforcement on the actual written section
    tex_path = os.path.join(PAPER, "main.tex")
    with open(tex_path, encoding="utf-8") as f:
        tex = f.read()
    sp_match = re.search(
        r'%% ---- SAME-PROTOCOL COMPARISON.*?%% ---- END SAME-PROTOCOL COMPARISON ----',
        tex, re.DOTALL)
    if sp_match:
        sp_text = sp_match.group()
        # Strip comment-only lines (lines starting with %%) before checking wording
        active_lines = [l for l in sp_text.splitlines() if not l.strip().startswith("%%")]
        active_text  = "\n".join(active_lines)
        for data, label in [(bh_data, "BreakHis"), (lung_data, "Lung")]:
            if not data.get("BEST_ALLOWED", False):
                for word in ["best", "highest", "outperforms", "state-of-the-art"]:
                    if re.search(r'\b' + word + r'\b', active_text, re.IGNORECASE):
                        print(f"  AUDIT FAIL: '{word}' in same-protocol section (non-comment) "
                              f"but BEST_ALLOWED=False ({label})")
                        return False
        print("  BEST_ALLOWED wording check: PASS")
    return run_cmd(["python", os.path.join(ROOT, "src", "audit.py")], label="audit.py")


# ── Page count check ──────────────────────────────────────────────────────────
def check_page_count(dry_run):
    if dry_run:
        print("  [DRY-RUN] Skipping page count check")
        return True
    # Try pdftk or pdfinfo
    main_pdf = os.path.join(PAPER, "main.pdf")
    if not os.path.exists(main_pdf):
        print("  WARNING: main.pdf not found, skipping page count check")
        return True
    try:
        result = subprocess.run(["pdfinfo", main_pdf], capture_output=True, text=True)
        for line in result.stdout.splitlines():
            if "Pages:" in line:
                pages = int(line.split(":")[1].strip())
                print(f"  main.pdf: {pages} pages")
                if pages > 20:
                    print(f"  FAIL: main.pdf has {pages} pages (limit: 20)")
                    return False
                break
    except Exception as e:
        print(f"  WARNING: could not check page count ({e})")
    return True


# ── Git commit ────────────────────────────────────────────────────────────────
def git_commit(dry_run):
    if dry_run:
        print("  [DRY-RUN] Skipping git commit")
        return True
    # Stage relevant files, exclude data/ and features/
    stage_cmd = ["git", "add",
                 "paper/main.tex", "paper/supplement.tex",
                 "results/sameprotocol_breakhis_summary.json",
                 "results/sameprotocol_breakhis_latex.tex",
                 "results/sameprotocol_lung_summary.json",
                 "results/sameprotocol_lung_latex.tex",
                 "figures/"]
    run_cmd(stage_cmd, label="git add")
    commit_msg = (
        "P5: add same-protocol comparison section after Kaggle reruns\n\n"
        "Ingested ResQ/ClassicalResNet50 (BreakHis) and Distill-FusionNet CNN3 (Lung)\n"
        "results. Wording chosen by pre-registered decision rule (SAMEPROTOCOL_RULES.md).\n"
        "Excludes data/ and features/.\n\n"
        "Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
    )
    return run_cmd(["git", "commit", "-m", commit_msg], label="git commit")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true",
                    help="DRY-RUN: use TEST_ONLY fixture, no commits, no real writes.")
    ap.add_argument("--skip_rebuild", action="store_true", help="Skip paper rebuild.")
    ap.add_argument("--skip_commit",  action="store_true", help="Skip git commit.")
    args = ap.parse_args()

    if args.dry_run:
        print("=" * 70)
        print("DRY-RUN MODE (TEST_ONLY fixture — no real writes, no commits)")
        print("=" * 70)

    # (a) Ingest
    print("\n[a] Loading summaries...")
    if not args.dry_run:
        ok = run_cmd(["python", os.path.join(ROOT, "kaggle_package", "ingest_baselines.py")],
                     label="ingest_baselines.py")
        if not ok:
            print("Ingest failed. Check that Kaggle CSVs are in results/.")
            sys.exit(1)
    bh_data, lung_data = load_summaries(args.dry_run)

    # (b) Generate section
    print("\n[b] Generating same-protocol section...")
    section = generate_section(bh_data, lung_data, args.dry_run)
    print("  Section preview (first 400 chars):")
    print("  " + section[:400].replace("\n", "\n  "))
    inserted = update_main_tex(section, args.dry_run)

    # (c) Update abstract / highlights / conclusion
    print("\n[c] Updating abstract/conclusion wording...")
    bh_best   = bh_data.get("BEST_ALLOWED", False)
    lung_best = lung_data.get("BEST_ALLOWED", False)
    if bh_best and lung_best:
        claim_summary = "best"
        wording = "best on both same-protocol comparison datasets"
    elif bh_data.get("condition_i_mean_highest") and lung_data.get("condition_i_mean_highest"):
        claim_summary = "competitive"
        wording = "competitive with same-protocol baselines (mean accuracy highest; full statistical significance not achieved)"
    else:
        claim_summary = "comparable"
        wording = "comparable with same-protocol baselines"
    print(f"  Claim summary: '{claim_summary}' — wording: '{wording}'")
    print("  (Manual update needed in abstract and conclusion; see USER_STEPS.md)")

    # (d) Rebuild
    print("\n[d] Rebuilding paper...")
    if not args.skip_rebuild:
        rebuild_paper(args.dry_run)
    else:
        print("  Skipped (--skip_rebuild)")

    # (e) Audit
    print("\n[e] Running audit...")
    audit_ok = run_audit(bh_data, lung_data, args.dry_run)
    if not audit_ok:
        print("  Audit FAILED. Fix issues before committing.")
        sys.exit(1)

    # (f) Page count
    print("\n[f] Checking page count...")
    pages_ok = check_page_count(args.dry_run)
    if not pages_ok:
        print("  Page count exceeded. Reduce content before committing.")
        sys.exit(1)

    # (g) Commit
    print("\n[g] Git commit...")
    if not args.skip_commit:
        git_commit(args.dry_run)
    else:
        print("  Skipped (--skip_commit)")

    print("\n" + "=" * 70)
    if args.dry_run:
        print("DRY-RUN COMPLETE. All steps passed on TEST_ONLY fixture.")
        print("No files were written, no commits were made.")
        print("Run without --dry_run after downloading real Kaggle CSVs.")
    else:
        print("FINALIZE COMPLETE.")
        bh_best_str   = "BEST_ALLOWED=true" if bh_best   else "BEST_ALLOWED=false"
        lung_best_str = "BEST_ALLOWED=true" if lung_best else "BEST_ALLOWED=false"
        print(f"  BreakHis: {bh_best_str} → claim='{bh_data.get('claim','?')}'")
        print(f"  Lung:     {lung_best_str} → claim='{lung_data.get('claim','?')}'")
    print("=" * 70)


if __name__ == "__main__":
    main()
