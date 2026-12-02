"""run_all_kaggle.py — Single entry point for all same-protocol baseline reruns.

Usage:
  # Smoke test: 1 seed, 1 mag, 2 epochs — should finish in ~20 min on GPU
  !python run_all_kaggle.py --quick \
      --breakhis_root /kaggle/input/breakhis-dataset/ \
      --lung_root     /kaggle/input/lung-dataset/

  # Full run: 5 seeds × 4 mags for ResQ; 3 seeds for Distill-FusionNet
  !python run_all_kaggle.py --full \
      --breakhis_root /kaggle/input/breakhis-dataset/ \
      --lung_root     /kaggle/input/lung-dataset/

  # Resumable: re-run after interruption; already-completed runs are skipped.

Kaggle paths configurable at the top of this file or via --breakhis_root / --lung_root.
Outputs go to results/ directory.
"""
import os, sys, argparse, subprocess

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURE KAGGLE PATHS HERE if not passing via command line
# ═══════════════════════════════════════════════════════════════════════════
DEFAULT_BREAKHIS_ROOT = "/kaggle/input/breakhis-dataset/"
DEFAULT_LUNG_ROOT     = "/kaggle/input/lung-dataset/"
# ═══════════════════════════════════════════════════════════════════════════

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, description):
    print(f"\n{'='*70}")
    print(f"RUNNING: {description}")
    print(f"Command: {' '.join(cmd)}")
    print('='*70)
    ret = subprocess.run(cmd, check=False)
    if ret.returncode != 0:
        print(f"WARNING: '{description}' exited with code {ret.returncode}")
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description="Run all same-protocol baseline reruns.")
    ap.add_argument("--quick",   action="store_true",
                    help="Smoke test: 1 seed, 1 mag (400X), 2 epochs. Should finish in ~20 min on GPU.")
    ap.add_argument("--full",    action="store_true",
                    help="Full run: all seeds and magnifications.")
    ap.add_argument("--quantum", action="store_true",
                    help="Also run ResQ 1-qubit VQC (WARNING: 40-400+ hours CPU-bound). Full only.")
    ap.add_argument("--breakhis_root", default=DEFAULT_BREAKHIS_ROOT,
                    help="Root path for BreakHis dataset.")
    ap.add_argument("--lung_root",     default=DEFAULT_LUNG_ROOT,
                    help="Root path for Lung dataset (contains lung-cancerous/ etc.).")
    ap.add_argument("--splits_dir", default=os.path.join(HERE, "splits"),
                    help="Directory containing the split CSVs.")
    ap.add_argument("--out_dir",    default=os.path.join(HERE, "results"),
                    help="Output directory for result CSVs.")
    args = ap.parse_args()

    if not args.quick and not args.full:
        print("ERROR: specify --quick (smoke test) or --full (all seeds/mags).")
        print("  --quick: 1 seed, 1 mag, 2 epochs (~20 min on GPU)")
        print("  --full:  5 seeds × 4 mags for ResQ; 3 seeds for Distill-FusionNet (~9-10 hours on GPU)")
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)
    python = sys.executable

    # ── 1. ResQ / ClassicalResNet50 (BreakHis) ─────────────────────────────
    resq_cmd = [python, os.path.join(HERE, "run_resq.py"),
                "--data_root", args.breakhis_root,
                "--splits",    os.path.join(args.splits_dir, "breakhis_patient_splits.csv"),
                "--out",       os.path.join(args.out_dir, "breakhis_resq.csv"),
                "--preds_out", os.path.join(args.out_dir, "breakhis_resq_preds.csv")]
    if args.quick:
        resq_cmd += ["--seeds", "0", "--mags", "400X", "--epochs", "2"]
    else:
        resq_cmd += ["--seeds", "0", "1", "2", "3", "4",
                     "--mags", "40X", "100X", "200X", "400X"]
        if args.quantum:
            resq_cmd.append("--quantum")
    ok1 = run(resq_cmd, "ResQ / ClassicalResNet50 (BreakHis patient-wise)")

    # ── 2. Distill-FusionNet CNN3 (Lung) ───────────────────────────────────
    distill_cmd = [python, os.path.join(HERE, "run_distill.py"),
                   "--data_root", args.lung_root,
                   "--splits",    os.path.join(args.splits_dir, "lung_splits.csv"),
                   "--out",       os.path.join(args.out_dir, "lung_distill.csv"),
                   "--preds_out", os.path.join(args.out_dir, "lung_distill_preds.csv")]
    if args.quick:
        distill_cmd += ["--seeds", "42", "--teacher_epochs", "2", "--student_epochs", "2"]
    ok2 = run(distill_cmd, "Distill-FusionNet CNN3 student KD (Lung)")

    # ── 3. Schema / ingest test (TEST_ONLY — no results/ writes) ──────────
    ingest_cmd = [python, os.path.join(HERE, "ingest_baselines.py"), "--test"]
    ok3 = run(ingest_cmd, "ingest_baselines.py --test (schema sanity check)")

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"  ResQ/ClassicalResNet50:        {'OK' if ok1 else 'FAILED'}")
    print(f"  Distill-FusionNet CNN3 student: {'OK' if ok2 else 'FAILED'}")
    print(f"  ingest --test (schema check):  {'OK' if ok3 else 'FAILED'}")
    if args.quick:
        print("\nSmoke test complete.")
        print("If all OK, run with --full to generate all seeds/mags.")
    else:
        print("\nFull run complete.")
        bh_out   = os.path.join(args.out_dir, "breakhis_resq.csv")
        lung_out = os.path.join(args.out_dir, "lung_distill.csv")
        print(f"Download and copy to your project results/ directory:")
        print(f"  {bh_out}")
        print(f"  {lung_out}")
        print(f"  {bh_out.replace('.csv', '_preds.csv')}")
        print(f"  {lung_out.replace('.csv', '_preds.csv')}")
        print("\nThen run: python kaggle_package/ingest_baselines.py")


if __name__ == "__main__":
    main()
