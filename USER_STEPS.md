# USER_STEPS.md — Kaggle Se Paper Finalize Tak

Yeh numbered Hinglish steps hain. Ek ek karo, beech mein mat jump karo.

---

## PART A: Kaggle Setup (ek baar)

**Step 1 — Kaggle account banao ya login karo**
- kaggle.com pe account hona chahiye
- Settings → API → "Create New Token" → `kaggle.json` download karo

**Step 2 — Datasets upload karo Kaggle pe**
- BreakHis dataset: `BreaKHis_v1/` folder → Kaggle "New Dataset" mein upload karo
  - Mount path note karo, e.g. `/kaggle/input/breakhis-dataset/`
- Lung dataset: folder with `lung-cancerous/` and `lung-non-cancerous/` → same tarah upload
  - Mount path note karo, e.g. `/kaggle/input/lung-dataset/`

**Step 3 — `kaggle_package.zip` upload karo notebook mein**
- `kaggle_package.zip` ek Kaggle Dataset banao ya directly notebook mein upload
- Notebook mein unzip:
  ```bash
  !unzip kaggle_package.zip
  ```

---

## PART B: Smoke Test (20 min — GPU notebook)

**Step 4 — GPU notebook banao, GPU accelerator enable karo**
- Kaggle → New Notebook → Settings → Accelerator → GPU T4 x2

**Step 5 — Smoke test chalao (~10-20 min)**
  ```bash
  !python run_all_kaggle.py --quick \
      --breakhis_root /kaggle/input/breakhis-dataset/ \
      --lung_root     /kaggle/input/lung-dataset/
  ```
- Output mein `SUMMARY` dekho — teeno `OK` hona chahiye
- Agar koi FAIL ho: error message padhо aur data path check karo

---

## PART C: Full Run (~10-12 hours, GPU)

**Step 6 — Full run chalao**
  ```bash
  !python run_all_kaggle.py --full \
      --breakhis_root /kaggle/input/breakhis-dataset/ \
      --lung_root     /kaggle/input/lung-dataset/
  ```
- Resumable hai — agar notebook crash ho to same command dobara chalao, skip karega already-done runs
- Estimated time: ClassicalResNet50 ~8h + CNN3 student ~2h = ~10 hours

**Step 7 — 4 CSV files download karo**
- Notebook Output files mein yeh milenge:
  ```
  results/breakhis_resq.csv
  results/breakhis_resq_preds.csv
  results/lung_distill.csv
  results/lung_distill_preds.csv
  ```
- Apne PC pe download karo

---

## PART D: Local Finalization

**Step 8 — CSVs copy karo project `results/` mein**
  ```powershell
  # Windows mein:
  copy "Downloads\breakhis_resq.csv"       "rfrkm_medical\results\"
  copy "Downloads\breakhis_resq_preds.csv" "rfrkm_medical\results\"
  copy "Downloads\lung_distill.csv"        "rfrkm_medical\results\"
  copy "Downloads\lung_distill_preds.csv"  "rfrkm_medical\results\"
  ```

**Step 9 — Ingest aur section generate karo**
  ```powershell
  cd rfrkm_medical
  python kaggle_package\ingest_baselines.py --test          # schema check
  python finalize_after_kaggle.py --skip_rebuild --skip_commit  # section check
  ```
  - `BEST_ALLOWED=true/false` aur `claim=` print hoga — note karo

**Step 10 — Full finalize chalao**
  ```powershell
  python finalize_after_kaggle.py
  ```
  - Yeh automatically: ingest → section → rebuild → audit → page check → git commit
  - Agar audit fail ho: error message padhо, `paper/main.tex` mein wording fix karo

---

## PART E: Final Check

**Step 11 — PDF check karo**
  ```powershell
  start paper\main.pdf
  start paper\supplement.pdf
  ```
  - Main: ≤20 pages, no "best/outperforms" unless BEST_ALLOWED=true
  - Same-protocol section: wording matches claim (best ya competitive)

**Step 12 — Author names aur affiliations fill karo**
  - `paper/main.tex` mein `\author{}` aur `\affil{}` blocks fill karo
  - Supervisor se confirm karwao before submission

**Step 13 — Final commit + deliverables**
  ```powershell
  git add paper\main.tex paper\supplement.tex paper\main.pdf paper\supplement.pdf
  git commit -m "P5: author names + final PDFs for submission"
  ```

---

## Deliverables Checklist

- [ ] `paper/main.pdf` — main paper (≤20 pages)
- [ ] `paper/supplement.pdf` — supplementary material
- [ ] `results/SAMEPROTOCOL_RULES.md` — pre-registered decision rules
- [ ] `results/SUBMISSION_CHECKLIST.md` — submission checklist
- [ ] `kaggle_package.zip` — reproducibility package
- [ ] `USER_STEPS.md` — this file

---

## Git Log (reference)

| Commit   | Description |
|----------|-------------|
| 0d15774  | SAMEPROTOCOL_RULES.md original commit (before any results) |
| b7a8309  | P1: rules fix (Wilcoxon → bootstrap CI + McNemar) + RFRKM pred export |
| c02724f  | P2+P3: kaggle package final + finalize_after_kaggle.py |

---

## Agar Kuch Problem Aaye

- **Kaggle GPU timeout**: `--full` resume karo (same command dobara)
- **Audit "best" found but BEST_ALLOWED=false**: `paper/main.tex` mein same-protocol section mein "best" hata ke "competitive" likhо
- **Page count >20**: supplement mein kuch figures ya tables move karo
- **ingest ImportError scipy**: `pip install scipy --upgrade`
