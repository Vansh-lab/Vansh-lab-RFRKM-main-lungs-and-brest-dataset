# Submission Checklist

Generated: 2026-12-02

---

## (a) Author names
- [x] Author block removed from `paper/main.tex` and `paper/supplement.tex` (reference-PDF style: title + rule + HIGHLIGHTS + KEYWORDS|ABSTRACT, no author line). `\pdfinfo{/Author ()}` sets empty PDF metadata author field.
- [ ] Before submission: add actual author names, affiliations, emails, and ORCID IDs in `paper/main.tex` (replace the removed line, add `\author{}` block per journal template).
- [ ] Add corresponding author marker and email.
- [ ] Check journal's author order/format requirements.

---

## (b) Journal template
- [x] Current template matches reference PDF (J-variant) style: `twocolumn`, `newtxtext/newtxmath`, fancyhdr running header, mdframed HIGHLIGHTS box, centered title + rule + KEYWORDS|ABSTRACT on page 1.
- [ ] Before submission: confirm target journal template; replace class/preamble if required.
- [ ] Check if journal requires a cover letter, highlights box, or CRediT author statement.
- [ ] Check if `subfigure` package must be replaced with `subfig` or `subcaption` per journal style.

---

## (c) References
- [x] Reference list is year-ascending, same-year alphabetical by first author (45 entries, IEEE-style format).
- [x] Introduction and Related Work rewritten as year-wise narrative; check script `src/check_citation_order.py` lists remaining out-of-order first-citations (13 inversions remain, mostly cross-section or structural — see REPORT.md).
- [x] `\usepackage{cite}` — numeric compressed `[1,3–5]` citations.
- [ ] Verify all references have DOI or stable URL; `quadir2026` arXiv entry notes IEEE Trans. Consum. Electron. 2026 volume/pages could not be verified.
- [ ] Check for duplicate references (same paper cited under two keys).

---

## (d) Page count
- main.pdf: **19 pages** (target ≤ 20)
- supplement.pdf: **14 pages**
- [ ] Confirm journal's main-body page limit and whether supplement counts.
- [ ] If main must be shorter: candidate cuts are (i) Fig. R19 sensitivity panel, (ii) Table of timing details, (iii) part of BI paper-style results.

---

## (e) Claims wording summary
All checked by `src/audit.py` at each rebuild. Current status:
- "RFRKM-final has the highest mean accuracy" (robust, frozen DenseNet-121, BI): PASS — data supports.
- "significantly better than exactly 5 baselines after Holm" (BI robust): PASS.
- "no baseline significantly better than RFRKM-final after Holm (all groups)": PASS.
- "vs SVM-RBF never significant after Holm": PASS.
- Lung: "significantly better than 5 of 7 baselines, 0 significantly worse" (DenseNet-121): PASS.
- BreakHis claims (by backbone): PASS.
- Superiority wording banned words (`outperforms`, `state-of-the-art`, `superior`, `best-performing`, `significantly outperform`): PASS — none present.
- [ ] On final revision: re-run audit to confirm all claims still pass after any text edits.

---

## (f) Dataset licences and links
- **Bioimaging2015 (BI)**: ICIAR 2015 Grand Challenge data. Original challenge at <https://www.inesctec.pt/en/projects/bioimaging-2015>. Cite the challenge paper. License: research use only (challenge data).
- **BreakHis**: Spanhol et al. 2016. Available at <https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/>. License: research use only, non-commercial.
- **Lung**: Lung Cancer Two-Class Dataset (LC25000 subset + CT). Source URL to be confirmed and filled. License: check original source (LC25000 is CC BY 4.0 for histopathology component; CT component license TBC).
- [ ] Confirm and fill exact dataset URLs and license text in Data Availability Statement.
- [ ] Check whether journal requires explicit license compliance statement.

---

## (g) Code / data availability statement (draft)
> Code is available at [REPO URL TO BE FILLED]. The BreakHis and Bioimaging2015 datasets are publicly available from their respective challenge/repository pages (see Section 2). The lung dataset is available from [SOURCE URL TO BE FILLED]. Pre-extracted frozen features used for the main experiments are available at [FEATURE ARCHIVE URL TO BE FILLED] to allow exact reproduction without GPU access. Trained model parameters and all per-run result CSVs are included in the repository.

- [ ] Fill REPO URL (GitHub/Zenodo).
- [ ] Fill lung dataset source URL.
- [ ] Decide whether to upload feature archives and fill URL.
- [ ] Check if journal requires a specific statement format (e.g., "Data availability: ...", "Code availability: ...").

---

## (h) Limitations list (key items for reviewer attention)
1. **Dry-run disclosure (xi in Limitations)**: RFRKM-scaled design and σ-grid widening followed a dry run on BI/ResNet-50 (seed 0) where test accuracy had been printed. Final selection rule was fixed before main runs (validation only), but strict pre-registration cannot be claimed. — *Already stated in Section Limitations.*
2. **Folds not independent (v)**: 5×2 CV folds overlap in training data; p-values are indicative only. — *Already stated.*
3. **Single fine-tune seed per backbone (iii)**: Fine-tuned paper-style CNN has one seed; variance not in std. — *Already stated.*
4. **BI patient IDs unavailable (i)**: 285 images, no patient-level metadata; same-patient leakage cannot be excluded. — *Already stated.*
5. **Lung duplicates (i)**: 8.1–8.3% of test images are exact byte-identical copies of train/val images; feature-similarity filtering confirms rankings unchanged at higher thresholds; at thr=0.95 only ~732 test images remain (noisy, not evidence either way). — *Already stated.*
6. **Lung split not the published split**: Our 35/35/30 split differs from Distill-FusionNet's published split (image assignment unrecoverable). — *Already stated.*
7. **Quantum circuit note**: Evaluated RFRKM is public demo code; model reduces to kernel ridge regression with sum kernel. — *Already stated.*
- [ ] Confirm with supervisor that all limitations are acceptable for submission.

---

## (i) Items to confirm with supervisor before submission
1. Author list, order, affiliations, corresponding author.
2. Target journal choice and template compliance.
3. Whether same-protocol ResQ / Distill-FusionNet reruns (Phase B) should be completed and included before submission, or deferred to revision.
4. Disclosure of dry run on BI/ResNet-50 seed 0 (item xi): confirm wording is acceptable.
5. Code/data availability: confirm repo will be public and feature archives uploaded.
6. Dataset licence compliance for lung CT component.
7. Any additional institutional or ethical approval statements required.
8. Whether the supplement page count (14 pp) is acceptable to target journal.
