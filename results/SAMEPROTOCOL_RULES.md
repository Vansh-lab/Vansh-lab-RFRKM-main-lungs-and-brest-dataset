# Same-Protocol Comparison Decision Rules

Written and committed BEFORE any same-protocol results exist.
Commit hash of this file is the pre-registration anchor.

---

## Purpose
When ResQ (BreakHis patient-wise) and Distill-FusionNet (Lung) are rerun on
our exact splits, these rules determine what claim language is permitted in the
paper. They are fixed now; no post-hoc adjustment is allowed.

---

## Rule 1: "RFRKM-final best" criterion (strict)

**RFRKM-final may be described as "best" or "highest" only when ALL of:**
1. RFRKM-final has the strictly highest mean accuracy across all evaluated
   models on the same backbone/split combination.
2. Holm-corrected Wilcoxon signed-rank test (paired on seeds or folds,
   same as used throughout the paper) gives p < 0.05 for RFRKM-final
   vs **every** other model in that comparison family.

**If condition 1 holds but condition 2 fails (tied):**
   → Use: "competitive", "comparable", "statistically tied with [model]"

**If condition 1 fails (another model has higher mean):**
   → Use: "comparable" or rank-qualified language (e.g., "ranked N of M").
   → Never use "best", "highest", "outperforms".

---

## Rule 2: No selective reporting

All models run under the same-protocol comparison (ResQ, Distill-FusionNet,
and all RFRKM/baseline heads) are reported in the paper, regardless of
whether RFRKM-final wins or loses. No model is omitted from the table because
its result is unfavourable.

---

## Rule 3: Labelling

Same-protocol results are labelled "same-protocol rerun (our split)" in all
tables and figures. Published numbers from the original papers are labelled
"reported in paper (protocol differs)" and are never placed in the same
comparison column or used in the Wilcoxon test.

---

## Rule 4: audit.py enforcement

ingest_baselines.py will auto-check the claim wording:
- If Rule 1 is not satisfied and the string "best" or "highest" appears in
  the generated same-protocol section text, the ingest script exits with an
  error and does NOT write the section to the paper.
- The audit.py check "paper avoids superiority wording" is extended to cover
  the same-protocol section once it is added.

---

## Rule 5: Distill-FusionNet teacher note

The Distill-FusionNet teacher (EfficientNet-B0) is fine-tuned by us on our
training split (seeds 42, 70, 165). This is a rerun under our protocol, NOT
a comparison to the published Distill-FusionNet accuracy. The published
number (99.58%) is always cited separately as "reported in paper, protocol
differs (image assignment and split unknown)".

---

## Rule 6: ResQ note

ResQ is reproduced under our BreakHis patient-wise 5-seed split. The
published ResQ numbers are always cited separately as "reported in paper,
protocol differs (patient assignment may differ)".

---

## Signed-off by: pre-committed before kaggle_package/ build
## Date: 2026-12-02
