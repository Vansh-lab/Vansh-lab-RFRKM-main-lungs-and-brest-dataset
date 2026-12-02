# Same-Protocol Comparison Decision Rules

Written and committed BEFORE any same-protocol results exist.
Commit hash of this file is the pre-registration anchor.

**Amendment 2026-12-02**: Rule 1 updated to replace Wilcoxon signed-rank with
bootstrap CI + McNemar (see "Amendment note" in Rule 1). Original commit: 0d15774.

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
2. For every other model in the comparison family: a paired bootstrap 95% CI
   of (RFRKM-final accuracy − comparator accuracy), computed on 10,000 resamples
   drawn test-image-wise, pooled across seeds then Holm-corrected across
   comparators, has its entire interval strictly above zero.
3. Exact McNemar test on pooled predictions (all seeds combined) gives
   Holm-corrected p < 0.05 for RFRKM-final vs every other model in the
   comparison family.

**If condition 1 holds but conditions 2 or 3 fail (tied):**
   → Use: "competitive", "comparable", "statistically tied with [model]"

**If condition 1 fails (another model has higher mean):**
   → Use: "comparable" or rank-qualified language (e.g., "ranked N of M").
   → Never use "best", "highest", "outperforms".

**Amendment note (2026-12-02, ref. commit 0d15774):**
   The original Rule 1 (condition 2) used Holm-corrected Wilcoxon signed-rank
   test paired on seeds. This was infeasible: with 3 seeds the minimum achievable
   Wilcoxon p-value is 0.25, and with 5 seeds it is 0.0625 — both above α = 0.05.
   The rule could never be satisfied regardless of effect size, making "best"
   permanently unclaimed. The amendment replaces the Wilcoxon condition with
   (a) bootstrap CI (condition 2) and (b) McNemar (condition 3), which are both
   achievable with the available sample sizes and do not require paired-seeds
   structure. The spirit of the original rule (strict statistical evidence required
   before superiority language) is preserved and strengthened.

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
comparison column or used in the statistical tests.

---

## Rule 4: audit.py and ingest_baselines.py enforcement

ingest_baselines.py will auto-check the claim wording:
- If Rule 1 is not satisfied (BEST_ALLOWED=false) and the string "best" or
  "highest" appears in the generated same-protocol section text, the ingest
  script exits with an error and does NOT write the section to the paper.
- The audit.py check "paper avoids superiority wording" is extended to cover
  the same-protocol section once it is added.
- The bootstrap CI and McNemar tests are computed by ingest_baselines.py
  using the per-test-image prediction CSVs exported to results/*_rfrkm_preds.csv.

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
## Amendment date: 2026-12-02 (Rule 1 Wilcoxon → bootstrap CI + McNemar)
## Original commit anchor: 0d15774
