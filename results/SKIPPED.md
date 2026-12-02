# SKIPPED: Group-Aware Split (Task 1d)

**Date:** 2026-12-02

## Status: INFEASIBLE — no patient-level metadata

## Reason

The combined lung dataset (17,461 images) is assembled from multiple public sources.
Filenames encode source-dataset prefix + sequential index only (e.g., `lung-aca-LC25000_1234.jpeg`,
`bengin-IQ-OTHNCCD_42.jpg`). No patient ID, scan session, or series UID is present in any filename
or accompanying metadata file.

**Source breakdown:**

| Prefix | Count | Type |
|---|---|---|
| lung-aca-LC25000 | 5000 | LC25000 histopathology |
| lung-n-LC25000 | 5000 | LC25000 histopathology |
| lung-scc-LC25000 | 5000 | LC25000 histopathology |
| adenocarcinoma-{train/valid/test} | 338 | CT |
| large-cell-carcinoma-{train/valid/test} | 187 | CT |
| squamous-cell-carcinoma-{train/valid/test} | 260 | CT |
| normal-{train/valid/test} | 215 | CT |
| bengin-IQ-OTHNCCD | 120 | CT |
| malignant-IQ-OTHNCCD | 561 | CT |
| normal-IQ-OTHNCCD | 416 | CT |
| cancerous-lung | 238 | CT |
| non-cancerous-lung | 126 | CT |

## Implication

Without patient-level group IDs, a group-aware (patient-level) split cannot be performed.
The duplicate issue (8.1–8.3% of test images are exact MD5 duplicates present in trainval)
already reported in Limitations and in the dedup-sensitivity analysis (Task 1c) covers the
worst-case contamination scenario. The dedup-test sensitivity results show ranks are unchanged.

## Paper treatment

This limitation is documented in `paper/main.tex` Limitations section with exact numbers.
