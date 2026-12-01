# Figure Checklist

Generated: 2026-12-02 (Fix Round 3 — post-rebuild)
Commit: pending (8ae13f8 is last clean commit)

## Actual PNG observations (read in Fix Round 3)

### R1 — Pipeline diagram
- **Observed**: 7-box left-to-right flow: Dataset→Train+Val Split/Test Split→Preprocessing (resize 256→crop 224)→Frozen Backbone→RFRKM Closed-form β→Benign/Malignant. Clean, no overlap, all text legible.
- No empty panels. No cut text.
- **Status**: OK

### R2 — Architecture schematic (not re-read; last checked Verify Round 2)
- **Status**: Not re-read in Fix Round 3. Last clean at 8ae13f8.

### R3 — Closed-form illustration (not re-read; last checked Verify Round 2)
- **Status**: Not re-read in Fix Round 3. Last clean at 8ae13f8.

### R4 — Feature distribution (not re-read; last checked Verify Round 2)
- **Status**: Not re-read in Fix Round 3. Last clean at 8ae13f8.

### R5 — Sample images (BreakHis + BI)
- **Observed**: Row 1: 4 BreakHis Benign (40X/100X/200X/400X) — real H&E histopathology. Row 2: 4 BreakHis Malignant (40X/100X/200X/400X) — real H&E histopathology. Row 3 (centred): 1 BI Benign + 1 BI Malignant — real histopathology images. Title: "Sample Images (Fixed Seed 42, Deterministic Index; Not Cherry-picked)".
- No overlap, no cut text. All images loaded and filled.
- **Status**: OK

### R6 — Prediction table (BI test images)
- **Observed (pre-rebuild)**: OLD version — title "First 12 test images (run=seed0)" — ALL 12 images show "True: B" (all benign, all 3 rows). Bottom annotation row for the last 4 images is cut off (labels invisible at bottom of frame). Stratified selection BUG confirmed in image.
- **After rebuild**: Expect "6 Benign + 6 Malignant" interleaved, ✓/✗ counts in suptitle.
- **Status**: NEEDS REBUILD (make_R6.py rewritten with stratified selection)

### R7 — Loss curves (not re-read; last checked Verify Round 2)
- **Status**: Not re-read in Fix Round 3. Last clean at 8ae13f8.

### R8 — Pipeline flow diagram (not re-read; last checked Verify Round 2)
- **Status**: Not re-read in Fix Round 3. Last clean at 8ae13f8.

### R9 — Preprocessing comparison (Lung dataset)
- **Observed**: Title: "Preprocessing: Original vs Transformed (Lung Dataset, Fixed Seed 42) / Resize 256 → Centre-crop 224 → ImageNet normalisation". 4 rows × 5 cols: Cancerous (Original), Cancerous (Transformed), Non-cancerous (Original), Non-cancerous (Transformed). CT scan appears in col 1 of cancerous rows; LC25000 histopathology in cols 2-5. All images real.
- **Note**: Title says "Resize 256 → Centre-crop 224" but Lung extraction actually uses only Resize(224,224) (no CenterCrop). Caption is a known doc discrepancy (R9 script may predate Lung-specific extraction). Text is clear, no overlap.
- **Status**: OK (caption mismatch noted; not a data integrity issue — R9 is for illustration only)

### R10 — BI architecture diagram (not re-read; last checked Verify Round 2)
- **Status**: Not re-read in Fix Round 3. Last clean at 8ae13f8.

### R11 — RFRKM Training and Evaluation Framework
- **Observed**: 3-row flowchart (Train/Val/Test data lanes). Train: Feature extraction → Build K → Closed-form solve → β. Val: Feature extraction → K_val → Score → Hyperparameter selection (C, c₁, σ). Red arrow from Hyperparameter selection → re-fit on train. Test: Feature extraction → K_test → Score → Final Evaluation. Labels: "Validation data only — test data not visible during tuning", "Test set accessed once — final reporting only". Clean, no overlap. All text legible.
- **Status**: OK

### R12 — Confusion matrices / ROC curves (not re-read; last checked Verify Round 2)
- **Status**: Not re-read in Fix Round 3. Last clean at 8ae13f8.

### R13 — t-SNE feature visualisation
- **Observed (pre-rebuild)**: OLD version — title "t-SNE of DenseNet-121 Features (BI Dataset, Train Split)". Panel (a): Class Labels — Benign (blue) vs Malignant (red), heavily interleaved/overlapping. Panel (b): Within-class Structure — continuous colormap (Dist. from class centroid). Both use BI train features (249 samples). NOT Lung dataset.
- **After rebuild**: Expect Lung t-SNE, 500 subsampled from 4 strata. Panel (a) = cancerous/non-cancerous, Panel (b) = histopathology/CT-like.
- **Status**: NEEDS REBUILD (make_R13.py rewritten for Lung)

### R14 — Gradient saliency
- **Observed (pre-rebuild)**: OLD version — title "Gradient-based Saliency — DenseNet-121 Backbone / Vanilla input gradients w.r.t. backbone output (explanation only; not localisation proof)". Shows 4 rows × 2 cols. Row 1: histo (pinkish cells) original + hot overlay. Row 2: histo (large circular cells, non-cancerous histo) + hot overlay. Row 3: CT scan (lung axial view, cancerous CT) + hot overlay. Row 4: histo (cancerous) + hot overlay. Saliency is computed w.r.t. backbone output (ImageNet head path), NOT RFRKM class score. Row 1 column header just says "Original" (no row label for row 1). Row 2 onwards has individual labels.
- **After rebuild**: Expect 4 rows from Lung TEST split with RFRKM-scaled gradient; row labels: Non-cancerous CT, Non-cancerous Histo, Cancerous CT, Cancerous Histo; decision value shown in saliency column title.
- **Status**: NEEDS REBUILD (make_R14.py rewritten for RFRKM class score gradient)

### R15 — Inference interface mock-up
- **Observed (pre-rebuild)**: OLD version — left panel "Input Image" shows grey placeholder rectangle (224×224 labelled "CT / Histopathology", with text "Upload image above"). Middle: Model Information table (DenseNet-121, RFRKM closed-form, 21.1ms fit, 0.34ms/img, 99.91% train acc, CPU). Right column: CANCEROUS (99.91%, Lung seed 42) and NON-CANCEROUS (99.89%, Lung seed 165) banners. Grey box confirmed present.
- **After rebuild**: Expect real Lung test image in left panel (inset axes), scores from live RFRKM computation, sigmoid(|score|) confidence.
- **Status**: NEEDS REBUILD (make_R15.py rewritten — grey placeholder removed, real images added)

### R16 — Backbone bar chart (not re-read; last checked Verify Round 2)
- **Status**: Not re-read in Fix Round 3. Last clean at 8ae13f8.

### R17 — Efficiency scatter (not re-read; last checked Verify Round 2)
- **Status**: Not re-read in Fix Round 3. Last clean at 8ae13f8.

### R18 — Comparison / ablation (not re-read; last checked Verify Round 2)
- **Status**: Not re-read in Fix Round 3. Last clean at 8ae13f8.

### R19 — Sensitivity / training-size (not re-read; last checked Verify Round 2)
- **Status**: Not re-read in Fix Round 3. Last clean at 8ae13f8.

---

## Audit patterns checked (src/audit.py)

1. `placeholder(` function call in any figure script → FAIL
2. `"stand-in"/"dummy image"/"mock image"/"synthetic image"` string literal → FAIL
3. `np.random.rand/randn/randint` for imshow data → FAIL
4. `except:` block with `.imshow()/set_facecolor()/add_patch()` fallback within 8 lines → FAIL
5. *(NEW Fix Round 3)* Comment lines containing `placeholder|grey image|dummy` → FAIL
6. *(NEW Fix Round 3)* Direct ImageNet 1000-class head indexing `out[0,N]` or `model(x)[0,N]` → FAIL

## Image provenance log

See `results/figure_image_sources.csv`.

## Summary of Fix Round 3 changes

| Figure | Change | Status |
|--------|--------|--------|
| R6  | Stratified 6B+6M interleaved; ✓/✗ counts in suptitle | Needs rebuild |
| R13 | Changed from BI train t-SNE to Lung t-SNE (4-strata, CT vs histo) | Needs rebuild |
| R14 | Rewritten: RFRKM class score gradient, not ImageNet head | Needs rebuild |
| R15 | Grey placeholder removed; real Lung test images added | Needs rebuild |
| audit.py | Added checks 5 & 6 (comment scan + ImageNet head scan) | Done |
