# Lung paper: Gemini prompts (har prompt me style block already joda hua hai)
Har code box ko seedha copy karke Gemini me paste karo. Alag se kuch jodne ki zarurat nahi.

## F1. Graphical abstract (accent: OCEAN BLUE + CORAL)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tabs deep navy (#12355B), panels pale sky blue, highlight boxes coral (#F47C6B) and soft peach.
Three cards left to right joined by arrows, titles "Problem", "Method", "Findings".
Problem card: lung icon, a CT slice icon and a histology icon, box text "Cancerous vs non-cancerous lung images (CT and histopathology)".
Method card: neural-network icon, box text "Frozen deep features + closed-form RFRKM head, compared with 7 standard classifiers and Distill-FusionNet on identical splits".
Findings card, three small boxes: "RFRKM-final: 99.86 to 99.91% test accuracy", "Second of 8 heads on every backbone; SVM-RBF is first (not significant, p = 0.117)", "8% of test images have exact duplicates in train or validation".
```

## F2. Data set composition (accent: AMBER / GOLD)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab dark brown-gold (#7A4B00), boxes pale yellow, orange and cream, accents #F2A900.
Title tab: "Four Public Lung Data Sets".
Four boxes in a row, each with small icon and text:
"LC25000 (histopathology) 15,000 images", "IQ-OTHNCCD (CT) 1,097 images", "Maleki CT 364 images", "Kaggle chest CT 1,000 images".
Arrow from the four boxes into one wide box: "17,461 images in total".
Under it two boxes: "11,584 cancerous" and "5,877 non-cancerous".
Small note box: "16,458 unique files (1,882 images are in 879 exact-duplicate groups)".
```

## F3. Preprocessing and duplicate check (accent: CRIMSON / ROSE)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab dark crimson (#8E1B3A), boxes rose, blush, light grey, alert color orange-red.
Title tab: "Preprocessing and Duplicate Check".
Flow: "Raw images" -> "Resize and normalize (ImageNet statistics)" -> "Exact-duplicate hashing" -> "Near-duplicate check" -> "Train / validation / test splits".
Warning box on the duplicate step: "879 exact-duplicate groups found".
Bottom banner: "Duplicates are reported, not hidden: a clean subset is evaluated separately".
```

## F4. Split protocol and seeds (accent: ROYAL BLUE + SILVER)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab royal blue (#1F3FA8), boxes light blue, silver-grey, white, one gold star box.
Title tab: "Stratified Split, Three Seeds".
One bar split into three segments: "Train 35% (6,111)", "Validation 35% (6,111)", "Test 30% (5,239)".
Below, three small rows: "Seed 42", "Seed 70", "Seed 165", each with the same bar.
Side box: "Tune 60 random configurations per head on validation. Test set used once."
```

## F5. Frozen feature extractors (accent: EMERALD GREEN + LIME)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab dark emerald (#0B5D3B), boxes mint, lime, pale green, white.
Title tab: "Frozen Deep Feature Extractors".
Image box on the left (generic CT/histology icon) with three arrows to three boxes with snowflake icons:
"ResNet-50 (2048-d)", "EfficientNet-B0 (1280-d)", "DenseNet-121 (1024-d)".
Footnote inside the panel: "torchvision ImageNet weights, classifier removed, no fine-tuning".
All three arrows go into a box "Eight classifier heads".
```

## F6. RFRKM head, equation view (accent: MAGENTA / FUCHSIA)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab deep magenta (#8A1C7C), boxes lilac-pink, pale fuchsia, white; one soft mint box for the output.
Title tab: "RFRKM Head".
Flow: "Features X (standardized)" -> optional dashed box "Scale by 1/sqrt(d) (RFRKM-scaled)" -> two parallel boxes "RBF kernel exp(-||xi - xj||^2 / (2 sigma))" and "Linear kernel xi^T xj" -> plus sign -> "Kernel matrix K" -> box "beta = (K/C + c1 I)^-1 Y" -> box "f(x) = (1/C) k(x, X) beta" -> two outputs "Cancerous", "Non-cancerous".
Labels Y (one-hot) feeding into the beta box.
Bottom note: "Only lambda = C x c1 matters. One linear solve, no gradient steps."
```

## F7. RFRKM-final selection rule (accent: CYAN / AQUA)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab deep teal-cyan (#006D77), boxes aqua, pale cyan, sand, one green box for the result.
Title tab: "Choosing RFRKM or RFRKM-scaled".
Flowchart: "Train RFRKM and RFRKM-scaled (60 configs each)" -> "Best config of each on validation" -> diamond "Validation accuracy higher?" -> Yes: "Use that model"; Tie -> diamond "Validation AUC higher by more than 0.5 points?" -> Yes: "Use that model", No: "Use original RFRKM" -> "RFRKM-final" -> "Evaluate once on test".
```

## F8. Eight heads compared (accent: VIOLET + PINK)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab dark violet (#4B2A8C), boxes lavender, pink, light grey; star on RFRKM-final.
Title tab: "Classifier Heads on Identical Features".
Grid of 8 rounded boxes: "RFRKM-final (star)", "SVM-RBF", "SVM-linear", "Ridge", "RVFL", "Random Forest", "Logistic regression", "KNN".
Under the grid, one box: "60 random configurations each, tuned on validation, test used once".
```

## F9. Statistical analysis pipeline (accent: MUSTARD + OLIVE)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab dark olive (#5C5A00), boxes mustard, cream, khaki, green result box.
Title tab: "Statistical Analysis".
Flow: "Per-seed test predictions" -> "Wilcoxon signed-rank, pairwise" -> "Holm correction" -> "Significant if adjusted p < 0.05".
Second branch: "Friedman test" -> "Nemenyi critical difference (CD = 3.50)".
Small box: "RFRKM-final vs SVM-RBF: p = 0.117, not significant".
```

## F10. Duplicate and leakage analysis (accent: RED + CHARCOAL)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab charcoal (#2B2B2B), boxes light red, pale grey, white, strong red outline for the warning box.
Title tab: "Leakage Check".
Left: box "Test images (5,239)". Middle: two stacked boxes "8% exact duplicates in train + validation" and "13.5 to 14.2% near copies in train + validation".
Right: arrow to box "Clean subset: 4,512 test images" -> box "RFRKM-final accuracy changes by at most 0.02 points".
Bottom banner: "Conclusion: duplicates do not drive the ranking".
```

## F11. Head-to-head pipeline: RFRKM vs Distill-FusionNet (accent: NAVY + ORANGE)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tabs navy (#14213D), top lane pale blue, bottom lane pale orange (#FCA311 accent), neutral grey center.
Two horizontal lanes inside two rounded panels, titles "RFRKM: closed-form head on frozen features" and "Distill-FusionNet: distilled small CNN".
Top lane: "Image" -> "Frozen CNN (ResNet-50, EfficientNet-B0, DenseNet-121)" -> "Standardized features" -> "One closed-form solve" -> "RFRKM-final" -> "Cancerous / Non-cancerous".
Bottom lane: "Image" -> "EfficientNet-B0 teacher (fine-tuned)" -> "Knowledge distillation (T = 2)" -> "Small CNN student" -> "Cancerous / Non-cancerous".
Center strip between lanes: "Same data. Same images in train, validation and test."
```

## F12. Distill-FusionNet architecture (accent: SKY + PINK)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab deep sky blue (#0077B6), boxes sky blue and baby pink, white, one light yellow box.
Title tab: "Distill-FusionNet (as released)".
Flow: "Images" -> "Teacher: EfficientNet-B0" -> "Soft targets (temperature T = 2)" -> "Student CNN" and in parallel "Hard labels" -> "Loss = alpha x KL + (1 - alpha) x cross-entropy, alpha = 0.5" -> "Distilled student".
Side note: "Student in released notebook: 10,967 parameters (CNN3). Paper text states 105,344 parameters (CNN4)."
```

## F13. Overall pipeline of the lung study (accent: TEAL-FREE: DEEP BLUE + MINT)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: five numbered panel tabs in dark blue (#0A2F6B), panels pale blue, mint highlight boxes. Do not use teal or purple as the main color.
Five numbered panels, like a full workflow:
1 "Input lung images": four sources LC25000, IQ-OTHNCCD, Maleki CT, Kaggle chest CT (17,461 images).
2 "Data preparation": "Duplicate check", "Resize and normalize", "Standardize features (training statistics)".
3 "Dataset split": "Stratified 35/35/30", "Seeds 42, 70, 165", "Tune on validation (60 configs)".
4 "Learning": three feature sources (ResNet-50, EfficientNet-B0, DenseNet-121), a box "Closed-form learning: beta = (K/C + c1 I)^-1 Y", and the eight heads list with RFRKM-final starred.
5 "Final model and analysis": "RFRKM-final", "Metrics: accuracy, F1, MCC, AUC", "Holm, Friedman, Nemenyi", "Comparison with Distill-FusionNet".
```

## F14. Why closed form is cheap (accent: ORANGE + SAND)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab burnt orange (#B5500B), boxes sand, peach, cream, one dark-green result box.
Title tab: "Gradient Training vs Closed Form".
Two columns. Left "Distill-FusionNet": "Fine-tune teacher (up to 50 epochs)" -> "Distill student (up to 100 epochs)" -> "GPU needed".
Right "RFRKM": "Extract frozen features once" -> "Tune lambda, sigma on validation" -> "One linear solve".
Do not write any time numbers.
```

Note: data wale charts (accuracy bars, confusion matrix, CD diagram, t-SNE) Gemini se mat banwana, wo main real data se banata hoon. Gemini jo text/number galat likhe use dobara generate karo.
