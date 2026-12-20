# Lung paper (6 heads): sirf yeh 5 diagrams Gemini se dobara banwane hain
Baaki diagrams (F2, F3, F4, F6, F7, F10, F11, F12, F14) me head-count ya classifier ka koi text nahi hai, unhe same rehne do.
Har code box seedha copy-paste karo, style block already joda hua hai, har diagram ka accent colour alag hai.
Image banne ke baad bhej do, mai paper me laga dunga (F1 = g01, F5 = g05, F8 = g08, F9 = g09, F13 = g13).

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
Method card: neural-network icon, box text "Frozen deep features + closed-form RFRKM head, compared with 5 standard classifiers and Distill-FusionNet on identical splits".
Findings card, three small boxes: "RFRKM-final: 99.86 to 99.91% test accuracy", "First of 6 heads on every backbone; significantly better than 4 of the other 5 (Holm-corrected)", "8% of test images have exact duplicates in train or validation".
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
All three arrows go into a box "Six classifier heads".
```

## F8. Six heads compared (accent: VIOLET + PINK)

```
Clean journal-style scientific diagram, flat vector look, 16:9 wide, pure white background, generous margins.
Rounded rectangles with thin colored outlines and soft pastel fills, one dark rounded title tab at the top-left of each panel.
Simple flat icons only (no photos, no 3D, no shadows, no gradients except very subtle). Thin dark-grey arrows with small arrowheads.
Font: clean sans-serif (Arial/Helvetica style), large and readable at A4 half-page width, text must be spelled exactly as given, no extra words, no watermark, no decorative clutter.
Keep every label exactly as written. Do not invent numbers.

Palette: title tab dark violet (#4B2A8C), boxes lavender, pink, light grey; star on RFRKM-final.
Title tab: "Classifier Heads on Identical Features".
Grid of 6 rounded boxes in 2 rows of 3: "RFRKM-final (star)", "Ridge", "RVFL", "Random Forest", "Logistic regression", "KNN".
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
Second branch: "Friedman test" -> "Nemenyi critical difference (CD = 2.51)".
Small box: "RFRKM-final vs KNN: Holm p = 0.059, not significant".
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
4 "Learning": three feature sources (ResNet-50, EfficientNet-B0, DenseNet-121), a box "Closed-form learning: beta = (K/C + c1 I)^-1 Y", and the six heads list (RFRKM-final starred, KNN, RVFL, Logistic regression, Ridge, Random Forest).
5 "Final model and analysis": "RFRKM-final", "Metrics: accuracy, F1, MCC, AUC", "Holm, Friedman, Nemenyi", "Comparison with Distill-FusionNet".
```
