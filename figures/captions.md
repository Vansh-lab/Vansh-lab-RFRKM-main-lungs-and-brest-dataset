# Figure captions and notes

### F10_heatmap
**Caption:** Heatmap of mean test accuracy (%) for all models over the 14 BI configurations (frozen 3 backbones and fine-tuned 2 backbones, each in robust and paper-style protocols). Columns for BreakHis and Lung are not available. Colour range 65 to 85.

**Files:** figures/F10_heatmap.png, figures/F10_heatmap.pdf (300 dpi)

### F11_boxplots
**Caption:** Distribution of the test accuracy over the 10 outer folds (robust 5x2 CV) for RFRKM-final and the baselines, frozen (three backbones) and fine-tuned (two backbones) features. Boxes: quartiles, line: median. Folds overlap in training data.

**Files:** figures/F11_boxplots.png, figures/F11_boxplots.pdf (300 dpi)

### F12_cd_diagram
**Caption:** Critical-difference diagrams (Nemenyi, alpha 0.05) of the average accuracy rank over the 10 outer folds for RFRKM-final and the seven baselines (rank 1 = best, left). Models connected by a thick bar are not significantly different. Paper-style CD data is in results/stats_cd_data.csv.

**Files:** figures/F12_cd_diagram.png, figures/F12_cd_diagram.pdf (300 dpi)

### F13_time_accuracy
**Caption:** Accuracy (robust 5x2 CV, frozen features) versus fit time (median of 7 timed fits of each model's selected config on 249 samples, one process, single BLAS thread, no other job running; log x axis). Feature extraction and CNN fine-tuning costs are not included.

**Files:** figures/F13_time_accuracy.png, figures/F13_time_accuracy.pdf (300 dpi)

### F14_hyper_sensitivity
**Caption:** Validation accuracy (5-fold CV on the training set, paper-style tuning logs of 5 seeds x 60 sampled configurations) versus log10(C x c1) (top) and log2(sig) (bottom), mean ± std over the sampled configurations that share the x value. Only the product C x c1 matters; for unscaled features sig has almost no effect, for the 1/sqrt(d)-scaled variant it matters.

**Files:** figures/F14_hyper_sensitivity.png, figures/F14_hyper_sensitivity.pdf (300 dpi)

### F15_tsne
**Caption:** t-SNE (perplexity 30, PCA init, seed 0) of standardized BI features (train statistics) for frozen and paper-style fine-tuned backbones; colour = class, marker = train (circle) / test (triangle). BI is a single-modality dataset, so there is no modality colouring (CT vs histopathology needs the Lung data). Fine-tuned train features come from a CNN trained on those images.

**Files:** figures/F15_tsne.png, figures/F15_tsne.pdf (300 dpi)

### F16_score_distribution
**Caption:** Histogram of the RFRKM-final decision score (score_1 - score_0, > 0 means malignant) on the 36 BI test images, paper-style seed 0, frozen features. Scores are not calibrated probabilities.

**Files:** figures/F16_score_distribution.png, figures/F16_score_distribution.pdf (300 dpi)

### F17_reported_vs_ours
**Caption:** BI accuracy: ResQ-paper numbers (hatched grey, labelled reported_in_paper; 5-fold CV with fine-tuned networks) next to our RFRKM-final runs (orange; robust 5x2 CV; frozen and fine-tuned). Protocols differ, so the bars are not a like-for-like comparison. BreakHis and Lung comparisons need data that was not available.

**Files:** figures/F17_reported_vs_ours.png, figures/F17_reported_vs_ours.pdf (300 dpi)

### F18_error_analysis
**Caption:** The BI test images that RFRKM-final (frozen DenseNet-121 features, paper-style, 5 seeds) misclassifies most often (up to 8 shown, most frequent first); 9 of 36 test images were misclassified in at least one seed. Image files are listed in features/BI_densenet121_test_files.csv. No clinical interpretation of the errors is attempted.

**Files:** figures/F18_error_analysis.png, figures/F18_error_analysis.pdf (300 dpi)

### F1_workflow
**Caption:** Workflow of the study: images, CNN features (frozen or fine-tuned on the train part), train-only standardization, optional 1/sqrt(d) scaling, tuned classifier (RFRKM or baseline), single test evaluation. Shows only steps implemented in the code.

**Files:** figures/F1_workflow.png, figures/F1_workflow.pdf (300 dpi)

### F2_rfrkm_formulation
**Caption:** RFRKM formulation: kernel = RBF + linear, closed-form solve for beta, scores as in the original code. The optional 1/sqrt(d) scaling (RFRKM-scaled) is applied to the standardized features before the kernels.

**Files:** figures/F2_rfrkm_formulation.png, figures/F2_rfrkm_formulation.pdf (300 dpi)

### F3_sample_images
**Caption:** First four benign and first four malignant BI training images. BreakHis and Lung (CT vs histopathology) panels are not shown because those datasets were not available.

**Files:** figures/F3_sample_images.png, figures/F3_sample_images.pdf (300 dpi)

### F4_class_distribution
**Caption:** BI class counts: train 124 benign / 125 malignant, test 18 / 18, pooled 142 / 143 (counts from the folders on disk). BreakHis and Lung distributions are not shown (data not available).

**Files:** figures/F4_class_distribution.png, figures/F4_class_distribution.pdf (300 dpi)

### F5_roc
**Caption:** Mean ROC curves over the 10 outer folds (shaded = ±1 std over folds) for RFRKM-final and three baselines chosen for display (SVM-RBF, LogReg, Ridge), frozen features. Legend shows the mean ROC-AUC over folds (from the per-run CSVs). Fine-tuned and paper-style curves are available from results/scores.

**Files:** figures/F5_roc.png, figures/F5_roc.pdf (300 dpi)

### F6_pr
**Caption:** Mean precision-recall curves over the 10 outer folds (shaded = ±1 std over folds) for RFRKM-final and three baselines chosen for display (SVM-RBF, LogReg, Ridge), frozen features. Legend shows the mean average precision over folds (from the per-run CSVs). Fine-tuned and paper-style curves are available from results/scores.

**Files:** figures/F6_pr.png, figures/F6_pr.pdf (300 dpi)

### F7_confusion
**Caption:** Confusion matrices summed over the 10 outer folds (frozen features, robust 5x2 CV): RFRKM-final (top) and the baseline with the highest mean accuracy on that backbone (bottom). Each image is tested 5 times (5 repeats), so counts are 5x the number of images; percentages are row-normalized. ResNet-50 RFRKM-final: TN 559, FP 151, FN 180, TP 535 | ResNet-50 SVM-RBF: TN 556, FP 154, FN 160, TP 555 | EfficientNet-B0 RFRKM-final: TN 558, FP 152, FN 179, TP 536 | EfficientNet-B0 SVM-RBF: TN 557, FP 153, FN 176, TP 539 | DenseNet-121 RFRKM-final: TN 601, FP 109, FN 144, TP 571 | DenseNet-121 SVM-RBF: TN 598, FP 112, FN 145, TP 570

**Files:** figures/F7_confusion.png, figures/F7_confusion.pdf (300 dpi)

### F8_grouped_bars
**Caption:** Accuracy, F1 and ROC-AUC (x100) of RFRKM-final and the seven baselines, frozen features, robust 5x2 CV; bars = mean over 10 folds, whiskers = std. The y axis starts at 60.

**Files:** figures/F8_grouped_bars.png, figures/F8_grouped_bars.pdf (300 dpi)

### F9_radar
**Caption:** Radar chart of ten metrics (percent metrics /100; MCC, ROC-AUC, PR-AUC as is) for the five models with the highest mean accuracy per backbone (among RFRKM-final and the seven baselines), frozen features, robust 5x2 CV. Radial axis starts at 0.5.

**Files:** figures/F9_radar.png, figures/F9_radar.pdf (300 dpi)

### FB10_heatmap
**Caption:** BreakHis mean test accuracy (%): frozen features of three backbones (patient-wise, mean of 5 splits), fine-tuned ResNet-50 (patient-wise split 0, one run) and frozen ResNet-50 with the image-level split (mean of 3 splits, patients overlap: not comparable with the patient-wise columns). Empty cells = not run.

**Files:** figures/FB10_heatmap.png, figures/FB10_heatmap.pdf (300 dpi)

### FB11_boxplots
**Caption:** Spread of the test accuracy over the 20 patient-wise runs (4 magnifications x 5 splits) per model; the spread is dominated by the magnification and by which patients fall into the test split.

**Files:** figures/FB11_boxplots.png, figures/FB11_boxplots.pdf (300 dpi)

### FB12_cd_diagram
**Caption:** Critical-difference diagrams (Nemenyi, alpha 0.05) of the average accuracy rank over 20 patient-wise runs (4 magnifications x 5 splits; the magnifications share patients, so the runs are not independent and the diagram is descriptive).

**Files:** figures/FB12_cd_diagram.png, figures/FB12_cd_diagram.pdf (300 dpi)

### FB13_time_accuracy
**Caption:** Accuracy versus fit time of each model's selected configuration (BreakHis 100X, patient split 0, about 1,290 training images; median of repeated fits in one process with one BLAS thread). Feature extraction and CNN fine-tuning costs are not included.

**Files:** figures/FB13_time_accuracy.png, figures/FB13_time_accuracy.pdf (300 dpi)

### FB14_hyper_sensitivity
**Caption:** Validation accuracy (given patient-wise validation split) versus log10(C x c1) and log2(sig) for the 60 sampled configurations of every run (ResNet-50 frozen features, all magnifications and splits); mean +- std over configurations that share the x value.

**Files:** figures/FB14_hyper_sensitivity.png, figures/FB14_hyper_sensitivity.pdf (300 dpi)

### FB15_tsne
**Caption:** t-SNE (perplexity 30, PCA init, seed 0) of standardized frozen ResNet-50 features for all BreakHis images at 100X and 400X; colour = class. Standardization here uses all images of the magnification (visualisation only, not used for any result). No modality colouring: BreakHis is histopathology only.

**Files:** figures/FB15_tsne.png, figures/FB15_tsne.pdf (300 dpi)

### FB16_score_distribution
**Caption:** Decision-score histograms of RFRKM-final on the test images of BreakHis 100X, patient-wise split 0, frozen features. Scores are not calibrated probabilities.

**Files:** figures/FB16_score_distribution.png, figures/FB16_score_distribution.pdf (300 dpi)

### FB17_reported_vs_ours
**Caption:** BreakHis accuracy: ResQ-paper numbers (hatched grey, label reported_in_paper; Table 4 = patient-wise split, Table 2 = random image-level split, fine-tuned networks, their own splits) next to our RFRKM-final on frozen ResNet-50 features (orange; patient-wise: our patient split, 5 splits; image-level: 3 random splits). Different splits and training, not like-for-like.

**Files:** figures/FB17_reported_vs_ours.png, figures/FB17_reported_vs_ours.pdf (300 dpi)

### FB18_error_analysis
**Caption:** The eight test images misclassified by RFRKM-final with the largest |score| (BreakHis 100X, patient-wise split 0, frozen ResNet-50 features); 55 of 406 test images are misclassified in this run. File names/patients are in the title. No clinical interpretation is attempted.

**Files:** figures/FB18_error_analysis.png, figures/FB18_error_analysis.pdf (300 dpi)

### FB3_sample_images
**Caption:** One benign and one malignant BreakHis image per magnification (first image in the index order), with patient ID. CT-vs-histopathology modality panels belong to the Lung data (not available).

**Files:** figures/FB3_sample_images.png, figures/FB3_sample_images.pdf (300 dpi)

### FB4_class_distribution
**Caption:** Left: BreakHis images per class and magnification. Right: patients per class in the three splits of patient-wise split 0 (60/20/20 % of the 82 patients, stratified by class; no patient is shared between splits).

**Files:** figures/FB4_class_distribution.png, figures/FB4_class_distribution.pdf (300 dpi)

### FB5_roc
**Caption:** Mean ROC curves over all 20 runs (4 magnifications x 5 patient-wise splits; shaded = +-1 std) for RFRKM-final and the three baselines with the highest mean accuracy on that backbone. Legend: mean ROC-AUC. Runs of different magnifications share patients.

**Files:** figures/FB5_roc.png, figures/FB5_roc.pdf (300 dpi)

### FB6_pr
**Caption:** Mean precision-recall curves over all 20 runs (4 magnifications x 5 patient-wise splits; shaded = +-1 std) for RFRKM-final and the three baselines with the highest mean accuracy on that backbone. Legend: mean average precision. Runs of different magnifications share patients.

**Files:** figures/FB6_pr.png, figures/FB6_pr.pdf (300 dpi)

### FB7_confusion
**Caption:** Confusion matrices summed over all 20 patient-wise runs (4 magnifications x 5 splits; test images of different runs overlap), frozen features: RFRKM-final (top) and the baseline with the highest mean accuracy (bottom). ResNet-50 RFRKM-final: TN 1975, FP 554, FN 629, TP 4733 | ResNet-50 RVFL: TN 1925, FP 604, FN 489, TP 4873 | EfficientNet-B0 RFRKM-final: TN 1915, FP 614, FN 727, TP 4635 | EfficientNet-B0 SVM-RBF: TN 1773, FP 756, FN 448, TP 4914 | DenseNet-121 RFRKM-final: TN 2066, FP 463, FN 384, TP 4978 | DenseNet-121 Ridge: TN 1969, FP 560, FN 304, TP 5058

**Files:** figures/FB7_confusion.png, figures/FB7_confusion.pdf (300 dpi)

### FB8_grouped_bars
**Caption:** Accuracy, F1 and ROC-AUC (x100) of RFRKM-final and the baselines, frozen features, patient-wise protocol; mean over 20 runs (4 magnifications x 5 splits), whiskers = std (dominated by magnification and patient-split differences). Axis starts at 60.

**Files:** figures/FB8_grouped_bars.png, figures/FB8_grouped_bars.pdf (300 dpi)

### FB9_radar
**Caption:** Ten metrics (percent metrics /100) of the five models with the highest mean accuracy per backbone, frozen features, patient-wise protocol (mean over 20 runs). Radial axis starts at 0.5.

**Files:** figures/FB9_radar.png, figures/FB9_radar.pdf (300 dpi)

### FL1_lung_grouped_bars
Lung, frozen features, own 35/35/30 split: test error (100 - accuracy, %) of RFRKM-final and the seven baselines; bars = mean over the three seeds, whiskers = std over seeds, bars start at 0. One test image is 0.019 percentage points.

**Files:** figures/FL1_lung_grouped_bars.png, figures/FL1_lung_grouped_bars.pdf (300 dpi)

### FL2_lung_reported_vs_ours
Lung accuracy: numbers reported in the Distill-FusionNet notebooks/paper (squares; fully trained or distilled networks on the notebooks' split) next to our frozen-feature RFRKM-final (circles; our own 35/35/30 split, mean over three seeds). Different protocols, not comparable. The x axis does not start at 0.

**Files:** figures/FL2_lung_reported_vs_ours.png, figures/FL2_lung_reported_vs_ours.pdf (300 dpi)

### FL3_lung_cd_diagram
Lung, frozen features: average accuracy rank of RFRKM-final and the seven baselines over the 9 (seed x backbone) blocks (rank 1 = best, right). Blocks are not independent (shared images, overlapping training data), so the Nemenyi bar is indicative.

**Files:** figures/FL3_lung_cd_diagram.png, figures/FL3_lung_cd_diagram.pdf (300 dpi)


## FC1_method_comparison
Pipeline comparison. RFRKM (ours): frozen ImageNet backbone -> standardize and 1/sqrt(d) scale -> closed-form kernel head (fit in 0.02-0.04s). ResQ: fine-tuned ResNet -> 1-qubit variational quantum circuit. Distill-FusionNet: fine-tuned EfficientNet-B0 teacher -> knowledge distillation -> lightweight student CNN (~11K params) with Grad-CAM++. ResQ and Distill-FusionNet backbones are trained end to end; RFRKM backbone is frozen, so the numbers are not directly comparable.
