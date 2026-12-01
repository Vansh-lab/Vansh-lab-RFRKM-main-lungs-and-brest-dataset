# Figure Checklist — R1 to R19

| ID | File | Data Source | Style OK | Caption / Description | Paper Section |
|----|------|-------------|----------|-----------------------|---------------|
| R1 | figures/R1_pipeline.png | N/A (diagram) | OK | RFRKM pipeline overview: dataset → split → preprocess → backbone → RFRKM → evaluation | Methods |
| R2 | figures/R2_architectures.png | N/A (diagram) | OK | Frozen backbone+RFRKM (a) vs fine-tuned backbone+linear head (b) | Methods |
| R3 | figures/R3_closed_form.png | N/A (diagram) | OK | RFRKM closed-form K=RBF+XX^T, β=(K/C+c1 I)^-1 Y vs iterative methods | Methods |
| R4 | figures/R4_breakhis_mag.png | results/BreakHis_summary.csv | OK | BreakHis per-magnification bars (40X/100X/200X/400X), 3 backbones, RFRKM-final, patient protocol | Results |
| R5 | figures/R5_samples.png | BI images + BreakHis (placeholder if not found) | OK | Sample images: BreakHis benign/malignant × 4 mags + BI benign/malignant. Seed 42, not cherry-picked | Datasets |
| R6 | figures/R6_predictions.png | features/BI_densenet121_{train,test}.npy, results/BI_paper_densenet121.csv | OK | First 12 BI test images, RFRKM vs SVM-RBF predictions (OK/WRONG). Not cherry-picked | Results |
| R7 | figures/R7_loss_curves.png | results/finetune_log_{resnet50,densenet121}_paper_seed0.csv | OK (analog) | Loss curves for fine-tuned baselines only; RFRKM has no loss curve (closed-form). See SKIPPED.md | Methods |
| R8 | figures/R8_framework.png | N/A (diagram) | OK | End-to-end framework, numbered circles 1-5: input→preprocess→split→RFRKM fit→predict | Methods |
| R9 | figures/R9_preprocessing.png | Lung image files | OK | Original vs preprocessed lung images (5 cancerous + 5 non-cancerous), resize 256→crop 224→normalise | Methods |
| R10 | figures/R10_architecture.png | N/A (diagram) | OK | RFRKM architecture: backbone blocks → features → kernel → β → score → class | Methods |
| R11 | figures/R11_framework.png | N/A (diagram) | OK | Training framework 3-track: train (closed-form fit), val (hyperpar.), test (once, final report) | Methods |
| R12 | figures/R12_confusion.png | results/Lung_frozen_densenet121.csv, results/Lung_rfrkm_choice.csv | OK | Confusion matrices Lung RFRKM-final, DenseNet-121, 3 seeds. Counts + sensitivity/specificity | Results |
| R13 | figures/R13_tsne.png | features/BI_densenet121_train.npy | OK | t-SNE DenseNet-121 features (BI train, up to 500 points, seed 42). (a) class, (b) centroid distance | Results |
| R14 | figures/R14_saliency.png | Lung/BI images, torchvision DenseNet-121 | OK (partial — torch available) | Gradient saliency overlay, 4 rows (non-cancer CT/histo, cancer CT/histo). Explanation only. | Discussion |
| R15 | figures/R15_interface.png | results/timing_models.csv, results/Lung_summary.csv | OK | Inference interface mock-up with real RFRKM predictions and timing (DenseNet-121, Lung) | Discussion |
| R16 | figures/R16_backbone_bars.png | results/BI_summary.csv | OK | Backbone comparison bars: Acc, F1, MCC, Specificity (2×2), RFRKM-final, BI paper protocol | Results |
| R17 | figures/R17_efficiency.png | results/timing_models.csv, results/BI_summary.csv | OK | Accuracy vs fit-time and vs parameters (log), 10 models, RFRKM-final highlighted red | Results |
| R18 | figures/R18_comparison.png | results/BI_paper_reported.csv, results/BI_summary.csv | OK | Reported-in-papers (a) vs our-run (b) horizontal bars. Protocol differs — not directly comparable | Results |
| R19 | figures/R19_sensitivity.png | results/tuning_BI_paper_resnet50.csv | OK (panel d placeholder) | Sensitivity: (a) C×σ val_acc heatmap, (b) val_AUC heatmap, (c) C×c1 effect, (d) SKIPPED — see SKIPPED.md | Appendix |
