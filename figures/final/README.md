# Figures from the final paper

Exported directly from `deliverables/final_paper.docx` by `sync_final_paper.py`.

## Figure 1

![Fig. 1. Overview of the study. BreakHis and BI images go through a patient-wise split with a duplicate check, are turned into features (frozen or fine-tuned convolutional networks, their fusion, or Phikon-v2), standardised with training statistics, and classified by RFRKM or by seven standard classifiers tuned on validation data; each run is tested once. ResQ-50 and ResNet-50 are trained end to end on the same splits.](figure-01.png)

Fig. 1. Overview of the study. BreakHis and BI images go through a patient-wise split with a duplicate check, are turned into features (frozen or fine-tuned convolutional networks, their fusion, or Phikon-v2), standardised with training statistics, and classified by RFRKM or by seven standard classifiers tuned on validation data; each run is tested once. ResQ-50 and ResNet-50 are trained end to end on the same splits.

## Figure 2

![Fig. 2. The RFRKM head. Standardised features are optionally scaled by 1/d (RFRKM-scaled), a sum of an RBF kernel and a linear kernel is formed, and the dual weights follow from one linear solve. Only λ=C c1 matters. RFRKM-final picks RFRKM or RFRKM-scaled on validation data.](figure-02.png)

Fig. 2. The RFRKM head. Standardised features are optionally scaled by 1/d (RFRKM-scaled), a sum of an RBF kernel and a linear kernel is formed, and the dual weights follow from one linear solve. Only λ=C c1 matters. RFRKM-final picks RFRKM or RFRKM-scaled on validation data.

## Figure 3

![Fig. 3. Rule for choosing between RFRKM and RFRKM-scaled (RFRKM-final), using validation data only.](figure-03.png)

Fig. 3. Rule for choosing between RFRKM and RFRKM-scaled (RFRKM-final), using validation data only.

## Figure 4

![Fig. 4. Example BreakHis images at the four magnifications: benign adenosis (top) and malignant ductal carcinoma (bottom).](figure-04.png)

Fig. 4. Example BreakHis images at the four magnifications: benign adenosis (top) and malignant ductal carcinoma (bottom).

## Figure 5

![Fig. 5. Evaluation protocol on BI: stratified 5-fold cross-validation; in each round four folds form the training and validation data (20% held out for validation, 60 configurations tuned), and the remaining fold is evaluated once.](figure-05.png)

Fig. 5. Evaluation protocol on BI: stratified 5-fold cross-validation; in each round four folds form the training and validation data (20% held out for validation, 60 configurations tuned), and the remaining fold is evaluated once.

## Figure 6

![Fig. 6. Duplicated patient 14-13412. The same 123 images are stored in the ductal-carcinoma and the lobular-carcinoma folder (example pair shown). A patient-wise split can then place one copy in training or validation and the other in test. We remove the test copies from all results.](figure-06.png)

Fig. 6. Duplicated patient 14-13412. The same 123 images are stored in the ductal-carcinoma and the lobular-carcinoma folder (example pair shown). A patient-wise split can then place one copy in training or validation and the other in test. We remove the test copies from all results.

## Figure 7

![Fig. 7. Patient-wise split of BreakHis with the duplicate check. Patient 14-13412 is stored in two folders; test copies are removed from all results.](figure-07.png)

Fig. 7. Patient-wise split of BreakHis with the duplicate check. Patient 14-13412 is stored in two folders; test copies are removed from all results.

## Figure 8

![Fig. 8. Feature variants. Three of them (fine-tuned ResNet-50, fine-tuned DenseNet-121 and frozen EfficientNet-B0) are fused into the headline setting. Every variant is given to RFRKM and to the standard classifiers.](figure-08.png)

Fig. 8. Feature variants. Three of them (fine-tuned ResNet-50, fine-tuned DenseNet-121 and frozen EfficientNet-B0) are fused into the headline setting. Every variant is given to RFRKM and to the standard classifiers.

## Figure 9

![Fig. 9. Statistical analysis: pooled paired bootstrap, exact McNemar test and Holm correction.](figure-09.png)

Fig. 9. Statistical analysis: pooled paired bootstrap, exact McNemar test and Holm correction.

## Figure 10

![Fig. 10. ResQ-50 and the RFRKM head side by side. ResQ-50 trains the whole network with back-propagation and the parameter-shift rule through a one-qubit circuit; the RFRKM head is fitted by one linear solve on features.](figure-10.png)

Fig. 10. ResQ-50 and the RFRKM head side by side. ResQ-50 trains the whole network with back-propagation and the parameter-shift rule through a one-qubit circuit; the RFRKM head is fitted by one linear solve on features.

## Figure 11

![Fig. 11. Mean test accuracy per magnification on BreakHis (5 patient-wise splits), RFRKM-final and the standard classifiers, for fused convolutional features and Phikon-v2 features.](figure-11.png)

Fig. 11. Mean test accuracy per magnification on BreakHis (5 patient-wise splits), RFRKM-final and the standard classifiers, for fused convolutional features and Phikon-v2 features.

## Figure 12

![Fig. 12. Mean test accuracy (%) of every model in the five settings. ResQ-50 and ResNet-50 do not use our features, so they appear only in the fused-convolutional columns.](figure-12.png)

Fig. 12. Mean test accuracy (%) of every model in the five settings. ResQ-50 and ResNet-50 do not use our features, so they appear only in the fused-convolutional columns.

## Figure 13

![Fig. 13. Paired accuracy difference RFRKM-final minus each model (points, 95% bootstrap interval) in the five settings. Values to the right of zero mean RFRKM-final is more accurate (red); to the left the other model is (blue). Arrows mark intervals outside the axis range.](figure-13.png)

Fig. 13. Paired accuracy difference RFRKM-final minus each model (points, 95% bootstrap interval) in the five settings. Values to the right of zero mean RFRKM-final is more accurate (red); to the left the other model is (blue). Arrows mark intervals outside the axis range.

## Figure 14

![Fig. 14. ROC curves in three settings, pooled over all runs. Pooled AUC differs from the mean of per-run AUC in the tables.](figure-14.png)

Fig. 14. ROC curves in three settings, pooled over all runs. Pooled AUC differs from the mean of per-run AUC in the tables.

## Figure 15

![Fig. 15. Confusion matrices, pooled over runs: RFRKM-final on fused convolutional features, ResQ-50 (our re-run), and RFRKM-final on Phikon-v2 features, per magnification and pooled.](figure-15.png)

Fig. 15. Confusion matrices, pooled over runs: RFRKM-final on fused convolutional features, ResQ-50 (our re-run), and RFRKM-final on Phikon-v2 features, per magnification and pooled.

## Figure 16

![Fig. 16. Validation accuracy against test accuracy of RFRKM-final for the ten feature variants. Points below the diagonal are optimistic on validation data; the variant is chosen by validation accuracy only.](figure-16.png)

Fig. 16. Validation accuracy against test accuracy of RFRKM-final for the ten feature variants. Points below the diagonal are optimistic on validation data; the variant is chosen by validation accuracy only.

## Figure 17

![Fig. 17. t-SNE of Phikon-v2 features (after PCA to 50 dimensions): BreakHis by class and by magnification, and BI by class. Classes are not cleanly separated in two dimensions, which fits the moderate accuracies.](figure-17.png)

Fig. 17. t-SNE of Phikon-v2 features (after PCA to 50 dimensions): BreakHis by class and by magnification, and BI by class. Classes are not cleanly separated in two dimensions, which fits the moderate accuracies.

## Figure 18

![Fig. 18. (a) BI test accuracy against median fit time. (b) Validation accuracy of RFRKM and RFRKM-scaled on BreakHis (Phikon-v2 features) against λ=C c1; line is the mean and band the interquartile range over all tried configurations and runs.](figure-18.png)

Fig. 18. (a) BI test accuracy against median fit time. (b) Validation accuracy of RFRKM and RFRKM-scaled on BreakHis (Phikon-v2 features) against λ=C c1; line is the mean and band the interquartile range over all tried configurations and runs.
