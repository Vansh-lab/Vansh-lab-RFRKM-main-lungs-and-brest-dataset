# Figures from the final paper

Exported directly from `deliverables/final_paper.docx` by `sync_final_paper.py`.

## Figure 1

![Fig. 1. Overview of the study. BreakHis and BI images go through a patient-wise split with a duplicate check, are turned into features (frozen or fine-tuned convolutional networks, their fusion, or Phikon-v2), standardised with training statistics, and classified by RFRKM or by seven standard classifiers tuned on validation data; each run is tested once. ResQ-50 and ResNet-50 are trained end to end on the same splits.](figure-01.png)

Fig. 1. Overview of the study. BreakHis and BI images go through a patient-wise split with a duplicate check, are turned into features (frozen or fine-tuned convolutional networks, their fusion, or Phikon-v2), standardised with training statistics, and classified by RFRKM or by seven standard classifiers tuned on validation data; each run is tested once. ResQ-50 and ResNet-50 are trained end to end on the same splits.

## Figure 2

![Fig. 2. The RFRKM head. Standardised features are optionally scaled by 1/√d (RFRKM-scaled), a sum of an RBF kernel and a linear kernel is formed, and the dual weights follow from one linear solve. Only λ = C c1 matters. RFRKM-final picks RFRKM or RFRKM-scaled on validation data.](figure-02.png)

Fig. 2. The RFRKM head. Standardised features are optionally scaled by 1/√d (RFRKM-scaled), a sum of an RBF kernel and a linear kernel is formed, and the dual weights follow from one linear solve. Only λ = C c1 matters. RFRKM-final picks RFRKM or RFRKM-scaled on validation data.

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

![Fig. 9. Statistical analysis: pooled paired bootstrap of the accuracy difference, exact McNemar test and Holm correction within each table.](figure-09.png)

Fig. 9. Statistical analysis: pooled paired bootstrap of the accuracy difference, exact McNemar test and Holm correction within each table.

## Figure 10

![Fig. 10. Test accuracy by magnification for the methods listed in Table 5. Each panel uses only the values reported in its source table; higher is better.](figure-10.png)

Fig. 10. Test accuracy by magnification for the methods listed in Table 5. Each panel uses only the values reported in its source table; higher is better.

## Figure 11

![Fig. 11. Mean test accuracy for the ranked rows reported in Tables 3, 4, 6 and 7. Panels show the four reported dataset–feature settings; blank or unranked variants are not inferred.](figure-11.png)

Fig. 11. Mean test accuracy for the ranked rows reported in Tables 3, 4, 6 and 7. Panels show the four reported dataset–feature settings; blank or unranked variants are not inferred.

## Figure 12

![Fig. 12. Paired accuracy difference, RFRKM-final minus each comparator, with the 95% intervals reported in Tables 3, 4, 6 and 7. Positive values favour RFRKM-final; intervals crossing zero are inconclusive.](figure-12.png)

Fig. 12. Paired accuracy difference, RFRKM-final minus each comparator, with the 95% intervals reported in Tables 3, 4, 6 and 7. Positive values favour RFRKM-final; intervals crossing zero are inconclusive.

## Figure 13

![Fig. 13. Mean ROC-AUC for the ranked rows of Tables 3, 4, 6 and 7. These are table-reported per-run means, not pooled ROC curves.](figure-13.png)

Fig. 13. Mean ROC-AUC for the ranked rows of Tables 3, 4, 6 and 7. These are table-reported per-run means, not pooled ROC curves.

## Figure 14

![Fig. 14. Sensitivity and specificity reported for the ranked rows of Tables 3, 4, 6 and 7. Cell values are percentages; rows follow each source table.](figure-14.png)

Fig. 14. Sensitivity and specificity reported for the ranked rows of Tables 3, 4, 6 and 7. Cell values are percentages; rows follow each source table.

## Figure 15

![Fig. 15. Validation accuracy against test accuracy for each feature variant in Table 8. Numeric labels follow table row order; the dashed line marks equal validation and test accuracy.](figure-15.png)

Fig. 15. Validation accuracy against test accuracy for each feature variant in Table 8. Numeric labels follow table row order; the dashed line marks equal validation and test accuracy.

## Figure 16

![Fig. 16. t-SNE of Phikon-v2 features (after PCA to 50 dimensions): BreakHis by class and by magnification, and BI by class. Classes are not cleanly separated in two dimensions, which fits the moderate accuracies.](figure-16.png)

Fig. 16. t-SNE of Phikon-v2 features (after PCA to 50 dimensions): BreakHis by class and by magnification, and BI by class. Classes are not cleanly separated in two dimensions, which fits the moderate accuracies.

## Figure 17

![Fig. 17. (a) Fit time against inference time for the models of Table 11 (log scales). (b) Accuracy rank of the RFRKM family across the three backbones of Table 9; lower rank is better.](figure-17.png)

Fig. 17. (a) Fit time against inference time for the models of Table 11 (log scales). (b) Accuracy rank of the RFRKM family across the three backbones of Table 9; lower rank is better.

## Figure 18

![Fig. 18. ResQ-50 and the RFRKM head side by side. ResQ-50 trains the whole network with back-propagation and the parameter-shift rule through a one-qubit circuit; the RFRKM head is fitted by one linear solve on features.](figure-18.png)

Fig. 18. ResQ-50 and the RFRKM head side by side. ResQ-50 trains the whole network with back-propagation and the parameter-shift rule through a one-qubit circuit; the RFRKM head is fitted by one linear solve on features.
