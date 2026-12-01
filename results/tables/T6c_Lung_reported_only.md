### T6c_Lung_reported_only: Lung: paper-reported and notebook-output numbers (separate labels); our run not performed

| label | item_or_model | value (% unless stated) | pdf_page | our_run |
|---|---|---|---|---|
| reported_in_paper | unseen-test accuracy of the final distilled student (%) | 99.58 | 1 | [PENDING: dataset not run] |
| reported_in_paper | test sensitivity (%) | 99.6 | 1 | [PENDING: dataset not run] |
| reported_in_paper | test specificity (%) | 99.55 | 1 | [PENDING: dataset not run] |
| reported_in_paper | validation AUC of the selected configuration (%) | 99.92 | 1 | [PENDING: dataset not run] |
| reported_in_paper | student scale (million parameters) | 0.105 | 15 | [PENDING: dataset not run] |
| reported_in_paper | split stated: train/val/test = 70/15/15 % |  | 4 | [PENDING: dataset not run] |
| reported_in_paper | seeds stated: 42, 70, 165 |  | 8 | [PENDING: dataset not run] |
| notebook_output | EfficientNetB2 (01) | 99.75 |  | [PENDING: dataset not run] |
| notebook_output | ResNet50 (01) | 99.08 |  | [PENDING: dataset not run] |
| notebook_output | VGG16 (01) | 92.21 |  | [PENDING: dataset not run] |
| notebook_output | DenseNet121 (01) | 98.95 |  | [PENDING: dataset not run] |
| notebook_output | EfficientNetB0 (01) | 99.71 |  | [PENDING: dataset not run] |
| notebook_output | CNN1 (02) | 97.38 |  | [PENDING: dataset not run] |
| notebook_output | CNN2 (02) | 96.26 |  | [PENDING: dataset not run] |
| notebook_output | CNN3 (02) | 98.64 |  | [PENDING: dataset not run] |
| notebook_output | CNN4 (02) | 98.72 |  | [PENDING: dataset not run] |
| notebook_output | CNN5 (02) | 99.26 |  | [PENDING: dataset not run] |
| notebook_output | KD-CNN3 student (03) | 98.89 |  | [PENDING: dataset not run] |

**Takeaway:** Reported / notebook numbers only (test accuracy 92.21 to 99.75 for fine-tuned CNNs in the notebooks); no RFRKM Lung result exists.

*Notes:* The notebooks use a 35/35/30 split while the paper states 70/15/15; the paper's 99.58 and the notebook outputs are different protocols and are not mixed.
