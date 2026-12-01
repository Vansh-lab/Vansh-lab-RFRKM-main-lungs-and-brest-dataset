### TL2_Lung_reported_vs_ours: Lung: reported numbers (Distill-FusionNet notebooks and paper, their split and fully trained/distilled CNNs) vs our frozen-feature RFRKM-final (our split). Not like-for-like.

| label | source | model | test accuracy (%) | F1 (%) | AUC |
|---|---|---|---|---|---|
| notebook_output | 01 parent (fine-tuned ImageNet CNNs) | EfficientNetB2 | 99.75 | 99.75 | 0.9996 |
| notebook_output | 01 parent (fine-tuned ImageNet CNNs) | ResNet50 | 99.08 | 99.08 | 0.9996 |
| notebook_output | 01 parent (fine-tuned ImageNet CNNs) | VGG16 | 92.21 | 91.97 | 0.9715 |
| notebook_output | 01 parent (fine-tuned ImageNet CNNs) | DenseNet121 | 98.95 | 98.95 | 0.9996 |
| notebook_output | 01 parent (fine-tuned ImageNet CNNs) | EfficientNetB0 | 99.71 | 99.71 | 0.9996 |
| notebook_output | 02 students CNN1-CNN5 (no distillation) | CNN1 | 97.38 | 97.39 | 0.9968 |
| notebook_output | 02 students CNN1-CNN5 (no distillation) | CNN2 | 96.26 | 96.26 | 0.9956 |
| notebook_output | 02 students CNN1-CNN5 (no distillation) | CNN3 | 98.64 | 98.64 | 0.9983 |
| notebook_output | 02 students CNN1-CNN5 (no distillation) | CNN4 | 98.72 | 98.72 | 0.9992 |
| notebook_output | 02 students CNN1-CNN5 (no distillation) | CNN5 | 99.26 | 99.26 | 0.9991 |
| notebook_output | 03 KD CNN3 (T=2, alpha=0.5) | KD-CNN3 student | 98.89 | 98.89 | 0.9983 |
| reported_in_paper | Distill-FusionNet PDF p1 | unseen-test accuracy of the final distilled student (%) | 99.58 |  |  |
| reported_in_paper | Distill-FusionNet PDF p1 | test sensitivity (%) | 99.60 |  |  |
| reported_in_paper | Distill-FusionNet PDF p1 | test specificity (%) | 99.55 |  |  |
| reported_in_paper | Distill-FusionNet PDF p1 | validation AUC of the selected configuration (%) | 99.92 |  |  |
| reported_in_paper | Distill-FusionNet PDF p15 | student scale (million parameters) | 0.10 |  |  |
| our_run | this paper (frozen features, own split, 3 seeds) | RFRKM-final, frozen ResNet-50 | 99.86 | 99.89 | 1.0000 |
| our_run | this paper (frozen features, own split, 3 seeds) | RFRKM-final, frozen EfficientNet-B0 | 99.88 | 99.91 | 1.0000 |
| our_run | this paper (frozen features, own split, 3 seeds) | RFRKM-final, frozen DenseNet-121 | 99.91 | 99.93 | 1.0000 |

**Takeaway:** The notebook-01 CNNs reach 92.21-99.75% on the notebooks' split; our frozen-feature RFRKM-final reaches 99.86-99.91% on our own split. Different splits and test images, so the two blocks are not comparable.

*Notes:* Labels: notebook_output = printed in the repo notebooks; reported_in_paper = stated in the PDF; our_run = this study.
