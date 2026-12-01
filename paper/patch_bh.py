"""One-off patch: put BreakHis into main_template.tex (all numbers via @@bh...@@ placeholders resolved from results/*.csv). Run once."""
import re, os
HERE = os.path.dirname(os.path.abspath(__file__)); fp = f"{HERE}/main_template.tex"
L = open(fp, encoding="utf-8").read().split("\n")
def find(sub, start=0):
    for i in range(start, len(L)):
        if sub in L[i]: return i
    raise KeyError(sub)

# ---------------- abstract ----------------
i = find("Random feature-driven restricted kernel machines (RFRKM) were proposed")
L[i] = r"""Random feature-driven restricted kernel machines (RFRKM) were proposed for hyperspectral image classification, and their behaviour on features of medical images has not been examined. We study the public RFRKM implementation as a closed-form classification head on features of convolutional networks (ResNet-50, EfficientNet-B0, DenseNet-121; frozen or fine-tuned) for benign-versus-malignant breast histology: Bioimaging2015 (BI, 285 images) and BreakHis (7{,}909 images, 82 patients, four magnifications). RFRKM and seven standard baselines receive identical features, splits and 60 tuning configurations; tuning uses training or validation data only and the test set is used once per run. BI is evaluated with the given 249/36 split and with a 5$\times$2 repeated cross-validation that repeats fine-tuning inside every fold; BreakHis is evaluated with a patient-wise 3:1:1 split in which no patient is shared between training, validation and test (five splits), and separately with a random image-level split. We also show that only the product $Cc_1$ of two regularisation parameters matters and that, on standardized features with more than 1000 dimensions, the linear kernel term dominates the RBF term; this motivates a $1/\sqrt{d}$-scaled variant chosen against the original on validation data only. On BI with frozen DenseNet-121 features RFRKM reaches @@accm|frozen|robust|densenet121|RFRKM-final@@\% accuracy, statistically tied with the best baseline SVM-RBF. On BreakHis (patient-wise, frozen features) its mean accuracy is @@bhaccm|patient|densenet121|RFRKM-final@@\% with DenseNet-121 (best baseline @@bhbest|patient|densenet121@@: @@bhbestacc|patient|densenet121@@\%), @@bhaccm|patient|resnet50|RFRKM-final@@\% with ResNet-50 and @@bhaccm|patient|efficientnet_b0|RFRKM-final@@\% with EfficientNet-B0; it is never significantly better than the best baseline, and it ranks @@bhpos|patient|efficientnet_b0@@ of 8 on EfficientNet-B0. RFRKM fits 249 samples in under a second without back-propagation. Lung-cancer experiments could not be run because the supplied images were a different dataset."""

# ---------------- introduction ----------------
i = find("\\item A leakage-controlled evaluation of RFRKM and seven baselines")
L[i] = r"\item A leakage-controlled evaluation of RFRKM and seven baselines on three frozen ImageNet backbones and on fine-tuned backbones, on BI (paper-style split with five seeds, and a nested 5$\times$2 repeated cross-validation in which the CNN fine-tuning itself is repeated inside every fold) and on BreakHis (patient-wise split with zero patient overlap, five splits, four magnifications; a random image-level protocol is reported separately)."
i = find("The results are mixed, and we report them as such")
L[i] = r"The results are mixed, and we report them as such: RFRKM is competitive and sometimes first by mean accuracy (for example with frozen DenseNet-121 features on both datasets), but it is not significantly better than the best baseline anywhere, it is below several baselines on EfficientNet-B0 features of BreakHis, and in the paper-style protocol on BI with only 36 test images it ranks in the lower half. A lung-cancer dataset was part of the study design but the images we received were a different dataset, so no lung experiment was run; the text marks this."

# ---------------- datasets ----------------
i = find("\\textbf{Bioimaging2015 (BI)} consists of")
L[i] = r"""\textbf{Bioimaging2015 (BI)} consists of 285 H\&E breast histology images of $2048\times1536$ pixels with two classes (benign and malignant). The folders we used contain 249 training images (124 benign, 125 malignant) and 36 test images (18 per class); there is no validation split. \textbf{BreakHis} \cite{spanhol2016} contains 7{,}909 images of 82 patients (24 benign, 58 malignant; every patient has a single class) at four magnifications (40$\times$, 100$\times$, 200$\times$, 400$\times$). The patient is read from the file name (\texttt{SOB\_<type>\_<subtype>-<year>-<slide>-<mag>-<n>.png}); we build, for each of five seeds, a patient-wise split with about 60\%/20\%/20\% of the \emph{patients} for training/validation/test (stratified by class, i.e.\ roughly 3:1:1; 49, 16 and 17 patients), the same patients for all four magnifications, and the code asserts that the three sets share no patient. This split differs from the exact split of the ResQ paper \cite{guha2025}, which we do not have; its numbers are listed separately (Section~\ref{sec:results}). As a secondary protocol (patients overlap between training and test, which makes the task easier) we also use a random image-level 3:1:1 split. A \textbf{lung cancer dataset} combining CT and histopathology images (used by \cite{tomal2026}) is part of the study design, but the folder we received contained a different four-class CT dataset, so no experiment was run on it. Positive class is always malignant (cancerous)."""
i = find("\\caption{Datasets. Only BI was run.}"); L[i] = r"\caption{Datasets. BI and BreakHis were run; the lung dataset was not.}"
i = find("BreakHis 40$\\times$--400$\\times$ & \\pending{n/a}")
L[i] = r"BreakHis, patient-wise (per magnification) & about 1.1--1.3k images (49 patients) & about 0.3--0.4k (16 patients) & about 0.35--0.4k (17 patients) & run \\"
i = find("Lung (CT + histopathology) & \\pending{n/a}")
L[i] = r"Lung (CT + histopathology) & -- & -- & -- & not run (data mismatch) \\"

# ---------------- features: BreakHis fine-tuning ----------------
i = find("\\emph{Fine-tuned:} ResNet-50 and DenseNet-121 are fine-tuned")
L.insert(i + 1, "")
L.insert(i + 2, r"\emph{BreakHis:} frozen features of all three backbones are extracted once for all 7{,}909 images with the same transform. Fine-tuned features are used for ResNet-50 only and for patient split 0 (one fine-tuning run per magnification, as in ResQ: SGD, learning rate $10^{-3}$, StepLR(7, 0.1), batch 16, early stopping with patience 5 on the validation split of the given split, at most 30 epochs); the fine-tuned network never sees the test patients. Because there is one run per magnification, fine-tuned BreakHis results carry no standard deviation and no significance test.")

# ---------------- protocols ----------------
i = find("\\emph{Paper-style protocol:} the given 249/36 split")
L.insert(i + 1, "")
L.insert(i + 2, r"\emph{BreakHis patient-wise protocol:} for each magnification and each of five seeds the patient-wise split described above provides training, validation and test sets; hyperparameters of every model (60 configurations) are chosen on the validation set after fitting on the training set, the model is refitted on the training set with the selected configuration, and the test set is used once. A total of 60 runs (3 backbones $\times$ 4 magnifications $\times$ 5 splits) give the frozen results; the four magnifications of one split share the same patients, so these 20 blocks per backbone are \emph{not} independent and p-values are indicative. \emph{BreakHis image-level protocol:} the same procedure with a random stratified 3:1:1 split of the images (patients overlap), frozen ResNet-50 features only, three splits. A hash-based check of test images against training and validation images (exact MD5 and a 16$\times$16 average hash with Hamming distance $\le 8$) is reported in Section~\ref{sec:results}.")

# ---------------- results: BreakHis ----------------
i = find("\\subsection{BreakHis and lung cancer}")
j = find("\\section{Ablation}")
bh = r"""\subsection{BreakHis, patient-wise protocol, frozen features}
Table~\ref{tab:bh_frozen} gives the main BreakHis result and Table~\ref{tab:bh_mag} the per-magnification accuracies. With DenseNet-121 features RFRKM-final has the highest mean accuracy of all models (@@bhacc|patient|densenet121|RFRKM-final@@\%); the best baseline is @@bhbest|patient|densenet121@@ (@@bhacc|patient|densenet121|Ridge@@\%), and the paired difference is @@bhdiff|patient|densenet121|RFRKM-final|Ridge@@ points (95\% bootstrap interval @@bhci|patient|densenet121|RFRKM-final|Ridge@@), so the two are statistically tied. RFRKM-final is significantly better than @@bhnsig|patient|densenet121@@ baselines after Holm correction (@@bhsigbeat|patient|densenet121@@). With ResNet-50 its mean is @@bhacc|patient|resnet50|RFRKM-final@@\%, below the best baseline @@bhbest|patient|resnet50@@ (@@bhbestacc|patient|resnet50@@\%); the only baseline it beats significantly is @@bhsigbeat|patient|resnet50@@. With EfficientNet-B0 it is below five baselines by mean accuracy (@@bhacc|patient|efficientnet_b0|RFRKM-final@@\% versus @@bhbestacc|patient|efficientnet_b0@@\% for @@bhbest|patient|efficientnet_b0@@), although none of these differences is significant after correction. In none of the three backbones is RFRKM-final significantly better or worse than the best baseline (Friedman $p$ @@bhfried|patient|densenet121@@, @@bhfried|patient|efficientnet_b0@@ and @@bhfried|patient|resnet50@@ for DenseNet-121, EfficientNet-B0, ResNet-50; critical difference @@bhcd|patient|resnet50@@ in average rank for 20 blocks). The scaled variant was selected on validation data in @@bhchoice|patient|resnet50@@ (ResNet-50), @@bhchoice|patient|efficientnet_b0@@ (EfficientNet-B0) and @@bhchoice|patient|densenet121@@ (DenseNet-121) of the runs; the unscaled RFRKM alone is the weakest of the three variants in the mean on ResNet-50 and EfficientNet-B0 (Table~\ref{tab:bh_frozen}). The standard deviations over splits (3--5 points) are of the order of the differences between heads, because each split has only 17 test patients.

@@TABLE|BH_FROZEN@@

@@TABLE|BH_MAG@@

@@FIG|FB8_grouped_bars|BreakHis, frozen features, patient-wise split: mean accuracy, F1 and ROC-AUC (times 100) of RFRKM-final and the seven baselines (mean$\pm$std over 20 runs).|wide@@

@@FIG|FB12_cd_diagram|BreakHis, frozen features, patient-wise split: average accuracy rank over the 20 blocks (4 magnifications $\times$ 5 splits, not independent), with the Nemenyi critical difference.|col@@

\subsection{BreakHis, fine-tuned features}
Table~\ref{tab:bh_ft} gives the accuracy of the heads on ResNet-50 features fine-tuned on the split-0 training patients. RFRKM-final reaches @@bhaccm|patient|ft-resnet50|RFRKM-final@@\% on average over the four magnifications (single runs), against @@bhaccm|patient|ft-resnet50|LogReg@@\% for LogReg, the best head by mean, and @@bhaccm|patient|ft-resnet50|SVM-RBF@@\% for SVM-RBF. On frozen ResNet-50 features the same RFRKM-final reached @@bhaccm|patient|resnet50|RFRKM-final@@\% (over five splits, so the two numbers are not paired). Because each cell is one run on 17 test patients, we draw no conclusion about which head is better after fine-tuning.

@@TABLE|BH_FT@@

\subsection{BreakHis, random image-level protocol}
With a random image split (patients overlap between training and test) frozen ResNet-50 features give much higher accuracies (Table~\ref{tab:bh_img}): RFRKM-final reaches @@bhacc|image|resnet50|RFRKM-final@@\%, SVM-RBF @@bhacc|image|resnet50|SVM-RBF@@\%. The paired difference to SVM-RBF is @@bhdiff|image|resnet50|RFRKM-final|SVM-RBF@@ points (interval @@bhci|image|resnet50|RFRKM-final|SVM-RBF@@), so they are tied; RFRKM-final is significantly better than @@bhnsig|image|resnet50@@ of the other six baselines, but these 12 blocks share images and patients and the p-values are indicative only. The gap to the patient-wise number of the same backbone (@@bhaccm|image|resnet50|RFRKM-final@@\% versus @@bhaccm|patient|resnet50|RFRKM-final@@\%) shows how much patient overlap inflates accuracy, which is why we treat the patient-wise protocol as primary.

@@TABLE|BH_IMG@@

\subsection{Duplicate and leakage check}
The patient-wise splits have zero patient overlap by construction (checked by an assertion and recounted in \texttt{breakhis\_duplicates.csv}: @@bhdup|patient|patov@@ shared patients over @@bhdup|patient|runs@@ split--magnification pairs), and no exact duplicate file appears across the test and training/validation sets (@@bhdup|patient|exact@@ matches in the patient-wise and @@bhdup|image|exact@@ in the image-level splits). The coarse perceptual hash flags @@bhdup|patient|near@@ test images (of @@bhdup|patient|ntest@@ test images summed over all patient-wise splits) as close to some training or validation image (Hamming distance $\le 8$ of 256 bits), against @@bhdup|image|near@@ for the image-level splits; the hash is coarse and flags visually similar tissue, not necessarily the same slide, so we report it as a warning and not as proof of leakage. In the image-level protocol patients overlap in every split (up to @@bhdup|image|patovmax@@ shared patients per split), which is the reason for its higher accuracy.

\subsection{Comparison with numbers reported in the ResQ paper (BreakHis)}
Table~\ref{tab:bh_rep} lists the BreakHis accuracies reported by the ResQ paper next to our runs. Their Table~2 numbers (random image-level split, fine-tuned networks, about 99\%) are not comparable to ours: our frozen image-level accuracy is @@bhacc|image|resnet50|RFRKM-final@@\%. The difference cannot be attributed to fine-tuning alone, because the networks, splits and training details differ, and our experiment does not separate these factors. Their patient-wise Tables~4 and~5 are closer to our patient-wise protocol, but the exact patient assignment and training details differ from ours, so we do not claim that RFRKM is better or worse than ResQ.

@@TABLE|BH_REP@@

\subsection{Lung cancer}
No lung experiment was run. The folder we received (\texttt{archive/Data}) is a different four-class CT dataset, not the two-class lung dataset used by \cite{tomal2026}; we did not use it, because the results could not be attributed to the intended study. Two observations from the released code are relevant for whoever runs the lung experiments: the Distill-FusionNet notebooks split the data 35/35/30 (train/validation/test; \texttt{test\_size}=0.30 followed by 0.50) whereas the paper states 70/15/15, so features from the released teacher must only be used with the notebook split to avoid test leakage.
"""
L[i:j] = bh.split("\n")

# ---------------- ablation / stats / cost: BreakHis paragraph ----------------
i = find("\\section{Statistical Tests}")
L.insert(i, r"""\subsection*{BreakHis}
Table~\ref{tab:bh_abl} repeats the ablation for ResNet-50 on BreakHis (patient-wise split). With frozen features the original sum has a mean accuracy of @@bhabl|frozen|RFRKM@@\%, the scaled sum @@bhabl|frozen|RFRKM-scaled@@\%, RBF only @@bhabl|frozen|RFRKM-rbfonly@@\%, scaled RBF only @@bhabl|frozen|RFRKM-rbfonly-scaled@@\% and linear only @@bhabl|frozen|RFRKM-linonly@@\%. The linear-only variant has the lowest mean here, and the variants that contain the RBF term are close to each other, so the linear term does not appear to be necessary, which is consistent with the dominance analysis above. These are means over 20 non-independent blocks with large standard deviations (see \texttt{results/ablation\_breakhis\_frozen.csv}), so we do not rank the variants beyond this statement.

@@TABLE|BH_ABL@@
""")
i = find("\\section{Computational Cost}")
L.insert(i, r"""\subsection*{BreakHis}
For 1{,}290 training images at 100$\times$ (single BLAS thread, median of three fits) RFRKM fits in @@bhtime|resnet50|RFRKM@@ s (ResNet-50 features, 2048-d), @@bhtime|efficientnet_b0|RFRKM@@ s (EfficientNet-B0) and @@bhtime|densenet121|RFRKM@@ s (DenseNet-121), against @@bhtime|resnet50|SVM-RBF@@, @@bhtime|efficientnet_b0|SVM-RBF@@ and @@bhtime|densenet121|SVM-RBF@@ s for SVM-RBF; logistic regression and ridge are faster still (Table~\texttt{T7b} in \texttt{results/tables}). The wall-clock tuning times in the result files include periods in which the computer was suspended, so we do not report them.
""")

# ---------------- statistics: BreakHis ----------------

import pickle
pickle.dump(L, open(os.path.join(HERE,"_L.pkl"),"wb"))
print("part1 ok")
