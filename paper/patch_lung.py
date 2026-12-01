"""One-off patch: put the Lung section into main_template.tex (numbers via @@lg...@@, tables via @@TABLE|LUNG_...@@). Run ONCE, after the Lung chain + run_lung_post.sh.
Every number comes from a CSV through a placeholder; the qualitative wording is deliberately neutral ("saturated", "changes by") and the audit re-checks the underlying statistics."""
import os
HERE = os.path.dirname(os.path.abspath(__file__)); fp = f"{HERE}/main_template.tex"
s = open(fp, encoding="utf-8").read()


def rep(old, new):
    global s
    assert old in s, "NOT FOUND: " + old[:80]
    s = s.replace(old, new, 1)


# abstract
rep("Lung-cancer experiments could not be run because the supplied images were a different dataset.",
    r"On lung images (17{,}461, frozen features, own 35/35/30 split) all eight heads reach @@lgminacc@@--@@lgmaxacc@@\% mean accuracy (DenseNet-121: RFRKM-final @@lgaccm|densenet121|RFRKM-final@@\%, SVM-RBF @@lgaccm|densenet121|SVM-RBF@@\%, statistically tied); the comparison is saturated, and @@lgduprange|exactpct|min@@--@@lgduprange|exactpct|max@@\% of the test images have a byte-identical copy in the training or validation part.")

# intro
rep("A lung-cancer dataset was part of the study design but the images we received were a different dataset, so no lung experiment was run; the text marks this.",
    r"A lung-cancer dataset was also run, but only with frozen features on our own 35/35/30 split: the dataset first supplied was a different four-class CT set, and when the correct two-class set was supplied the released teacher network could not be reused because its training split is not recoverable (Section~\ref{sec:lung}), so teacher/distilled features are excluded to avoid leakage.")

# datasets paragraph sentence
rep(r"A \textbf{lung cancer dataset} combining CT and histopathology images (used by \cite{tomal2026}) is part of the study design, but the folder we received contained a different four-class CT dataset, so no experiment was run on it.",
    r"A \textbf{lung cancer dataset} (used by \cite{tomal2026}) contains 17{,}461 images in two classes (11{,}584 cancerous, 5{,}877 non-cancerous). We reproduce the notebooks' 35/35/30 split \emph{sizes} (6{,}111/6{,}111/5{,}239) with the notebooks' own code and seed 42 (the notebooks' seed; seeds 70 and 165 are our addition -- the Distill-FusionNet paper uses them as training seeds on one fixed partition), but the image assignment differs because the notebooks' split depends on an unrecoverable file-system order (Section~\ref{sec:lung}); we therefore use frozen ImageNet features only and do not use the released teacher.")

# datasets table row + caption
rep(r"Lung (CT + histopathology) & -- & -- & -- & not run \\",
    r"Lung (two-class)$^\ddagger$ & 6{,}111 & 6{,}111 & 5{,}239 & run \\")
rep(r"\caption{Datasets. BI and BreakHis were run; the lung dataset was not. $^\dagger$Image counts over magnifications and seeds (49/16/17 patients in train/validation/test).}",
    r"\caption{Datasets. $^\dagger$BreakHis image counts over magnifications and seeds (49/16/17 patients). $^\ddagger$Lung: our own 35/35/30 split (notebook sizes, different image assignment); frozen features only.}")

# protocols: add a Lung protocol sentence
rep(r"A hash-based check of test images against training and validation images (exact MD5 and a 16$\times$16 average hash with Hamming distance $\le 8$) is reported in Section~\ref{sec:results}.",
    r"A hash-based check of test images against training and validation images (exact MD5 and a 16$\times$16 average hash with Hamming distance $\le 8$) is reported in Section~\ref{sec:results}; the same check is applied to the lung splits (Section~\ref{sec:lung}). \emph{Lung protocol:} frozen features of the three backbones, our own 35/35/30 stratified split (the notebooks' \texttt{train\_test\_split} code with \texttt{test\_size}=0.30 then 0.50, seeds 42, 70, 165), 9 models $\times$ 60 configurations tuned on the validation part, test part used once; no teacher/distilled features (they would leak, Section~\ref{sec:lung}). Class imbalance (about 2:1) is read off balanced accuracy, F1, MCC and AUC; no class-weighted variants are added, to keep the budget equal.")

# replace the whole "Lung cancer" results subsection
old_lung = s[s.index(r"\subsection{Lung cancer}"):s.index(r"\section{Ablation}")]
new_lung = r"""\subsection{Lung cancer}\label{sec:lung}
The lung dataset (17{,}461 images, two classes) was supplied after the breast experiments. We first received a different four-class CT set, which we did not use. With the correct two-class set we reproduced the Distill-FusionNet notebooks' split \emph{procedure} exactly (\texttt{train\_test\_split(test\_size=0.30)} then \texttt{0.50}, \texttt{random\_state} 42/70/165, class folders \texttt{lung-cancerous}/\texttt{lung-non-cancerous}), which gives the notebook sizes 6{,}111/6{,}111/5{,}239. The notebooks' actual image assignment cannot be reproduced because it depends on the order \texttt{os.listdir} returned on the original machine. As a check, the released EfficientNet-B0 teacher (\texttt{01-best\_EfficientNetB0-seed42.pth}), evaluated on our test part, gives a confusion matrix @@lgver|tn@@/@@lgver|fp@@/@@lgver|fn@@/@@lgver|tp@@ (TN/FP/FN/TP, notebook coding: 0 = cancerous), test loss @@lgver|loss@@ and AUC @@lgver|auc@@, whereas the notebook printed @@lgver|nbtn@@/@@lgver|nbfp@@/@@lgver|nbfn@@/@@lgver|nbtp@@, loss @@lgver|nbloss@@ and AUC @@lgver|nbauc@@. The difference is far beyond floating-point noise, so our test part is not the notebooks'; the loss gap says nothing about how many of our test images were in the teacher's training part. We therefore do not use the teacher or the distilled student (their features would leak on our split) and run frozen ImageNet features only, reporting our split honestly as not identical to the published one.

Table~\ref{tab:lung_main} gives the results (mean over the three seeds). With DenseNet-121 features RFRKM-final reaches @@lgacc|densenet121|RFRKM-final@@\% accuracy; the best baseline is @@lgbest|densenet121@@ (@@lgbestacc|densenet121@@\%). With EfficientNet-B0 it reaches @@lgacc|efficientnet_b0|RFRKM-final@@\% (best baseline @@lgbest|efficientnet_b0@@, @@lgbestacc|efficientnet_b0@@\%) and with ResNet-50 @@lgacc|resnet50|RFRKM-final@@\% (best @@lgbest|resnet50@@, @@lgbestacc|resnet50@@\%). On the primary split (seed 42), RFRKM-final minus the baseline with the best mean accuracy is @@lgdiffbest|resnet50@@ points (95\% paired-bootstrap interval @@lgcibest|resnet50@@) with ResNet-50, @@lgdiffbest|efficientnet_b0@@ @@lgcibest|efficientnet_b0@@ with EfficientNet-B0 and @@lgdiffbest|densenet121@@ @@lgcibest|densenet121@@ with DenseNet-121; one test image is 0.019 points. Over the nine (seed $\times$ backbone) blocks the Friedman test gives a $p$-value of @@lgfried@@ and RFRKM-final has average rank @@lgrank|RFRKM-final@@ of 8 (critical difference @@lgcd@@); after Holm correction it is significantly better than @@lgnsig@@ of the seven baselines (@@lgsigbeat@@) and significantly worse than @@lgsigworse@@ of them. The blocks are not independent (the same images recur across backbones and the seeds share training data), so these $p$-values are indicative. The scaled variant was selected on validation data in @@lgchoice|resnet50@@, @@lgchoice|efficientnet_b0@@ and @@lgchoice|densenet121@@ of the runs (ResNet-50/EfficientNet-B0/DenseNet-121).

@@TABLE|LUNG_MAIN@@

\emph{Saturation and duplicates.} All eight heads have mean accuracies between @@lgminacc@@\% and @@lgmaxacc@@\%, so a single test image (0.019 points) is a visible part of the differences between the top heads, and the comparison is close to saturated. The lung data also contain duplicate images: @@lgdupds|inDup@@ of the @@lgdupds|n@@ images lie in @@lgdupds|groups@@ groups of byte-identical files, and no group spans both classes. In our three splits, @@lgduprange|exact|min@@--@@lgduprange|exact|max@@ of the 5{,}239 test images (@@lgduprange|exactpct|min@@--@@lgduprange|exactpct|max@@\%) have a byte-identical copy among the training or validation images and @@lgduprange|near|min@@--@@lgduprange|near|max@@ (@@lgduprange|nearpct|min@@--@@lgduprange|nearpct|max@@\%) have a near duplicate (16$\times$16 average hash, Hamming distance $\le 8$, the rule used for BreakHis); for every such image the nearest training or validation image has the same label. The data carry no patient identifiers, so a patient-wise split as for BreakHis is not possible, and whether this inflates the accuracies above is not settled by the analysis below. As a \emph{post-hoc} sensitivity analysis (Table~\ref{tab:lung_clean}; the saved predictions are re-scored, nothing is re-tuned, and Table~\ref{tab:lung_main} remains the primary result) we compute accuracy on the hash-filtered subset of each test part, i.e. the test images with no exact or near duplicate (average hash) in training or validation; flipped or rotated copies are not removed (@@lgnclean|42@@ of 5{,}239 for seed 42). Relative to the full test part, the accuracy of RFRKM-final changes by @@lgcldiff|resnet50|RFRKM-final@@, @@lgcldiff|efficientnet_b0|RFRKM-final@@ and @@lgcldiff|densenet121|RFRKM-final@@ points (ResNet-50/EfficientNet-B0/DenseNet-121); on the hash-filtered subset the eight heads range from @@lgclmin@@ to @@lgclmax@@\%, and RFRKM-final has average rank @@lgclrank|RFRKM-final@@ of 8 over the nine blocks (Friedman $p$-value @@lgclp@@).

@@TABLE|LUNG_CLEAN@@

Table~\ref{tab:lung_rep} lists the numbers reported in the Distill-FusionNet material next to ours. The notebooks' fine-tuned CNNs reach @@lgnbrange|min@@--@@lgnbrange|max@@\% test accuracy on \emph{their} split (ResNet-50 @@lgnb|resnet50@@\%, EfficientNet-B0 @@lgnb|efficientnet_b0@@\%, DenseNet-121 @@lgnb|densenet121@@\%) and the distilled student @@lgrep|distilled student@@\% in the paper, whereas our frozen-feature heads are at @@lgminacc@@--@@lgmaxacc@@\% on our split. We do not read this as frozen features matching fine-tuned networks: the splits and test images differ, the data contain duplicates, and every head we tried, including the linear ones, is at or above @@lgminacc@@\%, so this dataset separates methods very little (the numbers are plotted in Supplementary Figure~@@SREF|fig:fl2@@). One data-handling note: the notebooks print the test confusion matrix with the class names ``Non-Cancerous''/``Cancerous'', but the class with about 3{,}476 test images is \texttt{lung-cancerous} (label 0), so the printed per-class names appear swapped relative to the folder labels; we keep the folder labels and set the positive class to cancerous.

@@TABLE|LUNG_REP@@

@@FIG|FL1_lung_grouped_bars|Lung, frozen features, own 35/35/30 split: test error (100 $-$ accuracy, \%) of RFRKM-final and the seven baselines (mean over three seeds, whiskers = std over seeds; bars start at 0). One test image is 0.019 points.|wide@@

%%SUPP_BEGIN lungfig
@@FIG|FL2_lung_reported_vs_ours|Lung accuracy: the Distill-FusionNet networks (squares; fully trained/distilled, their split) next to our frozen-feature RFRKM-final (circles; our split). Not like-for-like; the x axis does not start at 0.|col@@
%%SUPP_END

"""
s = s.replace(old_lung, new_lung, 1)

# limitations (i)
rep("(i) Two breast datasets were run and the lung dataset was not (the supplied folder was a different dataset).",
    r"(i) Three datasets were run. The lung dataset was run with frozen features on our own 35/35/30 split only: the released teacher could not be reused (its split is unrecoverable, so teacher features would leak), our split has the notebook sizes but not the published image assignment, and the lung data contain duplicate images (@@lgduprange|exactpct|min@@--@@lgduprange|exactpct|max@@\% of the test images have a byte-identical copy in training or validation) and no patient identifiers, so our lung numbers are not comparable with the Distill-FusionNet numbers, are close to saturated, and cannot be made patient-wise; class imbalance (2:1) is handled only through balanced metrics.")

# conclusion
rep("Whether these conclusions hold on larger datasets and on the lung data, which we did not run, remains open.",
    r"\textbf{Lung.} On the lung dataset (frozen features, our own 35/35/30 split) all eight heads are within @@lgminacc@@--@@lgmaxacc@@\% mean accuracy; RFRKM-final is significantly better than @@lgnsig@@ of the seven baselines and significantly worse than @@lgsigworse@@ of them (Holm), on data that contain duplicate images (Section~\ref{sec:lung}). Whether these conclusions hold on still larger datasets, and under the exact published lung split, remains open.")

# other places that still say the lung experiment was not run
rep(r"Dataset columns for BreakHis and Lung are \emph{not available}.",
    r"This figure covers the BI configurations only; the BreakHis and lung results are in their own subsections.")
rep(r"our own BreakHis results are given in the BreakHis subsections below, and there are no lung results of ours because the lung experiment was not run.",
    r"our own BreakHis results are given in the BreakHis subsections below, and our lung results (frozen features, own split) in Section~\ref{sec:lung}.")
rep(r"no lung figures exist because the lung experiment was not run.",
    r"lung figure FL1 is in the main paper, FL2 is in the supplement (Figure~\ref{fig:fl2}), and the critical-difference diagram is \texttt{figures/FL3\_lung\_cd\_diagram}.")
rep(r"BreakHis cannot rank heads that differ by a point or less.",
    "BreakHis cannot rank heads that differ by a point or less.\n\n"
    r"\textbf{Lung.} On the lung dataset (frozen features, our own split) all eight heads are within @@lgminacc@@--@@lgmaxacc@@\% mean accuracy, so one test image (0.019 points) is a visible part of the differences, and the data contain duplicate images (Section~\ref{sec:lung}); we draw no ranking from it beyond the statistics reported there.")
rep(r"if the lung data are run, the notebook split must be used with the released teacher to avoid leakage, and this mismatch must be stated.",
    r"we followed the notebooks' 35/35/30 procedure and state in Section~\ref{sec:lung} that our image assignment differs from theirs.")

open(fp, "w", encoding="utf-8").write(s); print("patched lung; pending markers:", s.count("\\pending{") - s.count("\\newcommand{\\pending}"))
