import re, sys
p = r"C:\Users\VANSH SACHAN\Downloads\RFRKM-main lungs and brest dataset\rfrkm_medical\paper\main_template.tex"
t = open(p, encoding="utf-8").read()
fails = []
def rep(a, b):
    global t
    if a not in t: fails.append(a[:70]); return
    t = t.replace(a, b, 1)

rep(r"Recent medical-image papers often compare a proposed model to baselines under protocols that are not identical, and report single splits on small test sets.",
    r"Comparisons in the medical-image literature can be hard to interpret when baselines are tuned differently from the proposed model or when only a single split of a small test set is reported.")
rep(r"Against five other baselines the difference is significant after Holm correction (@@sigbeat|frozen|robust|densenet121@@; Table~\ref{tab:holm}).",
    r"Against @@nsigb|frozen|robust|densenet121@@ other baselines the difference is significant after Holm correction (@@sigbeat|frozen|robust|densenet121@@; Table~\ref{tab:holm}).")
rep(r"The DenseNet-121 features are the most informative for all models (accuracies of about 80--82\% versus 76--78\% for the other two), and the ranking of the classifiers on them is the most clearly separated.",
    r"DenseNet-121 features give the highest mean accuracy among the three backbones (@@accm|frozen|robust|densenet121|RFRKM-final@@\% for RFRKM-final against @@accm|frozen|robust|resnet50|RFRKM-final@@\% and @@accm|frozen|robust|efficientnet_b0|RFRKM-final@@\% for the other two), and the classifiers are most clearly separated on them.")
rep(r"but the validation rule selected RFRKM-scaled in every seed and run, and RFRKM-final",
    r"but the validation rule selected RFRKM-scaled in @@choice|frozen|paper|densenet121@@ seeds, and RFRKM-final")
rep(r" These numbers therefore do not support any claim of superiority and, if anything, show that rankings on 36 images are unstable: the same model changes by up to four images between the two protocols.",
    r" These numbers do not support any claim of superiority; they also show how coarse rankings on 36 images are.")
rep(r"mean accuracy changes by between @@dft|densenet121|RFRKM-scaled@@ and @@dft|resnet50|KNN@@ points for typical models (Table~\ref{tab:ftvf}); only KNN",
    r"the mean accuracy changes by less than two points in @@dftcount|le2@@ of the 18 model--backbone pairs (Table~\ref{tab:ftvf} lists several of them); only KNN")
rep(r"the selected configurations reach about 87--96\% mean validation accuracy on fine-tuned features but test accuracy remains at 76--82\%.",
    r"the selected configurations reach @@valacc|robust|ft-resnet50@@\% and @@valacc|robust|ft-densenet121@@\% mean validation accuracy on fine-tuned features in the robust protocol (@@valacc|robust|resnet50@@\% and @@valacc|robust|densenet121@@\% on frozen features), while test accuracy is about the same for both settings.")
rep(r"with the critical difference near 3.3 ranks (Figure~\ref{fig:f12}), the top six or seven models are not separated in most configurations.",
    r"with the critical difference near 3.3 ranks (Figure~\ref{fig:f12}), RFRKM-final lies within the critical difference of the best-ranked model in @@num|nwithin@@ of the 10 configurations of Table~\ref{tab:holm} and Figure~\ref{fig:f12}.")
rep(r"(about 113 of them for fine-tuning and 29 for early stopping)", r"(about 114 of them for fine-tuning and 28--29 for early stopping)")
rep(r"extracting features for the 285 images took about two minutes per backbone on this CPU", r"extracting features for the 285 images took between 1.5 and 2.3 minutes per backbone on this CPU")
rep(r"a small number of images account for most errors (the figure title gives the count), and we do not attempt",
    r"@@err|ever@@ of the 36 test images were misclassified by RFRKM-final in at least one of the five seeds and @@err|all@@ in all five seeds, and we do not attempt")
rep(r"Frozen features separate the classes only partially; fine-tuned features separate the training images better than the test images, which matches the optimistic training-side scores discussed above.", r"@@TSNE@@")
rep("\\begin{tabular}{llccccc}\n\\toprule\nSetting / protocol / backbone & & Sum", "\\begin{tabular}{lccccc}\n\\toprule\nSetting / protocol / backbone & Sum")
open(p, "w", encoding="utf-8").write(t)
print("not found:", fails)
