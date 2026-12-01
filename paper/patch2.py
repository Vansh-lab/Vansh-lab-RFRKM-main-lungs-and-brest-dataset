p = r"C:\Users\VANSH SACHAN\Downloads\RFRKM-main lungs and brest dataset\rfrkm_medical\paper\main_template.tex"
t = open(p, encoding="utf-8").read(); fails = []
def rep(a, b):
    global t
    if a not in t: fails.append(a[:60]); return
    t = t.replace(a, b, 1)
rep(r"All models (RFRKM and seven baselines: SVM-RBF, SVM-linear, logistic regression, random forest, KNN, ridge classifier and RVFL) receive identical features, splits and a budget of 60 hyperparameter configurations; tuning uses training or validation data only and the test data are used once per run.",
    r"RFRKM and seven standard baselines receive identical features, splits and a budget of 60 hyperparameter configurations; tuning uses training or validation data only and test data are used once per run.")
rep(r"We report two protocols: the given 249/36 split with five seeds, and a 5$\times$2 repeated cross-validation over all 285 images, for frozen ImageNet features and for features of networks fine-tuned on the training part only (with fine-tuning repeated inside every fold).",
    r"Two protocols are reported: the given 249/36 split with five seeds, and a 5$\times$2 repeated cross-validation over all 285 images, for frozen ImageNet features and for features of networks fine-tuned on training data only (repeated inside every fold).")
rep(r"We also analyse the model: only the product $C c_1$ of two regularisation parameters matters, and on standardized features with more than one thousand dimensions the linear kernel term dominates the RBF term, which motivates a $1/\sqrt{d}$-scaled variant (RFRKM-scaled) that is selected against the original on validation data only.",
    r"We also analyse the model: only the product $C c_1$ of two regularisation parameters matters, and on standardized features with more than 1000 dimensions the linear kernel term dominates the RBF term, which motivates a $1/\sqrt{d}$-scaled variant (RFRKM-scaled) chosen against the original on validation data only.")
rep(r"RFRKM fits 249 samples in about @@time|densenet121|RFRKM@@--@@time|resnet50|RFRKM@@ s without back-propagation. Experiments on BreakHis and on a lung-cancer dataset could not be run because the images were not available; these parts are marked as pending.",
    r"RFRKM fits 249 samples in @@time|densenet121|RFRKM@@--@@time|resnet50|RFRKM@@ s without back-propagation. BreakHis and lung-cancer experiments could not be run (images unavailable) and are marked pending.")
rep(r"which is consistent with the accuracies of 75--82\% reported above", r"which is consistent with the moderate accuracies reported above")
rep(r"(xi)", r"(xi)")
# preregistration disclosure
rep(r"(x) Timing numbers are from one CPU and one process.",
    r"(x) Timing numbers are from one CPU and one process. (xi) The design of RFRKM-scaled and the widening of the $\sigma$ grid were motivated by an analysis of training-feature geometry and validation logs, but they followed a dry run on BI/ResNet-50 (seed 0) in which test accuracy had been printed; strict pre-registration of these two choices therefore cannot be claimed, although the final selection rule between the variants was fixed before the main runs and uses validation data only.")
open(p, "w", encoding="utf-8").write(t); print("not found:", fails)
