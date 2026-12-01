p = r"C:\Users\VANSH SACHAN\Downloads\RFRKM-main lungs and brest dataset\rfrkm_medical\paper\main_template.tex"
t = open(p, encoding="utf-8").read(); fails = []
def rep(a, b):
    global t
    if a not in t: fails.append(a[:60]); return
    t = t.replace(a, b, 1)
rep(r"(+@@dft|densenet121|KNN@@ points,", r"(@@dft|densenet121|KNN@@ points,")
rep(r"the effect of fine-tuning is mostly negative (for example RFRKM-final @@accm|frozen|paper|densenet121|RFRKM-final@@\% frozen versus @@accm|ft|paper|densenet121|RFRKM-final@@\% fine-tuned on DenseNet-121);",
    r"the mean accuracy is lower after fine-tuning in @@dpaper|lower@@ of the 18 model--backbone pairs (for example RFRKM-final @@accm|frozen|paper|resnet50|RFRKM-final@@\% frozen versus @@accm|ft|paper|resnet50|RFRKM-final@@\% fine-tuned on ResNet-50);")
rep(r"so the two are statistically indistinguishable;", r"so the two are not significantly different;")
open(p, "w", encoding="utf-8").write(t); print("not found:", fails)
b = r"C:\Users\VANSH SACHAN\Downloads\RFRKM-main lungs and brest dataset\rfrkm_medical\paper\build_paper.py"
s = open(b, encoding="utf-8").read()
s = s.replace('    if kind == "dftcount":', '''    if kind == "dpaper":
        d = pd.read_csv(f"{RES}/BI_ft_vs_frozen.csv"); d = d[(d.model != "RFRKM-final") & d.delta_acc.notna()]; return str(int((d.delta_acc < 0).sum()))
    if kind == "dftcount":''', 1)
s = s.replace("Bold = highest mean accuracy among all rows above the rule and the baselines (RFRKM-final repeats one of the two RFRKM rows, chosen per fold on validation data).",
              "Bold = highest mean accuracy among the nine distinct models (RFRKM-final repeats, per fold, the RFRKM or RFRKM-scaled row chosen on validation data).")
open(b, "w", encoding="utf-8").write(s)
