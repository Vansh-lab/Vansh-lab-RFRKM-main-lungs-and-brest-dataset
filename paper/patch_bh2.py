"""Part 2 of the BreakHis patch (statistics, discussion, limitations, conclusion); continues from patch_bh.py (_L.pkl)."""
import os, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); fp = f"{HERE}/main_template.tex"
L = pickle.load(open(f"{HERE}/_L.pkl", "rb"))
def find(sub, start=0):
    for i in range(start, len(L)):
        if sub in L[i]: return i
    raise KeyError(sub)

# small text fixes in part 1 output
for n, line in enumerate(L):
    L[n] = line.replace("logistic regression and ridge are faster still (Table~\\texttt{T7b} in \\texttt{results/tables}).", "logistic regression and ridge are faster still (\\texttt{results/tables/T7b\\_BreakHis\\_time\\_params}).")

# statistics paragraph: before the BreakHis cost subsection (which sits directly before the Cost section)
i = find("\\section{Computational Cost}") - 1
while not L[i].startswith("\\subsection*{BreakHis}"): i -= 1
stats = r"""\subsection*{BreakHis}
For BreakHis (patient-wise, frozen features) the Friedman test over the eight models rejects equal performance on every backbone (Table~\ref{tab:bh_stats}), because the weakest models (KNN, random forest) are consistently below the rest. Holm-corrected Wilcoxon tests of RFRKM-final against each baseline find a significant difference in favour of RFRKM-final against @@bhnsig|patient|densenet121@@ baselines on DenseNet-121 (@@bhsigbeat|patient|densenet121@@), against @@bhnsig|patient|resnet50@@ on ResNet-50 (@@bhsigbeat|patient|resnet50@@) and against @@bhnsig|patient|efficientnet_b0@@ on EfficientNet-B0; no baseline is significantly better than RFRKM-final (@@bhsigworse|patient|densenet121@@, @@bhsigworse|patient|resnet50@@ and @@bhsigworse|patient|efficientnet_b0@@ cases). The 20 blocks per backbone share patients across magnifications and across splits, so the tests are indicative; all seven comparisons per backbone are in \texttt{results/stats\_breakhis\_posthoc.csv} and the bootstrap intervals in \texttt{stats\_breakhis\_bootstrap.csv}. For the fine-tuned head there are four single runs, and no test is performed.

\begin{table}[t]
\centering
\caption{BreakHis, frozen features, patient-wise: Friedman test over eight models (20 blocks, not independent) and the Nemenyi critical difference in average rank.}
\label{tab:bh_stats}
\scriptsize
\begin{tabular}{lcc}
\toprule
Backbone & Friedman $p$ & CD ($\alpha=0.05$) \\
\midrule
ResNet-50 & @@bhfried|patient|resnet50@@ & @@bhcd|patient|resnet50@@ \\
EfficientNet-B0 & @@bhfried|patient|efficientnet_b0@@ & @@bhcd|patient|efficientnet_b0@@ \\
DenseNet-121 & @@bhfried|patient|densenet121@@ & @@bhcd|patient|densenet121@@ \\
\bottomrule
\end{tabular}
\end{table}
"""
L[i:i] = stats.split("\n")

# discussion
i = find("\\textbf{Practical implications.}")
L[i:i] = (r"""\textbf{BreakHis.} On BreakHis, where the patient-wise protocol removes the leakage that patient overlap causes, the picture is the same as on BI: RFRKM-final is competitive and first by mean on DenseNet-121, tied with the best baseline there, mid-table on ResNet-50 and below five baselines on EfficientNet-B0, and never significantly different from the best baseline. A patient-wise split has only about 17 test patients, so the standard deviations are 3--5 points and BreakHis cannot rank heads that differ by a point or less. We did not run the lung dataset, so nothing is said about it.
""").split("\n")

# limitations
i = find("(i) Only one small dataset was run.")
old = "(i) Only one small dataset was run. BI has 285 images and a 36-image test split, where one image is 2.78 accuracy points; results on BreakHis and on the lung dataset are \\pending{dataset not run}, so no claim about those datasets is made."
new = ("(i) Two breast datasets were run and the lung dataset was not (the supplied folder was a different dataset). BI has 285 images and a 36-image test split, where one image is 2.78 accuracy points. BreakHis has 82 patients, so a patient-wise test split has about 17 patients and the four magnifications of a split share the same patients; our patient-wise split is not the exact split of the ResQ paper, and the fine-tuned BreakHis results are single ResNet-50 runs on split 0 without standard deviation or tests. "
       "The Distill-FusionNet paper states a 70/15/15 split whereas its released notebooks use 35/35/30; if the lung data are run, the notebook split must be used with the released teacher to avoid leakage, and this mismatch must be stated.")
assert old in L[i]; L[i] = L[i].replace(old, new)

# conclusion
i = find("\\section{Conclusion}"); txt = L[i + 1]; k = txt.index("Whether these conclusions hold on larger datasets")
L[i + 1] = txt[:k] + r"On BreakHis with a patient-wise split the picture is the same: first by mean accuracy with frozen DenseNet-121 features (@@bhaccm|patient|densenet121|RFRKM-final@@\%) but tied with the best baseline, mid-table on ResNet-50, below the best baselines on EfficientNet-B0, and never significantly different from the best baseline. Whether these conclusions hold on larger datasets and on the lung data, which we did not run, remains open."

open(fp, "w", encoding="utf-8").write("\n".join(L)); os.remove(f"{HERE}/_L.pkl"); print("patched")
