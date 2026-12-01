r'''Appendix table builders (imported by build_paper.py). Raw strings everywhere so LaTeX backslashes survive.'''
import json
import numpy as np, pandas as pd


def make(ctx):
    RES, srow, PM, BBN, SETLONG, resolve = ctx["RES"], ctx["srow"], ctx["PM"], ctx["BBN"], ctx["SETLONG"], ctx["resolve"]

    def allmet_table(setting, protocol, bb):
        cols = [("accuracy", "Acc", 2), ("balanced_acc", "BalAcc", 2), ("precision", "Prec", 2), ("recall", "Rec", 2), ("specificity", "Spec", 2), ("f1", "F1", 2),
                ("gmean", "G-mean", 2), ("mcc", "MCC", 3), ("roc_auc", "AUC", 3), ("pr_auc", "PR-AUC", 3)]
        proto = r"robust 5$\times$2 CV (10 folds)" if protocol == "robust" else "paper-style (5 seeds)"
        L = [r"\begin{table*}[t]", r"\centering", r"\caption{All metrics, " + SETLONG[setting] + " features, " + BBN[bb] + ", " + proto + r"; mean$\pm$std. Percent metrics in \%.}",
             r"\label{tab:all_" + f"{setting}_{protocol}_{bb}" + "}", r"\tiny", r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule", "Model & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
        for m in ["RFRKM", "RFRKM-scaled", "RFRKM-final", "SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]:
            r = srow(setting, protocol, bb, m)
            shade = r"\rfrkmrow " if m == "RFRKM-final" else ""
            label = "RFRKM-final (proposed)" if m == "RFRKM-final" else m
            L.append(shade + f"{label} & " + " & ".join(PM(r[c + "_mean"], r[c + "_std"], d) for c, _, d in cols) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]; return "\n".join(L)

    def holm_all():
        L = [r"\begin{table*}[t]", r"\centering", r"\caption{RFRKM-final against every baseline, robust protocol (10 folds). $\Delta$ = mean accuracy difference (points); W/T/L = folds won/tied/lost; $p$ = Wilcoxon, $p_H$ = Holm-corrected over the seven comparisons; CI = 95\% paired bootstrap interval over folds. Folds overlap in training data; p-values are indicative.}",
             r"\label{tab:holmall}", r"\tiny", r"\begin{tabular}{llccccc}", r"\toprule", r"Setting / backbone & Baseline & $\Delta$ & W/T/L & $p$ & $p_H$ & 95\% CI \\", r"\midrule"]
        for st in ("frozen", "ft"):
            for bb in (BBN if st == "frozen" else ("resnet50", "densenet121")):
                for o in ["SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]:
                    L.append(f"{SETLONG[st]} {BBN[bb]} & {o} & {resolve(f'diffw|{st}|robust|{bb}|{o}')} & {resolve(f'wins|{st}|robust|{bb}|{o}')} & {resolve(f'rawp|{st}|robust|{bb}|{o}')} & {resolve(f'holm|{st}|robust|{bb}|{o}')} & {resolve(f'ci|{st}|robust|{bb}|RFRKM-final|{o}')}" + r" \\")
                L.append(r"\midrule")
        L[-1] = r"\bottomrule"; L += [r"\end{tabular}", r"\end{table*}"]; return "\n".join(L)

    def hp_table():
        L = [r"\begin{table}[t]", r"\centering", r"\caption{Selected hyperparameters over the 10 robust folds: median (min--max) of $\log_{10}(Cc_1)$ and $\log_2\sigma$.}", r"\label{tab:hpsel}", r"\scriptsize",
             r"\begin{tabular}{llcc}", r"\toprule", r"Setting / backbone & Model & $\log_{10}(Cc_1)$ & $\log_2\sigma$ \\", r"\midrule"]
        for st in ("frozen", "ft"):
            for bb in (BBN if st == "frozen" else ("resnet50", "densenet121")):
                d = pd.read_csv(f"{RES}/BI_robust_{'ft-' if st == 'ft' else ''}{bb}.csv").drop_duplicates(["run", "model"])
                for m in ("RFRKM", "RFRKM-scaled"):
                    ps = [json.loads(x) for x in d[d.model == m].best_params]; lam = np.array([np.log10(q["C"] * q["c1"]) for q in ps]); sg = np.array([np.log2(q["sig"]) for q in ps])
                    def _n(x):
                        s = f"{x:.0f}"
                        return s.replace("-", r"$-$") if s.startswith("-") else s
                    med_lam = float(np.median(lam)); med_sg = float(np.median(sg))
                    ml = f"{med_lam:g}".replace("-", r"$-$"); ms = f"{med_sg:g}".replace("-", r"$-$")
                    L.append(f"{SETLONG[st]} {BBN[bb]} & {m} & {ml} ({_n(lam.min())} to {_n(lam.max())}) & {ms} ({_n(sg.min())} to {_n(sg.max())})" + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]; return "\n".join(L)

    return allmet_table, holm_all, hp_table
