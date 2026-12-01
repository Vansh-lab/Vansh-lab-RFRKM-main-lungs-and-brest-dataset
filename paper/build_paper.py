"""Builds paper/main.tex from paper/main_template.tex + paper/refs.tex by replacing @@kind|args@@ placeholders with values read from results/*.csv
(so every number in the paper text/tables comes from a CSV), then compiles with pdflatex (if available). Usage: python paper/build_paper.py [--no-compile]"""
import os, re, sys, glob, json, subprocess, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = f"{ROOT}/results"
R = lambda f: pd.read_csv(f"{RES}/{f}")
SF, ST = R("BI_summary.csv"), R("BI_ft_summary.csv"); RKF, RKT = R("BI_ranks.csv"), R("BI_ft_ranks.csv")
CDD, W, BOOT, FR = R("stats_cd_data.csv"), R("stats_posthoc_wilcoxon_holm.csv"), R("stats_paired_bootstrap.csv"), R("stats_friedman.csv")
CHF, CHT = R("BI_rfrkm_choice.csv"), R("BI_ft_rfrkm_choice.csv")
TIM = R("timing_models.csv"); FTV = R("BI_ft_vs_frozen_robust.csv")
ABL = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RES}/ablation_kernel_*.csv")], ignore_index=True)
ABL["setting"] = np.where(ABL.backbone.str.startswith("ft-"), "ft", "frozen"); ABL["bb"] = ABL.backbone.str.replace("ft-", "", regex=False)
BBN = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121"}
SETLONG = {"frozen": "frozen", "ft": "fine-tuned"}
PM = lambda m, s, d=2: f"{m:.{d}f}$\\pm${s:.{d}f}"


def srow(setting, protocol, bb, model):
    S = SF if setting == "frozen" else ST; b = bb if setting == "frozen" else "ft-" + bb
    r = S[(S.protocol == protocol) & (S.backbone == b) & (S.model == model)]
    if r.empty: raise KeyError((setting, protocol, bb, model))
    return r.iloc[0]


def grp(df, setting, protocol, bb):
    return df[(df.setting == ("frozen" if setting == "frozen" else "fine-tuned")) & (df.protocol == protocol) & (df.backbone == bb)]


def rank_of(setting, protocol, bb, model):
    RK = RKF if setting == "frozen" else RKT; b = bb if setting == "frozen" else "ft-" + bb; st = "with_RFRKM-final" if model == "RFRKM-final" else "all_variants"
    return int(RK[(RK.protocol == protocol) & (RK.backbone == b) & (RK.set == st) & (RK.model == model)]["rank"].iloc[0])


def resolve(key):
    k = key.split("|"); kind, a = k[0], k[1:]
    if kind.startswith("bh"): return bh_extra.resolve(key)
    if kind.startswith("lg"): return lung_extra.resolve(key)
    if kind in ("acc", "accm", "accs", "f1", "auc", "mcc", "prauc", "prec", "rec", "spec"):
        r = srow(*a)
        m = {"acc": ("accuracy", 2), "accm": ("accuracy", 2), "accs": ("accuracy", 2), "f1": ("f1", 2), "auc": ("roc_auc", 3), "mcc": ("mcc", 3), "prauc": ("pr_auc", 3), "prec": ("precision", 2), "rec": ("recall", 2), "spec": ("specificity", 2)}[kind]
        mean, std = r[m[0] + "_mean"], r[m[0] + "_std"]
        return PM(mean, std, m[1]) if kind in ("acc", "f1", "auc", "mcc", "prauc", "prec", "rec", "spec") else (f"{mean:.2f}" if kind == "accm" else f"{std:.2f}")
    if kind == "rank": return str(rank_of(*a))
    if kind == "avgrank":
        s, p, bb, m = a; g = grp(CDD, s, p, bb); return f"{g[g.model == m].avg_rank.iloc[0]:.2f}"
    if kind == "cd": s, p, bb = a; return f"{grp(CDD, s, p, bb).CD_alpha05.iloc[0]:.2f}"
    if kind in ("holm", "rawp", "wins", "diffw"):
        s, p, bb, o = a; g = grp(W, s, p, bb); r = g[g.other == o].iloc[0]
        return {"holm": f"{r.holm_p_7_comparisons:.3f}", "rawp": f"{r.wilcoxon_p:.3f}", "wins": f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)}", "diffw": f"{r.mean_diff_acc:+.2f}"}[kind]
    if kind in ("ci", "bdiff"):
        s, p, bb, ref, o = a; g = grp(BOOT, s, p, bb); r = g[(g.ref == ref) & (g.other == o)].iloc[0]
        return f"[{r.ci95_lo:+.2f}, {r.ci95_hi:+.2f}]" if kind == "ci" else f"{r.mean_diff_acc:+.2f}"
    if kind == "dpaper":
        d = pd.read_csv(f"{RES}/BI_ft_vs_frozen.csv"); d = d[(d.model != "RFRKM-final") & d.delta_acc.notna()]; return str(int((d.delta_acc < 0).sum()))
    if kind == "dftcount":
        d = FTV[FTV.model != "RFRKM-final"]; return str(int((d.delta_acc.abs() < 2).sum()))
    if kind == "valacc":
        p_, bb_ = a; x = pd.read_csv(f"{RES}/BI_{p_}_{bb_}.csv").drop_duplicates(["run", "model"]); return f"{100 * x.val_acc.mean():.1f}"
    if kind == "err":
        ch = CHF[(CHF.protocol == "paper") & (CHF.backbone == "densenet121")].set_index("run").picked; wrong = []
        for r_ in sorted(ch.index):
            z = np.load(f"{RES}/scores/BI_paper_densenet121_{r_}_{ch[r_]}.npz"); wrong.append(z["pred"] != z["y"])
        w_ = np.array(wrong); return str(int(w_.any(0).sum())) if a[0] == "ever" else str(int(w_.all(0).sum()))
    if kind == "nsigb":
        s_, p_, bb_ = a; g = grp(W, s_, p_, bb_); return str(int(((g.significant_after_holm_005) & (g.mean_diff_acc > 0)).sum()))
    if kind == "sigbeat":
        s_, p_, bb_ = a; g = grp(W, s_, p_, bb_); return ", ".join(g[(g.significant_after_holm_005) & (g.mean_diff_acc > 0)].other) or "none"
    if kind == "fried": s, p, bb = a; return f"{grp(FR, s, p, bb).friedman_p.iloc[0]:.4f}" if grp(FR, s, p, bb).friedman_p.iloc[0] >= 0.0001 else "$<$0.0001"
    if kind == "choice":
        s, p, bb = a; C = (CHF if s == "frozen" else CHT); b = bb if s == "frozen" else "ft-" + bb; g = C[(C.protocol == p) & (C.backbone == b)]; return f"{int((g.picked == 'RFRKM-scaled').sum())}/{len(g)}"
    if kind == "time": bb, m = a; return f"{TIM[(TIM.backbone == bb) & (TIM.model == m)].fit_s_median.iloc[0]:.3f}"
    if kind == "timems": bb, m = a; return f"{TIM[(TIM.backbone == bb) & (TIM.model == m)].infer_ms_per_image.iloc[0]:.2f}"
    if kind == "params": bb, m = a; return f"{int(TIM[(TIM.backbone == bb) & (TIM.model == m)].params_kept_at_inference.iloc[0]):,}".replace(",", "{,}")
    if kind == "abl":
        s, p, bb, v = a; g = ABL[(ABL.setting == s) & (ABL.protocol == p) & (ABL.bb == bb) & (ABL.model == v)]
        if v in ("RFRKM", "RFRKM-scaled"): r = srow(s, p, bb, v); return PM(r.accuracy_mean, r.accuracy_std)
        return PM(g.accuracy.mean(), g.accuracy.std())
    if kind == "dft":   # fine-tuned minus frozen mean accuracy, robust
        bb, m = a; r = FTV[(FTV.backbone == BBN[bb]) & (FTV.model == m)].iloc[0]; return f"{r.delta_acc:+.2f}"
    if kind == "dptp":  # paired Wilcoxon p, ft vs frozen (recomputed from per-fold rows)
        from scipy.stats import wilcoxon
        bb, m = a; x = pd.read_csv(f"{RES}/BI_robust_{bb}.csv").drop_duplicates(["run", "model"]); y = pd.read_csv(f"{RES}/BI_robust_ft-{bb}.csv").drop_duplicates(["run", "model"])
        d = (y[y.model == m].set_index("run").accuracy - x[x.model == m].set_index("run").accuracy).dropna(); return f"{wilcoxon(d, zero_method='wilcox').pvalue:.3f}"
    if kind == "ftinfo":
        what, bb = a; d = pd.concat([pd.read_csv(f"{RES}/BI_robust_ft-{bb}.csv").drop_duplicates(["run"])]); return {"epochs": f"{d.ft_epochs.mean():.1f}", "min": f"{d.ft_epochs.min()}", "max": f"{d.ft_epochs.max()}", "minutes": f"{d.ft_seconds.sum() / 60:.0f}"}[what]
    if kind == "ftpaper":
        what, bb = a; h = pd.read_csv(f"{RES}/finetune_log_{bb}_paper_seed0.csv"); return {"epochs": str(len(h)), "best": str(int(h.val_loss.idxmin()) + 1), "minutes": f"{h.seconds.sum() / 60:.1f}", "spe": f"{h.seconds.mean():.0f}"}[what]
    if kind == "head":
        bb, split, what = a; h = pd.read_csv(f"{RES}/BI_ft_cnn_head_{bb}.csv"); return f"{h[h.split == split].iloc[0][what]:.2f}"
    if kind == "rep":   # reported-in-paper BI value
        m, what = a; r = pd.read_csv(f"{RES}/BI_paper_reported.csv").query("model == @m").iloc[0]; return PM(r.acc_mean, r.acc_std) if what == "acc" else f"{r.mcc:.2f}"
    if kind == "num":
        return {"nwithin": str(int((pd.read_csv(f'{RES}/tables/T9_statistical_tests.csv')['RFRKM-final within CD of best'] == 'yes').sum()))}[a[0]]
    if kind == "t10":
        p, m, col = a; T = pd.read_csv(f"{RES}/tables/T10_overall_rank.csv"); T = T[T.protocol.str.startswith(p)]; r = T[T.model == m].iloc[0]; return str(r[col])
    if kind == "t10pos":
        p, m = a; T = pd.read_csv(f"{RES}/tables/T10_overall_rank.csv"); T = T[T.protocol.str.startswith(p)].reset_index(drop=True); return str(int(T[T.model == m].index[0]) + 1)
    if kind == "sumabl":   # number of groups where each ablation variant is best
        T = pd.read_csv(f"{RES}/tables/T8_ablation_kernel.csv"); T["_a"] = T.accuracy.str.split("±").str[0].astype(float)
        best = T.loc[T.groupby(["setting", "protocol", "backbone"])._a.idxmax()].kernel_variant.value_counts(); return str(int(best.get(a[0], 0)))
    if kind == "linminus":
        T = pd.read_csv(f"{RES}/tables/T8_ablation_kernel.csv"); T["_a"] = T.accuracy.str.split("±").str[0].astype(float)
        l = T[T.kernel_variant == "linear only"].set_index(["setting", "protocol", "backbone"])._a; s = T[T.kernel_variant == "sum (RBF + linear), original"].set_index(["setting", "protocol", "backbone"])._a; d = (l - s)
        return {"mean": f"{d.mean():+.2f}", "min": f"{d.min():+.2f}", "max": f"{d.max():+.2f}"}[a[0]]
    raise KeyError(key)


def tex(s): return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def results_table(setting, protocol, bbs, label, caption):
    cols = "l" + "cc" * len(bbs)
    L = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\scriptsize", f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
         "Model & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{BBN[b]}}}" for b in bbs) + " \\\\",
         " & " + " & ".join("Acc (\\%) & AUC" for b in bbs) + " \\\\", "\\midrule"]
    models = ["RFRKM", "RFRKM-scaled", "RFRKM-final", "SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"]
    for m in models:
        best = {b: max(["RFRKM", "RFRKM-scaled"] + ["SVM-RBF", "SVM-linear", "LogReg", "RandomForest", "KNN", "Ridge", "RVFL"], key=lambda x: srow(setting, protocol, b, x).accuracy_mean) for b in bbs}
        cells = []
        for b in bbs:
            r = srow(setting, protocol, b, m); a = PM(r.accuracy_mean, r.accuracy_std); a = f"\\textbf{{{a}}}" if m == best[b] else a
            cells += [a, f"{r.roc_auc_mean:.3f}"]
        shade = "\\rfrkmrow " if m == "RFRKM-final" else ""
        label = "RFRKM-final (proposed)" if m == "RFRKM-final" else m
        L.append((("\\midrule\n" if m == "SVM-RBF" else "") + shade + f"{label} & " + " & ".join(cells) + " \\\\"))
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(L)



import extra_tables, bh_extra, lung_extra
allmet_table, holm_all, hp_table = None, None, None


def _init_extra():
    global allmet_table, holm_all, hp_table
    allmet_table, holm_all, hp_table = extra_tables.make(dict(RES=RES, srow=srow, PM=PM, BBN=BBN, SETLONG=SETLONG, resolve=resolve))


def figure(name, caption, label, wide=False, width=None):
    env = "figure*" if wide else "figure"; w = width or ("0.95\\textwidth" if wide else "\\columnwidth")
    return f"\\begin{{{env}}}[t]\n\\centering\n\\includegraphics[width={w}]{{../figures/{name}.pdf}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{{env}}}"


def table_block(name):
    if name.startswith("RES_"):
        _, setting, protocol = name.split("_")
        bbs = list(BBN) if setting == "frozen" else ["resnet50", "densenet121"]
        cap = {("frozen", "robust"): "BI, frozen ImageNet features, robust 5$\\times$2 CV (10 outer folds): test accuracy (mean$\\pm$std over folds) and ROC-AUC (mean). Bold = highest mean accuracy among the nine distinct models (RFRKM-final repeats, per fold, the RFRKM or RFRKM-scaled row chosen on validation data).",
               ("frozen", "paper"): "BI, frozen ImageNet features, paper-style protocol (given split, 5 seeds; the same 36 test images in every seed, so the std only reflects tuning-fold and seed randomness; one image = 2.78 points).",
               ("ft", "robust"): "BI, fine-tuned features (the CNN is fine-tuned inside every fold on that fold's training images only), robust 5$\\times$2 CV, 10 outer folds.",
               ("ft", "paper"): "BI, fine-tuned features, paper-style protocol (the CNN was fine-tuned once per backbone, seed 0; seeds only change the tuning folds)."}[(setting, protocol)]
        return results_table(setting, protocol, bbs, f"tab:{setting}_{protocol}", cap)
    if name.startswith("BH_"): return bh_extra.table(name)
    if name.startswith("LUNG_"): return lung_extra.table(name)
    if name.startswith("ALLMET_"):
        _, st, pr, bb = name.split("_", 3); return allmet_table(st, pr, bb)
    raise KeyError(name)


TSNE_TEXT = r"The t-SNE plots are qualitative; we draw no conclusion from them beyond noting that the two classes overlap in all four embeddings, which is consistent with the moderate accuracies reported above (the fine-tuned training features come from a network that has seen those images)."


def ablrows():
    T = pd.read_csv(f"{RES}/tables/T8_ablation_kernel.csv"); names = ["sum (RBF + linear), original", "sum, features x 1/sqrt(d)", "RBF only", "RBF only, features x 1/sqrt(d)", "linear only"]; out = []
    for (st, pr, bb), g in T.groupby(["setting", "protocol", "backbone"], sort=False):
        cells = [g[g.kernel_variant == n].accuracy.iloc[0].replace("±", r"$\pm$") for n in names]
        out.append(f"{st} / {pr} / {bb} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out)


def build():
    _init_extra()
    t = open(f"{HERE}/main_template.tex", encoding="utf-8").read(); refs = open(f"{HERE}/refs.tex", encoding="utf-8").read()
    t = t.replace("@@REFS@@", refs)
    t = re.sub(r"@@TABLE\|([A-Za-z0-9_]+)@@", lambda m: table_block(m.group(1)), t)
    t = t.replace("@@HOLMALL@@", holm_all()).replace("@@HPSEL@@", hp_table())
    t = t.replace("@@ABLROWS@@", ablrows()).replace("@@TSNE@@", TSNE_TEXT)
    t = re.sub(r"@@FIG\|([^|@]+)\|([^|@]+)\|(wide|col)(?:\|([^@|]+))?@@", lambda m: figure(m.group(1), m.group(2), "fig:" + m.group(1).split("_")[0].lower(), m.group(3) == "wide", m.group(4)), t)
    miss = []
    def rep(m):
        try: return resolve(m.group(1))
        except Exception as e: miss.append((m.group(1), repr(e))); return "??"
    t = re.sub(r"@@([a-z0-9]+(?:\|[^@]*)?)@@", rep, t)  # key with or without arguments (e.g. @@lgfried@@ has none; they were left unresolved before this fix)
    if miss: print("UNRESOLVED:", miss)
    main_t, blocks = split_supp(t)
    supp_t = make_supplement(t, blocks)
    nums = supp_fig_numbers(supp_t)  # label -> S<number>, in source order (LaTeX numbers floats in source order); used by @@SREF|label@@ in the main text
    def sref(m):
        if m.group(1) not in nums: miss.append((m.group(1), "SREF label not in supplement")); return "??"
        return nums[m.group(1)]
    main_t = re.sub(r"@@SREF\|([^@]+)@@", sref, main_t); supp_t = re.sub(r"@@SREF\|([^@]+)@@", sref, supp_t)
    open(f"{HERE}/main.tex", "w", encoding="utf-8").write(main_t)
    open(f"{HERE}/supplement.tex", "w", encoding="utf-8").write(supp_t); return miss


def split_supp(t):
    """Blocks between %%SUPP_BEGIN <name> and %%SUPP_END go to supplement.tex (radar chart, error analysis, appendices A-C); main.tex keeps the rest (page limit of the main paper)."""
    blocks = {}
    def grab(m): blocks[m.group(1)] = m.group(2).rstrip("\n") + "\n"; return ""
    return re.sub(r"%%SUPP_BEGIN (\w+)\n(.*?)%%SUPP_END\n+", grab, t, flags=re.S), blocks


def make_supplement(t, blocks):
    pre = t[:t.index("\\begin{document}")]; title = re.search(r"\\title\{(.*)\}", t).group(1)
    err = blocks["error"].replace("\\section{Feature Space and Error Analysis}\\label{sec:error}", "\\subsection{Feature space and error analysis}\\label{sec:error}", 1)
    head = ("\\makeatletter\\renewcommand{\\thefigure}{S\\arabic{figure}}\\renewcommand{\\thetable}{S\\arabic{table}}\\makeatother\n"
            "\\title{Supplementary Material: " + title + "}\n\\author{[Author names and affiliations to be added]}\n\\maketitle\n"
            "\\noindent This supplement holds the figures and tables that were moved out of the main paper to respect its page limit. Every number comes from the result files of the project (\\texttt{results/*.csv}) through the same scripts as the main paper; nothing here was tuned or selected differently.\n\n")
    figs = "\\section{Additional figures}\\label{sec:suppfig}\n"
    if "roc" in blocks: figs += "\\subsection{ROC and precision--recall curves, score distribution}\n" + blocks["roc"] + "\n"
    if "confusion" in blocks: figs += "\\subsection{Confusion matrices}\n" + blocks["confusion"] + "\n"
    figs += blocks["radar"] + "\n"
    if "lungfig" in blocks: figs += "\\subsection{Lung: reported versus our accuracy}\n" + blocks["lungfig"] + "\n"
    return pre + "\\begin{document}\n" + head + figs + err + "\n\\appendix\n" + blocks["appendices"] + "\n\\end{document}\n"


def supp_fig_numbers(supp_t):
    """label -> 'S<n>' for every figure of the supplement, numbered in source order."""
    out = {}
    for n, m in enumerate(re.finditer(r"\\begin\{figure\*?\}.*?\\label\{([^}]+)\}", supp_t, flags=re.S), 1): out[m.group(1)] = f"S{n}"
    return out


if __name__ == "__main__":
    miss = build()
    if "--no-compile" not in sys.argv and shutil.which("pdflatex"):
        for doc in ("main", "supplement"):
            for _ in range(2):
                r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{doc}.tex"], cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(doc, "->", (r.stdout[-1500:] if r.returncode else "compiled"))
            if os.path.exists(f"{HERE}/{doc}.pdf"):
                from pypdf import PdfReader; print(f"{doc} pages:", len(PdfReader(f"{HERE}/{doc}.pdf").pages))
    sys.exit(1 if miss else 0)
