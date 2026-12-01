"""layout_change.py: change IEEEtran -> article/newtx/A4 twocolumn layout.
Run once, after patch_lung.py has already been applied to main_template.tex.
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
fp = os.path.join(HERE, "main_template.tex")
s = open(fp, encoding="utf-8").read()

# ── 1. Replace preamble (everything before \begin{document}) ─────────────────
doc_start = s.index(r"\begin{document}")
NEW_PREAMBLE = r"""\documentclass[10pt,a4paper,twocolumn]{article}
\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage[top=2.0cm,bottom=2.5cm,left=1.9cm,right=1.9cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{xcolor}
\usepackage{colortbl}
\usepackage{cite}
\usepackage{url}
\usepackage{fancyhdr}
\usepackage[framemethod=default]{mdframed}
\usepackage{enumitem}
\usepackage[labelfont=bf,labelsep=period,font=small]{caption}
\usepackage{microtype}
\renewcommand{\figurename}{Fig.}
\newcommand{\pending}[1]{\textcolor{red}{\textit{[PENDING: #1]}}}
\newcommand{\verify}{\textcolor{red}{[VERIFY]}}
\hyphenation{RFRKM}
%% Section numbering: 1. / 1.1.
\renewcommand{\thesection}{\arabic{section}.}
\renewcommand{\thesubsection}{\arabic{section}.\arabic{subsection}.}
%% Running header (page 2+); plain style for page 1
\pagestyle{fancy}
\fancyhf{}
\fancyhead[R]{\small\itshape RFRKM on deep image features: a controlled evaluation}
\fancyfoot[C]{\small\thepage}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\small\thepage}}
\AtBeginDocument{\thispagestyle{plain}}
%% RFRKM table row shading
\definecolor{rfrkm@bg}{RGB}{215,228,245}
\newcommand{\rfrkmrow}{\rowcolor{rfrkm@bg}}
"""
s = NEW_PREAMBLE + s[doc_start:]

# ── 2. Extract abstract and keywords ─────────────────────────────────────────
abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", s, re.DOTALL)
if not abs_m:
    raise ValueError("abstract not found")
abstract = abs_m.group(1).strip()

kw_m = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", s, re.DOTALL)
if not kw_m:
    raise ValueError("IEEEkeywords not found")
kws_raw = kw_m.group(1).strip()
# one keyword per line for the KEYWORDS column
kws_lines = "\\\\\n".join(k.strip() for k in kws_raw.split(","))

# ── 3. Build the twocolumn[...] header block ─────────────────────────────────
title_m = re.search(r"\\title\{(.*?)\}", s, re.DOTALL)
if not title_m:
    raise ValueError("title not found")
title_text = title_m.group(1).strip().replace("\n", " ")

NEW_HEADER = (
r"""\thispagestyle{plain}
\twocolumn[{%%
\centering
{\Large\bfseries """ + title_text + r"""}\\[6pt]
{\normalsize [Author names and affiliations to be added]}
\vspace{8pt}

\noindent\rule{\textwidth}{0.4pt}
\vspace{6pt}

\begin{mdframed}[linewidth=0.8pt,innertopmargin=5pt,innerbottommargin=5pt,
                  innerleftmargin=8pt,innerrightmargin=8pt,
                  skipabove=0pt,skipbelow=0pt]
\textbf{HIGHLIGHTS}
\begin{itemize}[topsep=1pt,itemsep=0pt,leftmargin=14pt,label=\textbullet]
\item RFRKM and seven baselines get identical features, splits and 60 tuning configurations.
\item Only the product $Cc_1$ matters; a $1/\sqrt{d}$-scaled variant is chosen on validation data only.
\item RFRKM-final is competitive but not significantly better than the best baseline on breast images.
\item Lung images saturate near 100\% accuracy; exact duplicates are present in the test split.
\end{itemize}
\end{mdframed}
\vspace{6pt}

\noindent\rule{\textwidth}{0.4pt}
\vspace{6pt}

\noindent
\begin{minipage}[t]{0.26\textwidth}
\raggedright
\textbf{KEYWORDS}\\[5pt]
""" + kws_lines + r"""
\end{minipage}%
\hfill%
\begin{minipage}[t]{0.72\textwidth}
\raggedright
\textbf{ABSTRACT}\\[5pt]
""" + abstract + r"""
\end{minipage}
\vspace{10pt}

\noindent\rule{\textwidth}{0.4pt}
\vspace{12pt}
}]"""
)

# Replace the old IEEEtran header block
old_block_start = s.index(r"\title{")
old_block_end = s.index(r"\end{IEEEkeywords}") + len(r"\end{IEEEkeywords}")
old_block = s[old_block_start:old_block_end]
s = s.replace(old_block, NEW_HEADER, 1)

# ── 4. Remove \IEEEPARstart{X}{rest} -> Xrest ────────────────────────────────
s = re.sub(r"\\IEEEPARstart\{([^}]+)\}\{([^}]+)\}",
           lambda m: m.group(1) + m.group(2), s)

# ── 5. RFRKM row shading in tab:spaces (static template table) ───────────────
s = s.replace(
    "RFRKM, RFRKM-scaled &",
    r"\rfrkmrow RFRKM (proposed), RFRKM-scaled &",
    1,
)

# ── 6. Dataset footnotes ──────────────────────────────────────────────────────
# BI dataset
s = s.replace(
    r"\textbf{Bioimaging2015 (BI)} consists of",
    r"\textbf{Bioimaging2015 (BI)}\footnote{Available at "
    r"\url{https://bioimaging.inesctec.pt/challenge.html}.} consists of",
    1,
)
# BreakHis
s = s.replace(
    r"\textbf{BreakHis} \cite{spanhol2016} contains",
    r"\textbf{BreakHis}\footnote{Available at "
    r"\url{https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/}.}"
    r" \cite{spanhol2016} contains",
    1,
)
# Lung dataset
s = s.replace(
    r"A \textbf{lung cancer dataset} (used by \cite{tomal2026}) contains",
    r"A \textbf{lung cancer dataset}\footnote{Lung and colon histopathological image dataset, "
    r"available at \url{https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images}.}"
    r" (used by \cite{tomal2026}) contains",
    1,
)

# ── 7. Write back ─────────────────────────────────────────────────────────────
open(fp, "w", encoding="utf-8").write(s)
print("layout_change.py done.")
