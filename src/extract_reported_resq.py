"""Parse ResQ (Guha et al., Applied Soft Computing 183 (2025) 113631) Tables 2, 4, 5 from Paper3_ResQ.pdf text -> results/BreakHis_paper_reported.csv
(label reported_in_paper). Values are copied verbatim from the PDF text layer (no rounding, no editing). BI Table 3 is in BI_paper_reported.csv."""
import os, re, pypdf, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); PDF = os.path.join(os.path.dirname(ROOT), "Paper3_ResQ.pdf")
pg = pypdf.PdfReader(PDF).pages
NUM = r"([0-9.]+) ± ([0-9.]+)"
ROW = re.compile(r"(Res(?:Net|Q)-\d+)\s+" + r"\s+".join([NUM] * 4) + r"\s+([0-9.]+)")
def rows(text):
    return [(m.group(1), *[float(m.group(i)) for i in range(2, 11)], float(m.group(10 + 1 - 1))) for m in ROW.finditer(text)]
out = []
def add(table, protocol, page_idx, start, end, mags_per_row):
    t = pg[page_idx].extract_text(); t = t[t.index(start):]; t = t[:t.index(end)] if end else t
    rs = []
    for m in ROW.finditer(t):
        g = m.groups(); rs.append((g[0], *map(float, g[1:])))
    return rs
t2 = add("Table 2", "random 3:1:1", 14, "Table 2", "Fig. 9", None)
t4 = add("Table 4", "patient-wise", 16, "Table 4", "Table 5", None)
t5 = add("Table 5", "uniform patient records", 16, "Table 5", "end-to-end", None)
mags = ["40X", "100X", "200X", "400X"]
assert len(t2) == 40 and len(t4) == 8 and len(t5) == 8, (len(t2), len(t4), len(t5))
cols = ["model", "acc_mean", "acc_std", "prec_mean", "prec_std", "recall_mean", "recall_std", "f1_mean", "f1_std", "mcc"]
def frame(rs, table, protocol, per):
    d = pd.DataFrame(rs, columns=cols); d.insert(0, "magnification", [mags[i // per] for i in range(len(d))])
    d.insert(0, "table", table); d.insert(1, "protocol_in_paper", protocol); return d
d = pd.concat([frame(t2, "Table 2", "random image-level 3:1:1 split (as stated for Table 2); table caption: classical vs hybrid networks", 10),
               frame(t4, "Table 4", "patient-wise split (train/validation/test share no patient)", 2),
               frame(t5, "Table 5", "patient records uniformly distributed across train/validation/test", 2)])
d.insert(0, "label", "reported_in_paper"); d["dataset"] = "BreakHis"
d["source"] = "Guha et al., Applied Soft Computing 183 (2025) 113631, Paper3_ResQ.pdf, PDF page " + d.table.map({"Table 2": "15", "Table 4": "17", "Table 5": "17"})
d.to_csv(os.path.join(ROOT, "results", "BreakHis_paper_reported.csv"), index=False); print(d.groupby(["table", "magnification"]).size().to_string()); print(d[(d.table == "Table 4")][["magnification", "model", "acc_mean", "acc_std"]].to_string(index=False))
