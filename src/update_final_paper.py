"""Rank result tables, highlight the RFRKM family, and rebuild table-backed figures.

The editable paper in deliverables/final_paper.docx remains the source of truth.
Ranks are added to the values already in its tables; no experiment is rerun and
no result value is invented. Figures 11-16 and 18 are regenerated from those
tables. The t-SNE figure is retained because its coordinates are not table data.
"""

from __future__ import annotations

import re
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "deliverables" / "final_paper.docx"
GOLD = "FFF2CC"
PALE_GOLD = "FFF8E1"
BLUE = "4472C4"
RED = "C0504D"
GREEN = "70AD47"
INK = "#243447"
TABLE_CAPTIONS = {
    1: "Table 1. Search spaces (60 sampled configurations per model). Gold shading marks the RFRKM family. This is a methods table, so no performance rank applies.",
    2: "Table 2. ResQ numbers printed in its paper against our numbers. The protocols differ (their folds and patient lists are not published), so this table is context only. ResQ BreakHis: mean of its patient-wise Table 4 over the four magnifications; BI: 5-fold values of its Table 3. Parenthetic ranks are within each dataset column; higher accuracy ranks first. Gold shading marks RFRKM.",
    3: "Table 3. BreakHis, pre-registered features, patient-wise splits (20 runs; duplicate test copies removed). Rank is by mean test accuracy in the full comparison; only selected rows are shown. RFRKM model: paired difference in pooled accuracy. ResQ-50 and ResNet-50 are end-to-end networks on the same splits; all other rows share one feature set. Gold shading marks RFRKM-final.",
    4: "Table 4. BI, pre-registered features, 5-fold cross-validation (285 images). Rank is by mean test accuracy in the full comparison; only selected rows are shown. The ResQ paper reports 87.04% (ResQ-50) and 83.33% (ResNet-50) on its own folds. Gold shading marks RFRKM-final.",
    5: "Table 5. BreakHis, pre-registered features: accuracy (%) by magnification (5 splits each). Parenthetic ranks are within each magnification; higher accuracy ranks first. Gold shading marks RFRKM-final.",
    6: "Table 6. BI, frozen Phikon-v2 features, 5-fold cross-validation. Rank is by mean test accuracy in the full comparison; only selected rows are shown. Gold shading marks RFRKM-final.",
    7: "Table 7. BreakHis, frozen Phikon-v2 features, patient-wise splits (20 runs; duplicate copies removed). Rank is by mean test accuracy in the full comparison; only selected rows are shown. Gold shading marks RFRKM-final.",
    8: "Table 8. BreakHis, Phikon-v2 features: accuracy (%) by magnification. Parenthetic ranks are within each magnification; higher accuracy ranks first. Gold shading marks RFRKM-final.",
    9: "Table 11. All feature variants: RFRKM-final mean validation and test accuracy (%). Test ranks in parentheses are assigned within each dataset; validation scores remain unranked. The variant is chosen by validation accuracy only. †Headline setting fixed by the pre-registered rule. ‡Added afterwards; its validation split has duplicate copies removed (Section 4.2). Gold shading marks the headline and Phikon-v2 feature settings.",
    10: "Table 12. BI, frozen ImageNet features, robust 5×2 CV (10 outer folds): test accuracy (mean±std over folds) and ROC-AUC (mean). Parenthetic ranks are by mean accuracy within each backbone; AUC is shown without rank. Bold = highest mean accuracy among the compared rows. Gold shading marks the RFRKM family.",
    11: "Table 13. Kernel ablation (test accuracy %, mean±std); robust protocol (10 folds) and paper-style (5 seeds). Ranks in parentheses are within each setting row; higher accuracy ranks first. Gold shading marks the RFRKM sum variants.",
    12: "Table 14. Fit time (s, median of 7), inference time (ms/image) and numbers kept at inference; ResNet-50 features, 249 training samples, single thread. Ranks are separate within each metric; lower time/storage ranks first. Gold shading marks the RFRKM family.",
}
FIG_CAPTIONS = {
    11: "Fig. 11. Test accuracy by magnification for the methods listed in Tables 5 and 8. Each panel uses only the values reported in its source table; higher is better.",
    12: "Fig. 12. Mean test accuracy for ranked rows reported in Tables 3, 4, 6 and 7. Panels show the four reported dataset-feature settings; blank or unranked variants are not inferred.",
    13: "Fig. 13. Paired accuracy difference, RFRKM-final minus each comparator, with the 95% intervals reported in Tables 3, 4, 6 and 7. Positive values favor RFRKM-final; intervals crossing zero are inconclusive.",
    14: "Fig. 14. Mean ROC-AUC values for ranked rows reported in Tables 3, 4, 6 and 7. These are table-reported per-run means, not pooled ROC curves.",
    15: "Fig. 15. Sensitivity and specificity reported for ranked rows in Tables 3, 4, 6 and 7. Cell values are percentages; rows follow each source table.",
    16: "Fig. 16. Validation accuracy against test accuracy for each feature variant in Table 11. Numeric labels follow table row order; the dashed line marks equal validation and test accuracy.",
    18: "Fig. 18. (a) Fit time against inference time for models in Table 14 (log scales). (b) Accuracy rank of the RFRKM family across the three backbones in Table 12; lower rank is better.",
}


def text(cell) -> str:
    return cell.text.strip()


def set_cell_text(cell, value: str) -> None:
    if not cell.paragraphs:
        cell.add_paragraph()
    p = cell.paragraphs[0]
    if p.runs:
        p.runs[0].text = value
        for run in p.runs[1:]:
            run.text = ""
    else:
        p.add_run(value)
    for extra in cell.paragraphs[1:]:
        for run in extra.runs:
            run.text = ""


def shade(cell, fill: str, bold: bool = False) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)
    if bold:
        for p in cell.paragraphs:
            for run in p.runs:
                if run.text.strip():
                    run.bold = True


def mark_row(table, row_index: int, fill: str = GOLD) -> None:
    for cell in table.rows[row_index].cells:
        shade(cell, fill, bold=True)


def numeric(cell) -> float | None:
    raw = re.sub(r"\s*\(#\d+(?:\.\d+)?\)\s*$", "", text(cell)).replace(",", "")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", raw)
    return float(match.group()) if match else None


def rank(values: list[float], higher_is_better: bool = True) -> list[int]:
    order = sorted(values, reverse=higher_is_better)
    return [order.index(value) + 1 for value in values]


def add_rank(cell, rank_value: int) -> None:
    raw = re.sub(r"\s*\(#\d+(?:\.\d+)?\)\s*$", "", text(cell))
    set_cell_text(cell, f"{raw} (#{rank_value})")


def accuracy(cell) -> float | None:
    return numeric(cell)


def model_name(row) -> str:
    return text(row.cells[1]) if len(row.cells) > 1 else text(row.cells[0])


def update_tables(doc) -> None:
    tables = doc.tables
    if len(tables) != 12:
        raise ValueError(f"Expected 12 DOCX table objects (numbered Tables 1-8 and 11-14), found {len(tables)}")

    # Table 1: search-space description, no rank can be supported.
    mark_row(tables[0], 1, GOLD)

    # Table 2: rank the two dataset columns independently.
    t = tables[1]
    data_rows = [i for i in range(1, len(t.rows))]
    for col in (1, 2):
        vals = [numeric(t.rows[i].cells[col]) for i in data_rows]
        if any(v is None for v in vals):
            raise ValueError("Table 2 has a non-numeric accuracy value")
        ranks = rank([v for v in vals if v is not None])
        for i, r in zip(data_rows, ranks):
            add_rank(t.rows[i].cells[col], r)
    for i in data_rows:
        if "RFRKM" in text(t.rows[i].cells[0]):
            mark_row(t, i)

    # Existing overall ranks remain authoritative in Tables 3, 4, 6 and 7.
    for table_index in (2, 3, 5, 6):
        t = tables[table_index]
        for i in range(1, len(t.rows)):
            if "RFRKM-final (proposed)" in " ".join(text(c) for c in t.rows[i].cells):
                mark_row(t, i)

    # Tables 5 and 8: one competition rank per magnification column.
    for table_index in (4, 7):
        t = tables[table_index]
        for col in range(1, len(t.columns)):
            rows = [i for i in range(1, len(t.rows))]
            vals = [numeric(t.rows[i].cells[col]) for i in rows]
            if any(v is None for v in vals):
                raise ValueError(f"Table {table_index + 1} contains a non-numeric accuracy")
            for i, r in zip(rows, rank([v for v in vals if v is not None])):
                add_rank(t.rows[i].cells[col], r)
        for i in range(1, len(t.rows)):
            if "RFRKM-final" in text(t.rows[i].cells[0]):
                mark_row(t, i)

    # Numbered Table 11 (object 9): rank test accuracy by dataset, not validation.
    t = tables[8]
    for col in (2, 4):
        rows = [i for i in range(2, len(t.rows))]
        vals = [numeric(t.rows[i].cells[col]) for i in rows]
        if any(v is None for v in vals):
            raise ValueError("Table 11 has a non-numeric test accuracy")
        for i, r in zip(rows, rank([v for v in vals if v is not None])):
            add_rank(t.rows[i].cells[col], r)
    for i in range(2, len(t.rows)):
        if "†" in " ".join(text(c) for c in t.rows[i].cells) or "‡" in " ".join(text(c) for c in t.rows[i].cells):
            mark_row(t, i)

    # Numbered Table 12 (object 10): rank accuracy separately per backbone.
    t = tables[9]
    for col in (1, 3, 5):
        rows = list(range(2, len(t.rows)))
        vals = [accuracy(t.rows[i].cells[col]) for i in rows]
        if any(v is None for v in vals):
            raise ValueError("Table 12 has a non-numeric accuracy")
        for i, r in zip(rows, rank([v for v in vals if v is not None])):
            add_rank(t.rows[i].cells[col], r)
    for i in range(2, len(t.rows)):
        name = text(t.rows[i].cells[0])
        if "RFRKM-final (proposed)" in name:
            mark_row(t, i, GOLD)
        elif "RFRKM" in name:
            mark_row(t, i, PALE_GOLD)

    # Numbered Table 13 (object 11): rank five ablations within each setting.
    t = tables[10]
    for i in range(1, len(t.rows)):
        cells = t.rows[i].cells[1:]
        vals = [numeric(c) for c in cells]
        if any(v is None for v in vals):
            raise ValueError("Table 13 has a non-numeric ablation score")
        row_ranks = rank([v for v in vals if v is not None])
        for c, r in zip(cells, row_ranks):
            add_rank(c, r)
        best = max(v for v in vals if v is not None)
        for c, v in zip(cells, vals):
            if v == best:
                shade(c, "E2F0D9", bold=True)
    for i in range(len(t.rows)):
        for c in t.rows[i].cells[1:3]:
            if i == 0:
                shade(c, GOLD, bold=True)
            elif c._tc.tcPr.find(qn("w:shd")) is None:
                shade(c, PALE_GOLD)

    # Numbered Table 14 (object 12): lower is better for each independent metric.
    t = tables[11]
    for col in (1, 2, 3):
        rows = list(range(1, len(t.rows)))
        vals = [numeric(t.rows[i].cells[col]) for i in rows]
        if any(v is None for v in vals):
            raise ValueError("Table 14 has a non-numeric runtime/storage value")
        for i, r in zip(rows, rank([v for v in vals if v is not None], higher_is_better=False)):
            add_rank(t.rows[i].cells[col], r)
    for i in range(1, len(t.rows)):
        if "RFRKM" in text(t.rows[i].cells[0]):
            mark_row(t, i)


def write_paragraph(p, value: str) -> None:
    if p.runs:
        p.runs[0].text = value
        for run in p.runs[1:]:
            run.text = ""
    else:
        p.add_run(value)


def update_captions(doc) -> None:
    for p in doc.paragraphs:
        match = re.match(r"Table\s+(\d+)\.", p.text.strip())
        if match and int(match.group(1)) in TABLE_CAPTIONS:
            write_paragraph(p, TABLE_CAPTIONS[int(match.group(1))])
        match = re.match(r"Fig\.\s*(\d+)\.", p.text.strip())
        if match and int(match.group(1)) in FIG_CAPTIONS:
            write_paragraph(p, FIG_CAPTIONS[int(match.group(1))])


def values_from_cell(cell) -> float:
    value = numeric(cell)
    if value is None:
        raise ValueError(f"Could not parse numeric table cell: {text(cell)!r}")
    return value


def labels_and_values(table, row_start=1, name_col=0, value_cols=None):
    rows = []
    for i in range(row_start, len(table.rows)):
        name = text(table.rows[i].cells[name_col])
        if name:
            values = [values_from_cell(table.rows[i].cells[c]) for c in value_cols]
            rows.append((name, values, i))
    return rows


def color_for(name: str) -> str:
    if "RFRKM" in name:
        return "#D8A31A"
    if "ResQ" in name:
        return "#8E6BBE"
    if "ResNet-50" in name:
        return "#72A7D8"
    return "#4F81BD"


def figure11(doc, path: Path) -> None:
    panels = [(doc.tables[4], "Fused CNN features"), (doc.tables[7], "Phikon-v2 features")]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    colors = [color_for(text(row.cells[0])) for row in doc.tables[4].rows[1:]]
    for ax, (table, title) in zip(axes, panels):
        metrics = list(range(1, len(table.columns)))
        series = labels_and_values(table, 1, 0, metrics)
        x = np.arange(len(metrics))
        width = 0.8 / max(1, len(series))
        for j, (name, vals, _) in enumerate(series):
            pos = x - 0.4 + width / 2 + j * width
            ax.bar(pos, vals, width=width, color=color_for(name), edgecolor="white", label=name)
        ax.set_title(title, color=INK, fontweight="bold")
        ax.set_xticks(x, [text(table.rows[0].cells[c]) for c in metrics])
        ax.grid(axis="y", alpha=.2)
        ax.set_ylim(60, 100)
    axes[0].set_ylabel("Test accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5, -.02))
    fig.tight_layout(rect=(0, .12, 1, 1))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def comparison_rows(table):
    rows = []
    for i in range(1, len(table.rows)):
        cells = table.rows[i].cells
        r = numeric(cells[0])
        acc = numeric(cells[2]) if len(cells) > 2 else None
        name = text(cells[1]) if len(cells) > 1 else ""
        if r is not None and acc is not None and name:
            rows.append((name, acc, int(r)))
    return rows


def figure12(doc, path: Path) -> None:
    settings = [
        (doc.tables[2], "BreakHis · fused CNN"),
        (doc.tables[3], "BI · fused CNN"),
        (doc.tables[5], "BI · Phikon-v2"),
        (doc.tables[6], "BreakHis · Phikon-v2"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, (table, title) in zip(axes.flat, settings):
        rows = comparison_rows(table)
        names = [r[0].replace(" (proposed)", "") for r in rows]
        vals = [r[1] for r in rows]
        ranks = [r[2] for r in rows]
        y = np.arange(len(rows))
        ax.barh(y, vals, color=[color_for(r[0]) for r in rows], edgecolor="white")
        ax.set_yticks(y, names, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(title, color=INK, fontweight="bold")
        ax.set_xlabel("Mean test accuracy (%)")
        ax.grid(axis="x", alpha=.2)
        for yy, val, rk in zip(y, vals, ranks):
            ax.text(val + .12, yy, f"#{rk}", va="center", fontsize=7, color=INK)
        ax.set_xlim(max(0, min(vals) - 7), max(vals) + 5)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def difference_rows(table):
    out = []
    for i in range(1, len(table.rows)):
        cells = table.rows[i].cells
        if len(cells) < 9 or numeric(cells[0]) is None:
            continue
        name = text(cells[1])
        diff_text = text(cells[7]).replace("−", "-")
        m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]", diff_text)
        if m:
            out.append((name, float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return out


def figure13(doc, path: Path) -> None:
    settings = [
        (doc.tables[2], "BreakHis · fused CNN"),
        (doc.tables[3], "BI · fused CNN"),
        (doc.tables[5], "BI · Phikon-v2"),
        (doc.tables[6], "BreakHis · Phikon-v2"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    for ax, (table, title) in zip(axes.flat, settings):
        rows = difference_rows(table)
        ys = np.arange(len(rows))
        for y, (name, diff, low, high) in zip(ys, rows):
            ax.errorbar(diff, y, xerr=[[diff-low], [high-diff]], fmt="o", color=color_for(name),
                        ecolor=color_for(name), capsize=2, markersize=4)
        ax.axvline(0, color="#666666", linewidth=1, linestyle="--")
        ax.set_yticks(ys, [r[0] for r in rows], fontsize=7)
        ax.invert_yaxis()
        ax.set_title(title, color=INK, fontweight="bold")
        ax.set_xlabel("Accuracy difference (percentage points)")
        ax.grid(axis="x", alpha=.18)
        if rows:
            limits = [min(r[2] for r in rows), max(r[3] for r in rows)]
            pad = max(0.5, (limits[1]-limits[0])*.08)
            ax.set_xlim(limits[0]-pad, limits[1]+pad)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def figure14(doc, path: Path) -> None:
    settings = [
        (doc.tables[2], "BreakHis · fused CNN"),
        (doc.tables[3], "BI · fused CNN"),
        (doc.tables[5], "BI · Phikon-v2"),
        (doc.tables[6], "BreakHis · Phikon-v2"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, (table, title) in zip(axes.flat, settings):
        rows = []
        for i in range(1, len(table.rows)):
            cells = table.rows[i].cells
            if len(cells) >= 7 and numeric(cells[0]) is not None:
                rows.append((text(cells[1]), values_from_cell(cells[6]), int(numeric(cells[0]))))
        y = np.arange(len(rows))
        ax.scatter([r[1] for r in rows], y, s=44, c=[color_for(r[0]) for r in rows], zorder=3)
        ax.set_yticks(y, [f"{r[0]}  (#{r[2]})" for r in rows], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(.5, 1.02)
        ax.set_xlabel("Mean ROC-AUC")
        ax.set_title(title, color=INK, fontweight="bold")
        ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def figure15(doc, path: Path) -> None:
    settings = [
        (doc.tables[2], "BreakHis · fused CNN"),
        (doc.tables[3], "BI · fused CNN"),
        (doc.tables[5], "BI · Phikon-v2"),
        (doc.tables[6], "BreakHis · Phikon-v2"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4))
    for ax, (table, title) in zip(axes.flat, settings):
        rows = []
        for i in range(1, len(table.rows)):
            cells = table.rows[i].cells
            if len(cells) >= 5 and numeric(cells[0]) is not None:
                rows.append((text(cells[1]), values_from_cell(cells[3]), values_from_cell(cells[4])))
        arr = np.asarray([[r[1], r[2]] for r in rows], dtype=float)
        ax.imshow(arr, cmap="YlGnBu", vmin=40, vmax=100, aspect="auto")
        ax.set_yticks(np.arange(len(rows)), [r[0] for r in rows], fontsize=7)
        ax.set_xticks([0, 1], ["Sensitivity", "Specificity"])
        ax.set_title(title, color=INK, fontweight="bold")
        for y, row in enumerate(arr):
            for x, val in enumerate(row):
                ax.text(x, y, f"{val:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if val > 82 else INK)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def feature_values(doc):
    table = doc.tables[8]
    rows = []
    for i in range(2, len(table.rows)):
        c = table.rows[i].cells
        rows.append((i-1, text(c[0]).replace("†", "").replace("‡", ""),
                     values_from_cell(c[1]), values_from_cell(c[2]),
                     values_from_cell(c[3]), values_from_cell(c[4])))
    return rows


def figure16(doc, path: Path) -> None:
    rows = feature_values(doc)
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 5.8))
    configs = [(0, 1, 2, "BreakHis"), (1, 3, 4, "BI")]
    for ax, (_, val_col, test_col, title) in zip(axes, configs):
        vals = [r[val_col+1] for r in rows]
        tests = [r[test_col+1] for r in rows]
        ax.scatter(vals, tests, s=45, color="#0F9D9A", edgecolor="white", linewidth=.7)
        for row, x, y in zip(rows, vals, tests):
            ax.annotate(str(row[0]), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
        lo = min(vals + tests) - 1
        hi = max(vals + tests) + 1
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#888888", linewidth=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Validation accuracy (%)")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title(title, color=INK, fontweight="bold")
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def figure18(doc, path: Path) -> None:
    time_table, result_table = doc.tables[11], doc.tables[9]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4))
    ax = axes[0]
    rows = labels_and_values(time_table, 1, 0, [1, 2])
    offsets = {"RFRKM": (12, 13), "RFRKM-scaled": (12, -20), "SVM-RBF": (5, 5),
               "SVM-linear": (5, 5), "LogReg": (5, 4), "RandomForest": (-70, 5),
               "KNN": (5, -10), "Ridge": (5, 6), "RVFL": (5, -12)}
    for name, (fit, infer), _ in rows:
        ax.scatter(fit, infer, color=color_for(name), s=45)
        ax.annotate(name, (fit, infer), xytext=offsets.get(name, (4, 4)),
                    textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Fit time (s, lower is better)")
    ax.set_ylabel("Inference (ms/image, lower is better)")
    ax.set_title("Runtime · Table 14", color=INK, fontweight="bold")
    ax.grid(alpha=.2, which="both")

    ax = axes[1]
    backbones = ["ResNet-50", "EfficientNet-B0", "DenseNet-121"]
    columns = [1, 3, 5]
    names = [text(row.cells[0]) for row in result_table.rows[2:]]
    rank_cols = []
    for col in columns:
        vals = [values_from_cell(row.cells[col]) for row in result_table.rows[2:]]
        rank_cols.append(rank(vals))
    family_colors = {"RFRKM": "#C58A00", "RFRKM-scaled": "#E6B947", "RFRKM-final (proposed)": "#D8A31A"}
    for name in ("RFRKM", "RFRKM-scaled", "RFRKM-final (proposed)"):
        idx = names.index(name)
        vals = [rank_cols[j][idx] for j in range(3)]
        ax.plot(backbones, vals, marker="o", linewidth=2, color=family_colors[name], label=name)
        for j, value in enumerate(vals):
            ax.annotate(f"#{value}", (j, value), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=7)
    ax.invert_yaxis()
    ax.set_ylabel("Accuracy rank (lower is better)")
    ax.set_title("RFRKM family · Table 12", color=INK, fontweight="bold")
    ax.set_yticks(range(1, 10))
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_figures(doc, folder: Path) -> dict[int, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    builders = {11: figure11, 12: figure12, 13: figure13, 14: figure14,
                15: figure15, 16: figure16, 18: figure18}
    outputs = {}
    for number, builder in builders.items():
        out = folder / f"figure-{number:02d}.png"
        builder(doc, out)
        outputs[number] = out
    return outputs


def replace_embedded_images(docx_path: Path, outputs: dict[int, Path]) -> None:
    ns = {
        "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    }
    rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    tmp = docx_path.with_suffix(".rebuilt.docx")
    with zipfile.ZipFile(docx_path, "r") as source:
        rel_root = ET.fromstring(source.read("word/_rels/document.xml.rels"))
        rels = {el.get("Id"): el.get("Target") for el in rel_root.findall(f"{{{rel_ns}}}Relationship")}
        document = ET.fromstring(source.read("word/document.xml"))
        drawing_targets = []
        for drawing in document.iter(f"{{{ns['w']}}}drawing"):
            rid = next((blip.get(f"{{{ns['r']}}}embed") for blip in drawing.iter(f"{{{ns['a']}}}blip")
                        if blip.get(f"{{{ns['r']}}}embed")), None)
            if rid and rid in rels:
                drawing_targets.append("word/" + rels[rid].replace("..", "word/.."))
        replacements = {}
        for number, image_path in outputs.items():
            if number > len(drawing_targets):
                raise ValueError(f"DOCX has no embedded figure {number}")
            target = drawing_targets[number - 1]
            target = str(Path(target.replace("/", "\\"))).replace("\\", "/")
            replacements[target] = image_path.read_bytes()
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dest:
            for item in source.infolist():
                data = replacements.get(item.filename)
                if data is None:
                    data = source.read(item.filename)
                dest.writestr(item, data)
    tmp.replace(docx_path)


def main() -> None:
    if not DOCX.exists():
        raise FileNotFoundError(DOCX)
    doc = Document(DOCX)
    update_tables(doc)
    update_captions(doc)
    with tempfile.TemporaryDirectory(prefix="final-paper-figures-") as temp:
        outputs = make_figures(doc, Path(temp))
        doc.save(DOCX)
        replace_embedded_images(DOCX, outputs)
    print(f"Updated {len(doc.tables)} tables and regenerated figures {', '.join(map(str, outputs))} in {DOCX.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
