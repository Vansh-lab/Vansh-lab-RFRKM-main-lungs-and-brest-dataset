"""Comparison flow diagram: RFRKM (ours) vs ResQ vs Distill-FusionNet.
Saves figures/FC1_method_comparison.png + .pdf at 300 dpi."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, FancyArrow
import matplotlib.patheffects as pe

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "font.family": "DejaVu Sans", "figure.dpi": 100, "savefig.dpi": 300,
})

# ── colour palette (colorblind-safe, same as figures.py) ─────────────────────
C = {
    "rfrkm":   "#D55E00",   # orange-red
    "resq":    "#0072B2",   # blue
    "distill": "#009E73",   # green
    "shared":  "#F3F3F3",
    "border":  "#444444",
    "arrow":   "#444444",
    "table_h": "#DDDDDD",
}

fig = plt.figure(figsize=(11.5, 6.4))

# ── layout: three rows (one per method), then a comparison strip ──────────────
# We use axes for the diagram area (top) and the table strip (bottom).
ax = fig.add_axes([0, 0.22, 1, 0.78])  # flow diagram
ax.set_xlim(0, 11.5); ax.set_ylim(0, 5.0); ax.axis("off")

at = fig.add_axes([0, 0, 1, 0.21])    # table strip
at.set_xlim(0, 11.5); at.set_ylim(0, 1.0); at.axis("off")


def rbox(ax, x, y, w, h, text, fc, ec, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.03,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.4, zorder=2))
    weight = "bold" if bold else "normal"
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, weight=weight, zorder=3, wrap=True,
            multialignment="center")


def arr(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=C["arrow"],
                                lw=1.3, mutation_scale=12), zorder=4)


# ── row y positions (top of each row) ────────────────────────────────────────
BH = 0.78   # box height
ROW = [4.05, 2.55, 1.05]  # y bottom of each method row
LABEL_X = 0.08
BOX_H = BH

# ── column x starts ──────────────────────────────────────────────────────────
# col widths: label(1.0) | image(1.1) | backbone(1.5) | step3(1.5) | step4(1.5) | head(1.4) | output(1.0)
COL_X = [1.05, 2.25, 3.85, 5.45, 7.05, 8.55, 9.75]
COL_W = [1.1,  1.5,  1.5,  1.5,  1.4,  1.0]

# ── Method labels on left ─────────────────────────────────────────────────────
for row_y, (label, color) in zip(ROW, [
    ("RFRKM\n(ours)", C["rfrkm"]),
    ("ResQ\n[25]",    C["resq"]),
    ("Distill-\nFusionNet\n[26]", C["distill"]),
]):
    ax.text(LABEL_X + 0.5, row_y + BH / 2, label, ha="center", va="center",
            fontsize=9, weight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, lw=1.4))

# ── RFRKM row ─────────────────────────────────────────────────────────────────
row_y = ROW[0]
ec = C["rfrkm"]; fc_light = "#FBE9E0"
boxes_r = [
    (COL_X[0], "Image\n(breast /\nlung)", C["shared"],  C["border"]),
    (COL_X[1], "Frozen\nbackbone\n(ResNet-50 /\nEfficientNet-B0 /\nDenseNet-121)", fc_light, ec),
    (COL_X[2], "Standardize\n+ 1/$\\sqrt{d}$\nscaling\n(RFRKM-scaled)", fc_light, ec),
    (COL_X[3], "RFRKM head\nRBF + linear\nkernel,\nclosed-form\nsolve", fc_light, ec),
    (COL_X[4], "Benign /\nMalignant", C["shared"],  C["border"]),
]
for i, (x, txt, fc, ec_) in enumerate(boxes_r):
    rbox(ax, x, row_y, COL_W[i], BOX_H, txt, fc, ec_, fs=8)
    if i > 0:
        arr(ax, x - 0.02, row_y + BOX_H / 2, x + 0.02, row_y + BOX_H / 2)
# fit-time note
ax.text(COL_X[3] + COL_W[3] / 2, row_y - 0.18,
        "fit: 0.02–0.04 s, no back-prop", ha="center", fontsize=7.5,
        color=C["rfrkm"], style="italic")

# ── ResQ row ──────────────────────────────────────────────────────────────────
row_y = ROW[1]
ec = C["resq"]; fc_light = "#E0EEF8"
boxes_q = [
    (COL_X[0], "Image\n(breast)", C["shared"],  C["border"]),
    (COL_X[1], "ResNet\n(fine-tuned\nend-to-end)", fc_light, ec),
    (COL_X[2], "1 scalar\nfeature", fc_light, ec),
    (COL_X[3], "1-qubit\nvariational\nquantum\ncircuit\n(simulator)", fc_light, ec),
    (COL_X[4], "Class", C["shared"],  C["border"]),
]
for i, (x, txt, fc, ec_) in enumerate(boxes_q):
    rbox(ax, x, row_y, COL_W[i], BOX_H, txt, fc, ec_, fs=8)
    if i > 0:
        arr(ax, x - 0.02, row_y + BOX_H / 2, x + 0.02, row_y + BOX_H / 2)

# ── Distill-FusionNet row ─────────────────────────────────────────────────────
row_y = ROW[2]
ec = C["distill"]; fc_light = "#D9F0E8"
boxes_d = [
    (COL_X[0], "Image\n(lung)", C["shared"],  C["border"]),
    (COL_X[1], "Teacher\nEfficientNet-B0\n(fine-tuned)", fc_light, ec),
    (COL_X[2], "Knowledge\ndistillation", fc_light, ec),
    (COL_X[3], "Student\nCNN\n(~11K params)\n+ Grad-CAM++", fc_light, ec),
    (COL_X[4], "Class +\nsaliency", C["shared"],  C["border"]),
]
for i, (x, txt, fc, ec_) in enumerate(boxes_d):
    rbox(ax, x, row_y, COL_W[i], BOX_H, txt, fc, ec_, fs=8)
    if i > 0:
        arr(ax, x - 0.02, row_y + BOX_H / 2, x + 0.02, row_y + BOX_H / 2)

# ── column header labels ──────────────────────────────────────────────────────
headers = ["Input", "Backbone", "Preprocessing /\nIntermediate", "Final\nclassifier", "Output"]
for x, w, h in zip(COL_X, COL_W, headers):
    ax.text(x + w / 2, 4.95, h, ha="center", va="center",
            fontsize=8, color="#555555", style="italic")

# ── comparison table strip ───────────────────────────────────────────────────
# columns: Method | Backbone trained? | Final classifier | Speed (fit)
TBL_X = [0.08, 2.5, 5.2, 8.0]
TBL_W = [2.4,  2.7,  2.8, 3.4]
headers_t = ["Method", "Backbone\ntrained?", "Final classifier", "Fit speed (head only)"]
rows_t = [
    ["RFRKM (ours)",       "No (frozen)",          "Kernel ridge reg.\n(RBF+linear, closed form)",   "0.02–0.04 s / 249 samples"],
    ["ResQ [25]",          "Yes (fine-tuned)",      "Variational quantum\ncircuit (1 qubit)",          "Not reported"],
    ["Distill-FusionNet [26]", "Yes (fine-tuned)",  "Student CNN\n(~11K params)",                    "Not reported"],
]
ROW_H = 0.22
# header row
for x, w, h in zip(TBL_X, TBL_W, headers_t):
    at.add_patch(FancyBboxPatch((x, 0.74), w - 0.04, ROW_H,
                                boxstyle="square,pad=0", fc=C["table_h"], ec="#999999", lw=0.8))
    at.text(x + (w - 0.04) / 2, 0.74 + ROW_H / 2, h, ha="center", va="center",
            fontsize=8, weight="bold", multialignment="center")
# data rows
for ri, (r, color) in enumerate(zip(rows_t, [C["rfrkm"], C["resq"], C["distill"]])):
    yy = 0.74 - (ri + 1) * (ROW_H + 0.02)
    for ci, (x, w, cell) in enumerate(zip(TBL_X, TBL_W, r)):
        fc_ = "#FFF5F2" if ri == 0 else "white"
        at.add_patch(FancyBboxPatch((x, yy), w - 0.04, ROW_H,
                                    boxstyle="square,pad=0", fc=fc_, ec="#CCCCCC", lw=0.6))
        at.text(x + (w - 0.04) / 2, yy + ROW_H / 2, cell, ha="center", va="center",
                fontsize=7.8, multialignment="center",
                color=color if ci == 0 else "black", weight="bold" if ci == 0 else "normal")

# divider line between diagram and table
fig.add_artist(plt.Line2D([0.01, 0.99], [0.215, 0.215], transform=fig.transFigure,
                           color="#AAAAAA", lw=0.8))

# caption note at very bottom
fig.text(0.5, 0.005,
         "ResQ and Distill-FusionNet backbones are fine-tuned on their own data; "
         "RFRKM backbone is frozen. Numbers are not directly comparable (different datasets, splits).",
         ha="center", fontsize=7.5, color="#555555", style="italic")

out = os.path.join(FIG, "FC1_method_comparison")
fig.savefig(out + ".png", bbox_inches="tight", dpi=300)
fig.savefig(out + ".pdf", bbox_inches="tight", dpi=300)
plt.close(fig)
print("saved FC1_method_comparison")
