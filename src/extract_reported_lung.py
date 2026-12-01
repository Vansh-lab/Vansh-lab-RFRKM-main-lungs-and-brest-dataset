"""Extract Lung 'reported' numbers by code, in two clearly separate files:
 results/Lung_notebook_output.csv   : values printed in the saved outputs of the repo notebooks 01/02/03 (label notebook_output)
 results/Lung_paper_reported.csv    : values stated in the Distill-FusionNet PDF text (label reported_in_paper)
Nothing is re-run; values are copied from the saved outputs / PDF text."""
import os, re, json, pypdf, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); P = os.path.dirname(ROOT)
# the lung repo may sit at the parent level or inside rfrkm_medical/data/ (user moved it); find the folder that holds notebook 01
_cands = [os.path.join(P, "advanced-lung-cancer-detection-main", "advanced-lung-cancer-detection-main"),
          os.path.join(ROOT, "data", "advanced-lung-cancer-detection-main", "advanced-lung-cancer-detection-main")]
NB = next((d for d in _cands if os.path.exists(os.path.join(d, "01-lung-all-parent-seed42.ipynb"))), _cands[0])
def stream(c): return "".join("".join(o.get("text", [])) for o in c.get("outputs", []) if o.get("output_type") == "stream")
def num(pat, s):
    m = re.search(pat, s); return float(m.group(1)) if m else None
rows = []
def record(nb, cell, name, out):
    rows.append(dict(label="notebook_output", notebook=nb, cell=cell, model=name,
        test_acc=num(r"Test Acc: ([0-9.]+)", out), precision=num(r"(?:Overall|Total) Precision: ([0-9.]+)", out), recall=num(r"(?:Overall|Total) Recall: ([0-9.]+)", out),
        f1=num(r"(?:Overall|Total) F1 Score: ([0-9.]+)", out), auc=num(r"\nAUC: ([0-9.]+)", out), specificity=num(r"Specificity: ([0-9.]+)", out), balanced_acc=num(r"Balanced Accuracy: ([0-9.]+)", out),
        mcc=num(r"Matthews Correlation Coefficient: ([0-9.]+)", out), pr_auc=num(r"PR-AUC: ([0-9.]+)", out),
        tn=num(r"True Negatives[^:]*: (\d+)", out), fp=num(r"False Positives[^:]*: (\d+)", out), fn=num(r"False Negatives[^:]*: (\d+)", out), tp=num(r"True Positives[^:]*: (\d+)", out)))
j = json.load(open(os.path.join(NB, "01-lung-all-parent-seed42.ipynb"), encoding="utf-8"))
for i, c in enumerate(j["cells"]):
    if c["cell_type"] != "code": continue
    src = "".join(c["source"]); m = re.search(r'print\("Training (\w+)"\)', src)
    if m and "Test Acc" in stream(c): record("01 parent (fine-tuned ImageNet CNNs)", i, m.group(1), stream(c))
j = json.load(open(os.path.join(NB, "02-lung-all-student-seed-42-cnn1-to-cnn5.ipynb"), encoding="utf-8"))
for i, c in enumerate(j["cells"]):
    if c["cell_type"] != "code" or "Test Acc" not in stream(c): continue
    src = "".join(c["source"]); m = re.findall(r"(CNN[0-9]\w*)", src); names = sorted(set(m), key=m.index)
    record("02 students CNN1-CNN5 (no distillation)", i, "/".join(names[:3]) if names else "unnamed", stream(c))
j = json.load(open(os.path.join(NB, "03-kd-cnn3-temperature-2-alpha0-5-seed-42-gradcam++.ipynb"), encoding="utf-8"))
for i, c in enumerate(j["cells"]):
    if c["cell_type"] == "code" and "Test Acc" in stream(c): record("03 KD CNN3 (T=2, alpha=0.5)", i, "KD-CNN3 student", stream(c))
nbk = pd.DataFrame(rows); nbk.to_csv(os.path.join(ROOT, "results", "Lung_notebook_output.csv"), index=False)
print(nbk[["notebook", "cell", "model", "test_acc", "f1", "auc"]].to_string(index=False))
# paper: statements in the PDF text
pdf = pypdf.PdfReader(os.path.join(P, "1-s2.0-S0950705126011998-main.pdf")); txt = {i + 1: (p.extract_text() or "") for i, p in enumerate(pdf.pages)}
def find(page, pat): m = re.search(pat, txt[page].replace("\n", " ")); return float(m.group(1)) if m else None
pr = [dict(label="reported_in_paper", item="unseen-test accuracy of the final distilled student (%)", value=find(1, r"attains ([0-9.]+)% unseen"), pdf_page=1),
      dict(label="reported_in_paper", item="test sensitivity (%)", value=find(1, r"([0-9.]+)% sensitivity"), pdf_page=1),
      dict(label="reported_in_paper", item="test specificity (%)", value=find(1, r"([0-9.]+)% specificity"), pdf_page=1),
      dict(label="reported_in_paper", item="validation AUC of the selected configuration (%)", value=find(1, r"preserves\s+([0-9.]+)% AUC"), pdf_page=1),
      dict(label="reported_in_paper", item="student scale (million parameters)", value=find(15, r"compact scale of ([0-9.]+) million"), pdf_page=15),
      dict(label="reported_in_paper", item="split stated: train/val/test = 70/15/15 %", value=None, pdf_page=4),
      dict(label="reported_in_paper", item="seeds stated: 42, 70, 165", value=None, pdf_page=8)]
pd.DataFrame(pr).to_csv(os.path.join(ROOT, "results", "Lung_paper_reported.csv"), index=False); print(pd.DataFrame(pr).to_string(index=False))
