"""Export the final paper's embedded figures and a GitHub-ready figure index.

The editable DOCX in deliverables/final_paper.docx is the source of truth.
This script does not regenerate scientific tables from a separate analysis run.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCX = ROOT / "deliverables" / "final_paper.docx"
FIG_DIR = ROOT / "figures" / "final"
RENDER_DIR = ROOT / "deliverables" / "rendered_final_paper"
PDF_SOURCE_HASH = ROOT / "deliverables" / ".final_paper_pdf_source_sha256"
NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
}
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def figure_captions(package: zipfile.ZipFile) -> list[str]:
    document = ET.fromstring(package.read("word/document.xml"))
    captions: list[str] = []
    for paragraph in document.iter(f"{{{NS['w']}}}p"):
        text = "".join(
            node.text or ""
            for node in paragraph.iter()
            if node.tag in (f"{{{NS['w']}}}t", f"{{{NS['m']}}}t")
        ).strip()
        # Supplied final papers may store captions as Normal rather than using
        # the older custom ImageCaption style. Require the number's trailing
        # period so prose such as "Fig. 1 gives ..." is not mistaken for one.
        if re.match(r"Fig(?:ure)?\.?\s*\d+\.\s", text):
            captions.append(text)
    return captions


def export_figures() -> list[Path]:
    if not DOCX.exists():
        raise FileNotFoundError(f"Final source document missing: {DOCX}")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DOCX) as package:
        rel_root = ET.fromstring(package.read("word/_rels/document.xml.rels"))
        rels = {
            item.get("Id"): item.get("Target")
            for item in rel_root.findall(f"{{{REL_NS}}}Relationship")
        }
        document = ET.fromstring(package.read("word/document.xml"))
        targets: list[str] = []
        for drawing in document.iter(f"{{{NS['w']}}}drawing"):
            embeds = [item.get(f"{{{NS['r']}}}embed") for item in drawing.iter(f"{{{NS['a']}}}blip")]
            embeds = [item for item in embeds if item]
            if embeds and embeds[0] in rels:
                targets.append("word/" + rels[embeds[0]])

        if len(targets) != 18:
            raise ValueError(f"Expected 18 embedded figures in final DOCX; found {len(targets)}")

        captions = figure_captions(package)
        outputs = []
        for index, target in enumerate(targets, start=1):
            output = FIG_DIR / f"figure-{index:02d}.png"
            output.write_bytes(package.read(target))
            outputs.append(output)

    lines = ["# Figures from the final paper", "", "Exported directly from `deliverables/final_paper.docx` by `sync_final_paper.py`.", ""]
    for index, output in enumerate(outputs, start=1):
        caption = captions[index - 1] if index <= len(captions) else f"Figure {index}"
        caption = caption.replace("|", "\\|")
        lines.extend([f"## Figure {index}", "", f"![{caption}]({output.name})", "", caption, ""])
    (FIG_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return outputs


def render_pdf() -> None:
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(DOCX.read_bytes()).hexdigest()
    destination = ROOT / "deliverables" / "final_paper.pdf"
    if destination.exists() and PDF_SOURCE_HASH.exists() and PDF_SOURCE_HASH.read_text(encoding="ascii").strip() == source_hash:
        print("Final PDF is already synchronized with the DOCX")
        return
    candidates = ["soffice", "libreoffice"]
    office = next((shutil.which(candidate) for candidate in candidates if shutil.which(candidate)), None)
    produced = RENDER_DIR / "final_paper.pdf"
    if office:
        result = subprocess.run(
            [office, "--headless", "--convert-to", "pdf", "--outdir", str(RENDER_DIR), str(DOCX)],
            check=False,
        )
        if result.returncode:
            raise RuntimeError(f"LibreOffice PDF export failed with exit code {result.returncode}")
    else:
        try:
            import pythoncom
            import win32com.client
        except ImportError as exc:
            raise RuntimeError("Install LibreOffice or pywin32 and Microsoft Word to export the PDF") from exc
        pythoncom.CoInitialize()
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        document = None
        try:
            document = word.Documents.Open(str(DOCX.resolve()), ReadOnly=True, AddToRecentFiles=False)
            document.ExportAsFixedFormat(str(produced.resolve()), 17)
        finally:
            if document is not None:
                document.Close(False)
            word.Quit()
            pythoncom.CoUninitialize()
    if not produced.exists() or produced.stat().st_size == 0:
        raise RuntimeError("The Word/LibreOffice export did not create a non-empty PDF")
    shutil.copy2(produced, destination)
    PDF_SOURCE_HASH.write_text(source_hash + "\n", encoding="ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="also export a PDF using LibreOffice or Microsoft Word")
    args = parser.parse_args()
    images = export_figures()
    print(f"Exported {len(images)} final-paper figures to {FIG_DIR.relative_to(ROOT)}")
    if args.pdf:
        render_pdf()
        print("Exported deliverables/final_paper.pdf")


if __name__ == "__main__":
    main()
