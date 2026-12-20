#!/bin/bash
W=$(cat cur_w.json)
WOV="$W" IMGEQ=1 OUT=paper_img.docx python3 build.py >/dev/null && WOV="$W" OUT=paper.docx python3 build.py >/dev/null && soffice --headless --convert-to pdf paper_img.docx >/dev/null 2>&1
pdfinfo paper_img.pdf | grep Pages; python3 ovl.py paper_img.pdf; python3 ovl2.py paper_img.pdf; python3 gaps.py paper_img.pdf | awk '{ if ($4+0>6) print }'
