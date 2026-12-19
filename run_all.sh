#!/usr/bin/env bash
# Publish the user-approved final breast paper assets from its editable DOCX.
set -euo pipefail
cd "$(dirname "$0")"
python sync_final_paper.py --pdf
