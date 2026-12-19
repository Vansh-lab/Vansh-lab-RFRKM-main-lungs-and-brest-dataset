$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
python src/update_final_paper.py
python sync_final_paper.py
