$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
python sync_final_paper.py --pdf
