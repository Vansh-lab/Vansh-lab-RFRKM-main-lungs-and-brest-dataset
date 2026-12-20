# -*- coding: utf-8 -*-
import json, sys
from lib import *
from content1 import *

import os
P = Paper('../t/tpl.docx')
P.img_eq = bool(os.environ.get('IMGEQ'))
OUT = os.environ.get('OUT','paper.docx')
TJ = json.load(open('../tables.json'))
FIG = lambda n: '../figs/fig%02d.png' % n          # original numbering of figure files
GOLD, PALE = 'F7E08A', 'FBF0C4'

# =============== page 1: title block (1 column) ===============
P.mode(1)
P.para(TITLE, size=14.5, jc='center', before=2, after=10, first=0, bold=True)

def box_table(paras, widths, borders=True):
    return None

# Highlights box
hl = ('<w:tbl %s><w:tblPr><w:tblW w:w="10440" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="57" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar></w:tblPr>'
      '<w:tblGrid><w:gridCol w:w="10440"/></w:tblGrid><w:tr><w:tc><w:tcPr><w:tcW w:w="10440" w:type="dxa"/><w:tcBorders><w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/><w:left w:val="single" w:sz="6" w:space="0" w:color="000000"/><w:right w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr></w:tc></w:tr></w:tbl>') % nsdecls('w')
tbl = parse_xml(hl); tc = tbl.find('.//' + qn('w:tc'))
def cell_par(cell, text, size, bold=False, after=0, jc='left'):
    p = OxmlElement('w:p'); ppr = OxmlElement('w:pPr')
    sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), '0'); sp.set(qn('w:after'), str(after)); sp.set(qn('w:line'), '240'); sp.set(qn('w:lineRule'), 'auto'); ppr.append(sp)
    j = OxmlElement('w:jc'); j.set(qn('w:val'), jc); ppr.append(j); p.append(ppr)
    P.rich(p, text, size, bold=bold); cell.append(p)
cell_par(tc, 'HIGHLIGHTS', 9.5, True, 40)
for h in HIGHLIGHTS:
    cell_par(tc, '• ' + h, 9.5)
P._add(tbl)
P.para('', size=3, after=0, first=0, line=100)

# Keywords | Abstract
ka = ('<w:tbl %s><w:tblPr><w:tblW w:w="10440" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="57" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar></w:tblPr>'
      '<w:tblGrid><w:gridCol w:w="2300"/><w:gridCol w:w="8140"/></w:tblGrid><w:tr><w:tc><w:tcPr><w:tcW w:w="2300" w:type="dxa"/></w:tcPr></w:tc><w:tc><w:tcPr><w:tcW w:w="8140" w:type="dxa"/></w:tcPr></w:tc></w:tr></w:tbl>') % nsdecls('w')
tbl = parse_xml(ka); tcs = tbl.findall('.//' + qn('w:tc'))
cell_par(tcs[0], 'KEYWORDS', 9.5, True, 60)
for k in KEYWORDS:
    cell_par(tcs[0], k, 9.5)
cell_par(tcs[1], 'ABSTRACT', 9.5, True, 60)
cell_par(tcs[1], ABSTRACT, 9.5, jc='both')
P._add(tbl)
P.para('', size=3, after=0, first=0, line=100)

# =============== helper for figure / table blocks ===============
import os, json
WOV = json.loads(os.environ.get('WOV','{}'))
def full_fig(num_file, w, cap):
    w = WOV.get(str(num_file), w)
    P.mode(1); P.figure(FIG(num_file), w, cap); 
def col_fig(num_file, w, cap):
    P.mode(2); P.figure(FIG(num_file), w, cap)

exec(open('body.py', encoding='utf8').read())

P.finish(OUT)
import zipfile, shutil
tmp = OUT + '.tmp'
with zipfile.ZipFile(OUT) as zi, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zo:
    for it in zi.infolist():
        data = zi.read(it.filename)
        if it.filename == 'word/header1.xml':
            data = data.decode('utf8').replace('Battery degradation classification under label noise', SHORT).encode('utf8')
        zo.writestr(it, data)
shutil.move(tmp, OUT)
print('saved', OUT)
