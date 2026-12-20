import re, copy, zipfile
from docx import Document
from docx.shared import Pt, Inches, Emu
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml, OxmlElement
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from lxml import etree

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
FONT = 'Times New Roman'

class Paper:
    def __init__(self, template):
        self.doc = Document(template)
        body = self.doc.element.body
        self.body = body
        self.tpl_sect = copy.deepcopy(body.findall(qn('w:sectPr'))[-1]) if body.findall(qn('w:sectPr')) else None
        for el in list(body):
            body.remove(el)
        self.cols = 1
        self.img_eq = False
        self.first = True
        self.n_children = 0
        # equation omml
        x = zipfile.ZipFile('eqs.docx').read('word/document.xml')
        root = etree.fromstring(x)
        self.omml = root.findall('.//{%s}oMathPara' % M)
        self.refs = {}; self.cite_no = {}; self.urls = {}

    # ---- sections
    def _sect_xml(self, cols, first):
        s = ('<w:sectPr %s>' % nsdecls('w', 'r'))
        if first:
            s += '<w:headerReference w:type="default" r:id="rId9"/><w:footerReference w:type="default" r:id="rId10"/>'
        else:
            s += '<w:type w:val="continuous"/>'
        s += ('<w:pgSz w:w="11909" w:h="16834"/><w:pgMar w:top="1368" w:right="734" w:bottom="1152" w:left="734" w:header="648" w:footer="576" w:gutter="0"/>'
              '<w:cols w:space="360" w:num="%d"/><w:docGrid w:linePitch="360"/></w:sectPr>' % cols)
        return parse_xml(s)

    def mode(self, cols):
        """switch to a layout with `cols` columns (closes the previous section)"""
        if cols == self.cols and not self.first_mode_unset():
            return
        if self.n_children > 0:
            p = OxmlElement('w:p')
            ppr = OxmlElement('w:pPr')
            sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), '0'); sp.set(qn('w:after'), '0'); sp.set(qn('w:line'), '20'); sp.set(qn('w:lineRule'), 'exact')
            ppr.append(sp)
            ppr.append(self._sect_xml(self.cols, self.first))
            p.append(ppr)
            self.body.append(p)
            self.first = False
        self.cols = cols

    def first_mode_unset(self):
        return False

    def finish(self, path):
        self.body.append(self._sect_xml(self.cols, self.first))
        self.doc.save(path)

    def _add(self, el):
        self.body.append(el); self.n_children += 1
        return el

    # ---- runs
    def _run(self, text, size, bold=False, italic=False, sub=False, sup=False, color=None, underline=False):
        r = OxmlElement('w:r')
        rpr = OxmlElement('w:rPr')
        f = OxmlElement('w:rFonts')
        for a in ('ascii', 'hAnsi', 'eastAsia', 'cs'):
            f.set(qn('w:' + a), FONT)
        rpr.append(f)
        b = OxmlElement('w:b'); b.set(qn('w:val'), '1' if bold else '0'); rpr.append(b)
        i = OxmlElement('w:i'); i.set(qn('w:val'), '1' if italic else '0'); rpr.append(i)
        if color:
            c = OxmlElement('w:color'); c.set(qn('w:val'), color); rpr.append(c)
        sz = OxmlElement('w:sz'); sz.set(qn('w:val'), str(int(round(size * 2)))); rpr.append(sz)
        if underline:
            u = OxmlElement('w:u'); u.set(qn('w:val'), 'single'); rpr.append(u)
        if sub or sup:
            v = OxmlElement('w:vertAlign'); v.set(qn('w:val'), 'subscript' if sub else 'superscript'); rpr.append(v)
        r.append(rpr)
        t = OxmlElement('w:t'); t.text = text; t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        r.append(t)
        return r

    CITE = re.compile(r'^\[(\d+(?:\s*,\s*\d+)*)\]$')
    TOK = re.compile(r'(\[\d+(?:\s*,\s*\d+)*\]|\*\*.+?\*\*|\*[^*]+?\*|_\{[^}]*\}|\^\{[^}]*\}|\[\[[^\]]+\]\])')

    CITEKEY = re.compile(r'\[@([\w,@ ]+)\]')

    def _cites(self, text):
        def rep(m):
            keys = [k.strip().lstrip('@') for k in m.group(1).split(',')]
            nums = []
            for k in keys:
                if k not in self.refs: raise KeyError('unknown reference key ' + k)
                if k not in self.cite_no:
                    self.cite_no[k] = len(self.cite_no) + 1
                    self.urls[self.cite_no[k]] = self.refs[k][4]
                nums.append(self.cite_no[k])
            return '[' + ', '.join(str(n) for n in sorted(set(nums))) + ']'
        return self.CITEKEY.sub(rep, text)

    def rich(self, p, text, size, bold=False, italic=False):
        text = self._cites(text)
        for part in self.TOK.split(text):
            if not part:
                continue
            if part.startswith('**'):
                p.append(self._run(part[2:-2], size, True, italic))
            elif part.startswith('*') and part.endswith('*') and len(part) > 2:
                p.append(self._run(part[1:-1], size, bold, not italic))
            elif part.startswith('_{'):
                p.append(self._run(part[2:-1], size, bold, italic, sub=True))
            elif part.startswith('^{'):
                p.append(self._run(part[2:-1], size, bold, italic, sup=True))
            elif self.CITE.match(part) and getattr(self, 'urls', None):
                p.append(self._run('[', size, bold, italic))
                bits = re.split(r'(\d+)', part[1:-1])
                for b_ in bits:
                    if b_.isdigit() and int(b_) in self.urls:
                        p.append(self._link(self.urls[int(b_)], b_, size, underline=False))
                    elif b_:
                        p.append(self._run(b_, size, bold, italic))
                p.append(self._run(']', size, bold, italic))
            elif part.startswith('[['):
                inner = part[2:-2]
                url, _, label = inner.partition('|')
                p.append(self._link(url, label or url, size))
            else:
                p.append(self._run(part, size, bold, italic))

    def _link(self, url, label, size, underline=True):
        rid = self.doc.part.relate_to(url, RT.HYPERLINK, is_external=True)
        h = OxmlElement('w:hyperlink'); h.set(qn('r:id'), rid)
        h.append(self._run(label, size, color='0563C1', underline=underline))
        return h

    # ---- paragraphs
    def para(self, text, size=10, jc='both', before=0, after=0, first=360 // 2 * 0 + 0, hanging=0, left=0, bold=False, italic=False, keep_next=False, keep_lines=False, line=None):
        p = OxmlElement('w:p'); ppr = OxmlElement('w:pPr')
        if keep_next: ppr.append(OxmlElement('w:keepNext'))
        if keep_lines: ppr.append(OxmlElement('w:keepLines'))
        sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), str(int(before * 20))); sp.set(qn('w:after'), str(int(after * 20)))
        sp.set(qn('w:line'), str(line or 240)); sp.set(qn('w:lineRule'), 'auto'); ppr.append(sp)
        if first or hanging or left:
            ind = OxmlElement('w:ind')
            if left: ind.set(qn('w:left'), str(left))
            if first: ind.set(qn('w:firstLine'), str(first))
            if hanging: ind.set(qn('w:hanging'), str(hanging))
            ppr.append(ind)
        j = OxmlElement('w:jc'); j.set(qn('w:val'), jc); ppr.append(j)
        p.append(ppr)
        self.rich(p, text, size, bold, italic)
        return self._add(p)

    def body_p(self, text, first=True, **kw):
        return self.para(text, size=10, jc='both', first=254 if first else 0, **kw)

    def h1(self, text):
        return self.para(text, size=10.5, jc='left', before=8, after=3, bold=True, keep_next=True)

    def h2(self, text):
        return self.para(text, size=10, jc='left', before=5, after=2, italic=True, keep_next=True)

    def contrib(self, text):
        p = self.para(text, size=10, jc='both', after=1, first=0, left=403, hanging=403)
        return p

    # ---- equation
    def eq(self, idx, num):
        om = copy.deepcopy(self.omml[idx])
        # shrink font to 10pt like the template
        tbl = parse_xml(
            '<w:tbl %s><w:tblPr><w:tblW w:w="5040" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders><w:top w:val="nil"/><w:left w:val="nil"/><w:bottom w:val="nil"/><w:right w:val="nil"/><w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar></w:tblPr>'
            '<w:tblGrid><w:gridCol w:w="4300"/><w:gridCol w:w="740"/></w:tblGrid><w:tr><w:trPr><w:cantSplit/></w:trPr>'
            '<w:tc><w:tcPr><w:tcW w:w="4300" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr><w:p><w:pPr><w:spacing w:before="40" w:after="40" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr></w:p></w:tc>'
            '<w:tc><w:tcPr><w:tcW w:w="740" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr><w:p><w:pPr><w:spacing w:before="40" w:after="40" w:line="240" w:lineRule="auto"/><w:jc w:val="right"/></w:pPr></w:p></w:tc>'
            '</w:tr></w:tbl>' % nsdecls('w'))
        tcs = tbl.findall('.//' + qn('w:tc'))
        if self.img_eq:
            from docx.text.paragraph import Paragraph
            from PIL import Image
            fn = 'eqimg/e%d.png' % (idx + 1)
            wpx = Image.open(fn).size[0] / 400.0
            wi = min(wpx, 2.9)
            Paragraph(tcs[0].find(qn('w:p')), self.doc._body).add_run().add_picture(fn, width=Inches(wi))
        else:
            tcs[0].find(qn('w:p')).append(om)
        tcs[1].find(qn('w:p')).append(self._run('(%d)' % num, 10))
        self._add(tbl)
        # tiny spacer
        self.para('', size=2, after=0, first=0, line=120)

    # ---- figure
    def picture(self, path, width_in, align='center'):
        from docx.shared import Inches
        from docx.text.paragraph import Paragraph
        p = OxmlElement('w:p'); ppr = OxmlElement('w:pPr')
        ppr.append(OxmlElement('w:keepNext'))
        sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), '80'); sp.set(qn('w:after'), '40'); sp.set(qn('w:line'), '240'); sp.set(qn('w:lineRule'), 'auto'); ppr.append(sp)
        j = OxmlElement('w:jc'); j.set(qn('w:val'), align); ppr.append(j)
        p.append(ppr)
        self._add(p)
        par = Paragraph(p, self.doc._body)
        run = par.add_run()
        run.add_picture(path, width=Inches(width_in))
        return p

    def caption(self, text, size=8.5, jc='both', before=1, after=6):
        return self.para(text, size=size, jc=jc, before=before, after=after, first=0)

    def figure(self, path, width_in, caption):
        self.picture(path, width_in)
        self.caption(caption)

    # ---- tables
    def table(self, rows, widths, header_rows=1, aligns=None, fills=None, bold_cells=None, size=7.5, total_w=None):
        """rows: list of list of str (supports rich markup). widths in dxa. fills: {row_idx: hex}. """
        total = sum(widths)
        tbl = OxmlElement('w:tbl')
        tblPr = parse_xml('<w:tblPr %s><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="45" w:type="dxa"/><w:right w:w="45" w:type="dxa"/></w:tblCellMar></w:tblPr>' % (nsdecls('w'), total))
        tbl.append(tblPr)
        grid = OxmlElement('w:tblGrid')
        for w in widths:
            g = OxmlElement('w:gridCol'); g.set(qn('w:w'), str(w)); grid.append(g)
        tbl.append(grid)
        n = len(rows)
        for ri, row in enumerate(rows):
            tr = OxmlElement('w:tr')
            trpr = OxmlElement('w:trPr'); trpr.append(OxmlElement('w:cantSplit'))
            if ri < header_rows and n > 4: trpr.append(OxmlElement('w:tblHeader'))
            tr.append(trpr)
            ci = 0
            for cj, cell in enumerate(row):
                span = 1
                txt = cell
                if isinstance(cell, tuple):
                    txt, span = cell
                tc = OxmlElement('w:tc'); tcpr = OxmlElement('w:tcPr')
                tw = OxmlElement('w:tcW'); tw.set(qn('w:w'), str(sum(widths[ci:ci + span]))); tw.set(qn('w:type'), 'dxa'); tcpr.append(tw)
                if span > 1:
                    gs = OxmlElement('w:gridSpan'); gs.set(qn('w:val'), str(span)); tcpr.append(gs)
                borders = ''
                if ri == 0:
                    borders += '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
                if ri == header_rows - 1:
                    borders += '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                if ri == n - 1:
                    borders += '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
                if borders:
                    tcpr.append(parse_xml('<w:tcBorders %s>%s</w:tcBorders>' % (nsdecls('w'), borders)))
                if fills and ri in fills:
                    tcpr.append(parse_xml('<w:shd %s w:val="clear" w:color="auto" w:fill="%s"/>' % (nsdecls('w'), fills[ri])))
                va = OxmlElement('w:vAlign'); va.set(qn('w:val'), 'center'); tcpr.append(va)
                tc.append(tcpr)
                p = OxmlElement('w:p'); ppr = OxmlElement('w:pPr')
                if ri < header_rows + 1 and n > 4: ppr.append(OxmlElement('w:keepNext'))
                elif n <= 4: ppr.append(OxmlElement('w:keepNext'))
                sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), '10'); sp.set(qn('w:after'), '10'); sp.set(qn('w:line'), '240'); sp.set(qn('w:lineRule'), 'auto'); ppr.append(sp)
                al = 'center'
                if aligns: al = aligns[ci]
                if ri < header_rows and ci > 0 and aligns: al = 'center'
                j = OxmlElement('w:jc'); j.set(qn('w:val'), al); ppr.append(j)
                p.append(ppr)
                bold = bool(bold_cells and (ri, ci) in bold_cells)
                self.rich(p, txt, size, bold=bold)
                tc.append(p); tr.append(tc)
                ci += span
            tbl.append(tr)
        self._add(tbl)
        return tbl

    def table_caption(self, text):
        return self.para(text, size=8.5, jc='both', before=6, after=3, first=0, keep_next=True)
