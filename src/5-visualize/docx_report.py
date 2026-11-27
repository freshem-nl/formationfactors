"""Word report helper (python-docx), shared look of the FRESHEM technical notes.

Copied from chloride_uncertainties/src/5-visualize/write_ec_chloride_report.py (branch
ec-chloride-relation), helpers and Report class only, so that reports in this repository do
not depend on a feature branch of another repository. Keep the two in sync when the layout
changes.
"""

from __future__ import annotations

import numpy as np

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
INK = RGBColor(0x1F, 0x1E, 0x1C)
ACCENT = RGBColor(0x1C, 0x5C, 0xAB)
HEADER_FILL = "DCE6F2"
BOX_FILL = "F2F5FA"


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------


def fmt(v, nd=2):
    if v is None:
        return "–"
    try:
        if v != v:  # NaN
            return "–"
    except TypeError:
        return str(v)
    if isinstance(v, int):
        return f"{v:,}".replace(",", " ")
    return f"{v:,.{nd}f}".replace(",", " ")


def n(v):
    return f"{int(v):,}".replace(",", " ")


def shade(cell_or_par, fill):
    el = cell_or_par._tc if hasattr(cell_or_par, "_tc") else cell_or_par._p
    pr = el.get_or_add_tcPr() if hasattr(cell_or_par, "_tc") else el.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pr.append(shd)


def add_field(par, instr):
    """Insert a Word field (e.g. PAGE, TOC) into a paragraph."""
    run = par.add_run()
    for tag, text in [("begin", None), (None, instr), ("separate", None), ("end", None)]:
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    return run


class Report:
    def __init__(self):
        self.doc = Document()
        self.fig_no = 0
        self.tab_no = 0
        self.eq_no = 0
        self._setup()

    def _setup(self):
        d = self.doc
        for s in d.sections:
            s.page_height, s.page_width = Cm(29.7), Cm(21.0)
            s.left_margin = s.right_margin = Cm(2.3)
            s.top_margin, s.bottom_margin = Cm(2.2), Cm(2.2)
        st = d.styles["Normal"]
        st.font.name = "Calibri"
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        st.font.size = Pt(10.5)
        st.font.color.rgb = INK
        pf = st.paragraph_format
        pf.space_after = Pt(6)
        pf.line_spacing = 1.15
        for lvl, size, before in [(1, 15, 18), (2, 12.5, 12), (3, 11, 10)]:
            h = d.styles[f"Heading {lvl}"]
            h.font.name = "Calibri"
            h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
            h.font.size = Pt(size)
            h.font.bold = True
            h.font.color.rgb = ACCENT if lvl < 3 else INK
            h.paragraph_format.space_before = Pt(before)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.keep_with_next = True
        for name in ["List Bullet", "List Number"]:
            d.styles[name].font.size = Pt(10.5)
            d.styles[name].paragraph_format.space_after = Pt(3)
        # footer with page number
        fp = d.sections[0].footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run()
        r.font.size = Pt(9)
        add_field(fp, "PAGE")

    # --- content -----------------------------------------------------
    def h(self, text, level=1):
        return self.doc.add_heading(text, level=level)

    def p(self, *parts, align=None, size=None, italic=False, space_after=None):
        """Paragraph from strings; (text, 'b'|'i'|'bi'|'sub'|'sup') tuples for formatting."""
        par = self.doc.add_paragraph()
        for part in parts:
            text, f = (part, "") if isinstance(part, str) else part
            run = par.add_run(text)
            run.bold = "b" in f
            run.italic = ("i" in f) or italic
            if "sub" in f:
                run.font.subscript = True
                run.italic = italic
                run.bold = False
            if "sup" in f:
                run.font.superscript = True
            if size:
                run.font.size = Pt(size)
        if align:
            par.alignment = align
        if space_after is not None:
            par.paragraph_format.space_after = Pt(space_after)
        return par

    def bullets(self, items, style="List Bullet"):
        for it in items:
            par = self.doc.add_paragraph(style=style)
            parts = it if isinstance(it, (list, tuple)) else [it]
            for part in parts:
                text, f = (part, "") if isinstance(part, str) else part
                r = par.add_run(text)
                r.bold = "b" in f
                r.italic = "i" in f
                r.font.superscript = "sup" in f

    def eq(self, text):
        self.eq_no += 1
        t = self.doc.add_table(rows=1, cols=2)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        c0, c1 = t.rows[0].cells
        c0.width, c1.width = Cm(14.6), Cm(1.8)
        par = c0.paragraphs[0]
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = par.add_run(text)
        r.font.name = "Cambria Math"
        r.font.size = Pt(11)
        q = c1.paragraphs[0]
        q.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        q.add_run(f"({self.eq_no})")
        return self.eq_no

    def figure(self, path, caption, width=16.2):
        self.fig_no += 1
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(str(path), width=Cm(width))
        cap = self.doc.add_paragraph()
        cap.paragraph_format.space_after = Pt(10)
        r = cap.add_run(f"Figure {self.fig_no}. ")
        r.bold = True
        r.font.size = Pt(9.5)
        r2 = cap.add_run(caption)
        r2.font.size = Pt(9.5)
        return self.fig_no

    def table(self, header, rows, caption, widths=None, size=9, align=None, note=None):
        self.tab_no += 1
        cap = self.doc.add_paragraph()
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.space_before = Pt(6)
        r = cap.add_run(f"Table {self.tab_no}. ")
        r.bold = True
        r.font.size = Pt(9.5)
        cap.add_run(caption).font.size = Pt(9.5)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, htext in enumerate(header):
            c = t.rows[0].cells[j]
            c.text = ""
            run = c.paragraphs[0].add_run(htext)
            run.bold = True
            run.font.size = Pt(size)
            shade(c, HEADER_FILL)
        for i, row in enumerate(rows, start=1):
            for j, v in enumerate(row):
                c = t.rows[i].cells[j]
                c.text = ""
                bold = isinstance(v, tuple)
                run = c.paragraphs[0].add_run(v[0] if bold else str(v))
                run.bold = bold
                run.font.size = Pt(size)
                if j > 0 and (align is None or align[j] == "r"):
                    c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for row in t.rows:
            for c in row.cells:
                c.paragraphs[0].paragraph_format.space_after = Pt(0)
                c.paragraphs[0].paragraph_format.line_spacing = 1.0
        if widths:
            for row in t.rows:
                for c, w in zip(row.cells, widths):
                    c.width = Cm(w)
        # repeat header row
        trpr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        trpr.append(th)
        if note:
            np_ = self.doc.add_paragraph()
            rr = np_.add_run(note)
            rr.font.size = Pt(8.5)
            rr.italic = True
        else:
            self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return self.tab_no

    def box(self, title, lines):
        t = self.doc.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        c = t.rows[0].cells[0]
        shade(c, BOX_FILL)
        c.width = Cm(16.4)
        par = c.paragraphs[0]
        r = par.add_run(title)
        r.bold = True
        r.font.color.rgb = ACCENT
        for line in lines:
            q = c.add_paragraph()
            q.paragraph_format.space_after = Pt(2)
            parts = line if isinstance(line, (list, tuple)) else [line]
            for part in parts:
                text, f = (part, "") if isinstance(part, str) else part
                rr = q.add_run(text)
                rr.bold = "b" in f
                rr.italic = "i" in f
                if "m" in f:
                    rr.font.name = "Cambria Math"
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def code(self, lines):
        for i, line in enumerate(lines):
            par = self.doc.add_paragraph()
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            shade(par, "F4F4F2")
            r = par.add_run(line if line else " ")
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def save(self, path):
        self.doc.save(path)

