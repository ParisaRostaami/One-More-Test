"""Word styling for the pandoc conversion of the report.

make_reference()  builds report/reference.docx (pandoc's default template with
                  Times New Roman, navy headings and a shaded summary block)
polish(path)      post-processes the converted report: booktabs-style table
                  rules, smaller table text, centred figures
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
FONT = "Times New Roman"
NAVY = RGBColor(0x19, 0x37, 0x5F)
MUTED = RGBColor(0x5A, 0x62, 0x6E)


def _font(style, size=None, bold=None, italic=None, color=None):
    f = style.font
    f.name = FONT
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attr), FONT)
    for theme_attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if fonts.get(qn(theme_attr)) is not None:
            del fonts.attrib[qn(theme_attr)]
    if size:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color is not None:
        f.color.rgb = color


def make_reference() -> Path:
    ref = HERE / "reference.docx"
    subprocess.run(["pandoc", "-o", str(ref), "--print-default-data-file", "reference.docx"], check=True)
    doc = Document(ref)
    st = {s.name: s for s in doc.styles}   # look up by displayed name (pandoc's names are capitalised)
    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text", "Footnote Text",
                 "Bibliography", "Abstract", "Author", "Date"):
        if name in st:
            _font(st[name], size=11 if name not in ("Footnote Text",) else 9)
    for name, size in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5), ("Heading 4", 11)):
        if name in st:
            _font(st[name], size=size, bold=True, italic=False, color=NAVY)
            st[name].paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
            st[name].paragraph_format.space_after = Pt(4)
    for name in ("Title",):
        if name in st:
            _font(st[name], size=22, bold=True, color=NAVY)
    for name in ("Subtitle",):
        if name in st:
            _font(st[name], size=14, color=NAVY)
    for name in ("Caption", "Image Caption", "Table Caption"):
        if name in st:
            _font(st[name], size=9.5, italic=False, color=MUTED)
    if "TOC Heading" in st:
        _font(st["TOC Heading"], size=14, bold=True, color=NAVY)
    for name in ("Body Text", "First Paragraph", "Normal"):
        if name in st:
            pf = st[name].paragraph_format
            pf.space_after = Pt(6)
            pf.line_spacing = 1.12
    # the abstract / notes (LaTeX boxes become quotes): light fill + navy left rule
    if "Block Text" in st:
        ppr = st["Block Text"].element.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "F1F5FA")
        bdr = OxmlElement("w:pBdr")
        left = OxmlElement("w:left")
        left.set(qn("w:val"), "single"); left.set(qn("w:sz"), "18"); left.set(qn("w:space"), "8"); left.set(qn("w:color"), "19375F")
        bdr.append(left)
        ppr.append(bdr)
        ppr.append(shd)
    doc.save(ref)
    return ref


def _border(tag, sz, color="19375F"):
    el = OxmlElement(tag)
    el.set(qn("w:val"), "single"); el.set(qn("w:sz"), str(sz)); el.set(qn("w:space"), "0"); el.set(qn("w:color"), color)
    return el


def _set_widths(table, text_width_in: float = 6.5, font_pt: float = 9) -> None:
    """Size columns by their content (pandoc stretches tables evenly).

    Each column gets at least the width of its longest word, so numbers never
    wrap; only columns holding running text are narrowed when the table is too
    wide for the page.
    """
    ncol = len(table.columns)
    per_char = 0.068 * font_pt / 9             # inches per character (Times)
    floor, want = [0.35] * ncol, [0.35] * ncol
    for row in table.rows:
        for j, cell in enumerate(row.cells[:ncol]):
            words = cell.text.split()
            longest = max((len(w) for w in words), default=0)
            # numbers with intervals like "0.931 (0.899-0.958)" read best on one line
            unit = cell.text if len(cell.text) <= 22 and any(ch.isdigit() for ch in cell.text) else ""
            floor[j] = max(floor[j], per_char * max(longest, len(unit)) + 0.2)   # + cell padding
            want[j] = max(want[j], per_char * min(len(cell.text), 40) + 0.2)
    widths = [max(f, w) for f, w in zip(floor, want)]
    excess = sum(widths) - text_width_in
    if excess > 0:
        slack = [w - f for w, f in zip(widths, floor)]
        total = sum(slack)
        if total > 0:
            cut = min(1.0, excess / total)
            widths = [w - s * cut for w, s in zip(widths, slack)]
        if sum(widths) > text_width_in:          # still too wide: scale everything
            k = text_width_in / sum(widths)
            widths = [w * k for w in widths]
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    for old in tbl_pr.findall(qn("w:tblW")):
        tbl_pr.remove(old)
    tw = OxmlElement("w:tblW")
    tw.set(qn("w:w"), str(int(sum(widths) * 1440))); tw.set(qn("w:type"), "dxa")
    tbl_pr.append(tw)
    layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    grid = table._tbl.tblGrid
    for j, gc in enumerate(grid.findall(qn("w:gridCol"))):
        if j < ncol:
            gc.set(qn("w:w"), str(int(widths[j] * 1440)))
    for row in table.rows:
        for j, cell in enumerate(row.cells[:ncol]):
            cell.width = Inches(widths[j])


def polish(path: Path) -> None:
    doc = Document(path)
    for table in doc.tables:
        font_pt = 8 if len(table.columns) >= 7 else 9      # wide tables get smaller text
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl_pr = table._tbl.tblPr
        for old in tbl_pr.findall(qn("w:tblBorders")):
            tbl_pr.remove(old)
        borders = OxmlElement("w:tblBorders")
        borders.append(_border("w:top", 12))
        borders.append(_border("w:bottom", 12))
        tbl_pr.append(borders)
        for i, row in enumerate(table.rows):
            for cell in row.cells:
                if i == 0:  # rule under the header row
                    tc_pr = cell._tc.get_or_add_tcPr()
                    tb = OxmlElement("w:tcBorders")
                    tb.append(_border("w:bottom", 6, "8A93A3"))
                    tc_pr.append(tb)
                for p in cell.paragraphs:
                    p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.space_before = Pt(1)
                    for r in p.runs:
                        r.font.size = Pt(font_pt)
                        r.font.name = FONT
        _set_widths(table, font_pt=font_pt)
    for p in doc.paragraphs:
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.save(path)


if __name__ == "__main__":
    print(make_reference())
