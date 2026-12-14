"""Word version of the IEEE-format CS 898BG report.

Run after make_ieee.py (it needs the IEEE .aux for the numbering).
The text comes from the same LaTeX source; the Word file follows the IEEE
conference layout as far as Word allows:

* Times New Roman 10 pt, title block across the page, the body in two columns;
* section numbers I, II, ... and A, B, ...; "TABLE I" and "Fig. 1" captions;
* wide tables and figures span the page (a one-column section between two
  two-column sections), narrow ones sit in a column;
* numbered references [1], [2], ... before the appendices;
* the appendices, including the source code, in one column.
"""

from __future__ import annotations

import copy
import re
import shutil
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import docx_prep
from make_ieee import ONE_COLUMN, SRC, WSU_ID
from style_docx import _border, _font, _set_widths

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
AUX = OUT / "One_More_Test_CS898BG_Final_Report_IEEE.aux"
DOCX = OUT / "One_More_Test_CS898BG_Final_Report_IEEE.docx"
REF = OUT / "_ieee_reference.docx"

PAGE_W, MARGIN_LR, GAP = 8.5, 0.625, 0.25
TEXT_W = PAGE_W - 2 * MARGIN_LR            # 7.25 in
COL_W = (TEXT_W - GAP) / 2                 # 3.5 in
BLACK = RGBColor(0, 0, 0)
KEYWORDS = ("reinforcement learning, sequential diagnosis, cost-sensitive classification, active feature "
            "acquisition, proximal policy optimization, dynamic programming, breast cancer")
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]


# --------------------------------------------------------------------------
# LaTeX side
# --------------------------------------------------------------------------

def render_equations_column(src: str, labels: dict[str, str], outdir: Path) -> str:
    """Display equations as images set at column width (same fonts as the PDF)."""
    count = [0]

    def repl(mm):
        body = mm.group(1)
        lab = re.search(r"\\label\{([^}]*)\}", body)
        num = labels.get(lab.group(1), "") if lab else ""
        body = re.sub(r"\\label\{[^}]*\}", "", body).strip()
        count[0] += 1
        name = f"_eq{count[0]}"
        doc = (r"\documentclass[border=2pt,10pt]{standalone}\usepackage[T1]{fontenc}"
               r"\IfFileExists{newtxtext.sty}{\usepackage{newtxtext,newtxmath}}{\usepackage{mathptmx}}"
               r"\usepackage{amsmath,amssymb}\begin{document}\begin{minipage}{3.45in}\begin{equation*}"
               + body + (r"\tag{" + num + "}" if num else "") + r"\end{equation*}\end{minipage}\end{document}")
        (outdir / f"{name}.tex").write_text(doc, encoding="utf-8")
        subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{name}.tex"], cwd=outdir,
                       stdout=subprocess.DEVNULL, check=True)
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", f"{name}.pdf", name], cwd=outdir, check=True)
        for ext in (".tex", ".pdf", ".aux", ".log"):
            (outdir / f"{name}{ext}").unlink(missing_ok=True)
        return f"\n\n\\begin{{center}}\\includegraphics{{{name}.png}}\\end{{center}}\n\n"
    return re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", repl, src, flags=re.S)


def latex_source() -> str:
    src = SRC.read_text(encoding="utf-8")
    # the long Bellman equation is split over two lines, as in the PDF
    src = src.replace(
        "  V^*(s)=\\max\\Big\\{-\\min\\big(\\rho\\,p(s),\\,1-p(s)\\big),\\ \\max_{k\\notin s}",
        "  \\begin{aligned}V^*(s)=\\max\\Big\\{&-\\min\\big(\\rho\\,p(s),\\,1-p(s)\\big),\\\\\n  &\\max_{k\\notin s}", 1)
    src = src.replace("V^*(s\\oplus(k,v))\\Big]\\Big\\}.\n  \\label{eq:bellman}",
                      "V^*(s\\oplus(k,v))\\Big]\\Big\\}.\\end{aligned}\n  \\label{eq:bellman}", 1)
    # abstract, index terms and the question box, in IEEE order (markers are styled in Word)
    q = re.search(r"\\begin\{questionbox\}(.*?)\\end\{questionbox\}", src, re.S).group(1)
    q = q.replace("{\\color{accent}\\bfseries Experimental question.}\\enspace", "QBOX\\textbf{Experimental question.} ")
    q = q.replace("\\smallskip\n{\\small Q1", "QBOX Q1").rstrip()
    q = q[:-1] if q.endswith("}") else q              # the closing brace of the {\small ...} group
    a = re.search(r"\\begin\{summarybox\}(.*?)\\end\{summarybox\}", src, re.S).group(1)
    a = a.replace("\\textbf{\\color{accent}Abstract.}", "ABSTRACT\\textbf{\\textit{Abstract}---}\\textbf{", 1).rstrip() + "}"
    head = a + "\n\nKEYWORDS\\textbf{\\textit{Index Terms}---" + KEYWORDS + "}\n\n" + q
    src = re.sub(r"\\begin\{questionbox\}.*?\\end\{summarybox\}", lambda _: head, src, count=1, flags=re.S)
    # table notes become marked paragraphs, so they stay with their table
    src = re.sub(r"\\par\\smallskip\\parbox\{[^}]*\}\{\\footnotesize (.*?)\}\n\\end\{table\}",
                 r"\\end{table}\n\nTNOTE\1\n", src, flags=re.S)
    return src


def read_labels(aux: Path) -> dict[str, str]:
    """Label -> printed number, from the IEEE .aux (IEEEtran wraps some numbers in \\mbox)."""
    labels = {}
    for line in aux.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"\\newlabel\{([^}]*)\}\{\{(\\mbox\s*\{([^}]*)\}|[^}]*)\}", line)
        if m and not m.group(1).endswith("@cref"):
            labels[m.group(1)] = m.group(3) or m.group(2)
    return labels


def number_ieee(src: str) -> str:
    """1 -> I. and 1.2 -> B. in the headings that docx_prep numbered."""
    src = re.sub(r"\\section\*\{(\d+)\u2002", lambda m: "\\section*{" + ROMAN[int(m.group(1)) - 1] + ".\u2002", src)
    src = re.sub(r"\\subsection\*\{(\d+)\.(\d+)\u2002",
                 lambda m: "\\subsection*{" + chr(ord("A") + int(m.group(2)) - 1) + ".\u2002", src)
    src = re.sub(r"\\subsection\*\{([A-Z])\.(\d+)\u2002",
                 lambda m: "\\subsection*{" + chr(ord("A") + int(m.group(2)) - 1) + ".\u2002", src)
    return src.replace("\\textbf{Figure ", "\\textbf{Fig. ").replace("\\textbf{Table ", "\\textbf{TABLE ")


# --------------------------------------------------------------------------
# Word side
# --------------------------------------------------------------------------

def make_reference() -> Path:
    subprocess.run(["pandoc", "-o", str(REF), "--print-default-data-file", "reference.docx"], check=True)
    doc = Document(REF)
    st = {s.name: s for s in doc.styles}
    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text", "Bibliography",
                 "Abstract", "Author", "Date", "Footnote Text"):
        if name in st:
            _font(st[name], size=10, color=BLACK)
    for name in ("Body Text", "First Paragraph", "Normal"):
        pf = st[name].paragraph_format
        pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(0), 1.0
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st["Body Text"].paragraph_format.first_line_indent = Inches(0.14)
    st["First Paragraph"].paragraph_format.first_line_indent = Inches(0.14)
    _font(st["Compact"], size=10)
    st["Compact"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    _font(st["Title"], size=24, bold=False, color=BLACK)
    st["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    st["Title"].paragraph_format.space_after = Pt(8)
    _font(st["Author"], size=11, color=BLACK)
    st["Author"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for name in ("Heading 1",):
        _font(st[name], size=10, bold=False, italic=False, color=BLACK)
        st[name].font.small_caps = True
        st[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        st[name].paragraph_format.space_before, st[name].paragraph_format.space_after = Pt(9), Pt(4)
    for name in ("Heading 2", "Heading 3"):
        _font(st[name], size=10, bold=False, italic=True, color=BLACK)
        st[name].paragraph_format.space_before, st[name].paragraph_format.space_after = Pt(6), Pt(2)
    for name in ("Caption", "Image Caption", "Table Caption"):
        _font(st[name], size=8, italic=False, color=BLACK)
        st[name].paragraph_format.space_before, st[name].paragraph_format.space_after = Pt(2), Pt(6)
    st["Table Caption"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _font(st["Bibliography"], size=8)
    st["Bibliography"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _font(st["Block Text"], size=9, bold=True)
    bpf = st["Block Text"].paragraph_format
    bpf.left_indent = bpf.right_indent = Inches(0)
    bpf.space_after, bpf.alignment = Pt(4), WD_ALIGN_PARAGRAPH.JUSTIFY
    if "Hyperlink" in st:
        st["Hyperlink"].font.color.rgb = BLACK
    if "Source Code" in st:
        _font(st["Source Code"], size=7.5)
        st["Source Code"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        st["Source Code"].paragraph_format.first_line_indent = Inches(0)
    for name in ("Verbatim Char", "Source Code"):
        if name in st:
            rpr = st[name].element.get_or_add_rPr()
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is None:
                fonts = OxmlElement("w:rFonts"); rpr.append(fonts)
            for attr in ("w:ascii", "w:hAnsi", "w:cs"):
                fonts.set(qn(attr), "Courier New")
            sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "15"); rpr.append(sz)
    doc.save(REF)
    return REF


def sect_pr(cols: int, new_page: bool = False) -> OxmlElement:
    s = OxmlElement("w:sectPr")
    t = OxmlElement("w:type"); t.set(qn("w:val"), "nextPage" if new_page else "continuous"); s.append(t)
    pg = OxmlElement("w:pgSz"); pg.set(qn("w:w"), "12240"); pg.set(qn("w:h"), "15840"); s.append(pg)
    m = OxmlElement("w:pgMar")
    for k, v in (("top", 1080), ("right", 900), ("bottom", 1440), ("left", 900),
                 ("header", 720), ("footer", 720), ("gutter", 0)):
        m.set(qn(f"w:{k}"), str(v))
    s.append(m)
    c = OxmlElement("w:cols"); c.set(qn("w:num"), str(cols)); c.set(qn("w:space"), str(int(GAP * 1440)))
    s.append(c)
    return s


def end_section_at(p_el, cols: int, new_page: bool = False) -> None:
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr"); p_el.insert(0, ppr)
    for old in ppr.findall(qn("w:sectPr")):
        ppr.remove(old)
    ppr.append(sect_pr(cols, new_page))


def empty_para():
    return OxmlElement("w:p")


def text_of(el) -> str:
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def style_of(el) -> str:
    ps = el.find(qn("w:pPr") + "/" + qn("w:pStyle"))
    return ps.get(qn("w:val")) if ps is not None else ""


def strip_marker(p_el, marker: str) -> None:
    for t in p_el.iter(qn("w:t")):
        if t.text and marker in t.text:
            t.text = t.text.replace(marker, "", 1)
            return


def box(p_el, top: bool, bottom: bool) -> None:
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr"); p_el.insert(0, ppr)
    bdr = OxmlElement("w:pBdr")
    for side in ("top", "left", "bottom", "right"):
        bdr.append(_border(f"w:{side}", 4, "000000"))
    ppr.append(bdr)
    ind = OxmlElement("w:ind"); ind.set(qn("w:left"), "100"); ind.set(qn("w:right"), "100"); ind.set(qn("w:firstLine"), "0")
    ppr.append(ind)
    sp = OxmlElement("w:spacing"); sp.set(qn("w:before"), "120" if top else "0"); sp.set(qn("w:after"), "160" if bottom else "0")
    ppr.append(sp)
    for r in p_el.iter(qn("w:r")):
        rpr = r.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr"); r.insert(0, rpr)
        sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "18"); rpr.append(sz)


def size_images(body, wide_ids: set) -> None:
    """Wide figures span the page; everything else (figures, equations) fills one column."""
    for drawing in body.iter(qn("w:drawing")):
        ext = drawing.find(".//" + qn("wp:extent"))
        if ext is None or int(ext.get("cx")) <= 0:
            continue
        cx, cy = int(ext.get("cx")), int(ext.get("cy"))
        target = ((TEXT_W - 0.3) if id(drawing) in wide_ids else (COL_W - 0.05)) * 914400
        k = target / cx
        for e in (ext, drawing.find(".//" + qn("a:ext"))):
            if e is not None:
                e.set("cx", str(int(cx * k))); e.set("cy", str(int(cy * k)))


def layout(path: Path, wide_numbers: set[str]) -> None:
    doc = Document(path)
    body = doc.element.body
    els = list(body.iterchildren())
    P, T = qn("w:p"), qn("w:tbl")

    # title block: title, author, then the affiliation lines; one column across the page
    author = next(e for e in els if e.tag == P and style_of(e) == "Author")
    anchor = author
    for line, italic in (("Department of Electrical Engineering and Computer Science", True),
                         ("Wichita State University, Wichita, KS, USA", True), (f"WSU ID: {WSU_ID}", False),
                         ("CS 898BG Reinforcement Learning, Final Project Report (Instructor: Sourabh Bose)", False)):
        p = copy.deepcopy(author)
        for r in list(p.iter(qn("w:r"))):
            r.getparent().remove(r)
        r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
        if italic:
            rpr.append(OxmlElement("w:i"))
        sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "16" if line.startswith("CS 898BG") else "20"); rpr.append(sz)
        r.append(rpr)
        t = OxmlElement("w:t"); t.text = line; t.set(qn("xml:space"), "preserve"); r.append(t)
        p.append(r)
        ppr = p.find(qn("w:pPr"))
        sp = OxmlElement("w:spacing"); sp.set(qn("w:before"), "0"); sp.set(qn("w:after"), "120" if line.startswith("CS 898BG") else "0")
        ppr.append(sp)
        anchor.addnext(p); anchor = p
    end_section_at(anchor, 1)
    for e in els:   # pandoc's date line (empty) is not needed
        if e.tag == P and style_of(e) == "Date":
            body.remove(e)

    els = list(body.iterchildren())
    # abstract / index terms / question box
    qbox = [e for e in els if e.tag == P and "QBOX" in text_of(e)]
    for e in els:
        if e.tag != P:
            continue
        txt = text_of(e)
        for mk in ("ABSTRACT", "KEYWORDS"):
            if mk in txt:
                strip_marker(e, mk)
                pstyle = e.find(qn("w:pPr") + "/" + qn("w:pStyle"))
                if pstyle is not None:
                    pstyle.set(qn("w:val"), "BlockText")
                for r in e.iter(qn("w:r")):
                    rpr = r.find(qn("w:rPr"))
                    if rpr is None:
                        rpr = OxmlElement("w:rPr"); r.insert(0, rpr)
                    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "18"); rpr.append(sz)
    for i, e in enumerate(qbox):
        strip_marker(e, "QBOX ") if "QBOX " in text_of(e) else strip_marker(e, "QBOX")
        box(e, top=i == 0, bottom=i == len(qbox) - 1)

    # move the reference list (heading + entries) in front of the appendices
    els = list(body.iterchildren())
    ref_head = next(e for e in els if e.tag == P and style_of(e).startswith("Heading") and text_of(e).strip() == "References")
    refs_div = [e for e in els if e.tag == P and style_of(e) == "Bibliography"]
    app_head = next(e for e in els if e.tag == P and style_of(e).startswith("Heading") and text_of(e).startswith("Appendix A"))
    for e in [ref_head] + refs_div:
        app_head.addprevious(e)
    end_section_at(refs_div[-1], 2)             # body (two columns) ends after the references

    # wide floats: their own one-column sections inside the two-column body
    els = list(body.iterchildren())
    app_idx = els.index(app_head)
    wide_drawings = set()
    i = 0
    blocks = []
    while i < app_idx:
        e = els[i]
        txt = text_of(e) if e.tag == P else ""
        start = end = None
        m = re.match(r"(TABLE|Fig\.) ([IVXL\d]+)\.", txt)
        if e.tag == P and style_of(e) == "TableCaption" and m and f"tab:{m.group(2)}" in wide_numbers:
            start, end = i, i + 1                                      # caption, table
            if end + 1 < len(els) and els[end + 1].tag == P and text_of(els[end + 1]).startswith("TNOTE"):
                end += 1
        elif e.tag == P and e.find(".//" + qn("w:drawing")) is not None and i + 1 < app_idx:
            cap = text_of(els[i + 1])
            m = re.match(r"Fig\. (\d+)\.", cap)
            if m and f"fig:{m.group(1)}" in wide_numbers:
                start, end = i, i + 1
                for d in e.iter(qn("w:drawing")):
                    wide_drawings.add(id(d))
        if start is not None:
            blocks.append((start, end))
            i = end + 1
        else:
            i += 1
    for start, end in reversed(blocks):
        before, last = els[start - 1], els[end]
        if before.tag != P:
            filler = empty_para(); els[start].addprevious(filler); before = filler
        if before.find(qn("w:pPr") + "/" + qn("w:sectPr")) is None:
            end_section_at(before, 2)
        if last.tag != P:
            filler = empty_para(); last.addnext(filler); last = filler
        end_section_at(last, 1)
    for e in body.iter(P):
        if "TNOTE" in text_of(e):
            strip_marker(e, "TNOTE")
            for r in e.iter(qn("w:r")):
                rpr = r.find(qn("w:rPr"))
                if rpr is None:
                    rpr = OxmlElement("w:rPr"); r.insert(0, rpr)
                sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "15"); rpr.append(sz)

    # appendices: one column, new page (the document's final section)
    final = body.find(qn("w:sectPr"))
    body.replace(final, sect_pr(1, new_page=True))

    # tables: booktabs-style rules, small type, widths by section
    wide_tbls = set()
    for start, end in blocks:
        for k in range(start, end + 1):
            if els[k].tag == T:
                wide_tbls.add(els[k])
    for table in doc.tables:
        in_app = list(body.iterchildren()).index(table._tbl) > list(body.iterchildren()).index(app_head)
        wide = table._tbl in wide_tbls or in_app
        font_pt = 7.5 if len(table.columns) >= 7 else 8
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl_pr = table._tbl.tblPr
        for old in tbl_pr.findall(qn("w:tblBorders")):
            tbl_pr.remove(old)
        borders = OxmlElement("w:tblBorders")
        borders.append(_border("w:top", 8, "000000")); borders.append(_border("w:bottom", 8, "000000"))
        tbl_pr.append(borders)
        for r_i, row in enumerate(table.rows):
            for cell in row.cells:
                if r_i == 0:
                    tc_pr = cell._tc.get_or_add_tcPr()
                    tb = OxmlElement("w:tcBorders"); tb.append(_border("w:bottom", 4, "000000")); tc_pr.append(tb)
                for p in cell.paragraphs:
                    p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.first_line_indent = Inches(0)
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    for r in p.runs:
                        r.font.size = Pt(font_pt); r.font.name = "Times New Roman"
        _set_widths(table, text_width_in=(TEXT_W - 0.1) if wide else (COL_W - 0.05), font_pt=font_pt)

    # images and equations: column width in the body, page width for wide figures
    size_images(body, wide_drawings)
    # code: its own paragraph style (pandoc's "Source Code" style is missing from the template)
    from docx.enum.style import WD_STYLE_TYPE
    code_style = doc.styles.add_style("Code Listing", WD_STYLE_TYPE.PARAGRAPH)
    code_style.base_style = None
    code_style.font.name, code_style.font.size = "Courier New", Pt(7.5)
    cpf = code_style.paragraph_format
    cpf.alignment, cpf.first_line_indent, cpf.left_indent = WD_ALIGN_PARAGRAPH.LEFT, Inches(0), Inches(0)
    cpf.space_before, cpf.space_after, cpf.line_spacing = Pt(2), Pt(8), 1.0
    for p in doc.paragraphs:
        if style_of(p._p) == "SourceCode":
            p.style = code_style
            for r in p.runs:
                r.font.name = "Courier New"; r.font.size = Pt(7.5)
            continue
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Inches(0)
            p.paragraph_format.left_indent = Inches(0)
    doc.save(path)


def main():
    if not AUX.exists():
        raise SystemExit("run  python report/make_ieee.py  first (the IEEE .aux sets the numbering)")
    docx_prep.render_equations = render_equations_column
    docx_prep.read_labels = read_labels
    meta = {"title": "One More Test? Reinforcement Learning for Cost-Aware Sequential Diagnosis",
            "author": "Parisa Rostami", "date": ""}
    # keep the code listings away from the text clean-up (their $, _ and \\ are code, not LaTeX)
    listings = []

    def hold(m):
        listings.append(m.group(0))
        return f"\n\nLSTHOLD{len(listings) - 1}X\n\n"
    src = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", hold, latex_source(), flags=re.S)
    src = docx_prep.prepare(src, AUX, meta, OUT)
    src = number_ieee(src)
    src = re.sub(r"LSTHOLD(\d+)X", lambda m: listings[int(m.group(1))], src)
    # the IEEE aux numbers figures and tables; map the wide ones to their printed numbers
    labels = docx_prep.read_labels(AUX)
    wide = set()
    for lab, num in labels.items():
        if (lab.startswith("tab:") or lab.startswith("fig:")) and lab not in ONE_COLUMN:
            wide.add(f"{lab[:3]}:{num}")
    tmp = OUT / "_pandoc_ieee.tex"
    tmp.write_text(src, encoding="utf-8")
    pre = (HERE / "templates" / "preamble.tex").read_text(encoding="utf-8")
    bib = re.search(r"\\begin\{filecontents\*\}\[overwrite\]\{refs.bib\}\n(.*?)\\end\{filecontents\*\}", pre, re.S)
    (OUT / "refs.bib").write_text(bib.group(1), encoding="utf-8")
    shutil.copy(HERE / "figure_loop.png", OUT / "figure_loop.png")
    make_reference()
    cmd = ["pandoc", tmp.name, "-f", "latex", "-t", "docx", "-o", DOCX.name, "--reference-doc", REF.name,
           "--citeproc", "--bibliography", "refs.bib", "--csl", "../ieee.csl",
           "--resource-path", f".:{HERE.parent / 'figures'}", "--no-highlight",
           "-M", "reference-section-title=References"]
    subprocess.run(cmd, cwd=OUT, check=True)
    for f in [tmp, REF, *OUT.glob("_eq*.png")]:
        f.unlink(missing_ok=True)
    layout(DOCX, wide)
    print(f"  saved {DOCX.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
