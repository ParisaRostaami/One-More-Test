"""Prepare the LaTeX report for pandoc so the Word version reads like the PDF.

pandoc converts most of the report well, but not everything the PDF uses.
This module rewrites the LaTeX source before conversion:

* section, figure, table and equation numbers are taken from the LaTeX .aux
  file and written into the text (so Word shows the same numbers as the PDF,
  including A, B, C... for the appendix);
* inline math becomes plain text with Unicode symbols and real sub/superscripts
  (inline Word equations render unreliably outside Microsoft Word);
* the TikZ diagram becomes its PNG, the coloured boxes become quotes,
  description lists become bulleted lists with bold labels;
* the embedded bibliography file and the hand-made title block are removed
  (pandoc builds the title from metadata and the reference list with citeproc).
"""

from __future__ import annotations

import re
from pathlib import Path

GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "varepsilon": "ε", "epsilon": "ε",
         "lambda": "λ", "rho": "ρ", "tau": "τ", "pi": "π", "sigma": "σ", "mu": "μ", "theta": "θ",
         "Sigma": "Σ", "Delta": "Δ"}
SYMBOLS = {"le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "in": "∈", "notin": "∉", "cup": "∪",
           "times": "×", "to": "→", "mid": "|", "infty": "∞", "cdot": "·", "approx": "≈", "neq": "≠",
           "sum": "Σ", "oplus": "⊕", "ldots": "…", "dots": "…", "pm": "±", "prime": "′"}
FUNCS = {"max", "min", "log", "exp", "arg"}
DROP = {"left", "right", "big", "Big", "bigg", "Bigg", "displaystyle", "nolimits", "limits"}
SPACES = {"quad": " ", "qquad": "  ", ",": " ", ";": " ", ":": " ", "!": "", " ": " "}


# --------------------------------------------------------------------------
# inline math -> text
# --------------------------------------------------------------------------

def _group(s: str, i: int) -> tuple[str, int]:
    """Return the {...} group (or single token) starting at s[i] and the index after it."""
    if i >= len(s):
        return "", i
    if s[i] == "{":
        depth, j = 1, i + 1
        while j < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        return s[i + 1:j - 1], j
    if s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def math_to_text(m: str) -> str:
    out, i = [], 0
    while i < len(m):
        c = m[i]
        if c == "\\":
            mm = re.match(r"\\([A-Za-z]+|.)", m[i:])
            name = mm.group(1)
            i += len(mm.group(0))
            if name in GREEK:
                out.append(GREEK[name])
            elif name in SYMBOLS:
                out.append(SYMBOLS[name])
            elif name in FUNCS:
                out.append("\\textrm{" + name + "}")
            elif name in SPACES:
                out.append(SPACES[name])
            elif name in DROP:
                pass
            elif name in ("{", "}", "%", "_", "&", "#"):
                out.append({"{": "\\{", "}": "\\}"}.get(name, "\\" + name))
            elif name in ("text", "mathrm", "textrm", "operatorname", "textit", "emph"):
                g, i = _group(m, i)
                out.append("\\textrm{" + g + "}")
            elif name == "mathcal" or name == "mathbb" or name == "mathbf":
                g, i = _group(m, i)
                out.append({"E": "𝔼", "D": "𝒟", "A": "𝒜"}.get(g, g))
            elif name in ("tilde", "hat", "bar"):
                g, i = _group(m, i)
                mark = {"tilde": "\u0303", "hat": "\u0302", "bar": "\u0304"}[name]
                out.append(math_to_text(g) + mark)
            elif name == "frac":
                a, i = _group(m, i)
                b, i = _group(m, i)
                out.append(f"({math_to_text(a)})/({math_to_text(b)})")
            else:
                out.append(name)
        elif c in "_^":
            g, i = _group(m, i + 1)
            cmd = "textsubscript" if c == "_" else "textsuperscript"
            out.append(f"\\{cmd}{{{math_to_text(g)}}}")
        elif c == "{":
            g, i = _group(m, i)
            out.append(math_to_text(g))
        elif c == "}":
            i += 1
        else:
            out.append("\u2212" if c == "-" else c)     # a real minus sign
            i += 1
    text = "".join(out)
    # italic single-letter variables (not inside \textrm{...} or command names)
    parts = re.split(r"(\\[A-Za-z]+\{[^{}]*\})", text)
    for k, p in enumerate(parts):
        if p.startswith("\\textrm") or p.startswith("\\textsub") or p.startswith("\\textsuper"):
            if p.startswith("\\textsub") or p.startswith("\\textsuper"):
                inner = p[p.index("{") + 1:-1]
                inner = re.sub(r"(?<![A-Za-z\\])([A-Za-z])(?![A-Za-z])", r"\\textit{\1}", inner)
                parts[k] = p[:p.index("{") + 1] + inner + "}"
            continue
        parts[k] = re.sub(r"(?<![A-Za-z\\])([A-Za-z])(?![A-Za-z])", r"\\textit{\1}", p)
    return "".join(parts).replace("\\textrm{", "{")


def convert_inline_math(src: str) -> str:
    """Replace $...$ (not $$ or display environments) by text."""
    return re.sub(r"(?<![\\$])\$([^$]+?)\$", lambda mm: math_to_text(mm.group(1)), src)


# --------------------------------------------------------------------------
# numbering from the .aux file
# --------------------------------------------------------------------------

def read_labels(aux: Path) -> dict[str, str]:
    labels = {}
    for line in aux.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", line)
        if m and not m.group(1).endswith("@cref"):
            labels[m.group(1)] = m.group(2)
    return labels


def number_headings(src: str) -> str:
    """Write section numbers into headings (1, 1.1, ..., then A, B for the appendix)."""
    sec, sub, appendix = 0, 0, False
    out = []
    for line in src.splitlines():
        if line.strip() == "\\appendix":
            appendix, sec = True, 0
            continue
        m = re.match(r"\\(section|subsection)\{([^{}]*)\}(.*)$", line)
        if m:
            kind, title, rest = m.groups()
            if kind == "section":
                sec, sub = sec + 1, 0
                num = chr(ord("A") + sec - 1) if appendix else str(sec)
                if appendix:
                    title = f"Appendix {num}: {title}"
                    line = f"\\section*{{{title}}}{rest}"
                else:
                    line = f"\\section*{{{num}\u2002{title}}}{rest}"
            else:
                sub += 1
                num = (chr(ord("A") + sec - 1) if appendix else str(sec)) + f".{sub}"
                line = f"\\subsection*{{{num}\u2002{title}}}{rest}"
        out.append(line)
    return "\n".join(out)


def caption_prefixes(src: str, labels: dict[str, str]) -> str:
    """Prefix every caption with 'Figure N.' / 'Table N.' using the numbers LaTeX assigned."""
    def fix(env: str, word: str, text: str) -> str:
        pattern = re.compile(r"\\begin\{" + env + r"\}(.*?)\\end\{" + env + r"\}", re.S)

        def repl(mm):
            body = mm.group(1)
            lab = re.search(r"\\label\{([^}]*)\}", body)
            num = labels.get(lab.group(1), "?") if lab else "?"
            body = body.replace("\\caption{", f"\\caption{{\\textbf{{{word} {num}.}} ", 1)
            return "\\begin{" + env + "}" + body + "\\end{" + env + "}"
        return pattern.sub(repl, text)
    src = fix("figure", "Figure", src)
    return fix("table", "Table", src)


def resolve_refs(src: str, labels: dict[str, str]) -> str:
    src = re.sub(r"\\eqref\{([^}]*)\}", lambda m: f"({labels.get(m.group(1), '?')})", src)
    return re.sub(r"\\ref\{([^}]*)\}", lambda m: labels.get(m.group(1), "?"), src)


def render_equations(src: str, labels: dict[str, str], outdir: Path) -> str:
    """Replace display equations by PNG images rendered with LaTeX (same fonts as the PDF).

    Word equations converted by pandoc do not display in every viewer, an image does.
    """
    import subprocess

    count = [0]

    def repl(mm):
        body = mm.group(1)
        lab = re.search(r"\\label\{([^}]*)\}", body)
        num = labels.get(lab.group(1), "") if lab else ""
        body = re.sub(r"\\label\{[^}]*\}", "", body).strip()
        count[0] += 1
        name = f"_eq{count[0]}"
        doc = (r"\documentclass[border=4pt]{standalone}\usepackage[T1]{fontenc}"
               r"\IfFileExists{newtxtext.sty}{\usepackage{newtxtext,newtxmath}}{\usepackage{mathptmx}}"
               r"\usepackage{amsmath,amssymb}\begin{document}\begin{minipage}{6.3in}\begin{equation*}"
               + body + (r"\tag{" + num + "}" if num else "") + r"\end{equation*}\end{minipage}\end{document}")
        (outdir / f"{name}.tex").write_text(doc, encoding="utf-8")
        subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{name}.tex"], cwd=outdir,
                       stdout=subprocess.DEVNULL, check=True)
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", f"{name}.pdf", name], cwd=outdir, check=True)
        for ext in (".tex", ".pdf", ".aux", ".log"):
            (outdir / f"{name}{ext}").unlink(missing_ok=True)
        return f"\n\n\\begin{{center}}\\includegraphics[width=\\linewidth]{{{name}.png}}\\end{{center}}\n\n"
    return re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", repl, src, flags=re.S)


# --------------------------------------------------------------------------
# everything together
# --------------------------------------------------------------------------

def prepare(src: str, aux: Path, meta: dict[str, str], outdir: Path) -> str:
    labels = read_labels(aux)
    src = re.sub(r"\\begin\{filecontents\*\}.*?\\end\{filecontents\*\}\n", "", src, flags=re.S)
    # title block -> pandoc metadata
    src = re.sub(r"% =+ Title block =+\n\\begin\{center\}.*?\\end\{center\}", "", src, count=1, flags=re.S)
    src = re.sub(r"\\title\{[^\n]*\}", "\\\\title{" + meta["title"] + "}", src, count=1)
    src = re.sub(r"\\author\{[^\n]*\}", "\\\\author{" + meta["author"] + "}\n\\\\date{" + meta["date"] + "}",
                 src, count=1)
    # graphics / boxes / layout
    src = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}",
                 r"\\includegraphics[width=\\linewidth]{figure_loop.png}", src, flags=re.S)
    src = src.replace("\\begin{summarybox}", "\\begin{quote}").replace("\\end{summarybox}", "\\end{quote}")
    src = src.replace("{\\small\\setlength{\\parskip}{0pt}\\tableofcontents}", "").replace("\\newpage", "")
    src = re.sub(r"\\paragraph\{([^}]*)\}", r"\\textbf{\1} ", src)
    src = re.sub(r"\\begin\{description\}(\[[^\]]*\])?", r"\\begin{itemize}", src)
    src = src.replace("\\end{description}", "\\end{itemize}")
    src = re.sub(r"\\item\[([^\]]*)\]\s*", r"\\item \\textbf{\1}: ", src)
    src = re.sub(r"\\par\\smallskip\\parbox\{[^}]*\}\{\\footnotesize (.*?)\}\n\\end\{table\}",
                 r"\\end{table}\n\n{\\small \1}\n", src, flags=re.S)
    # numbers
    src = render_equations(src, labels, outdir)
    src = caption_prefixes(src, labels)
    src = resolve_refs(src, labels)
    src = number_headings(src)
    # inline math last (after refs so labels are not touched)
    return convert_inline_math(src)
