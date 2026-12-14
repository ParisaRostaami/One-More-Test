"""Build the IEEE conference-format version of the CS 898BG final report.

The text, tables, figures and code appendix are the same as in
report/out/One_More_Test_CS898BG_Final_Report.tex (made by build_documents.py
--only course); this script only changes the layout:

* IEEEtran conference class (two columns, Times, numbered references);
* title, author block, abstract and index terms in IEEE form, with the
  experimental question in a plain box under the index terms;
* wide tables and figures span both columns (table*, figure*);
* references come after the conclusion, then the appendices, including the
  full source code, in one column so the listings stay readable.

Usage:  python report/make_ieee.py   (after build_documents.py --only course)
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SRC = OUT / "One_More_Test_CS898BG_Final_Report.tex"
DST = OUT / "One_More_Test_CS898BG_Final_Report_IEEE.tex"

WSU_ID = "B474f246"

# floats that fit one column (everything else spans both columns)
ONE_COLUMN = {"fig:frontier", "tab:hparams", "tab:frozen", "tab:toppaths"}
# narrower column specs for the one-column tables
COLSPEC = {
    "tab:hparams": ("{lp{8.2cm}}", "{@{}p{2.9cm}p{5.35cm}@{}}"),
    "tab:frozen": ("{p{6.6cm}p{8.0cm}}", "{@{}p{3.7cm}p{4.55cm}@{}}"),
}

PREAMBLE = r"""\documentclass[conference,letterpaper]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage[T1]{fontenc}
\IfFileExists{newtxtext.sty}{\usepackage{newtxtext,newtxmath}}{\usepackage{mathptmx}}
\IfFileExists{newtxtt.sty}{\usepackage[scaled=.92]{newtxtt}}{\usepackage{courier}}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,array,longtable}
\renewcommand{\arraystretch}{1.12}
\usepackage{enumitem}
\setlist{topsep=0.25em,itemsep=0.1em,leftmargin=1.2em}
\usepackage{graphicx}
\graphicspath{{../../figures/}{../figures/}{figures/}{./}}
\usepackage{float}
\usepackage{xcolor}
\definecolor{accent}{RGB}{25,55,95}
\definecolor{boxfill}{RGB}{241,245,250}
\definecolor{rulegray}{RGB}{190,198,210}
\definecolor{muted}{RGB}{90,98,110}
\usepackage[most]{tcolorbox}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc}
\usepackage[numbers,sort&compress]{natbib}
\bibliographystyle{IEEEtranN}
\usepackage[hidelinks]{hyperref}
\usepackage{listings}
\definecolor{codegray}{gray}{0.5}
\definecolor{codecomment}{gray}{0.4}
\definecolor{codestring}{gray}{0.25}
\definecolor{coderule}{gray}{0.65}
\lstset{language=Python, basicstyle=\ttfamily\scriptsize, columns=fullflexible, keepspaces=true,
  breaklines=true, breakatwhitespace=false, showstringspaces=false, upquote=true, tabsize=4,
  keywordstyle=\bfseries, commentstyle=\color{codecomment}\itshape, stringstyle=\color{codestring},
  frame=lines, framerule=0.3pt, rulecolor=\color{coderule}, aboveskip=4pt, belowskip=6pt, xleftmargin=2pt,
  postbreak=\mbox{\textcolor{codegray}{$\hookrightarrow$}\space}}
\newtcolorbox{questionbox}{enhanced,sharp corners,colback=white,colframe=black,boxrule=0.5pt,
  left=5pt,right=5pt,top=4pt,bottom=4pt}
\setlength{\textfloatsep}{10pt plus 2pt minus 2pt}
\setlength{\dbltextfloatsep}{10pt plus 2pt minus 2pt}
"""

TITLE = r"""\title{One More Test? Reinforcement Learning for\\ Cost-Aware Sequential Diagnosis}

\author{\IEEEauthorblockN{Parisa Rostami}
\IEEEauthorblockA{\textit{Department of Electrical Engineering and Computer Science}\\
\textit{Wichita State University}, Wichita, KS, USA\\
WSU ID: <<ID>>\\[2pt]
\footnotesize CS 898BG Reinforcement Learning, Final Project Report (Instructor: Sourabh Bose)}}

\maketitle
\pagestyle{plain}
\thispagestyle{plain}

\begin{abstract}
<<ABSTRACT>>
\end{abstract}

\begin{IEEEkeywords}
reinforcement learning, sequential diagnosis, cost-sensitive classification, active feature acquisition,
proximal policy optimization, dynamic programming, breast cancer
\end{IEEEkeywords}

\begin{questionbox}
\small\textbf{Experimental question.}\enspace<<QUESTION>>
\end{questionbox}
"""


def between(text: str, start: str, end: str) -> str:
    i = text.index(start) + len(start)
    return text[i:text.index(end, i)].strip()


def widen(body: str) -> str:
    """table -> table*, figure -> figure*, except the floats listed in ONE_COLUMN."""
    def fix(m: re.Match) -> str:
        env, block = m.group(1), m.group(0)
        label = re.search(r"\\label\{([^}]+)\}", block)
        label = label.group(1) if label else ""
        if label in COLSPEC:
            old, new = COLSPEC[label]
            block = block.replace(old, new, 1)
        if label in ONE_COLUMN:
            block = block.replace(f"\\begin{{{env}}}[htbp]", f"\\begin{{{env}}}[!t]", 1)
            block = block.replace("\\centering\\small", "\\centering\\footnotesize", 1)
            return block
        block = block.replace(f"\\begin{{{env}}}[htbp]", f"\\begin{{{env}*}}[!t]", 1)
        return block[: block.rindex(f"\\end{{{env}}}")] + f"\\end{{{env}*}}"

    return re.sub(r"\\begin\{(table|figure)\}\[htbp\].*?\\end\{\1\}", fix, body, flags=re.S)


def convert(src: str) -> str:
    bib = src[: src.index("\\documentclass")]          # the embedded refs.bib (filecontents)
    doc = src[src.index("\\begin{document}") + len("\\begin{document}"):]

    question = between(doc, "{\\color{accent}\\bfseries Experimental question.}\\enspace", "\\end{questionbox}")
    question = question.replace("\\smallskip\n", "\\par\\smallskip\n").replace("{\\small Q1", "{Q1")
    abstract = between(doc, "\\textbf{\\color{accent}Abstract.}", "\\end{summarybox}")

    body = doc[doc.index("% ==================================================================\n\\section{Experimental"):]
    main, rest = body.split("\\appendix", 1)
    appendices, _ = rest.split("% ================= References =================", 1)

    main = main.replace(
        "  V^*(s)=\\max\\Big\\{-\\min\\big(\\rho\\,p(s),\\,1-p(s)\\big),\\ \\max_{k\\notin s}",
        "  \\begin{aligned}V^*(s)=\\max\\Big\\{&-\\min\\big(\\rho\\,p(s),\\,1-p(s)\\big),\\\\\n  &\\max_{k\\notin s}", 1)
    main = main.replace("V^*(s\\oplus(k,v))\\Big]\\Big\\}.\n  \\label{eq:bellman}",
                        "V^*(s\\oplus(k,v))\\Big]\\Big\\}.\\end{aligned}\n  \\label{eq:bellman}", 1)
    # IEEEtran adds a colon after run-in paragraph titles: drop the trailing full stop
    main = re.sub(r"\\paragraph\{([^{}]*?)\.\}", r"\\paragraph{\1}", main)
    main = widen(main)
    appendices = appendices.replace("{\\small\\bfseries\\color{accent}\\texttt{", "{\\small\\bfseries\\texttt{")
    appendices = appendices.replace("\\begin{table}[htbp]", "\\begin{table}[!htbp]")

    title = (TITLE.replace("<<ID>>", WSU_ID).replace("<<ABSTRACT>>", abstract)
             .replace("<<QUESTION>>", question))
    return (bib + PREAMBLE + "\n\\begin{document}\n\n" + title + "\n" + main.rstrip()
            + "\n\n% ================= References =================\n\\bibliography{refs}\n\n"
            + "% ================= Appendices (one column) =================\n"
            + "\\clearpage\n\\onecolumn\n\\appendices\n" + appendices.strip() + "\n\n\\end{document}\n")


def main():
    if not SRC.exists():
        raise SystemExit(f"{SRC} is missing: run  python report/build_documents.py --only course  first")
    DST.write_text(convert(SRC.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"  wrote {DST.relative_to(HERE.parent)}")
    if shutil.which("latexmk"):
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-quiet", DST.name],
                       cwd=OUT, check=True)
        print(f"  built {DST.with_suffix('.pdf').relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
