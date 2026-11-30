"""Build the report PDF with LaTeX from report/report.md (the single source of the report text).

    python report/build_report.py

report.md --pandoc--> report.tex (article class, Latin Modern fonts, booktabs tables, numbered sections, contents)
          --LaTeX---> report.pdf

The LaTeX engine is the first one found of: tectonic, xelatex, lualatex, pdflatex. Without any, report.tex is still
written and can be compiled anywhere (e.g. Overleaf, together with the figures it references).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD, TEX, PDF = HERE / "report.md", HERE / "report.tex", HERE / "report.pdf"

PREAMBLE = r"""
\usepackage{booktabs}
\usepackage{float}
\floatplacement{figure}{H}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage{microtype}
\usepackage{needspace}
\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small How Many Should We Stock?}
\fancyhead[R]{\small ML course project, Topic 3}
\fancyfoot[C]{\small\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\setlength{\parskip}{0.45em}
\setlength{\parindent}{0pt}
\usepackage{etoolbox}
\AtBeginEnvironment{longtable}{\small}
\renewcommand{\arraystretch}{1.12}
"""


def crop_ui_screenshot() -> None:
    """The report shows the forecast page without the sidebar and page title (taken by app/screenshot_ui.py)."""
    src, dst = HERE / "figures" / "ui_forecast_stock.png", HERE / "figures" / "ui_forecast_stock_report.png"
    if src.exists():
        from PIL import Image
        Image.open(src).crop((360, 180, 1460, 1090)).save(dst)


def write_tex() -> None:
    import pypandoc
    crop_ui_screenshot()
    header = HERE / "_preamble.tex"
    header.write_text(PREAMBLE, encoding="utf-8")
    try:
        pypandoc.convert_file(
            str(MD), "latex", outputfile=str(TEX),
            extra_args=["--standalone", "--number-sections", "--toc", "--toc-depth=1",
                        f"--resource-path={HERE}", f"--include-in-header={header}",
                        "-V", "documentclass=article", "-V", "fontsize=11pt", "-V", "papersize=a4",
                        "-V", "geometry=margin=2.2cm", "-V", "colorlinks=true", "-V", "linkcolor=blue!50!black",
                        "-V", "urlcolor=blue!50!black", "-V", "toccolor=black"])
    finally:
        header.unlink(missing_ok=True)
    # older LaTeX installations do not know the 'alt' key of \includegraphics: drop it
    import re
    t = TEX.read_text(encoding="utf-8")
    t = re.sub(r",alt=\{(?:[^{}]|\{[^{}]*\})*\}", "", t)
    # team members: one per line on the title page
    t = re.sub(r"\\author\{(.*?)\}\n", lambda m: "\\author{" + m.group(1).replace(" \\and ", " \\\\ ") + "}\n",
               t, count=1, flags=re.S)
    # a bold run-in heading must not be left alone at the bottom of a page
    t = re.sub(r"^\\textbf\{(Interpretation\.|Findings\.|Conclusions\.|Limitations\.)\}",
               r"\\needspace{7\\baselineskip}\\textbf{\1}", t, flags=re.M)
    t = re.sub(r"\\begin\{longtable\}\[\]\{(.*?)\}\n(.*?)\\end\{longtable\}", _unbreakable, t, flags=re.S)
    TEX.write_text(t, encoding="utf-8")


def _unbreakable(m) -> str:
    """pandoc writes every table as a longtable, which may split across pages. Our tables are short, so each one is
    rewritten as a tabular inside a non-floating table: it stays in one piece, exactly where it is in the text."""
    spec, body = m.group(1), m.group(2)
    head, _, rest = body.partition("\\endhead")
    head = head.split("\\endfirsthead")[0]
    rows = rest.split("\\endlastfoot", 1)[-1]
    head = head.replace("\\noalign{}", "")
    rows = rows.replace("\\bottomrule\\noalign{}", "").replace("\\noalign{}", "")
    return ("\\begin{table}[H]\n\\centering\\small\n\\begin{tabular}{" + spec + "}\n" + head.strip() + "\n"
            + rows.strip() + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def compile_pdf() -> bool:
    engines = [("tectonic", ["tectonic", "--keep-logs", "report.tex"]),
               ("xelatex", ["xelatex", "-interaction=nonstopmode", "report.tex"]),
               ("lualatex", ["lualatex", "-interaction=nonstopmode", "report.tex"]),
               ("pdflatex", ["pdflatex", "-interaction=nonstopmode", "report.tex"])]
    for name, cmd in engines:
        exe = shutil.which(name) or (str(Path.home() / ".local/bin" / name)
                                     if (Path.home() / ".local/bin" / name).exists() else None)
        if not exe:
            continue
        cmd = [exe] + cmd[1:]
        runs = 1 if name == "tectonic" else 2          # LaTeX needs two passes for the contents page
        for _ in range(runs):
            r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout[-3000:], r.stderr[-3000:], file=sys.stderr)
                return False
        for ext in (".aux", ".log", ".out", ".toc"):
            (HERE / f"report{ext}").unlink(missing_ok=True)
        print(f"wrote {PDF} with {name}")
        return True
    print("no LaTeX engine found: report.tex written; compile it with tectonic / xelatex / Overleaf")
    return False


if __name__ == "__main__":
    write_tex()
    print(f"wrote {TEX}")
    compile_pdf()
