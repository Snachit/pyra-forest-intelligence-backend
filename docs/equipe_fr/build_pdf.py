"""Rebuild the team PDFs from their Markdown sources.

Needs: the `markdown` package (pip install markdown) and Brave or Chrome (path in BRAVE).
Usage, from this folder:  python build_pdf.py /tmp guide_equipe_fr.md analyse_R_fr.md
"""
import re
import subprocess
import sys
from pathlib import Path

import markdown

BRAVE = "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm;
        @bottom-center { content: "PYRA — Forest Intelligence · " counter(page) " / " counter(pages);
                         font: 8.5pt -apple-system, 'Helvetica Neue', Arial, sans-serif; color: #8a8a8a; } }
html { font: 10.4pt/1.5 -apple-system, 'Helvetica Neue', Arial, sans-serif; color: #1f2328; }
body { margin: 0; }
h1 { font-size: 21pt; line-height: 1.2; color: #b4381f; margin: 0 0 6pt; padding-bottom: 6pt;
     border-bottom: 2.5pt solid #e5583a; }
h2 { font-size: 14.5pt; color: #b4381f; margin: 20pt 0 6pt; padding-bottom: 3pt;
     border-bottom: 0.8pt solid #f0c2b5; break-after: avoid; }
h3 { font-size: 12pt; color: #3a3a3a; margin: 14pt 0 4pt; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
p { margin: 4pt 0 6pt; }
ul, ol { margin: 3pt 0 7pt; padding-left: 18pt; }
li { margin: 1.5pt 0; }
strong { color: #111; }
em { color: #444; }
a { color: #b4381f; text-decoration: none; }
code { font: 8.9pt 'SF Mono', Menlo, Consolas, monospace; background: #f4f1ee; padding: 0.5pt 3pt; border-radius: 3pt; }
pre { background: #f7f4f1; border: 0.6pt solid #e6ded6; border-left: 3pt solid #e5583a; border-radius: 4pt;
      padding: 7pt 9pt; overflow: hidden; white-space: pre-wrap; break-inside: avoid; margin: 6pt 0 9pt; }
pre code { background: none; padding: 0; font-size: 8.4pt; line-height: 1.42; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9pt; break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: #fbe6df; color: #5a1d0f; text-align: left; font-weight: 600; }
th, td { border: 0.6pt solid #e2d6cf; padding: 3.5pt 6pt; vertical-align: top; }
tbody tr:nth-child(even) td { background: #fcfaf8; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; background: #fff4e5; border-left: 3pt solid #f0a030;
             border-radius: 3pt; break-inside: avoid; }
blockquote p { margin: 2pt 0; }
img { display: block; max-width: 100%; max-height: 105mm; margin: 8pt auto 2pt; break-inside: avoid;
      border: 0.6pt solid #e6e6e6; border-radius: 3pt; }
p:has(> img) { break-inside: avoid; text-align: center; }
hr { border: none; border-top: 0.6pt solid #e2d6cf; margin: 14pt 0; }
"""

LIST_ITEM = re.compile(r"^\s*([-*+]|\d+\.)\s")


def add_blank_lines_before_lists(text: str) -> str:
    """Python-Markdown needs a blank line between a paragraph and the list after it."""
    out, in_code = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code:
            line = re.sub(r"^ {2,3}(?=([-*+]|\d+\.) )", "    ", line)
        if (not in_code and LIST_ITEM.match(line) and out and out[-1].strip()
                and not LIST_ITEM.match(out[-1]) and not out[-1].startswith(("  ", "\t", "|"))):
            out.append("")
        out.append(line)
    return "\n".join(out) + "\n"


def convert(md_path: Path, pdf_path: Path, work_dir: Path) -> None:
    text = add_blank_lines_before_lists(md_path.read_text(encoding="utf-8"))
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    title = re.search(r"^# (.+)$", text, re.M).group(1)
    base = md_path.parent.resolve().as_uri() + "/"
    html = (f'<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><base href="{base}">'
            f"<title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>")
    html_path = work_dir / (md_path.stem + ".html")
    html_path.write_text(html, encoding="utf-8")
    subprocess.run([BRAVE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={pdf_path}",
                    html_path.resolve().as_uri()], check=True, capture_output=True, timeout=120)
    print("wrote", pdf_path)


if __name__ == "__main__":
    work = Path(sys.argv[1])
    for md in sys.argv[2:]:
        md = Path(md)
        convert(md, md.with_suffix(".pdf").resolve(), work)
