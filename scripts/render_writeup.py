"""Render docs/writeup.md to a self-contained docs/writeup.html (images inlined) and print it to
docs/writeup.pdf with headless Chrome. A minimal Markdown subset, enough for the write-up: headings,
paragraphs, lists, pipe tables, fenced code, images, links, `code`, *em*, **strong**, <sub>.

    .venv/bin/python scripts/render_writeup.py [--no-pdf]
"""
from __future__ import annotations

import base64
import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT_HTML, OUT_PDF = ROOT / "docs/writeup.md", ROOT / "docs/writeup.html", ROOT / "docs/writeup.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: A4; margin: 13mm 16mm 13mm 16mm; }
body { font-family: "Charter", "Georgia", serif; font-size: 10pt; line-height: 1.34; color: #1f1f1f; }
h1 { font-size: 16.5pt; line-height: 1.2; margin: 0 0 4pt 0; }
h2 { font-size: 12.5pt; margin: 12pt 0 4pt 0; }
h3 { font-size: 10.8pt; margin: 9pt 0 3pt 0; break-after: avoid; }
h2 { break-after: avoid; }
p { margin: 0 0 6pt 0; text-align: justify; hyphens: auto; }
p.byline { color: #555; font-size: 9.5pt; margin-bottom: 8pt; }
ul { margin: 0 0 6pt 0; padding-left: 16pt; } li { margin-bottom: 2pt; }
code { font-family: "Menlo", monospace; font-size: 8.4pt; background: #f3f3f3; padding: 0 2px; hyphens: none; }
pre { background: #f5f5f5; padding: 6pt 8pt; font-size: 7.8pt; line-height: 1.3; white-space: pre-wrap; margin: 0 0 6pt 0; }
pre code { background: none; padding: 0; font-size: 7.8pt; }
table { break-inside: avoid; border-collapse: collapse; font-size: 8.4pt; margin: 4pt auto 3pt auto; }
th, td { border-bottom: 1px solid #ddd; padding: 2pt 6pt; text-align: left; }
th { border-bottom: 1.4px solid #999; }
figure { margin: 6pt 0 8pt 0; text-align: center; break-inside: avoid; }
figure img { max-width: 54%; }
figure.wide img { max-width: 92%; }
p.caption { font-size: 8.8pt; color: #444; text-align: center; margin-top: -2pt; }
a { color: #1a56b0; text-decoration: none; }
"""


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"&lt;(/?)sub&gt;", r"<\1sub>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*([^*]+)\*(?!\w)", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def image(alt: str, src: str) -> str:
    path = (SRC.parent / src).resolve()
    data = base64.b64encode(path.read_bytes()).decode()
    wide = ' class="wide"' if "planning" in path.name else ""
    return f'<figure{wide}><img alt="{html.escape(alt)}" src="data:image/png;base64,{data}"></figure>'


def convert(md: str) -> str:
    lines, out, i = md.splitlines(), [], 0
    first_para = True
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("```"):
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1:j])) + "</code></pre>")
            i = j + 1
            continue
        m = re.match(r"^(#{1,3}) (.*)", ln)
        if m:
            n = len(m.group(1))
            out.append(f"<h{n}>{inline(m.group(2))}</h{n}>")
            i += 1
            continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", ln)
        if m:
            out.append(image(m.group(1), m.group(2)))
            i += 1
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[1:] if not all(re.fullmatch(r":?-+:?", c) for c in r)]
            t = "<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>"
            t += "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
            out.append(t + "</table>")
            continue
        if ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:])
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip():
                    items[-1] += " " + lines[i].strip()
                    i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
            continue
        para = [ln]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|!\[|\||- |```)", lines[i]):
            para.append(lines[i])
            i += 1
        text = " ".join(p.strip() for p in para)
        if re.fullmatch(r"\*[^*].*\*", text):
            out.append(f'<p class="caption">{inline(text[1:-1])}</p>')
        elif first_para:
            out.append(f'<p class="byline">{inline(text)}</p>')
        else:
            out.append(f"<p>{inline(text)}</p>")
        first_para = False
    return "\n".join(out)


def main() -> None:
    body = convert(SRC.read_text())
    OUT_HTML.write_text(f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
                        f"<title>SurpriseCurate write-up</title><style>{CSS}</style></head>"
                        f"<body>\n{body}\n</body></html>\n")
    print(f"wrote {OUT_HTML}")
    if "--no-pdf" in sys.argv:
        return
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
