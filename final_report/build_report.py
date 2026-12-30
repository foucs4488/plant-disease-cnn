"""Build the browser/PDF intermediate for the member-5 final report.

The Markdown source of truth is ../REPORT.md.  This script only adds a cover,
typography and print layout; it does not calculate or alter any result.
Print the generated HTML with Microsoft Edge/Chromium to obtain the PDF.
"""

from __future__ import annotations

import re
from pathlib import Path

import markdown
from markdown.extensions.toc import slugify_unicode


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "REPORT.md"
OUTPUT = HERE / "plant_disease_cnn_final_report.html"


CSS = r"""
:root {
  --navy: #102f3f;
  --teal: #0d7977;
  --teal-dark: #075b5c;
  --sky: #e9f5f4;
  --ink: #1f2b31;
  --muted: #52636c;
  --line: #cfddde;
  --paper: #ffffff;
  --canvas: #eaf0f1;
  --amber: #ad651c;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--canvas);
  color: var(--ink);
  font-family: "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
    "PingFang SC", "Segoe UI", sans-serif;
  font-size: 16px;
  line-height: 1.82;
  text-rendering: optimizeLegibility;
}
.document {
  max-width: 1060px;
  margin: 30px auto 54px;
  padding: 44px 68px 58px;
  background: var(--paper);
  box-shadow: 0 18px 55px rgba(16, 47, 63, .12);
  border-radius: 18px;
}
.cover {
  position: relative;
  overflow: hidden;
  margin: -16px -22px 34px;
  padding: 42px 44px 34px;
  color: #f0fbfb;
  background:
    radial-gradient(circle at 92% 6%, rgba(109, 223, 202, .25) 0 15%, transparent 43%),
    linear-gradient(132deg, #102f3f 0%, #124d5c 49%, #0d7977 100%);
  border-radius: 20px;
  box-shadow: 0 15px 35px rgba(15, 66, 75, .23);
}
.cover::before {
  content: "COURSE PROJECT  ·  FINAL DELIVERY";
  position: absolute;
  top: 22px;
  right: 32px;
  font: 700 10px/1.5 "Segoe UI", sans-serif;
  letter-spacing: .17em;
  color: #b8e9e3;
  opacity: .82;
}
.cover h1 {
  max-width: 720px;
  margin: 24px 0 8px;
  color: #fff;
  border: 0;
  padding: 0;
  font-size: 2.25rem;
  line-height: 1.35;
  letter-spacing: .02em;
}
.cover h1 + p { margin: 4px 0 24px; font-size: 1.12rem; color: #bdeee8; }
.cover strong { color: inherit; }
.cover h1 + p strong { font-weight: 600; }
.cover ul {
  display: grid;
  grid-template-columns: 1fr;
  gap: 7px 20px;
  margin: 0;
  padding: 22px 0 0;
  border-top: 1px solid rgba(219, 255, 249, .24);
  font-size: .9rem;
  line-height: 1.68;
  list-style: none;
}
.cover li {
  position: relative;
  margin: 0;
  padding-left: 17px;
  color: #e0f4f2;
}
.cover li::before {
  content: "";
  position: absolute;
  left: 0;
  top: .68em;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #77dacb;
}
.cover a { color: #aef6e8; text-decoration-color: rgba(174, 246, 232, .55); }
.cover code { color: #d6fff9; background: rgba(255, 255, 255, .10); }

.toc-card {
  margin: 0 0 30px;
  padding: 19px 25px 20px;
  border: 1px solid var(--line);
  border-left: 4px solid var(--teal);
  background: #f6fbfa;
  border-radius: 4px 12px 12px 4px;
}
.toc-card .toc-title {
  margin: 0 0 7px;
  color: var(--teal-dark);
  font-size: .96rem;
  font-weight: 700;
  letter-spacing: .12em;
}
.toc-card .toc > ul { margin: 0; padding-left: 1.25em; }
.toc-card .toc ul ul { padding-left: 1.2em; margin: .12em 0; }
.toc-card li { margin: .1em 0; }
.toc-card li::marker { color: var(--teal); }
.toc-card a { color: #24525e; text-decoration: none; }
.toc-card a:hover { color: var(--teal-dark); text-decoration: underline; }

h1, h2, h3, h4 { color: var(--navy); line-height: 1.42; }
.headerlink { display: none !important; }
h2 {
  margin: 2.25em 0 1em;
  padding: 0 0 .46em;
  border-bottom: 2px solid var(--teal);
  font-size: 1.64rem;
  letter-spacing: .01em;
}
h3 {
  margin: 1.75em 0 .65em;
  color: var(--teal-dark);
  font-size: 1.18rem;
}
h4 { margin: 1.4em 0 .5em; font-size: 1.03rem; }
h2 a, h3 a, h4 a, h5 a, h6 a { color: inherit; text-decoration: none; }
p { margin: .68em 0; orphans: 3; widows: 3; }
strong { color: #102f3f; }
a { color: #076f7d; text-decoration-thickness: .07em; text-underline-offset: .16em; }
a:hover { color: #ac4e15; }
ul, ol { padding-left: 1.65em; margin: .6em 0 1em; }
li { margin: .25em 0; }
li > p { margin: .15em 0; }
li input[type="checkbox"] { margin-right: .35em; accent-color: var(--teal); }
hr { border: 0; border-top: 1px solid var(--line); margin: 2em 0; }
blockquote {
  margin: 1.35em 0;
  padding: .8em 1.2em;
  color: #214955;
  background: #f0f9f8;
  border-left: 4px solid #5fb5ae;
  border-radius: 0 9px 9px 0;
}
blockquote p { margin: .25em 0; }
code {
  font-family: "Cascadia Code", "Consolas", "SFMono-Regular", monospace;
  font-size: .88em;
  color: #174a5c;
  background: #edf4f6;
  padding: .13em .36em;
  border-radius: 4px;
  word-break: break-word;
}
pre {
  margin: 1em 0 1.4em;
  padding: 16px 19px;
  background: #102b38;
  color: #e1f2f5;
  border-radius: 10px;
  line-height: 1.55;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
}
pre code { padding: 0; color: inherit; background: transparent; font-size: .86rem; }
table {
  display: table;
  width: 100%;
  border-collapse: collapse;
  margin: 1.1em 0 1.5em;
  font-size: .9rem;
  line-height: 1.62;
  font-variant-numeric: tabular-nums;
}
thead { display: table-header-group; }
th, td {
  padding: 8px 11px;
  border: 1px solid #c9d8dc;
  text-align: left;
  vertical-align: top;
  overflow-wrap: anywhere;
}
th { color: #f5ffff; background: #164b5b; font-weight: 600; }
tbody tr:nth-child(even) td { background: #f5f9fa; }
tbody tr:hover td { background: #edf8f6; }
img {
  display: block;
  max-width: 100%;
  height: auto;
  max-height: 710px;
  margin: 1.15em auto .65em;
  border: 1px solid #d8e4e6;
  border-radius: 10px;
  background: #fff;
  box-shadow: 0 5px 14px rgba(27, 63, 72, .08);
}
p:has(> img) { text-align: center; }
p:has(> img) + p { color: var(--muted); font-size: .9rem; }

.colophon {
  margin-top: 3.5em;
  padding-top: 18px;
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: .83rem;
  text-align: center;
  letter-spacing: .04em;
}

@media (max-width: 760px) {
  .document { margin: 0; padding: 24px 22px 40px; border-radius: 0; }
  .cover { margin: -10px -8px 24px; padding: 30px 25px 26px; border-radius: 14px; }
  .cover h1 { font-size: 1.75rem; }
  .cover::before { position: static; display: block; margin-top: 2px; }
  .cover h1 { margin-top: 8px; }
  table { display: block; overflow-x: auto; white-space: normal; }
  h2 { font-size: 1.42rem; }
}

@page {
  size: A4;
  margin: 16mm 13mm 17mm 13mm;
}
@media print {
  * { -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }
  html, body { background: #fff !important; font-size: 10pt; line-height: 1.68; }
  .document { max-width: none; width: auto; margin: 0; padding: 0; box-shadow: none; border-radius: 0; }
  .cover {
    min-height: 255mm;
    margin: 0;
    padding: 36mm 19mm 20mm;
    border-radius: 6mm;
    box-shadow: none;
    break-after: page;
    page-break-after: always;
  }
  .cover::before { top: 24mm; right: 18mm; font-size: 8pt; }
  .cover h1 { margin-top: 12mm; font-size: 29pt; line-height: 1.42; }
  .cover h1 + p { font-size: 13pt; margin-bottom: 13mm; }
  .cover ul { gap: 4mm; padding-top: 8mm; font-size: 9.3pt; line-height: 1.72; }
  .toc-card { margin-bottom: 8mm; padding: 5mm 7mm; break-after: page; page-break-after: always; }
  .toc-card .toc-title { font-size: 11pt; }
  .toc-card .toc > ul { columns: 2; column-gap: 9mm; }
  .toc-card .toc > ul > li { break-inside: avoid; }
  .toc-card .toc ul ul { display: none; }
  .toc-card a { font-size: 9.2pt; }
  h2 {
    margin: 0 0 5mm;
    padding-bottom: 2.4mm;
    font-size: 19pt;
    break-before: page;
    page-break-before: always;
    break-after: avoid;
  }
  h3 { margin: 6mm 0 2.5mm; font-size: 12.5pt; break-after: avoid; }
  h3 + p { break-after: avoid; page-break-after: avoid; }
  h4 { margin: 4mm 0 2mm; font-size: 11pt; break-after: avoid; }
  h2 + h3 { margin-top: 2mm; }
  p { margin: 2.4mm 0; }
  a { color: #086976; text-decoration: none; }
  code { font-size: .92em; }
  pre { margin: 3mm 0 4mm; padding: 3mm 4mm; border-radius: 2mm; break-inside: avoid; }
  pre code { font-size: 8pt; }
  table { margin: 3mm 0 4mm; font-size: 8.3pt; line-height: 1.52; }
  th, td { padding: 1.45mm 2mm; }
  thead { display: table-header-group; }
  tr { break-inside: avoid; page-break-inside: avoid; }
  img { max-height: 151mm; margin: 3mm auto 2mm; border-radius: 2mm; box-shadow: none; break-inside: avoid; }
  img[src*="confusion_matrix"] { max-height: 108mm; width: auto; }
  p:has(> img) { break-inside: avoid; break-after: avoid; }
  blockquote { margin: 3mm 0; padding: 2.5mm 4mm; break-inside: avoid; }
  .colophon { margin-top: 10mm; padding-top: 4mm; font-size: 8pt; }
}
"""


def rebase_local_links(html: str) -> str:
    """Make REPORT.md's repository-relative links valid inside final_report/."""

    def replace(match: re.Match[str]) -> str:
        attr, quote, url = match.groups()
        if url.startswith(("http://", "https://", "#", "mailto:", "data:", "../")):
            return match.group(0)
        return f"{attr}={quote}../{url}{quote}"

    return re.sub(r'\b(href|src)=(["\'])([^"\']+)\2', replace, html)


def build() -> Path:
    source = SOURCE.read_text(encoding="utf-8")
    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "toc", "sane_lists", "attr_list"],
        extension_configs={
            "toc": {
                "title": "",
                "permalink": "§",
                "toc_depth": "2-3",
                "slugify": slugify_unicode,
            }
        },
        output_format="html5",
    )
    body = md.convert(source)
    body = rebase_local_links(body)

    # The first H1, tagline and metadata bullets comprise the report's cover.
    match = re.match(r"(?s)(.*?)(?=<h2\b)", body)
    if not match:
        raise RuntimeError("Expected report introduction before first <h2>")
    cover, remainder = match.group(1), body[match.end() :]
    html = "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="zh-CN">',
            "<head>",
            '  <meta charset="utf-8">',
            '  <meta name="viewport" content="width=device-width, initial-scale=1">',
            "  <title>基于卷积神经网络的植物叶片病害识别｜最终实验报告</title>",
            "  <style>",
            CSS,
            "  </style>",
            "</head>",
            "<body>",
            '  <main class="document">',
            '    <header class="cover">',
            cover,
            "    </header>",
            '    <nav class="toc-card" aria-label="报告目录">',
            '      <div class="toc-title">阅读导航 / CONTENTS</div>',
            md.toc,
            "    </nav>",
            remainder,
            '    <footer class="colophon">成员 5 最终交付 · 2026-12-30 · 数据、数值与证据边界以 REPORT.md 为准</footer>',
            "  </main>",
            "</body>",
            "</html>",
            "",
        ]
    )
    OUTPUT.write_text(html, encoding="utf-8", newline="\n")
    return OUTPUT


if __name__ == "__main__":
    generated = build()
    print(f"Built {generated} ({generated.stat().st_size:,} bytes)")
