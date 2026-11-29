"""
Generate a publication-quality 2-page Technical / Progress Report PDF
from docs/milestone2_progress_report.md
Output: docs/milestone2_progress_report.pdf and docs/technical_report.pdf
"""
import os
import re
import shutil
import subprocess
import markdown
import pypdf

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
REPORT_MD = os.path.join(BASE_DIR, "docs", "milestone2_progress_report.md")
REPORT_PDF = os.path.join(BASE_DIR, "docs", "milestone2_progress_report.pdf")
TECH_PDF = os.path.join(BASE_DIR, "docs", "technical_report.pdf")
HTML_TEMP = os.path.join(BASE_DIR, "docs", "report_temp.html")

def main():
    print(f"Reading {REPORT_MD}...")
    with open(REPORT_MD, "r", encoding="utf-8") as f:
        md_text = f.read()

    split_marker = "## 4. Milestone 2 Experimental Results"
    parts = md_text.split(split_marker)
    if len(parts) != 2:
        print("Warning: Could not find exact split marker for page break.")
        page1_md = md_text
        page2_md = ""
    else:
        page1_md = parts[0]
        page2_md = split_marker + "\n" + parts[1]

    header_html = """
    <div class="report-header">
      <div class="inst-banner">
        <div><strong>School of Computer Science Engineering &amp; Technology</strong> | Bennett University, Greater Noida, UP</div>
        <div class="badge-group">Group ID: <strong>J03</strong></div>
      </div>
      <h1 class="report-title">CSET 346: Natural Language Processing &mdash; Milestone 2 Technical Report</h1>
      <div class="report-subtitle">Automated Stance Detection in Media on Climate Change for Indic Languages</div>
      
      <div class="meta-grid">
        <div><strong>Target Claim:</strong> <em>"Climate change and global warming is a serious concern."</em> &nbsp;|&nbsp; <strong>Target Languages:</strong> Hindi (हिंदी), Bengali (বাংলা), Code-Mixed Indic</div>
        <div><strong>Authors:</strong> Tanmay (<code>@Tanmay-700</code>), Prince Aggarwal (<code>@princeaggarwal272</code>), Abhishek (<code>@abhishek-4022</code>) &nbsp;|&nbsp; <strong>Instructor:</strong> Dr. Supriya Chanda</div>
        <div><strong>Code &amp; Artifacts:</strong> <a href="https://github.com/Tanmay-700/indic-stance-detection">github.com/Tanmay-700/indic-stance-detection</a> &nbsp;|&nbsp; <strong>Models:</strong> <a href="https://huggingface.co/rkd0702">huggingface.co/rkd0702</a> &nbsp;|&nbsp; <strong>Date:</strong> November 2026</div>
      </div>
    </div>
    """

    sec1_pos = page1_md.find("## 1. Project Overview & Objectives")
    if sec1_pos != -1:
        page1_body_md = page1_md[sec1_pos:]
    else:
        page1_body_md = page1_md

    def process_md_section(text):
        blocks = []
        def repl_b(m):
            blocks.append(m.group(0))
            return f"\n\n%%%BLOCK_MATH_{len(blocks)-1}%%%\n\n"
        text = re.sub(r"\$\$(.*?)\$\$", repl_b, text, flags=re.DOTALL)

        inlines = []
        def repl_i(m):
            inlines.append(m.group(0))
            return f"%%%INLINE_MATH_{len(inlines)-1}%%%"
        text = re.sub(r"(?<!\$)\$(?!\$)(.*?)(?<!\$)\$(?!\$)", repl_i, text)

        h = markdown.markdown(text, extensions=["tables", "fenced_code", "attr_list"])

        for i, b in enumerate(blocks):
            inner = b.strip()[2:-2].strip()
            h = h.replace(f"%%%BLOCK_MATH_{i}%%%", f'<div class="katex-equation-block">$$\n{inner}\n$$</div>')
        for i, inl in enumerate(inlines):
            h = h.replace(f"%%%INLINE_MATH_{i}%%%", inl)
        return h

    page1_body_html = process_md_section(page1_body_md)
    page2_body_html = process_md_section(page2_md)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CSET 346: Milestone 2 Technical Report (Group J03)</title>

<!-- KaTeX for formula rendering -->
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js"></script>

<style>
@page {{
  size: A4 portrait;
  margin: 7mm 10mm 7mm 10mm;
}}

* {{
  box-sizing: border-box;
}}

body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  font-size: 8.0pt;
  line-height: 1.25;
  color: #0f172a;
  background-color: #fff;
  margin: 0;
  padding: 0;
}}

.page-container {{
  page-break-after: always;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  min-height: 282mm;
  height: 282mm;
  max-height: 282mm;
  overflow: hidden;
}}

.page-container:last-child {{
  page-break-after: avoid;
}}

.report-header {{
  border-bottom: 2px solid #1e3a8a;
  padding-bottom: 2px;
  margin-bottom: 3px;
}}

.inst-banner {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 7.4pt;
  color: #475569;
  border-bottom: 1px solid #e2e8f0;
  padding-bottom: 2px;
  margin-bottom: 2px;
}}

.badge-group {{
  background: #1e3a8a;
  color: #fff;
  padding: 1.5px 7px;
  border-radius: 3px;
  font-size: 7.8pt;
  font-weight: 700;
}}

.report-title {{
  font-size: 11.8pt;
  font-weight: 800;
  color: #0f172a;
  margin: 1px 0 1px 0;
  line-height: 1.15;
}}

.report-subtitle {{
  font-size: 8.4pt;
  color: #2563eb;
  font-weight: 600;
  margin-bottom: 2px;
}}

.meta-grid {{
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 4px;
  padding: 2.5px 6px;
  font-size: 7.2pt;
  line-height: 1.26;
}}

h2 {{
  font-size: 8.8pt;
  font-weight: 700;
  color: #1e3a8a;
  text-transform: uppercase;
  letter-spacing: 0.3px;
  border-bottom: 1px solid #cbd5e1;
  padding-bottom: 1px;
  margin: 3.5px 0 1.5px 0;
}}

h3 {{
  font-size: 8.0pt;
  font-weight: 700;
  color: #334155;
  margin: 2.5px 0 1px 0;
}}

p {{
  margin: 0 0 2.5px 0;
}}

ul, ol {{
  margin: 1px 0 2.5px 0;
  padding-left: 13px;
}}

li {{
  margin-bottom: 0.8px;
}}

table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 7.0pt;
  margin: 2.5px 0 3px 0;
}}

th, td {{
  padding: 1.5px 3px;
  text-align: center;
  border: 1px solid #cbd5e1;
}}

th {{
  background: #f1f5f9;
  font-weight: 700;
  color: #0f172a;
}}

tr:nth-child(even) {{
  background: #f8fafc;
}}

code {{
  font-family: "Cascadia Code", Consolas, monospace;
  font-size: 7.2pt;
  background: #f1f5f9;
  color: #0f172a;
  padding: 0.5px 2px;
  border-radius: 2px;
  border: 1px solid #e2e8f0;
}}

.katex-equation-block {{
  text-align: center;
  margin: 1px 0;
  padding: 0;
}}

.katex {{
  font-size: 0.88em !important;
}}

a {{
  color: #2563eb;
  text-decoration: none;
  font-weight: 500;
}}

.footer-bar {{
  border-top: 1px solid #e2e8f0;
  padding-top: 2px;
  font-size: 6.8pt;
  color: #64748b;
  display: flex;
  justify-content: space-between;
  margin-top: auto;
}}

hr {{
  border: 0;
  border-top: 1px solid #e2e8f0;
  margin: 2px 0;
}}
</style>

<script>
window.addEventListener("DOMContentLoaded", function() {{
    renderMathInElement(document.body, {{
        delimiters: [
            {{left: "$$", right: "$$", display: true}},
            {{left: "\\[", right: "\\]", display: true}},
            {{left: "$", right: "$", display: false}},
            {{left: "\\(", right: "\\)", display: false}}
        ],
        throwOnError: false
    }});
}});
</script>
</head>
<body>

<!-- PAGE 1: Sections 1, 2, 3 -->
<div class="page-container">
  <div>
    {header_html}
    {page1_body_html}
  </div>
  <div class="footer-bar">
    <div>CSET 346: NLP &mdash; Group J03 | Bennett University</div>
    <div>Page 1 of 2</div>
  </div>
</div>

<!-- PAGE 2: Sections 4, 5, 6 -->
<div class="page-container">
  <div>
    {page2_body_html}
  </div>
  <div class="footer-bar">
    <div>CSET 346: NLP &mdash; Group J03 | Bennett University</div>
    <div>Page 2 of 2</div>
  </div>
</div>

</body>
</html>"""

    with open(HTML_TEMP, "w", encoding="utf-8") as f:
        f.write(full_html)
    print(f"Generated intermediate HTML: {HTML_TEMP}")

    chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    print("Compiling PDF with Google Chrome Headless...")
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=6000",
        f"--print-to-pdf={REPORT_PDF}",
        HTML_TEMP
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("Chrome error:", res.stderr)
    else:
        print("Chrome compilation completed.")

    if os.path.exists(HTML_TEMP):
        os.remove(HTML_TEMP)

    if os.path.exists(REPORT_PDF):
        shutil.copyfile(REPORT_PDF, TECH_PDF)

        reader = pypdf.PdfReader(REPORT_PDF)
        page_count = len(reader.pages)
        size_kb = os.path.getsize(REPORT_PDF) / 1024
        print(f"SUCCESS! Generated {REPORT_PDF} and {TECH_PDF}")
        print(f"Total Pages: {page_count} (Requirement: Exactly 2 pages)")
        print(f"File Size: {size_kb:.1f} KB")
        if page_count != 2:
            print(f"WARNING: Expected exactly 2 pages, got {page_count}.")
        else:
            print("EXACTLY 2 PAGES VERIFIED!")
    else:
        print("ERROR: PDF was not generated.")

if __name__ == "__main__":
    main()
