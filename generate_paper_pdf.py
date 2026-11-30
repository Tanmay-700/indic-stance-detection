"""
Compile docs/research_paper.md into a publication-ready PDF: docs/research_paper.pdf
Using IEEE / ACL conference style, KaTeX math typesetting, and embedded high-res figures.
"""
import os
import re
import base64
import subprocess
import markdown
import pypdf

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MD_PATH = os.path.join(BASE_DIR, "docs", "research_paper.md")
PDF_PATH = os.path.join(BASE_DIR, "docs", "research_paper.pdf")
HTML_TEMP = os.path.join(BASE_DIR, "docs", "research_paper_temp.html")

def get_base64_image(rel_path):
    full_path = os.path.join(BASE_DIR, rel_path)
    if os.path.exists(full_path):
        with open(full_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/png;base64,{b64}"
    return None

def main():
    print(f"Reading {MD_PATH}...")
    with open(MD_PATH, "r", encoding="utf-8") as f:
        md_text = f.read()

    # Load images as Base64
    img_arch = get_base64_image(os.path.join("docs", "model_architecture.png"))
    img_cm = get_base64_image(os.path.join("outputs", "cm_transformer_ensemble.png"))
    img_matrix = get_base64_image(os.path.join("outputs", "cross_lingual_transfer_matrix.png"))

    # Replace ASCII block diagram in Figure 1 with the actual rendered graphic + caption
    ascii_fig1_pattern = r"```\s*\[Raw Comment \(hi/bn\)\].*?```\s*\*Figure 1:[^\n]*\*"
    img_fig1_html = f"""
<div class="figure-container full-width-figure">
  <img src="{img_arch}" alt="Model Architecture" style="max-height: 240px; object-fit: contain; width: 95%; margin: 0 auto; display: block;" />
  <div class="figure-caption"><strong>Figure 1:</strong> End-to-end architecture of the proposed Localized Sequence-Pair Cross-Attention Tri-Transformer Ensemble (IndicBERTv2 + XLM-RoBERTa + MuRIL v2) with calibrated probability soft-voting and minority class multipliers.</div>
</div>
"""
    md_text = re.sub(ascii_fig1_pattern, img_fig1_html, md_text, flags=re.DOTALL)

    # In section 5.2, add Figures 2 and 3 if available
    cm_html = f"""
<div class="figures-row">
  <div class="figure-half">
    <img src="{img_cm}" alt="Ensemble Confusion Matrix" style="width: 100%; max-height: 180px; object-fit: contain;" />
    <div class="figure-caption"><strong>Figure 2:</strong> Confusion matrix on the 738-sample Indic test set.</div>
  </div>
  <div class="figure-half">
    <img src="{img_matrix}" alt="Cross-Lingual Transfer Matrix" style="width: 100%; max-height: 180px; object-fit: contain;" />
    <div class="figure-caption"><strong>Figure 3:</strong> Zero-shot stance transfer matrix (Hindi &harr; Bengali).</div>
  </div>
</div>
"""
    md_text = md_text.replace(
        "(`outputs/cm_transformer_ensemble.png`)",
        f"(Figure 2 and Figure 3)\n\n{cm_html}\n"
    )
    md_text = md_text.replace(
        "Models are optimized using AdamW (β₁ = 0.9, β₂ = 0.999, ϵ = 10⁻⁸). The learning rate η(t) across training steps t ∈ [1, T_total] is governed by:",
        'Models are optimized using AdamW <span style="white-space: nowrap;">(&beta;<sub>1</sub> = 0.9, &beta;<sub>2</sub> = 0.999, &epsilon; = 10<sup>&minus;8</sup>)</span>. The learning rate &eta;(<i>t</i>) across training steps <span style="white-space: nowrap;"><i>t</i> &isin; [1, <i>T</i><sub>total</sub>]</span> is governed by:'
    )

    # Protect block math $$ ... $$
    block_math = []
    def repl_block(m):
        block_math.append(m.group(0))
        return f"\n\n%%%BLOCK_MATH_{len(block_math)-1}%%%\n\n"
    
    md_text = re.sub(r"\$\$(.*?)\$\$", repl_block, md_text, flags=re.DOTALL)

    # Protect inline math $ ... $
    inline_math = []
    def repl_inline(m):
        inline_math.append(m.group(0))
        return f"%%%INLINE_MATH_{len(inline_math)-1}%%%"
    
    md_text = re.sub(r"(?<!\$)\$(?!\$)(.*?)(?<!\$)\$(?!\$)", repl_inline, md_text)

    # Convert markdown to HTML
    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "attr_list", "def_list"]
    )

    # Restore math
    for i, b in enumerate(block_math):
        inner = b.strip()[2:-2].strip()
        is_cases = r"\begin{cases}" in inner or len(inner) > 80
        cls = "katex-equation-block compact-cases" if is_cases else "katex-equation-block"
        html_body = html_body.replace(f"%%%BLOCK_MATH_{i}%%%", f'<div class="{cls}">$$\n{inner}\n$$</div>')

    for i, inl in enumerate(inline_math):
        html_body = html_body.replace(f"%%%INLINE_MATH_{i}%%%", inl)

    # Wrap Table 2 as full-width element spanning both columns
    html_body = re.sub(
        r"(<table>\s*<thead>\s*<tr>\s*<th[^>]*>Model Architecture</th>.*?</table>\s*<p><em>Table 2:[^<]*</em></p>)",
        r'<div class="full-width-table">\1</div>',
        html_body,
        flags=re.DOTALL
    )

    # Parse Title and Abstract to structure into IEEE / ACL header
    header_html = """
    <div class="paper-header">
      <div class="paper-course">CSET 346: Natural Language Processing &mdash; Final Technical Report</div>
      <div class="paper-inst">Bennett University, Greater Noida, UP, India</div>
      <h1 class="paper-title">Indic Stance Detection on Climate Change: A Localized Sequence-Pair Cross-Attention Approach</h1>
      <div class="authors-block">
        <div class="author-item">
          <div class="author-name">Tanmay</div>
          <div class="author-affiliation">Dept. of Computer Science &amp; Engg.<br>Bennett University<br><code>@Tanmay-700</code></div>
        </div>
        <div class="author-item">
          <div class="author-name">Prince Aggarwal</div>
          <div class="author-affiliation">Dept. of Computer Science &amp; Engg.<br>Bennett University<br><code>@princeaggarwal272</code></div>
        </div>
        <div class="author-item">
          <div class="author-name">Abhishek</div>
          <div class="author-affiliation">Dept. of Computer Science &amp; Engg.<br>Bennett University<br><code>@abhishek-4022</code></div>
        </div>
      </div>
      <div class="group-meta">
        <strong>Group:</strong> 09 &nbsp;|&nbsp; 
        <strong>Course Instructor:</strong> Dr. Supriya Chanda &nbsp;|&nbsp; 
        <strong>Code &amp; Artifacts:</strong> <a href="https://github.com/Tanmay-700/indic-stance-detection">github.com/Tanmay-700/indic-stance-detection</a>
      </div>
      <div class="target-spec-box">
        <strong>Target Claim:</strong> <em>"Climate change and global warming is a serious concern."</em> &nbsp;|&nbsp; 
        <strong>Languages:</strong> Hindi (हिंदी), Bengali (বাংলা), Code-Mixed Indic
      </div>
    </div>
    """

    abs_pos = html_body.find("<h2>Abstract</h2>")
    intro_match = re.search(r"<h2>1\.\s*Introduction</h2>", html_body, re.IGNORECASE)
    if abs_pos != -1 and intro_match:
        intro_pos = intro_match.start()
        abs_content = html_body[abs_pos:intro_pos]
        rest_content = html_body[intro_pos:]

        abs_content = re.sub(r"<h2>Abstract</h2>\s*<p>", r'<p><span class="abstract-heading">Abstract</span>&mdash;', abs_content)
        abs_content = abs_content.replace("<hr />", "").strip()
        formatted_header = f"""
        {header_html}
        <div class="abstract-box">
          {abs_content}
        </div>
        <hr class="header-divider" />
        """
        html_main = f"""
        <div class="paper-container">
          <div class="header-section">
            {formatted_header}
          </div>
          <div class="body-columns">
            {rest_content}
          </div>
        </div>
        """
    else:
        html_main = f"""
        <div class="paper-container">
          <div class="header-section">{header_html}</div>
          <div class="body-columns">{html_body}</div>
        </div>
        """

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Indic Stance Detection on Climate Change</title>

<!-- KaTeX for formula rendering -->
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js"></script>

<style>
@page {{
  size: A4 portrait;
  margin: 12mm 12mm 14mm 12mm;
}}

* {{
  box-sizing: border-box;
}}

body {{
  font-family: "Times New Roman", Times, "Cambria", Georgia, serif;
  font-size: 9.8pt;
  line-height: 1.36;
  color: #111;
  background-color: #fff;
  margin: 0;
  padding: 0;
  text-rendering: optimizeLegibility;
}}

/* Typography */
h1, h2, h3, h4 {{
  font-family: "Times New Roman", Times, serif;
  color: #000;
  margin-top: 0.75em;
  margin-bottom: 0.28em;
  font-weight: bold;
  page-break-after: avoid;
  break-after: avoid;
}}

.paper-title {{
  font-size: 17.5pt;
  text-align: center;
  font-weight: bold;
  margin: 0.1em 0 0.35em 0;
  line-height: 1.22;
}}

.paper-course {{
  text-align: center;
  font-size: 8.6pt;
  text-transform: uppercase;
  letter-spacing: 0.8px;
  color: #333;
  font-weight: 600;
}}

.paper-inst {{
  text-align: center;
  font-size: 8.6pt;
  font-style: italic;
  color: #555;
  margin-bottom: 0.4em;
}}

.authors-block {{
  display: flex;
  justify-content: space-around;
  text-align: center;
  margin: 0.45em auto 0.35em auto;
  max-width: 94%;
}}

.author-item {{
  flex: 1;
  padding: 0 5px;
}}

.author-name {{
  font-size: 10.8pt;
  font-weight: bold;
  color: #111;
}}

.author-affiliation {{
  font-size: 8.2pt;
  color: #444;
  line-height: 1.22;
  margin-top: 2px;
}}

.group-meta {{
  text-align: center;
  font-size: 8.5pt;
  color: #333;
  margin-top: 3px;
}}

.target-spec-box {{
  text-align: center;
  font-size: 8.5pt;
  background-color: #f8f9fa;
  border: 1px solid #e2e8f0;
  border-radius: 4px;
  padding: 3px 8px;
  margin: 5px auto 6px auto;
  max-width: 96%;
}}

.abstract-box {{
  background: #fdfdfe;
  border-left: 2.5px solid #2563eb;
  padding: 5px 12px;
  margin: 5px 10px 4px 10px;
  text-align: justify;
  font-size: 8.9pt;
  line-height: 1.32;
}}

.abstract-heading {{
  font-weight: bold;
  font-style: italic;
  font-size: 8.9pt;
  letter-spacing: 0.3px;
}}

.abstract-box p {{
  margin: 2px 0;
}}

.header-divider {{
  border: 0;
  border-top: 1.2px solid #222;
  margin: 6px 0 8px 0;
}}

/* Two Column Layout */
.body-columns {{
  column-count: 2;
  column-gap: 16px;
  text-align: justify;
}}

h2 {{
  font-size: 10.8pt;
  text-transform: uppercase;
  border-bottom: 0.5px solid #ccc;
  padding-bottom: 1.5px;
  margin-top: 0.8em;
  margin-bottom: 0.28em;
}}

h3 {{
  font-size: 10pt;
  margin-top: 0.7em;
  margin-bottom: 0.22em;
}}

h4 {{
  font-size: 9.4pt;
  font-style: italic;
  margin-top: 0.55em;
  margin-bottom: 0.18em;
}}

p {{
  margin: 0 0 0.4em 0;
  text-indent: 0.9em;
}}

p:first-of-type {{
  text-indent: 0;
}}

ul, ol {{
  margin: 0.15em 0 0.42em 0;
  padding-left: 1.15em;
}}

li {{
  margin-bottom: 0.12em;
}}

/* Booktabs Table Styling */
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 8.0pt;
  margin: 6px 0;
  break-inside: avoid;
  page-break-inside: avoid;
}}

th, td {{
  padding: 2.5px 3.5px;
  text-align: center;
}}

th {{
  border-top: 1.3px solid #111;
  border-bottom: 0.8px solid #333;
  font-weight: bold;
  background-color: #f1f5f9;
}}

td {{
  border-bottom: 0.4px solid #e2e8f0;
}}

tr:last-child td {{
  border-bottom: 1.3px solid #111;
}}

table + p em {{
  display: block;
  font-size: 7.8pt;
  text-align: center;
  color: #444;
  margin-top: 1px;
  margin-bottom: 6px;
}}

/* Code and Formulations */
code {{
  font-family: "Courier New", Consolas, monospace;
  font-size: 8.4pt;
  background: #f1f5f9;
  padding: 1px 2px;
  border-radius: 2px;
}}

pre {{
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 3px;
  padding: 4px;
  font-size: 7.8pt;
  overflow-x: auto;
  margin: 4px 0;
  break-inside: avoid;
}}

.katex-equation-block {{
  text-align: center;
  margin: 3px 0;
  padding: 1px 0;
  max-width: 100%;
  break-inside: avoid;
  page-break-inside: avoid;
}}

.katex {{
  font-size: 0.90em !important;
}}

.compact-cases .katex {{
  font-size: 0.76em !important;
}}

.full-width-figure {{
  column-span: all;
  margin: 6px auto;
  text-align: center;
  break-inside: avoid;
}}

.full-width-table {{
  column-span: all;
  margin: 8px auto 6px auto;
  padding: 2px 0;
  break-inside: avoid;
  page-break-inside: avoid;
  text-align: center;
  width: 100%;
}}

.full-width-table table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 8.0pt;
  margin: 0 auto;
}}

.full-width-table th, .full-width-table td {{
  padding: 3.5px 5px;
  border-top: 0.5px solid #cbd5e1;
  border-bottom: 0.5px solid #cbd5e1;
}}

.full-width-table th {{
  border-top: 1.2px solid #000;
  border-bottom: 1.2px solid #000;
  background-color: #f8fafc;
}}

.full-width-table p em {{
  display: block;
  font-size: 7.8pt;
  text-align: center;
  color: #444;
  margin-top: 3px;
  margin-bottom: 4px;
}}

.figures-row {{
  column-span: all;
  display: flex;
  justify-content: center;
  gap: 16px;
  margin: 8px auto;
  break-inside: avoid;
  page-break-inside: avoid;
  max-width: 98%;
}}

.figure-half {{
  flex: 1;
  text-align: center;
  max-width: 320px;
}}

.figure-half img {{
  width: 100%;
  max-height: 180px;
  object-fit: contain;
}}

.figure-caption {{
  font-size: 7.8pt;
  color: #333;
  margin-top: 2px;
  text-align: center;
  line-height: 1.25;
}}

hr {{
  border: 0;
  border-top: 0.5px solid #ddd;
  margin: 6px 0;
}}

a {{
  color: #1d4ed8;
  text-decoration: none;
}}
</style>

<script>
window.addEventListener("DOMContentLoaded", function() {{
    renderMathInElement(document.body, {{
        delimiters: [
            {{left: "$$", right: "$$", display: true}}
        ],
        throwOnError: false
    }});
}});
</script>
</head>
<body>
{html_main}
</body>
</html>"""

    with open(HTML_TEMP, "w", encoding="utf-8") as f:
        f.write(full_html)
    print(f"Generated intermediate HTML: {HTML_TEMP}")

    # Compile with Headless Chrome
    chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    print("Compiling PDF with Google Chrome Headless...")
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=6000",
        f"--print-to-pdf={PDF_PATH}",
        HTML_TEMP
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("Chrome error:", res.stderr)
    else:
        print("Chrome compilation completed.")

    if os.path.exists(HTML_TEMP):
        os.remove(HTML_TEMP)

    if os.path.exists(PDF_PATH):
        reader = pypdf.PdfReader(PDF_PATH)
        page_count = len(reader.pages)
        size_kb = os.path.getsize(PDF_PATH) / 1024
        print(f"SUCCESS! Generated {PDF_PATH}")
        print(f"Total Pages: {page_count} (Maximum Allowed: 6)")
        print(f"File Size: {size_kb:.1f} KB")
        if page_count > 6:
            print("WARNING: Exceeds 6-page limit. Layout tuning required.")
        else:
            print("Page count strictly within the 6-page course limit!")
    else:
        print("ERROR: PDF was not generated.")

if __name__ == "__main__":
    main()
