"""
Generate an IEEE / ResearchGate style 3D-block system architecture diagram
using clean minimal vector icons and stage titles (no verbose tool/hyperparameter text).
Saves both SVG (docs/model_architecture.svg) and high-DPI PNG (docs/model_architecture.png).
"""

import os
import subprocess
import tempfile

BASE_DIR = r"c:\nlp1"
SVG_PATH = os.path.join(BASE_DIR, "docs", "model_architecture.svg")
PNG_PATH = os.path.join(BASE_DIR, "docs", "model_architecture.png")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def title_gap_offset(n_lines, line_gap):
    return (n_lines - 1) * line_gap * 0.35


def block3d_icon(x, y, w, h, front, top, side, stroke, title_lines, icon_svg="", dx=11, dy=-9, title_size=14.5):
    """Extruded 3D cuboid block containing a crisp vector icon above clean centered title lines."""
    top_pts = f"{x},{y} {x+dx},{y+dy} {x+w+dx},{y+dy} {x+w},{y}"
    side_pts = f"{x+w},{y} {x+w+dx},{y+dy} {x+w+dx},{y+h+dy} {x+w},{y+h}"
    cx = x + w / 2

    line_gap = title_size + 4
    text_block_h = len(title_lines) * line_gap
    if icon_svg:
        text_start_y = y + h * 0.65 + (title_size * 0.35 if len(title_lines) == 1 else -title_gap_offset(len(title_lines), line_gap))
    else:
        text_start_y = y + (h - text_block_h) / 2 + title_size * 0.85

    text_svg = []
    cur_y = text_start_y
    for line in title_lines:
        text_svg.append(
            f'<text x="{cx}" y="{cur_y:.1f}" text-anchor="middle" fill="#ffffff" '
            f'font-family="\'Times New Roman\', Georgia, serif" font-size="{title_size}" font-weight="bold">{line}</text>'
        )
        cur_y += line_gap

    return f"""
  <g>
    <polygon points="{top_pts}" fill="{top}" stroke="{stroke}" stroke-width="1" stroke-linejoin="round" />
    <polygon points="{side_pts}" fill="{side}" stroke="{stroke}" stroke-width="1" stroke-linejoin="round" />
    <rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{front}" stroke="{stroke}" stroke-width="1.2" />
    {icon_svg}
    {''.join(text_svg)}
  </g>"""


def ico_database(cx, cy):
    return f"""
    <g stroke="#ffffff" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round">
      <ellipse cx="{cx}" cy="{cy-11}" rx="15" ry="5.5" fill="rgba(255,255,255,0.16)" />
      <path d="M {cx-15} {cy-11} L {cx-15} {cy+11} A 15 5.5 0 0 0 {cx+15} {cy+11} L {cx+15} {cy-11}" />
      <path d="M {cx-15} {cy} A 15 5.5 0 0 0 {cx+15} {cy}" />
    </g>"""


def ico_funnel(cx, cy):
    return f"""
    <g stroke="#ffffff" stroke-width="1.9" fill="rgba(255,255,255,0.15)" stroke-linejoin="round">
      <polygon points="{cx-16},{cy-13} {cx+16},{cy-13} {cx+5},{cy+1} {cx+5},{cy+14} {cx-5},{cy+10} {cx-5},{cy+1}" />
    </g>"""


def ico_gears(cx, cy):
    return f"""
    <g stroke="#ffffff" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="{cx}" cy="{cy}" r="7.5" fill="rgba(255,255,255,0.15)" />
      <circle cx="{cx}" cy="{cy}" r="2.5" fill="#ffffff" />
      <path d="M {cx} {cy-14} L {cx} {cy-10} M {cx} {cy+10} L {cx} {cy+14}
               M {cx-14} {cy} L {cx-10} {cy} M {cx+10} {cy} L {cx+14} {cy}
               M {cx-10} {cy-10} L {cx-7} {cy-7} M {cx+7} {cy+7} L {cx+10} {cy+10}
               M {cx+10} {cy-10} L {cx+7} {cy-7} M {cx-7} {cy+7} L {cx-10} {cy+10}" />
    </g>"""


def ico_neural_layers(cx, cy):
    return f"""
    <g stroke="#ffffff" stroke-width="1.6" fill="rgba(255,255,255,0.2)">
      <line x1="{cx-14}" y1="{cy-8}" x2="{cx}" y2="{cy-11}" />
      <line x1="{cx-14}" y1="{cy-8}" x2="{cx}" y2="{cy+11}" />
      <line x1="{cx-14}" y1="{cy+8}" x2="{cx}" y2="{cy-11}" />
      <line x1="{cx-14}" y1="{cy+8}" x2="{cx}" y2="{cy+11}" />
      <line x1="{cx}" y1="{cy-11}" x2="{cx+14}" y2="{cy}" />
      <line x1="{cx}" y1="{cy}" x2="{cx+14}" y2="{cy}" />
      <line x1="{cx}" y1="{cy+11}" x2="{cx+14}" y2="{cy}" />
      <circle cx="{cx-14}" cy="{cy-8}" r="3.5" />
      <circle cx="{cx-14}" cy="{cy+8}" r="3.5" />
      <circle cx="{cx}" cy="{cy-11}" r="3.5" />
      <circle cx="{cx}" cy="{cy}" r="3.5" />
      <circle cx="{cx}" cy="{cy+11}" r="3.5" />
      <circle cx="{cx+14}" cy="{cy}" r="4.2" fill="#ffffff" />
    </g>"""


def ico_validation_chart(cx, cy):
    return f"""
    <g stroke="#ffffff" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round">
      <polyline points="{cx-15},{cy+11} {cx-15},{cy-12}" />
      <polyline points="{cx-15},{cy+11} {cx+16},{cy+11}" />
      <rect x="{cx-10}" y="{cy+2}" width="5" height="9" fill="rgba(255,255,255,0.28)" />
      <rect x="{cx-2}" y="{cy-5}" width="5" height="16" fill="rgba(255,255,255,0.28)" />
      <rect x="{cx+6}" y="{cy-11}" width="5" height="22" fill="rgba(255,255,255,0.5)" />
    </g>"""


def ico_ensemble_merge(cx, cy):
    return f"""
    <g stroke="#ffffff" stroke-width="1.8" fill="rgba(255,255,255,0.2)" stroke-linecap="round">
      <rect x="{cx-17}" y="{cy-13}" width="9" height="8" rx="1.5" />
      <rect x="{cx-4.5}" y="{cy-13}" width="9" height="8" rx="1.5" />
      <rect x="{cx+8}" y="{cy-13}" width="9" height="8" rx="1.5" />
      <path d="M {cx-12.5} {cy-5} L {cx-12.5} {cy+2} L {cx+12.5} {cy+2} L {cx+12.5} {cy-5} M {cx} {cy-5} L {cx} {cy+12}" fill="none" />
      <circle cx="{cx}" cy="{cy+12}" r="4" fill="#ffffff" />
    </g>"""


def ico_stance_badge(cx, cy):
    return f"""
    <g>
      <circle cx="{cx-13}" cy="{cy}" r="5.5" fill="#4ade80" stroke="#ffffff" stroke-width="1.3" />
      <circle cx="{cx}" cy="{cy}" r="5.5" fill="#f87171" stroke="#ffffff" stroke-width="1.3" />
      <circle cx="{cx+13}" cy="{cy}" r="5.5" fill="#cbd5e1" stroke="#ffffff" stroke-width="1.3" />
      <path d="M {cx-15.5} {cy} L {cx-13.5} {cy+2} L {cx-10} {cy-2}" fill="none" stroke="#064e3b" stroke-width="1.4" />
      <path d="M {cx-2.2} {cy-2.2} L {cx+2.2} {cy+2.2} M {cx+2.2} {cy-2.2} L {cx-2.2} {cy+2.2}" fill="none" stroke="#7f1d1d" stroke-width="1.4" />
    </g>"""


def ico_cross_attention(cx, cy):
    return f"""
    <g stroke="#ffffff" stroke-width="1.6" fill="rgba(255,255,255,0.2)">
      <rect x="{cx-16}" y="{cy-12}" width="11" height="24" rx="2" />
      <rect x="{cx+5}" y="{cy-12}" width="11" height="24" rx="2" />
      <line x1="{cx-5}" y1="{cy-7}" x2="{cx+5}" y2="{cy+7}" />
      <line x1="{cx-5}" y1="{cy}" x2="{cx+5}" y2="{cy}" />
      <line x1="{cx-5}" y1="{cy+7}" x2="{cx+5}" y2="{cy-7}" />
    </g>"""


def icon_card_script(x, y, w, h, label, glyph, color_bg, color_fg, border_col):
    """Crisp visual script card with glyph icon and label."""
    cx = x + w / 2
    return f"""
  <g>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color_bg}" stroke="{border_col}" stroke-width="1.4" />
    <text x="{cx}" y="{y+29}" text-anchor="middle" fill="{color_fg}" font-family="'Nirmala UI', 'Segoe UI', sans-serif" font-size="22" font-weight="bold">{glyph}</text>
    <text x="{cx}" y="{y+48}" text-anchor="middle" fill="#1e293b" font-family="'Times New Roman', Georgia, serif" font-size="12" font-weight="bold">{label}</text>
  </g>"""


def icon_card_tokens(x, y, w, h, title):
    """Visual token blocks icon card."""
    cx = x + w / 2
    return f"""
  <g>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="#ffffff" stroke="#64748b" stroke-width="1.3" />
    <rect x="{x+10}" y="{y+10}" width="32" height="18" rx="3" fill="#e0e7ff" stroke="#4f46e5" stroke-width="1" />
    <text x="{x+26}" y="{y+23}" text-anchor="middle" fill="#312e81" font-family="monospace" font-size="9.5" font-weight="bold">[CLS]</text>
    <rect x="{x+46}" y="{y+10}" width="24" height="18" rx="3" fill="#f1f5f9" stroke="#64748b" stroke-width="1" />
    <text x="{x+58}" y="{y+23}" text-anchor="middle" fill="#0f172a" font-family="'Times New Roman', serif" font-size="10.5" font-weight="bold" font-style="italic">x₁</text>
    <rect x="{x+74}" y="{y+10}" width="24" height="18" rx="3" fill="#f1f5f9" stroke="#64748b" stroke-width="1" />
    <text x="{x+86}" y="{y+23}" text-anchor="middle" fill="#0f172a" font-family="'Times New Roman', serif" font-size="10.5" font-weight="bold" font-style="italic">x₂</text>
    <rect x="{x+102}" y="{y+10}" width="26" height="18" rx="3" fill="#f1f5f9" stroke="#64748b" stroke-width="1" />
    <text x="{x+115}" y="{y+23}" text-anchor="middle" fill="#0f172a" font-family="'Times New Roman', serif" font-size="10.5" font-weight="bold">...</text>
    <text x="{cx}" y="{y+44}" text-anchor="middle" fill="#0f172a" font-family="'Times New Roman', Georgia, serif" font-size="12" font-weight="bold">{title}</text>
  </g>"""


def icon_card_claim(x, y, w, h, title):
    """Visual claim target icon card."""
    cx = x + w / 2
    return f"""
  <g>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.3" />
    <circle cx="{x+32}" cy="{y+20}" r="11" fill="none" stroke="#15803d" stroke-width="1.6" />
    <circle cx="{x+32}" cy="{y+20}" r="6" fill="none" stroke="#15803d" stroke-width="1.5" />
    <circle cx="{x+32}" cy="{y+20}" r="2.2" fill="#dc2626" />
    <rect x="{x+50}" y="{y+11}" width="76" height="18" rx="3" fill="#dcfce7" stroke="#16a34a" stroke-width="1" />
    <text x="{x+88}" y="{y+23.5}" text-anchor="middle" fill="#064e3b" font-family="'Nirmala UI', sans-serif" font-size="10" font-weight="bold">hi / bn Claim</text>
    <text x="{cx}" y="{y+45}" text-anchor="middle" fill="#064e3b" font-family="'Times New Roman', Georgia, serif" font-size="12" font-weight="bold">{title}</text>
  </g>"""


def icon_attention_grid(x, y):
    """Clean 3x3 cross-attention matrix icon visual."""
    cell = 21
    shades = [
        ["#1e293b", "#64748b", "#cbd5e1"],
        ["#475569", "#0f172a", "#94a3b8"],
        ["#cbd5e1", "#334155", "#0f172a"],
    ]
    rects = []
    for r in range(3):
        for c in range(3):
            rects.append(
                f'<rect x="{x + c*(cell+2)}" y="{y + r*(cell+2)}" width="{cell}" height="{cell}" fill="{shades[r][c]}" rx="1.5" />'
            )
    cx = x + (3 * cell + 4) / 2
    return f"""
  <g>
    <rect x="{x-6}" y="{y-6}" width="{3*cell+16}" height="{3*cell+16}" fill="#f8fafc" stroke="#475569" stroke-width="1.2" rx="3" />
    {''.join(rects)}
    <text x="{cx}" y="{y + 3*cell + 22}" text-anchor="middle" fill="#0f172a" font-family="'Times New Roman', Georgia, serif" font-size="12" font-weight="bold">Attention Maps</text>
  </g>"""


def build_svg() -> str:
    W, H = 1280, 560

    parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="background-color: #ffffff;">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#334155" />
    </marker>
  </defs>
  <rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff" />
''']

    # TOP ROW: DATA EXTRACTION -> INDIC CORPORA -> NORMALIZATION -> PAIR FUSION
    parts.append('<rect x="195" y="18" width="1062" height="236" fill="none" stroke="#334155" stroke-width="2" stroke-dasharray="9 6" />')

    # Block 1: Data Extraction (Purple 3D + DB Icon)
    parts.append(block3d_icon(
        22, 82, 134, 108,
        front="#6f4e8b", top="#8d6ca8", side="#503568", stroke="#3d2750",
        title_lines=["Data", "Extraction"],
        icon_svg=ico_database(22 + 67, 82 + 34),
        title_size=15
    ))

    # Split arrow -> Hindi & Bengali script visual cards
    parts.append('<path d="M 167 136 L 210 136 M 210 82 L 210 194" fill="none" stroke="#334155" stroke-width="2.6" />')
    parts.append('<path d="M 210 82 L 234 82" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')
    parts.append('<path d="M 210 194 L 234 194" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')

    parts.append('<text x="292" y="42" text-anchor="middle" fill="#0f172a" font-family="\'Times New Roman\', Georgia, serif" font-size="13.5" font-weight="bold">Indic Corpora</text>')

    parts.append(icon_card_script(238, 52, 108, 60, label="Hindi (hi)", glyph="अ", color_bg="#faf5ff", color_fg="#581c87", border_col="#7e22ce"))
    parts.append(icon_card_script(238, 162, 108, 60, label="Bengali (bn)", glyph="অ", color_bg="#faf5ff", color_fg="#581c87", border_col="#7e22ce"))

    # Merge into Text Normalization (Purple 3D + Funnel Icon)
    parts.append('<path d="M 346 82 L 372 82 L 372 194 L 346 194 M 372 136 L 404 136" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')

    parts.append(block3d_icon(
        408, 82, 140, 108,
        front="#6f4e8b", top="#8d6ca8", side="#503568", stroke="#3d2750",
        title_lines=["Text", "Normalization"],
        icon_svg=ico_funnel(408 + 70, 82 + 34),
        title_size=15
    ))

    # 3-way split arrow -> Token Card, Script Router Block, Claim Card
    parts.append('<path d="M 559 136 L 588 136 M 588 68 L 588 206" fill="none" stroke="#334155" stroke-width="2.6" />')
    parts.append('<path d="M 588 68 L 616 68" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')
    parts.append('<path d="M 588 136 L 616 136" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')
    parts.append('<path d="M 588 206 L 616 206" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')

    parts.append(icon_card_tokens(620, 42, 138, 52, title="Comment Tokens"))

    parts.append(block3d_icon(
        634, 114, 110, 44,
        front="#6f4e8b", top="#8d6ca8", side="#503568", stroke="#3d2750",
        title_lines=["Script Router"],
        icon_svg="", dx=8, dy=-7, title_size=13.5
    ))

    parts.append(icon_card_claim(620, 178, 138, 54, title="Localized Claim"))

    # Merge into Cross-Attention Fusion
    parts.append('<path d="M 758 68 L 792 68 L 792 206 L 758 206 M 752 136 L 826 136" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')

    parts.append(block3d_icon(
        830, 82, 152, 108,
        front="#4a5588", top="#6774ab", side="#333c66", stroke="#23294a",
        title_lines=["Cross-Attention", "Pairing"],
        icon_svg=ico_cross_attention(830 + 76, 82 + 34),
        title_size=14.5
    ))

    parts.append('<path d="M 993 136 L 1030 136" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')

    parts.append(icon_attention_grid(1042, 74))

    parts.append('<path d="M 1118 116 L 1152 116" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')

    parts.append(block3d_icon(
        1156, 82, 82, 108,
        front="#4a5588", top="#6774ab", side="#333c66", stroke="#23294a",
        title_lines=["Class", "Weights"],
        icon_svg=ico_validation_chart(1156 + 41, 82 + 34),
        title_size=14
    ))

    # S-BEND ORTHOGONAL RETURN CONNECTOR
    parts.append(
        '<path d="M 1249 136 L 1272 136 L 1272 280 L 30 280 L 30 426 L 62 426" '
        'fill="none" stroke="#334155" stroke-width="2.8" marker-end="url(#arr)" />'
    )

    # BOTTOM ROW: STAGE 2 (TRAINING CONFIGURATION -> MODEL TRAINING -> THRESHOLD CALIBRATION)
    parts.append('<rect x="48" y="302" width="582" height="236" fill="none" stroke="#334155" stroke-width="2" stroke-dasharray="9 6" />')
    parts.append('<rect x="60" y="328" width="558" height="196" fill="none" stroke="#64748b" stroke-width="1.5" stroke-dasharray="6 5" />')

    parts.append(block3d_icon(
        72, 366, 146, 122,
        front="#b34d2e", top="#cf6c4c", side="#82341b", stroke="#5e220f",
        title_lines=["Training", "Configuration"],
        icon_svg=ico_gears(72 + 73, 366 + 38),
        title_size=14.5
    ))

    parts.append('<path d="M 229 427 L 256 427" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')

    parts.append(block3d_icon(
        260, 366, 146, 122,
        front="#b34d2e", top="#cf6c4c", side="#82341b", stroke="#5e220f",
        title_lines=["Model", "Fine-Tuning"],
        icon_svg=ico_neural_layers(260 + 73, 366 + 38),
        title_size=14.5
    ))

    parts.append('<path d="M 417 427 L 444 427" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')

    parts.append(block3d_icon(
        448, 366, 146, 122,
        front="#b34d2e", top="#cf6c4c", side="#82341b", stroke="#5e220f",
        title_lines=["Threshold", "Calibration"],
        icon_svg=ico_validation_chart(448 + 73, 366 + 38),
        title_size=14.5
    ))

    # BOTTOM ROW: STAGE 3 (MODEL STORAGE -> SOFT VOTING -> FINAL STANCE OUTPUT)
    parts.append('<rect x="650" y="302" width="607" height="236" fill="none" stroke="#334155" stroke-width="2" stroke-dasharray="9 6" />')

    parts.append('<path d="M 605 427 L 664 427" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')

    parts.append(block3d_icon(
        668, 366, 152, 122,
        front="#548454", top="#70a370", side="#395e39", stroke="#274227",
        title_lines=["Model", "Storage"],
        icon_svg=ico_database(668 + 76, 366 + 38),
        title_size=15
    ))

    parts.append('<path d="M 831 427 L 860 427" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')

    parts.append(block3d_icon(
        864, 366, 162, 122,
        front="#2c638c", top="#4782ad", side="#1b4361", stroke="#122d42",
        title_lines=["Soft-Voting", "Ensemble"],
        icon_svg=ico_ensemble_merge(864 + 81, 366 + 38),
        title_size=15
    ))

    parts.append('<path d="M 1037 427 L 1066 427" fill="none" stroke="#334155" stroke-width="2.6" marker-end="url(#arr)" />')

    parts.append(block3d_icon(
        1070, 366, 162, 122,
        front="#0c5c4a", top="#187a64", side="#063e32", stroke="#042921",
        title_lines=["Stance", "Classification"],
        icon_svg=ico_stance_badge(1070 + 81, 366 + 38),
        title_size=15
    ))

    parts.append("</svg>\n")
    return "\n".join(parts)


def main():
    svg_content = build_svg()
    with open(SVG_PATH, "w", encoding="utf-8") as f:
        f.write(svg_content)
    print(f"Saved SVG: {SVG_PATH}")

    html_content = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {{
    margin: 0;
    padding: 0;
    background: #ffffff;
    width: 1280px;
    height: 560px;
    overflow: hidden;
  }}
  svg {{
    display: block;
    width: 1280px;
    height: 560px;
  }}
</style>
</head>
<body>{svg_content}</body>
</html>"""

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html_content)
        tmp_html = tf.name

    try:
        if os.path.exists(PNG_PATH):
            os.remove(PNG_PATH)
        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--force-device-scale-factor=2",
            "--window-size=1280,560",
            f"--screenshot={PNG_PATH}",
            tmp_html,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Chrome screenshot failed: {res.stderr}")
        print(f"Rendered high-DPI PNG: {PNG_PATH} ({os.path.getsize(PNG_PATH)/1024:.1f} KB)")
    finally:
        if os.path.exists(tmp_html):
            os.remove(tmp_html)


if __name__ == "__main__":
    main()
