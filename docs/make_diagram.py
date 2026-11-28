"""Generate high-resolution PNG diagram of the proposed model architecture with Windows native fonts."""

import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Use Segoe UI / Nirmala UI on Windows for full Indic & Unicode glyph support
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Nirmala UI', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(13.5, 9.5), dpi=250)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Title Card
ax.add_patch(patches.FancyBboxPatch((3, 89.5), 94, 8.5, boxstyle='round,pad=1', facecolor='#064e3b', edgecolor='none'))
ax.text(50, 94.8, 'Proposed Model Architecture: Indic Stance Detection via Localized Sequence-Pair Cross-Attention', ha='center', va='center', color='white', fontsize=13, fontweight='bold')
ax.text(50, 91.5, 'Target Claim: "Climate change and global warming is a serious concern." | Evaluated on Hindi (hi) & Bengali (bn)', ha='center', va='center', color='#a7f3d0', fontsize=10)

# Stage 1: Input
ax.add_patch(patches.FancyBboxPatch((3, 75.5), 27, 10.5, boxstyle='round,pad=0.8', facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=1.5))
ax.text(16.5, 83.5, '1. Raw Social Comment (x)', ha='center', va='center', color='#0f172a', fontsize=9.5, fontweight='bold')
ax.text(16.5, 79.2, 'Hindi: "ग्लोबल वार्मिंग गंभीर संकट है"\nBengali: "জলবায়ু পরিবর্তন একটি সংকট"', ha='center', va='center', color='#334155', fontsize=8.5)

# Stage 2: Preprocessing
ax.add_patch(patches.FancyBboxPatch((36.5, 75.5), 27, 10.5, boxstyle='round,pad=0.8', facecolor='#eff6ff', edgecolor='#93c5fd', linewidth=1.5))
ax.text(50, 83.5, '2. Preprocessing & Script Router', ha='center', va='center', color='#1e3a8a', fontsize=9.5, fontweight='bold')
ax.text(50, 79.2, '• Unicode NFKC Normalization\n• Zero-width, URL/User & Tag Masking\n• Script Classifier: Devanagari / Bangla', ha='center', va='center', color='#1e40af', fontsize=8)

# Stage 3: Localized Claim
ax.add_patch(patches.FancyBboxPatch((70, 75.5), 27, 10.5, boxstyle='round,pad=0.8', facecolor='#f0fdf4', edgecolor='#86efac', linewidth=1.5))
ax.text(83.5, 83.5, '3. Claim Localization Engine', ha='center', va='center', color='#065f46', fontsize=9.5, fontweight='bold')
ax.text(83.5, 79.2, 'Hindi Claim: "जलवायु परिवर्तन और..."\nBengali Claim: "জলবায়ু পরিবর্তন এবং..."', ha='center', va='center', color='#047857', fontsize=8)

# Horizontal Arrows Stage 1->2->3
ax.annotate('', xy=(36.5, 80.5), xytext=(30, 80.5), arrowprops=dict(facecolor='#0f766e', edgecolor='none', width=1.5, headwidth=6))
ax.annotate('', xy=(70, 80.5), xytext=(63.5, 80.5), arrowprops=dict(facecolor='#0f766e', edgecolor='none', width=1.5, headwidth=6))

# Sequence Pair Box
ax.add_patch(patches.FancyBboxPatch((14, 61), 72, 7.5, boxstyle='round,pad=0.8', facecolor='#0f172a', edgecolor='none'))
ax.text(50, 66.0, 'Sequence-Pair Cross-Attention: [CLS] <Cleaned Comment> [SEP] <Localized Target Claim> [SEP]', ha='center', va='center', color='#38bdf8', fontsize=9.5, fontweight='bold', fontfamily='monospace')
ax.text(50, 63.0, 'Tokens attend bidirectionally across both sequences in full 12-layer multi-head attention', ha='center', va='center', color='#94a3b8', fontsize=8.5)

# Arrow from Claim down to Sequence Pair
ax.annotate('', xy=(50, 68.5), xytext=(83.5, 75.5), arrowprops=dict(arrowstyle='->', color='#0f766e', lw=2))

# Model 1: IndicBERTv2
ax.add_patch(patches.FancyBboxPatch((3, 37.5), 29, 18.5, boxstyle='round,pad=0.8', facecolor='#fef3c7', edgecolor='#f59e0b', linewidth=1.5))
ax.text(17.5, 53.5, '[1] IndicBERTv2 (ai4bharat)', ha='center', va='center', color='#92400e', fontsize=10, fontweight='bold')
ax.text(5, 45.5, '• 12 Layers | 768 Dim | 12 Heads\n• Pretrained on 22 Indic Languages\n• Native Indic Subword Tokenizer\n• Smoothed Class Weights (power=0.75)\n• Single Model F1: 0.7172 (Acc: 74.3%)', ha='left', va='center', color='#78350f', fontsize=8)

# Model 2: XLM-RoBERTa
ax.add_patch(patches.FancyBboxPatch((35.5, 37.5), 29, 18.5, boxstyle='round,pad=0.8', facecolor='#e0e7ff', edgecolor='#6366f1', linewidth=1.5))
ax.text(50, 53.5, '[2] XLM-RoBERTa (Meta)', ha='center', va='center', color='#3730a3', fontsize=10, fontweight='bold')
ax.text(37.5, 45.5, '• 12 Layers | 768 Dim | 12 Heads\n• 250k SentencePiece Vocabulary\n• 2.5 TB Pretraining (Common Crawl)\n• Native Multi-byte UTF-8 Handling\n• Single Model F1: 0.6714 (Acc: 70.1%)', ha='left', va='center', color='#312e81', fontsize=8)

# Model 3: MuRIL v2
ax.add_patch(patches.FancyBboxPatch((68, 37.5), 29, 18.5, boxstyle='round,pad=0.8', facecolor='#fae8ff', edgecolor='#c084fc', linewidth=1.5))
ax.text(82.5, 53.5, '[3] MuRIL v2 (Google)', ha='center', va='center', color='#6b21a8', fontsize=10, fontweight='bold')
ax.text(70, 45.5, '• 12 Layers | 768 Dim | 12 Heads\n• Pretrained on Script & Transliteration\n• Robust to Hinglish/Banglish Mixing\n• Cosine LR Schedule (lr=2e-5)\n• Single Model F1: 0.6657 (Acc: 68.3%)', ha='left', va='center', color='#581c87', fontsize=8)

# Arrows from Sequence Pair to Models
ax.annotate('', xy=(17.5, 56), xytext=(35, 61), arrowprops=dict(arrowstyle='->', color='#0f766e', lw=2))
ax.annotate('', xy=(50, 56), xytext=(50, 61), arrowprops=dict(arrowstyle='->', color='#0f766e', lw=2))
ax.annotate('', xy=(82.5, 56), xytext=(65, 61), arrowprops=dict(arrowstyle='->', color='#0f766e', lw=2))

# Soft-Voting Ensemble Engine
ax.add_patch(patches.FancyBboxPatch((18, 18.5), 64, 13.5, boxstyle='round,pad=0.8', facecolor='#ecfdf5', edgecolor='#10b981', linewidth=2))
ax.text(50, 28.5, '4. Calibrated Soft-Voting Probability Ensemble', ha='center', va='center', color='#064e3b', fontsize=11.5, fontweight='bold')
ax.text(50, 24.8, 'P_ensemble(y) = 1/3 * [ P_IndicBERT(y) + P_XLMR(y) + P_MuRIL(y) ]', ha='center', va='center', color='#047857', fontsize=9.5, fontweight='bold')
ax.text(50, 21.5, 'Validation-Tuned Class Multipliers (Favour 1.15, Against 1.30, None 1.0)', ha='center', va='center', color='#065f46', fontsize=8.5)

# Arrows from Models to Ensemble
ax.annotate('', xy=(32, 32), xytext=(17.5, 37.5), arrowprops=dict(arrowstyle='->', color='#0f766e', lw=2))
ax.annotate('', xy=(50, 32), xytext=(50, 37.5), arrowprops=dict(arrowstyle='->', color='#0f766e', lw=2))
ax.annotate('', xy=(68, 32), xytext=(82.5, 37.5), arrowprops=dict(arrowstyle='->', color='#0f766e', lw=2))

# Final Output Decision
ax.add_patch(patches.FancyBboxPatch((24, 3.5), 52, 10, boxstyle='round,pad=0.8', facecolor='#065f46', edgecolor='none'))
ax.text(50, 10.5, '5. Final Stance Output: y* = argmax P_ensemble(y)', ha='center', va='center', color='white', fontsize=11, fontweight='bold')
ax.text(50, 6.8, 'FAVOUR (F1: 0.758)   |   AGAINST (F1: 0.652)   |   NONE (F1: 0.765)', ha='center', va='center', color='#a7f3d0', fontsize=9.5, fontweight='bold')

# Arrow from Ensemble to Final
ax.annotate('', xy=(50, 13.5), xytext=(50, 18.5), arrowprops=dict(arrowstyle='->', color='#0f766e', lw=2.5))

# Score Badge
ax.add_patch(patches.FancyBboxPatch((78, 3.5), 19, 10, boxstyle='round,pad=0.6', facecolor='#ffffff', edgecolor='#059669', linewidth=2))
ax.text(87.5, 10.5, 'Peak Performance', ha='center', va='center', color='#047857', fontsize=9, fontweight='bold')
ax.text(87.5, 6.8, '0.7251 Macro-F1\n74.53% Accuracy', ha='center', va='center', color='#064e3b', fontsize=8.5, fontweight='bold')

plt.tight_layout()
plt.savefig('c:/nlp1/docs/model_architecture.png', bbox_inches='tight')
print('Model architecture PNG generated cleanly at c:/nlp1/docs/model_architecture.png')
