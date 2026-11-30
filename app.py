"""Interactive Gradio Demo & Results Explorer for CSET 346 Indic Stance Detection."""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
import torch

from src.evaluate import LABEL_ORDER
from src.preprocess import PreprocessConfig, detect_script, normalize_text
from src.train_transformer import CLAIM_TEXT, ID2LABEL, get_claim_for_lang


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"

SCRIPT_NAMES = {
    "hi": "Hindi (हिंदी - Devanagari)",
    "hi-mixed": "Hindi + English (Code-Mixed)",
    "hi-latn": "Hinglish (Romanized Hindi)",
    "bn": "Bengali (বাংলা - Bangla Script)",
    "bn-mixed": "Bengali + English (Code-Mixed)",
    "bn-latn": "Banglish (Romanized Bengali)",
    "en": "English",
    "mixed": "Mixed Indic Scripts",
}

TRANSFORMER_SPECS = [
    ("IndicBERTv2 (0.7172 F1 / 74.3% Acc)", "indicbert_v2"),
    ("MuRIL v2 (0.6657 F1 / 68.3% Acc)", "muril_v2"),
    ("MuRIL v1 (0.6500 F1 / 68.6% Acc)", "muril"),
    ("XLM-RoBERTa (0.6714 F1 / 70.1% Acc)", "xlmr"),
    ("mBERT (0.6057 F1 / 66.5% Acc)", "mbert"),
]

_CACHE: dict[str, object] = {}

CUSTOM_CSS = """
/* Global Container Styling */
.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}

/* Hero Card */
.hero-card {
    background: linear-gradient(135deg, #064e3b 0%, #065f46 50%, #0f766e 100%);
    border-radius: 18px;
    padding: 28px 32px;
    color: #ffffff;
    box-shadow: 0 10px 25px -5px rgba(6, 78, 59, 0.25), 0 8px 10px -6px rgba(6, 78, 59, 0.2);
    margin-bottom: 22px;
    border: 1px solid rgba(255, 255, 255, 0.15);
}

.hero-title {
    font-size: 26px;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 12px;
}

.hero-subtitle {
    font-size: 14.5px;
    opacity: 0.94;
    line-height: 1.55;
    margin-bottom: 16px;
    max-width: 900px;
}

.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.badge-pill {
    background: rgba(255, 255, 255, 0.18);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 9999px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 600;
    color: #ffffff;
}

/* Stance Result Card */
.result-box {
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid #cbd5e1;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.08);
    background: #ffffff !important;
    color: #0f172a !important;
    margin-bottom: 14px;
}

.result-header-favour {
    background: linear-gradient(135deg, #059669 0%, #10b981 100%);
    color: #ffffff !important;
    padding: 16px 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.result-header-favour * {
    color: #ffffff !important;
}

.result-header-against {
    background: linear-gradient(135deg, #dc2626 0%, #ef4444 100%);
    color: #ffffff !important;
    padding: 16px 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.result-header-against * {
    color: #ffffff !important;
}

.result-header-none {
    background: linear-gradient(135deg, #475569 0%, #64748b 100%);
    color: #ffffff !important;
    padding: 16px 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.result-header-none * {
    color: #ffffff !important;
}

.result-body {
    padding: 20px 22px;
    background: #ffffff !important;
    color: #0f172a !important;
}

.meta-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #f1f5f9 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 13px;
    font-weight: 500;
    color: #0f172a !important;
    margin-right: 8px;
    margin-bottom: 8px;
}

.meta-chip strong, .meta-chip code, .meta-chip span {
    color: #0f172a !important;
    font-weight: 600;
}

.claim-quote {
    background: #ecfdf5 !important;
    border-left: 4px solid #059669 !important;
    padding: 12px 16px;
    border-radius: 0 8px 8px 0;
    margin-top: 10px;
    margin-bottom: 8px;
}

.claim-quote-against {
    background: #fef2f2 !important;
    border-left: 4px solid #dc2626 !important;
    padding: 12px 16px;
    border-radius: 0 8px 8px 0;
    margin-top: 10px;
    margin-bottom: 8px;
}

.claim-quote-none {
    background: #f8fafc !important;
    border-left: 4px solid #64748b !important;
    padding: 12px 16px;
    border-radius: 0 8px 8px 0;
    margin-top: 10px;
    margin-bottom: 8px;
}

.input-code-display {
    background: #f8fafc !important;
    color: #0f172a !important;
    border: 1px solid #cbd5e1 !important;
    padding: 10px 14px !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    line-height: 1.6 !important;
    display: block !important;
    margin-top: 6px !important;
    word-break: break-word !important;
    white-space: pre-wrap !important;
}

.result-placeholder {
    padding: 36px 24px;
    text-align: center;
    border: 2px dashed #cbd5e1;
    border-radius: 16px;
    background: #f8fafc;
    color: #64748b;
    margin-bottom: 14px;
}
"""


def find_transformer_checkpoint(out_dir: Path = OUT_DIR) -> tuple[str, Path] | None:
    """Return the highest-priority fine-tuned Transformer checkpoint directory if present."""
    for label, tag in TRANSFORMER_SPECS:
        path = out_dir / tag / "best_checkpoint"
        if path.exists() and (path / "config.json").exists():
            return label, path
    return None


def get_available_models(out_dir: Path = OUT_DIR, model_dir: Path = MODEL_DIR) -> dict[str, tuple[str, str | Path]]:
    """Discover all runnable models (fine-tuned Transformers + local baselines)."""
    available: dict[str, tuple[str, str | Path]] = {}

    # Dual-Transformer Ensemble (IndicBERTv2 + XLM-RoBERTa)
    dual_ckpts = [
        ckpt for tag, ckpt in [
            ("indicbert_v2", out_dir / "indicbert_v2" / "best_checkpoint"),
            ("xlmr", out_dir / "xlmr" / "best_checkpoint"),
        ]
        if ckpt.exists() and (ckpt / "config.json").exists()
    ]
    if len(dual_ckpts) == 2:
        available["Dual-Transformer Ensemble (IndicBERTv2 + XLM-R)"] = (
            "transformer_ensemble",
            dual_ckpts,
        )

    for label, tag in TRANSFORMER_SPECS:
        ckpt = out_dir / tag / "best_checkpoint"
        if ckpt.exists() and (ckpt / "config.json").exists():
            available[label] = ("transformer", ckpt)

    has_lr = (model_dir / "tfidf_logreg.joblib").exists()
    has_emb = (model_dir / "multilingual_minilm_logreg.joblib").exists()
    if has_lr and has_emb:
        available["Indic Hybrid (60% MiniLM + 40% TF-IDF)"] = ("hybrid_baseline", model_dir)
    if has_emb:
        available["Multilingual MiniLM + LogReg (0.5633 F1)"] = ("minilm", model_dir / "multilingual_minilm_logreg.joblib")
    if (model_dir / "ensemble_tfidf.joblib").exists():
        available["TF-IDF Soft-Voting Ensemble (0.5654 F1)"] = ("sklearn", model_dir / "ensemble_tfidf.joblib")
    if has_lr:
        available["TF-IDF Logistic Regression (0.5692 F1)"] = ("sklearn", model_dir / "tfidf_logreg.joblib")
    if (model_dir / "tfidf_linearsvc.joblib").exists():
        available["TF-IDF LinearSVC (0.5602 F1)"] = ("sklearn", model_dir / "tfidf_linearsvc.joblib")
    return available


def _load_transformer(ckpt_path: Path) -> tuple[object, object, str]:
    """Lazily load and cache a fine-tuned Transformer tokenizer and model."""
    key = f"tr::{ckpt_path}"
    if key not in _CACHE:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(ckpt_path)
        mod = AutoModelForSequenceClassification.from_pretrained(ckpt_path).to(device).eval()
        _CACHE[key] = (tok, mod, device)
    return _CACHE[key]  # type: ignore[return-value]


def _predict_transformer_probs(ckpt_path: Path, cleaned: str, raw_script: str) -> np.ndarray:
    """Run a single fine-tuned Transformer and return probabilities aligned to `LABEL_ORDER`."""
    tok, mod, device = _load_transformer(ckpt_path)
    claim = get_claim_for_lang(raw_script, localized=True)
    enc = tok([cleaned], [claim], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
    with torch.no_grad():
        raw_probs = torch.softmax(mod(**enc).logits, dim=-1).cpu().numpy()[0]
    raw_id2lbl = getattr(mod.config, "id2label", ID2LABEL)
    id2lbl = {int(k): str(v) for k, v in raw_id2lbl.items()}
    lbl_to_prob = {id2lbl[i]: float(raw_probs[i]) for i in range(len(raw_probs))}
    return np.array([lbl_to_prob.get(lbl, 0.0) for lbl in LABEL_ORDER], dtype=np.float64)


def _load_joblib(path: Path) -> object:
    key = f"joblib::{path}"
    if key not in _CACHE:
        _CACHE[key] = joblib.load(path)
    return _CACHE[key]


def _load_minilm_encoder() -> object:
    if "minilm_encoder" not in _CACHE:
        from sentence_transformers import SentenceTransformer

        _CACHE["minilm_encoder"] = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return _CACHE["minilm_encoder"]


def _aligned_sklearn_probs(clf: object, x_input: list[str] | np.ndarray) -> np.ndarray:
    """Return class probabilities ordered consistently by `LABEL_ORDER`."""
    if hasattr(clf, "predict_proba"):
        raw = clf.predict_proba(x_input)[0]
    else:
        raw = softmax(np.asarray(clf.decision_function(x_input), dtype=np.float64)[0])
    classes = list(clf.classes_)
    return np.array([float(raw[classes.index(lbl)]) for lbl in LABEL_ORDER], dtype=np.float64)


def render_result_card(
    pred_label: str,
    confidence: float,
    chosen_model: str,
    raw_script: str,
    script_label: str,
    localized_claim: str,
    cleaned_text: str,
) -> str:
    """Render a modern HTML card component for the predicted stance."""
    if pred_label == "Favour":
        header_cls = "result-header-favour"
        quote_cls = "claim-quote"
        icon = "🟢"
        desc = "Supports Climate Concern / Pro-Action Stance"
        action_note = "Comment explicitly validates or expresses concern regarding global warming and climate change."
    elif pred_label == "Against":
        header_cls = "result-header-against"
        quote_cls = "claim-quote-against"
        icon = "🔴"
        desc = "Skeptical / Dismisses Climate Change Concern"
        action_note = "Comment downplays, rejects, or ridicules the urgency of climate change or global warming."
    else:
        header_cls = "result-header-none"
        quote_cls = "claim-quote-none"
        icon = "⚖️"
        desc = "Neutral / Unrelated / General Observation"
        action_note = "Comment does not take an explicit evaluative stance toward the climate change claim."

    return f"""
    <div class="result-box">
        <div class="{header_cls}">
            <div style="display: flex; align-items: center; gap: 12px;">
                <span style="font-size: 26px;">{icon}</span>
                <div>
                    <div style="font-size: 20px; font-weight: 800; letter-spacing: -0.01em;">
                        {pred_label.upper()}
                    </div>
                    <div style="font-size: 12px; font-weight: 500; opacity: 0.92;">
                        {desc}
                    </div>
                </div>
            </div>
            <div style="background: rgba(255, 255, 255, 0.24); backdrop-filter: blur(6px); border: 1px solid rgba(255, 255, 255, 0.35); padding: 6px 16px; border-radius: 9999px; font-size: 16px; font-weight: 800;">
                {confidence:.1%} Confidence
            </div>
        </div>
        <div class="result-body">
            <div style="display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px;">
                <span class="meta-chip">🤖 <strong style="color: #0f172a;">Model:</strong> <span style="color: #0f172a;">{chosen_model}</span></span>
                <span class="meta-chip">📝 <strong style="color: #0f172a;">Script:</strong> <span style="color: #0f172a;">{script_label}</span></span>
                <span class="meta-chip">🏷️ <strong style="color: #0f172a;">Language Code:</strong> <span style="color: #0f172a; font-family: monospace;">{raw_script}</span></span>
            </div>
            <div style="font-size: 13.5px; color: #334155 !important; line-height: 1.5; margin-bottom: 12px;">
                {action_note}
            </div>
            <div class="{quote_cls}">
                <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #475569 !important; margin-bottom: 3px;">
                    🎯 Paired Sequence Claim for Cross-Attention:
                </div>
                <div style="font-size: 14px; font-weight: 700; color: #0f172a !important; line-height: 1.4;">
                    "{localized_claim}"
                </div>
            </div>
            <div style="margin-top: 14px;">
                <div style="font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #475569 !important; margin-bottom: 4px;">
                    📝 Normalized Input Comment:
                </div>
                <div class="input-code-display">
                    {cleaned_text}
                </div>
            </div>
        </div>
    </div>
    """


INITIAL_CARD_HTML = """
<div class="result-placeholder">
    <div style="font-size: 34px; margin-bottom: 8px;">🌍</div>
    <div style="font-size: 16px; font-weight: 700; color: #1e293b;">Ready for Stance Analysis</div>
    <div style="font-size: 13.5px; color: #64748b; margin-top: 4px; max-width: 480px; margin-left: auto; margin-right: auto;">
        Enter a YouTube or social media comment in Hindi, Bengali, Hinglish, or English, or click one of the quick presets below to inspect predictions and class probabilities.
    </div>
</div>
"""


def predict_stance(
    comment: str,
    transliterate_roman: bool = False,
    model_choice: str | None = None,
) -> tuple[str, str, dict[str, float]]:
    """Predict stance probabilities and script metadata using the selected model."""
    if not comment or not comment.strip():
        warning_card = """
        <div class="result-placeholder" style="border-color: #fca5a5; background: #fff5f5;">
            <div style="font-size: 30px; margin-bottom: 6px;">⚠️</div>
            <div style="font-size: 15px; font-weight: 700; color: #b91c1c;">Please enter a comment</div>
            <div style="font-size: 13px; color: #7f1d1d; margin-top: 2px;">Type or paste a comment to analyze stance.</div>
        </div>
        """
        return warning_card, "", {}

    available = get_available_models()
    if not available:
        error_card = """
        <div class="result-placeholder" style="border-color: #f87171; background: #fef2f2;">
            <div style="font-size: 30px; margin-bottom: 6px;">❌</div>
            <div style="font-size: 15px; font-weight: 700; color: #991b1b;">No Models Found</div>
            <div style="font-size: 13px; color: #b91c1c;">No trained checkpoints found in outputs/*/best_checkpoint/ or models/.</div>
        </div>
        """
        return error_card, "", {}

    chosen_name = model_choice if model_choice in available else next(iter(available))
    kind, target = available[chosen_name]

    raw_script = detect_script(comment)
    cfg = PreprocessConfig(transliterate_romanized=transliterate_roman)
    cleaned = normalize_text(comment, cfg)
    claim = get_claim_for_lang(raw_script, localized=True)

    if kind == "transformer":
        probs = _predict_transformer_probs(Path(target), cleaned, raw_script)  # type: ignore[arg-type]
    elif kind == "transformer_ensemble":
        probs = np.mean([_predict_transformer_probs(p, cleaned, raw_script) for p in target], axis=0)  # type: ignore[union-attr]
    elif kind == "hybrid_baseline":
        lr_clf = _load_joblib(Path(target) / "tfidf_logreg.joblib")
        emb_clf = _load_joblib(Path(target) / "multilingual_minilm_logreg.joblib")
        vec = _load_minilm_encoder().encode([cleaned], normalize_embeddings=True, show_progress_bar=False)
        probs = 0.60 * _aligned_sklearn_probs(emb_clf, vec) + 0.40 * _aligned_sklearn_probs(lr_clf, [cleaned])
    elif kind == "minilm":
        emb_clf = _load_joblib(Path(target))  # type: ignore[arg-type]
        vec = _load_minilm_encoder().encode([cleaned], normalize_embeddings=True, show_progress_bar=False)
        probs = _aligned_sklearn_probs(emb_clf, vec)
    else:
        clf = _load_joblib(Path(target))  # type: ignore[arg-type]
        probs = _aligned_sklearn_probs(clf, [cleaned])

    best_idx = int(np.argmax(probs))
    pred_label = LABEL_ORDER[best_idx]
    confidence = float(probs[best_idx])
    prob_dict = {lbl: round(float(probs[i]), 4) for i, lbl in enumerate(LABEL_ORDER)}

    script_label = SCRIPT_NAMES.get(raw_script, raw_script)
    card_html = render_result_card(
        pred_label=pred_label,
        confidence=confidence,
        chosen_model=chosen_name,
        raw_script=raw_script,
        script_label=script_label,
        localized_claim=claim,
        cleaned_text=cleaned,
    )
    meta = f"**Status:** Processed successfully  \n**Normalized Characters:** `{len(cleaned)}`  \n**Cross-Attention Claim:** `{claim}`"
    return card_html, meta, prob_dict


def build_benchmark_table() -> pd.DataFrame:
    """Load saved Colab + local test results into a clean comparison table."""
    rows: list[dict] = []
    ens_path = OUT_DIR / "transformer_ensemble_metrics.json"
    if ens_path.exists():
        m = json.loads(ens_path.read_text(encoding="utf-8"))
        byl = m.get("test_by_language", {})
        ens_models = "+".join(m.get("models", ["IndicBERTv2", "MuRIL v2"]))
        rows.append({
            "Rank": "🥇 #1",
            "Model": f"Transformer Ensemble ({ens_models})",
            "Test Macro-F1": f"{m['macro_f1']:.4f}",
            "Accuracy": f"{m['accuracy'] * 100:.2f}%",
            "Hindi F1": f"{byl.get('hi', {}).get('macro_f1', 0):.4f}",
            "Bengali F1": f"{byl.get('bn', {}).get('macro_f1', 0):.4f}",
            "_sort_f1": m["macro_f1"],
        })

    muril_tag = "muril_v2" if (OUT_DIR / "muril_v2" / "test_metrics.json").exists() else "muril"
    for tag, label in [
        ("indicbert_v2", "IndicBERTv2 (ai4bharat/IndicBERTv2-MLM-only)"),
        (muril_tag, "MuRIL v2 (google/muril-base-cased)"),
        ("xlmr", "XLM-RoBERTa (xlm-roberta-base)"),
        ("mbert", "mBERT (bert-base-multilingual-cased)"),
    ]:
        p = OUT_DIR / tag / "test_metrics.json"
        if p.exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            byl = m.get("test_by_language", {})
            rows.append({
                "Rank": "",
                "Model": label,
                "Test Macro-F1": f"{m['macro_f1']:.4f}",
                "Accuracy": f"{m['accuracy'] * 100:.2f}%",
                "Hindi F1": f"{byl.get('hi', {}).get('macro_f1', 0):.4f}",
                "Bengali F1": f"{byl.get('bn', {}).get('macro_f1', 0):.4f}",
                "_sort_f1": m["macro_f1"],
            })

    base_path = OUT_DIR / "indic_baselines" / "baseline_metrics.json"
    if base_path.exists():
        bm = json.loads(base_path.read_text(encoding="utf-8"))
        for k, v in bm.items():
            t = v["test"]
            byl = v.get("test_by_language", {})
            rows.append({
                "Rank": "Baseline",
                "Model": f"Baseline: {k}",
                "Test Macro-F1": f"{t['macro_f1']:.4f}",
                "Accuracy": f"{t['accuracy'] * 100:.2f}%",
                "Hindi F1": f"{byl.get('hi', {}).get('macro_f1', 0):.4f}",
                "Bengali F1": f"{byl.get('bn', {}).get('macro_f1', 0):.4f}",
                "_sort_f1": t["macro_f1"],
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("_sort_f1", ascending=False).reset_index(drop=True)
        # Assign ranks
        medals = ["🥇 #1", "🥈 #2", "🥉 #3", "#4", "#5", "#6", "#7", "#8", "#9"]
        for idx in range(len(df)):
            if idx < len(medals):
                df.at[idx, "Rank"] = medals[idx]
        df = df.drop(columns=["_sort_f1"])
    return df


THEME = gr.themes.Soft(
    primary_hue="emerald",
    secondary_hue="teal",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
)


def create_demo() -> gr.Blocks:
    """Build the Gradio web interface with dynamic model selection and modern styling."""
    model_choices = list(get_available_models().keys())
    default_model = model_choices[0] if model_choices else None

    examples = [
        ["जलवायु परिवर्तन और ग्लोबल वार्मिंग हमारी धरती के लिए बहुत गंभीर खतरा है 🌍", False],
        ["ग्लोबल वार्मिंग बस एक अफवाह है, मौसम तो हमेशा बदलता रहता है।", False],
        ["জলবায়ু পরিবর্তন আমাদের ভবিষ্যৎ প্রজন্মের জন্য এক ভয়াবহ সংকট।", False],
        ["গাছ কেটে ফেললে কোনো ক্ষতি হয় না, প্রকৃতি নিজেই সব ঠিক করে নেবে।", False],
        ["आज दिल्ली में हल्की बारिश हो रही है और मौसम काफी सुहावना है।", False],
        ["global warming bahut badi samasya hai aur humein carbon emission kam karna chahiye", True],
    ]

    with gr.Blocks(title="Indic Global Warming Stance Detection | CSET 346") as demo:
        # Hero Banner
        gr.HTML("""
        <div class="hero-card">
            <div class="hero-title">
                <span>🌍</span>
                <span>Indic Global Warming Stance Detection</span>
            </div>
            <div class="hero-subtitle">
                Automated 3-class stance classification (<strong>Favour</strong>, <strong>Against</strong>, <strong>None</strong>) on YouTube and social media comments in Hindi, Bengali, Hinglish/Banglish, and English using fine-tuned Indic transformers.
            </div>
            <div class="hero-badges">
                <span class="badge-pill">🎓 CSET 346: NLP</span>
                <span class="badge-pill">🏛️ Bennett University</span>
                <span class="badge-pill">🎯 Claim: "Climate change and global warming is a serious concern."</span>
                <span class="badge-pill">🇮🇳 Hindi (हिंदी)</span>
                <span class="badge-pill">🇧🇩 Bengali (বাংলা)</span>
                <span class="badge-pill">🔤 Hinglish / Banglish</span>
            </div>
        </div>
        """)

        with gr.Tabs():
            with gr.Tab("🔍 Live Stance Classifier"):
                with gr.Row():
                    with gr.Column(scale=5):
                        gr.Markdown("### 📝 Input Comment")
                        model_dd = gr.Dropdown(
                            choices=model_choices,
                            value=default_model,
                            label="Select Classification Model",
                            info="Switch freely between native Indic transformers, multilingual models, and baselines.",
                        )
                        inp = gr.Textbox(
                            lines=4,
                            label="YouTube / Social Media Comment",
                            placeholder="Type or paste text in Hindi (हिंदी), Bengali (বাংলা), Hinglish, Banglish, or English...",
                        )
                        translit_chk = gr.Checkbox(
                            value=False,
                            label="Auto-transliterate Romanized Hinglish/Banglish to native Indic script",
                            info="Converts phonetic Latin characters (e.g., 'bahut bada khatra') to native Devanagari/Bangla.",
                        )
                        with gr.Row():
                            btn_clear = gr.Button("🗑️ Clear", variant="secondary")
                            btn_analyze = gr.Button("🔍 Analyze Stance", variant="primary", scale=2)

                    with gr.Column(scale=5):
                        gr.Markdown("### 📊 Prediction & Confidence")
                        out_card = gr.HTML(value=INITIAL_CARD_HTML)
                        out_probs = gr.Label(num_top_classes=3, label="Calibrated Class Probabilities")
                        out_meta = gr.Markdown(label="Linguistic Details", visible=False)

                gr.Markdown("### 💡 Quick Test Presets")
                gr.Examples(
                    examples=examples,
                    inputs=[inp, translit_chk],
                    label="Click any example to load it into the input box above:",
                )

                # Connect buttons
                btn_analyze.click(
                    predict_stance,
                    inputs=[inp, translit_chk, model_dd],
                    outputs=[out_card, out_meta, out_probs],
                )
                btn_clear.click(
                    lambda: ("", False, INITIAL_CARD_HTML, {}, ""),
                    inputs=[],
                    outputs=[inp, translit_chk, out_card, out_probs, out_meta],
                )

            with gr.Tab("🏆 Benchmarks & Visualizations"):
                gr.Markdown("### 📈 Evaluation Leaderboard on `stance_indic_test.csv` (738 Hindi + Bengali Comments)")
                gr.Dataframe(value=build_benchmark_table(), interactive=False)

                with gr.Tabs():
                    with gr.Tab("Confusion Matrices"):
                        with gr.Row():
                            cm_ens = OUT_DIR / "cm_transformer_ensemble.png"
                            if cm_ens.exists():
                                gr.Image(value=str(cm_ens), label="🥇 Tri-Transformer Ensemble (IndicBERTv2 + XLM-R + MuRIL v2 — 0.7251 Macro-F1)")
                            cm_ind = OUT_DIR / "indicbert_v2" / "cm_transformer.png"
                            if cm_ind.exists():
                                gr.Image(value=str(cm_ind), label="🥈 IndicBERTv2 Single Model (0.7172 Macro-F1)")
                        with gr.Row():
                            cm_xlmr = OUT_DIR / "xlmr" / "cm_transformer.png"
                            if cm_xlmr.exists():
                                gr.Image(value=str(cm_xlmr), label="🥉 XLM-RoBERTa (0.6714 Macro-F1)")
                            cm_muril = OUT_DIR / "muril_v2" / "cm_transformer.png"
                            if not cm_muril.exists():
                                cm_muril = OUT_DIR / "muril" / "cm_transformer.png"
                            if cm_muril.exists():
                                gr.Image(value=str(cm_muril), label="MuRIL v2 (0.6657 Macro-F1)")

                    with gr.Tab("Cross-Lingual Zero-Shot Transfer"):
                        xfer_img = OUT_DIR / "cross_lingual_transfer_matrix.png"
                        if xfer_img.exists():
                            gr.Image(
                                value=str(xfer_img),
                                label="Cross-Lingual Generalization Matrix (Hindi Train ➔ Bengali Test & Bengali Train ➔ Hindi Test)",
                            )

                    with gr.Tab("Training Progression Curves"):
                        with gr.Row():
                            curve_ind = OUT_DIR / "indicbert_v2" / "training_curve.png"
                            if curve_ind.exists():
                                gr.Image(value=str(curve_ind), label="IndicBERTv2 Loss & Macro-F1 Curve")
                            curve_xlmr = OUT_DIR / "xlmr" / "training_curve.png"
                            if curve_xlmr.exists():
                                gr.Image(value=str(curve_xlmr), label="XLM-RoBERTa Loss & Macro-F1 Curve")
                            curve_muril = OUT_DIR / "muril_v2" / "training_curve.png"
                            if not curve_muril.exists():
                                curve_muril = OUT_DIR / "muril" / "training_curve.png"
                            if curve_muril.exists():
                                gr.Image(value=str(curve_muril), label="MuRIL v2 Loss & Macro-F1 Curve")

            with gr.Tab("📁 Batch Dataset Evaluation (Upload CSV)"):
                gr.Markdown("""
                ### 🚀 Blind Evaluation Dataset Ingestion & Batch Prediction
                Upload an unlabelled test dataset (e.g. `input.csv`) containing an `Id` column and a `text` column (in Hindi, Bengali, Code-Mixed Indic, or English).
                The system automatically normalizes text, dynamically detects scripts, routes localized cross-attention claims, and runs the selected model (or Dual-Transformer Ensemble) to generate the official submission deliverable: **`output_09.csv`**.
                """)
                with gr.Row():
                    with gr.Column(scale=5):
                        batch_model_dd = gr.Dropdown(
                            choices=[
                                "Dual-Transformer Ensemble (IndicBERTv2 + XLM-R)",
                                "XLM-RoBERTa (xlm-roberta-base)",
                                "IndicBERTv2 (ai4bharat/IndicBERTv2-MLM-only)",
                            ],
                            value="XLM-RoBERTa (xlm-roberta-base)",
                            label="Select Model for Dataset Evaluation",
                            info="Choose XLM-RoBERTa, IndicBERTv2, or the Dual-Transformer Ensemble.",
                        )
                        batch_file_in = gr.File(
                            label="Upload Evaluation CSV (e.g. input.csv)",
                            file_types=[".csv"],
                        )
                        batch_btn = gr.Button("⚡ Run Batch Stance Prediction", variant="primary", size="lg")
                    with gr.Column(scale=5):
                        batch_summary_md = gr.Markdown("Upload a CSV file and click **Run Batch Stance Prediction** to begin.")
                        batch_file_out = gr.File(label="Download Generated output_09.csv")

                gr.Markdown("#### 📋 Prediction Preview (First 50 Rows)")
                batch_preview_table = gr.Dataframe(
                    headers=["Id", "label"],
                    interactive=False,
                    wrap=True,
                )

                def run_batch_evaluation(model_choice_str, file_obj):
                    if file_obj is None:
                        return None, None, "⚠️ **No file uploaded.** Please select an `input.csv` file first."

                    file_path = Path(file_obj if isinstance(file_obj, str) else file_obj.name)
                    out_path = ROOT / "output_09.csv"

                    m_code = "xlmr" if "XLM" in str(model_choice_str) else ("indicbert_v2" if "IndicBERT" in str(model_choice_str) else "ensemble")
                    try:
                        from predict import run_prediction_pipeline
                        out_df = run_prediction_pipeline(file_path, out_path, model_name=m_code, batch_size=32)
                    except Exception as exc:
                        return None, None, f"❌ **Error during prediction:** `{str(exc)}`"

                    counts = out_df["label"].value_counts().to_dict()
                    total = len(out_df)
                    summary = f"""
### ✅ Batch Prediction Complete using `{model_choice_str}`!
- **Total Samples Evaluated**: `{total}`
- **Deliverable File**: `output_09.csv` (Saved to root and ready for download below)
- **Predicted Class Distribution**:
  - 🟢 **Favour**: `{counts.get('Favour', 0)}` ({counts.get('Favour', 0)/total*100:.1f}%)
  - 🔴 **Against**: `{counts.get('Against', 0)}` ({counts.get('Against', 0)/total*100:.1f}%)
  - ⚪ **None**: `{counts.get('None', 0)}` ({counts.get('None', 0)/total*100:.1f}%)
"""
                    return out_df.head(50), str(out_path), summary

                batch_btn.click(
                    fn=run_batch_evaluation,
                    inputs=[batch_model_dd, batch_file_in],
                    outputs=[batch_preview_table, batch_file_out, batch_summary_md],
                )

            with gr.Tab("📖 Architecture & Methodology"):
                gr.Markdown("""
                ### 🏗️ Pipeline Architecture & Key Methodological Decisions

                1. **Target Claim Localization (Sequence-Pair Cross Attention)**:
                   - Rather than cross-attending against a static English claim, comments in Devanagari are paired with:  
                     `"जलवायु परिवर्तन और ग्लोबल वार्मिंग एक गंभीर चिंता का विषय है।"`  
                     and Bengali comments with:  
                     `"জলবায়ু পরিবর্তন এবং গ্লোবাল ওয়ার্মিং একটি গুরুতর উদ্বেগের বিষয়।"`  
                   - This eliminated cross-lingual syntactic dissonance in cross-attention heads, yielding significant F1 gains.

                2. **Class Imbalance Mitigation**:
                   - YouTube comments on climate change exhibit acute class imbalance (`Favour` 54%, `None` 32%, `Against` 14%).
                   - To prevent the minority `Against` class from collapsing, we applied **Smoothed Inverse-Frequency Weights** (`power=0.75`) and **Label Smoothing** (`0.05`), which boosted `Against` class F1 from 0.38 to **0.65+**.

                3. **Cosine Annealing & Calibration**:
                   - Fine-tuned with AdamW and a cosine learning rate decay with 10% linear warmup.
                   - Prediction logits are calibrated using validation-tuned temperature and threshold multipliers to maximize Macro-F1.

                4. **Ensemble Synergy**:
                   - Combining native Indic representations from `ai4bharat/IndicBERTv2` and `google/muril-base-cased` with cross-lingual embeddings from `xlm-roberta-base` achieved our peak test score of **0.7251 Macro-F1** and **74.53% Accuracy**.
                """)

    return demo


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Indic Climate Stance Detection Web App & API")
    parser.add_argument("--share", action="store_true", help="Generate a public gradio.live share link")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", 7865)),
        help="Port to listen on (default: 7865, or 7860 on Hugging Face Spaces)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.environ.get("HOST", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"),
        help="Host to bind to",
    )
    args = parser.parse_args()

    in_space = bool(os.environ.get("SPACE_ID"))
    server_port = 7860 if in_space else args.port
    server_name = "0.0.0.0" if in_space else args.host

    create_demo().launch(
        server_name=server_name,
        server_port=server_port,
        share=args.share,
        theme=THEME,
        css=CUSTOM_CSS,
    )
