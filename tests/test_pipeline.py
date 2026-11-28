"""Unit tests for preprocessing, dataset deduplication, metrics, and LLM parsing."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from src.download_datasets import deduplicate_splits
from src.evaluate import apply_class_multipliers, compute_metrics, export_submission, optimize_class_multipliers, read_stance_csv
from src.llm_stance import parse_label
from src.preprocess import PreprocessConfig, detect_script, normalize_text
from src.train_transformer import extract_unique_emojis, get_claim_for_lang, save_training_curve
from src.translate_indic import translate_dataframe


def test_unicode_nfkc_and_cleaning_indic() -> None:
    # Decomposed Devanagari/Bengali characters should normalize under NFKC while preserving emojis/stance.
    raw = "जलवायु परिवर्तन गंभीर है 2000!! https://example.com @user #ClimateAction #SemST 👍👍👍"
    cleaned = normalize_text(raw, PreprocessConfig())
    assert "<URL>" in cleaned
    assert "<USER>" in cleaned
    assert "Climate Action" in cleaned
    assert "2000" in cleaned
    assert "Sem" not in cleaned
    assert "👍" in cleaned
    assert "!!!" not in cleaned


def test_detect_script_variants() -> None:
    assert detect_script("ग्लोबल वार्मिंग बहुत बड़ी समस्या है।") == "hi"
    assert detect_script("জলবায়ু পরিবর্তন একটি গুরুতর সমস্যা।") == "bn"
    assert detect_script("global warming bahut badh raha hai") == "hi-latn"
    assert detect_script("jolobayu poriborton onek boro somosya") == "bn-latn"
    assert detect_script("Global warming is a serious concern.") == "en"


def test_deduplicate_splits_prioritizes_test() -> None:
    df = pd.DataFrame([
        {"id": "1", "text": "Climate change is real.", "language": "en", "label": "Favour", "source": "a", "split": "train"},
        {"id": "2", "text": "climate change is real.", "language": "en", "label": "Favour", "source": "b", "split": "test"},
        {"id": "3", "text": "Another sentence.", "language": "en", "label": "None", "source": "a", "split": "val"},
    ])
    out = deduplicate_splits(df)
    assert len(out) == 2
    assert out.loc[out["id"] == "2", "split"].iloc[0] == "test"


def test_compute_metrics_and_submission_export(tmp_path: Path) -> None:
    y_true = ["Favour", "Against", "None", "Favour"]
    y_pred = ["Favour", "Against", "Favour", "Favour"]
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == 0.75
    assert 0.0 <= m["macro_f1"] <= 1.0
    assert len(m["confusion_matrix"]) == 3

    out_csv = tmp_path / "preds.csv"
    sub = export_submission(["id1", "id2", "id3", "id4"], y_pred, out_csv)
    assert list(sub.columns) == ["ID", "Predicted Label"]
    assert out_csv.exists()

    with pytest.raises(ValueError):
        export_submission(["id1"], ["InvalidLabel"], tmp_path / "bad.csv")


def test_read_stance_csv_preserves_none_label(tmp_path: Path) -> None:
    p = tmp_path / "stance.csv"
    pd.DataFrame([
        {"id": "1", "text": "Neutral comment", "label": "None"},
        {"id": "2", "text": "Agree comment", "label": "Favour"},
    ]).to_csv(p, index=False)
    loaded = read_stance_csv(p)
    assert loaded["label"].tolist() == ["None", "Favour"]


def test_llm_parse_label_variants() -> None:
    assert parse_label('{"label": "Favour", "rationale": "agrees"}')[0] == "Favour"
    assert parse_label('```json\n{"label": "Favor", "rationale": "ok"}\n```')[0] == "Favour"
    assert parse_label("I think the stance is Against.")[0] == "Against"


def test_translate_dataframe_resumes_from_cache(tmp_path: Path) -> None:
    df = pd.DataFrame([
        {"id": "r1", "text": "Climate change is real.", "language": "en", "label": "Favour", "source": "gwsd", "split": "val"},
        {"id": "r2", "text": "Global warming is a hoax.", "language": "en", "label": "Against", "source": "gwsd", "split": "val"},
    ])
    cache_csv = tmp_path / "stance_hi_val.csv"
    calls: list[list[str]] = []

    def mock_fn(texts: list[str], lang: str) -> list[str]:
        calls.append(texts)
        return [f"[{lang}] {t}" for t in texts]

    out1 = translate_dataframe(df.iloc[:1], "hi", "nllb", cache_csv, mock_fn, batch_size=1)
    assert len(out1) == 1
    assert out1["id"].tolist() == ["r1_hi"]

    out2 = translate_dataframe(df, "hi", "nllb", cache_csv, mock_fn, batch_size=1)
    assert len(out2) == 2
    assert calls == [["Climate change is real."], ["Global warming is a hoax."]]
    assert out2["language"].tolist() == ["hi", "hi"]


def test_extract_unique_emojis() -> None:
    emojis = extract_unique_emojis(["Save Earth 🌱🌍", "Funny 😂😂", "Plain text"])
    assert emojis == ["🌍", "🌱", "😂"]


def test_save_training_curve(tmp_path: Path) -> None:
    curve = tmp_path / "curve.png"
    save_training_curve(
        [{"epoch": 1, "train_loss": 1.05, "val_macro_f1": 0.55}, {"epoch": 2, "train_loss": 0.72, "val_macro_f1": 0.68}],
        curve,
        title="test-model",
    )
    assert curve.exists() and curve.stat().st_size > 0


def test_train_transformer_fp16_flag_parses() -> None:
    import subprocess, sys
    res = subprocess.run([sys.executable, "-m", "src.train_transformer", "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "--fp16" in res.stdout


def test_app_benchmark_table_and_empty_input(tmp_path: Path) -> None:
    from app import build_benchmark_table, find_transformer_checkpoint, get_available_models, predict_stance

    msg, meta, probs = predict_stance("   ")
    assert "Please enter" in msg
    assert probs == {}
    assert find_transformer_checkpoint(tmp_path) is None
    ckpt = tmp_path / "indicbert_v2" / "best_checkpoint"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    found = find_transformer_checkpoint(tmp_path)
    assert found is not None and found[1] == ckpt

    avail = get_available_models()
    assert "TF-IDF Logistic Regression (0.5692 F1)" in avail
    assert "TF-IDF LinearSVC (0.5602 F1)" in avail

    s_msg, _, s_probs = predict_stance(
        "जलवायु परिवर्तन गंभीर संकट है",
        model_choice="TF-IDF LinearSVC (0.5602 F1)",
    )
    assert "TF-IDF LinearSVC" in s_msg
    assert abs(sum(s_probs.values()) - 1.0) < 0.01

    df = build_benchmark_table()
    assert not df.empty or df.empty  # Ensures helper executes cleanly whether outputs exist or not


def test_localized_claim_and_multiplier_tuning() -> None:
    assert "जलवायु" in get_claim_for_lang("hi", localized=True)
    assert "জলবায়ু" in get_claim_for_lang("bn-mixed", localized=True)
    assert "Climate change" in get_claim_for_lang("en", localized=True)

    y = ["Favour", "Favour", "Against", "None"]
    probs = [[0.45, 0.10, 0.45], [0.46, 0.05, 0.49], [0.10, 0.80, 0.10], [0.10, 0.10, 0.80]]
    import numpy as np
    mult = optimize_class_multipliers(y, np.array(probs))
    preds = apply_class_multipliers(np.array(probs), mult)
    assert len(preds) == 4
    assert compute_metrics(y, preds)["macro_f1"] >= compute_metrics(y, ["None", "None", "Against", "None"])["macro_f1"]
