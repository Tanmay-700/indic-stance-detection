"""Zero-shot / Few-shot LLM stance classifier with rationale generation (Gemini)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.evaluate import LABEL_ORDER, compute_metrics, export_submission, read_stance_csv, save_metrics_json
from src.preprocess import PreprocessConfig, normalize_text


FEW_SHOT_BLOCK = """Examples:
1. Comment: "Global warming is destroying our monsoons and glaciers, governments must act now!"
   -> {"label": "Favour", "rationale": "Treats global warming as an urgent threat requiring action."}
2. Comment: "जलवायु परिवर्तन बस एक प्रोपेगेंडा है, मौसम हमेशा बदलता रहता है।"
   -> {"label": "Against", "rationale": "Dismisses climate change as propaganda and natural variation."}
3. Comment: "জলবায়ু সম্মেলন আগামী সপ্তাহে ঢাকায় অনুষ্ঠিত হবে।"
   -> {"label": "None", "rationale": "Neutral news statement without taking a stance on concern."}
"""


def build_prompt(comment: str, few_shot: bool = True) -> str:
    """Create structured stance prompt toward the assignment target claim."""
    shots = f"\n{FEW_SHOT_BLOCK}\n" if few_shot else "\n"
    return (
        'Task: Classify the stance of a social media comment toward the claim:\n'
        '"Climate change and global warming is a serious concern."\n\n'
        "Allowed labels:\n"
        "- Favour: agrees or implies climate change/global warming is serious.\n"
        "- Against: denies, mocks, or disagrees that it is serious.\n"
        "- None: neutral, unrelated, or unclear stance.\n"
        f"{shots}"
        f'Comment: "{comment}"\n'
        'Respond strictly as JSON: {"label": "<Favour|Against|None>", "rationale": "<brief reason>"}'
    )


def parse_label(raw_text: str) -> tuple[str, str]:
    """Safely parse LLM JSON output with fallback label matching."""
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = txt.strip("`").removeprefix("json").strip()
    try:
        obj = json.loads(txt)
        lbl = str(obj.get("label", "None")).strip().title()
        if lbl == "Favor":
            lbl = "Favour"
        if lbl not in LABEL_ORDER:
            lbl = "None"
        return lbl, str(obj.get("rationale", ""))
    except json.JSONDecodeError:
        for lbl in LABEL_ORDER:
            if lbl.lower() in txt.lower():
                return lbl, txt[:150]
        return "None", txt[:150]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LLM zero/few-shot stance classification.")
    parser.add_argument("--input-csv", type=Path, default=Path("data/processed/stance_en_test.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/llm"))
    parser.add_argument("--model-name", default="gemini-2.5-flash")
    parser.add_argument("--zero-shot", action="store_true", help="Disable few-shot examples.")
    parser.add_argument("--limit", type=int, default=50, help="Max rows to evaluate (0 = all).")
    args = parser.parse_args()

    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) before running llm_stance.py.")

    client = genai.Client(api_key=api_key)
    df = read_stance_csv(args.input_csv)
    if args.limit > 0:
        df = df.head(args.limit).copy()

    cfg = PreprocessConfig()
    preds, rationales = [], []
    for text in tqdm(df["text"].astype(str), desc=args.model_name):
        clean = normalize_text(text, cfg)
        resp = client.models.generate_content(
            model=args.model_name,
            contents=build_prompt(clean, few_shot=not args.zero_shot),
        )
        lbl, rat = parse_label(resp.text or "")
        preds.append(lbl)
        rationales.append(rat)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_out = df.copy()
    df_out["predicted_label"] = preds
    df_out["rationale"] = rationales
    df_out.to_csv(args.out_dir / "llm_predictions_with_rationales.csv", index=False)
    export_submission(df["id"], preds, args.out_dir / "test_predictions.csv")

    if "label" in df.columns:
        metrics = compute_metrics(df["label"].tolist(), preds)
        save_metrics_json({k: v for k, v in metrics.items() if k != "text_report"}, args.out_dir / "llm_metrics.json")
        print(f"[{args.model_name}] Macro-F1={metrics['macro_f1']:.4f} | Acc={metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
