"""Stand-alone inference script for final evaluation dataset (Milestone 2 / Final Submission).

Reads an evaluation file `input.csv` containing:
- `Id`: Unique ID of each data sample
- `text`: Input comment text in Hindi, Bengali, Hinglish, Banglish, or English

Produces `output_<group_id>.csv` containing:
- `Id`: Exactly matching IDs in the input file (same order, no modifications)
- `label`: Predicted stance (`Favour`, `Against`, `None`)

Usage:
    python predict.py --input input.csv --output output_09.csv
    python predict.py --group-id 09  # Defaults to input.csv -> output_09.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

# Ensure repo root is in pythonpath
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import LABEL_ORDER
from src.preprocess import PreprocessConfig, detect_script, normalize_text
from src.train_transformer import ID2LABEL, get_claim_for_lang


OUT_DIR = ROOT / "outputs"


def get_inference_models(model_name: str = "ensemble", out_dir: Path = OUT_DIR) -> list[tuple[object, object, str]]:
    """Load top available transformer models into memory."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[predict.py] Using device: {device}")

    m_lower = model_name.lower()
    if "xlm" in m_lower:
        checkpoints = [("XLM-RoBERTa", out_dir / "xlmr" / "best_checkpoint")]
    elif "indicbert" in m_lower:
        checkpoints = [("IndicBERTv2", out_dir / "indicbert_v2" / "best_checkpoint")]
    else:
        # Priority checkpoints to load for ensemble: IndicBERTv2 + XLM-RoBERTa
        checkpoints = [
            ("IndicBERTv2", out_dir / "indicbert_v2" / "best_checkpoint"),
            ("XLM-RoBERTa", out_dir / "xlmr" / "best_checkpoint"),
        ]

    loaded = []
    for name, ckpt in checkpoints:
        if ckpt.exists() and (ckpt / "config.json").exists():
            print(f"[predict.py] Loading checkpoint: {name} from {ckpt.name}...")
            tok = AutoTokenizer.from_pretrained(ckpt)
            mod = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device).eval()
            loaded.append((tok, mod, name))

    if not loaded:
        raise FileNotFoundError(
            f"No fine-tuned checkpoints found in {out_dir}. Expected at least one of "
            f"[indicbert_v2, xlmr]/best_checkpoint/."
        )

    print(f"[predict.py] Successfully loaded {len(loaded)} model(s) for inference.")
    return loaded


def predict_batch_probabilities(
    texts: list[str],
    loaded_models: list[tuple[object, object, str]],
    batch_size: int = 32,
) -> np.ndarray:
    """Compute ensemble-averaged stance probabilities for a list of raw text comments."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PreprocessConfig()

    cleaned_texts = [normalize_text(t, cfg) for t in texts]
    scripts = [detect_script(t) for t in texts]
    localized_claims = [get_claim_for_lang(s, localized=True) for s in scripts]

    n_samples = len(texts)
    all_model_probs: list[np.ndarray] = []

    for tok, mod, name in loaded_models:
        model_probs = np.zeros((n_samples, len(LABEL_ORDER)), dtype=np.float64)
        raw_id2lbl = getattr(mod.config, "id2label", ID2LABEL)
        id2lbl = {int(k): str(v) for k, v in raw_id2lbl.items()}

        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_texts = cleaned_texts[start_idx:end_idx]
            batch_claims = localized_claims[start_idx:end_idx]

            enc = tok(
                batch_texts,
                batch_claims,
                padding=True,
                truncation=True,
                max_length=160,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                logits = mod(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

            for i, p in enumerate(probs):
                lbl_to_prob = {id2lbl[j]: float(p[j]) for j in range(len(p))}
                for col_idx, lbl in enumerate(LABEL_ORDER):
                    model_probs[start_idx + i, col_idx] = lbl_to_prob.get(lbl, 0.0)

        all_model_probs.append(model_probs)

    # Soft-voting probability ensemble average
    ensemble_probs = np.mean(all_model_probs, axis=0)
    return ensemble_probs


def run_prediction_pipeline(
    input_path: Path,
    output_path: Path,
    model_name: str = "ensemble",
    batch_size: int = 32,
) -> pd.DataFrame:
    """Read input.csv, predict labels, and save exact output_<group_id>.csv."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Read input file - strictly preserve IDs as strings and prevent 'None' coercion
    df = pd.read_csv(input_path, dtype={"Id": str, "id": str, "ID": str}, keep_default_na=False)

    # Detect ID column name variant ('Id', 'ID', 'id')
    id_col = None
    for candidate in ["Id", "ID", "id"]:
        if candidate in df.columns:
            id_col = candidate
            break
    if id_col is None:
        raise ValueError(f"Input CSV must contain an 'Id' column. Found columns: {list(df.columns)}")

    # Detect text column name variant ('text', 'Text', 'comment')
    text_col = None
    for candidate in ["text", "Text", "comment", "Comment"]:
        if candidate in df.columns:
            text_col = candidate
            break
    if text_col is None:
        raise ValueError(f"Input CSV must contain a 'text' column. Found columns: {list(df.columns)}")

    print(f"[predict.py] Loaded {len(df)} samples from {input_path}")
    raw_texts = df[text_col].astype(str).tolist()

    # Load models
    loaded_models = get_inference_models(model_name=model_name)

    # Predict
    print(f"[predict.py] Generating predictions for {len(raw_texts)} samples using {model_name}...")
    probs = predict_batch_probabilities(raw_texts, loaded_models, batch_size=batch_size)
    best_indices = np.argmax(probs, axis=1)
    predicted_labels = [LABEL_ORDER[idx] for idx in best_indices]

    # Build output DataFrame strictly according to specification:
    # Column 1: 'Id'
    # Column 2: 'label'
    out_df = pd.DataFrame({
        "Id": df[id_col].tolist(),
        "label": predicted_labels,
    })

    # Validate row count and order
    if len(out_df) != len(df):
        raise RuntimeError(f"Output count ({len(out_df)}) does not match input count ({len(df)})!")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"[predict.py] Successfully wrote {len(out_df)} predictions to {output_path}")

    # Print class distribution summary
    counts = out_df["label"].value_counts().to_dict()
    print(f"[predict.py] Predicted label distribution: {counts}")
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate stance predictions for final evaluation dataset.")
    parser.add_argument("--input", type=str, default="input.csv", help="Path to input.csv (default: input.csv)")
    parser.add_argument("--output", type=str, default=None, help="Path to output_<group_id>.csv")
    parser.add_argument("--model", type=str, default="ensemble", choices=["ensemble", "xlmr", "indicbert_v2"], help="Model to run: ensemble, xlmr, or indicbert_v2 (default: ensemble)")
    parser.add_argument("--group-id", type=str, default="09", help="Group identifier (default: 09)")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size (default: 32)")
    args = parser.parse_args()

    input_p = Path(args.input)
    if args.output:
        output_p = Path(args.output)
    else:
        output_p = Path(f"output_{args.group_id}.csv")

    run_prediction_pipeline(input_p, output_p, model_name=args.model, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
