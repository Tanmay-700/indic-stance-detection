"""Fine-tune Indic / Multilingual Transformers for stance detection.

Recommended models from assignment spec:
- google/muril-base-cased (MuRIL — strong on Devanagari, Bengali, and transliterated Indic)
- ai4bharat/indic-bert (IndicBERT)
- xlm-roberta-base (XLM-R)
- bert-base-multilingual-cased (mBERT)

Best run on a GPU (e.g., Google Colab / Kaggle) using claim-paired inputs and
inverse-frequency class weights to optimize Macro F1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.evaluate import (
    LABEL_ORDER,
    apply_class_multipliers,
    compute_grouped_metrics,
    compute_metrics,
    export_submission,
    optimize_class_multipliers,
    read_stance_csv,
    save_confusion_matrix_plot,
    save_metrics_json,
)
from src.preprocess import PreprocessConfig, normalize_text


CLAIM_TEXT = "Climate change and global warming is a serious concern."
CLAIM_BY_LANG = {
    "hi": "जलवायु परिवर्तन और ग्लोबल वार्मिंग एक गंभीर चिंता का विषय है।",
    "bn": "জলবায়ু পরিবর্তন এবং গ্লোবাল ওয়ার্মিং একটি গুরুতর উদ্বেগের বিষয়।",
    "en": CLAIM_TEXT,
}
LABEL2ID = {lbl: idx for idx, lbl in enumerate(LABEL_ORDER)}
ID2LABEL = {idx: lbl for lbl, idx in LABEL2ID.items()}
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf]")


def get_claim_for_lang(lang: str, localized: bool = True) -> str:
    """Return claim string matched to the comment language when `localized=True`."""
    if not localized:
        return CLAIM_TEXT
    base = str(lang).split("-")[0].lower()
    return CLAIM_BY_LANG.get(base, CLAIM_TEXT)


def extract_unique_emojis(texts: list[str]) -> list[str]:
    """Collect sorted unique emoji codepoints from texts for vocabulary expansion."""
    found: set[str] = set()
    for t in texts:
        found.update(EMOJI_RE.findall(str(t)))
    return sorted(found)


class StanceDataset(Dataset):
    """Tokenized claim-comment pair dataset."""

    def __init__(
        self,
        texts: list[str],
        claims: list[str],
        labels: list[int] | None,
        tokenizer,
        max_len: int = 160,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            claims,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_class_weights(labels: list[int], num_classes: int = 3, power: float = 0.75) -> torch.Tensor:
    """Smoothed inverse-frequency class weights (`power=0.75`) for balanced Macro-F1."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = (counts.sum() / (num_classes * counts)) ** power
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def save_training_curve(history: list[dict], out_path: Path, title: str) -> None:
    """Plot epoch-by-epoch training loss and validation Macro-F1."""
    if not history:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    losses = [h["train_loss"] for h in history]
    f1s = [h["val_macro_f1"] for h in history]

    fig, ax1 = plt.subplots(figsize=(6.5, 4.0))
    ax1.plot(epochs, losses, marker="o", color="#2563eb", label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train Loss", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")

    ax2 = ax1.twinx()
    ax2.plot(epochs, f1s, marker="s", color="#16a34a", label="Val Macro-F1")
    ax2.set_ylabel("Val Macro-F1", color="#16a34a")
    ax2.tick_params(axis="y", labelcolor="#16a34a")

    plt.title(f"Training Curve: {title}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def predict_loader(model, loader: DataLoader, device: str) -> tuple[list[str], np.ndarray]:
    """Run inference and return predicted labels plus softmax probabilities."""
    model.eval()
    probs_all: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_all.append(probs)
    probs_mat = np.vstack(probs_all)
    preds = [ID2LABEL[int(i)] for i in probs_mat.argmax(axis=1)]
    return preds, probs_mat


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune transformer for climate stance detection.")
    parser.add_argument("--model-name", default="google/muril-base-cased")
    parser.add_argument("--train-csv", type=Path, default=Path("data/processed/stance_en_train.csv"))
    parser.add_argument("--extra-train-csv", nargs="*", type=Path, default=[], help="Optional extra training CSVs (e.g. English source).")
    parser.add_argument("--val-csv", type=Path, default=Path("data/processed/stance_en_val.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/processed/stance_en_test.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/transformer"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience (0 disables).")
    parser.add_argument("--class-weight-power", type=float, default=0.75, help="Smoothing exponent for inverse-freq weights.")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--scheduler", default="cosine", choices=["cosine", "linear"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true", help="Use mixed precision (AMP) when CUDA is available.")
    parser.add_argument("--expand-emojis", action="store_true", help="Add dataset emojis to tokenizer vocabulary.")
    parser.add_argument("--localized-claim", action="store_true", help="Match claim language to comment language.")
    parser.add_argument("--tune-thresholds", action="store_true", help="Tune class multipliers on val_probs for Macro-F1.")
    parser.add_argument("--skip-save-checkpoint", action="store_true", help="Skip saving full model weights.")
    args = parser.parse_args()

    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
        get_linear_schedule_with_warmup,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = PreprocessConfig()
    train_parts = [read_stance_csv(args.train_csv)]
    for extra_p in args.extra_train_csv:
        if extra_p.exists():
            train_parts.append(read_stance_csv(extra_p))
    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = read_stance_csv(args.val_csv)
    test_df = read_stance_csv(args.test_csv)

    tr_texts = [normalize_text(t, cfg) for t in train_df["text"]]
    va_texts = [normalize_text(t, cfg) for t in val_df["text"]]
    te_texts = [normalize_text(t, cfg) for t in test_df["text"]]

    tr_claims = [get_claim_for_lang(lang, args.localized_claim) for lang in train_df.get("language", ["en"] * len(train_df))]
    va_claims = [get_claim_for_lang(lang, args.localized_claim) for lang in val_df.get("language", ["en"] * len(val_df))]
    te_claims = [get_claim_for_lang(lang, args.localized_claim) for lang in test_df.get("language", ["en"] * len(test_df))]

    tr_y = [LABEL2ID[lbl] for lbl in train_df["label"]]
    va_y_str = val_df["label"].tolist()
    te_y_str = test_df["label"].tolist()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    num_added_emojis = 0
    if args.expand_emojis:
        emojis = extract_unique_emojis(tr_texts + va_texts)
        if emojis:
            num_added_emojis = tokenizer.add_tokens(emojis)
            print(f"Expanded tokenizer with {num_added_emojis} unique emoji tokens.")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_ORDER),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)
    if num_added_emojis > 0:
        model.resize_token_embeddings(len(tokenizer))

    tr_loader = DataLoader(StanceDataset(tr_texts, tr_claims, tr_y, tokenizer, args.max_len), batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(StanceDataset(va_texts, va_claims, None, tokenizer, args.max_len), batch_size=args.batch_size)
    te_loader = DataLoader(StanceDataset(te_texts, te_claims, None, tokenizer, args.max_len), batch_size=args.batch_size)

    class_weights = compute_class_weights(tr_y, len(LABEL_ORDER), power=args.class_weight_power).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(len(tr_loader) * args.epochs, 1)
    sched_fn = get_cosine_schedule_with_warmup if args.scheduler == "cosine" else get_linear_schedule_with_warmup
    scheduler = sched_fn(optimizer, int(0.08 * total_steps), total_steps)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    use_amp = bool(args.fp16 and device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_val_f1, best_state, epochs_no_improve = -1.0, None, 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tr_loader:
            optimizer.zero_grad()
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(**inputs).logits
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())

        avg_loss = round(total_loss / max(len(tr_loader), 1), 4)
        val_preds, _ = predict_loader(model, va_loader, device)
        val_m = compute_metrics(va_y_str, val_preds)
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_macro_f1": val_m["macro_f1"]})
        print(f"Epoch {epoch}/{args.epochs} | loss={avg_loss:.4f} | Val Macro-F1={val_m['macro_f1']:.4f}")
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if args.patience > 0 and epochs_no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best Val Macro-F1={best_val_f1:.4f}).")
                break

    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_training_curve(history, args.out_dir / "training_curve.png", title=args.model_name)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    val_preds, val_probs = predict_loader(model, va_loader, device)
    test_preds, test_probs = predict_loader(model, te_loader, device)
    multipliers = [1.0, 1.0, 1.0]
    raw_test_m = compute_metrics(te_y_str, test_preds)
    if args.tune_thresholds:
        multipliers = optimize_class_multipliers(va_y_str, val_probs)
        test_preds = apply_class_multipliers(test_probs, multipliers)

    test_m = compute_metrics(te_y_str, test_preds)
    test_eval_df = test_df.assign(pred=test_preds)
    by_lang = compute_grouped_metrics(test_eval_df, "label", "pred", group_col="language")
    print(f"Test Macro-F1={test_m['macro_f1']:.4f} (raw={raw_test_m['macro_f1']:.4f}) | Acc={test_m['accuracy']:.4f} | mult={multipliers}")

    if not args.skip_save_checkpoint:
        model.save_pretrained(args.out_dir / "best_checkpoint")
        tokenizer.save_pretrained(args.out_dir / "best_checkpoint")
    np.save(args.out_dir / "val_probs.npy", val_probs)
    np.save(args.out_dir / "test_probs.npy", test_probs)
    metrics_payload = {k: v for k, v in test_m.items() if k != "text_report"}
    metrics_payload["raw_macro_f1"] = raw_test_m["macro_f1"]
    metrics_payload["class_multipliers"] = multipliers
    metrics_payload["test_by_language"] = {
        lang: {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"]}
        for lang, m in by_lang.items()
    }
    save_metrics_json(metrics_payload, args.out_dir / "test_metrics.json")
    save_confusion_matrix_plot(test_m["confusion_matrix"], LABEL_ORDER, args.out_dir / "cm_transformer.png", title=args.model_name)
    export_submission(test_df["id"], test_preds, args.out_dir / "test_predictions.csv")


if __name__ == "__main__":
    main()
