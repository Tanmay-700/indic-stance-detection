"""Shared evaluation metrics, confusion matrix plotting, and submission validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


LABEL_ORDER = ["Favour", "Against", "None"]


def read_stance_csv(path: Path) -> pd.DataFrame:
    """Read a stance CSV without letting pandas coerce the literal label 'None' to NaN."""
    return pd.read_csv(path, keep_default_na=False)


def optimize_class_multipliers(
    y_true: Iterable[str],
    probs: np.ndarray,
    labels: list[str] | None = None,
) -> list[float]:
    """Find class probability multipliers on validation probabilities that maximize Macro-F1."""
    labels = labels or LABEL_ORDER
    y_true_arr = np.array([str(x) for x in y_true])
    best_mult = [1.0, 1.0, 1.0]
    best_f1 = float(f1_score(y_true_arr, [labels[int(i)] for i in probs.argmax(axis=1)], labels=labels, average="macro", zero_division=0))

    grid = [0.65, 0.80, 0.90, 1.00, 1.15, 1.30, 1.50]
    # Coordinate search over multipliers (fast, deterministic, avoids overfitting val)
    for _ in range(2):
        for cls_idx in range(len(labels)):
            for cand in grid:
                trial = list(best_mult)
                trial[cls_idx] = cand
                scaled = probs * np.array(trial, dtype=np.float64)
                preds = [labels[int(i)] for i in scaled.argmax(axis=1)]
                score = float(f1_score(y_true_arr, preds, labels=labels, average="macro", zero_division=0))
                if score > best_f1 + 1e-6:
                    best_f1 = score
                    best_mult = trial
    return best_mult


def apply_class_multipliers(
    probs: np.ndarray,
    multipliers: list[float],
    labels: list[str] | None = None,
) -> list[str]:
    """Decode class probabilities using calibrated per-class multipliers."""
    labels = labels or LABEL_ORDER
    scaled = probs * np.array(multipliers, dtype=np.float64)
    return [labels[int(i)] for i in scaled.argmax(axis=1)]


def compute_metrics(
    y_true: Iterable[str],
    y_pred: Iterable[str],
    labels: list[str] | None = None,
) -> dict:
    """Compute primary (Macro F1) and secondary stance metrics."""
    labels = labels or LABEL_ORDER
    y_true_list = [str(x) for x in y_true]
    y_pred_list = [str(x) for x in y_pred]
    unknown_true = set(y_true_list) - set(labels)
    if unknown_true:
        raise ValueError(f"Unexpected ground-truth labels: {unknown_true}. Expected subset of {labels}.")

    macro_f1 = float(f1_score(y_true_list, y_pred_list, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_list, y_pred_list, labels=labels, average="weighted", zero_division=0))
    acc = float(accuracy_score(y_true_list, y_pred_list))

    prec, rec, f1_per_class, support = precision_recall_fscore_support(
        y_true_list, y_pred_list, labels=labels, zero_division=0
    )
    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_per_class[i]), 4),
            "support": int(support[i]),
        }
        for i, lbl in enumerate(labels)
    }

    cm = confusion_matrix(y_true_list, y_pred_list, labels=labels)
    return {
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "accuracy": round(acc, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "text_report": classification_report(y_true_list, y_pred_list, labels=labels, zero_division=0, digits=4),
    }


def compute_grouped_metrics(
    df: pd.DataFrame,
    y_true_col: str,
    y_pred_col: str,
    group_col: str = "language",
) -> dict[str, dict]:
    """Evaluate metrics broken down per language or dataset source."""
    results: dict[str, dict] = {}
    if group_col not in df.columns:
        return results
    for grp, sub in df.groupby(group_col):
        results[str(grp)] = compute_metrics(sub[y_true_col], sub[y_pred_col])
    return results


def save_confusion_matrix_plot(
    cm: list[list[int]] | np.ndarray,
    labels: list[str],
    out_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    """Save a readable heatmap PNG of the confusion matrix."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_metrics_json(metrics: dict, out_path: Path) -> None:
    """Persist evaluation metrics to formatted JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def export_submission(
    ids: Iterable,
    preds: Iterable[str],
    out_path: Path,
    id_col: str = "ID",
    pred_col: str = "Predicted Label",
) -> pd.DataFrame:
    """Validate and save final prediction CSV matching submission requirements."""
    id_list = list(ids)
    pred_list = list(preds)
    if len(id_list) != len(pred_list):
        raise ValueError(f"Length mismatch: {len(id_list)} IDs vs {len(pred_list)} predictions.")
    invalid = set(pred_list) - set(LABEL_ORDER)
    if invalid:
        raise ValueError(f"Invalid predicted labels found: {invalid}. Expected subset of {LABEL_ORDER}.")

    sub = pd.DataFrame({id_col: id_list, pred_col: pred_list})
    if sub[id_col].isna().any() or sub[pred_col].isna().any():
        raise ValueError("Submission contains NaN values.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    return sub
