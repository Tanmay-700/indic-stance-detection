"""Classical ML, Ensemble, and Cross-Lingual Embedding baselines for stance detection.

Supports:
- Word + Character N-Gram TF-IDF with class-balanced Logistic Regression and LinearSVC
- Soft-voting Ensemble (TF-IDF LogisticRegression + Calibrated LinearSVC)
- Optional Multilingual Sentence-Transformer embeddings (`--with-embeddings`)
- Explainability feature export + Misclassification Error Analysis CSV
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.evaluate import (
    LABEL_ORDER,
    compute_grouped_metrics,
    compute_metrics,
    export_submission,
    read_stance_csv,
    save_confusion_matrix_plot,
    save_metrics_json,
)
from src.preprocess import PreprocessConfig, detect_script, normalize_text


def build_tfidf_union() -> FeatureUnion:
    """Combine word and character n-grams for robust noisy/Indic text features."""
    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=25000,
                sublinear_tf=True,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_features=35000,
                sublinear_tf=True,
            ),
        ),
    ])


def build_models(seed: int = 42) -> dict[str, Pipeline]:
    """Instantiate baseline classifiers tuned for imbalanced 3-class Macro F1."""
    lr_pipe = Pipeline([
        ("features", build_tfidf_union()),
        ("clf", LogisticRegression(max_iter=2000, C=1.5, class_weight="balanced", random_state=seed)),
    ])
    svc_pipe = Pipeline([
        ("features", build_tfidf_union()),
        ("clf", LinearSVC(C=0.6, class_weight="balanced", random_state=seed)),
    ])
    cal_svc = Pipeline([
        ("features", build_tfidf_union()),
        (
            "clf",
            CalibratedClassifierCV(
                LinearSVC(C=0.6, class_weight="balanced", random_state=seed),
                cv=3,
                method="sigmoid",
            ),
        ),
    ])
    ensemble_pipe = VotingClassifier(
        estimators=[("lr", lr_pipe), ("cal_svc", cal_svc)],
        voting="soft",
        weights=[1.0, 1.0],
    )
    return {
        "tfidf_logreg": lr_pipe,
        "tfidf_linearsvc": svc_pipe,
        "ensemble_tfidf": ensemble_pipe,
    }


def extract_top_features(lr_pipeline: Pipeline, top_k: int = 15) -> dict[str, list[dict]]:
    """Extract highest-weight TF-IDF features per stance class for Explainable AI."""
    union: FeatureUnion = lr_pipeline.named_steps["features"]
    clf: LogisticRegression = lr_pipeline.named_steps["clf"]
    feature_names = np.array(union.get_feature_names_out())
    explanations: dict[str, list[dict]] = {}
    for idx, label in enumerate(clf.classes_):
        coefs = clf.coef_[idx]
        top_idx = np.argsort(coefs)[-top_k:][::-1]
        explanations[str(label)] = [
            {"feature": str(feature_names[j]), "weight": round(float(coefs[j]), 4)}
            for j in top_idx
        ]
    return explanations


def train_embedding_baseline(
    train_texts: list[str],
    y_train: list[str],
    val_texts: list[str],
    test_texts: list[str],
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    seed: int = 42,
) -> tuple[LogisticRegression, np.ndarray, np.ndarray, np.ndarray]:
    """Train Logistic Regression over frozen multilingual Sentence-Transformer embeddings."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model_name)
    x_tr = encoder.encode(train_texts, normalize_embeddings=True, show_progress_bar=False)
    x_va = encoder.encode(val_texts, normalize_embeddings=True, show_progress_bar=False)
    x_te = encoder.encode(test_texts, normalize_embeddings=True, show_progress_bar=False)

    clf = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced", random_state=seed)
    clf.fit(x_tr, y_train)
    return clf, clf.predict(x_va), clf.predict(x_te), clf.predict_proba(x_te)


def export_error_analysis(
    test_df: pd.DataFrame,
    preds: np.ndarray,
    probs: np.ndarray | None,
    classes: list[str] | None,
    out_path: Path,
) -> None:
    """Save misclassified test examples with confidence for qualitative error analysis."""
    err = test_df.copy()
    err["predicted_label"] = preds
    if probs is not None and classes is not None:
        for i, c in enumerate(classes):
            err[f"prob_{c}"] = np.round(probs[:, i], 4)
        err["confidence"] = np.round(probs.max(axis=1), 4)
    mistakes = err[err["label"] != err["predicted_label"]].copy()
    if "confidence" in mistakes.columns:
        mistakes = mistakes.sort_values("confidence", ascending=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mistakes.to_csv(out_path, index=False)


def load_split(path: Path, cfg: PreprocessConfig) -> pd.DataFrame:
    """Load CSV split and add normalized `clean_text` + `detected_script` columns."""
    df = read_stance_csv(path)
    df["clean_text"] = df["text"].astype(str).apply(lambda t: normalize_text(t, cfg))
    df["detected_script"] = df["text"].astype(str).apply(detect_script)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate stance baseline models.")
    parser.add_argument("--train-csv", type=Path, default=Path("data/processed/stance_en_train.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("data/processed/stance_en_val.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/processed/stance_en_test.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--with-embeddings", action="store_true", help="Also run multilingual MiniLM baseline.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = PreprocessConfig()
    train_df = load_split(args.train_csv, cfg)
    val_df = load_split(args.val_csv, cfg)
    test_df = load_split(args.test_csv, cfg)

    x_tr, y_tr = train_df["clean_text"].tolist(), train_df["label"].tolist()
    x_va, y_va = val_df["clean_text"].tolist(), val_df["label"].tolist()
    x_te, y_te = test_df["clean_text"].tolist(), test_df["label"].tolist()

    models = build_models(seed=args.seed)
    summary: dict[str, dict] = {}
    best_name, best_val_f1, best_test_preds, best_probs, best_classes = "", -1.0, None, None, None

    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        model.fit(x_tr, y_tr)
        val_preds = model.predict(x_va)
        test_preds = model.predict(x_te)

        val_m = compute_metrics(y_va, val_preds)
        test_m = compute_metrics(y_te, test_preds)
        test_df_eval = test_df.assign(pred=test_preds)
        by_lang = compute_grouped_metrics(test_df_eval, "label", "pred", group_col="language")

        summary[name] = {
            "val": {k: v for k, v in val_m.items() if k != "text_report"},
            "test": {k: v for k, v in test_m.items() if k != "text_report"},
            "test_by_language": {
                lang: {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"]}
                for lang, m in by_lang.items()
            },
        }
        save_confusion_matrix_plot(
            test_m["confusion_matrix"],
            LABEL_ORDER,
            args.out_dir / f"cm_{name}.png",
            title=f"{name} (Test Macro F1={test_m['macro_f1']:.3f})",
        )
        joblib.dump(model, args.model_dir / f"{name}.joblib")
        print(f"[{name}] Val Macro-F1={val_m['macro_f1']:.4f} | Test Macro-F1={test_m['macro_f1']:.4f} | Acc={test_m['accuracy']:.4f}")

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_name = name
            best_test_preds = test_preds
            if hasattr(model, "predict_proba"):
                best_probs = model.predict_proba(x_te)
                best_classes = list(model.classes_)
            else:
                best_probs, best_classes = None, None

    # Export TF-IDF Logistic Regression feature weights for Explainable AI
    explanations = extract_top_features(models["tfidf_logreg"])
    (args.out_dir / "explainability_top_features.json").write_text(
        json.dumps(explanations, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if args.with_embeddings:
        emb_clf, emb_va, emb_te, emb_probs = train_embedding_baseline(x_tr, y_tr, x_va, x_te, seed=args.seed)
        val_m = compute_metrics(y_va, emb_va)
        test_m = compute_metrics(y_te, emb_te)
        summary["multilingual_minilm_logreg"] = {
            "val": {k: v for k, v in val_m.items() if k != "text_report"},
            "test": {k: v for k, v in test_m.items() if k != "text_report"},
        }
        save_confusion_matrix_plot(
            test_m["confusion_matrix"],
            LABEL_ORDER,
            args.out_dir / "cm_multilingual_minilm_logreg.png",
            title=f"Multilingual MiniLM (Test Macro F1={test_m['macro_f1']:.3f})",
        )
        joblib.dump(emb_clf, args.model_dir / "multilingual_minilm_logreg.joblib")
        print(f"[multilingual_minilm_logreg] Val Macro-F1={val_m['macro_f1']:.4f} | Test Macro-F1={test_m['macro_f1']:.4f}")
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_name = "multilingual_minilm_logreg"
            best_test_preds = emb_te
            best_probs = emb_probs
            best_classes = list(emb_clf.classes_)

    save_metrics_json(summary, args.out_dir / "baseline_metrics.json")
    if best_test_preds is not None:
        export_submission(test_df["id"], best_test_preds, args.out_dir / "test_predictions.csv")
        export_error_analysis(test_df, best_test_preds, best_probs, best_classes, args.out_dir / "error_analysis.csv")
        print(f"Best model by Val Macro-F1: {best_name} ({best_val_f1:.4f}) -> saved predictions & error analysis.")


if __name__ == "__main__":
    main()
