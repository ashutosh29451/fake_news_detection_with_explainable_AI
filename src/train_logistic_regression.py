"""Train a Logistic Regression baseline with TF-IDF features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.preprocess import (
    LABEL_COLUMN,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    build_processed_splits,
    save_processed_splits,
)


MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
TRAIN_PATH = PROCESSED_DATA_DIR / "welfake_train.csv"
TEST_PATH = PROCESSED_DATA_DIR / "welfake_test.csv"


def load_or_create_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed splits, creating them from raw WELFake if needed."""
    if TRAIN_PATH.exists() and TEST_PATH.exists():
        return pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)

    train_df, test_df = build_processed_splits()
    save_processed_splits(train_df, test_df)
    return train_df, test_df


def calculate_metrics(y_true, y_pred, y_proba) -> dict:
    """Return serializable binary classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "auc_roc": roc_auc_score(y_true, y_proba),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=["Fake", "Real"],
            output_dict=True,
        ),
    }


def train_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    max_features: int = 50000,
) -> tuple[LogisticRegression, TfidfVectorizer, dict]:
    """Train the TF-IDF + Logistic Regression baseline."""
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    x_train = vectorizer.fit_transform(train_df["clean_text"])
    x_test = vectorizer.transform(test_df["clean_text"])

    model = LogisticRegression(max_iter=1000, C=1.0, n_jobs=-1)
    model.fit(x_train, train_df[LABEL_COLUMN])

    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    metrics = calculate_metrics(test_df[LABEL_COLUMN], y_pred, y_proba)
    metrics["model"] = "Logistic Regression + TF-IDF"
    metrics["max_features"] = max_features
    metrics["train_rows"] = int(len(train_df))
    metrics["test_rows"] = int(len(test_df))

    return model, vectorizer, metrics


def save_outputs(
    model: LogisticRegression,
    vectorizer: TfidfVectorizer,
    metrics: dict,
    *,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Persist model artifacts and metrics."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, models_dir / "logistic_regression.joblib")
    joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.joblib")

    with open(reports_dir / "logistic_regression_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Logistic Regression baseline.")
    parser.add_argument("--max-features", type=int, default=50000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_df, test_df = load_or_create_splits()
    model, vectorizer, metrics = train_baseline(
        train_df,
        test_df,
        max_features=args.max_features,
    )
    save_outputs(model, vectorizer, metrics)

    print("Logistic Regression + TF-IDF")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"Saved model artifacts to: {MODELS_DIR}")
    print(f"Saved metrics to: {REPORTS_DIR / 'logistic_regression_metrics.json'}")


if __name__ == "__main__":
    main()
