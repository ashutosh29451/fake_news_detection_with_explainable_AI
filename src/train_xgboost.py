"""Train an XGBoost classifier with TF-IDF features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from src.preprocess import (
    LABEL_COLUMN,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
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


def train_xgboost(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    max_features: int = 30000,
    n_estimators: int = 100,
    max_depth: int = 6,
    learning_rate: float = 0.1,
) -> tuple[XGBClassifier, TfidfVectorizer, dict]:
    """Train XGBoost on TF-IDF features."""
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    x_train = vectorizer.fit_transform(train_df["clean_text"])
    x_test = vectorizer.transform(test_df["clean_text"])

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    model.fit(x_train, train_df[LABEL_COLUMN])

    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    metrics = calculate_metrics(test_df[LABEL_COLUMN], y_pred, y_proba)
    metrics["model"] = "XGBoost + TF-IDF"
    metrics["max_features"] = max_features
    metrics["n_estimators"] = n_estimators
    metrics["max_depth"] = max_depth
    metrics["learning_rate"] = learning_rate
    metrics["train_rows"] = int(len(train_df))
    metrics["test_rows"] = int(len(test_df))

    return model, vectorizer, metrics


def save_outputs(
    model: XGBClassifier,
    vectorizer: TfidfVectorizer,
    metrics: dict,
    *,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Persist model artifacts and metrics."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, models_dir / "xgboost.joblib")
    joblib.dump(vectorizer, models_dir / "xgboost_tfidf_vectorizer.joblib")

    with open(reports_dir / "xgboost_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost classifier.")
    parser.add_argument("--max-features", type=int, default=30000)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_df, test_df = load_or_create_splits()
    model, vectorizer, metrics = train_xgboost(
        train_df,
        test_df,
        max_features=args.max_features,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
    )
    save_outputs(model, vectorizer, metrics)

    print("XGBoost + TF-IDF")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"Saved model artifacts to: {MODELS_DIR}")
    print(f"Saved metrics to: {REPORTS_DIR / 'xgboost_metrics.json'}")


if __name__ == "__main__":
    main()
