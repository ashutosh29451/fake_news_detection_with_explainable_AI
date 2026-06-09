"""Shared evaluation helpers for fake news classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.preprocess import PROJECT_ROOT


REPORTS_DIR = PROJECT_ROOT / "reports"
CLASS_NAMES = ["Fake", "Real"]


def calculate_binary_metrics(y_true, y_pred, y_proba) -> dict[str, Any]:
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
            target_names=CLASS_NAMES,
            output_dict=True,
        ),
    }


def save_metrics(metrics: dict[str, Any], filename: str, reports_dir: Path = REPORTS_DIR) -> Path:
    """Save a metrics dictionary as JSON and return the output path."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_path = reports_dir / filename
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return output_path


def load_metrics(path: str | Path) -> dict[str, Any]:
    """Load a metrics JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summarize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Create one flat row suitable for a model comparison table."""
    return {
        "model": metrics.get("model", "Unknown"),
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": metrics.get("f1"),
        "auc_roc": metrics.get("auc_roc"),
        "train_rows": metrics.get("train_rows"),
        "test_rows": metrics.get("test_rows"),
    }


def build_comparison_table(report_paths: list[str | Path]) -> pd.DataFrame:
    """Build a comparison table from one or more metrics JSON files."""
    rows = [summarize_metrics(load_metrics(path)) for path in report_paths]
    return pd.DataFrame(rows)


def save_comparison_table(
    report_paths: list[str | Path],
    output_path: str | Path = REPORTS_DIR / "model_comparison.csv",
) -> Path:
    """Save the model comparison table as a CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_df = build_comparison_table(report_paths)
    comparison_df.to_csv(output_path, index=False)
    return output_path
