"""Explainability and uncertainty helpers for fake news predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.preprocess import PROJECT_ROOT, clean_text


MODELS_DIR = PROJECT_ROOT / "models"


def load_joblib_artifact(path: str | Path) -> Any:
    """Load a joblib artifact from disk."""
    return joblib.load(Path(path))


def load_logistic_artifacts(models_dir: str | Path = MODELS_DIR) -> tuple[Any, Any]:
    """Load Logistic Regression and its TF-IDF vectorizer."""
    models_dir = Path(models_dir)
    model = load_joblib_artifact(models_dir / "logistic_regression.joblib")
    vectorizer = load_joblib_artifact(models_dir / "tfidf_vectorizer.joblib")
    return model, vectorizer


def load_xgboost_artifacts(models_dir: str | Path = MODELS_DIR) -> tuple[Any, Any]:
    """Load XGBoost and its TF-IDF vectorizer."""
    models_dir = Path(models_dir)
    model = load_joblib_artifact(models_dir / "xgboost.joblib")
    vectorizer = load_joblib_artifact(models_dir / "xgboost_tfidf_vectorizer.joblib")
    return model, vectorizer


def predict_proba_texts(texts: list[str], model: Any, vectorizer: Any) -> np.ndarray:
    """Predict class probabilities for raw article strings."""
    cleaned = [clean_text(text) for text in texts]
    features = vectorizer.transform(cleaned)
    return model.predict_proba(features)


def predict_with_uncertainty(
    text: str,
    model: Any,
    vectorizer: Any,
    *,
    threshold_low: float = 0.35,
    threshold_high: float = 0.65,
) -> dict[str, Any]:
    """Return label, probability, and uncertainty status for one article."""
    probability_real = float(predict_proba_texts([text], model, vectorizer)[0][1])

    if probability_real >= threshold_high:
        label = "REAL"
        confidence = "High"
        needs_review = False
    elif probability_real <= threshold_low:
        label = "FAKE"
        confidence = "High"
        needs_review = False
    else:
        label = "UNCERTAIN"
        confidence = "Low - manual review recommended"
        needs_review = True

    return {
        "label": label,
        "probability_real": probability_real,
        "probability_fake": 1.0 - probability_real,
        "confidence": confidence,
        "needs_review": needs_review,
    }


def explain_with_lime(
    text: str,
    model: Any,
    vectorizer: Any,
    *,
    num_features: int = 15,
    num_samples: int = 1000,
) -> Any:
    """Create a LIME text explanation for one article."""
    try:
        from lime.lime_text import LimeTextExplainer
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "LIME is required for this explanation. Install it with "
            "`python -m pip install lime`."
        ) from exc

    explainer = LimeTextExplainer(class_names=["Fake", "Real"])
    return explainer.explain_instance(
        text,
        lambda values: predict_proba_texts(values, model, vectorizer),
        num_features=num_features,
        num_samples=num_samples,
    )


def explain_logistic_weights(model: Any, vectorizer: Any, *, top: int = 20) -> Any:
    """Return ELI5 global feature weights for Logistic Regression."""
    try:
        import eli5
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "ELI5 is required for this explanation. Install it with "
            "`python -m pip install eli5`."
        ) from exc

    return eli5.show_weights(model, vec=vectorizer, top=top)


def explain_logistic_prediction(text: str, model: Any, vectorizer: Any) -> Any:
    """Return an ELI5 local prediction explanation for Logistic Regression."""
    try:
        import eli5
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "ELI5 is required for this explanation. Install it with "
            "`python -m pip install eli5`."
        ) from exc

    return eli5.show_prediction(model, clean_text(text), vec=vectorizer)


def shap_tree_explainer(model: Any) -> Any:
    """Create a SHAP TreeExplainer for tree-based models."""
    try:
        import shap
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "SHAP is required for this explanation. Install it with "
            "`python -m pip install shap`."
        ) from exc

    return shap.TreeExplainer(model)


def calculate_shap_values(model: Any, features: Any) -> Any:
    """Calculate SHAP values for vectorized examples."""
    explainer = shap_tree_explainer(model)
    return explainer.shap_values(features)


def top_tfidf_features(model: Any, vectorizer: Any, *, top_n: int = 20) -> pd.DataFrame:
    """Return influential TF-IDF features for a fitted model."""
    feature_names = np.array(vectorizer.get_feature_names_out())

    if hasattr(model, "coef_"):
        weights = model.coef_[0]
        order = np.argsort(np.abs(weights))[::-1][:top_n]
        return pd.DataFrame(
            {
                "feature": feature_names[order],
                "importance": weights[order],
                "direction": np.where(weights[order] >= 0, "Real", "Fake"),
            }
        )

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        order = np.argsort(importances)[::-1][:top_n]
        return pd.DataFrame(
            {
                "feature": feature_names[order],
                "importance": importances[order],
                "direction": "Model importance",
            }
        )

    raise ValueError("Model does not expose coefficients or feature importances.")
