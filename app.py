"""Streamlit app for fake news detection."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.explain import (
    explain_with_lime,
    load_logistic_artifacts,
    load_xgboost_artifacts,
    predict_with_uncertainty,
    top_tfidf_features,
)
from src.preprocess import PROJECT_ROOT


REPORTS_DIR = PROJECT_ROOT / "reports"


MODEL_LOADERS = {
    "Logistic Regression": load_logistic_artifacts,
    "XGBoost": load_xgboost_artifacts,
}


st.set_page_config(page_title="Fake News Detector", layout="wide")


@st.cache_resource
def load_model_artifacts(model_name: str):
    """Load selected model artifacts."""
    return MODEL_LOADERS[model_name]()


@st.cache_data
def load_model_comparison() -> pd.DataFrame | None:
    """Load comparison metrics if they exist."""
    path = REPORTS_DIR / "model_comparison.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def render_prediction(result: dict) -> None:
    """Render prediction metrics."""
    label = result["label"]
    probability_real = result["probability_real"]
    probability_fake = result["probability_fake"]

    st.metric("Prediction", label)
    st.progress(probability_real, text=f"Real probability: {probability_real:.1%}")
    st.progress(probability_fake, text=f"Fake probability: {probability_fake:.1%}")
    if label == "REAL":
        st.success(result["confidence"])
    elif label == "FAKE":
        st.error(result["confidence"])
    else:
        st.warning(result["confidence"])


def main() -> None:
    st.title("Fake News Detector with Explainable AI")

    with st.sidebar:
        model_name = st.selectbox("Model", list(MODEL_LOADERS.keys()))
        threshold_low = st.slider("Fake threshold", 0.05, 0.50, 0.35, 0.05)
        threshold_high = st.slider("Real threshold", 0.50, 0.95, 0.65, 0.05)
        show_lime = st.checkbox("LIME", value=True)

    article = st.text_area("Article text", height=260)
    analyze = st.button("Analyze", type="primary")

    metrics_df = load_model_comparison()
    if metrics_df is not None:
        with st.expander("Model metrics", expanded=False):
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    if not analyze:
        return

    if not article.strip():
        st.warning("Article text is required.")
        return

    try:
        model, vectorizer = load_model_artifacts(model_name)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    result = predict_with_uncertainty(
        article,
        model,
        vectorizer,
        threshold_low=threshold_low,
        threshold_high=threshold_high,
    )

    left, right = st.columns([1, 1])
    with left:
        render_prediction(result)
    with right:
        st.json(result)

    st.subheader("Global Signals")
    try:
        features_df = top_tfidf_features(model, vectorizer, top_n=20)
        st.dataframe(features_df, use_container_width=True, hide_index=True)
    except ValueError as exc:
        st.info(str(exc))

    if show_lime:
        st.subheader("Local Explanation")
        try:
            explanation = explain_with_lime(article, model, vectorizer, num_features=12)
            components.html(explanation.as_html(), height=520, scrolling=True)
        except ModuleNotFoundError as exc:
            st.warning(str(exc))


if __name__ == "__main__":
    main()
