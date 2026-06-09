# Deployment Notes

The app is structured for Streamlit and can be deployed to HuggingFace Spaces or
another Streamlit-compatible host.

## Required Local Artifacts

The following files are required for the current app experience:

```text
models/logistic_regression.joblib
models/tfidf_vectorizer.joblib
models/xgboost.joblib
models/xgboost_tfidf_vectorizer.joblib
reports/model_comparison.csv
```

Model artifacts are intentionally ignored by Git. For hosted deployment, upload
the trained artifacts through the hosting platform's file storage or rebuild them
during the deployment process.

## HuggingFace Spaces

Create a new Space with:

```text
SDK: Streamlit
App file: app.py
Python: 3.11
```

Then push the repository to the Space remote after the required model artifacts
are available to the app runtime.

## Local Run

```bash
python -m pip install -r requirements.txt
python -m src.preprocess
python -m src.train_logistic_regression
python -m src.train_xgboost
streamlit run app.py
```
