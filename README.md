# Fake News Detection with Explainable AI

An end-to-end fake news classification project built around the WELFake dataset.
The goal is not only to predict whether an article is fake or real, but also to
explain why the model made that prediction.

## Project Scope

This project will use WELFake as the single source dataset for the full
implementation. The original guide mentions additional datasets such as LIAR,
ISOT, and FakeNewsNet, but those are treated as future extensions. Keeping the
first version focused on WELFake lets the project go deep on modeling,
explainability, evaluation, and deployment without mixing dataset formats.

## Dataset

Expected raw file:

```text
data/raw/WELFake_Dataset.csv
```

Expected columns:

```text
Unnamed: 0, title, text, label
```

Label meaning:

```text
0 = Fake
1 = Real
```

The modeling input will combine `title` and `text` into a single article field.
Raw and processed datasets are intentionally ignored by Git.

## Approach

The project will be built as a model ladder:

1. Logistic Regression with TF-IDF
2. XGBoost with TF-IDF
3. BiLSTM with tokenized sequences and optional GloVe embeddings
4. DistilBERT fine-tuning

Each model adds a different lesson: simple baselines, stronger classical ML,
sequence modeling, and transformer-based NLP.

## Explainability Plan

The explainability layer will include:

- ELI5 for Logistic Regression feature weights
- SHAP for tree-model feature importance and local explanations
- LIME for per-article text explanations
- Integrated Gradients for transformer attribution
- BertViz for transformer attention visualization

The Streamlit app will expose prediction confidence, uncertainty flags, and at
least one local explanation for a pasted article.

## Commit Schedule

The work is intentionally split into small commits so each step can be reviewed
cleanly.

1. `Initial commit`
   Project scaffold, folder structure, `.gitignore`, and dependency manifest.

2. `docs: add project roadmap`
   README case-study outline, WELFake-only scope, model ladder, XAI plan, and
   implementation commit schedule.

3. `feat: add data loading and preprocessing`
   Reusable preprocessing code for loading WELFake, combining title/text,
   cleaning text, handling missing rows, removing duplicates, and saving
   processed train/test splits.

4. `notebook: add exploratory data analysis`
   EDA notebook with label balance, missing values, duplicates, article length
   distributions, class-specific word frequencies, and visualizations.

5. `feat: train logistic regression baseline`
   TF-IDF vectorization, Logistic Regression training, evaluation, and artifact
   saving.

6. `feat: add xgboost classifier`
   XGBoost training on TF-IDF features, evaluation, and comparison against the
   baseline.

7. `feat: add evaluation utilities`
   Shared metrics code for accuracy, precision, recall, F1, AUC, confusion
   matrix, and model comparison tables.

8. `feat: add bilstm training pipeline`
   Tokenization, sequence padding, BiLSTM model, callbacks, and saved neural
   model artifacts.

9. `feat: add distilbert fine tuning`
   DistilBERT tokenizer/model setup, fine-tuning script or notebook, and
   transformer evaluation.

10. `feat: add classical explainability`
    ELI5, SHAP, and LIME utilities for Logistic Regression and XGBoost.

11. `feat: add transformer explainability`
    Integrated Gradients and BertViz support for DistilBERT.

12. `feat: build streamlit app`
    App shell with article input, model selector, prediction result, confidence
    score, and uncertainty badge.

13. `feat: add explanations to streamlit app`
    LIME explanation rendering, SHAP summary display, and improved model output
    presentation.

14. `docs: add results and usage guide`
    Final README updates with real metrics, screenshots, installation steps,
    usage examples, limitations, and future work.

15. `chore: add deployment configuration`
    HuggingFace Spaces or Streamlit deployment configuration and final cleanup.

## Current Status

- Project scaffold created.
- WELFake dataset placed locally in `data/raw/`.
- Raw data is not committed to Git.
- Next step: implement reusable data loading and preprocessing.
