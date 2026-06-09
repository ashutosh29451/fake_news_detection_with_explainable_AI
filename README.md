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

## Current Results

The classical models have been trained locally on processed WELFake splits.
Processed data is generated from the raw CSV, empty articles are removed, and
duplicate combined articles are dropped before splitting.

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC | Train Rows | Test Rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression + TF-IDF | 0.9497 | 0.9461 | 0.9428 | 0.9444 | 0.9883 | 50,900 | 12,726 |
| XGBoost + TF-IDF | 0.9493 | 0.9446 | 0.9450 | 0.9448 | 0.9902 | 50,900 | 12,726 |

BiLSTM and DistilBERT training scripts are implemented, but their training runs
are pending local installation of TensorFlow and the transformer stack.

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
- Reusable preprocessing implemented.
- EDA notebook added.
- Logistic Regression and XGBoost trained.
- Shared evaluation helpers added.
- BiLSTM and DistilBERT training pipelines added.
- Classical and transformer explainability helpers added.
- Streamlit app created with prediction, uncertainty, model metrics, and local
  explanation support.

## Usage

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Prepare WELFake splits:

```bash
python -m src.preprocess
```

Train classical models:

```bash
python -m src.train_logistic_regression
python -m src.train_xgboost
```

Run the app:

```bash
streamlit run app.py
```

Optional deep learning dependencies:

```bash
python -m pip install tensorflow
python -m pip install transformers torch
```

Train deep learning models:

```bash
python -m src.train_bilstm
python -m src.train_distilbert
```

## Limitations

- Results currently measure WELFake-only performance, not cross-dataset
  generalization.
- Raw datasets, processed splits, and model artifacts are intentionally excluded
  from Git.
- BiLSTM and DistilBERT scripts are compile-tested, but full training is pending
  because TensorFlow and Transformers are not installed in the active
  environment.
- FakeNewsNet social-context features and LIAR multi-class labels are outside
  this WELFake-only implementation.
