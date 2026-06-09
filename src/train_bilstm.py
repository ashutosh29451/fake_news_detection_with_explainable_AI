"""Train a BiLSTM classifier for WELFake articles."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.evaluate import calculate_binary_metrics, save_metrics
from src.preprocess import LABEL_COLUMN, PROCESSED_DATA_DIR, PROJECT_ROOT


MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
TRAIN_PATH = PROCESSED_DATA_DIR / "welfake_train.csv"
TEST_PATH = PROCESSED_DATA_DIR / "welfake_test.csv"


def require_tensorflow():
    """Import TensorFlow lazily so the module is readable without it installed."""
    try:
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, LSTM
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        from tensorflow.keras.preprocessing.text import Tokenizer
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TensorFlow is required for BiLSTM training. Install it with "
            "`python -m pip install tensorflow` before running this script."
        ) from exc

    return {
        "Bidirectional": Bidirectional,
        "Dense": Dense,
        "Dropout": Dropout,
        "EarlyStopping": EarlyStopping,
        "Embedding": Embedding,
        "LSTM": LSTM,
        "ReduceLROnPlateau": ReduceLROnPlateau,
        "Sequential": Sequential,
        "Tokenizer": Tokenizer,
        "pad_sequences": pad_sequences,
    }


def load_splits(sample_rows: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed WELFake train/test splits."""
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "Processed WELFake splits are missing. Run `python -m src.preprocess` first."
        )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    if sample_rows:
        train_df = train_df.head(sample_rows).copy()
        test_df = test_df.head(max(1, sample_rows // 4)).copy()
    return train_df, test_df


def build_sequences(train_df, test_df, *, max_vocab: int, max_len: int, tf_modules: dict):
    """Fit tokenizer and convert text into padded integer sequences."""
    tokenizer = tf_modules["Tokenizer"](num_words=max_vocab, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_df["clean_text"])

    pad_sequences = tf_modules["pad_sequences"]
    x_train = pad_sequences(
        tokenizer.texts_to_sequences(train_df["clean_text"]),
        maxlen=max_len,
        padding="post",
        truncating="post",
    )
    x_test = pad_sequences(
        tokenizer.texts_to_sequences(test_df["clean_text"]),
        maxlen=max_len,
        padding="post",
        truncating="post",
    )
    return tokenizer, x_train, x_test


def build_bilstm_model(*, max_vocab: int, max_len: int, embed_dim: int, tf_modules: dict):
    """Create the BiLSTM architecture."""
    Sequential = tf_modules["Sequential"]
    Embedding = tf_modules["Embedding"]
    Bidirectional = tf_modules["Bidirectional"]
    LSTM = tf_modules["LSTM"]
    Dense = tf_modules["Dense"]
    Dropout = tf_modules["Dropout"]

    model = Sequential(
        [
            Embedding(input_dim=max_vocab, output_dim=embed_dim, input_length=max_len),
            Bidirectional(LSTM(128, return_sequences=True, dropout=0.3)),
            Bidirectional(LSTM(64, dropout=0.3)),
            Dense(64, activation="relu"),
            Dropout(0.4),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def train_bilstm(
    *,
    max_vocab: int = 50000,
    max_len: int = 512,
    embed_dim: int = 128,
    epochs: int = 5,
    batch_size: int = 64,
    sample_rows: int | None = None,
) -> tuple[object, object, dict]:
    """Train and evaluate the BiLSTM model."""
    tf_modules = require_tensorflow()
    train_df, test_df = load_splits(sample_rows)
    tokenizer, x_train, x_test = build_sequences(
        train_df,
        test_df,
        max_vocab=max_vocab,
        max_len=max_len,
        tf_modules=tf_modules,
    )
    model = build_bilstm_model(
        max_vocab=max_vocab,
        max_len=max_len,
        embed_dim=embed_dim,
        tf_modules=tf_modules,
    )

    callbacks = [
        tf_modules["EarlyStopping"](
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        tf_modules["ReduceLROnPlateau"](monitor="val_loss", factor=0.5, patience=2),
    ]
    model.fit(
        x_train,
        train_df[LABEL_COLUMN],
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=callbacks,
    )

    y_proba = model.predict(x_test).ravel()
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = calculate_binary_metrics(test_df[LABEL_COLUMN], y_pred, y_proba)
    metrics["model"] = "BiLSTM"
    metrics["max_vocab"] = max_vocab
    metrics["max_len"] = max_len
    metrics["embed_dim"] = embed_dim
    metrics["epochs"] = epochs
    metrics["batch_size"] = batch_size
    metrics["train_rows"] = int(len(train_df))
    metrics["test_rows"] = int(len(test_df))

    return model, tokenizer, metrics


def save_outputs(model, tokenizer, metrics: dict) -> None:
    """Persist BiLSTM artifacts and metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODELS_DIR / "bilstm.keras")
    joblib.dump(tokenizer, MODELS_DIR / "bilstm_tokenizer.joblib")
    save_metrics(metrics, "bilstm_metrics.json", REPORTS_DIR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BiLSTM classifier.")
    parser.add_argument("--max-vocab", type=int, default=50000)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sample-rows", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer, metrics = train_bilstm(
        max_vocab=args.max_vocab,
        max_len=args.max_len,
        embed_dim=args.embed_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        sample_rows=args.sample_rows,
    )
    save_outputs(model, tokenizer, metrics)

    print("BiLSTM")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"AUC-ROC: {metrics['auc_roc']:.4f}")


if __name__ == "__main__":
    main()
