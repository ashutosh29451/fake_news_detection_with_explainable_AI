"""Fine-tune DistilBERT for WELFake classification."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.evaluate import calculate_binary_metrics, save_metrics
from src.preprocess import LABEL_COLUMN, PROCESSED_DATA_DIR, PROJECT_ROOT, RANDOM_STATE


MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
TRAIN_PATH = PROCESSED_DATA_DIR / "welfake_train.csv"
TEST_PATH = PROCESSED_DATA_DIR / "welfake_test.csv"
MODEL_NAME = "distilbert-base-uncased"


def require_transformer_stack():
    """Import transformer dependencies lazily."""
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "DistilBERT training requires transformers and torch. Install them with "
            "`python -m pip install transformers torch` before running this script."
        ) from exc

    return {
        "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
        "AutoTokenizer": AutoTokenizer,
        "DataLoader": DataLoader,
        "Dataset": Dataset,
        "torch": torch,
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


def make_dataset_class(tf_stack: dict):
    """Create a torch Dataset class bound to the installed torch stack."""
    Dataset = tf_stack["Dataset"]
    torch = tf_stack["torch"]

    class NewsDataset(Dataset):
        def __init__(self, texts, labels, tokenizer, max_len: int):
            self.encodings = tokenizer(
                list(texts),
                truncation=True,
                padding=True,
                max_length=max_len,
            )
            self.labels = list(labels)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {
                key: torch.tensor(values[idx])
                for key, values in self.encodings.items()
            }
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    return NewsDataset


def evaluate_model(model, dataloader, torch) -> tuple[np.ndarray, np.ndarray]:
    """Run inference and return predicted labels and real-class probabilities."""
    model.eval()
    predictions = []
    probabilities = []

    with torch.no_grad():
        for batch in dataloader:
            batch = {key: value.to(model.device) for key, value in batch.items()}
            outputs = model(**batch)
            probs = torch.softmax(outputs.logits, dim=1)[:, 1]
            preds = torch.argmax(outputs.logits, dim=1)
            probabilities.extend(probs.cpu().numpy())
            predictions.extend(preds.cpu().numpy())

    return np.array(predictions), np.array(probabilities)


def train_distilbert(
    *,
    model_name: str = MODEL_NAME,
    max_len: int = 256,
    epochs: int = 2,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    sample_rows: int | None = None,
) -> tuple[object, object, dict]:
    """Fine-tune DistilBERT and return model, tokenizer, and metrics."""
    stack = require_transformer_stack()
    torch = stack["torch"]
    DataLoader = stack["DataLoader"]
    AutoTokenizer = stack["AutoTokenizer"]
    AutoModelForSequenceClassification = stack["AutoModelForSequenceClassification"]
    NewsDataset = make_dataset_class(stack)

    torch.manual_seed(RANDOM_STATE)
    train_df, test_df = load_splits(sample_rows)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_dataset = NewsDataset(
        train_df["article_text"],
        train_df[LABEL_COLUMN],
        tokenizer,
        max_len,
    )
    test_dataset = NewsDataset(
        test_df["article_text"],
        test_df[LABEL_COLUMN],
        tokenizer,
        max_len,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            outputs.loss.backward()
            optimizer.step()
            total_loss += outputs.loss.item()

        avg_loss = total_loss / max(1, len(train_loader))
        print(f"Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")

    y_pred, y_proba = evaluate_model(model, test_loader, torch)
    metrics = calculate_binary_metrics(test_df[LABEL_COLUMN], y_pred, y_proba)
    metrics["model"] = "DistilBERT"
    metrics["base_model"] = model_name
    metrics["max_len"] = max_len
    metrics["epochs"] = epochs
    metrics["batch_size"] = batch_size
    metrics["learning_rate"] = learning_rate
    metrics["train_rows"] = int(len(train_df))
    metrics["test_rows"] = int(len(test_df))

    return model, tokenizer, metrics


def save_outputs(model, tokenizer, metrics: dict) -> None:
    """Persist DistilBERT artifacts and metrics."""
    output_dir = MODELS_DIR / "distilbert"
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    save_metrics(metrics, "distilbert_metrics.json", REPORTS_DIR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT.")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--sample-rows", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer, metrics = train_distilbert(
        model_name=args.model_name,
        max_len=args.max_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        sample_rows=args.sample_rows,
    )
    save_outputs(model, tokenizer, metrics)

    print("DistilBERT")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"AUC-ROC: {metrics['auc_roc']:.4f}")


if __name__ == "__main__":
    main()
