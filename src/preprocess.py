"""Preprocessing utilities for the WELFake dataset."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WELFake_Dataset.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

TEXT_COLUMNS = ("title", "text")
LABEL_COLUMN = "label"
RANDOM_STATE = 42


def load_welfake(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw WELFake CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find WELFake dataset at {path}. "
            "Place WELFake_Dataset.csv in data/raw/."
        )

    df = pd.read_csv(path)
    required_columns = {*TEXT_COLUMNS, LABEL_COLUMN}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"WELFake dataset is missing required columns: {missing}")

    return df


def combine_title_and_text(df: pd.DataFrame) -> pd.Series:
    """Combine title and article text into the single modeling input."""
    title = df["title"].fillna("").astype(str).str.strip()
    text = df["text"].fillna("").astype(str).str.strip()
    return (title + " " + text).str.strip()


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Normalize article text for classical NLP models."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not remove_stopwords:
        return text

    tokens = [token for token in text.split() if token not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


def prepare_welfake(
    df: pd.DataFrame,
    *,
    remove_duplicates: bool = True,
    remove_stopwords: bool = True,
) -> pd.DataFrame:
    """Create cleaned modeling columns from raw WELFake rows."""
    prepared = df.copy()
    prepared["article_text"] = combine_title_and_text(prepared)
    prepared = prepared[prepared["article_text"].str.len() > 0].copy()

    if remove_duplicates:
        prepared = prepared.drop_duplicates(subset=["article_text"]).copy()

    prepared["clean_text"] = prepared["article_text"].apply(
        lambda value: clean_text(value, remove_stopwords=remove_stopwords)
    )
    prepared = prepared[prepared["clean_text"].str.len() > 0].copy()

    prepared[LABEL_COLUMN] = prepared[LABEL_COLUMN].astype(int)
    return prepared[["article_text", "clean_text", LABEL_COLUMN]].reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a stratified train/test split."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[LABEL_COLUMN],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_processed_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path = PROCESSED_DATA_DIR,
) -> None:
    """Save train/test splits as CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "welfake_train.csv", index=False)
    test_df.to_csv(output_dir / "welfake_test.csv", index=False)


def build_processed_splits(
    raw_path: str | Path = RAW_DATA_PATH,
    *,
    test_size: float = 0.2,
    remove_duplicates: bool = True,
    remove_stopwords: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, clean, and split WELFake."""
    raw_df = load_welfake(raw_path)
    prepared_df = prepare_welfake(
        raw_df,
        remove_duplicates=remove_duplicates,
        remove_stopwords=remove_stopwords,
    )
    return split_dataset(prepared_df, test_size=test_size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare WELFake train/test splits.")
    parser.add_argument("--raw-path", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--keep-duplicates", action="store_true")
    parser.add_argument("--keep-stopwords", action="store_true")
    parser.add_argument("--sample-rows", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_df = load_welfake(args.raw_path)
    if args.sample_rows:
        raw_df = raw_df.head(args.sample_rows).copy()

    prepared_df = prepare_welfake(
        raw_df,
        remove_duplicates=not args.keep_duplicates,
        remove_stopwords=not args.keep_stopwords,
    )
    train_df, test_df = split_dataset(prepared_df, test_size=args.test_size)
    save_processed_splits(train_df, test_df, args.output_dir)

    print(f"Prepared rows: {len(prepared_df):,}")
    print(f"Train rows: {len(train_df):,}")
    print(f"Test rows: {len(test_df):,}")
    print(f"Saved files to: {args.output_dir}")


if __name__ == "__main__":
    main()
