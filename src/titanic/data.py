"""Dataset loading and baseline feature/target separation."""

from pathlib import Path
from typing import Optional

import pandas as pd

from titanic import DATA_RAW_DIR

RANDOM_STATE = 42
TARGET_COLUMN = "Survived"
NUMERICAL_FEATURES = ("Age", "SibSp", "Parch", "Fare")
CATEGORICAL_FEATURES = ("Pclass", "Sex", "Embarked")
BASELINE_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
RAW_FEATURE_COLUMNS = (
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
)
EXCLUDED_COLUMNS = ("PassengerId", "Name", "Ticket", "Cabin", "Survived")


def load_training_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw Titanic training dataset without modifying it."""
    csv_path = path if path is not None else DATA_RAW_DIR / "train.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {csv_path}")
    return pd.read_csv(csv_path)


def load_test_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw Titanic test dataset without modifying it."""
    csv_path = path if path is not None else DATA_RAW_DIR / "test.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Test dataset not found: {csv_path}")
    return pd.read_csv(csv_path)


def select_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select raw passenger predictor columns (excluding PassengerId and Survived)."""
    missing = [col for col in RAW_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[list(RAW_FEATURE_COLUMNS)].copy()


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select baseline predictor features and separate the binary Survived target."""
    required = list(BASELINE_FEATURES) + [TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X = df[list(BASELINE_FEATURES)].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def split_raw_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select raw passenger predictors (excluding PassengerId and Survived) and target."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing required columns: ['{TARGET_COLUMN}']")
    X = select_raw_features(df)
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y
