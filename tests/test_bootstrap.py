"""Bootstrap checks for project structure and raw Kaggle datasets."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_FIGURES_DIR,
    SUBMISSIONS_DIR,
)


def test_project_directories_exist() -> None:
    expected = [
        PROJECT_ROOT / "notebooks",
        PROJECT_ROOT / "src" / "titanic",
        REPORTS_FIGURES_DIR,
        PROJECT_ROOT / "tests",
    ]
    for directory in expected:
        assert directory.is_dir(), f"Missing tracked directory: {directory}"


@pytest.mark.dataset
def test_local_workspace_directories_exist() -> None:
    expected = [
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        MODELS_DIR,
        SUBMISSIONS_DIR,
    ]
    for directory in expected:
        assert directory.is_dir(), f"Missing local workspace directory: {directory}"


@pytest.mark.dataset
def test_raw_datasets_contract() -> None:
    train_path = DATA_RAW_DIR / "train.csv"
    test_path = DATA_RAW_DIR / "test.csv"
    submission_path = DATA_RAW_DIR / "gender_submission.csv"

    assert train_path.is_file()
    assert test_path.is_file()
    assert submission_path.is_file()

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    submission_df = pd.read_csv(submission_path)

    assert "Survived" in train_df.columns
    assert "Survived" not in test_df.columns
    assert list(submission_df.columns) == ["PassengerId", "Survived"]
    assert submission_df["PassengerId"].equals(test_df["PassengerId"])
