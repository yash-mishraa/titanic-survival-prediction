"""Tests for Milestone 10 generalization analysis and sampling-uncertainty utilities."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic.data import RANDOM_STATE
from titanic.generalization import (
    KAGGLE_PUBLIC_LEADERBOARD_SCORE,
    compute_predictor_distribution_comparison,
    evaluate_generalization,
    format_generalization_report,
    save_generalization_figures,
    wilson_confidence_interval,
)


def _make_synthetic_train_and_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(RANDOM_STATE)
    n_train, n_test = 48, 16
    train_df = pd.DataFrame(
        {
            "PassengerId": np.arange(1, n_train + 1),
            "Survived": np.tile([0, 1], n_train // 2),
            "Pclass": rng.choice([1, 2, 3], size=n_train),
            "Name": [f"Train, {'Mrs' if i % 2 == 0 else 'Mr'}. {i}" for i in range(n_train)],
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n_train)],
            "Age": np.where(np.arange(n_train) % 5 == 0, np.nan, rng.uniform(5, 65, size=n_train)),
            "SibSp": rng.integers(0, 3, size=n_train),
            "Parch": rng.integers(0, 2, size=n_train),
            "Ticket": [f"T{i}" for i in range(n_train)],
            "Fare": rng.uniform(7, 120, size=n_train),
            "Cabin": [None if i % 2 == 0 else f"C{i}" for i in range(n_train)],
            "Embarked": rng.choice(["S", "C", "Q"], size=n_train),
        }
    )
    test_df = pd.DataFrame(
        {
            "PassengerId": np.arange(1001, 1001 + n_test),
            "Pclass": rng.choice([1, 2, 3], size=n_test),
            "Name": [f"Test, {'Miss' if i % 2 == 0 else 'Mr'}. {i}" for i in range(n_test)],
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n_test)],
            "Age": np.where(np.arange(n_test) % 4 == 0, np.nan, rng.uniform(5, 65, size=n_test)),
            "SibSp": rng.integers(0, 3, size=n_test),
            "Parch": rng.integers(0, 2, size=n_test),
            "Ticket": [f"NT{i}" for i in range(n_test)],
            "Fare": [np.nan if i == 0 else float(20 + i) for i in range(n_test)],
            "Cabin": [None] * n_test,
            "Embarked": rng.choice(["S", "C", "Q"], size=n_test),
        }
    )
    return train_df, test_df


def test_wilson_confidence_interval_bounds_and_validation() -> None:
    low, high = wilson_confidence_interval(743, 891)
    assert 0.80 < low < (743 / 891) < high < 0.86

    with pytest.raises(ValueError, match="n_obs"):
        wilson_confidence_interval(0, 0)
    with pytest.raises(ValueError, match="successes"):
        wilson_confidence_interval(11, 10)


def test_predictor_distribution_comparison_works_without_test_labels() -> None:
    train_df, test_df = _make_synthetic_train_and_test()
    assert "Survived" not in test_df.columns
    dist_df = compute_predictor_distribution_comparison(train_df, test_df)

    assert not dist_df.empty
    assert np.allclose(dist_df["Diff_Pct_Pts"], dist_df["Test_Pct"] - dist_df["Train_Pct"])
    fare_missing = dist_df[(dist_df["Group"] == "Missingness") & (dist_df["Category"] == "Fare Missing")].iloc[0]
    assert fare_missing["Train_Count"] == 0
    assert fare_missing["Test_Count"] == 1


def test_evaluate_generalization_synthetic_and_figures(tmp_path: Path) -> None:
    train_df, test_df = _make_synthetic_train_and_test()
    analysis = evaluate_generalization(
        train_df=train_df,
        test_df=test_df,
        kaggle_public_score=KAGGLE_PUBLIC_LEADERBOARD_SCORE,
        artifacts_dir=tmp_path,
    )
    assert analysis["n_train"] == len(train_df)
    assert analysis["n_test"] == len(test_df)
    assert len(analysis["fold_table_df"]) == 5
    assert len(analysis["uncertainty_df"]) == 3
    assert list(analysis["uncertainty_df"]["Status"]) == ["Observed", "Illustrative", "Illustrative"]
    assert analysis["svm_fold_sem"] == pytest.approx(
        analysis["svm_result"]["std_outer_accuracy"] / np.sqrt(5)
    )
    assert "TitleGroup" in analysis["error_tables"]

    figs = save_generalization_figures(analysis, figures_dir=tmp_path)
    assert len(figs) == 2
    for path in figs:
        assert path.is_file() and path.stat().st_size > 0

    report = format_generalization_report(analysis)
    assert "77.511%" in report
    assert "82.83%" in report
