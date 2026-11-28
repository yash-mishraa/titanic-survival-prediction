"""Tests for Milestone 2 preprocessing, CV evaluation, reproducibility, and leakage prevention."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic.data import (
    BASELINE_FEATURES,
    EXCLUDED_COLUMNS,
    RANDOM_STATE,
    load_training_data,
    split_features_target,
)
from titanic.evaluation import build_cv_splitter, evaluate_model_cv, evaluate_models_cv
from titanic.preprocessing import build_baseline_models, build_baseline_preprocessor


def _make_sample_df(n_rows: int = 30) -> pd.DataFrame:
    """Create a deterministic synthetic Titanic-like DataFrame for unit tests."""
    rng = np.random.default_rng(RANDOM_STATE)
    return pd.DataFrame(
        {
            "PassengerId": np.arange(1, n_rows + 1),
            "Survived": np.tile([0, 1], n_rows // 2 + 1)[:n_rows],
            "Pclass": rng.choice([1, 2, 3], size=n_rows),
            "Name": [f"Person, Mr. {i}" for i in range(n_rows)],
            "Sex": rng.choice(["male", "female"], size=n_rows),
            "Age": np.where(np.arange(n_rows) % 5 == 0, np.nan, rng.uniform(5, 65, size=n_rows)),
            "SibSp": rng.integers(0, 3, size=n_rows),
            "Parch": rng.integers(0, 2, size=n_rows),
            "Ticket": [f"T-{100 + i}" for i in range(n_rows)],
            "Fare": np.where(np.arange(n_rows) == 0, np.nan, rng.uniform(7, 120, size=n_rows)),
            "Cabin": [None if i % 2 == 0 else f"C{i}" for i in range(n_rows)],
            "Embarked": [np.nan if i == 1 else val for i, val in enumerate(rng.choice(["S", "C", "Q"], size=n_rows))],
        }
    )


def test_feature_selection_excludes_non_baseline_columns_and_separates_target() -> None:
    df = _make_sample_df()
    X, y = split_features_target(df)

    assert list(X.columns) == list(BASELINE_FEATURES)
    for excluded in EXCLUDED_COLUMNS:
        assert excluded not in X.columns

    assert y.name == "Survived"
    assert len(X) == len(y) == len(df)
    assert set(y.unique()).issubset({0, 1})


def test_preprocessing_handles_missing_values_and_unseen_categories() -> None:
    train_df = _make_sample_df(20)
    X_train, y_train = split_features_target(train_df)

    # Ensure unseen category in validation/inference data
    X_unseen = X_train.iloc[:4].copy()
    X_unseen.loc[X_unseen.index[0], "Embarked"] = "Z_UNSEEN"
    X_unseen.loc[X_unseen.index[1], "Sex"] = "unknown_sex"
    X_unseen.loc[X_unseen.index[2], "Age"] = np.nan
    X_unseen.loc[X_unseen.index[3], "Fare"] = np.nan

    preprocessor = build_baseline_preprocessor(scale_numeric=True)
    transformed_train = preprocessor.fit_transform(X_train, y_train)
    transformed_unseen = preprocessor.transform(X_unseen)

    assert not np.isnan(transformed_train).any()
    assert not np.isnan(transformed_unseen).any()
    assert transformed_unseen.shape[1] == transformed_train.shape[1]


def test_preprocessing_pipeline_fits_and_predicts() -> None:
    df = _make_sample_df(24)
    X, y = split_features_target(df)

    pipe = Pipeline(
        [
            ("preprocessor", build_baseline_preprocessor(scale_numeric=True)),
            ("classifier", LogisticRegression(max_iter=500, random_state=RANDOM_STATE)),
        ]
    )
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert preds.shape == (len(X),)
    assert set(np.unique(preds)).issubset({0, 1})


def _assert_five_fold_cv_reproducible(X: pd.DataFrame, y: pd.Series) -> None:
    cv = build_cv_splitter(n_splits=5, random_state=RANDOM_STATE)

    run1 = evaluate_models_cv(X, y, build_baseline_models(random_state=RANDOM_STATE), cv)
    run2 = evaluate_models_cv(X, y, build_baseline_models(random_state=RANDOM_STATE), cv)

    assert len(run1) == 4
    for r1, r2 in zip(run1, run2):
        assert len(r1["fold_accuracies"]) == 5
        assert len(r1["oof_predictions"]) == len(y)
        assert set(np.unique(r1["oof_predictions"])).issubset({0, 1})
        assert np.allclose(r1["fold_accuracies"], r2["fold_accuracies"])
        assert np.array_equal(r1["oof_predictions"], r2["oof_predictions"])


def test_synthetic_cv_produces_five_folds_one_oof_per_row_and_is_reproducible() -> None:
    df = _make_sample_df(50)
    X, y = split_features_target(df)
    _assert_five_fold_cv_reproducible(X, y)


@pytest.mark.dataset
def test_cv_produces_five_folds_one_oof_per_row_and_is_reproducible() -> None:
    df = load_training_data()
    X, y = split_features_target(df)
    _assert_five_fold_cv_reproducible(X, y)


def test_evaluate_model_cv_rejects_incomplete_or_overlapping_splits() -> None:
    df = _make_sample_df(12)
    X, y = split_features_target(df)
    pipe = build_baseline_models(random_state=RANDOM_STATE)["Dummy (Most Frequent)"]

    overlapping_splits = [
        (np.array([2, 3, 4, 5]), np.array([0, 1, 2])),
        (np.array([0, 1, 6, 7]), np.array([2, 3, 4])),
    ]
    with pytest.raises(ValueError, match="overlap"):
        evaluate_model_cv("Dummy", pipe, X, y, overlapping_splits)

    incomplete_splits = [
        (np.array([2, 3, 4, 5]), np.array([0, 1])),
    ]
    with pytest.raises(ValueError, match="out-of-fold"):
        evaluate_model_cv("Dummy", pipe, X, y, incomplete_splits)


class _RecordingClassifier(BaseEstimator, ClassifierMixin):
    """Test double that forwards preprocessed validation matrices to a callback."""

    def __init__(self, on_predict=None) -> None:
        self.on_predict = on_predict

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_RecordingClassifier":
        self.classes_ = np.unique(y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.on_predict is not None:
            self.on_predict(X.copy())
        return np.zeros(len(X), dtype=int)


def test_no_validation_data_leaks_into_fold_preprocessing() -> None:
    """Verify imputer median/mode and scaler stats are learned strictly from train folds."""
    # Rows 0..3: training block with known Age=[10, 10, 20, 20] (median=15, mean=15, std=5)
    #            and Fare=[20, 20, 40, 40] (median=30, mean=30, std=10), Embarked='S'.
    # Rows 4..7: validation block with extreme outliers (Age=10000, Fare=50000, Embarked='Q')
    #            plus a missing-value row (Age=NaN, Fare=NaN, Embarked=None).
    controlled = pd.DataFrame(
        {
            "Age": [10.0, 10.0, 20.0, 20.0, 10000.0, 10000.0, 10000.0, np.nan],
            "SibSp": [0, 0, 0, 0, 0, 0, 0, 0],
            "Parch": [0, 0, 0, 0, 0, 0, 0, 0],
            "Fare": [20.0, 20.0, 40.0, 40.0, 50000.0, 50000.0, 50000.0, np.nan],
            "Pclass": [1, 1, 1, 1, 3, 3, 3, 3],
            "Sex": ["male", "male", "male", "male", "female", "female", "female", "female"],
            "Embarked": ["S", "S", "S", "S", "Q", "Q", "Q", np.nan],
        }
    )
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])

    captured_unscaled: list[np.ndarray] = []
    pipe_unscaled = Pipeline(
        [
            ("preprocessor", build_baseline_preprocessor(scale_numeric=False)),
            ("classifier", _RecordingClassifier(on_predict=lambda x: captured_unscaled.append(x))),
        ]
    )

    captured_scaled: list[np.ndarray] = []
    pipe_scaled = Pipeline(
        [
            ("preprocessor", build_baseline_preprocessor(scale_numeric=True)),
            ("classifier", _RecordingClassifier(on_predict=lambda x: captured_scaled.append(x))),
        ]
    )

    splits = [
        (np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])),
        (np.array([4, 5, 6, 7]), np.array([0, 1, 2, 3])),
    ]
    evaluate_model_cv("SpyUnscaled", pipe_unscaled, controlled, y, splits)
    evaluate_model_cv("SpyScaled", pipe_scaled, controlled, y, splits)

    # First fold evaluated validation rows [4, 5, 6, 7] using ONLY train rows [0, 1, 2, 3].
    val_unscaled = captured_unscaled[0]
    missing_unscaled = val_unscaled[3]
    # Numerical columns are [Age, SibSp, Parch, Fare] -> indices 0 and 3 must use train medians (15.0, 30.0),
    # completely unaffected by the 10000.0 / 50000.0 validation outliers.
    assert missing_unscaled[0] == pytest.approx(15.0)
    assert missing_unscaled[3] == pytest.approx(30.0)
    # Train fold only saw Embarked='S' -> 1 one-hot column for Embarked ('S'), so missing Embarked -> 1.0,
    # whereas unseen validation Embarked='Q' -> 0.0 (not leaked into encoder categories).
    assert val_unscaled[0, -1] == pytest.approx(0.0)
    assert missing_unscaled[-1] == pytest.approx(1.0)

    # With scaling enabled, the missing validation row (imputed to train median = train mean)
    # must scale to 0.0, and outlier Age=10000 must scale using train stats ((10000 - 15) / 5 = 1997.0).
    val_scaled = captured_scaled[0]
    assert val_scaled[3, 0] == pytest.approx(0.0)
    assert val_scaled[3, 3] == pytest.approx(0.0)
    assert val_scaled[0, 0] == pytest.approx((10000.0 - 15.0) / 5.0)


def _assert_lr_numerical_stability_and_rf_reproducibility(X: pd.DataFrame, y: pd.Series) -> None:
    cv = build_cv_splitter(n_splits=5, random_state=RANDOM_STATE)
    splits = list(cv.split(X, y))

    lr_template = build_baseline_models(random_state=RANDOM_STATE)["Logistic Regression"]
    for tr_idx, val_idx in splits:
        fold_pipe = clone(lr_template)
        pre = fold_pipe.named_steps["preprocessor"]
        clf = fold_pipe.named_steps["classifier"]

        X_tr_t = pre.fit_transform(X.iloc[tr_idx], y.iloc[tr_idx])
        X_val_t = pre.transform(X.iloc[val_idx])
        assert np.isfinite(X_tr_t).all()
        assert np.isfinite(X_val_t).all()

        clf.fit(X_tr_t, y.iloc[tr_idx])
        assert int(clf.n_iter_[0]) < clf.max_iter
        assert np.isfinite(clf.coef_).all()
        assert np.isfinite(clf.intercept_).all()

        df_sklearn = clf.decision_function(X_val_t)
        df_exact = np.sum(X_val_t * clf.coef_[0], axis=1) + clf.intercept_[0]
        assert np.allclose(df_sklearn, df_exact, atol=1e-12, rtol=0.0)

        probs_sklearn = clf.predict_proba(X_val_t)[:, 1]
        probs_exact = 1.0 / (1.0 + np.exp(-df_exact))
        assert np.isfinite(probs_sklearn).all()
        assert np.allclose(probs_sklearn, probs_exact, atol=1e-12, rtol=0.0)

        preds = clf.predict(X_val_t)
        assert set(np.unique(preds)).issubset({0, 1})

    # Verify Random Forest results remain deterministic and unchanged across runs
    rf_run1 = evaluate_models_cv(
        X, y, {"Random Forest": build_baseline_models(RANDOM_STATE)["Random Forest"]}, cv
    )[0]
    rf_run2 = evaluate_models_cv(
        X, y, {"Random Forest": build_baseline_models(RANDOM_STATE)["Random Forest"]}, cv
    )[0]
    assert np.array_equal(rf_run1["oof_predictions"], rf_run2["oof_predictions"])
    assert rf_run1["mean_accuracy"] == pytest.approx(rf_run2["mean_accuracy"])


def test_synthetic_lr_numerical_stability_and_rf_reproducibility() -> None:
    """Verify BLAS-free LogisticRegression consistency and RF determinism on synthetic data."""
    df = _make_sample_df(50)
    X, y = split_features_target(df)
    _assert_lr_numerical_stability_and_rf_reproducibility(X, y)


@pytest.mark.dataset
def test_logistic_regression_numerical_stability_and_rf_reproducibility() -> None:
    """Verify LogisticRegression outputs match BLAS-free arithmetic and RF stays deterministic."""
    df = load_training_data()
    X, y = split_features_target(df)
    _assert_lr_numerical_stability_and_rf_reproducibility(X, y)
