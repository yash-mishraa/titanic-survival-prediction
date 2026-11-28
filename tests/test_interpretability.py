"""Tests for Milestone 10 permutation feature importance and interpretability workflow."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic.data import RANDOM_STATE, RAW_FEATURE_COLUMNS, split_raw_features_target
from titanic.evaluation import build_cv_splitter
from titanic.interpretability import (
    compute_cv_permutation_importance,
    compute_svm_outer_cv_permutation_importance,
    format_interpretability_report,
    save_interpretability_figures,
)
from titanic.model_selection import get_e7_spec
from titanic.preprocessing import build_engineered_pipeline


def _make_synthetic_titanic_df(n_rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    sex = ["female" if i % 2 == 0 else "male" for i in range(n_rows)]
    # Make Sex strongly informative, SibSp secondary, and include missing values
    survived = [1 if (s == "female" and (i % 6 != 0)) or (s == "male" and i % 8 == 1) else 0 for i, s in enumerate(sex)]
    return pd.DataFrame(
        {
            "PassengerId": np.arange(1, n_rows + 1),
            "Survived": survived,
            "Pclass": [1 if s == "female" else 3 for s in sex],
            "Name": [f"Person, {'Mrs' if s == 'female' else 'Mr'}. {i}" for i, s in enumerate(sex)],
            "Sex": sex,
            "Age": [np.nan if i % 5 == 0 else float(20 + (i % 30)) for i in range(n_rows)],
            "SibSp": [0 if i % 3 == 0 else 1 for i in range(n_rows)],
            "Parch": [0 if i % 4 else 1 for i in range(n_rows)],
            "Ticket": [f"T-{100 + i}" for i in range(n_rows)],
            "Fare": [np.nan if i == 0 else float(10 + (i % 5) * 15) for i in range(n_rows)],
            "Cabin": [None if i % 2 == 0 else f"C{i}" for i in range(n_rows)],
            "Embarked": [None if i == 1 else val for i, val in enumerate(rng.choice(["S", "C", "Q"], size=n_rows))],
        }
    )


def _fit_synthetic_e7_svms(X: pd.DataFrame, y: pd.Series, splits: list[tuple[np.ndarray, np.ndarray]]) -> list:
    spec = get_e7_spec()
    template = build_engineered_pipeline(
        feature_steps=spec.feature_steps,
        numerical_features=spec.numerical_features,
        categorical_features=spec.categorical_features,
        classifier=SVC(kernel="rbf", C=1.0, gamma=0.05, probability=True, random_state=RANDOM_STATE),
        scale_numeric=True,
    )
    return [clone(template).fit(X.iloc[tr], y.iloc[tr]) for tr, _ in splits]


def test_permutation_importance_structure_determinism_and_fold_aggregation() -> None:
    df = _make_synthetic_titanic_df(40)
    X, y = split_raw_features_target(df)
    splits = list(build_cv_splitter(n_splits=2, random_state=RANDOM_STATE).split(X, y))
    estimators = _fit_synthetic_e7_svms(X, y, splits)

    run1 = compute_cv_permutation_importance(
        fitted_estimators=estimators,
        X=X,
        y=y,
        splits=splits,
        feature_columns=RAW_FEATURE_COLUMNS,
        n_repeats=10,
        random_state=RANDOM_STATE,
    )
    run2 = compute_cv_permutation_importance(
        fitted_estimators=estimators,
        X=X,
        y=y,
        splits=splits,
        feature_columns=RAW_FEATURE_COLUMNS,
        n_repeats=10,
        random_state=RANDOM_STATE,
    )

    summary = run1["summary_df"]
    fold_df = run1["fold_df"]
    assert list(summary["Rank"]) == list(range(1, len(RAW_FEATURE_COLUMNS) + 1))
    assert set(summary["Feature"]) == set(RAW_FEATURE_COLUMNS)
    assert len(fold_df) == len(splits) * len(RAW_FEATURE_COLUMNS)
    assert run1["n_evaluated_rows"] == len(X)

    # Exact determinism across repeated runs with identical seed
    pd.testing.assert_frame_equal(summary, run2["summary_df"])
    pd.testing.assert_frame_equal(fold_df, run2["fold_df"])

    # Fold aggregation matches explicit Fold_1..Fold_K values
    for _, row in summary.iterrows():
        fold_vals = [row["Fold_1"], row["Fold_2"]]
        assert row["Mean_Importance"] == pytest.approx(float(np.mean(fold_vals)))
        assert row["Fold_Std"] == pytest.approx(float(np.std(fold_vals)))

    # Sex is strongly positive and dropped raw columns (Ticket, Cabin) are exact zero
    by_feat = summary.set_index("Feature")
    assert by_feat.loc["Sex", "Mean_Importance"] > 0.0
    assert by_feat.loc["Ticket", "Mean_Importance"] == 0.0
    assert by_feat.loc["Cabin", "Mean_Importance"] == 0.0
    assert bool(by_feat.loc["Ticket", "Used_In_E7"]) is False
    assert bool(by_feat.loc["Cabin", "Used_In_E7"]) is False


def test_permutation_importance_uses_only_heldout_validation_data_and_never_test_csv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_test_load(*args, **kwargs):
        raise AssertionError("Kaggle test data must never be accessed during interpretability analysis.")

    monkeypatch.setattr("titanic.data.load_test_data", _forbid_test_load)

    df = _make_synthetic_titanic_df(30)
    X, y = split_raw_features_target(df)
    X_snapshot = X.copy(deep=True)
    splits = [
        (np.arange(0, 15), np.arange(15, 30)),
        (np.arange(15, 30), np.arange(0, 15)),
    ]

    seen_indices_per_fold: list[set[int]] = [[], []]  # type: ignore[list-item]
    seen_indices_per_fold = [set(), set()]
    seen_columns: list[list[str]] = []

    class _SpyEstimator:
        def __init__(self, fold_slot: int) -> None:
            self.fold_slot = fold_slot

        def predict(self, X_eval: pd.DataFrame) -> np.ndarray:
            seen_indices_per_fold[self.fold_slot].update(X_eval.index.tolist())
            seen_columns.append(list(X_eval.columns))
            return np.zeros(len(X_eval), dtype=int)

    res = compute_cv_permutation_importance(
        fitted_estimators=[_SpyEstimator(0), _SpyEstimator(1)],
        X=X,
        y=y,
        splits=splits,
        feature_columns=RAW_FEATURE_COLUMNS,
        n_repeats=3,
        random_state=RANDOM_STATE,
    )
    assert res["n_evaluated_rows"] == 30
    assert seen_indices_per_fold[0] == set(range(15, 30))
    assert seen_indices_per_fold[1] == set(range(0, 15))
    assert all(cols == list(RAW_FEATURE_COLUMNS) for cols in seen_columns)
    pd.testing.assert_frame_equal(X, X_snapshot)


def test_permutation_importance_rejects_invalid_inputs() -> None:
    df = _make_synthetic_titanic_df(20)
    X, y = split_raw_features_target(df)
    splits = [(np.arange(0, 10), np.arange(10, 20))]
    est = _fit_synthetic_e7_svms(X, y, splits)

    with pytest.raises(ValueError, match="n_repeats"):
        compute_cv_permutation_importance(est, X, y, splits, n_repeats=0)

    with pytest.raises(ValueError, match="equal in length"):
        compute_cv_permutation_importance(est, X, y, splits * 2, n_repeats=2)

    with pytest.raises(ValueError, match="Missing required feature columns"):
        compute_cv_permutation_importance(est, X.drop(columns=["Sex"]), y, splits, n_repeats=2)

    bad_overlap = [(np.arange(0, 12), np.arange(10, 20))]
    with pytest.raises(ValueError, match="overlap"):
        compute_cv_permutation_importance(est, X, y, bad_overlap, n_repeats=2)


def test_interpretability_outputs_and_figures_render_on_synthetic(tmp_path: Path) -> None:
    df = _make_synthetic_titanic_df(48)
    X, y = split_raw_features_target(df)
    perm_res = compute_svm_outer_cv_permutation_importance(
        X=X,
        y=y,
        n_repeats=5,
        random_state=RANDOM_STATE,
    )
    figs = save_interpretability_figures(
        summary_df=perm_res["summary_df"],
        fold_df=perm_res["fold_df"],
        n_repeats=5,
        figures_dir=tmp_path,
    )
    assert len(figs) == 3
    for path in figs:
        assert path.is_file() and path.stat().st_size > 0

    report = format_interpretability_report(perm_res)
    assert "SHAP Evaluation Status (Omitted)" in report
    assert "TreeExplainer" in report
    for col in RAW_FEATURE_COLUMNS:
        assert col in report
