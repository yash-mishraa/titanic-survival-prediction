"""Tests for Milestone 4 nested cross-validation, outer-fold isolation, and FarePerPerson."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic.data import RANDOM_STATE, load_training_data, split_raw_features_target
from titanic.evaluation import build_cv_splitter
from titanic.features import FarePerPersonExtractor
from titanic.model_selection import (
    INNER_N_SPLITS,
    INNER_RANDOM_STATE,
    CandidateSearchSpec,
    build_candidate_search_specs,
    evaluate_nested_cv_candidate,
    evaluate_nested_model_family_selection,
    get_e7_spec,
    select_candidate_by_inner_cv,
)


def test_fare_per_person_extractor_and_clone() -> None:
    df = pd.DataFrame(
        {
            "Fare": [100.0, 30.0, np.nan, -10.0],
            "SibSp": [1, 0, 1, 0],
            "Parch": [2, 0, 0, 0],
        },
        index=[5, 6, 7, 8],
    )
    ext = clone(FarePerPersonExtractor())
    out = ext.fit_transform(df)
    assert out.index.equals(df.index)
    assert out.loc[5, "FarePerPerson"] == pytest.approx(25.0)
    assert out.loc[6, "FarePerPerson"] == pytest.approx(30.0)
    assert np.isnan(out.loc[7, "FarePerPerson"])
    assert np.isnan(out.loc[8, "FarePerPerson"])


def _assert_nested_cv_oof_and_clone(X: pd.DataFrame, y: pd.Series, n_outer: int, n_inner: int) -> None:
    outer_splits = list(build_cv_splitter(n_splits=n_outer, random_state=RANDOM_STATE).split(X, y))
    inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=INNER_RANDOM_STATE)

    lr_cand = next(c for c in build_candidate_search_specs(RANDOM_STATE) if c.name == "Logistic Regression")
    e7_spec = get_e7_spec()

    run1 = evaluate_nested_cv_candidate(lr_cand, e7_spec, X, y, outer_splits, inner_cv, RANDOM_STATE)
    run2 = evaluate_nested_cv_candidate(lr_cand, e7_spec, X, y, outer_splits, inner_cv, RANDOM_STATE)

    assert len(run1["outer_fold_accuracies"]) == n_outer
    assert len(run1["inner_scores_per_fold"]) == n_outer
    assert len(run1["oof_predictions"]) == len(y)
    assert set(np.unique(run1["oof_predictions"])).issubset({0, 1})
    assert np.all((run1["oof_probabilities"] >= 0.0) & (run1["oof_probabilities"] <= 1.0))

    assert np.allclose(run1["outer_fold_accuracies"], run2["outer_fold_accuracies"])
    assert np.array_equal(run1["oof_predictions"], run2["oof_predictions"])
    assert np.allclose(run1["oof_probabilities"], run2["oof_probabilities"])

    # Verify selected pipeline is clone-compatible
    fit_n = min(100, len(X) - 10)
    cloned_best = clone(run1["fitted_estimators"][0]).fit(X.iloc[:fit_n], y.iloc[:fit_n])
    assert cloned_best.predict(X.iloc[fit_n : fit_n + 10]).shape == (10,)


def test_synthetic_nested_cv_oof_coverage_and_reproducibility() -> None:
    n_rows = 48
    rng = np.random.default_rng(RANDOM_STATE)
    raw_df = pd.DataFrame(
        {
            "PassengerId": np.arange(1, n_rows + 1),
            "Survived": np.tile([0, 1], n_rows // 2),
            "Pclass": rng.choice([1, 2, 3], size=n_rows),
            "Name": [f"Person, {'Mrs' if i % 2 == 0 else 'Mr'}. {i}" for i in range(n_rows)],
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n_rows)],
            "Age": np.where(np.arange(n_rows) % 5 == 0, np.nan, rng.uniform(8, 60, size=n_rows)),
            "SibSp": rng.integers(0, 3, size=n_rows),
            "Parch": rng.integers(0, 2, size=n_rows),
            "Ticket": [f"T{i}" for i in range(n_rows)],
            "Fare": rng.uniform(10, 100, size=n_rows),
            "Cabin": [np.nan] * n_rows,
            "Embarked": rng.choice(["S", "C", "Q"], size=n_rows),
        }
    )
    X, y = split_raw_features_target(raw_df)
    _assert_nested_cv_oof_and_clone(X, y, n_outer=3, n_inner=2)


@pytest.mark.dataset
def test_nested_cv_oof_coverage_and_reproducibility() -> None:
    raw_df = load_training_data()
    X, y = split_raw_features_target(raw_df)
    _assert_nested_cv_oof_and_clone(X, y, n_outer=5, n_inner=INNER_N_SPLITS)


def test_no_outer_validation_data_enters_inner_model_selection() -> None:
    """Changing outer validation features/labels must not alter inner CV selection or fitted model."""
    n_train = 24
    n_val = 12
    train_block = pd.DataFrame(
        {
            "Pclass": [1, 3] * (n_train // 2),
            "Name": [f"Person, {'Mrs' if i % 2 == 0 else 'Mr'}. {i}" for i in range(n_train)],
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n_train)],
            "Age": [28.0 if i % 4 != 0 else np.nan for i in range(n_train)],
            "SibSp": [0 if i % 3 == 0 else 1 for i in range(n_train)],
            "Parch": [0] * n_train,
            "Ticket": [f"T{i}" for i in range(n_train)],
            "Fare": [50.0 if i % 2 == 0 else 10.0 for i in range(n_train)],
            "Cabin": [np.nan] * n_train,
            "Embarked": ["S"] * n_train,
        }
    )
    y_train = pd.Series([1 if i % 2 == 0 else 0 for i in range(n_train)])

    val_normal = pd.DataFrame(
        {
            "Pclass": [2] * n_val,
            "Name": [f"Val, Mr. {i}" for i in range(n_val)],
            "Sex": ["male"] * n_val,
            "Age": [30.0] * n_val,
            "SibSp": [0] * n_val,
            "Parch": [0] * n_val,
            "Ticket": [f"V{i}" for i in range(n_val)],
            "Fare": [15.0] * n_val,
            "Cabin": [np.nan] * n_val,
            "Embarked": ["S"] * n_val,
        }
    )
    y_val_normal = pd.Series([0, 1] * (n_val // 2))

    val_extreme = val_normal.copy()
    val_extreme["Age"] = 99999.0
    val_extreme["Fare"] = 999999.0
    val_extreme["Embarked"] = "Z_UNSEEN"
    y_val_extreme = pd.Series([1, 0] * (n_val // 2))

    X_a = pd.concat([train_block, val_normal], ignore_index=True)
    y_a = pd.concat([y_train, y_val_normal], ignore_index=True)
    X_b = pd.concat([train_block, val_extreme], ignore_index=True)
    y_b = pd.concat([y_train, y_val_extreme], ignore_index=True)

    outer_splits = [
        (np.arange(n_train), np.arange(n_train, n_train + n_val)),
        (np.arange(n_train, n_train + n_val), np.arange(n_train)),
    ]
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=INNER_RANDOM_STATE)
    lr_cand = next(c for c in build_candidate_search_specs(RANDOM_STATE) if c.name == "Logistic Regression")
    e7_spec = get_e7_spec()

    res_a = evaluate_nested_cv_candidate(lr_cand, e7_spec, X_a, y_a, outer_splits, inner_cv, RANDOM_STATE)
    res_b = evaluate_nested_cv_candidate(lr_cand, e7_spec, X_b, y_b, outer_splits, inner_cv, RANDOM_STATE)

    # Outer fold 0 used train_block to fit inner CV and select params -> must be identical!
    assert res_a["inner_scores_per_fold"][0] == pytest.approx(res_b["inner_scores_per_fold"][0])
    assert res_a["best_params_per_fold"][0] == res_b["best_params_per_fold"][0]
    probe_probs_a = res_a["fitted_estimators"][0].predict_proba(train_block.iloc[:5])[:, 1]
    probe_probs_b = res_b["fitted_estimators"][0].predict_proba(train_block.iloc[:5])[:, 1]
    assert np.allclose(probe_probs_a, probe_probs_b)


def test_candidate_selection_ignores_outer_scores() -> None:
    cand_a = {"name": "A", "mean_inner_accuracy": 0.84, "std_inner_accuracy": 0.01, "mean_outer_accuracy": 0.80}
    cand_b = {"name": "B", "mean_inner_accuracy": 0.82, "std_inner_accuracy": 0.01, "mean_outer_accuracy": 0.88}
    assert select_candidate_by_inner_cv([cand_a, cand_b])["name"] == "A"


class _InstrumentedThresholdClassifier(BaseEstimator, ClassifierMixin):
    """Classifier that records fitted sample counts and predicts based on a threshold parameter."""

    def __init__(self, target_match: int = 1, on_fit=None) -> None:
        self.target_match = target_match
        self.on_fit = on_fit

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_InstrumentedThresholdClassifier":
        self.classes_ = np.array([0, 1])
        self.n_fit_samples_ = len(y)
        if self.on_fit is not None:
            self.on_fit(len(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.target_match, dtype=int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = np.zeros((len(X), 2), dtype=float)
        probs[:, self.target_match] = 0.9
        probs[:, 1 - self.target_match] = 0.1
        return probs


def test_experiment_b_performs_independent_per_fold_selection_and_full_train_refit() -> None:
    """Verify Experiment B picks differing families per fold, refits on outer train, and isolates val."""
    # Construct 50-row dataset where outer fold 0..2 train has majority 1, fold 3..4 train has majority 0
    # by placing explicit class balance in folds:
    # We use 5 explicit outer splits on 25 rows (5 per fold):
    # Folds 0, 2, 4 have 5 zeros in val -> outer train has 15 ones / 10 zeros -> FamilyOne wins inner CV!
    # Folds 1, 3 have 5 ones in val -> outer train has 10 ones / 15 zeros -> FamilyZero wins inner CV!
    n_rows = 30
    # 6 rows per fold:
    # Fold 0 val (0..5): 6 zeros -> train has 12 ones, 12? Wait: make 18 ones and 12 zeros?
    # Better: make folds 0, 2, 4 val all 0s (6 zeros each -> 18 zeros? No: 4 zeros + 2 ones in folds 0,2,4?):
    # Let's make 5 folds of 6 rows each:
    # Fold 0: [0,0,0,0,0,1] (sum=1) -> train sum = total_ones - 1
    # Fold 1: [1,1,1,1,1,0] (sum=5) -> train sum = total_ones - 5
    # With total = 15 ones, 15 zeros:
    # Fold 0, 2, 4 have [0,0,0,0,0,1] (3 ones), Fold 1, 3 have [1,1,1,1,1,1]? (12 ones -> total 15!)
    # Check:
    #   Fold 0,2,4 val has 1 one, 5 zeros -> outer train has 14 ones, 10 zeros (majority=1 -> FamilyOne wins!)
    #   Fold 1,3   val has 6 ones, 0 zeros -> outer train has 9 ones, 15 zeros (majority=0 -> FamilyZero wins!)
    y_vals = (
        [0, 0, 0, 0, 0, 1]
        + [1, 1, 1, 1, 1, 1]
        + [0, 0, 0, 0, 0, 1]
        + [1, 1, 1, 1, 1, 1]
        + [0, 0, 0, 0, 0, 1]
    )
    X_df = pd.DataFrame(
        {
            "Pclass": [1] * n_rows,
            "Name": [f"Person, Mr. {i}" for i in range(n_rows)],
            "Sex": ["male"] * n_rows,
            "Age": [30.0] * n_rows,
            "SibSp": [0] * n_rows,
            "Parch": [0] * n_rows,
            "Ticket": [f"T{i}" for i in range(n_rows)],
            "Fare": [10.0] * n_rows,
            "Cabin": [np.nan] * n_rows,
            "Embarked": ["S"] * n_rows,
        }
    )
    y_ser = pd.Series(y_vals)

    all_idx = np.arange(n_rows)
    outer_splits = [
        (np.setdiff1d(all_idx, np.arange(k * 6, (k + 1) * 6)), np.arange(k * 6, (k + 1) * 6))
        for k in range(5)
    ]
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=INNER_RANDOM_STATE)

    fit_sizes_one: list[int] = []
    fit_sizes_zero: list[int] = []
    candidates = [
        CandidateSearchSpec(
            name="FamilyOne",
            scale_numeric=False,
            estimator=_InstrumentedThresholdClassifier(on_fit=lambda n: fit_sizes_one.append(n)),
            search_type="grid",
            param_space={"classifier__target_match": [1]},
            n_configs=1,
            space_size=1,
        ),
        CandidateSearchSpec(
            name="FamilyZero",
            scale_numeric=False,
            estimator=_InstrumentedThresholdClassifier(on_fit=lambda n: fit_sizes_zero.append(n)),
            search_type="grid",
            param_space={"classifier__target_match": [0]},
            n_configs=1,
            space_size=1,
        ),
    ]

    res1 = evaluate_nested_model_family_selection(
        candidates=candidates,
        feature_spec=get_e7_spec(),
        X=X_df,
        y=y_ser,
        outer_splits=outer_splits,
        inner_cv=inner_cv,
        random_state=RANDOM_STATE,
    )
    res2 = evaluate_nested_model_family_selection(
        candidates=candidates,
        feature_spec=get_e7_spec(),
        X=X_df,
        y=y_ser,
        outer_splits=outer_splits,
        inner_cv=inner_cv,
        random_state=RANDOM_STATE,
    )

    selected_families = [r["selected_family"] for r in res1["per_fold_selections"]]
    assert selected_families == ["FamilyOne", "FamilyZero", "FamilyOne", "FamilyZero", "FamilyOne"]
    assert len(res1["outer_fold_accuracies"]) == 5
    assert len(res1["oof_predictions"]) == n_rows
    # Every fit only ever received <= 24 (outer train size), never 30; and final refits received 24.
    assert max(fit_sizes_one + fit_sizes_zero) == 24
    assert fit_sizes_one.count(24) == 10  # 5 outer folds x 2 runs, refit on full outer train
    assert fit_sizes_zero.count(24) == 10
    # Reproducibility check
    assert [r["selected_family"] for r in res2["per_fold_selections"]] == selected_families
    assert np.array_equal(res1["oof_predictions"], res2["oof_predictions"])

    # Verify incomplete/overlapping splits are rejected
    with pytest.raises(ValueError, match="overlap"):
        evaluate_nested_model_family_selection(
            candidates, get_e7_spec(), X_df, y_ser, [outer_splits[0], outer_splits[0]], inner_cv
        )
    with pytest.raises(ValueError, match="Experiment B"):
        evaluate_nested_model_family_selection(
            candidates, get_e7_spec(), X_df, y_ser, [outer_splits[0]], inner_cv
        )


def test_experiment_b_isolates_outer_validation_labels_from_family_selection() -> None:
    """Changing outer validation labels must not affect which family or params are selected."""
    n_train, n_val = 24, 12
    train_block = pd.DataFrame(
        {
            "Pclass": [1, 3] * (n_train // 2),
            "Name": [f"Person, {'Mrs' if i % 2 == 0 else 'Mr'}. {i}" for i in range(n_train)],
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n_train)],
            "Age": [28.0 if i % 4 != 0 else np.nan for i in range(n_train)],
            "SibSp": [0 if i % 3 == 0 else 1 for i in range(n_train)],
            "Parch": [0] * n_train,
            "Ticket": [f"T{i}" for i in range(n_train)],
            "Fare": [50.0 if i % 2 == 0 else 10.0 for i in range(n_train)],
            "Cabin": [np.nan] * n_train,
            "Embarked": ["S"] * n_train,
        }
    )
    y_train = pd.Series([1 if i % 2 == 0 else 0 for i in range(n_train)])
    val_block = train_block.iloc[:n_val].copy()
    val_block["Age"] = 99999.0

    X_full = pd.concat([train_block, val_block], ignore_index=True)
    y_a = pd.concat([y_train, pd.Series([0, 1] * (n_val // 2))], ignore_index=True)
    y_b = pd.concat([y_train, pd.Series([1, 0] * (n_val // 2))], ignore_index=True)

    outer_splits = [
        (np.arange(n_train), np.arange(n_train, n_train + n_val)),
        (np.arange(n_train, n_train + n_val), np.arange(n_train)),
    ]
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=INNER_RANDOM_STATE)
    cands = [
        c for c in build_candidate_search_specs(RANDOM_STATE) if c.name in ("Logistic Regression", "SVM (RBF)")
    ]

    res_a = evaluate_nested_model_family_selection(cands, get_e7_spec(), X_full, y_a, outer_splits, inner_cv)
    res_b = evaluate_nested_model_family_selection(cands, get_e7_spec(), X_full, y_b, outer_splits, inner_cv)

    assert res_a["per_fold_selections"][0]["selected_family"] == res_b["per_fold_selections"][0]["selected_family"]
    assert res_a["per_fold_selections"][0]["selected_params"] == res_b["per_fold_selections"][0]["selected_params"]
    assert res_a["per_fold_selections"][0]["inner_accuracy"] == pytest.approx(
        res_b["per_fold_selections"][0]["inner_accuracy"]
    )
