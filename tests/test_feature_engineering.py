"""Comprehensive tests for Milestone 3 feature transformers and leakage prevention."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic.ablation import build_ablation_specs
from titanic.data import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    load_training_data,
    split_raw_features_target,
)
from titanic.evaluation import build_cv_splitter, evaluate_model_cv
from titanic.features import (
    CabinFeatureExtractor,
    ConditionalAgeImputer,
    FamilyFeatureExtractor,
    FareFeatureExtractor,
    TicketGroupSizeTransformer,
    TicketPrefixExtractor,
    TitleExtractor,
)
from titanic.preprocessing import build_baseline_models, build_engineered_pipeline


def _make_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Pclass": [1, 3, 2, 1, 3, 2],
            "Name": [
                "Braund, Mr. Owen Harris",
                "Cumings, Mlle. Florence",
                "Heikkinen, Mme. Laina",
                "MasterTest, Master. John",
                "Noble, the Countess. Lucy",
                "UnknownTitle, Archduke. Alex",
            ],
            "Sex": ["male", "female", "female", "male", "female", "male"],
            "Age": [22.0, 38.0, np.nan, 4.0, np.nan, np.nan],
            "SibSp": [0, 1, 1, 3, 0, 2],
            "Parch": [0, 0, 2, 1, 0, 2],
            "Ticket": ["A/5 21171", "PC 17599", "STON/O2. 3101282", "373450", "PC 17599", np.nan],
            "Fare": [7.25, 71.2833, 0.0, np.nan, -5.0, 15.0],
            "Cabin": ["C85", "F G73", np.nan, "", "   ", "E12"],
            "Embarked": ["S", "C", "S", "Q", "C", "S"],
        },
        index=[10, 20, 30, 40, 50, 60],
    )


def test_title_extraction_grouping_and_unseen_handling() -> None:
    df = _make_raw_df()
    # Add missing Name edge case
    df.loc[70] = [3, np.nan, "male", 25.0, 0, 0, "12345", 8.0, np.nan, "S"]
    out = TitleExtractor().fit_transform(df)

    assert list(out["Title"]) == ["Mr", "Mlle", "Mme", "Master", "the Countess", "Archduke", "Unknown"]
    assert list(out["TitleGroup"]) == ["Mr", "Miss", "Mrs", "Master", "Rare", "Rare", "Rare"]
    assert out.index.equals(df.index)


def test_family_features_and_boundaries() -> None:
    df = _make_raw_df()
    out = FamilyFeatureExtractor().fit_transform(df)

    # SibSp + Parch + 1: [1, 2, 4, 5, 1, 5]
    assert list(out["FamilySize"]) == [1, 2, 4, 5, 1, 5]
    assert list(out["IsAlone"]) == [1, 0, 0, 0, 1, 0]
    assert list(out["FamilySizeGroup"]) == ["Solo", "Small", "Small", "Large", "Solo", "Large"]
    assert out.index.equals(df.index)


def test_cabin_deck_extraction_and_missing_handling() -> None:
    df = _make_raw_df()
    out = CabinFeatureExtractor().fit_transform(df)

    assert list(out["HasCabin"]) == [1, 1, 0, 0, 0, 1]
    assert list(out["CabinDeck"]) == ["C", "F", "Missing", "Missing", "Missing", "E"]
    assert out.index.equals(df.index)


def test_log_fare_safe_computation() -> None:
    df = _make_raw_df()
    out = FareFeatureExtractor().fit_transform(df)

    assert out.loc[10, "LogFare"] == pytest.approx(np.log1p(7.25))
    assert out.loc[30, "LogFare"] == pytest.approx(0.0)
    assert np.isnan(out.loc[40, "LogFare"])
    assert np.isnan(out.loc[50, "LogFare"])
    assert out.index.equals(df.index)


def test_ticket_prefix_normalization_and_rare_folding() -> None:
    train_df = pd.DataFrame(
        {
            "Ticket": [
                "A/5 21171",
                "A/5. 21172",
                "PC 17599",
                "PC 17600",
                "373450",
                "373451",
                "STON/O2. 3101282",
            ]
        }
    )
    val_df = pd.DataFrame({"Ticket": ["A/5 999", "PC 888", "NEW/PFX 1", "111", np.nan]})

    extractor = TicketPrefixExtractor(min_count=2).fit(train_df)
    tr_out = extractor.transform(train_df)
    val_out = extractor.transform(val_df)

    assert list(tr_out["TicketPrefix"]) == ["A5", "A5", "PC", "PC", "NUMERIC", "NUMERIC", "RARE"]
    assert list(val_out["TicketPrefix"]) == ["A5", "PC", "RARE", "NUMERIC", "RARE"]


def test_ticket_group_size_fold_isolation() -> None:
    train_df = pd.DataFrame({"Ticket": ["PC 17599", "pc   17599", "12345"]})
    # Validation has 3 copies of an unseen ticket ("UNSEEN 99") and 1 copy of "PC 17599" + NaN.
    # Validation frequencies must NOT leak into transform().
    val_df = pd.DataFrame({"Ticket": ["PC 17599", "UNSEEN 99", "UNSEEN 99", "UNSEEN 99", np.nan]})

    transformer = TicketGroupSizeTransformer(unseen_value=1).fit(train_df)
    val_out = transformer.transform(val_df)

    assert list(val_out["TicketGroupSize"]) == [2, 1, 1, 1, 1]


def test_conditional_age_imputer_hierarchy_preserves_observed_and_avoids_leakage() -> None:
    train_df = pd.DataFrame(
        {
            "TitleGroup": ["Mr", "Mr", "Mr", "Miss", "Rare"],
            "Pclass": [1, 1, 2, 3, 1],
            "Age": [40.0, 50.0, 30.0, 20.0, 60.0],  # global median = 40.0
        }
    )
    # Validation contains extreme observed ages (999.0) and missing values testing every fallback tier:
    # row 0: observed (12.0) -> preserved untouched
    # row 1: (Mr, 1) missing -> group median = 45.0
    # row 2: (Mr, 3) missing (no (Mr, 3) in train) -> TitleGroup 'Mr' fallback median = 40.0
    # row 3: (Mrs, 3) missing (unseen TitleGroup 'Mrs', seen Pclass 3) -> Pclass 3 fallback = 20.0
    # row 4: (Mrs, 99) missing (unseen TitleGroup and unseen Pclass) -> global median = 40.0
    # row 5: observed outlier (999.0) -> must not alter learned medians above
    val_df = pd.DataFrame(
        {
            "TitleGroup": ["Mr", "Mr", "Mr", "Mrs", "Mrs", "Mr"],
            "Pclass": [1, 1, 3, 3, 99, 1],
            "Age": [12.0, np.nan, np.nan, np.nan, np.nan, 999.0],
        },
        index=[101, 102, 103, 104, 105, 106],
    )

    imputer = ConditionalAgeImputer().fit(train_df)
    out = imputer.transform(val_df)

    assert out.index.equals(val_df.index)
    assert list(out["Age"]) == [12.0, 45.0, 40.0, 20.0, 40.0, 999.0]
    assert np.isnan(val_df.loc[102, "Age"])  # input DataFrame not mutated


def test_all_custom_transformers_are_clone_compatible_and_preserve_dataframes() -> None:
    df = TitleExtractor().fit_transform(_make_raw_df())
    transformers = [
        TitleExtractor(),
        FamilyFeatureExtractor(),
        CabinFeatureExtractor(),
        FareFeatureExtractor(),
        TicketPrefixExtractor(min_count=1),
        TicketGroupSizeTransformer(),
        ConditionalAgeImputer(),
    ]
    for est in transformers:
        cloned = clone(est)
        out = cloned.fit_transform(df)
        assert isinstance(out, pd.DataFrame)
        assert out.index.equals(df.index)
        for col in df.columns:
            assert col in out.columns


def _assert_engineered_pipelines_and_e0_equivalence(raw_df: pd.DataFrame) -> None:
    X, y = split_raw_features_target(raw_df)
    assert "Survived" not in X.columns
    assert "PassengerId" not in X.columns

    cv = build_cv_splitter(n_splits=5, random_state=RANDOM_STATE)
    splits = list(cv.split(X, y))

    # Verify E5 and E7 produce zero NaNs or Infs in transformed feature matrices
    specs = {s.code: s for s in build_ablation_specs()}
    for code in ("E5", "E7"):
        spec = specs[code]
        pipe = build_engineered_pipeline(
            feature_steps=spec.feature_steps,
            numerical_features=spec.numerical_features,
            categorical_features=spec.categorical_features,
            classifier=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            scale_numeric=True,
        )
        tr_idx, val_idx = splits[0]
        fitted = clone(pipe).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        X_val_transformed = fitted[:-1].transform(X.iloc[val_idx])
        assert np.isfinite(X_val_transformed).all()

    # Verify E0 reproduces Milestone 2 Logistic Regression baseline exactly
    e0 = specs["E0"]
    e0_lr = build_engineered_pipeline(
        feature_steps=e0.feature_steps,
        numerical_features=e0.numerical_features,
        categorical_features=e0.categorical_features,
        classifier=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        scale_numeric=True,
    )
    e0_res = evaluate_model_cv("E0 LR", e0_lr, X, y, splits)

    X_base = raw_df[list(NUMERICAL_FEATURES + CATEGORICAL_FEATURES)].copy()
    m2_lr = build_baseline_models(random_state=RANDOM_STATE)["Logistic Regression"]
    m2_res = evaluate_model_cv("M2 LR", m2_lr, X_base, y, splits)

    assert np.allclose(e0_res["fold_accuracies"], m2_res["fold_accuracies"])
    assert np.array_equal(e0_res["oof_predictions"], m2_res["oof_predictions"])


def test_synthetic_engineered_pipelines_no_nans_and_reproduce_e0_baseline() -> None:
    n_rows = 40
    rng = np.random.default_rng(RANDOM_STATE)
    titles = ["Mr", "Mrs", "Miss", "Master", "Dr"]
    raw_df = pd.DataFrame(
        {
            "PassengerId": np.arange(1, n_rows + 1),
            "Survived": np.tile([0, 1], n_rows // 2),
            "Pclass": rng.choice([1, 2, 3], size=n_rows),
            "Name": [f"Person, {titles[i % len(titles)]}. {i}" for i in range(n_rows)],
            "Sex": rng.choice(["male", "female"], size=n_rows),
            "Age": np.where(np.arange(n_rows) % 4 == 0, np.nan, rng.uniform(4, 65, size=n_rows)),
            "SibSp": rng.integers(0, 3, size=n_rows),
            "Parch": rng.integers(0, 2, size=n_rows),
            "Ticket": [f"PC {1000 + (i % 7)}" for i in range(n_rows)],
            "Fare": np.where(np.arange(n_rows) == 0, np.nan, rng.uniform(7, 120, size=n_rows)),
            "Cabin": [None if i % 2 == 0 else f"C{i}" for i in range(n_rows)],
            "Embarked": [None if i == 1 else val for i, val in enumerate(rng.choice(["S", "C", "Q"], size=n_rows))],
        }
    )
    _assert_engineered_pipelines_and_e0_equivalence(raw_df)


@pytest.mark.dataset
def test_engineered_pipelines_no_nans_no_target_access_and_reproduce_e0_baseline() -> None:
    _assert_engineered_pipelines_and_e0_equivalence(load_training_data())
