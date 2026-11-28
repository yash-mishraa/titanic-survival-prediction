"""Leakage-free scikit-learn preprocessing pipelines and model builders."""

from typing import Sequence

from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from titanic.data import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, RANDOM_STATE


def build_column_transformer(
    numerical_features: Sequence[str] = NUMERICAL_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for explicit numerical and categorical columns."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), list(numerical_features)),
            ("cat", Pipeline(categorical_steps), list(categorical_features)),
        ],
        remainder="drop",
    )


def build_baseline_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build a ColumnTransformer for raw baseline features without fitting it."""
    return build_column_transformer(
        numerical_features=NUMERICAL_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        scale_numeric=scale_numeric,
    )


def build_engineered_pipeline(
    feature_steps: Sequence[tuple[str, BaseEstimator | TransformerMixin]],
    numerical_features: Sequence[str],
    categorical_features: Sequence[str],
    classifier: BaseEstimator | ClassifierMixin,
    scale_numeric: bool = True,
) -> Pipeline:
    """Assemble Raw -> Feature Engineering -> ColumnTransformer -> Classifier pipeline."""
    steps: list[tuple[str, object]] = []
    if feature_steps:
        steps.append(("features", Pipeline(list(feature_steps))))
    steps.append(
        (
            "preprocessor",
            build_column_transformer(
                numerical_features=numerical_features,
                categorical_features=categorical_features,
                scale_numeric=scale_numeric,
            ),
        )
    )
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def build_baseline_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Build unfitted baseline classification pipelines."""
    specs = [
        (
            "Dummy (Most Frequent)",
            False,
            DummyClassifier(strategy="most_frequent"),
        ),
        (
            "Logistic Regression",
            True,
            LogisticRegression(max_iter=1000, random_state=random_state),
        ),
        (
            "Decision Tree",
            False,
            DecisionTreeClassifier(random_state=random_state),
        ),
        (
            "Random Forest",
            False,
            RandomForestClassifier(n_estimators=200, random_state=random_state),
        ),
    ]
    return {
        name: Pipeline(
            [
                ("preprocessor", build_baseline_preprocessor(scale_numeric=scale_numeric)),
                ("classifier", estimator),
            ]
        )
        for name, scale_numeric, estimator in specs
    }
