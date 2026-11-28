"""Tests for Milestone 5 final training, artifact serialization, and submission validation."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic import ARTIFACTS_DIR, DATA_RAW_DIR, SUBMISSIONS_DIR
from titanic.data import RANDOM_STATE, load_test_data, select_raw_features
from titanic.final_training import (
    CLASSIFICATION_RULE,
    FINAL_THRESHOLD,
    generate_submission,
    load_final_model,
    predict_classifications,
    save_final_artifacts,
    select_and_fit_final_model,
    validate_submission,
)
from titanic.model_selection import CandidateSearchSpec, get_e7_spec


def _make_synthetic_train_test() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    n_train = 36
    X_train = pd.DataFrame(
        {
            "Pclass": [1, 2, 3] * (n_train // 3),
            "Name": [f"Person, {'Mrs' if i % 2 == 0 else 'Mr'}. {i}" for i in range(n_train)],
            "Sex": ["female" if i % 2 == 0 else "male" for i in range(n_train)],
            "Age": [24.0 if i % 5 != 0 else np.nan for i in range(n_train)],
            "SibSp": [0 if i % 3 == 0 else 1 for i in range(n_train)],
            "Parch": [0] * n_train,
            "Ticket": [f"T{i}" for i in range(n_train)],
            "Fare": [60.0 if i % 2 == 0 else 8.5 for i in range(n_train)],
            "Cabin": [np.nan if i % 2 else f"C{i}" for i in range(n_train)],
            "Embarked": ["S", "C", "Q"] * (n_train // 3),
        }
    )
    y_train = pd.Series([1 if i % 2 == 0 else 0 for i in range(n_train)])

    test_df = pd.DataFrame(
        {
            "PassengerId": [1001, 1002, 1003, 1004],
            "Pclass": [1, 3, 2, 3],
            "Name": [
                "Test, Mrs. One",
                "Test, Mr. Two",
                "Test, Dona. UnseenTitle",
                "Test, Master. Four",
            ],
            "Sex": ["female", "male", "female", "male"],
            "Age": [31.0, np.nan, 40.0, 5.0],
            "SibSp": [0, 1, 0, 1],
            "Parch": [0, 0, 0, 1],
            "Ticket": ["NEW1", "NEW2", "NEW3", "NEW4"],
            "Fare": [80.0, np.nan, 15.0, 20.0],
            "Cabin": ["Z99", np.nan, np.nan, np.nan],
            "Embarked": ["C", "S", "Q", "S"],
        }
    )
    return X_train, y_train, test_df


def test_final_selection_artifact_reload_and_deterministic_submission(tmp_path: Path) -> None:
    X_train, y_train, test_df = _make_synthetic_train_test()
    candidates = [
        CandidateSearchSpec(
            name="Logistic Regression",
            scale_numeric=True,
            estimator=LogisticRegression(solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE),
            search_type="grid",
            param_space={"classifier__C": [0.5, 1.0]},
            n_configs=2,
            space_size=2,
        ),
        CandidateSearchSpec(
            name="Random Forest",
            scale_numeric=False,
            estimator=RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            search_type="grid",
            param_space={"classifier__n_estimators": [50], "classifier__max_depth": [3]},
            n_configs=1,
            space_size=1,
        ),
        CandidateSearchSpec(
            name="SVM (RBF)",
            scale_numeric=True,
            estimator=SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
            search_type="grid",
            param_space={"classifier__C": [1.0], "classifier__gamma": [0.05]},
            n_configs=1,
            space_size=1,
        ),
    ]

    out = select_and_fit_final_model(
        X_train=X_train,
        y_train=y_train,
        candidates=candidates,
        feature_spec=get_e7_spec(),
    )
    meta = out["metadata"]
    assert meta["n_training_observations"] == len(X_train)
    assert meta["n_raw_features_before_transformation"] == 10
    assert meta["feature_configuration"]["code"] == "E7"
    assert meta["classification_rule"] == CLASSIFICATION_RULE == "estimator.predict"
    assert meta["decision_threshold_reference"] == FINAL_THRESHOLD
    assert "python_version" in meta and "library_versions" in meta and "training_timestamp_utc" in meta

    model_path, meta_path = save_final_artifacts(out["final_estimator"], meta, artifacts_dir=tmp_path)
    assert model_path.is_file() and meta_path.is_file()
    parsed_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert parsed_meta["selected_model_family"] == meta["selected_model_family"]
    assert parsed_meta["classification_rule"] == "estimator.predict"

    reloaded = load_final_model(model_path)
    X_test = select_raw_features(test_df)
    mem_preds, mem_probs = predict_classifications(out["final_estimator"], X_test)
    rel_preds_1, rel_probs_1 = predict_classifications(reloaded, X_test)
    rel_preds_2, rel_probs_2 = predict_classifications(reloaded, X_test)

    assert np.array_equal(mem_preds, rel_preds_1)
    assert np.array_equal(rel_preds_1, rel_preds_2)
    assert np.allclose(mem_probs, rel_probs_1)
    assert np.allclose(rel_probs_1, rel_probs_2)

    sub_path = tmp_path / "submission.csv"
    sub_df, _ = generate_submission(reloaded, test_df, output_path=sub_path)
    disk_sub = pd.read_csv(sub_path)
    summary = validate_submission(disk_sub, test_df)
    assert summary["rows"] == len(test_df)
    assert summary["columns"] == ["PassengerId", "Survived"]


def test_validate_submission_rejects_contract_violations() -> None:
    test_df = pd.DataFrame({"PassengerId": [10, 20, 30]})
    valid_df = pd.DataFrame({"PassengerId": [10, 20, 30], "Survived": [0, 1, 0]})
    assert validate_submission(valid_df, test_df)["rows"] == 3

    with pytest.raises(ValueError, match="Row count"):
        validate_submission(valid_df.iloc[:2], test_df)
    with pytest.raises(ValueError, match="Unexpected columns"):
        validate_submission(valid_df[["Survived", "PassengerId"]], test_df)
    with pytest.raises(ValueError, match="order"):
        validate_submission(pd.DataFrame({"PassengerId": [10, 30, 20], "Survived": [0, 1, 0]}), test_df)
    with pytest.raises(ValueError, match="invalid values"):
        validate_submission(pd.DataFrame({"PassengerId": [10, 20, 30], "Survived": [0, 2, 1]}), test_df)
    with pytest.raises(ValueError, match="missing values"):
        validate_submission(pd.DataFrame({"PassengerId": [10, 20, 30], "Survived": [0, np.nan, 1]}), test_df)


def test_submission_generation_uses_estimator_predict_not_proba_threshold(tmp_path: Path) -> None:
    """Verify generate_submission follows estimator.predict() even when predict_proba >= 0.50 disagrees."""
    _, _, test_df = _make_synthetic_train_test()

    class _DisagreeingEstimator:
        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.array([0, 1, 0, 1], dtype=int)

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            # Opposite of predict() at threshold 0.50
            return np.array([[0.05, 0.95], [0.95, 0.05], [0.05, 0.95], [0.95, 0.05]], dtype=float)

    sub_path = tmp_path / "submission.csv"
    sub_df, probs = generate_submission(_DisagreeingEstimator(), test_df, output_path=sub_path)
    assert list(sub_df["Survived"]) == [0, 1, 0, 1]
    assert np.allclose(probs, [0.95, 0.05, 0.95, 0.05])


def test_detects_svc_predict_vs_probability_threshold_disagreement() -> None:
    """Controlled fixture demonstrating SVC.predict() and (predict_proba >= 0.50) can disagree."""
    rng = np.random.default_rng(7)
    X0 = rng.normal(-0.8, 0.6, size=(40, 2))
    X1 = rng.normal(0.8, 0.6, size=(15, 2))
    X_fit = np.vstack([X0, X1])
    y_fit = np.array([0] * 40 + [1] * 15)

    svc = SVC(kernel="rbf", C=1.0, gamma=0.5, probability=True, random_state=RANDOM_STATE).fit(X_fit, y_fit)
    grid = np.linspace(-2.0, 2.0, 100)
    xx, yy = np.meshgrid(grid, grid)
    pts = np.column_stack([xx.ravel(), yy.ravel()])

    pred_direct = svc.predict(pts)
    pred_proba_050 = (svc.predict_proba(pts)[:, 1] >= 0.50).astype(int)
    disagreements = int((pred_direct != pred_proba_050).sum())
    assert disagreements > 0


@pytest.mark.artifacts
@pytest.mark.dataset
def test_real_serialized_artifact_reloads_in_fresh_process_and_matches_submission() -> None:
    model_path = ARTIFACTS_DIR / "final_model.joblib"
    meta_path = ARTIFACTS_DIR / "final_model_metadata.json"
    sub_path = SUBMISSIONS_DIR / "submission.csv"
    test_csv_path = DATA_RAW_DIR / "test.csv"
    if (
        not model_path.is_file()
        or not sub_path.is_file()
        or not meta_path.is_file()
        or not test_csv_path.is_file()
    ):
        pytest.skip("Run `python -m titanic.final_training` with Kaggle CSVs before verifying production artifacts.")

    parsed_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert parsed_meta["classification_rule"] == "estimator.predict"
    assert parsed_meta["classification_rule_audit"]["applicable"] is True

    test_df = load_test_data()
    disk_sub = pd.read_csv(sub_path)
    summary = validate_submission(disk_sub, test_df)
    assert summary["rows"] == 418

    # Reload model in a separate fresh Python subprocess to ensure zero hidden in-memory state
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "import numpy as np; "
        "from titanic.data import load_test_data, select_raw_features; "
        "from titanic.final_training import load_final_model, predict_classifications; "
        "m = load_final_model(); "
        "X_t = select_raw_features(load_test_data()); "
        "p, _ = predict_classifications(m, X_t); "
        "print(','.join(map(str, p.tolist())))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    fresh_preds = np.array([int(v) for v in proc.stdout.strip().splitlines()[-1].split(",")])
    assert np.array_equal(fresh_preds, disk_sub["Survived"].to_numpy())
