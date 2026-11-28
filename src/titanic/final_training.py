"""Final model selection, full-training refit, artifact serialization, and submission generation."""

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# Allow running directly as `python src/titanic/final_training.py` without PYTHONPATH=src.
_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from titanic import ARTIFACTS_DIR, REPORTS_DIR, SUBMISSIONS_DIR
from titanic.ablation import AblationSpec
from titanic.data import (
    RANDOM_STATE,
    load_test_data,
    load_training_data,
    select_raw_features,
    split_raw_features_target,
)
from titanic.evaluation import build_cv_splitter
from titanic.model_selection import (
    INNER_N_SPLITS,
    INNER_RANDOM_STATE,
    CandidateSearchSpec,
    build_candidate_search_specs,
    build_search_cv,
    get_e7_spec,
)

FINAL_THRESHOLD = 0.50
CLASSIFICATION_RULE = "estimator.predict"


def _json_safe(value: Any) -> Any:
    """Convert numpy/scalar types into JSON-serializable Python primitives."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def select_and_fit_final_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidates: Optional[list[CandidateSearchSpec]] = None,
    feature_spec: Optional[AblationSpec] = None,
    inner_n_splits: int = INNER_N_SPLITS,
    inner_random_state: int = INNER_RANDOM_STATE,
    random_state: int = RANDOM_STATE,
    threshold: float = FINAL_THRESHOLD,
) -> dict[str, Any]:
    """Run inner-CV selection across all model families on full training data and refit winner."""
    resolved_candidates = candidates if candidates is not None else build_candidate_search_specs(random_state)
    resolved_spec = feature_spec if feature_spec is not None else get_e7_spec()
    inner_cv = StratifiedKFold(
        n_splits=inner_n_splits,
        shuffle=True,
        random_state=inner_random_state,
    )

    candidate_records: list[dict[str, Any]] = []
    for cand in resolved_candidates:
        search = build_search_cv(cand, resolved_spec, inner_cv, random_state=random_state)
        search.fit(X_train, y_train)
        best_idx = int(search.best_index_)
        std_score = float(search.cv_results_["std_test_score"][best_idx])
        candidate_records.append(
            {
                "name": cand.name,
                "search_type": cand.search_type,
                "n_configs": cand.n_configs,
                "space_size": cand.space_size,
                "mean_inner_accuracy": float(search.best_score_),
                "std_inner_accuracy": std_score,
                "best_params": _json_safe(dict(search.best_params_)),
                "best_estimator": search.best_estimator_,
            }
        )

    # Deterministic selection by highest mean inner-CV accuracy, lowest std, then candidate order
    winner = max(
        candidate_records,
        key=lambda rec: (round(rec["mean_inner_accuracy"], 12), -rec["std_inner_accuracy"]),
    )

    # Refit a clean cloned pipeline on all labelled observations without holding search state
    final_estimator = clone(winner["best_estimator"]).fit(X_train, y_train)

    metadata = {
        "selected_model_family": winner["name"],
        "selected_hyperparameters": winner["best_params"],
        "mean_inner_cv_accuracy": winner["mean_inner_accuracy"],
        "std_inner_cv_accuracy": winner["std_inner_accuracy"],
        "n_training_observations": int(len(X_train)),
        "n_raw_features_before_transformation": int(X_train.shape[1]),
        "raw_feature_columns": list(X_train.columns),
        "random_seeds": {
            "model_random_state": random_state,
            "inner_cv_random_state": inner_random_state,
        },
        "cv_configuration": {
            "splitter": "StratifiedKFold",
            "n_splits": inner_n_splits,
            "shuffle": True,
            "random_state": inner_random_state,
            "scoring": "accuracy",
        },
        "feature_configuration": {
            "code": resolved_spec.code,
            "description": resolved_spec.description,
            "feature_steps": [name for name, _ in resolved_spec.feature_steps],
            "numerical_features": list(resolved_spec.numerical_features),
            "categorical_features": list(resolved_spec.categorical_features),
        },
        "classification_rule": CLASSIFICATION_RULE,
        "classification_rule_description": (
            "Uses estimator.predict(X) directly (matching inner-CV and Experiment B scoring); "
            "predict_proba() is retained for diagnostic analysis only."
        ),
        "decision_threshold_reference": float(threshold),
        "python_version": platform.python_version(),
        "library_versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "joblib": joblib.__version__,
            "scipy": scipy.__version__,
        },
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "all_candidates_inner_cv": [
            {
                "name": rec["name"],
                "search_type": rec["search_type"],
                "n_configs": rec["n_configs"],
                "space_size": rec["space_size"],
                "mean_inner_accuracy": rec["mean_inner_accuracy"],
                "std_inner_accuracy": rec["std_inner_accuracy"],
                "best_params": rec["best_params"],
            }
            for rec in candidate_records
        ],
    }

    return {
        "candidate_records": candidate_records,
        "winner": winner,
        "final_estimator": final_estimator,
        "metadata": metadata,
    }


def save_final_artifacts(
    estimator: Any,
    metadata: dict[str, Any],
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> tuple[Path, Path]:
    """Serialize fitted pipeline and JSON metadata under artifacts_dir."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "final_model.joblib"
    metadata_path = artifacts_dir / "final_model_metadata.json"

    joblib.dump(estimator, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return model_path, metadata_path


def load_final_model(model_path: Path = ARTIFACTS_DIR / "final_model.joblib") -> Any:
    """Load serialized final pipeline artifact from disk."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Serialized model not found: {model_path}")
    return joblib.load(model_path)


def predict_classifications(
    estimator: Any,
    X: pd.DataFrame,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Generate final predictions using estimator.predict() to match CV evaluation."""
    preds = np.asarray(estimator.predict(X), dtype=int)
    probs = np.asarray(estimator.predict_proba(X)[:, 1], dtype=float) if hasattr(estimator, "predict_proba") else None
    return preds, probs


def audit_classification_rule_consistency(
    final_estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    threshold: float = FINAL_THRESHOLD,
) -> dict[str, Any]:
    """Compare estimator.predict() vs (predict_proba() >= 0.50) across OOF CV, train, and test."""
    def _compare_pair(est: Any, X_eval: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
        direct = np.asarray(est.predict(X_eval), dtype=int)
        proba_thr = (np.asarray(est.predict_proba(X_eval)[:, 1], dtype=float) >= threshold).astype(int)
        return direct, proba_thr, int((direct != proba_thr).sum())

    if not hasattr(final_estimator, "predict_proba"):
        return {
            "applicable": False,
            "rule_used": CLASSIFICATION_RULE,
        }

    _, _, train_dis = _compare_pair(final_estimator, X_train)
    _, _, test_dis = _compare_pair(final_estimator, X_test)

    cv_records: dict[str, Any] = {}
    for label, cv in [
        ("outer_5fold_cv", build_cv_splitter(n_splits=5, random_state=RANDOM_STATE)),
        ("inner_3fold_cv", StratifiedKFold(n_splits=INNER_N_SPLITS, shuffle=True, random_state=INNER_RANDOM_STATE)),
    ]:
        oof_direct = np.empty(len(y_train), dtype=int)
        oof_proba = np.empty(len(y_train), dtype=int)
        for tr_idx, val_idx in cv.split(X_train, y_train):
            fold_est = clone(final_estimator).fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            p_d, p_p, _ = _compare_pair(fold_est, X_train.iloc[val_idx])
            oof_direct[val_idx] = p_d
            oof_proba[val_idx] = p_p
        dis = int((oof_direct != oof_proba).sum())
        cv_records[label] = {
            "n_observations": int(len(y_train)),
            "disagreements": dis,
            "disagreement_rate_pct": round(dis / len(y_train) * 100, 4),
            "oof_accuracy_predict": float(accuracy_score(y_train, oof_direct)),
            "oof_accuracy_proba_050": float(accuracy_score(y_train, oof_proba)),
        }

    return {
        "applicable": True,
        "rule_used": CLASSIFICATION_RULE,
        "probability_threshold_compared": float(threshold),
        "final_model_train_disagreements": train_dis,
        "final_model_train_disagreement_rate_pct": round(train_dis / len(X_train) * 100, 4),
        "final_model_test_disagreements": test_dis,
        "final_model_test_disagreement_rate_pct": round(test_dis / len(X_test) * 100, 4),
        "submission_changed_by_rule_alignment": bool(test_dis > 0),
        "cv_oof_comparison": cv_records,
    }


def generate_submission(
    estimator: Any,
    test_df: pd.DataFrame,
    output_path: Path = SUBMISSIONS_DIR / "submission.csv",
) -> tuple[pd.DataFrame, Optional[np.ndarray]]:
    """Run inference on test_df via estimator.predict() and write submission CSV."""
    if "PassengerId" not in test_df.columns:
        raise ValueError("Test DataFrame must contain 'PassengerId'.")

    X_test = select_raw_features(test_df)
    preds, probs = predict_classifications(estimator, X_test)

    submission_df = pd.DataFrame(
        {
            "PassengerId": test_df["PassengerId"].astype(int),
            "Survived": preds.astype(int),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(output_path, index=False)
    return submission_df, probs


def validate_submission(submission_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Validate strict Kaggle Titanic submission invariants."""
    if len(submission_df) != len(test_df):
        raise ValueError(f"Row count mismatch: {len(submission_df)} != {len(test_df)}")
    if list(submission_df.columns) != ["PassengerId", "Survived"]:
        raise ValueError(f"Unexpected columns: {list(submission_df.columns)}")
    if submission_df.isna().any().any():
        raise ValueError("Submission contains missing values.")
    if not submission_df["PassengerId"].is_unique:
        raise ValueError("Submission PassengerId values are not unique.")
    if not submission_df["PassengerId"].astype(int).equals(test_df["PassengerId"].astype(int)):
        raise ValueError("Submission PassengerId values or order do not match test.csv.")
    if not pd.api.types.is_integer_dtype(submission_df["Survived"]):
        raise ValueError("Survived column must have integer dtype.")
    unique_vals = set(submission_df["Survived"].unique())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(f"Survived contains invalid values: {sorted(unique_vals)}")

    n_rows = int(len(submission_df))
    n_survived = int((submission_df["Survived"] == 1).sum())
    n_not_survived = int((submission_df["Survived"] == 0).sum())
    return {
        "rows": n_rows,
        "columns": list(submission_df.columns),
        "predicted_survived": n_survived,
        "predicted_not_survived": n_not_survived,
        "predicted_survival_rate_pct": round(n_survived / n_rows * 100, 2) if n_rows else 0.0,
    }


def format_final_report(
    metadata: dict[str, Any],
    candidate_records: list[dict[str, Any]],
    validation_summary: dict[str, Any],
    model_path: Path,
    metadata_path: Path,
    submission_path: Path,
    reload_verified: bool,
) -> str:
    """Format reports/final_model_and_submission.md with clear metric distinctions."""
    cand_rows = []
    for rec in candidate_records:
        params_str = ", ".join(
            f"{k.replace('classifier__', '')}={v}" for k, v in sorted(rec["best_params"].items())
        )
        cand_rows.append(
            f"| {rec['name']} | {rec['search_type']} | {rec['n_configs']} / {rec['space_size']} | "
            f"{rec['mean_inner_accuracy'] * 100:.2f}% (±{rec['std_inner_accuracy'] * 100:.2f}%) | `{params_str}` |"
        )

    winner_params = ", ".join(
        f"{k.replace('classifier__', '')}={v}"
        for k, v in sorted(metadata["selected_hyperparameters"].items())
    )

    lines = [
        "# Final Model Training, Serialization & Kaggle Submission Report (Milestone 5)",
        "",
        "## 1. Final Model-Selection Methodology",
        "",
        "- **Complete labelled training dataset:** All `891` rows and `10` raw predictor features (`E7` specification: original 7 features + `TitleGroup`, `FamilySize`, `IsAlone`, `FamilySizeGroup`, and fold-safe `ConditionalAgeImputer`).",
        "- **Selection CV:** `StratifiedKFold(n_splits=3, shuffle=True, random_state=123)` executed identically to Experiment B's inner model-family selection across all six candidate families (`Logistic Regression`, `Random Forest`, `Extra Trees`, `Gradient Boosting`, `XGBoost`, `SVM (RBF)`).",
        "- **Safeguards:** `data/raw/test.csv` was excluded from model selection, preprocessing fitting, and threshold choice (`0.50` fixed). No hidden test labels were accessed.",
        "",
        "## 2. Full-Training Inner-CV Results (All Six Model Families)",
        "",
        "| Model Family | Search | Configs / Space | Mean Inner-CV Accuracy (±SD) | Best Inner Hyperparameters |",
        "| --- | --- | ---: | ---: | --- |",
        *cand_rows,
        "",
        "> **Metric Distinction:**",
        "> - **Milestone 4.1 Experiment B nested outer-CV accuracy:** **`82.83% ± 0.60%`** (the unbiased generalization estimate of the full per-fold family-selection procedure).",
        f"> - **Milestone 5 full-training (`n = 891`) inner-CV score:** **`{metadata['mean_inner_cv_accuracy'] * 100:.2f}%`** (used solely to select and configure the final model on all labelled data).",
        "> - **Kaggle test-set accuracy:** **Unknown** (ground-truth test labels are withheld by Kaggle; no leaderboard score is claimed or estimated).",
        "",
        "## 3. Selected Final Model Family & Hyperparameters",
        "",
        f"- **Selected family:** **{metadata['selected_model_family']}**",
        f"- **Selected hyperparameters:** `{winner_params}`",
        f"- **Mean inner-CV accuracy (`n = 891`):** `{metadata['mean_inner_cv_accuracy'] * 100:.2f}% (±{metadata['std_inner_cv_accuracy'] * 100:.2f}%)`",
        f"- **Authoritative classification rule:** `{metadata['classification_rule']}` (`{metadata['classification_rule_description']}`)",
        "",
        "## 3B. Classification Rule Consistency Audit (Milestone 5.1)",
        "",
        "- **CV scoring mechanism:** Both inner-CV (`GridSearchCV`/`RandomizedSearchCV`) and Experiment B outer-fold evaluations compute accuracy using **`estimator.predict()`** (`SVC` hard-margin `decision_function(X) > 0`).",
        "- **Pre-audit submission mechanism:** Milestone 5 originally applied `(predict_proba(X)[:, 1] >= 0.50)`, which relies on Platt scaling (`1 / (1 + exp(A * f(x) + B))`) and is **not** mathematically equivalent to `SVC.predict()` when `B != 0`.",
        "- **Post-audit aligned rule:** Submission generation now uses **`estimator.predict()`** directly so final inference matches CV evaluation identically (`predict_proba` is retained only for diagnostics).",
        *(
            [
                f"- **5-fold outer OOF CV disagreements (`predict()` vs `predict_proba >= 0.50`):** `{metadata['classification_rule_audit']['cv_oof_comparison']['outer_5fold_cv']['disagreements']} / 891` (`{metadata['classification_rule_audit']['cv_oof_comparison']['outer_5fold_cv']['disagreement_rate_pct']:.2f}%`); OOF accuracy `{metadata['classification_rule_audit']['cv_oof_comparison']['outer_5fold_cv']['oof_accuracy_predict'] * 100:.2f}%` vs `{metadata['classification_rule_audit']['cv_oof_comparison']['outer_5fold_cv']['oof_accuracy_proba_050'] * 100:.2f}%`.",
                f"- **3-fold inner OOF CV disagreements:** `{metadata['classification_rule_audit']['cv_oof_comparison']['inner_3fold_cv']['disagreements']} / 891` (`{metadata['classification_rule_audit']['cv_oof_comparison']['inner_3fold_cv']['disagreement_rate_pct']:.2f}%`); OOF accuracy `{metadata['classification_rule_audit']['cv_oof_comparison']['inner_3fold_cv']['oof_accuracy_predict'] * 100:.2f}%` vs `{metadata['classification_rule_audit']['cv_oof_comparison']['inner_3fold_cv']['oof_accuracy_proba_050'] * 100:.2f}%`.",
                f"- **Final refitted model disagreements (train / test):** `{metadata['classification_rule_audit']['final_model_train_disagreements']} / 891` (`{metadata['classification_rule_audit']['final_model_train_disagreement_rate_pct']:.2f}%`) on train; `{metadata['classification_rule_audit']['final_model_test_disagreements']} / 418` (`{metadata['classification_rule_audit']['final_model_test_disagreement_rate_pct']:.2f}%`) on test.",
                f"- **Did `submissions/submission.csv` predictions change?** `{'Yes' if metadata['classification_rule_audit']['submission_changed_by_rule_alignment'] else 'No'}` (`{metadata['classification_rule_audit']['final_model_test_disagreements']}` test rows differed).",
            ]
            if metadata.get("classification_rule_audit", {}).get("applicable")
            else ["- Classification rule audit: `estimator.predict()` verified."]
        ),
        "",
        "## 4. Final Refitting Procedure",
        "",
        "- After inner-CV selection, the winning pipeline (`TitleExtractor → FamilyFeatureExtractor → ConditionalAgeImputer → ColumnTransformer → Classifier`) was cloned and refitted on all `891` rows of `data/raw/train.csv` (`random_state=42`).",
        "- Because all feature engineering and preprocessing steps reside inside the `sklearn.pipeline.Pipeline`, inference requires only raw test columns (`RAW_FEATURE_COLUMNS`).",
        "",
        "## 5. Serialized Artifact Locations",
        "",
        f"- **Model pipeline artifact:** `{model_path.as_posix()}` (serialized with `joblib=={metadata['library_versions']['joblib']}`)",
        f"- **Metadata JSON:** `{metadata_path.as_posix()}`",
        f"- **Reload equivalence check:** `{reload_verified}` (predictions and probabilities from reloaded artifact match in-memory fitted model identically).",
        "",
        "## 6. Submission-Generation Procedure",
        "",
        f"- Loaded untouched `data/raw/test.csv` (`{validation_summary['rows']}` rows), selected `RAW_FEATURE_COLUMNS`, and generated binary predictions using `{metadata['classification_rule']}` (`reloaded_estimator.predict(X_test)`), matching the CV evaluation rule.",
        f"- Wrote `{submission_path.as_posix()}` without a pandas index column.",
        "",
        "## 7. Submission Validation Results",
        "",
        f"- **Rows:** `{validation_summary['rows']}` (matches `test.csv`)",
        f"- **Columns:** `{validation_summary['columns']}`",
        "- **PassengerId integrity:** Unique, non-null, and exact order match with `data/raw/test.csv`",
        "- **Survived values:** Non-null integer `{0, 1}`",
        f"- **Test prediction distribution (unlabelled):** `{validation_summary['predicted_survived']}` predicted survived (`{validation_summary['predicted_survival_rate_pct']:.2f}%`), `{validation_summary['predicted_not_survived']}` predicted not survived.",
        "",
        "## 8. Reproducibility Instructions",
        "",
        "```bash",
        "source .venv/bin/activate",
        "PYTHONPATH=src python -m titanic.final_training",
        "pytest -v",
        "```",
        "",
        f"- Runtime environment: Python `{metadata['python_version']}`, `pandas=={metadata['library_versions']['pandas']}`, `numpy=={metadata['library_versions']['numpy']}`, `scikit-learn=={metadata['library_versions']['scikit-learn']}`, `xgboost=={metadata['library_versions']['xgboost']}`.",
        "",
        "## 9. Known Limitations",
        "",
        "- Test-set ground truth is unavailable locally; actual Kaggle leaderboard performance cannot be measured without submitting to Kaggle.",
        "- Inner-CV accuracy (`n = 891`) slightly overestimates expected out-of-sample accuracy compared to Experiment B's unbiased nested outer estimate (`82.83% ± 0.60%`).",
        "- Apple Silicon `numpy==2.0.2` + `Accelerate` BLAS `matmul` `RuntimeWarning`s remain unsuppressed when `LogisticRegression` runs during inner CV (verified harmless in Milestone 2.1).",
    ]
    return "\n".join(lines) + "\n"


def run_final_training(
    artifacts_dir: Path = ARTIFACTS_DIR,
    submissions_dir: Path = SUBMISSIONS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Execute end-to-end Milestone 5 final selection, refit, serialization, and submission."""
    train_df = load_training_data()
    test_df = load_test_data()
    X_train, y_train = split_raw_features_target(train_df)
    X_test = select_raw_features(test_df)

    selection_out = select_and_fit_final_model(X_train=X_train, y_train=y_train)
    final_estimator = selection_out["final_estimator"]
    metadata = selection_out["metadata"]
    metadata["classification_rule_audit"] = audit_classification_rule_consistency(
        final_estimator=final_estimator,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        threshold=FINAL_THRESHOLD,
    )

    model_path, metadata_path = save_final_artifacts(
        estimator=final_estimator,
        metadata=metadata,
        artifacts_dir=artifacts_dir,
    )

    # Reload from disk and verify exact prediction equivalence
    reloaded_estimator = load_final_model(model_path)
    mem_preds, mem_probs = predict_classifications(final_estimator, X_test)
    rel_preds, rel_probs = predict_classifications(reloaded_estimator, X_test)
    if not np.array_equal(mem_preds, rel_preds):
        raise AssertionError("Reloaded model predictions differ from in-memory predictions.")
    if mem_probs is not None and rel_probs is not None and not np.allclose(mem_probs, rel_probs):
        raise AssertionError("Reloaded model probabilities differ from in-memory probabilities.")

    submission_path = submissions_dir / "submission.csv"
    submission_df, _ = generate_submission(
        estimator=reloaded_estimator,
        test_df=test_df,
        output_path=submission_path,
    )
    disk_submission_df = pd.read_csv(submission_path)
    validation_summary = validate_submission(disk_submission_df, test_df)

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "final_model_and_submission.md"
    report_path.write_text(
        format_final_report(
            metadata=metadata,
            candidate_records=selection_out["candidate_records"],
            validation_summary=validation_summary,
            model_path=model_path.relative_to(model_path.parents[1]) if model_path.is_relative_to(model_path.parents[1]) else model_path,
            metadata_path=metadata_path.relative_to(metadata_path.parents[1]) if metadata_path.is_relative_to(metadata_path.parents[1]) else metadata_path,
            submission_path=submission_path.relative_to(submission_path.parents[1]) if submission_path.is_relative_to(submission_path.parents[1]) else submission_path,
            reload_verified=True,
        ),
        encoding="utf-8",
    )

    print("=== Milestone 5 Final Inner-CV Selection (All 891 Training Rows) ===")
    for rec in selection_out["candidate_records"]:
        print(
            f"{rec['name']:<20} | Inner={rec['mean_inner_accuracy']*100:.2f}% "
            f"(±{rec['std_inner_accuracy']*100:.2f}%)"
        )
    print(f"Winner: {metadata['selected_model_family']} | Params: {metadata['selected_hyperparameters']}")
    print(f"Saved model: {model_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Saved submission: {submission_path} ({validation_summary['rows']} rows)")
    print(
        f"Submission summary: Survived=1 -> {validation_summary['predicted_survived']} "
        f"({validation_summary['predicted_survival_rate_pct']:.2f}%), "
        f"Survived=0 -> {validation_summary['predicted_not_survived']}"
    )
    print(f"Saved report: {report_path}")

    return {
        "metadata": metadata,
        "validation_summary": validation_summary,
        "model_path": model_path,
        "metadata_path": metadata_path,
        "submission_path": submission_path,
        "report_path": report_path,
        "submission_df": submission_df,
    }


def main() -> None:
    run_final_training()


if __name__ == "__main__":
    main()
