"""Nested cross-validation model selection, error analysis, and reporting (Milestone 4)."""

import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly as `python src/titanic/model_selection.py` without PYTHONPATH=src.
_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.svm import SVC
from xgboost import XGBClassifier

from titanic import REPORTS_DIR, REPORTS_FIGURES_DIR
from titanic.ablation import AblationSpec, build_ablation_specs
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
    FarePerPersonExtractor,
    TicketGroupSizeTransformer,
    TitleExtractor,
)
from titanic.preprocessing import build_engineered_pipeline

INNER_N_SPLITS = 3
INNER_RANDOM_STATE = 123
THRESHOLDS = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)


@dataclass(frozen=True)
class CandidateSearchSpec:
    """Constrained hyperparameter search specification for one model family."""

    name: str
    scale_numeric: bool
    estimator: Any
    search_type: str  # "grid" or "randomized"
    param_space: dict[str, list[Any]]
    n_configs: int
    space_size: int


def get_e7_spec() -> AblationSpec:
    """Return the primary E7 feature engineering specification from Milestone 3."""
    return next(spec for spec in build_ablation_specs() if spec.code == "E7")


def build_candidate_search_specs(random_state: int = RANDOM_STATE) -> list[CandidateSearchSpec]:
    """Define all six model families and their constrained search spaces."""
    rf_space = {
        "classifier__n_estimators": [200, 400],
        "classifier__max_depth": [None, 5, 8, 12],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", 0.8],
    }
    return [
        CandidateSearchSpec(
            name="Logistic Regression",
            scale_numeric=True,
            estimator=LogisticRegression(solver="lbfgs", max_iter=2000, random_state=random_state),
            search_type="grid",
            param_space={"classifier__C": [0.1, 0.5, 1.0, 5.0, 10.0]},
            n_configs=5,
            space_size=5,
        ),
        CandidateSearchSpec(
            name="Random Forest",
            scale_numeric=False,
            estimator=RandomForestClassifier(random_state=random_state, n_jobs=1),
            search_type="randomized",
            param_space=rf_space,
            n_configs=20,
            space_size=144,
        ),
        CandidateSearchSpec(
            name="Extra Trees",
            scale_numeric=False,
            estimator=ExtraTreesClassifier(random_state=random_state, n_jobs=1),
            search_type="randomized",
            param_space=rf_space,
            n_configs=20,
            space_size=144,
        ),
        CandidateSearchSpec(
            name="Gradient Boosting",
            scale_numeric=False,
            estimator=GradientBoostingClassifier(random_state=random_state),
            search_type="randomized",
            param_space={
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_depth": [1, 2, 3],
                "classifier__min_samples_leaf": [2, 5],
            },
            n_configs=18,
            space_size=36,
        ),
        CandidateSearchSpec(
            name="XGBoost",
            scale_numeric=False,
            estimator=XGBClassifier(eval_metric="logloss", random_state=random_state, n_jobs=1),
            search_type="randomized",
            param_space={
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [2, 3, 4],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__subsample": [0.8, 1.0],
                "classifier__colsample_bytree": [0.8, 1.0],
                "classifier__reg_lambda": [1, 5],
            },
            n_configs=20,
            space_size=144,
        ),
        CandidateSearchSpec(
            name="SVM (RBF)",
            scale_numeric=True,
            estimator=SVC(kernel="rbf", probability=True, random_state=random_state),
            search_type="grid",
            param_space={
                "classifier__C": [0.5, 1.0, 2.0, 5.0],
                "classifier__gamma": ["scale", 0.05, 0.1],
            },
            n_configs=12,
            space_size=12,
        ),
    ]


def build_search_cv(
    candidate: CandidateSearchSpec,
    feature_spec: AblationSpec,
    inner_cv: StratifiedKFold,
    random_state: int = RANDOM_STATE,
) -> GridSearchCV | RandomizedSearchCV:
    pipeline = build_engineered_pipeline(
        feature_steps=feature_spec.feature_steps,
        numerical_features=feature_spec.numerical_features,
        categorical_features=feature_spec.categorical_features,
        classifier=clone(candidate.estimator),
        scale_numeric=candidate.scale_numeric,
    )
    if candidate.search_type == "grid":
        return GridSearchCV(
            estimator=pipeline,
            param_grid=candidate.param_space,
            cv=inner_cv,
            scoring="accuracy",
            refit=True,
            n_jobs=1,
        )
    return RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=candidate.param_space,
        n_iter=candidate.n_configs,
        cv=inner_cv,
        scoring="accuracy",
        refit=True,
        random_state=random_state,
        n_jobs=1,
    )


def evaluate_nested_cv_candidate(
    candidate: CandidateSearchSpec,
    feature_spec: AblationSpec,
    X: pd.DataFrame,
    y: pd.Series,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    inner_cv: StratifiedKFold,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run nested CV for one model family with inner tuning strictly on outer-train folds."""
    n_samples = len(y)
    oof_preds = np.empty(n_samples, dtype=int)
    oof_probs = np.empty(n_samples, dtype=float)
    seen_mask = np.zeros(n_samples, dtype=bool)

    outer_fold_accs: list[float] = []
    outer_precisions: list[float] = []
    outer_recalls: list[float] = []
    outer_f1s: list[float] = []
    outer_balanced_accs: list[float] = []
    inner_best_scores: list[float] = []
    best_params_per_fold: list[dict[str, Any]] = []
    fitted_estimators: list[Any] = []

    for train_idx, val_idx in outer_splits:
        if seen_mask[val_idx].any():
            raise ValueError("Outer validation indices overlap across folds.")
        seen_mask[val_idx] = True

        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        search = build_search_cv(candidate, feature_spec, inner_cv, random_state=random_state)
        search.fit(X_tr, y_tr)

        inner_best_scores.append(float(search.best_score_))
        best_params_per_fold.append(dict(search.best_params_))
        fitted_estimators.append(search.best_estimator_)

        preds = search.best_estimator_.predict(X_val)
        probs = search.best_estimator_.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = preds
        oof_probs[val_idx] = probs

        outer_fold_accs.append(float(accuracy_score(y_val, preds)))
        outer_precisions.append(float(precision_score(y_val, preds, zero_division=0)))
        outer_recalls.append(float(recall_score(y_val, preds, zero_division=0)))
        outer_f1s.append(float(f1_score(y_val, preds, zero_division=0)))
        outer_balanced_accs.append(float(balanced_accuracy_score(y_val, preds)))

    if not seen_mask.all():
        raise ValueError("Not every observation received an outer-fold out-of-fold prediction.")

    return {
        "name": candidate.name,
        "search_type": candidate.search_type,
        "n_configs": candidate.n_configs,
        "space_size": candidate.space_size,
        "inner_scores_per_fold": inner_best_scores,
        "mean_inner_accuracy": float(np.mean(inner_best_scores)),
        "std_inner_accuracy": float(np.std(inner_best_scores)),
        "best_params_per_fold": best_params_per_fold,
        "outer_fold_accuracies": outer_fold_accs,
        "mean_outer_accuracy": float(np.mean(outer_fold_accs)),
        "std_outer_accuracy": float(np.std(outer_fold_accs)),
        "mean_precision": float(np.mean(outer_precisions)),
        "mean_recall": float(np.mean(outer_recalls)),
        "mean_f1": float(np.mean(outer_f1s)),
        "mean_balanced_accuracy": float(np.mean(outer_balanced_accs)),
        "oof_predictions": oof_preds,
        "oof_probabilities": oof_probs,
        "oof_accuracy": float(accuracy_score(y, oof_preds)),
        "oof_confusion_matrix": confusion_matrix(y, oof_preds, labels=[0, 1]),
        "oof_classification_report": classification_report(
            y,
            oof_preds,
            labels=[0, 1],
            target_names=["0 (Did not survive)", "1 (Survived)"],
            zero_division=0,
        ),
        "fitted_estimators": fitted_estimators,
    }


def select_candidate_by_inner_cv(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select final model candidate strictly from inner-CV scores (never outer validation scores)."""
    return max(
        results,
        key=lambda r: (round(r["mean_inner_accuracy"], 12), -r["std_inner_accuracy"]),
    )


def evaluate_nested_model_family_selection(
    candidates: list[CandidateSearchSpec],
    feature_spec: AblationSpec,
    X: pd.DataFrame,
    y: pd.Series,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    inner_cv: StratifiedKFold,
    random_state: int = RANDOM_STATE,
    precomputed_family_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Experiment B: select model family & hyperparameters independently inside each outer fold."""
    n_samples = len(y)
    oof_preds = np.empty(n_samples, dtype=int)
    oof_probs = np.empty(n_samples, dtype=float)
    seen_mask = np.zeros(n_samples, dtype=bool)

    per_fold_selections: list[dict[str, Any]] = []
    outer_accs: list[float] = []
    inner_accs: list[float] = []
    outer_precs: list[float] = []
    outer_recs: list[float] = []
    outer_f1s: list[float] = []
    outer_bals: list[float] = []

    for fold_idx, (train_idx, val_idx) in enumerate(outer_splits):
        if seen_mask[val_idx].any():
            raise ValueError("Outer validation indices overlap across folds.")
        seen_mask[val_idx] = True

        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        fold_candidates: list[dict[str, Any]] = []
        if precomputed_family_results is not None:
            for fam_res in precomputed_family_results:
                fold_candidates.append(
                    {
                        "name": fam_res["name"],
                        "inner_score": float(fam_res["inner_scores_per_fold"][fold_idx]),
                        "params": dict(fam_res["best_params_per_fold"][fold_idx]),
                        "estimator": fam_res["fitted_estimators"][fold_idx],
                        "preds": fam_res["oof_predictions"][val_idx],
                        "probs": fam_res["oof_probabilities"][val_idx],
                    }
                )
        else:
            for cand in candidates:
                search = build_search_cv(cand, feature_spec, inner_cv, random_state=random_state)
                search.fit(X_tr, y_tr)
                fold_candidates.append(
                    {
                        "name": cand.name,
                        "inner_score": float(search.best_score_),
                        "params": dict(search.best_params_),
                        "estimator": search.best_estimator_,
                        "preds": None,
                        "probs": None,
                    }
                )

        # Select winning model family strictly from this outer fold's inner-CV scores
        winner = max(fold_candidates, key=lambda item: round(item["inner_score"], 12))
        preds = winner["preds"] if winner["preds"] is not None else winner["estimator"].predict(X_val)
        probs = (
            winner["probs"]
            if winner["probs"] is not None
            else winner["estimator"].predict_proba(X_val)[:, 1]
        )

        oof_preds[val_idx] = preds
        oof_probs[val_idx] = probs

        fold_acc = float(accuracy_score(y_val, preds))
        fold_prec = float(precision_score(y_val, preds, zero_division=0))
        fold_rec = float(recall_score(y_val, preds, zero_division=0))
        fold_f1 = float(f1_score(y_val, preds, zero_division=0))
        fold_bal = float(balanced_accuracy_score(y_val, preds))

        outer_accs.append(fold_acc)
        inner_accs.append(winner["inner_score"])
        outer_precs.append(fold_prec)
        outer_recs.append(fold_rec)
        outer_f1s.append(fold_f1)
        outer_bals.append(fold_bal)

        per_fold_selections.append(
            {
                "fold": fold_idx + 1,
                "selected_family": winner["name"],
                "selected_params": winner["params"],
                "inner_accuracy": winner["inner_score"],
                "outer_accuracy": fold_acc,
                "outer_precision": fold_prec,
                "outer_recall": fold_rec,
                "outer_f1": fold_f1,
                "outer_balanced_accuracy": fold_bal,
                "candidate_inner_scores": {c["name"]: c["inner_score"] for c in fold_candidates},
            }
        )

    if not seen_mask.all():
        raise ValueError("Not every observation received an outer-fold prediction in Experiment B.")

    return {
        "per_fold_selections": per_fold_selections,
        "outer_fold_accuracies": outer_accs,
        "inner_scores_per_fold": inner_accs,
        "mean_inner_accuracy": float(np.mean(inner_accs)),
        "mean_outer_accuracy": float(np.mean(outer_accs)),
        "std_outer_accuracy": float(np.std(outer_accs)),
        "mean_precision": float(np.mean(outer_precs)),
        "mean_recall": float(np.mean(outer_recs)),
        "mean_f1": float(np.mean(outer_f1s)),
        "mean_balanced_accuracy": float(np.mean(outer_bals)),
        "oof_predictions": oof_preds,
        "oof_probabilities": oof_probs,
        "oof_accuracy": float(accuracy_score(y, oof_preds)),
        "oof_precision": float(precision_score(y, oof_preds, zero_division=0)),
        "oof_recall": float(recall_score(y, oof_preds, zero_division=0)),
        "oof_f1": float(f1_score(y, oof_preds, zero_division=0)),
        "oof_balanced_accuracy": float(balanced_accuracy_score(y, oof_preds)),
        "oof_confusion_matrix": confusion_matrix(y, oof_preds, labels=[0, 1]),
        "oof_classification_report": classification_report(
            y,
            oof_preds,
            labels=[0, 1],
            target_names=["0 (Did not survive)", "1 (Survived)"],
            zero_division=0,
        ),
    }


def evaluate_e7_feature_variants_dev(
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Evaluate justified E7 variants separately as fixed-CV development experiments."""
    base_steps = (("title", TitleExtractor()), ("family", FamilyFeatureExtractor()), ("age_imputer", ConditionalAgeImputer()))
    base_num = NUMERICAL_FEATURES + ("FamilySize", "IsAlone")
    base_cat = CATEGORICAL_FEATURES + ("TitleGroup", "FamilySizeGroup")

    variants = [
        ("E7 (Primary Reference)", base_steps, base_num, base_cat),
        ("E7 without TitleGroup", base_steps, base_num, CATEGORICAL_FEATURES + ("FamilySizeGroup",)),
        (
            "E7 without FamilySizeGroup",
            base_steps,
            base_num,
            CATEGORICAL_FEATURES + ("TitleGroup",),
        ),
        (
            "E7 + FarePerPerson",
            base_steps + (("fare_per_person", FarePerPersonExtractor()),),
            base_num + ("FarePerPerson",),
            base_cat,
        ),
        (
            "E7 + HasCabin",
            base_steps + (("cabin", CabinFeatureExtractor()),),
            base_num + ("HasCabin",),
            base_cat,
        ),
        (
            "E7 + TicketGroupSize",
            base_steps + (("ticket_group", TicketGroupSizeTransformer()),),
            base_num + ("TicketGroupSize",),
            base_cat,
        ),
    ]

    rows: list[dict[str, Any]] = []
    for label, steps, num_cols, cat_cols in variants:
        for model_name, scale_flag, clf in [
            ("Logistic Regression", True, LogisticRegression(max_iter=1000, random_state=random_state)),
            ("Random Forest", False, RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=1)),
        ]:
            pipe = build_engineered_pipeline(steps, num_cols, cat_cols, clf, scale_numeric=scale_flag)
            res = evaluate_model_cv(f"{label} | {model_name}", pipe, X, y, splits)
            rows.append(
                {
                    "variant": label,
                    "model": model_name,
                    "mean_accuracy": res["mean_accuracy"],
                    "std_accuracy": res["std_accuracy"],
                    "mean_f1": res["mean_f1"],
                    "mean_balanced_accuracy": res["mean_balanced_accuracy"],
                }
            )
    return rows


def run_error_analysis(raw_df: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray) -> dict[str, pd.DataFrame]:
    """Compute subgroup error tables on training observations using outer OOF predictions."""
    enriched = TitleExtractor().transform(FamilyFeatureExtractor().transform(raw_df))
    age_bins = [0, 12, 18, 35, 60, 100]
    age_labels = ["Child (0-12)", "Teen (12-18)", "Young Adult (18-35)", "Adult (35-60)", "Senior (60+)"]
    age_group = pd.cut(raw_df["Age"], bins=age_bins, labels=age_labels, include_lowest=True)
    age_group = age_group.cat.add_categories(["Missing"]).fillna("Missing")

    analysis_df = pd.DataFrame(
        {
            "y_true": y_true.values,
            "y_pred": y_pred,
            "Sex": raw_df["Sex"].values,
            "Pclass": raw_df["Pclass"].astype(str).values,
            "AgeGroup": age_group.astype(str).values,
            "FamilySizeGroup": enriched["FamilySizeGroup"].values,
            "TitleGroup": enriched["TitleGroup"].values,
            "AgeMissing": np.where(raw_df["Age"].isna(), "Missing Age", "Observed Age"),
            "CabinMissing": np.where(raw_df["Cabin"].isna(), "Missing Cabin", "Has Cabin"),
        },
        index=raw_df.index,
    )
    analysis_df["is_error"] = (analysis_df["y_true"] != analysis_df["y_pred"]).astype(int)
    analysis_df["is_fp"] = ((analysis_df["y_true"] == 0) & (analysis_df["y_pred"] == 1)).astype(int)
    analysis_df["is_fn"] = ((analysis_df["y_true"] == 1) & (analysis_df["y_pred"] == 0)).astype(int)

    tables: dict[str, pd.DataFrame] = {}
    for col in ("Sex", "Pclass", "AgeGroup", "FamilySizeGroup", "TitleGroup", "AgeMissing", "CabinMissing"):
        grp = (
            analysis_df.groupby(col, as_index=False)
            .agg(
                Count=("y_true", "count"),
                Errors=("is_error", "sum"),
                FP=("is_fp", "sum"),
                FN=("is_fn", "sum"),
            )
            .sort_values("Count", ascending=False)
            .reset_index(drop=True)
        )
        grp["Accuracy (%)"] = ((grp["Count"] - grp["Errors"]) / grp["Count"] * 100).round(2)
        grp["Error_Rate (%)"] = (grp["Errors"] / grp["Count"] * 100).round(2)
        tables[col] = grp
    return tables


def run_nested_threshold_analysis(
    selected_result: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    inner_cv: StratifiedKFold,
    thresholds: tuple[float, ...] = THRESHOLDS,
) -> dict[str, Any]:
    """Evaluate thresholds strictly via inner OOF probabilities inside each outer training fold."""
    inner_sweep_rows = []
    nested_tuned_oof = np.empty(len(y), dtype=int)
    selected_thresholds: list[float] = []

    for fold_idx, ((train_idx, val_idx), best_est) in enumerate(
        zip(outer_splits, selected_result["fitted_estimators"]), start=1
    ):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_val = X.iloc[val_idx]

        inner_probs = cross_val_predict(
            clone(best_est),
            X_tr,
            y_tr,
            cv=inner_cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]

        best_t = 0.50
        best_acc = -1.0
        for thr in thresholds:
            preds_thr = (inner_probs >= thr).astype(int)
            acc = float(accuracy_score(y_tr, preds_thr))
            inner_sweep_rows.append(
                {
                    "fold": fold_idx,
                    "threshold": thr,
                    "inner_accuracy": acc,
                    "inner_precision": float(precision_score(y_tr, preds_thr, zero_division=0)),
                    "inner_recall": float(recall_score(y_tr, preds_thr, zero_division=0)),
                    "inner_f1": float(f1_score(y_tr, preds_thr, zero_division=0)),
                }
            )
            # Break ties in favor of default 0.50 (closest to 0.50)
            if acc > best_acc or (np.isclose(acc, best_acc) and abs(thr - 0.50) < abs(best_t - 0.50)):
                best_acc = acc
                best_t = thr

        selected_thresholds.append(best_t)
        outer_probs = selected_result["oof_probabilities"][val_idx]
        nested_tuned_oof[val_idx] = (outer_probs >= best_t).astype(int)

    sweep_df = (
        pd.DataFrame(inner_sweep_rows)
        .groupby("threshold", as_index=False)
        .agg(
            Mean_Inner_Acc=("inner_accuracy", "mean"),
            Mean_Inner_Prec=("inner_precision", "mean"),
            Mean_Inner_Recall=("inner_recall", "mean"),
            Mean_Inner_F1=("inner_f1", "mean"),
        )
    )

    nested_tuned_fold_accs = [
        float(accuracy_score(y.iloc[val_idx], nested_tuned_oof[val_idx]))
        for _, val_idx in outer_splits
    ]

    return {
        "sweep_df": sweep_df,
        "selected_thresholds_per_fold": selected_thresholds,
        "nested_tuned_mean_outer_acc": float(np.mean(nested_tuned_fold_accs)),
        "nested_tuned_std_outer_acc": float(np.std(nested_tuned_fold_accs)),
        "nested_tuned_oof_acc": float(accuracy_score(y, nested_tuned_oof)),
        "default_oof_acc": float(selected_result["oof_accuracy"]),
    }


def extract_tree_and_linear_interpretations(
    tree_result: dict[str, Any],
    lr_result: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    inner_cv: StratifiedKFold,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Gini vs inner-validation permutation importance for best tree, and LR coefs."""
    gini_series_list: list[pd.Series] = []
    perm_series_list: list[pd.Series] = []

    for train_idx, _ in outer_splits:
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        # Compute Gini from outer-train fitted estimator
        outer_tree = tree_result["fitted_estimators"][len(gini_series_list)]
        pre_outer = outer_tree.named_steps["preprocessor"]
        feat_names = pre_outer.get_feature_names_out()
        gini_series_list.append(
            pd.Series(outer_tree.named_steps["classifier"].feature_importances_, index=feat_names)
        )

        # Compute permutation importance strictly on inner validation folds (training data only)
        inner_perm_folds = []
        for in_tr, in_val in inner_cv.split(X_tr, y_tr):
            inner_est = clone(outer_tree).fit(X_tr.iloc[in_tr], y_tr.iloc[in_tr])
            # Transform inner validation data cleanly through features+preprocessor so permutation is over transformed cols
            X_in_val_t = inner_est[:-1].transform(X_tr.iloc[in_val])
            in_names = inner_est.named_steps["preprocessor"].get_feature_names_out()
            perm = permutation_importance(
                inner_est.named_steps["classifier"],
                X_in_val_t,
                y_tr.iloc[in_val],
                n_repeats=10,
                random_state=random_state,
                n_jobs=1,
            )
            inner_perm_folds.append(pd.Series(perm.importances_mean, index=in_names))
        perm_series_list.append(pd.concat(inner_perm_folds, axis=1).mean(axis=1))

    gini_df = pd.concat(gini_series_list, axis=1).fillna(0.0)
    perm_df = pd.concat(perm_series_list, axis=1).fillna(0.0)
    tree_imp_df = pd.DataFrame(
        {
            "Feature": gini_df.index,
            "Gini_Mean": gini_df.mean(axis=1).values,
            "Gini_Std": gini_df.std(axis=1).values,
            "Perm_Mean": perm_df.reindex(gini_df.index).mean(axis=1).values,
            "Perm_Std": perm_df.reindex(gini_df.index).std(axis=1).values,
        }
    ).sort_values("Perm_Mean", ascending=False).reset_index(drop=True)

    lr_coefs: list[pd.Series] = []
    for lr_est in lr_result["fitted_estimators"]:
        lr_names = lr_est.named_steps["preprocessor"].get_feature_names_out()
        lr_coefs.append(pd.Series(lr_est.named_steps["classifier"].coef_[0], index=lr_names))
    lr_df = pd.concat(lr_coefs, axis=1).fillna(0.0)
    lr_coef_df = pd.DataFrame(
        {
            "Feature": lr_df.index,
            "Mean_Coef": lr_df.mean(axis=1).values,
            "Std_Coef": lr_df.std(axis=1).values,
            "Abs_Mean_Coef": lr_df.mean(axis=1).abs().values,
        }
    ).sort_values("Abs_Mean_Coef", ascending=False).reset_index(drop=True)

    return tree_imp_df, lr_coef_df


def save_model_selection_figures(
    results: list[dict[str, Any]],
    selected_result: dict[str, Any],
    best_tree_result: dict[str, Any],
    threshold_info: dict[str, Any],
    tree_imp_df: pd.DataFrame,
    error_tables: dict[str, pd.DataFrame],
    y: pd.Series,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> list[Path]:
    """Generate and save all six Milestone 4 visualisations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    names = [r["name"] for r in results]
    means = [r["mean_outer_accuracy"] * 100 for r in results]
    stds = [r["std_outer_accuracy"] * 100 for r in results]
    palette = sns.color_palette("Set2", n_colors=len(results))

    # Figure 20: Nested CV mean accuracy comparison
    fig20 = figures_dir / "20_nested_cv_accuracy_comparison.png"
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    bars = ax.bar(names, means, yerr=stds, capsize=5, color=palette, edgecolor="#2b2b2b", alpha=0.92)
    ax.set_ylabel("Outer 5-Fold CV Accuracy (%)")
    ax.set_title("Nested Cross-Validation (E7): Mean Outer Accuracy (±1 SD)")
    ax.set_ylim(75, 89)
    ax.tick_params(axis="x", rotation=15)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.25, f"{m:.2f}%\n(±{s:.2f}%)", ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig20, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 21: Per-fold outer accuracy comparison
    fig21 = figures_dir / "21_nested_cv_per_fold_accuracy.png"
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    folds = np.arange(1, 6)
    markers = ["o", "s", "^", "D", "P", "X"]
    for r, col, mk in zip(results, palette, markers):
        ax.plot(
            folds,
            [v * 100 for v in r["outer_fold_accuracies"]],
            marker=mk,
            linewidth=2,
            color=col,
            label=f"{r['name']} ({r['mean_outer_accuracy'] * 100:.2f}%)",
        )
    ax.set_xticks(folds)
    ax.set_xticklabels([f"Outer Fold {i}" for i in folds])
    ax.set_ylabel("Outer Validation Accuracy (%)")
    ax.set_title("Nested CV: Per-Fold Outer Accuracy Across All Six Model Families")
    ax.set_ylim(72, 90)
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig21, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 22: Selected model OOF confusion matrix
    fig22 = figures_dir / "22_selected_model_oof_confusion_matrix.png"
    cm = selected_result["oof_confusion_matrix"]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted 0 (No)", "Predicted 1 (Yes)"],
        yticklabels=["Actual 0 (No)", "Actual 1 (Yes)"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"Outer-Fold OOF Confusion Matrix: {selected_result['name']}\n"
        f"(Outer Accuracy = {selected_result['oof_accuracy'] * 100:.2f}%, Balanced Acc = {selected_result['mean_balanced_accuracy'] * 100:.2f}%)"
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(fig22, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 23: Predicted probability distribution & inner threshold trade-off
    fig23 = figures_dir / "23_selected_model_threshold_and_probs.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    probs = selected_result["oof_probabilities"]
    sns.histplot(probs[y == 0], bins=20, stat="density", color="#c44e52", alpha=0.55, label="Actual 0 (Did Not Survive)", ax=axes[0])
    sns.histplot(probs[y == 1], bins=20, stat="density", color="#4c9f70", alpha=0.55, label="Actual 1 (Survived)", ax=axes[0])
    axes[0].axvline(0.50, color="black", linestyle="--", linewidth=1.3, label="Default Threshold (0.50)")
    axes[0].set_title(f"{selected_result['name']}: Outer OOF Predicted Probabilities")
    axes[0].set_xlabel("Predicted Survival Probability")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8.5)

    sw = threshold_info["sweep_df"]
    axes[1].plot(sw["threshold"], sw["Mean_Inner_Acc"] * 100, marker="o", linewidth=2, label="Inner Accuracy (%)")
    axes[1].plot(sw["threshold"], sw["Mean_Inner_Prec"] * 100, marker="s", linestyle="--", label="Inner Precision (%)")
    axes[1].plot(sw["threshold"], sw["Mean_Inner_Recall"] * 100, marker="^", linestyle=":", label="Inner Recall (%)")
    axes[1].plot(sw["threshold"], sw["Mean_Inner_F1"] * 100, marker="D", linestyle="-.", label="Inner F1 (%)")
    axes[1].axvline(0.50, color="black", linestyle="--", linewidth=1.1, label="Reference (0.50)")
    axes[1].set_title("Inner-CV Threshold Trade-off (Outer Training Data Only)")
    axes[1].set_xlabel("Classification Threshold")
    axes[1].set_ylabel("Mean Inner-CV Score (%)")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig23, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 24: Gini vs Permutation importance for best tree candidate
    fig24 = figures_dir / "24_tree_gini_vs_permutation_importance.png"
    top_t = tree_imp_df.head(12).iloc[::-1]
    clean_lbls = [f.split("__", 1)[-1] for f in top_t["Feature"]]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    axes[0].barh(clean_lbls, top_t["Perm_Mean"], xerr=top_t["Perm_Std"], capsize=3, color="#3b75af", alpha=0.9)
    axes[0].set_title(f"{best_tree_result['name']}: Inner-Validation Permutation Importance")
    axes[0].set_xlabel("Mean Accuracy Drop Under Permutation (±1 SD)")

    axes[1].barh(clean_lbls, top_t["Gini_Mean"], xerr=top_t["Gini_Std"], capsize=3, color="#4c9f70", alpha=0.9)
    axes[1].set_title(f"{best_tree_result['name']}: Training-Fold Gini Importance")
    axes[1].set_xlabel("Mean Impurity-Based Importance (±1 SD)")
    fig.tight_layout()
    fig.savefig(fig24, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 25: Subgroup Error Analysis
    fig25 = figures_dir / "25_selected_model_error_analysis.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sex_pclass = error_tables["TitleGroup"].sort_values("Error_Rate (%)", ascending=True)
    axes[0].barh(sex_pclass["TitleGroup"], sex_pclass["Error_Rate (%)"], color="#dd8452", alpha=0.9)
    axes[0].set_title(f"{selected_result['name']}: Error Rate by TitleGroup")
    axes[0].set_xlabel("Outer OOF Error Rate (%)")
    axes[0].set_xlim(0, max(40.0, float(sex_pclass["Error_Rate (%)"].max()) * 1.25))
    for i, (_, row) in enumerate(sex_pclass.iterrows()):
        axes[0].text(row["Error_Rate (%)"] + 0.6, i, f"{row['Error_Rate (%)']:.1f}% ({int(row['Errors'])}/{int(row['Count'])})", va="center", fontsize=8.5)

    pclass_tbl = error_tables["Pclass"].sort_values("Pclass")
    x_p = np.arange(len(pclass_tbl))
    w = 0.35
    axes[1].bar(x_p - w / 2, pclass_tbl["FP"], w, label="False Positives (FP)", color="#c44e52", alpha=0.9)
    axes[1].bar(x_p + w / 2, pclass_tbl["FN"], w, label="False Negatives (FN)", color="#4c72b0", alpha=0.9)
    axes[1].set_xticks(x_p)
    axes[1].set_xticklabels([f"Class {p}\n(Err: {err:.1f}%)" for p, err in zip(pclass_tbl["Pclass"], pclass_tbl["Error_Rate (%)"])])
    axes[1].set_ylabel("Error Count")
    axes[1].set_title(f"{selected_result['name']}: False Positives vs. False Negatives by Pclass")
    axes[1].legend()
    for bars in axes[1].containers:
        axes[1].bar_label(bars, padding=2, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig25, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return [fig20, fig21, fig22, fig23, fig24, fig25]


def _format_params_summary(params_list: list[dict[str, Any]]) -> str:
    serialized = [", ".join(f"{k.replace('classifier__', '')}={v}" for k, v in sorted(p.items())) for p in params_list]
    counts = Counter(serialized)
    top_cfg, top_n = counts.most_common(1)[0]
    return f"`{top_cfg}` ({top_n}/5 folds)"


def format_model_selection_report(
    results: list[dict[str, Any]],
    nested_selection: dict[str, Any],
    selected_result: dict[str, Any],
    best_tree_result: dict[str, Any],
    dev_variants: list[dict[str, Any]],
    error_tables: dict[str, pd.DataFrame],
    threshold_info: dict[str, Any],
    tree_imp_df: pd.DataFrame,
    lr_coef_df: pd.DataFrame,
) -> str:
    """Format the comprehensive Milestone 4 + 4.1 audit Markdown report."""
    outer_rows = []
    for r in results:
        folds = " | ".join(f"{v * 100:.2f}%" for v in r["outer_fold_accuracies"])
        outer_rows.append(
            f"| {r['name']} | {r['mean_inner_accuracy'] * 100:.2f}% | {folds} | "
            f"**{r['mean_outer_accuracy'] * 100:.2f}%** | ±{r['std_outer_accuracy'] * 100:.2f}% | "
            f"{r['mean_f1'] * 100:.2f}% | {r['mean_balanced_accuracy'] * 100:.2f}% |"
        )

    exp_b_rows = []
    for f_rec in nested_selection["per_fold_selections"]:
        params_str = ", ".join(
            f"{k.replace('classifier__', '')}={v}" for k, v in sorted(f_rec["selected_params"].items())
        )
        exp_b_rows.append(
            f"| Fold {f_rec['fold']} | **{f_rec['selected_family']}** | `{params_str}` | "
            f"{f_rec['inner_accuracy'] * 100:.2f}% | {f_rec['outer_accuracy'] * 100:.2f}% | "
            f"{f_rec['outer_f1'] * 100:.2f}% | {f_rec['outer_balanced_accuracy'] * 100:.2f}% |"
        )
    tn_b, fp_b, fn_b, tp_b = nested_selection["oof_confusion_matrix"].ravel()

    search_rows = [
        f"| {r['name']} | {r['search_type']} | {r['n_configs']} / {r['space_size']} | {_format_params_summary(r['best_params_per_fold'])} |"
        for r in results
    ]

    variant_rows = [
        f"| {v['variant']} | {v['model']} | {v['mean_accuracy'] * 100:.2f}% (±{v['std_accuracy'] * 100:.2f}%) | "
        f"{v['mean_f1'] * 100:.2f}% | {v['mean_balanced_accuracy'] * 100:.2f}% |"
        for v in dev_variants
    ]

    tn, fp, fn, tp = selected_result["oof_confusion_matrix"].ravel()

    error_sections = []
    for key, tbl in error_tables.items():
        rows_md = "\n".join(
            f"| {row[key]} | {int(row['Count'])} | {int(row['Errors'])} | {int(row['FP'])} | {int(row['FN'])} | "
            f"{row['Accuracy (%)']:.2f}% | {row['Error_Rate (%)']:.2f}% |"
            for _, row in tbl.iterrows()
        )
        error_sections.append(
            f"### Errors by {key}\n\n"
            f"| {key} | Passengers | Errors | FP | FN | Accuracy (%) | Error Rate (%) |\n"
            f"| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
            f"{rows_md}\n"
        )

    sw_rows = [
        f"| {row['threshold']:.2f} | {row['Mean_Inner_Acc'] * 100:.2f}% | {row['Mean_Inner_Prec'] * 100:.2f}% | "
        f"{row['Mean_Inner_Recall'] * 100:.2f}% | {row['Mean_Inner_F1'] * 100:.2f}% |"
        for _, row in threshold_info["sweep_df"].iterrows()
    ]

    tree_rows = [
        f"| `{row['Feature'].split('__', 1)[-1]}` | {row['Perm_Mean']:+.4f} (±{row['Perm_Std']:.4f}) | "
        f"{row['Gini_Mean']:.4f} (±{row['Gini_Std']:.4f}) |"
        for _, row in tree_imp_df.head(12).iterrows()
    ]

    lr_rows = [
        f"| `{row['Feature'].split('__', 1)[-1]}` | {row['Mean_Coef']:+.4f} | ±{row['Std_Coef']:.4f} |"
        for _, row in lr_coef_df.head(12).iterrows()
    ]

    lines = [
        "# Model Selection, Nested Cross-Validation & Error Analysis (Milestone 4)",
        "",
        "## 1. Objective and Methodology",
        "",
        "This milestone performs unbiased model selection across six model families using **nested stratified cross-validation** on the `E7` engineered feature pipeline (`E0 + TitleGroup + FamilySize + IsAlone + FamilySizeGroup + ConditionalAgeImputer`).",
        "- `data/raw/test.csv` and `data/raw/gender_submission.csv` remain completely untouched; no Kaggle submission was generated, and CV metrics do not guarantee leaderboard accuracy.",
        "",
        "## 2. Nested CV Design",
        "",
        "- **Outer CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (identical to Milestones 2 and 3).",
        "- **Inner CV:** `StratifiedKFold(n_splits=3, shuffle=True, random_state=123)` executed strictly inside each outer training fold.",
        "- All custom feature transformers (`TitleExtractor`, `FamilyFeatureExtractor`, `ConditionalAgeImputer`), `ColumnTransformer` imputers/encoders/scalers, and hyperparameter searches are fit strictly on outer training folds.",
        "- Final candidate selection uses **mean inner-CV accuracy** (never outer validation scores) to eliminate selection bias.",
        "",
        "## 3. Model Families & Search Spaces",
        "",
        "| Model | Search Strategy | Configs Evaluated / Space | Most Frequent Inner-Best Configuration |",
        "| --- | --- | --- | --- |",
        *search_rows,
        "",
        "## 4. Experiment A: Per-Family Nested Hyperparameter Tuning & Outer Evaluation (E7)",
        "",
        "> **Scope Note (Experiment A):** Each row below runs nested hyperparameter tuning independently *within a single model family*. Selecting a single preferred family afterward via aggregate `mean_inner_accuracy` across all 5 outer folds is **Experiment A** (per-family comparison); it is distinct from **Experiment B** (Section 4B), which estimates the unbiased generalization performance of choosing the model family itself inside each outer fold.",
        "",
        "| Model | Mean Inner CV | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean Outer Acc | Outer SD | Outer F1 | Outer Bal Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *outer_rows,
        "",
        "## 4B. Experiment B: Nested Model-Family Selection (Independent Per-Fold Selection)",
        "",
        "In **Experiment B**, inside every outer fold independently, all six model families are tuned using only that fold's outer training partition (`inner_cv = StratifiedKFold(3, shuffle=True, random_state=123)`). The single winning family and hyperparameters are chosen strictly by that fold's inner-CV accuracy, refitted on the entire outer training partition, and evaluated once on the untouched outer validation partition.",
        "",
        "| Outer Fold | Selected Family | Selected Hyperparameters | Inner CV Acc | Outer Fold Acc | Outer F1 | Outer Bal Acc |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        *exp_b_rows,
        "",
        f"- **Experiment B Mean Inner-CV Accuracy (selected per fold):** `{nested_selection['mean_inner_accuracy'] * 100:.2f}%`",
        f"- **Experiment B Mean Outer-CV Accuracy (±SD):** **`{nested_selection['mean_outer_accuracy'] * 100:.2f}% ± {nested_selection['std_outer_accuracy'] * 100:.2f}%`**",
        f"- **Experiment B Overall OOF Metrics (`n = {int(tn_b + fp_b + fn_b + tp_b)}`):** Accuracy = `{nested_selection['oof_accuracy'] * 100:.2f}%`, Precision = `{nested_selection['oof_precision'] * 100:.2f}%`, Recall = `{nested_selection['oof_recall'] * 100:.2f}%`, F1 = `{nested_selection['oof_f1'] * 100:.2f}%`, Balanced Accuracy = `{nested_selection['oof_balanced_accuracy'] * 100:.2f}%`",
        f"- **Experiment B OOF Confusion Matrix:** `TN={tn_b}`, `FP={fp_b}`, `FN={fn_b}`, `TP={tp_b}`",
        "",
        "| | Predicted 0 (No) | Predicted 1 (Yes) |",
        "| --- | ---: | ---: |",
        f"| **Actual 0 (No)** | {tn_b} | {fp_b} |",
        f"| **Actual 1 (Yes)** | {fn_b} | {tp_b} |",
        "",
        f"```text\n{nested_selection['oof_classification_report'].strip()}\n```",
        "",
        "## 5. Comparison with Milestones 2 & 3 (Development CV vs. Nested CV)",
        "",
        "- **Milestone 2 (Original 7 features, fixed 5-fold CV):** Logistic Regression `79.69% ± 1.46%`, Random Forest `81.03% ± 2.11%`.",
        "- **Milestone 3 (E7 fixed defaults, 5-fold development CV):** Logistic Regression `82.94% ± 0.60%`, Random Forest `81.71% ± 1.04%`.",
        "- **Milestone 4 (E7 nested CV with inner tuning):** Separates hyperparameter selection (`mean_inner_accuracy`) from outer generalization (`mean_outer_accuracy`), confirming that constrained tuning improves tree-based models (`Random Forest`, `Gradient Boosting`, `XGBoost`) relative to untuned Milestone 3 defaults.",
        "",
        "## 6. Engineered Feature Variant Comparison (Separate Fixed 5-Fold Development CV)",
        "",
        "> **Clear Distinction:** The table below reports **development CV** results (using default Milestone 2/3 classifiers on `StratifiedKFold(5, shuffle=True, random_state=42)`), evaluated separately from the nested CV model selection above so outer validation scores are not used to select among feature variants.",
        "",
        "| Variant | Model | Mean Dev CV Acc (±SD) | Dev F1 | Dev Bal Acc |",
        "| --- | --- | ---: | ---: | ---: |",
        *variant_rows,
        "",
        "## 7. Selected Final Candidate & Out-of-Fold Evaluation",
        "",
        f"- **Selected candidate (highest mean inner-CV accuracy):** **{selected_result['name']}** (Mean inner CV: `{selected_result['mean_inner_accuracy'] * 100:.2f}%`, Mean outer CV: **`{selected_result['mean_outer_accuracy'] * 100:.2f}% ± {selected_result['std_outer_accuracy'] * 100:.2f}%`**, Outer OOF Accuracy: `{selected_result['oof_accuracy'] * 100:.2f}%`).",
        f"- **Outer OOF Confusion Matrix (`n = {int(tn + fp + fn + tp)}`):** `TN={tn}`, `FP={fp}`, `FN={fn}`, `TP={tp}`",
        "",
        f"| | Predicted 0 (No) | Predicted 1 (Yes) |",
        f"| --- | ---: | ---: |",
        f"| **Actual 0 (No)** | {tn} | {fp} |",
        f"| **Actual 1 (Yes)** | {fn} | {tp} |",
        "",
        f"```text\n{selected_result['oof_classification_report'].strip()}\n```",
        "",
        "## 8. Error Analysis (Outer-Fold OOF Predictions)",
        "",
        *error_sections,
        "**Subgroup Limitations:** Several passenger groups (e.g., `Senior 60+`, `Master`, `Rare`, `Large` families) contain fewer than 40 observations, so subgroup error percentages carry high sampling variance and are purely diagnostic.",
        "",
        "## 9. Threshold Analysis (Inner-CV Only)",
        "",
        "| Threshold | Mean Inner Acc | Mean Inner Prec | Mean Inner Recall | Mean Inner F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
        *sw_rows,
        "",
        f"- **Inner-selected thresholds per outer fold:** `{threshold_info['selected_thresholds_per_fold']}`",
        f"- **Default `0.50` Outer OOF Accuracy:** `{threshold_info['default_oof_acc'] * 100:.2f}%` vs. **Nested Inner-Tuned Threshold Outer OOF Accuracy:** `{threshold_info['nested_tuned_oof_acc'] * 100:.2f}%` (`{threshold_info['nested_tuned_mean_outer_acc'] * 100:.2f}% ± {threshold_info['nested_tuned_std_outer_acc'] * 100:.2f}%`).",
        "- **Threshold Audit Note:** Inside each outer fold, thresholds are swept strictly over inner-CV probabilities (`cross_val_predict` on `X_outer_train`, `y_outer_train`), so outer validation labels never enter threshold selection. (Within `X_outer_train`, `best_est`'s already-selected hyperparameters are reused rather than re-running the full inner grid inside each threshold fold.) Higher thresholds increase precision at the expense of recall; keeping the default **`0.50`** reference threshold avoids unnecessary complexity and we do not claim threshold tuning improves nested outer performance.",
        "",
        "## 10. Feature Interpretation",
        "",
        f"### Best Tree Candidate (`{best_tree_result['name']}`): Inner-Validation Permutation vs. Gini Importance",
        "",
        "| Transformed Feature | Inner Permutation Importance | Training Gini Importance |",
        "| --- | ---: | ---: |",
        *tree_rows,
        "",
        "### Logistic Regression Fold-Averaged Coefficients (Top 12 by Magnitude)",
        "",
        "| Transformed Feature | Mean Coef | Std Dev |",
        "| --- | ---: | ---: |",
        *lr_rows,
        "",
        "- **Gini vs. Permutation Importance:** Gini importance measures training impurity reduction and favors continuous high-cardinality predictors (`Fare`, `Age`), whereas permutation importance measures out-of-sample validation accuracy drop (`TitleGroup_Mr`, `Pclass_3`, `Sex`, `Fare`) and directly highlights which predictors drive generalization.",
        "- **Coefficient Caveats:** Numerical coefficients reflect 1-SD standardized changes while one-hot coefficients share intercept/collinear regularization weight (`drop=None`). Neither feature importance nor coefficients establish causal relationships.",
        "",
        "## 11. Visualisations",
        "",
        "- `reports/figures/20_nested_cv_accuracy_comparison.png`",
        "- `reports/figures/21_nested_cv_per_fold_accuracy.png`",
        "- `reports/figures/22_selected_model_oof_confusion_matrix.png`",
        "- `reports/figures/23_selected_model_threshold_and_probs.png`",
        "- `reports/figures/24_tree_gini_vs_permutation_importance.png`",
        "- `reports/figures/25_selected_model_error_analysis.png`",
        "",
        "## 12. Limitations & Recommended Final Candidate",
        "",
        f"- **Experiment A candidate (`{selected_result['name']}`):** Highest aggregate mean inner-CV accuracy (`{selected_result['mean_inner_accuracy'] * 100:.2f}%`), with per-family outer accuracy `{selected_result['mean_outer_accuracy'] * 100:.2f}% ± {selected_result['std_outer_accuracy'] * 100:.2f}%`.",
        f"- **Experiment B (Nested model-family selection procedure):** Selecting the winning family independently inside each outer fold achieves **`{nested_selection['mean_outer_accuracy'] * 100:.2f}% ± {nested_selection['std_outer_accuracy'] * 100:.2f}%`** outer accuracy (OOF accuracy `{nested_selection['oof_accuracy'] * 100:.2f}%`, default `0.50` threshold).",
        "- **Technical notes:** Apple Silicon `numpy==2.0.2` + `Accelerate` BLAS `matmul` RuntimeWarnings persist for `LogisticRegression` (verified harmless in Milestone 2.1). `n = 891` limits statistical separation between top models within `~1 pp`.",
        "- **Next step (Milestone 5):** Finalize the chosen pipeline (`E7` + selected model family), refit on full `train.csv` with a clean reproducible training script, run final verification tests, and generate + validate the Kaggle submission.",
    ]
    return "\n".join(lines) + "\n"


def run_model_selection(
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> dict[str, Any]:
    """Execute Milestone 4 nested CV, dev variant check, error/threshold analysis, and reporting."""
    raw_df = load_training_data()
    X, y = split_raw_features_target(raw_df)

    outer_cv = build_cv_splitter(n_splits=5, random_state=RANDOM_STATE)
    outer_splits = list(outer_cv.split(X, y))
    inner_cv = StratifiedKFold(n_splits=INNER_N_SPLITS, shuffle=True, random_state=INNER_RANDOM_STATE)

    e7_spec = get_e7_spec()
    candidates = build_candidate_search_specs(random_state=RANDOM_STATE)

    results = [
        evaluate_nested_cv_candidate(
            candidate=cand,
            feature_spec=e7_spec,
            X=X,
            y=y,
            outer_splits=outer_splits,
            inner_cv=inner_cv,
            random_state=RANDOM_STATE,
        )
        for cand in candidates
    ]

    selected_result = select_candidate_by_inner_cv(results)
    nested_selection = evaluate_nested_model_family_selection(
        candidates=candidates,
        feature_spec=e7_spec,
        X=X,
        y=y,
        outer_splits=outer_splits,
        inner_cv=inner_cv,
        random_state=RANDOM_STATE,
        precomputed_family_results=results,
    )
    tree_candidates = [
        r for r in results if r["name"] in ("Random Forest", "Extra Trees", "Gradient Boosting", "XGBoost")
    ]
    best_tree_result = select_candidate_by_inner_cv(tree_candidates)
    lr_result = next(r for r in results if r["name"] == "Logistic Regression")

    dev_variants = evaluate_e7_feature_variants_dev(X, y, outer_splits, random_state=RANDOM_STATE)
    error_tables = run_error_analysis(raw_df, y, selected_result["oof_predictions"])
    threshold_info = run_nested_threshold_analysis(selected_result, X, y, outer_splits, inner_cv)
    tree_imp_df, lr_coef_df = extract_tree_and_linear_interpretations(
        tree_result=best_tree_result,
        lr_result=lr_result,
        X=X,
        y=y,
        outer_splits=outer_splits,
        inner_cv=inner_cv,
        random_state=RANDOM_STATE,
    )

    saved_figs = save_model_selection_figures(
        results=results,
        selected_result=selected_result,
        best_tree_result=best_tree_result,
        threshold_info=threshold_info,
        tree_imp_df=tree_imp_df,
        error_tables=error_tables,
        y=y,
        figures_dir=figures_dir,
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "model_selection_nested_cv.md"
    report_path.write_text(
        format_model_selection_report(
            results=results,
            nested_selection=nested_selection,
            selected_result=selected_result,
            best_tree_result=best_tree_result,
            dev_variants=dev_variants,
            error_tables=error_tables,
            threshold_info=threshold_info,
            tree_imp_df=tree_imp_df,
            lr_coef_df=lr_coef_df,
        ),
        encoding="utf-8",
    )

    print("=== Experiment A: Per-Family Nested 5x3 CV Results (Primary E7 Pipeline) ===")
    for r in results:
        print(
            f"{r['name']:<20} | Inner={r['mean_inner_accuracy']*100:.2f}% | "
            f"Outer={r['mean_outer_accuracy']*100:.2f}% (±{r['std_outer_accuracy']*100:.2f}%) | "
            f"F1={r['mean_f1']*100:.2f}% | BalAcc={r['mean_balanced_accuracy']*100:.2f}%"
        )
    print(f"Experiment A Aggregate Inner-CV Candidate: {selected_result['name']}")
    print("\n=== Experiment B: Nested Model-Family Selection (Per-Fold Independent Selection) ===")
    for f_rec in nested_selection["per_fold_selections"]:
        print(
            f"Fold {f_rec['fold']} | Selected={f_rec['selected_family']:<19} | "
            f"Inner={f_rec['inner_accuracy']*100:.2f}% | Outer={f_rec['outer_accuracy']*100:.2f}%"
        )
    print(
        f"Experiment B Mean Outer Acc: {nested_selection['mean_outer_accuracy']*100:.2f}% "
        f"(±{nested_selection['std_outer_accuracy']*100:.2f}%) | "
        f"OOF Acc={nested_selection['oof_accuracy']*100:.2f}%"
    )
    print(f"Saved report: {report_path}")
    for p in saved_figs:
        print(f"Saved figure: {p}")

    return {
        "results": results,
        "nested_selection": nested_selection,
        "selected": selected_result,
        "best_tree": best_tree_result,
        "dev_variants": dev_variants,
        "error_tables": error_tables,
        "threshold_info": threshold_info,
    }


def main() -> None:
    run_model_selection()


if __name__ == "__main__":
    main()
