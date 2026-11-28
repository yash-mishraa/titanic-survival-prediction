"""Reproducible stratified cross-validation and out-of-fold evaluation."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from titanic.data import RANDOM_STATE


def build_cv_splitter(n_splits: int = 5, random_state: int = RANDOM_STATE) -> StratifiedKFold:
    """Create the shared stratified k-fold cross-validator."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def evaluate_model_cv(
    name: str,
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Fit and evaluate an unfitted pipeline across fixed CV splits with OOF tracking."""
    n_samples = len(y)
    oof_predictions = np.empty(n_samples, dtype=int)
    seen_mask = np.zeros(n_samples, dtype=bool)

    fold_accuracies: list[float] = []
    fold_precisions: list[float] = []
    fold_recalls: list[float] = []
    fold_f1s: list[float] = []
    fold_balanced_accs: list[float] = []

    for train_idx, val_idx in splits:
        if seen_mask[val_idx].any():
            raise ValueError("Validation indices overlap across folds.")
        seen_mask[val_idx] = True

        fold_model = clone(pipeline)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        y_val = y.iloc[val_idx]
        preds = fold_model.predict(X.iloc[val_idx])
        oof_predictions[val_idx] = preds

        fold_accuracies.append(float(accuracy_score(y_val, preds)))
        fold_precisions.append(float(precision_score(y_val, preds, zero_division=0)))
        fold_recalls.append(float(recall_score(y_val, preds, zero_division=0)))
        fold_f1s.append(float(f1_score(y_val, preds, zero_division=0)))
        fold_balanced_accs.append(float(balanced_accuracy_score(y_val, preds)))

    if not seen_mask.all():
        raise ValueError("Not every training observation received an out-of-fold prediction.")

    return {
        "name": name,
        "fold_accuracies": fold_accuracies,
        "mean_accuracy": float(np.mean(fold_accuracies)),
        "std_accuracy": float(np.std(fold_accuracies)),
        "mean_precision": float(np.mean(fold_precisions)),
        "mean_recall": float(np.mean(fold_recalls)),
        "mean_f1": float(np.mean(fold_f1s)),
        "mean_balanced_accuracy": float(np.mean(fold_balanced_accs)),
        "oof_predictions": oof_predictions,
        "oof_accuracy": float(accuracy_score(y, oof_predictions)),
        "oof_confusion_matrix": confusion_matrix(y, oof_predictions, labels=[0, 1]),
        "oof_classification_report": classification_report(
            y,
            oof_predictions,
            labels=[0, 1],
            target_names=["0 (Did not survive)", "1 (Survived)"],
            zero_division=0,
        ),
    }


def evaluate_models_cv(
    X: pd.DataFrame,
    y: pd.Series,
    models: dict[str, Pipeline],
    cv: StratifiedKFold,
) -> list[dict[str, Any]]:
    """Evaluate all baseline models on identical StratifiedKFold splits."""
    splits = list(cv.split(X, y))
    return [
        evaluate_model_cv(name=name, pipeline=pipeline, X=X, y=y, splits=splits)
        for name, pipeline in models.items()
    ]
