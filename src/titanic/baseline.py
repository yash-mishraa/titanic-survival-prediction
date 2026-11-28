"""Reproducible CLI entry point for Milestone 2 baseline evaluation."""

import sys
from pathlib import Path
from typing import Any

# Allow running directly as `python src/titanic/baseline.py` without PYTHONPATH=src.
_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from titanic import REPORTS_DIR, REPORTS_FIGURES_DIR
from titanic.data import (
    CATEGORICAL_FEATURES,
    EXCLUDED_COLUMNS,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    load_training_data,
    split_features_target,
)
from titanic.evaluation import build_cv_splitter, evaluate_models_cv
from titanic.preprocessing import build_baseline_models


def select_best_model(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the model result with the highest mean cross-validation accuracy."""
    return max(results, key=lambda r: (r["mean_accuracy"], -r["std_accuracy"]))


def save_baseline_figures(
    results: list[dict[str, Any]],
    best_result: dict[str, Any],
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> list[Path]:
    """Generate and save the three Milestone 2 comparison figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    names = [r["name"] for r in results]
    means = [r["mean_accuracy"] * 100 for r in results]
    stds = [r["std_accuracy"] * 100 for r in results]

    # 1. Mean CV accuracy comparison with SD error bars
    fig1_path = figures_dir / "13_baseline_cv_accuracy_comparison.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#8c8c8c", "#3b75af", "#c44e52", "#4c9f70"]
    bars = ax.bar(names, means, yerr=stds, capsize=6, color=colors, alpha=0.9, edgecolor="#2b2b2b")
    ax.set_ylabel("5-Fold CV Accuracy (%)")
    ax.set_title("Baseline Models: Mean 5-Fold Stratified CV Accuracy (±1 SD)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=12)
    for bar, mean_val, std_val in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean_val + std_val + 2.0,
            f"{mean_val:.2f}%\n(±{std_val:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Per-fold accuracy comparison
    fig2_path = figures_dir / "14_baseline_per_fold_accuracy.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    folds = np.arange(1, len(results[0]["fold_accuracies"]) + 1)
    markers = ["o", "s", "^", "D"]
    for res, color, marker in zip(results, colors, markers):
        fold_pcts = [v * 100 for v in res["fold_accuracies"]]
        ax.plot(
            folds,
            fold_pcts,
            marker=marker,
            linewidth=2,
            label=f"{res['name']} (Mean: {res['mean_accuracy'] * 100:.2f}%)",
            color=color,
        )
    ax.set_xticks(folds)
    ax.set_xticklabels([f"Fold {i}" for i in folds])
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("Baseline Models: Per-Fold Accuracy Across Identical 5-Fold Splits")
    ax.set_ylim(44, 90)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Best baseline out-of-fold confusion matrix
    fig3_path = figures_dir / "15_best_baseline_oof_confusion_matrix.png"
    cm = best_result["oof_confusion_matrix"]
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
        f"Out-of-Fold Confusion Matrix: {best_result['name']}\n"
        f"(5-Fold OOF Accuracy = {best_result['oof_accuracy'] * 100:.2f}%)"
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(fig3_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return [fig1_path, fig2_path, fig3_path]


def format_report_markdown(
    results: list[dict[str, Any]],
    best_result: dict[str, Any],
    n_samples: int,
) -> str:
    """Build the Markdown report for reports/baseline_model_comparison.md."""
    fold_header = " | ".join(f"Fold {i}" for i in range(1, 6))
    per_fold_rows = []
    for r in results:
        folds_str = " | ".join(f"{v * 100:.2f}%" for v in r["fold_accuracies"])
        per_fold_rows.append(
            f"| {r['name']} | {folds_str} | {r['mean_accuracy'] * 100:.2f}% | ±{r['std_accuracy'] * 100:.2f}% |"
        )

    summary_rows = []
    for r in results:
        summary_rows.append(
            f"| {r['name']} | {r['mean_accuracy'] * 100:.2f}% (±{r['std_accuracy'] * 100:.2f}%) | "
            f"{r['oof_accuracy'] * 100:.2f}% | {r['mean_precision'] * 100:.2f}% | "
            f"{r['mean_recall'] * 100:.2f}% | {r['mean_f1'] * 100:.2f}% | {r['mean_balanced_accuracy'] * 100:.2f}% |"
        )

    cm_sections = []
    for r in results:
        tn, fp, fn, tp = r["oof_confusion_matrix"].ravel()
        cm_sections.append(
            f"### {r['name']} (OOF Accuracy: {r['oof_accuracy'] * 100:.2f}%)\n\n"
            f"| | Predicted 0 (No) | Predicted 1 (Yes) |\n"
            f"| --- | ---: | ---: |\n"
            f"| **Actual 0 (No)** | {tn} | {fp} |\n"
            f"| **Actual 1 (Yes)** | {fn} | {tp} |\n\n"
            f"```text\n{r['oof_classification_report'].strip()}\n```"
        )

    lines = [
        "# Baseline Model Comparison Report (Milestone 2)",
        "",
        "## 1. Dataset and Validation Setup",
        "",
        f"- **Dataset:** `data/raw/train.csv` (`n = {n_samples}` observations; binary target `Survived`: `0` = negative, `1` = positive).",
        "- **Test Set Safeguard:** `data/raw/test.csv` and `data/raw/gender_submission.csv` were **not** used for validation, preprocessing fitting, or model selection. No Kaggle submission was generated, and no claims are made about Kaggle leaderboard performance.",
        "- **Primary Evaluation Metric:** Classification accuracy (`mean ± std` across 5 folds), supplemented by precision, recall, F1-score, and balanced accuracy (`zero_division=0`).",
        "",
        "## 2. Features Used",
        "",
        f"- **Numerical features ({len(NUMERICAL_FEATURES)}):** {', '.join(f'`{c}`' for c in NUMERICAL_FEATURES)}",
        f"- **Categorical features ({len(CATEGORICAL_FEATURES)}):** {', '.join(f'`{c}`' for c in CATEGORICAL_FEATURES)}",
        f"- **Explicitly excluded columns ({len(EXCLUDED_COLUMNS)}):** {', '.join(f'`{c}`' for c in EXCLUDED_COLUMNS)} (no derived or engineered features created in Milestone 2).",
        "",
        "## 3. Preprocessing Decisions",
        "",
        "All transformations are encapsulated inside a `scikit-learn` `ColumnTransformer` + `Pipeline` so they are cloned and fitted **strictly within each training fold**:",
        "- **Numerical pipeline:** `SimpleImputer(strategy=\"median\")` for all models; `StandardScaler()` added for Logistic Regression.",
        "- **Categorical pipeline:** `SimpleImputer(strategy=\"most_frequent\")` followed by `OneHotEncoder(handle_unknown=\"ignore\", sparse_output=False)`.",
        "",
        "## 4. Cross-Validation Configuration",
        "",
        "- **Splitter:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`",
        "- **Shared splits:** All four models are evaluated on identical fold indices, and every training observation receives exactly one out-of-fold prediction.",
        "",
        "## 5. Model Configurations",
        "",
        "| Model | Configuration | Numerical Scaling |",
        "| --- | --- | --- |",
        "| Dummy (Most Frequent) | `DummyClassifier(strategy=\"most_frequent\")` | No |",
        "| Logistic Regression | `LogisticRegression(max_iter=1000, random_state=42)` | Yes (`StandardScaler`) |",
        "| Decision Tree | `DecisionTreeClassifier(random_state=42)` | No |",
        "| Random Forest | `RandomForestClassifier(n_estimators=200, random_state=42)` | No |",
        "",
        "## 6. Per-Fold Accuracy Results",
        "",
        f"| Model | {fold_header} | Mean Accuracy | Std Dev |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *per_fold_rows,
        "",
        "## 7. Overall Cross-Validation Summary",
        "",
        "| Model | Mean CV Accuracy (±SD) | OOF Accuracy | Mean Precision | Mean Recall | Mean F1 | Mean Balanced Accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *summary_rows,
        "",
        "> **Milestone 1 Reference (Training-Set Only):** The simple gender-only rule (`Sex == \"female\"`) evaluated in Milestone 1 achieved **78.68%** (`701 / 891`) **training-set accuracy**. It is shown strictly as a historical reference and is **not** a cross-validation score.",
        "",
        "## 8. Out-of-Fold Confusion Matrices & Classification Reports",
        "",
        *cm_sections,
        "## 9. Visualisations",
        "",
        "- `reports/figures/13_baseline_cv_accuracy_comparison.png` — Mean 5-fold CV accuracy with ±1 SD error bars.",
        "- `reports/figures/14_baseline_per_fold_accuracy.png` — Fold-by-fold accuracy across identical splits.",
        "- `reports/figures/15_best_baseline_oof_confusion_matrix.png` — Out-of-fold confusion matrix for the best-performing baseline.",
        "",
        "## 10. Model Comparison & Best-Performing Baseline",
        "",
        f"- **Best-performing baseline (by mean 5-fold CV accuracy):** **{best_result['name']}** with **{best_result['mean_accuracy'] * 100:.2f}% (±{best_result['std_accuracy'] * 100:.2f}%)** mean CV accuracy (OOF accuracy: **{best_result['oof_accuracy'] * 100:.2f}%**).",
        "- All three learned baselines beat the majority-class `DummyClassifier` (`61.62%`), confirming real predictive signal in the raw baseline features.",
        "- Unpruned `DecisionTreeClassifier` trails both `LogisticRegression` and `RandomForestClassifier`, consistent with higher variance on a small (`n = 891`) tabular dataset.",
        "",
        "## 11. Limitations of the Current Baseline",
        "",
        "- **Excluded high-signal raw fields:** `Name` (titles/social roles), `Cabin` (deck/presence), and `Ticket` (group sharing) are excluded in Milestone 2.",
        "- **Coarse missing-value handling:** Global fold-level median `Age` imputation ignores strong `Title`/`Pclass` age differences observed in EDA, and `Age` missingness itself is not yet encoded.",
        "- **Unmodeled feature interactions & skew:** `Fare` remains unlogged, `SibSp`/`Parch` are not yet combined into `FamilySize`/`IsAlone`, and linear Logistic Regression lacks explicit `Sex × Pclass` interaction terms.",
        "- **No hyperparameter tuning:** Models use simple defaults; tree depth/regularization have not been tuned.",
        "",
        "## 12. Numerical Stability & RuntimeWarning Investigation (Milestone 2.1)",
        "",
        "- **Observed warnings:** On Apple Silicon (`aarch64 darwin`) with `numpy==2.0.2` (built against Apple `Accelerate` BLAS) and `scikit-learn==1.6.1`, `LogisticRegression` emits `RuntimeWarning` (`divide by zero`, `overflow`, and `invalid value encountered in matmul`) at three `matmul` (`@`) call sites: `sklearn/linear_model/_linear_loss.py:200`, `sklearn/linear_model/_linear_loss.py:330`, and `sklearn/utils/extmath.py:203` (9 unique warnings per CV fold under Python's default warning filter; 0 warnings during preprocessing).",
        "- **Root cause:** Upstream Apple Silicon `Accelerate` BLAS + `numpy==2.0.2` interaction, not invalid input data or pipeline instability. A minimal pure-NumPy reproduction with finite standard normal arrays (`rng.standard_normal((712, 12)) @ rng.standard_normal(12)`) triggers the exact same three warnings, whereas `max |A @ b - sum(A * b)| = 3.55e-15`. Removing one-hot collinearity (`drop=\"first\"`, condition number `6.60`), setting `VECLIB_MAXIMUM_THREADS=1`, and switching to `solver=\"liblinear\"` (which still triggers `extmath.py:203` during `predict`) do not eliminate the hardware FPU status-flag warnings.",
        "- **Numerical reliability verification:** Across all 5 folds, preprocessed matrices are 100% finite, `LogisticRegression` converges in `14–22` iterations (`max_iter=1000`) with finite coefficients (`max |coef| = 1.4152`), `decision_function` and `predict_proba` match BLAS-free elementwise reference arithmetic within `1.78e-15` and `2.22e-16` respectively, and `lbfgs` vs. `liblinear` produce `100.00%` identical out-of-fold predictions (`891 / 891`, `79.69%` mean CV accuracy).",
        "- **Resolution:** No warning suppression or arbitrary dependency change was introduced; numerical reliability is verified via regression tests in `tests/test_baseline_pipeline.py`.",
    ]
    return "\n".join(lines) + "\n"


def print_console_summary(results: list[dict[str, Any]], best_result: dict[str, Any]) -> None:
    """Print a concise baseline comparison table to stdout."""
    print(f"=== Milestone 2 Baseline 5-Fold Stratified CV (random_state={RANDOM_STATE}) ===")
    header = f"{'Model':<24} {'Mean Acc':>10} {'Std':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'BalAcc':>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<24} "
            f"{r['mean_accuracy'] * 100:>9.2f}% "
            f"{r['std_accuracy'] * 100:>7.2f}% "
            f"{r['mean_precision'] * 100:>7.2f}% "
            f"{r['mean_recall'] * 100:>7.2f}% "
            f"{r['mean_f1'] * 100:>7.2f}% "
            f"{r['mean_balanced_accuracy'] * 100:>7.2f}%"
        )
    print(
        f"\nBest baseline: {best_result['name']} "
        f"({best_result['mean_accuracy'] * 100:.2f}% ± {best_result['std_accuracy'] * 100:.2f}%)"
    )


def run_baseline_evaluation(
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> list[dict[str, Any]]:
    """Run end-to-end Milestone 2 baseline evaluation, saving figures and Markdown report."""
    df = load_training_data()
    X, y = split_features_target(df)
    cv = build_cv_splitter(n_splits=5, random_state=RANDOM_STATE)
    models = build_baseline_models(random_state=RANDOM_STATE)

    results = evaluate_models_cv(X=X, y=y, models=models, cv=cv)
    best_result = select_best_model(results)

    print_console_summary(results, best_result)
    saved_figures = save_baseline_figures(results, best_result, figures_dir=figures_dir)

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "baseline_model_comparison.md"
    report_path.write_text(
        format_report_markdown(results, best_result, n_samples=len(y)),
        encoding="utf-8",
    )

    print(f"Saved report: {report_path}")
    for fig_path in saved_figures:
        print(f"Saved figure: {fig_path}")

    return results


def main() -> None:
    run_baseline_evaluation()


if __name__ == "__main__":
    main()
