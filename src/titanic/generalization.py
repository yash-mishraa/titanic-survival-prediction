"""Milestone 10 generalization analysis: CV regimes, subgroup errors, and Kaggle public LB comparison."""

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from titanic import ARTIFACTS_DIR, REPORTS_DIR, REPORTS_FIGURES_DIR
from titanic.data import (
    RANDOM_STATE,
    load_test_data,
    load_training_data,
    select_raw_features,
    split_raw_features_target,
)
from titanic.evaluation import build_cv_splitter
from titanic.features import FamilyFeatureExtractor, TitleExtractor
from titanic.model_selection import (
    INNER_N_SPLITS,
    INNER_RANDOM_STATE,
    build_candidate_search_specs,
    evaluate_nested_cv_candidate,
    get_e7_spec,
    run_error_analysis,
)

KAGGLE_PUBLIC_LEADERBOARD_SCORE = 0.77511
EXPERIMENT_B_OUTER_MEAN = 0.8282828282828283  # 738 / 891 OOF (82.83% ± 0.60%)
EXPERIMENT_B_OUTER_STD = 0.00596244729596574
DEFAULT_FINAL_INNER_MEAN = 0.8338945005611672
DEFAULT_FINAL_INNER_STD = 0.01657106965233829


def wilson_confidence_interval(
    successes: int,
    n_obs: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute a two-sided Wilson score binomial confidence interval."""
    if n_obs <= 0:
        raise ValueError("n_obs must be positive.")
    if successes < 0 or successes > n_obs:
        raise ValueError("successes must lie between 0 and n_obs.")
    p = successes / n_obs
    z2 = z * z
    denom = 1.0 + z2 / n_obs
    center = (p + z2 / (2.0 * n_obs)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n_obs)) / n_obs)) / denom
    return max(0.0, center - half_width), min(1.0, center + half_width)


def compute_predictor_distribution_comparison(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare observable predictor proportions between train and unlabelled test sets."""
    tr_enriched = TitleExtractor().transform(FamilyFeatureExtractor().transform(train_df))
    te_enriched = TitleExtractor().transform(FamilyFeatureExtractor().transform(test_df))

    rows: list[dict[str, Any]] = []
    comparisons: list[tuple[str, list[Any]]] = [
        ("Sex", ["female", "male"]),
        ("Pclass", [1, 2, 3]),
        ("Embarked", ["C", "Q", "S"]),
        ("TitleGroup", ["Mr", "Miss", "Mrs", "Master", "Rare"]),
        ("FamilySizeGroup", ["Solo", "Small", "Large"]),
    ]
    n_tr = len(tr_enriched)
    n_te = len(te_enriched)

    for group, categories in comparisons:
        tr_counts = tr_enriched[group].value_counts(dropna=False).to_dict()
        te_counts = te_enriched[group].value_counts(dropna=False).to_dict()
        for cat in categories:
            tr_c = int(tr_counts.get(cat, 0))
            te_c = int(te_counts.get(cat, 0))
            tr_pct = tr_c / n_tr * 100.0 if n_tr else 0.0
            te_pct = te_c / n_te * 100.0 if n_te else 0.0
            rows.append(
                {
                    "Group": group,
                    "Category": str(cat),
                    "Train_Count": tr_c,
                    "Train_Pct": tr_pct,
                    "Test_Count": te_c,
                    "Test_Pct": te_pct,
                    "Diff_Pct_Pts": te_pct - tr_pct,
                }
            )

    for indicator_name, col_key in [("Age Missing", "Age"), ("Cabin Missing", "Cabin"), ("Fare Missing", "Fare")]:
        tr_c = int(tr_enriched[col_key].isna().sum())
        te_c = int(te_enriched[col_key].isna().sum())
        tr_pct = tr_c / n_tr * 100.0 if n_tr else 0.0
        te_pct = te_c / n_te * 100.0 if n_te else 0.0
        rows.append(
            {
                "Group": "Missingness",
                "Category": indicator_name,
                "Train_Count": tr_c,
                "Train_Pct": tr_pct,
                "Test_Count": te_c,
                "Test_Pct": te_pct,
                "Diff_Pct_Pts": te_pct - tr_pct,
            }
        )

    return pd.DataFrame(rows)


def _load_final_inner_cv_stats(artifacts_dir: Path = ARTIFACTS_DIR) -> tuple[float, float]:
    meta_path = artifacts_dir / "final_model_metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return float(meta["mean_inner_cv_accuracy"]), float(meta["std_inner_cv_accuracy"])
    return DEFAULT_FINAL_INNER_MEAN, DEFAULT_FINAL_INNER_STD


def evaluate_generalization(
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    precomputed_svm_result: dict[str, Any] | None = None,
    kaggle_public_score: float = KAGGLE_PUBLIC_LEADERBOARD_SCORE,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Compile SVM CV generalization metrics, subgroup errors, and sampling-uncertainty bounds."""
    if train_df is None:
        train_df = load_training_data()
    if test_df is None:
        test_df = load_test_data()

    X, y = split_raw_features_target(train_df)
    outer_splits = list(build_cv_splitter(n_splits=5, random_state=RANDOM_STATE).split(X, y))

    if precomputed_svm_result is None:
        inner_cv = StratifiedKFold(n_splits=INNER_N_SPLITS, shuffle=True, random_state=INNER_RANDOM_STATE)
        svm_candidate = next(
            c for c in build_candidate_search_specs(RANDOM_STATE) if c.name == "SVM (RBF)"
        )
        svm_res = evaluate_nested_cv_candidate(
            candidate=svm_candidate,
            feature_spec=get_e7_spec(),
            X=X,
            y=y,
            outer_splits=outer_splits,
            inner_cv=inner_cv,
            random_state=RANDOM_STATE,
        )
    else:
        svm_res = precomputed_svm_result

    final_inner_mean, final_inner_std = _load_final_inner_cv_stats(artifacts_dir=artifacts_dir)

    oof_preds = svm_res["oof_predictions"]
    oof_correct = int((oof_preds == y.to_numpy()).sum())
    n_train = len(y)
    oof_ci_low, oof_ci_high = wilson_confidence_interval(oof_correct, n_train)

    # Fold-level metrics for SVM outer CV
    fold_records: list[dict[str, Any]] = []
    for fold_idx, (_, val_idx) in enumerate(outer_splits, start=1):
        y_val = y.iloc[val_idx].to_numpy()
        p_val = oof_preds[val_idx]
        correct = int((y_val == p_val).sum())
        n_val = len(val_idx)
        ci_l, ci_h = wilson_confidence_interval(correct, n_val)
        fold_records.append(
            {
                "Fold": fold_idx,
                "N_Val": n_val,
                "Correct": correct,
                "Accuracy": float(accuracy_score(y_val, p_val)),
                "Inner_CV_Accuracy": float(svm_res["inner_scores_per_fold"][fold_idx - 1]),
                "Best_Params": svm_res["best_params_per_fold"][fold_idx - 1],
                "Positive_True_Rate": float(y_val.mean()),
                "Positive_Pred_Rate": float(p_val.mean()),
                "Wilson_CI_Low": ci_l,
                "Wilson_CI_High": ci_h,
            }
        )
    fold_table_df = pd.DataFrame(fold_records)

    # Observed OOF binomial uncertainty vs illustrative binomial intervals (actual public split N is unknown)
    n_test = len(test_df)
    uncertainty_rows: list[dict[str, Any]] = []
    for scenario, status, n_eval, p_ref in [
        ("SVM Outer CV OOF (labelled train)", "Observed", n_train, svm_res["oof_accuracy"]),
        ("Illustrative full test.csv size (if 100% public)", "Illustrative", n_test, kaggle_public_score),
        ("Illustrative half test.csv size (if 50% public)", "Illustrative", max(1, n_test // 2), kaggle_public_score),
    ]:
        k_est = int(round(p_ref * n_eval))
        se = math.sqrt(p_ref * (1.0 - p_ref) / n_eval)
        ci_l, ci_h = wilson_confidence_interval(k_est, n_eval)
        uncertainty_rows.append(
            {
                "Scenario": scenario,
                "Status": status,
                "N": n_eval,
                "Score": p_ref,
                "Binomial_SE": se,
                "Wilson_CI_Low": ci_l,
                "Wilson_CI_High": ci_h,
            }
        )
    uncertainty_df = pd.DataFrame(uncertainty_rows)
    svm_fold_sem = float(svm_res["std_outer_accuracy"] / math.sqrt(len(outer_splits)))

    error_tables = run_error_analysis(train_df, y, oof_preds)
    dist_df = compute_predictor_distribution_comparison(train_df, test_df)

    # Optional check of final refitted model predicted positive rate on unlabelled test predictors
    model_path = artifacts_dir / "final_model.joblib"
    test_pred_positive_rate: float | None = None
    if model_path.is_file():
        import joblib

        model = joblib.load(model_path)
        test_preds = model.predict(select_raw_features(test_df))
        test_pred_positive_rate = float(np.mean(test_preds))

    return {
        "svm_result": svm_res,
        "experiment_b_mean": EXPERIMENT_B_OUTER_MEAN,
        "experiment_b_std": EXPERIMENT_B_OUTER_STD,
        "final_inner_mean": final_inner_mean,
        "final_inner_std": final_inner_std,
        "kaggle_public_score": kaggle_public_score,
        "n_train": n_train,
        "n_test": n_test,
        "oof_correct": oof_correct,
        "oof_ci": (oof_ci_low, oof_ci_high),
        "train_true_positive_rate": float(y.mean()),
        "oof_pred_positive_rate": float(oof_preds.mean()),
        "test_pred_positive_rate": test_pred_positive_rate,
        "svm_fold_sem": svm_fold_sem,
        "fold_table_df": fold_table_df,
        "uncertainty_df": uncertainty_df,
        "error_tables": error_tables,
        "distribution_df": dist_df,
    }


def save_generalization_figures(
    analysis: dict[str, Any],
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> list[Path]:
    """Generate and save Milestone 10 generalization visualisations (Figures 29-30)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    svm_res = analysis["svm_result"]
    fold_df = analysis["fold_table_df"]
    kaggle_pct = analysis["kaggle_public_score"] * 100.0

    # Figure 29: Evaluation regimes & per-fold SVM accuracy vs Kaggle public LB
    fig29 = figures_dir / "29_cv_vs_kaggle_generalization_comparison.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5))

    regime_labels = [
        "Exp B\nNested CV",
        "SVM Outer\n5-Fold CV",
        "Final Full\nInner 3-Fold",
        "Kaggle Public\nLeaderboard",
    ]
    regime_vals = [
        analysis["experiment_b_mean"] * 100.0,
        svm_res["mean_outer_accuracy"] * 100.0,
        analysis["final_inner_mean"] * 100.0,
        kaggle_pct,
    ]
    regime_errs = [
        analysis["experiment_b_std"] * 100.0,
        svm_res["std_outer_accuracy"] * 100.0,
        analysis["final_inner_std"] * 100.0,
        0.0,
    ]
    regime_colors = ["#4c72b0", "#2f6b9e", "#55a868", "#c44e52"]
    x_pos = np.arange(len(regime_labels))
    bars = axes[0].bar(
        x_pos,
        regime_vals,
        yerr=regime_errs,
        capsize=5,
        color=regime_colors,
        edgecolor="#2b2b2b",
        alpha=0.92,
    )
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(regime_labels, fontsize=9)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(72.0, 88.5)
    axes[0].set_title("CV Regimes (±1 SD) vs. Kaggle Public Leaderboard")
    for idx, (bar, val, err) in enumerate(zip(bars, regime_vals, regime_errs)):
        label = f"{val:.3f}%" if idx == 3 else f"{val:.2f}%\n(±{err:.2f}%)"
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + err + 0.3, label, ha="center", va="bottom", fontsize=8.5)

    folds = fold_df["Fold"].to_numpy()
    fold_accs = fold_df["Accuracy"].to_numpy() * 100.0
    mean_acc = svm_res["mean_outer_accuracy"] * 100.0
    std_acc = svm_res["std_outer_accuracy"] * 100.0
    axes[1].plot(folds, fold_accs, marker="o", linewidth=2.2, color="#2f6b9e", label="SVM Outer Fold Accuracy")
    axes[1].axhline(mean_acc, color="#2f6b9e", linestyle="--", linewidth=1.3, label=f"SVM Outer Mean ({mean_acc:.2f}%)")
    axes[1].axhspan(mean_acc - std_acc, mean_acc + std_acc, color="#2f6b9e", alpha=0.14, label=f"±1 Fold SD (±{std_acc:.2f}%)")
    axes[1].axhline(kaggle_pct, color="#c44e52", linestyle="-.", linewidth=1.6, label=f"Kaggle Public LB ({kaggle_pct:.3f}%)")
    for f_i, f_acc in zip(folds, fold_accs):
        axes[1].text(f_i, f_acc + 0.3, f"{f_acc:.2f}%", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(folds)
    axes[1].set_xticklabels([f"Outer Fold {i}" for i in folds])
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(75.0, 87.5)
    axes[1].set_title("SVM Outer-Fold Accuracy Spread vs. Kaggle Public Score")
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig29, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 30: SVM OOF FP/FN subgroup asymmetry & observable train vs test predictor shift
    fig30 = figures_dir / "30_svm_oof_errors_and_train_test_shift.png"
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6))

    title_tbl = analysis["error_tables"]["TitleGroup"].sort_values("Errors", ascending=False)
    x_t = np.arange(len(title_tbl))
    w = 0.36
    axes[0].bar(x_t - w / 2, title_tbl["FP"], w, label="False Positives (FP)", color="#c44e52", alpha=0.9)
    axes[0].bar(x_t + w / 2, title_tbl["FN"], w, label="False Negatives (FN)", color="#4c72b0", alpha=0.9)
    axes[0].set_xticks(x_t)
    axes[0].set_xticklabels(
        [f"{t}\n(Err {err:.1f}%)" for t, err in zip(title_tbl["TitleGroup"], title_tbl["Error_Rate (%)"])]
    )
    axes[0].set_ylabel("Out-of-Fold Error Count (n = 891)")
    axes[0].set_title("SVM Outer OOF Error Asymmetry by TitleGroup")
    axes[0].legend(fontsize=8.5)
    for container in axes[0].containers:
        axes[0].bar_label(container, padding=2, fontsize=8.5)

    dist_df = analysis["distribution_df"]
    focus_items = [
        ("Sex", "female", "Sex: female"),
        ("Pclass", "1", "Pclass: 1st"),
        ("Pclass", "2", "Pclass: 2nd"),
        ("Pclass", "3", "Pclass: 3rd"),
        ("Embarked", "C", "Embarked: C"),
        ("Embarked", "S", "Embarked: S"),
        ("TitleGroup", "Mrs", "TitleGroup: Mrs"),
        ("FamilySizeGroup", "Large", "Family: Large"),
        ("Missingness", "Age Missing", "Age Missing"),
    ]
    focus_labels = []
    focus_diffs = []
    for grp, cat, lbl in focus_items:
        match = dist_df[(dist_df["Group"] == grp) & (dist_df["Category"] == cat)]
        if not match.empty:
            focus_labels.append(lbl)
            focus_diffs.append(float(match.iloc[0]["Diff_Pct_Pts"]))
    y_f = np.arange(len(focus_labels))
    bar_colors = ["#55a868" if val >= 0 else "#dd8452" for val in focus_diffs]
    axes[1].barh(y_f, focus_diffs, color=bar_colors, edgecolor="#2b2b2b", alpha=0.9)
    axes[1].axvline(0.0, color="#2b2b2b", linewidth=1.0, linestyle="--")
    axes[1].set_yticks(y_f)
    axes[1].set_yticklabels(focus_labels)
    axes[1].set_xlabel("Test Share Minus Train Share (Percentage Points)")
    axes[1].set_title(f"Observable Predictor Proportions: Test (n={analysis['n_test']}) vs. Train (n={analysis['n_train']})")
    max_abs = max(8.0, float(np.max(np.abs(focus_diffs))) * 1.25)
    axes[1].set_xlim(-max_abs, max_abs)
    for idx, val in enumerate(focus_diffs):
        ha = "left" if val >= 0 else "right"
        offset = 0.2 if val >= 0 else -0.2
        axes[1].text(val + offset, idx, f"{val:+.2f} pp", va="center", ha=ha, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig30, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return [fig29, fig30]


def format_generalization_report(analysis: dict[str, Any]) -> str:
    """Format the Milestone 10 generalization analysis Markdown report."""
    svm_res = analysis["svm_result"]
    cm = svm_res["oof_confusion_matrix"]
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    ci_l, ci_h = analysis["oof_ci"]
    kaggle_pct = analysis["kaggle_public_score"] * 100.0
    gap_vs_svm = (svm_res["mean_outer_accuracy"] - analysis["kaggle_public_score"]) * 100.0
    gap_vs_exp_b = (analysis["experiment_b_mean"] - analysis["kaggle_public_score"]) * 100.0

    lines = [
        "# Generalization Analysis — Cross-Validation vs. Kaggle Public Leaderboard (Milestone 10)",
        "",
        "## 1. Executive Summary",
        "",
        f"This report investigates the evaluation gap between internal cross-validation estimates on the labelled Kaggle training manifest (`n = {analysis['n_train']}`) and the accepted external Kaggle public leaderboard score (**`{analysis['kaggle_public_score']:.5f}` / `{kaggle_pct:.3f}%`**).",
        "- No model hyperparameters, thresholds, features, or test predictions were modified in response to the leaderboard score.",
        "- Ground-truth Kaggle test labels and the public/private leaderboard split ratio remain unknown and untouched.",
        "",
        "## 2. Evaluation Regimes Compared (Not Directly Interchangeable)",
        "",
        "| Metric | Score | Variability / Scope | What It Actually Measures |",
        "| --- | ---: | --- | --- |",
        f"| Nested CV **Experiment B** (per-fold family selection) | **{analysis['experiment_b_mean'] * 100:.2f}%** | ±{analysis['experiment_b_std'] * 100:.2f}% across 5 outer folds (`n = {analysis['n_train']}`) | Unbiased estimate of the *entire model-family + hyperparameter selection procedure* evaluated inside random 80/20 stratified splits of `train.csv`. |",
        f"| **Experiment A: SVM (RBF)** outer 5-fold CV | **{svm_res['mean_outer_accuracy'] * 100:.2f}%** | ±{svm_res['std_outer_accuracy'] * 100:.2f}% across folds; descriptive OOF 95% Wilson CI `[{ci_l * 100:.2f}%, {ci_h * 100:.2f}%]` | Out-of-fold accuracy of RBF SVM with inner-tuned `(C, gamma)` on `E7`, conditioned on having chosen SVM across the 5 folds. |",
        f"| Final full-data **inner 3-fold CV** | **{analysis['final_inner_mean'] * 100:.2f}%** | ±{analysis['final_inner_std'] * 100:.2f}% across 3 inner folds (`n = {analysis['n_train']}`) | Post-selection inner-CV score used to pick `SVM (RBF, C=1.0, gamma=0.05)` among 6 families on all `{analysis['n_train']}` training rows (carries selection optimism). |",
        f"| **Kaggle Public Leaderboard** | **{kaggle_pct:.3f}%** (`{analysis['kaggle_public_score']:.5f}`) | External unlabelled subset of `test.csv` (`n = {analysis['n_test']}`) | Single-point accuracy on Kaggle's public leaderboard partition only — **not** an estimate of performance on the entire test set or unseen distributions. |",
        "",
        f"Compared to the public leaderboard (`{kaggle_pct:.3f}%`), the observed difference is **`{gap_vs_svm:+.2f}` percentage points** relative to SVM outer CV (`{svm_res['mean_outer_accuracy'] * 100:.2f}%`) and **`{gap_vs_exp_b:+.2f}` percentage points** relative to Experiment B (`{analysis['experiment_b_mean'] * 100:.2f}%`).",
        "",
        "## 3. Why These Metrics Differ",
        "",
        "1. **Selection scope vs. final refit:** Experiment B (`82.83%`) includes the uncertainty of switching model families across folds (selecting Random Forest twice, SVM twice, and XGBoost once), whereas final inner CV (`83.39%`) optimizes across all six candidate families directly on all `891` rows.",
        "2. **Internal random splits vs. external test partition:** Stratified CV tests generalization to i.i.d. random 20% slices of `train.csv`, whereas Kaggle's test set is a fixed, disjoint 418-passenger partition whose public leaderboard evaluates only a subset of `test.csv` (exact split proportion undisclosed).",
        "3. **Single-point external draw vs. fold averaging:** Cross-validation averages across 5 folds (`891` distinct predictions); a single leaderboard number reflects one fixed finite realization with no cross-fold variance averaging.",
        "",
        "## 4. SVM Outer-Fold Variation & Subgroup Error Patterns",
        "",
        "| Outer Fold | N | Inner CV Acc | Outer Fold Acc | Fold 95% Wilson CI | Selected SVM Params |",
        "| ---: | ---: | ---: | ---: | --- | --- |",
    ]

    for _, row in analysis["fold_table_df"].iterrows():
        params_str = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in sorted(row["Best_Params"].items()))
        lines.append(
            f"| Fold {int(row['Fold'])} | {int(row['N_Val'])} | {row['Inner_CV_Accuracy'] * 100:.2f}% | "
            f"**{row['Accuracy'] * 100:.2f}%** | `[{row['Wilson_CI_Low'] * 100:.2f}%, {row['Wilson_CI_High'] * 100:.2f}%]` | `{params_str}` |"
        )

    lines.extend(
        [
            "",
            f"- **SVM Outer OOF Confusion Matrix (`n = {analysis['n_train']}`):** `TN={tn}`, `FP={fp}`, `FN={fn}`, `TP={tp}` (Accuracy `{svm_res['oof_accuracy'] * 100:.2f}%`, Balanced Accuracy `{svm_res['mean_balanced_accuracy'] * 100:.2f}%`, F1 `{svm_res['mean_f1'] * 100:.2f}%`).",
            f"- **Prediction Rate Calibration Check:** Actual training survival rate is `{analysis['train_true_positive_rate'] * 100:.2f}%`, SVM outer OOF predicted positive rate is `{analysis['oof_pred_positive_rate'] * 100:.2f}%`, and the refitted final model predicts positive on `{analysis['test_pred_positive_rate'] * 100:.2f}%` of `test.csv`." if analysis["test_pred_positive_rate"] is not None else f"- **Prediction Rate Calibration Check:** Actual training survival rate is `{analysis['train_true_positive_rate'] * 100:.2f}%` and SVM outer OOF predicted positive rate is `{analysis['oof_pred_positive_rate'] * 100:.2f}%`.",
            "",
            "### Subgroup Error Structure (`Sex`, `Pclass`, `TitleGroup`)",
            "",
            "| Subgroup Slice | Count | Errors | FP | FN | Accuracy (%) | Error Rate (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for grp_name in ("Sex", "Pclass", "TitleGroup"):
        tbl = analysis["error_tables"][grp_name]
        for _, row in tbl.iterrows():
            lines.append(
                f"| `{grp_name}={row[grp_name]}` | {int(row['Count'])} | {int(row['Errors'])} | "
                f"{int(row['FP'])} | {int(row['FN'])} | {row['Accuracy (%)']:.2f}% | {row['Error_Rate (%)']:.2f}% |"
            )

    sex_tbl = analysis["error_tables"]["Sex"].set_index("Sex")
    male_fn = int(sex_tbl.loc["male", "FN"]) if "male" in sex_tbl.index else 0
    male_fp = int(sex_tbl.loc["male", "FP"]) if "male" in sex_tbl.index else 0
    female_fp = int(sex_tbl.loc["female", "FP"]) if "female" in sex_tbl.index else 0
    female_fn = int(sex_tbl.loc["female", "FN"]) if "female" in sex_tbl.index else 0

    lines.extend(
        [
            "",
            f"- **Key asymmetric error pattern:** Male errors are predominantly False Negatives (`{male_fn} FN` vs. `{male_fp} FP`), reflecting adult men who survived unexpectedly under a predominantly negative baseline rule, whereas female errors are predominantly False Positives (`{female_fp} FP` vs. `{female_fn} FN`, concentrated in 3rd-class / `Miss` and `Mrs` subgroups).",
            "",
            "## 5. Statistical Uncertainty Measures & Observable Predictor Differences",
            "",
            "### Distinguishing Cross-Validation vs. Binomial Uncertainty",
            "",
            f"- **Outer-fold sample SD (`±{svm_res['std_outer_accuracy'] * 100:.2f} pp`):** Measures spread across the `5` outer validation fold accuracies (`{analysis['fold_table_df']['Accuracy'].min() * 100:.2f}%–{analysis['fold_table_df']['Accuracy'].max() * 100:.2f}%`), not the standard error on an independent test set.",
            f"- **Nominal SE of the 5-fold mean (`{svm_res['std_outer_accuracy'] * 100:.2f}% / √5 = ±{analysis['svm_fold_sem'] * 100:.2f} pp`):** Descriptive standard error across correlated folds; because every pair of 5-fold outer training sets shares `75%` of training rows, this nominal SE understates true generalization variance and cannot be added to test binomial SE.",
            f"- **Descriptive pooled OOF binomial SE (`±{float(analysis['uncertainty_df'].iloc[0]['Binomial_SE']) * 100:.2f} pp`, 95% Wilson CI `[{ci_l * 100:.2f}%, {ci_h * 100:.2f}%]`):** Treats the `n = {analysis['n_train']}` out-of-fold indicators as Bernoulli trials; this is a **descriptive** uncertainty interval (not a fully calibrated generalization confidence interval), because fold training sets overlap by `75%` and predictions remain conditioned on the single 891-row manifest and fixed SVM choice.",
            "- **Independent leaderboard uncertainty:** Kaggle's public/private partition size `n_public` is **not disclosed**, so exact leaderboard SE and confidence intervals are unknown. Any binomial calculation below for `test.csv` sizes is strictly **illustrative**, not observed test-set evidence.",
            "",
            "| Scenario | Basis | N | Reference Score | Binomial SE | 95% Wilson CI |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )

    for _, row in analysis["uncertainty_df"].iterrows():
        lines.append(
            f"| {row['Scenario']} | {row['Status']} | {int(row['N'])} | {row['Score'] * 100:.3f}% | "
            f"±{row['Binomial_SE'] * 100:.2f} pp | `[{row['Wilson_CI_Low'] * 100:.2f}%, {row['Wilson_CI_High'] * 100:.2f}%]` |"
        )

    lines.extend(
        [
            "",
            "> **Boundary on Interpretation:** These separate intervals show that small samples carry substantial uncertainty, **not** that sampling variability explains or accounts for the observed `5.88 pp` difference. Without ground-truth test labels or the true public subset size, finite-sample noise, undisclosed public-split selection, and outcome differences across partitions cannot be separated.",
            "",
            "### Observable Predictor Distribution Comparison (`train.csv` vs. Unlabelled `test.csv`)",
            "",
            "| Group | Category | Train Share | Test Share | Test − Train (pp) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )

    for _, row in analysis["distribution_df"].iterrows():
        lines.append(
            f"| {row['Group']} | `{row['Category']}` | {row['Train_Pct']:.2f}% ({int(row['Train_Count'])}) | "
            f"{row['Test_Pct']:.2f}% ({int(row['Test_Count'])}) | {row['Diff_Pct_Pts']:+.2f} |"
        )

    dist_lookup = {
        (row["Group"], row["Category"]): row["Diff_Pct_Pts"]
        for _, row in analysis["distribution_df"].iterrows()
    }
    emb_c_diff = dist_lookup.get(("Embarked", "C"), 0.0)
    mrs_diff = dist_lookup.get(("TitleGroup", "Mrs"), 0.0)
    emb_s_diff = dist_lookup.get(("Embarked", "S"), 0.0)

    lines.extend(
        [
            "",
            "### Visualizations",
            "",
            "![CV Regimes vs Kaggle Public Leaderboard](figures/29_cv_vs_kaggle_generalization_comparison.png)",
            "",
            "![SVM OOF Error Asymmetry and Train vs Test Predictor Differences](figures/30_svm_oof_errors_and_train_test_shift.png)",
            "",
            "## 6. Evidence Boundaries & Limitations",
            "",
            f"- **No causal attribution of the leaderboard gap:** Small predictor shifts exist (`test.csv` differs in `Embarked=C` `{emb_c_diff:+.2f} pp`, `TitleGroup=Mrs` `{mrs_diff:+.2f} pp`, and `Embarked=S` `{emb_s_diff:+.2f} pp`), and unlabelled `test.csv` outcomes could differ in hard-to-predict subgroups (`Pclass=1` men or `Pclass=3` women), **but without ground-truth test labels we cannot separate distribution shift from finite-sample variance or public/private split selection.**",
            "- **No evidence of CV leakage:** All feature transformers, age imputers, scalers, and hyperparameter searches were strictly isolated within training folds and verified by unit tests.",
            "- **Single leaderboard score discipline:** Tuning thresholds, features, or model families against `77.511%` would leak the public leaderboard and invalidate generalization estimates.",
            "",
            "## 7. Reproducibility",
            "",
            "```bash",
            "source .venv/bin/activate",
            "PYTHONPATH=src python -m titanic.generalization",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_generalization(
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Execute Milestone 10 generalization analysis and persist report and figures."""
    analysis = evaluate_generalization(artifacts_dir=artifacts_dir)
    figure_paths = save_generalization_figures(analysis=analysis, figures_dir=figures_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "generalization_analysis.md"
    report_path.write_text(format_generalization_report(analysis), encoding="utf-8")

    return {
        **analysis,
        "figure_paths": figure_paths,
        "report_path": report_path,
    }


def main() -> None:
    res = run_generalization()
    svm_res = res["svm_result"]
    print(f"Experiment B Nested Outer CV: {res['experiment_b_mean'] * 100:.2f}% (±{res['experiment_b_std'] * 100:.2f}%)")
    print(f"SVM-Specific Outer 5-Fold CV: {svm_res['mean_outer_accuracy'] * 100:.2f}% (±{svm_res['std_outer_accuracy'] * 100:.2f}%)")
    print(f"Final Full-Data Inner 3-Fold CV: {res['final_inner_mean'] * 100:.2f}% (±{res['final_inner_std'] * 100:.2f}%)")
    print(f"Kaggle Public Leaderboard: {res['kaggle_public_score'] * 100:.3f}% ({res['kaggle_public_score']:.5f})")
    print(f"Saved report: {res['report_path']}")
    for fig_path in res["figure_paths"]:
        print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
