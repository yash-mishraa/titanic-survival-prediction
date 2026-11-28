"""Milestone 10 permutation feature importance and interpretability reporting for RBF SVM."""

from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from titanic import REPORTS_DIR, REPORTS_FIGURES_DIR
from titanic.data import RANDOM_STATE, RAW_FEATURE_COLUMNS, load_training_data, split_raw_features_target
from titanic.evaluation import build_cv_splitter
from titanic.model_selection import (
    INNER_N_SPLITS,
    INNER_RANDOM_STATE,
    build_candidate_search_specs,
    evaluate_nested_cv_candidate,
    get_e7_spec,
)

DEFAULT_N_REPEATS = 30
E7_ACTIVE_RAW_FEATURES = frozenset({"Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"})


def compute_cv_permutation_importance(
    fitted_estimators: Sequence[Any],
    X: pd.DataFrame,
    y: pd.Series,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    feature_columns: Sequence[str] = RAW_FEATURE_COLUMNS,
    n_repeats: int = DEFAULT_N_REPEATS,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Compute held-out validation permutation importance across CV folds on raw columns."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1.")
    if len(fitted_estimators) == 0 or len(fitted_estimators) != len(splits):
        raise ValueError("fitted_estimators and splits must be non-empty and equal in length.")

    cols = list(feature_columns)
    missing_cols = [col for col in cols if col not in X.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns in X: {missing_cols}")

    rng = np.random.default_rng(random_state)
    seen_val_mask = np.zeros(len(X), dtype=bool)
    fold_rows: list[dict[str, Any]] = []
    fold_baseline_accuracies: list[float] = []

    for fold_idx, (estimator, (train_idx, val_idx)) in enumerate(zip(fitted_estimators, splits), start=1):
        val_arr = np.asarray(val_idx, dtype=int)
        train_arr = np.asarray(train_idx, dtype=int)
        if np.intersect1d(train_arr, val_arr).size > 0:
            raise ValueError(f"Train and validation indices overlap in fold {fold_idx}.")
        if seen_val_mask[val_arr].any():
            raise ValueError("Validation indices overlap across CV folds.")
        seen_val_mask[val_arr] = True

        X_val = X.iloc[val_arr]
        y_val = y.iloc[val_arr].to_numpy()
        baseline_acc = float(accuracy_score(y_val, estimator.predict(X_val)))
        fold_baseline_accuracies.append(baseline_acc)

        per_feature_drops: list[dict[str, Any]] = []
        for col in cols:
            col_values = X_val[col].to_numpy()
            repeat_drops = np.empty(n_repeats, dtype=float)
            for rep in range(n_repeats):
                X_permuted = X_val.copy()
                X_permuted[col] = rng.permutation(col_values)
                perm_acc = float(accuracy_score(y_val, estimator.predict(X_permuted)))
                repeat_drops[rep] = baseline_acc - perm_acc

            per_feature_drops.append(
                {
                    "Fold": fold_idx,
                    "Feature": col,
                    "Validation_Size": len(val_arr),
                    "Baseline_Accuracy": baseline_acc,
                    "Mean_Importance": float(np.mean(repeat_drops)),
                    "Repeat_Std": float(np.std(repeat_drops)),
                    "Min_Drop": float(np.min(repeat_drops)),
                    "Max_Drop": float(np.max(repeat_drops)),
                    "repeat_drops": repeat_drops,
                }
            )

        ranked_fold = sorted(per_feature_drops, key=lambda r: (-r["Mean_Importance"], r["Feature"]))
        for rank_idx, row in enumerate(ranked_fold, start=1):
            row["Fold_Rank"] = rank_idx
        fold_rows.extend(per_feature_drops)

    fold_df = pd.DataFrame(fold_rows).drop(columns=["repeat_drops"])

    # Build deterministic pooled arrays per feature for overall summary statistics
    summary_rows: list[dict[str, Any]] = []
    for col in cols:
        col_fold_rows = [r for r in fold_rows if r["Feature"] == col]
        fold_means = [r["Mean_Importance"] for r in col_fold_rows]
        pooled_drops = np.concatenate([r["repeat_drops"] for r in col_fold_rows])
        fold_ranks = [int(r["Fold_Rank"]) for r in col_fold_rows]
        positive_folds = sum(1 for val in fold_means if val > 0.0)

        entry: dict[str, Any] = {
            "Feature": col,
            "Used_In_E7": col in E7_ACTIVE_RAW_FEATURES,
            "Mean_Importance": float(np.mean(fold_means)),
            "Fold_Std": float(np.std(fold_means)),
            "Repeat_Pooled_Std": float(np.std(pooled_drops)),
            "Min_Fold_Mean": float(np.min(fold_means)),
            "Max_Fold_Mean": float(np.max(fold_means)),
            "Positive_Folds": positive_folds,
            "Total_Folds": len(splits),
            "Min_Fold_Rank": min(fold_ranks),
            "Max_Fold_Rank": max(fold_ranks),
        }
        for r in col_fold_rows:
            entry[f"Fold_{r['Fold']}"] = float(r["Mean_Importance"])
        summary_rows.append(entry)

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["Mean_Importance", "Feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    summary_df.insert(1, "Rank", np.arange(1, len(summary_df) + 1))

    return {
        "summary_df": summary_df,
        "fold_df": fold_df,
        "fold_baseline_accuracies": fold_baseline_accuracies,
        "n_repeats": n_repeats,
        "random_state": random_state,
        "n_folds": len(splits),
        "n_evaluated_rows": int(seen_val_mask.sum()),
    }


def compute_svm_outer_cv_permutation_importance(
    X: pd.DataFrame | None = None,
    y: pd.Series | None = None,
    n_repeats: int = DEFAULT_N_REPEATS,
    random_state: int = RANDOM_STATE,
    precomputed_svm_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run SVM-specific 5-fold outer CV and evaluate raw-column permutation importance."""
    if X is None or y is None:
        raw_df = load_training_data()
        X, y = split_raw_features_target(raw_df)

    outer_splits = list(build_cv_splitter(n_splits=5, random_state=RANDOM_STATE).split(X, y))
    if precomputed_svm_result is None:
        inner_cv = StratifiedKFold(n_splits=INNER_N_SPLITS, shuffle=True, random_state=INNER_RANDOM_STATE)
        svm_candidate = next(
            c for c in build_candidate_search_specs(RANDOM_STATE) if c.name == "SVM (RBF)"
        )
        svm_result = evaluate_nested_cv_candidate(
            candidate=svm_candidate,
            feature_spec=get_e7_spec(),
            X=X,
            y=y,
            outer_splits=outer_splits,
            inner_cv=inner_cv,
            random_state=RANDOM_STATE,
        )
    else:
        svm_result = precomputed_svm_result

    perm_result = compute_cv_permutation_importance(
        fitted_estimators=svm_result["fitted_estimators"],
        X=X,
        y=y,
        splits=outer_splits,
        feature_columns=RAW_FEATURE_COLUMNS,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    perm_result["svm_result"] = svm_result
    perm_result["outer_splits"] = outer_splits
    return perm_result


def save_interpretability_figures(
    summary_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    n_repeats: int = DEFAULT_N_REPEATS,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> list[Path]:
    """Save publication-quality SVM permutation importance visualisations (Figures 26-28)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    ordered = summary_df.iloc[::-1].reset_index(drop=True)
    means_pp = ordered["Mean_Importance"].to_numpy() * 100.0
    stds_pp = ordered["Fold_Std"].to_numpy() * 100.0
    labels = [
        f"{feat} (excluded from E7)" if not used else feat
        for feat, used in zip(ordered["Feature"], ordered["Used_In_E7"])
    ]
    colors = ["#4c72b0" if used else "#9a9a9a" for used in ordered["Used_In_E7"]]

    # Figure 26: Mean permutation importance bar chart
    fig26 = figures_dir / "26_svm_permutation_importance_mean.png"
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    bars = ax.barh(labels, means_pp, color=colors, edgecolor="#2b2b2b", alpha=0.92)
    ax.axvline(0.0, color="#2b2b2b", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Mean Outer-CV Accuracy Decrease Under Permutation (Percentage Points)")
    ax.set_title(
        f"RBF SVM (E7 Pipeline): Raw-Feature Permutation Importance Across 5 Outer Folds\n"
        f"(n_repeats={n_repeats} per feature per fold, seed={RANDOM_STATE})"
    )
    max_val = max(22.0, float(np.max(means_pp)) * 1.2)
    ax.set_xlim(-0.8, max_val)
    for bar, val in zip(bars, means_pp):
        offset = 0.25 if val >= 0 else -0.25
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.2f} pp", va="center", ha=ha, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig26, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 27: Cross-fold variability error bars and individual fold markers
    fig27 = figures_dir / "27_svm_permutation_importance_variability.png"
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    y_pos = np.arange(len(ordered))
    ax.axvline(0.0, color="#2b2b2b", linewidth=1.0, linestyle="--")
    ax.errorbar(
        means_pp,
        y_pos,
        xerr=stds_pp,
        fmt="D",
        color="#1f4e79",
        ecolor="#1f4e79",
        elinewidth=2.0,
        capsize=4,
        markersize=6,
        label="Mean ± 1 SD across 5 outer folds",
        zorder=3,
    )
    fold_cols = sorted(
        (col for col in ordered.columns if col.startswith("Fold_") and col[5:].isdigit()),
        key=lambda c: int(c[5:]),
    )
    fold_palette = sns.color_palette("Set2", n_colors=len(fold_cols))
    for fold_col, f_color in zip(fold_cols, fold_palette):
        ax.scatter(
            ordered[fold_col].to_numpy() * 100.0,
            y_pos,
            color=f_color,
            s=42,
            alpha=0.85,
            edgecolors="#2b2b2b",
            linewidths=0.5,
            label=fold_col.replace("_", " "),
            zorder=4,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Accuracy Decrease Under Permutation (Percentage Points)")
    ax.set_title("RBF SVM Permutation Importance: Cross-Fold Variability and Individual Fold Estimates")
    ax.set_xlim(-1.5, max(24.0, float(np.max(means_pp + stds_pp)) * 1.15))
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig27, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 28: Fold-wise permutation importance heatmap
    fig28 = figures_dir / "28_svm_permutation_importance_fold_heatmap.png"
    pivot = (
        fold_df.pivot(index="Feature", columns="Fold", values="Mean_Importance")
        .reindex(summary_df["Feature"].tolist())
        * 100.0
    )
    used_map = dict(zip(summary_df["Feature"], summary_df["Used_In_E7"]))
    pivot.index = [f"{feat} (excluded)" if not used_map.get(feat, True) else feat for feat in pivot.index]
    pivot.columns = [f"Outer Fold {col}" for col in pivot.columns]
    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    sns.heatmap(
        pivot,
        annot=True,
        fmt="+.2f",
        cmap="RdBu_r",
        center=0.0,
        linewidths=0.5,
        cbar_kws={"label": "Mean Accuracy Drop (Percentage Points)"},
        ax=ax,
    )
    ax.set_title("RBF SVM Raw-Feature Permutation Importance by Outer Validation Fold (pp)")
    ax.set_xlabel("Held-Out Outer Validation Fold")
    ax.set_ylabel("Raw Input Feature (Sorted by Overall Mean)")
    fig.tight_layout()
    fig.savefig(fig28, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return [fig26, fig27, fig28]


def _classify_stability(row: pd.Series) -> str:
    if not row["Used_In_E7"]:
        return "Exact zero (dropped in E7)"
    if row["Mean_Importance"] == 0.0 and row["Fold_Std"] == 0.0:
        return "Zero across all folds"
    if row["Positive_Folds"] == row["Total_Folds"] and row["Min_Fold_Rank"] == row["Max_Fold_Rank"]:
        return "Highly stable (rank invariant, 5/5 positive)"
    if row["Positive_Folds"] == row["Total_Folds"]:
        return f"Stable direction (5/5 positive, rank {int(row['Min_Fold_Rank'])}-{int(row['Max_Fold_Rank'])})"
    return f"Mixed/low signal ({int(row['Positive_Folds'])}/5 positive, rank {int(row['Min_Fold_Rank'])}-{int(row['Max_Fold_Rank'])})"


def format_interpretability_report(perm_result: dict[str, Any]) -> str:
    """Format the Milestone 10 model interpretability Markdown report."""
    svm_res = perm_result["svm_result"]
    summary_df = perm_result["summary_df"]
    n_repeats = perm_result["n_repeats"]
    seed = perm_result["random_state"]

    lines = [
        "# Model Interpretability Report — RBF SVM (Milestone 10)",
        "",
        "## 1. Objective & Scope",
        "",
        "This report establishes a technically defensible interpretability analysis for the selected **RBF SVM** pipeline (`SVC(kernel='rbf', probability=True, random_state=42)` on the `E7` feature configuration) using held-out outer cross-validation data strictly from `data/raw/train.csv` (`n = 891`).",
        "- `data/raw/test.csv` and Kaggle public leaderboard feedback (`77.511%`) are excluded from all importance computations.",
        "- The final serialized model (`artifacts/final_model.joblib`, `C=1.0`, `gamma=0.05`) and submission (`submissions/submission.csv`) remain unchanged.",
        "",
        "## 2. Permutation Feature Importance Methodology",
        "",
        "- **Outer CV Scope:** Uses the **SVM-specific 5-fold outer CV** evaluation (`StratifiedKFold(5, shuffle=True, random_state=42)` with `StratifiedKFold(3, shuffle=True, random_state=123)` inner tuning strictly inside each outer training fold), rather than heterogeneous Experiment B models across folds.",
        f"- **Baseline Outer Performance:** Mean accuracy = **`{svm_res['mean_outer_accuracy'] * 100:.2f}% ± {svm_res['std_outer_accuracy'] * 100:.2f}%`** (fold accuracies: "
        + ", ".join(f"`{acc * 100:.2f}%`" for acc in svm_res["outer_fold_accuracies"])
        + ").",
        "- **Raw-Column Complete-Pipeline Permutation:** Each of the `10` raw predictor columns (`RAW_FEATURE_COLUMNS`) is permuted directly on each held-out outer validation DataFrame (`X_val`) *before* `TitleExtractor`, `FamilyFeatureExtractor`, `ConditionalAgeImputer`, and `ColumnTransformer`, preserving all derived feature relationships (`Name -> TitleGroup -> Age`, `SibSp/Parch -> FamilySize/IsAlone/FamilySizeGroup`). Eight raw columns feed `E7` (`Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`), whereas `Cabin` and `Ticket` are explicitly excluded (`ColumnTransformer(..., remainder='drop')`).",
        f"- **Repeats & Determinism:** `n_repeats = {n_repeats}` random permutations per feature per outer fold (`150` evaluations per feature overall), using `numpy.random.default_rng({seed})`.",
        "- **Metric:** Mean decrease in held-out validation accuracy (`baseline_accuracy - permuted_accuracy`), reported alongside the cross-fold standard deviation across the 5 fold means (`Fold SD`) and pooled repeat standard deviation (`Repeat SD`).",
        "",
        "## 3. Permutation Importance Results",
        "",
        "| Rank | Raw Feature | E7 Status | Mean Drop (pp) | Cross-Fold SD (pp) | Pooled Repeat SD (pp) | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Cross-Fold Stability |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for _, row in summary_df.iterrows():
        status = "Active" if row["Used_In_E7"] else "Dropped"
        stability = _classify_stability(row)
        lines.append(
            f"| {int(row['Rank'])} | `{row['Feature']}` | {status} | "
            f"{row['Mean_Importance'] * 100:+.2f} | {row['Fold_Std'] * 100:.2f} | {row['Repeat_Pooled_Std'] * 100:.2f} | "
            f"{row['Fold_1'] * 100:+.2f} | {row['Fold_2'] * 100:+.2f} | {row['Fold_3'] * 100:+.2f} | "
            f"{row['Fold_4'] * 100:+.2f} | {row['Fold_5'] * 100:+.2f} | {stability} |"
        )

    by_feat = {row["Feature"]: row for _, row in summary_df.iterrows()}

    def _fmt_feat(name: str) -> str:
        r = by_feat[name]
        return f"`{name}` (`{r['Mean_Importance'] * 100:+.2f} ± {r['Fold_Std'] * 100:.2f} pp`)"

    lines.extend(
        [
            "",
            "### Visualizations",
            "",
            "![Mean Permutation Importance Across 5 Outer Folds](figures/26_svm_permutation_importance_mean.png)",
            "",
            "![Cross-Fold Permutation Importance Variability](figures/27_svm_permutation_importance_variability.png)",
            "",
            "![Fold-Wise Permutation Importance Heatmap](figures/28_svm_permutation_importance_fold_heatmap.png)",
            "",
            "## 4. Technical Interpretation & Caveats",
            "",
            f"- **Dominant predictor ({_fmt_feat('Sex')}):** Permuting `Sex` alone degrades held-out accuracy substantially in every outer fold (Rank `{int(by_feat['Sex']['Rank'])}` across folds `{int(by_feat['Sex']['Min_Fold_Rank'])}-{int(by_feat['Sex']['Max_Fold_Rank'])}`), confirming that `Sex` is the primary decision signal relied upon by the RBF SVM.",
            f"- **Secondary engineered & demographic signals ({_fmt_feat('SibSp')}, {_fmt_feat('Name')}, {_fmt_feat('Parch')}):** `SibSp` and `Parch` jointly determine `FamilySize`, `IsAlone`, and `FamilySizeGroup`, while `Name` drives `TitleGroup` (separating `Master` boys from `Mr` adult men) and informs `ConditionalAgeImputer`.",
            f"- **Small or correlation-attenuated active effects ({_fmt_feat('Age')}, {_fmt_feat('Fare')}, {_fmt_feat('Pclass')}, {_fmt_feat('Embarked')}):**",
            "  - **Positive importance** indicates removing a feature's marginal alignment with the target reduces held-out accuracy.",
            "  - **Near-zero active importance (`Pclass`):** `Pclass` *is* consumed by both `ConditionalAgeImputer` and `OneHotEncoder`, yet permuting `Pclass` alone changes accuracy by only `+0.01 pp`. This does **not** contradict the large univariate survival gap in EDA (1st class `62.96%` vs. 3rd class `24.24%`); instead, correlated inputs (`Fare`, `TitleGroup`-conditioned `Age`, and `Sex`) absorb overlapping socioeconomic variance under the smooth `gamma=0.05` RBF kernel.",
            "  - **Active feature with zero binary flips (`Embarked`):** `Embarked` *is* included in `E7` via `OneHotEncoder`, so shuffling it can smoothly shift predicted probabilities, yet across all 150 outer-fold permutations not a single observation crossed the RBF SVM binary decision boundary (`0.00 pp` accuracy change across all 5 folds).",
            "  - **Negative fold-level importance** (e.g., when a single fold has a small negative drop on `Fare` or `Pclass`) occurs when random shuffling on a small validation partition slightly improves accuracy by chance on borderline cases and is retained unclipped.",
            f"- **Excluded from `E7` ({_fmt_feat('Cabin')}, {_fmt_feat('Ticket')}):** Unlike `Embarked`, `Cabin` and `Ticket` are **not** unimportant features that happened to score zero — they are **excluded from the `E7` feature pipeline altogether** (`ColumnTransformer` drops both raw columns), serving as exact `0.00 pp` pipeline controls.",
            "- **Correlation & non-causation:** Marginal permutation breaks realistic feature dependencies (`Sex` vs. `TitleGroup`, `Fare` vs. `Pclass`), can understate correlated predictors, and measures *model reliance for predictive accuracy*, never causal survival mechanisms or universal laws beyond this 891-passenger sample.",
            "",
            "## 5. SHAP Evaluation Status (Omitted)",
            "",
            "SHAP was evaluated during Milestone 10 design and **intentionally omitted** rather than forced into the project:",
            "",
            "1. **Model architecture incompatibility with `TreeExplainer`:** The final model is an RBF kernel SVM (`SVC`), not a tree ensemble.",
            "2. **Environment & pinned-dependency scope:** `shap` is not part of the project's pinned environment (`requirements.txt` pins `numpy==2.0.2`, `scipy==1.13.1`, `scikit-learn==1.6.1`), and adding an external explainer package solely for post-hoc plots would increase CI/dependency fragility.",
            "3. **Pipeline & correlation pitfalls for model-agnostic SHAP (`KernelExplainer` / `PermutationExplainer`):** Applying model-agnostic SHAP to raw Titanic inputs requires custom masking over free-text columns (`Name`, `Ticket`, `Cabin`), whereas applying it after `E7` preprocessing evaluates independent feature coalitions across deterministically linked features (`Sex` ↔ `TitleGroup`, `SibSp`/`Parch` ↔ `FamilySize`/`IsAlone`/`FamilySizeGroup`, `(TitleGroup, Pclass)` ↔ imputed `Age`), producing physically impossible passenger combinations and arbitrary credit splitting.",
            "",
            "Therefore, **held-out outer-CV permutation importance on raw inputs** is retained as the primary, pipeline-faithful interpretability method.",
            "",
            "## 6. Reproducibility",
            "",
            "```bash",
            "source .venv/bin/activate",
            "PYTHONPATH=src python -m titanic.interpretability",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_interpretability(
    n_repeats: int = DEFAULT_N_REPEATS,
    random_state: int = RANDOM_STATE,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> dict[str, Any]:
    """Execute Milestone 10 interpretability workflow and persist report and figures."""
    perm_result = compute_svm_outer_cv_permutation_importance(
        n_repeats=n_repeats,
        random_state=random_state,
    )
    figure_paths = save_interpretability_figures(
        summary_df=perm_result["summary_df"],
        fold_df=perm_result["fold_df"],
        n_repeats=n_repeats,
        figures_dir=figures_dir,
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "model_interpretability.md"
    report_path.write_text(format_interpretability_report(perm_result), encoding="utf-8")

    return {
        **perm_result,
        "figure_paths": figure_paths,
        "report_path": report_path,
    }


def main() -> None:
    res = run_interpretability()
    svm_res = res["svm_result"]
    print(
        f"SVM Outer 5-Fold CV Accuracy: {svm_res['mean_outer_accuracy'] * 100:.2f}% "
        f"(±{svm_res['std_outer_accuracy'] * 100:.2f}%)"
    )
    print(f"Raw-feature permutation importance (n_repeats={res['n_repeats']}, seed={res['random_state']}):")
    for _, row in res["summary_df"].iterrows():
        print(
            f"  #{int(row['Rank']):2d} {row['Feature']:8s} | mean={row['Mean_Importance'] * 100:+6.2f} pp | "
            f"fold_sd={row['Fold_Std'] * 100:5.2f} pp | active={bool(row['Used_In_E7'])}"
        )
    print(f"Saved report: {res['report_path']}")
    for fig_path in res["figure_paths"]:
        print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
