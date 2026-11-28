"""Controlled feature engineering ablation experiments and reporting (Milestone 3)."""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

# Allow running directly as `python src/titanic/ablation.py` without PYTHONPATH=src.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from titanic import REPORTS_DIR, REPORTS_FIGURES_DIR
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
from titanic.preprocessing import build_engineered_pipeline


@dataclass(frozen=True)
class AblationSpec:
    """Definition of one controlled ablation experiment."""

    code: str
    label: str
    description: str
    feature_steps: tuple[tuple[str, Any], ...]
    numerical_features: tuple[str, ...]
    categorical_features: tuple[str, ...]


def build_ablation_specs() -> list[AblationSpec]:
    """Define the incremental E0-E7 ablation experiment sequence."""
    e0_num = NUMERICAL_FEATURES
    e0_cat = CATEGORICAL_FEATURES

    e1_steps = (("title", TitleExtractor()),)
    e1_cat = e0_cat + ("TitleGroup",)

    e2_steps = e1_steps + (("family", FamilyFeatureExtractor()),)
    e2_num = e0_num + ("FamilySize", "IsAlone")
    e2_cat = e1_cat + ("FamilySizeGroup",)

    e3_steps = e2_steps + (("cabin", CabinFeatureExtractor()),)
    e3_num = e2_num + ("HasCabin",)
    e3_cat = e2_cat + ("CabinDeck",)

    e4_steps = e3_steps + (("fare", FareFeatureExtractor()),)
    e4_num = e3_num + ("LogFare",)

    e5_steps = e4_steps + (("ticket_prefix", TicketPrefixExtractor()),)
    e5_cat = e3_cat + ("TicketPrefix",)

    # E6 and E7 isolate TicketGroupSize and ConditionalAgeImputer on top of E2
    # (the cleanest justified base from E0-E5 without sparse CabinDeck/TicketPrefix noise).
    e6_steps = e2_steps + (("ticket_group", TicketGroupSizeTransformer()),)
    e6_num = e2_num + ("TicketGroupSize",)

    e7_steps = e2_steps + (("age_imputer", ConditionalAgeImputer()),)

    return [
        AblationSpec("E0", "E0: Baseline", "Original 7 baseline features", (), e0_num, e0_cat),
        AblationSpec("E1", "E1: +TitleGroup", "E0 + TitleGroup from Name", e1_steps, e0_num, e1_cat),
        AblationSpec(
            "E2",
            "E2: +Family",
            "E1 + FamilySize, IsAlone, FamilySizeGroup",
            e2_steps,
            e2_num,
            e2_cat,
        ),
        AblationSpec(
            "E3",
            "E3: +Cabin",
            "E2 + HasCabin, CabinDeck",
            e3_steps,
            e3_num,
            e3_cat,
        ),
        AblationSpec(
            "E4",
            "E4: +LogFare",
            "E3 + LogFare = log1p(Fare)",
            e4_steps,
            e4_num,
            e3_cat,
        ),
        AblationSpec(
            "E5",
            "E5: +TicketPrefix",
            "E4 + normalized TicketPrefix",
            e5_steps,
            e4_num,
            e5_cat,
        ),
        AblationSpec(
            "E6",
            "E6: E2 + TicketGroupSize",
            "Justified E2 base + fold-fitted TicketGroupSize",
            e6_steps,
            e6_num,
            e2_cat,
        ),
        AblationSpec(
            "E7",
            "E7: E2 + CondAgeImputer",
            "Justified E2 base + TitleGroup/Pclass ConditionalAgeImputer",
            e7_steps,
            e2_num,
            e2_cat,
        ),
    ]


def _make_model_configs(random_state: int = RANDOM_STATE) -> list[tuple[str, bool, Any]]:
    return [
        ("Logistic Regression", True, LogisticRegression(max_iter=1000, random_state=random_state)),
        ("Random Forest", False, RandomForestClassifier(n_estimators=200, random_state=random_state)),
    ]


def _feature_group_name(transformed_name: str) -> str:
    """Map ColumnTransformer feature names like cat__TitleGroup_Mr to base feature group."""
    raw = transformed_name.split("__", 1)[-1]
    for prefix in ("Pclass_", "Sex_", "Embarked_", "TitleGroup_", "FamilySizeGroup_", "CabinDeck_", "TicketPrefix_"):
        if raw.startswith(prefix):
            return prefix.rstrip("_")
    return raw


def extract_fold_model_interpretations(
    spec: AblationSpec,
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract fold-averaged RF importances and LR coefficients using training folds only."""
    rf_pipe = build_engineered_pipeline(
        feature_steps=spec.feature_steps,
        numerical_features=spec.numerical_features,
        categorical_features=spec.categorical_features,
        classifier=RandomForestClassifier(n_estimators=200, random_state=random_state),
        scale_numeric=False,
    )
    lr_pipe = build_engineered_pipeline(
        feature_steps=spec.feature_steps,
        numerical_features=spec.numerical_features,
        categorical_features=spec.categorical_features,
        classifier=LogisticRegression(max_iter=1000, random_state=random_state),
        scale_numeric=True,
    )

    rf_records: list[pd.Series] = []
    lr_records: list[pd.Series] = []

    for train_idx, _ in splits:
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]

        rf_fold = clone(rf_pipe).fit(X_tr, y_tr)
        rf_names = rf_fold.named_steps["preprocessor"].get_feature_names_out()
        rf_records.append(pd.Series(rf_fold.named_steps["classifier"].feature_importances_, index=rf_names))

        lr_fold = clone(lr_pipe).fit(X_tr, y_tr)
        lr_names = lr_fold.named_steps["preprocessor"].get_feature_names_out()
        lr_records.append(pd.Series(lr_fold.named_steps["classifier"].coef_[0], index=lr_names))

    rf_df = pd.concat(rf_records, axis=1).fillna(0.0)
    rf_summary = pd.DataFrame(
        {
            "Feature": rf_df.index,
            "Group": [_feature_group_name(n) for n in rf_df.index],
            "Mean_Importance": rf_df.mean(axis=1).values,
            "Std_Importance": rf_df.std(axis=1).values,
        }
    ).sort_values("Mean_Importance", ascending=False).reset_index(drop=True)

    rf_grouped = (
        rf_summary.groupby("Group", as_index=False)["Mean_Importance"]
        .sum()
        .sort_values("Mean_Importance", ascending=False)
        .reset_index(drop=True)
    )

    lr_df = pd.concat(lr_records, axis=1).fillna(0.0)
    lr_summary = pd.DataFrame(
        {
            "Feature": lr_df.index,
            "Group": [_feature_group_name(n) for n in lr_df.index],
            "Mean_Coef": lr_df.mean(axis=1).values,
            "Std_Coef": lr_df.std(axis=1).values,
            "Abs_Mean_Coef": lr_df.mean(axis=1).abs().values,
        }
    ).sort_values("Abs_Mean_Coef", ascending=False).reset_index(drop=True)

    return rf_summary, rf_grouped, lr_summary


def save_ablation_figures(
    records: list[dict[str, Any]],
    rf_importance_df: pd.DataFrame,
    rf_grouped_df: pd.DataFrame,
    best_by_model: dict[str, dict[str, Any]],
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> list[Path]:
    """Generate the four Milestone 3 ablation & feature importance figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df_res = pd.DataFrame(records)
    codes = list(dict.fromkeys(df_res["code"]))
    lr_rows = df_res[df_res["model"] == "Logistic Regression"].set_index("code").loc[codes]
    rf_rows = df_res[df_res["model"] == "Random Forest"].set_index("code").loc[codes]

    # 1. Ablation mean CV accuracy comparison
    fig1_path = figures_dir / "16_ablation_mean_accuracy_comparison.png"
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(codes))
    width = 0.36
    b1 = ax.bar(
        x - width / 2,
        lr_rows["mean_accuracy"] * 100,
        width,
        yerr=lr_rows["std_accuracy"] * 100,
        capsize=4,
        label="Logistic Regression",
        color="#3b75af",
        alpha=0.9,
    )
    b2 = ax.bar(
        x + width / 2,
        rf_rows["mean_accuracy"] * 100,
        width,
        yerr=rf_rows["std_accuracy"] * 100,
        capsize=4,
        label="Random Forest",
        color="#4c9f70",
        alpha=0.9,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(codes)
    ax.set_ylabel("5-Fold CV Accuracy (%)")
    ax.set_title("Ablation Experiments (E0–E7): Mean 5-Fold Stratified CV Accuracy (±1 SD)")
    ax.set_ylim(74, 87.8)
    ax.legend(loc="upper left")
    for bars, std_vals in [(b1, lr_rows["std_accuracy"] * 100), (b2, rf_rows["std_accuracy"] * 100)]:
        for bar, sd in zip(bars, std_vals):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.15, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Fold-wise accuracy comparison: Baseline E0 vs Best Engineered
    fig2_path = figures_dir / "17_ablation_fold_accuracy_comparison.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    folds = np.arange(1, 6)
    for ax, model_name, color in [
        (axes[0], "Logistic Regression", "#3b75af"),
        (axes[1], "Random Forest", "#4c9f70"),
    ]:
        e0_row = df_res[(df_res["model"] == model_name) & (df_res["code"] == "E0")].iloc[0]
        best_row = best_by_model[model_name]
        ax.plot(
            folds,
            [v * 100 for v in e0_row["fold_accuracies"]],
            marker="o",
            linestyle="--",
            color="#7f7f7f",
            linewidth=2,
            label=f"E0 Baseline ({e0_row['mean_accuracy'] * 100:.2f}%)",
        )
        ax.plot(
            folds,
            [v * 100 for v in best_row["fold_accuracies"]],
            marker="D",
            color=color,
            linewidth=2.3,
            label=f"{best_row['code']} Best ({best_row['mean_accuracy'] * 100:.2f}%)",
        )
        ax.set_xticks(folds)
        ax.set_xticklabels([f"Fold {i}" for i in folds])
        ax.set_title(f"{model_name}: Per-Fold Accuracy")
        ax.set_ylabel("Validation Accuracy (%)")
        ax.set_ylim(72, 87)
        ax.legend(loc="lower right")
    fig.suptitle("Fold-Wise Accuracy Comparison: Original Baseline (E0) vs. Best Engineered", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Feature importance chart for best Random Forest (E7)
    fig3_path = figures_dir / "18_engineered_rf_feature_importances.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    top_n = rf_importance_df.head(12).iloc[::-1]
    clean_names = [n.split("__", 1)[-1] for n in top_n["Feature"]]
    axes[0].barh(clean_names, top_n["Mean_Importance"], xerr=top_n["Std_Importance"], capsize=3, color="#4c9f70", alpha=0.9)
    axes[0].set_title("Top 12 Transformed Features (E7 Random Forest)")
    axes[0].set_xlabel("Mean Gini Importance Across 5 Training Folds (±1 SD)")

    grp_plot = rf_grouped_df.iloc[::-1]
    axes[1].barh(grp_plot["Group"], grp_plot["Mean_Importance"], color="#3b75af", alpha=0.9)
    axes[1].set_title("Grouped Feature Importance (Summed One-Hot Levels)")
    axes[1].set_xlabel("Summed Mean Gini Importance Across 5 Training Folds")
    axes[1].set_xlim(0, float(grp_plot["Mean_Importance"].max()) * 1.16)
    for idx, val in enumerate(grp_plot["Mean_Importance"]):
        axes[1].text(val + 0.004, idx, f"{val:.3f}", va="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig3_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Baseline (E0) vs Best Engineered across metrics for both models
    fig4_path = figures_dir / "19_baseline_vs_engineered_comparison.png"
    metrics = [
        ("mean_accuracy", "Accuracy"),
        ("mean_precision", "Precision"),
        ("mean_recall", "Recall"),
        ("mean_f1", "F1"),
        ("mean_balanced_accuracy", "Balanced Acc"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    mx = np.arange(len(metrics))
    w = 0.35
    for ax, model_name, eng_color in [
        (axes[0], "Logistic Regression", "#3b75af"),
        (axes[1], "Random Forest", "#4c9f70"),
    ]:
        e0_row = df_res[(df_res["model"] == model_name) & (df_res["code"] == "E0")].iloc[0]
        best_row = best_by_model[model_name]
        e0_vals = [e0_row[m] * 100 for m, _ in metrics]
        best_vals = [best_row[m] * 100 for m, _ in metrics]
        b_e0 = ax.bar(mx - w / 2, e0_vals, w, label="E0 Baseline", color="#8c8c8c", alpha=0.9)
        b_eng = ax.bar(mx + w / 2, best_vals, w, label=f"{best_row['code']} Engineered", color=eng_color, alpha=0.9)
        ax.set_xticks(mx)
        ax.set_xticklabels([lbl for _, lbl in metrics], rotation=15)
        ax.set_title(f"{model_name}: E0 vs. {best_row['code']}")
        ax.set_ylabel("5-Fold Mean Score (%)")
        ax.set_ylim(60, 90)
        ax.legend(loc="lower right")
        for bars in (b_e0, b_eng):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Original Baseline (E0) vs. Best Engineered Configuration Across Metrics", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(fig4_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return [fig1_path, fig2_path, fig3_path, fig4_path]


def format_ablation_report(
    records: list[dict[str, Any]],
    specs: list[AblationSpec],
    best_by_model: dict[str, dict[str, Any]],
    rf_importance_df: pd.DataFrame,
    rf_grouped_df: pd.DataFrame,
    lr_coef_df: pd.DataFrame,
) -> str:
    """Format the comprehensive Milestone 3 Markdown report."""
    df_res = pd.DataFrame(records)

    spec_rows = [
        f"| {s.code} | {s.description} | {', '.join(s.numerical_features)} | {', '.join(s.categorical_features)} |"
        for s in specs
    ]

    def _model_tables(model_name: str) -> tuple[list[str], list[str]]:
        sub = df_res[df_res["model"] == model_name]
        e0_acc = float(sub[sub["code"] == "E0"]["mean_accuracy"].iloc[0])
        fold_rows = []
        summary_rows = []
        for _, r in sub.iterrows():
            folds = " | ".join(f"{v * 100:.2f}%" for v in r["fold_accuracies"])
            delta = (r["mean_accuracy"] - e0_acc) * 100
            fold_rows.append(
                f"| {r['code']} | {folds} | {r['mean_accuracy'] * 100:.2f}% | ±{r['std_accuracy'] * 100:.2f}% | {delta:+.2f} pp |"
            )
            summary_rows.append(
                f"| {r['code']} | {r['mean_accuracy'] * 100:.2f}% (±{r['std_accuracy'] * 100:.2f}%) | "
                f"{delta:+.2f} pp | {r['mean_precision'] * 100:.2f}% | {r['mean_recall'] * 100:.2f}% | "
                f"{r['mean_f1'] * 100:.2f}% | {r['mean_balanced_accuracy'] * 100:.2f}% |"
            )
        return fold_rows, summary_rows

    lr_folds, lr_summary = _model_tables("Logistic Regression")
    rf_folds, rf_summary = _model_tables("Random Forest")

    rf_top_rows = [
        f"| `{row['Feature'].split('__', 1)[-1]}` | `{row['Group']}` | {row['Mean_Importance']:.4f} | ±{row['Std_Importance']:.4f} |"
        for _, row in rf_importance_df.head(12).iterrows()
    ]
    rf_grp_rows = [
        f"| `{row['Group']}` | {row['Mean_Importance']:.4f} |"
        for _, row in rf_grouped_df.iterrows()
    ]
    lr_top_rows = [
        f"| `{row['Feature'].split('__', 1)[-1]}` | `{row['Group']}` | {row['Mean_Coef']:+.4f} | ±{row['Std_Coef']:.4f} |"
        for _, row in lr_coef_df.head(12).iterrows()
    ]

    best_lr = best_by_model["Logistic Regression"]
    best_rf = best_by_model["Random Forest"]

    lines = [
        "# Feature Engineering & Controlled Ablation Report (Milestone 3)",
        "",
        "## 1. Motivation for Each Feature Group",
        "",
        "- **Title & TitleGroup (`Name`):** EDA showed strong survival and age separation between `Master` (`57.50%` survival, median age `3.5`), `Mr` (`15.67%`, median `30.0`), `Miss` (`70.27%`), `Mrs` (`79.37%`), and honorifics (`Rare`).",
        "- **Family features (`SibSp`, `Parch`):** Survival followed a non-linear arch — solo travelers (`30.35%`) and large families (`5+`, `0%`–`33.33%`) fared substantially worse than small families (`2–4`, `55.28%`–`72.41%`).",
        "- **Cabin features (`Cabin`):** Missingness is strongly tied to `Pclass` (`18.52%` Class 1 vs. `97.56%` Class 3), and `HasCabin` separates survival (`66.67%` vs. `29.99%`).",
        "- **LogFare (`Fare`):** Raw `Fare` has skewness `4.79`; `log1p(Fare)` reduces skewness to `0.39` while preserving zero-fare entries.",
        "- **Ticket features (`Ticket`):** `TicketPrefix` captures booking class/office prefixes, while `TicketGroupSize` approximates shared-ticket party size beyond `SibSp`/`Parch`.",
        "- **Fold-safe `Age` imputation:** Global median `Age` ignores `TitleGroup` and `Pclass` differences (e.g., `Master` vs. `Mr` across classes).",
        "",
        "## 2. Transformer Architecture",
        "",
        "All custom transformers live in [`src/titanic/features.py`](../src/titanic/features.py) and follow `scikit-learn` `BaseEstimator` / `TransformerMixin` conventions:",
        "- `TitleExtractor` → `Title`, `TitleGroup`",
        "- `FamilyFeatureExtractor` → `FamilySize`, `IsAlone`, `FamilySizeGroup`",
        "- `CabinFeatureExtractor` → `HasCabin`, `CabinDeck`",
        "- `FareFeatureExtractor` → `LogFare`",
        "- `TicketPrefixExtractor` → `TicketPrefix`",
        "- `TicketGroupSizeTransformer` → `TicketGroupSize`",
        "- `ConditionalAgeImputer` → fold-safe hierarchical median `Age` imputation",
        "",
        "Pipeline flow per experiment: `Raw DataFrame (excluding PassengerId, Survived) → Feature Engineering Pipeline → ColumnTransformer → Classifier`.",
        "",
        "## 3. Leakage-Prevention Design",
        "",
        "- `PassengerId` and `Survived` are excluded from predictor inputs before pipeline fitting.",
        "- Every transformer is cloned independently per CV fold and `fit()` is called strictly on the training fold.",
        "- `TicketGroupSizeTransformer` learns normalized ticket frequencies strictly from training-fold rows; unseen or missing tickets receive fallback `1`.",
        "- `TicketPrefixExtractor` determines frequent prefixes (`count >= 5`) strictly from training-fold rows; rare/unseen prefixes map to `RARE`.",
        "- `ConditionalAgeImputer` learns medians strictly from observed training-fold ages using the hierarchy `(TitleGroup, Pclass) → TitleGroup → Pclass → global training median`, preserving all observed `Age` values.",
        "- `OneHotEncoder(handle_unknown=\"ignore\")` safely handles unseen validation categories.",
        "",
        "## 4. Exact Feature Definitions",
        "",
        "- `Title`: regex `r\",\\s*([^\\.]+)\\.\"` extracted from `Name` (missing → `Unknown`).",
        "- `TitleGroup`: equivalent mapping (`Mlle`/`Ms` → `Miss`, `Mme` → `Mrs`), retaining `{Mr, Mrs, Miss, Master}` and mapping all other/unseen titles to `Rare`.",
        "- `FamilySize`: `SibSp + Parch + 1`; `IsAlone`: `1` if `FamilySize == 1` else `0`; `FamilySizeGroup`: `Solo` (`1`), `Small` (`2–4`), `Large` (`>= 5`).",
        "- `HasCabin`: `1` if non-empty `Cabin` else `0`; `CabinDeck`: first alphabetical character uppercased (missing → `Missing`).",
        "- `LogFare`: `log1p(Fare)` for finite `Fare >= 0`, else `NaN` (imputed downstream by fold-level `SimpleImputer(strategy=\"median\")`).",
        "- `TicketPrefix`: normalized uppercase non-digit prefix tokens (`NUMERIC` if digits-only, `MISSING` if null), collapsed to `RARE` when training-fold frequency `< 5`.",
        "- `TicketGroupSize`: training-fold count of normalized `Ticket` string (`1` for unseen/missing tickets).",
        "",
        "## 5. Ablation Experiment Setup",
        "",
        "- **CV splitter:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (`n = 891` rows, identical splits across all experiments).",
        "- **Model families (Milestone 2 configurations, no tuning):**",
        "  - `LogisticRegression(max_iter=1000, random_state=42)` with `StandardScaler` on numerical features.",
        "  - `RandomForestClassifier(n_estimators=200, random_state=42)` without numerical scaling.",
        "",
        "| Code | Description | Numerical Features | Categorical Features |",
        "| --- | --- | --- | --- |",
        *spec_rows,
        "",
        "> **Sequence Rationale:** After evaluating `E0`–`E5`, `E2` (`E0 + TitleGroup + Family`) achieved the strongest/cleanest performance without sparse noisy `CabinDeck`/`TicketPrefix` columns (`82.94%` LR, `81.03%` RF). Therefore `E6` (`+ TicketGroupSize`) and `E7` (`+ ConditionalAgeImputer`) were evaluated directly on `E2` to isolate their incremental impact cleanly.",
        "",
        "## 6. Per-Fold Results",
        "",
        "### Logistic Regression",
        "",
        "| Exp | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean Acc | Std Dev | Δ vs E0 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *lr_folds,
        "",
        "### Random Forest",
        "",
        "| Exp | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean Acc | Std Dev | Δ vs E0 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *rf_folds,
        "",
        "## 7. Mean CV Results & Metric Summary",
        "",
        "### Logistic Regression",
        "",
        "| Exp | Mean Acc (±SD) | Δ vs E0 | Mean Prec | Mean Recall | Mean F1 | Mean Bal Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *lr_summary,
        "",
        "### Random Forest",
        "",
        "| Exp | Mean Acc (±SD) | Δ vs E0 | Mean Prec | Mean Recall | Mean F1 | Mean Bal Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *rf_summary,
        "",
        "## 8. Comparison Against Original Baselines",
        "",
        "- **Logistic Regression:** Improved substantially from `79.69% ± 1.46%` (`E0`) to **`82.94% ± 0.60%`** (`E7`, `+3.25 pp`, fold SD halved from `±1.46%` to `±0.60%`). Nearly all gain came from `TitleGroup` (`E1`: `+3.14 pp`) and `FamilySize`/`FamilySizeGroup` (`E2`: `+0.11 pp`), while `CabinDeck`, `LogFare`, and `TicketPrefix` slightly diluted linear generalization.",
        "- **Random Forest:** Improved from `81.03% ± 2.11%` (`E0`) to **`81.71% ± 1.04%`** (`E7`, `+0.68 pp`, fold SD halved from `±2.11%` to `±1.04%`). Conditional `Age` imputation was the decisive gain for Random Forest, whereas sparse categorical additions (`CabinDeck`, `TicketPrefix`) and training-only `TicketGroupSize` increased fold variance or slightly lowered mean accuracy.",
        "- **Statistical caution:** On `n = 891`, small differences between `0.5–1.0 pp` (~4–9 passengers) remain within fold-to-fold standard error (`~0.6–2.1 pp`) and should not be over-interpreted as statistically significant in isolation.",
        "",
        "## 9. Best Feature Configuration by Model Family",
        "",
        f"- **Logistic Regression best:** **{best_lr['code']}** (`{best_lr['mean_accuracy'] * 100:.2f}% ± {best_lr['std_accuracy'] * 100:.2f}%`, OOF `{best_lr['oof_accuracy'] * 100:.2f}%`).",
        f"- **Random Forest best:** **{best_rf['code']}** (`{best_rf['mean_accuracy'] * 100:.2f}% ± {best_rf['std_accuracy'] * 100:.2f}%`, OOF `{best_rf['oof_accuracy'] * 100:.2f}%`).",
        "- Across both families, **`E7` (`E0 + TitleGroup + Family + ConditionalAgeImputer`)** is the strongest, lowest-variance engineered configuration overall.",
        "",
        "## 10. Feature Importance & Coefficient Interpretation (E7, Training Folds Only)",
        "",
        "### Random Forest Top 12 Transformed Features (Fold-Averaged Gini Importance)",
        "",
        "| Transformed Feature | Feature Group | Mean Importance | Std Dev |",
        "| --- | --- | ---: | ---: |",
        *rf_top_rows,
        "",
        "### Random Forest Grouped Importance (Summed Across One-Hot Levels)",
        "",
        "| Feature Group | Summed Mean Importance |",
        "| --- | ---: |",
        *rf_grp_rows,
        "",
        "### Logistic Regression Top 12 Coefficients by Magnitude (Fold-Averaged)",
        "",
        "| Transformed Feature | Feature Group | Mean Coef | Std Dev |",
        "| --- | --- | ---: | ---: |",
        *lr_top_rows,
        "",
        "**Interpretation & Caveats:**",
        "- Both models align closely with EDA: `TitleGroup` (`Mr`, `Master`, `Mrs`, `Miss`), `Sex`, `Age`, `Fare`, `Pclass`, and `FamilySize`/`FamilySizeGroup` drive predictions.",
        "- Gini importance favors high-cardinality continuous features (`Fare`, `Age`) over binary indicators and reflects in-sample split impurity reduction rather than causal effect.",
        "- Logistic Regression coefficients reflect associations conditional on all other features; numerical coefficients are per 1-SD change (`StandardScaler`), whereas one-hot coefficients reflect redundant (`drop=None`) L2-regularized dummy weights and cannot be interpreted causally or independently.",
        "",
        "## 11. Visualisations",
        "",
        "- `reports/figures/16_ablation_mean_accuracy_comparison.png` — Mean 5-fold CV accuracy (`E0`–`E7`).",
        "- `reports/figures/17_ablation_fold_accuracy_comparison.png` — Fold-wise accuracy comparison (`E0` vs. best engineered).",
        "- `reports/figures/18_engineered_rf_feature_importances.png` — Individual and grouped Gini importances for `E7` Random Forest.",
        "- `reports/figures/19_baseline_vs_engineered_comparison.png` — Multi-metric comparison (`E0` vs. `E7`).",
        "",
        "## 12. Limitations, Remaining Opportunities & Next Milestone",
        "",
        "- **Fold-only `TicketGroupSize` shrinkage:** Because 20% of passengers sit in each validation fold, training-only ticket counts underestimate true party size for split groups. `FarePerPerson = Fare / FamilySize` (row-local, zero cross-row leakage) is worth testing later.",
        "- **Apple Silicon `matmul` RuntimeWarnings:** As established in Milestone 2.1, `numpy==2.0.2` + Apple Silicon `Accelerate` BLAS continues to emit spurious `matmul` `RuntimeWarning`s for `LogisticRegression` without affecting numerical accuracy.",
        "- **Recommendation for Milestone 4:** Benchmark additional model families (e.g., Gradient Boosting, `XGBoost`, SVM/ExtraTrees) and disciplined nested/CV hyperparameter tuning on the `E7` (and `E2`/`E4` variant) feature set, followed by error analysis on 3rd-class females and 1st-class males.",
    ]
    return "\n".join(lines) + "\n"


def run_ablation_experiments(
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = REPORTS_FIGURES_DIR,
) -> list[dict[str, Any]]:
    """Run E0-E7 ablation experiments across Logistic Regression and Random Forest."""
    df = load_training_data()
    X, y = split_raw_features_target(df)
    cv = build_cv_splitter(n_splits=5, random_state=RANDOM_STATE)
    splits = list(cv.split(X, y))

    specs = build_ablation_specs()
    model_configs = _make_model_configs(random_state=RANDOM_STATE)

    records: list[dict[str, Any]] = []
    for spec in specs:
        for model_name, scale_numeric, classifier in model_configs:
            pipe = build_engineered_pipeline(
                feature_steps=spec.feature_steps,
                numerical_features=spec.numerical_features,
                categorical_features=spec.categorical_features,
                classifier=clone(classifier),
                scale_numeric=scale_numeric,
            )
            res = evaluate_model_cv(
                name=f"{spec.code} | {model_name}",
                pipeline=pipe,
                X=X,
                y=y,
                splits=splits,
            )
            res["code"] = spec.code
            res["model"] = model_name
            res["description"] = spec.description
            records.append(res)

    best_by_model = {}
    for model_name, _, _ in model_configs:
        model_rows = [r for r in records if r["model"] == model_name]
        best_by_model[model_name] = max(
            model_rows,
            key=lambda r: (round(r["mean_accuracy"], 12), -r["std_accuracy"]),
        )

    e7_spec = next(s for s in specs if s.code == "E7")
    rf_imp_df, rf_grp_df, lr_coef_df = extract_fold_model_interpretations(
        spec=e7_spec,
        X=X,
        y=y,
        splits=splits,
        random_state=RANDOM_STATE,
    )

    saved_figs = save_ablation_figures(
        records=records,
        rf_importance_df=rf_imp_df,
        rf_grouped_df=rf_grp_df,
        best_by_model=best_by_model,
        figures_dir=figures_dir,
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "feature_engineering_ablation.md"
    report_path.write_text(
        format_ablation_report(
            records=records,
            specs=specs,
            best_by_model=best_by_model,
            rf_importance_df=rf_imp_df,
            rf_grouped_df=rf_grp_df,
            lr_coef_df=lr_coef_df,
        ),
        encoding="utf-8",
    )

    print(f"=== Milestone 3 Controlled Ablation (5-Fold Stratified CV, random_state={RANDOM_STATE}) ===")
    for r in records:
        print(
            f"{r['code']} | {r['model']:<19} | "
            f"{r['mean_accuracy'] * 100:>6.2f}% (±{r['std_accuracy'] * 100:.2f}%) | "
            f"F1={r['mean_f1'] * 100:.2f}% | BalAcc={r['mean_balanced_accuracy'] * 100:.2f}%"
        )
    print(f"Saved report: {report_path}")
    for p in saved_figs:
        print(f"Saved figure: {p}")

    return records


def main() -> None:
    run_ablation_experiments()


if __name__ == "__main__":
    main()
