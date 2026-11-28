# Model Interpretability Report — RBF SVM (Milestone 10)

## 1. Objective & Scope

This report establishes a technically defensible interpretability analysis for the selected **RBF SVM** pipeline (`SVC(kernel='rbf', probability=True, random_state=42)` on the `E7` feature configuration) using held-out outer cross-validation data strictly from `data/raw/train.csv` (`n = 891`).
- `data/raw/test.csv` and Kaggle public leaderboard feedback (`77.511%`) are excluded from all importance computations.
- The final serialized model (`artifacts/final_model.joblib`, `C=1.0`, `gamma=0.05`) and submission (`submissions/submission.csv`) remain unchanged.

## 2. Permutation Feature Importance Methodology

- **Outer CV Scope:** Uses the **SVM-specific 5-fold outer CV** evaluation (`StratifiedKFold(5, shuffle=True, random_state=42)` with `StratifiedKFold(3, shuffle=True, random_state=123)` inner tuning strictly inside each outer training fold), rather than heterogeneous Experiment B models across folds.
- **Baseline Outer Performance:** Mean accuracy = **`83.39% ± 1.06%`** (fold accuracies: `84.36%`, `82.58%`, `82.02%`, `83.15%`, `84.83%`).
- **Raw-Column Complete-Pipeline Permutation:** Each of the `10` raw predictor columns (`RAW_FEATURE_COLUMNS`) is permuted directly on each held-out outer validation DataFrame (`X_val`) *before* `TitleExtractor`, `FamilyFeatureExtractor`, `ConditionalAgeImputer`, and `ColumnTransformer`, preserving all derived feature relationships (`Name -> TitleGroup -> Age`, `SibSp/Parch -> FamilySize/IsAlone/FamilySizeGroup`). Eight raw columns feed `E7` (`Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`), whereas `Cabin` and `Ticket` are explicitly excluded (`ColumnTransformer(..., remainder='drop')`).
- **Repeats & Determinism:** `n_repeats = 30` random permutations per feature per outer fold (`150` evaluations per feature overall), using `numpy.random.default_rng(42)`.
- **Metric:** Mean decrease in held-out validation accuracy (`baseline_accuracy - permuted_accuracy`), reported alongside the cross-fold standard deviation across the 5 fold means (`Fold SD`) and pooled repeat standard deviation (`Repeat SD`).

## 3. Permutation Importance Results

| Rank | Raw Feature | E7 Status | Mean Drop (pp) | Cross-Fold SD (pp) | Pooled Repeat SD (pp) | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Cross-Fold Stability |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `Sex` | Active | +20.41 | 1.83 | 3.25 | +19.53 | +21.74 | +17.19 | +21.89 | +21.69 | Highly stable (rank invariant, 5/5 positive) |
| 2 | `SibSp` | Active | +3.73 | 1.04 | 1.37 | +3.61 | +2.68 | +2.66 | +5.41 | +4.27 | Stable direction (5/5 positive, rank 2-3) |
| 3 | `Name` | Active | +3.64 | 1.58 | 2.09 | +3.28 | +5.37 | +5.07 | +0.96 | +3.50 | Stable direction (5/5 positive, rank 2-4) |
| 4 | `Parch` | Active | +1.82 | 1.30 | 1.46 | +4.06 | +0.58 | +0.86 | +2.51 | +1.07 | Stable direction (5/5 positive, rank 2-6) |
| 5 | `Age` | Active | +0.55 | 0.12 | 0.59 | +0.58 | +0.60 | +0.71 | +0.51 | +0.34 | Stable direction (5/5 positive, rank 5-6) |
| 6 | `Fare` | Active | +0.50 | 0.62 | 0.70 | +1.38 | +0.77 | -0.52 | +0.51 | +0.39 | Mixed/low signal (4/5 positive, rank 4-10) |
| 7 | `Pclass` | Active | +0.01 | 0.20 | 0.29 | +0.00 | +0.28 | -0.34 | +0.13 | +0.00 | Mixed/low signal (2/5 positive, rank 7-9) |
| 8 | `Cabin` | Dropped | +0.00 | 0.00 | 0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | Exact zero (dropped in E7) |
| 9 | `Embarked` | Active | +0.00 | 0.00 | 0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | Zero across all folds |
| 10 | `Ticket` | Dropped | +0.00 | 0.00 | 0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | Exact zero (dropped in E7) |

### Visualizations

![Mean Permutation Importance Across 5 Outer Folds](figures/26_svm_permutation_importance_mean.png)

![Cross-Fold Permutation Importance Variability](figures/27_svm_permutation_importance_variability.png)

![Fold-Wise Permutation Importance Heatmap](figures/28_svm_permutation_importance_fold_heatmap.png)

## 4. Technical Interpretation & Caveats

- **Dominant predictor (`Sex` (`+20.41 ± 1.83 pp`)):** Permuting `Sex` alone degrades held-out accuracy substantially in every outer fold (Rank `1` across folds `1-1`), confirming that `Sex` is the primary decision signal relied upon by the RBF SVM.
- **Secondary engineered & demographic signals (`SibSp` (`+3.73 ± 1.04 pp`), `Name` (`+3.64 ± 1.58 pp`), `Parch` (`+1.82 ± 1.30 pp`)):** `SibSp` and `Parch` jointly determine `FamilySize`, `IsAlone`, and `FamilySizeGroup`, while `Name` drives `TitleGroup` (separating `Master` boys from `Mr` adult men) and informs `ConditionalAgeImputer`.
- **Small or correlation-attenuated active effects (`Age` (`+0.55 ± 0.12 pp`), `Fare` (`+0.50 ± 0.62 pp`), `Pclass` (`+0.01 ± 0.20 pp`), `Embarked` (`+0.00 ± 0.00 pp`)):**
  - **Positive importance** indicates removing a feature's marginal alignment with the target reduces held-out accuracy.
  - **Near-zero active importance (`Pclass`):** `Pclass` *is* consumed by both `ConditionalAgeImputer` and `OneHotEncoder`, yet permuting `Pclass` alone changes accuracy by only `+0.01 pp`. This does **not** contradict the large univariate survival gap in EDA (1st class `62.96%` vs. 3rd class `24.24%`); instead, correlated inputs (`Fare`, `TitleGroup`-conditioned `Age`, and `Sex`) absorb overlapping socioeconomic variance under the smooth `gamma=0.05` RBF kernel.
  - **Active feature with zero binary flips (`Embarked`):** `Embarked` *is* included in `E7` via `OneHotEncoder`, so shuffling it can smoothly shift predicted probabilities, yet across all 150 outer-fold permutations not a single observation crossed the RBF SVM binary decision boundary (`0.00 pp` accuracy change across all 5 folds).
  - **Negative fold-level importance** (e.g., when a single fold has a small negative drop on `Fare` or `Pclass`) occurs when random shuffling on a small validation partition slightly improves accuracy by chance on borderline cases and is retained unclipped.
- **Excluded from `E7` (`Cabin` (`+0.00 ± 0.00 pp`), `Ticket` (`+0.00 ± 0.00 pp`)):** Unlike `Embarked`, `Cabin` and `Ticket` are **not** unimportant features that happened to score zero — they are **excluded from the `E7` feature pipeline altogether** (`ColumnTransformer` drops both raw columns), serving as exact `0.00 pp` pipeline controls.
- **Correlation & non-causation:** Marginal permutation breaks realistic feature dependencies (`Sex` vs. `TitleGroup`, `Fare` vs. `Pclass`), can understate correlated predictors, and measures *model reliance for predictive accuracy*, never causal survival mechanisms or universal laws beyond this 891-passenger sample.

## 5. SHAP Evaluation Status (Omitted)

SHAP was evaluated during Milestone 10 design and **intentionally omitted** rather than forced into the project:

1. **Model architecture incompatibility with `TreeExplainer`:** The final model is an RBF kernel SVM (`SVC`), not a tree ensemble.
2. **Environment & pinned-dependency scope:** `shap` is not part of the project's pinned environment (`requirements.txt` pins `numpy==2.0.2`, `scipy==1.13.1`, `scikit-learn==1.6.1`), and adding an external explainer package solely for post-hoc plots would increase CI/dependency fragility.
3. **Pipeline & correlation pitfalls for model-agnostic SHAP (`KernelExplainer` / `PermutationExplainer`):** Applying model-agnostic SHAP to raw Titanic inputs requires custom masking over free-text columns (`Name`, `Ticket`, `Cabin`), whereas applying it after `E7` preprocessing evaluates independent feature coalitions across deterministically linked features (`Sex` ↔ `TitleGroup`, `SibSp`/`Parch` ↔ `FamilySize`/`IsAlone`/`FamilySizeGroup`, `(TitleGroup, Pclass)` ↔ imputed `Age`), producing physically impossible passenger combinations and arbitrary credit splitting.

Therefore, **held-out outer-CV permutation importance on raw inputs** is retained as the primary, pipeline-faithful interpretability method.

## 6. Reproducibility

```bash
source .venv/bin/activate
PYTHONPATH=src python -m titanic.interpretability
```
