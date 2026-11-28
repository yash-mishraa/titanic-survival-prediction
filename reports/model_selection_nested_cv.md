# Model Selection, Nested Cross-Validation & Error Analysis (Milestone 4)

## 1. Objective and Methodology

This milestone performs unbiased model selection across six model families using **nested stratified cross-validation** on the `E7` engineered feature pipeline (`E0 + TitleGroup + FamilySize + IsAlone + FamilySizeGroup + ConditionalAgeImputer`).
- `data/raw/test.csv` and `data/raw/gender_submission.csv` remain completely untouched; no Kaggle submission was generated, and CV metrics do not guarantee leaderboard accuracy.

## 2. Nested CV Design

- **Outer CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (identical to Milestones 2 and 3).
- **Inner CV:** `StratifiedKFold(n_splits=3, shuffle=True, random_state=123)` executed strictly inside each outer training fold.
- All custom feature transformers (`TitleExtractor`, `FamilyFeatureExtractor`, `ConditionalAgeImputer`), `ColumnTransformer` imputers/encoders/scalers, and hyperparameter searches are fit strictly on outer training folds.
- Final candidate selection uses **mean inner-CV accuracy** (never outer validation scores) to eliminate selection bias.

## 3. Model Families & Search Spaces

| Model | Search Strategy | Configs Evaluated / Space | Most Frequent Inner-Best Configuration |
| --- | --- | --- | --- |
| Logistic Regression | grid | 5 / 5 | `C=1.0` (3/5 folds) |
| Random Forest | randomized | 20 / 144 | `max_depth=None, max_features=0.8, min_samples_leaf=2, min_samples_split=5, n_estimators=400` (2/5 folds) |
| Extra Trees | randomized | 20 / 144 | `max_depth=5, max_features=sqrt, min_samples_leaf=4, min_samples_split=5, n_estimators=400` (4/5 folds) |
| Gradient Boosting | randomized | 18 / 36 | `learning_rate=0.03, max_depth=2, min_samples_leaf=2, n_estimators=200` (1/5 folds) |
| XGBoost | randomized | 20 / 144 | `colsample_bytree=0.8, learning_rate=0.03, max_depth=4, n_estimators=100, reg_lambda=5, subsample=0.8` (2/5 folds) |
| SVM (RBF) | grid | 12 / 12 | `C=1.0, gamma=0.05` (2/5 folds) |

## 4. Experiment A: Per-Family Nested Hyperparameter Tuning & Outer Evaluation (E7)

> **Scope Note (Experiment A):** Each row below runs nested hyperparameter tuning independently *within a single model family*. Selecting a single preferred family afterward via aggregate `mean_inner_accuracy` across all 5 outer folds is **Experiment A** (per-family comparison); it is distinct from **Experiment B** (Section 4B), which estimates the unbiased generalization performance of choosing the model family itself inside each outer fold.

| Model | Mean Inner CV | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean Outer Acc | Outer SD | Outer F1 | Outer Bal Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 83.08% | 83.80% | 82.02% | 83.71% | 82.58% | 83.15% | **83.05%** | ±0.67% | 77.34% | 81.61% |
| Random Forest | 83.58% | 83.80% | 82.58% | 82.02% | 83.15% | 83.15% | **82.94%** | ±0.60% | 76.70% | 81.13% |
| Extra Trees | 83.30% | 83.80% | 82.02% | 80.90% | 83.15% | 84.83% | **82.94%** | ±1.37% | 76.40% | 80.96% |
| Gradient Boosting | 83.19% | 83.80% | 82.58% | 83.15% | 82.58% | 83.15% | **83.05%** | ±0.45% | 76.49% | 80.96% |
| XGBoost | 83.33% | 84.92% | 83.15% | 82.58% | 83.15% | 82.58% | **83.28%** | ±0.86% | 76.68% | 81.08% |
| SVM (RBF) | 83.33% | 84.36% | 82.58% | 82.02% | 83.15% | 84.83% | **83.39%** | ±1.06% | 77.25% | 81.55% |

## 4B. Experiment B: Nested Model-Family Selection (Independent Per-Fold Selection)

In **Experiment B**, inside every outer fold independently, all six model families are tuned using only that fold's outer training partition (`inner_cv = StratifiedKFold(3, shuffle=True, random_state=123)`). The single winning family and hyperparameters are chosen strictly by that fold's inner-CV accuracy, refitted on the entire outer training partition, and evaluated once on the untouched outer validation partition.

| Outer Fold | Selected Family | Selected Hyperparameters | Inner CV Acc | Outer Fold Acc | Outer F1 | Outer Bal Acc |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Fold 1 | **Random Forest** | `max_depth=5, max_features=sqrt, min_samples_leaf=4, min_samples_split=5, n_estimators=400` | 83.56% | 83.80% | 78.20% | 82.23% |
| Fold 2 | **SVM (RBF)** | `C=5.0, gamma=0.05` | 84.01% | 82.58% | 76.34% | 80.86% |
| Fold 3 | **SVM (RBF)** | `C=1.0, gamma=0.05` | 83.45% | 82.02% | 74.19% | 79.28% |
| Fold 4 | **Random Forest** | `max_depth=None, max_features=sqrt, min_samples_leaf=4, min_samples_split=2, n_estimators=200` | 84.57% | 83.15% | 76.56% | 81.03% |
| Fold 5 | **XGBoost** | `colsample_bytree=1.0, learning_rate=0.05, max_depth=4, n_estimators=200, reg_lambda=1, subsample=1.0` | 83.03% | 82.58% | 76.34% | 80.73% |

- **Experiment B Mean Inner-CV Accuracy (selected per fold):** `83.73%`
- **Experiment B Mean Outer-CV Accuracy (±SD):** **`82.83% ± 0.60%`**
- **Experiment B Overall OOF Metrics (`n = 891`):** Accuracy = `82.83%`, Precision = `80.98%`, Recall = `72.22%`, F1 = `76.35%`, Balanced Accuracy = `80.83%`
- **Experiment B OOF Confusion Matrix:** `TN=491`, `FP=58`, `FN=95`, `TP=247`

| | Predicted 0 (No) | Predicted 1 (Yes) |
| --- | ---: | ---: |
| **Actual 0 (No)** | 491 | 58 |
| **Actual 1 (Yes)** | 95 | 247 |

```text
precision    recall  f1-score   support

0 (Did not survive)       0.84      0.89      0.87       549
       1 (Survived)       0.81      0.72      0.76       342

           accuracy                           0.83       891
          macro avg       0.82      0.81      0.81       891
       weighted avg       0.83      0.83      0.83       891
```

## 5. Comparison with Milestones 2 & 3 (Development CV vs. Nested CV)

- **Milestone 2 (Original 7 features, fixed 5-fold CV):** Logistic Regression `79.69% ± 1.46%`, Random Forest `81.03% ± 2.11%`.
- **Milestone 3 (E7 fixed defaults, 5-fold development CV):** Logistic Regression `82.94% ± 0.60%`, Random Forest `81.71% ± 1.04%`.
- **Milestone 4 (E7 nested CV with inner tuning):** Separates hyperparameter selection (`mean_inner_accuracy`) from outer generalization (`mean_outer_accuracy`), confirming that constrained tuning improves tree-based models (`Random Forest`, `Gradient Boosting`, `XGBoost`) relative to untuned Milestone 3 defaults.

## 6. Engineered Feature Variant Comparison (Separate Fixed 5-Fold Development CV)

> **Clear Distinction:** The table below reports **development CV** results (using default Milestone 2/3 classifiers on `StratifiedKFold(5, shuffle=True, random_state=42)`), evaluated separately from the nested CV model selection above so outer validation scores are not used to select among feature variants.

| Variant | Model | Mean Dev CV Acc (±SD) | Dev F1 | Dev Bal Acc |
| --- | --- | ---: | ---: | ---: |
| E7 (Primary Reference) | Logistic Regression | 82.94% (±0.60%) | 77.22% | 81.52% |
| E7 (Primary Reference) | Random Forest | 81.71% (±1.04%) | 75.49% | 80.15% |
| E7 without TitleGroup | Logistic Regression | 81.60% (±2.21%) | 74.78% | 79.65% |
| E7 without TitleGroup | Random Forest | 81.93% (±1.23%) | 75.95% | 80.50% |
| E7 without FamilySizeGroup | Logistic Regression | 83.05% (±0.56%) | 77.27% | 81.55% |
| E7 without FamilySizeGroup | Random Forest | 81.71% (±1.73%) | 75.35% | 80.03% |
| E7 + FarePerPerson | Logistic Regression | 83.05% (±0.67%) | 77.33% | 81.61% |
| E7 + FarePerPerson | Random Forest | 82.04% (±2.57%) | 76.39% | 80.80% |
| E7 + HasCabin | Logistic Regression | 83.16% (±0.82%) | 77.51% | 81.75% |
| E7 + HasCabin | Random Forest | 81.48% (±0.99%) | 75.33% | 80.02% |
| E7 + TicketGroupSize | Logistic Regression | 83.05% (±0.67%) | 77.33% | 81.61% |
| E7 + TicketGroupSize | Random Forest | 81.26% (±1.45%) | 74.77% | 79.61% |

## 7. Selected Final Candidate & Out-of-Fold Evaluation

- **Selected candidate (highest mean inner-CV accuracy):** **Random Forest** (Mean inner CV: `83.58%`, Mean outer CV: **`82.94% ± 0.60%`**, Outer OOF Accuracy: `82.94%`).
- **Outer OOF Confusion Matrix (`n = 891`):** `TN=488`, `FP=61`, `FN=91`, `TP=251`

| | Predicted 0 (No) | Predicted 1 (Yes) |
| --- | ---: | ---: |
| **Actual 0 (No)** | 488 | 61 |
| **Actual 1 (Yes)** | 91 | 251 |

```text
precision    recall  f1-score   support

0 (Did not survive)       0.84      0.89      0.87       549
       1 (Survived)       0.80      0.73      0.77       342

           accuracy                           0.83       891
          macro avg       0.82      0.81      0.82       891
       weighted avg       0.83      0.83      0.83       891
```

## 8. Error Analysis (Outer-Fold OOF Predictions)

### Errors by Sex

| Sex | Passengers | Errors | FP | FN | Accuracy (%) | Error Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| male | 577 | 89 | 12 | 77 | 84.58% | 15.42% |
| female | 314 | 63 | 49 | 14 | 79.94% | 20.06% |

### Errors by Pclass

| Pclass | Passengers | Errors | FP | FN | Accuracy (%) | Error Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 491 | 91 | 42 | 49 | 81.47% | 18.53% |
| 1 | 216 | 47 | 13 | 34 | 78.24% | 21.76% |
| 2 | 184 | 14 | 6 | 8 | 92.39% | 7.61% |

### Errors by AgeGroup

| AgeGroup | Passengers | Errors | FP | FN | Accuracy (%) | Error Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Young Adult (18-35) | 358 | 69 | 23 | 46 | 80.73% | 19.27% |
| Adult (35-60) | 195 | 32 | 11 | 21 | 83.59% | 16.41% |
| Missing | 177 | 26 | 13 | 13 | 85.31% | 14.69% |
| Teen (12-18) | 70 | 16 | 9 | 7 | 77.14% | 22.86% |
| Child (0-12) | 69 | 6 | 4 | 2 | 91.30% | 8.70% |
| Senior (60+) | 22 | 3 | 1 | 2 | 86.36% | 13.64% |

### Errors by FamilySizeGroup

| FamilySizeGroup | Passengers | Errors | FP | FN | Accuracy (%) | Error Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Solo | 537 | 88 | 29 | 59 | 83.61% | 16.39% |
| Small | 292 | 60 | 32 | 28 | 79.45% | 20.55% |
| Large | 62 | 4 | 0 | 4 | 93.55% | 6.45% |

### Errors by TitleGroup

| TitleGroup | Passengers | Errors | FP | FN | Accuracy (%) | Error Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mr | 517 | 82 | 9 | 73 | 84.14% | 15.86% |
| Miss | 185 | 39 | 33 | 6 | 78.92% | 21.08% |
| Mrs | 126 | 24 | 16 | 8 | 80.95% | 19.05% |
| Master | 40 | 1 | 0 | 1 | 97.50% | 2.50% |
| Rare | 23 | 6 | 3 | 3 | 73.91% | 26.09% |

### Errors by AgeMissing

| AgeMissing | Passengers | Errors | FP | FN | Accuracy (%) | Error Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Observed Age | 714 | 126 | 48 | 78 | 82.35% | 17.65% |
| Missing Age | 177 | 26 | 13 | 13 | 85.31% | 14.69% |

### Errors by CabinMissing

| CabinMissing | Passengers | Errors | FP | FN | Accuracy (%) | Error Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Missing Cabin | 687 | 106 | 47 | 59 | 84.57% | 15.43% |
| Has Cabin | 204 | 46 | 14 | 32 | 77.45% | 22.55% |

**Subgroup Limitations:** Several passenger groups (e.g., `Senior 60+`, `Master`, `Rare`, `Large` families) contain fewer than 40 observations, so subgroup error percentages carry high sampling variance and are purely diagnostic.

## 9. Threshold Analysis (Inner-CV Only)

| Threshold | Mean Inner Acc | Mean Inner Prec | Mean Inner Recall | Mean Inner F1 |
| --- | ---: | ---: | ---: | ---: |
| 0.35 | 80.19% | 71.80% | 79.75% | 75.53% |
| 0.40 | 81.26% | 75.00% | 76.82% | 75.88% |
| 0.45 | 82.04% | 77.76% | 74.56% | 76.12% |
| 0.50 | 83.59% | 82.28% | 72.95% | 77.33% |
| 0.55 | 83.17% | 83.70% | 69.74% | 76.07% |
| 0.60 | 82.21% | 84.88% | 65.28% | 73.79% |
| 0.65 | 81.51% | 86.58% | 61.33% | 71.76% |

- **Inner-selected thresholds per outer fold:** `[0.5, 0.5, 0.5, 0.5, 0.6]`
- **Default `0.50` Outer OOF Accuracy:** `82.94%` vs. **Nested Inner-Tuned Threshold Outer OOF Accuracy:** `83.16%` (`83.16% ± 0.81%`).
- **Threshold Audit Note:** Inside each outer fold, thresholds are swept strictly over inner-CV probabilities (`cross_val_predict` on `X_outer_train`, `y_outer_train`), so outer validation labels never enter threshold selection. (Within `X_outer_train`, `best_est`'s already-selected hyperparameters are reused rather than re-running the full inner grid inside each threshold fold.) Higher thresholds increase precision at the expense of recall; keeping the default **`0.50`** reference threshold avoids unnecessary complexity and we do not claim threshold tuning improves nested outer performance.

## 10. Feature Interpretation

### Best Tree Candidate (`Random Forest`): Inner-Validation Permutation vs. Gini Importance

| Transformed Feature | Inner Permutation Importance | Training Gini Importance |
| --- | ---: | ---: |
| `TitleGroup_Mr` | +0.0431 (±0.0137) | 0.1688 (±0.0432) |
| `Pclass_3` | +0.0289 (±0.0229) | 0.0661 (±0.0111) |
| `Sex_male` | +0.0202 (±0.0124) | 0.1231 (±0.0261) |
| `Age` | +0.0200 (±0.0128) | 0.1117 (±0.0482) |
| `Sex_female` | +0.0165 (±0.0095) | 0.1251 (±0.0320) |
| `Fare` | +0.0144 (±0.0132) | 0.1459 (±0.0516) |
| `FamilySize` | +0.0043 (±0.0040) | 0.0351 (±0.0048) |
| `FamilySizeGroup_Small` | +0.0037 (±0.0037) | 0.0181 (±0.0094) |
| `FamilySizeGroup_Large` | +0.0031 (±0.0026) | 0.0257 (±0.0036) |
| `Embarked_S` | +0.0029 (±0.0020) | 0.0118 (±0.0025) |
| `Pclass_1` | +0.0029 (±0.0018) | 0.0292 (±0.0100) |
| `TitleGroup_Miss` | +0.0026 (±0.0025) | 0.0269 (±0.0222) |

### Logistic Regression Fold-Averaged Coefficients (Top 12 by Magnitude)

| Transformed Feature | Mean Coef | Std Dev |
| --- | ---: | ---: |
| `TitleGroup_Master` | +1.8984 | ±0.3610 |
| `FamilySizeGroup_Large` | -1.1397 | ±0.2550 |
| `TitleGroup_Mr` | -1.1331 | ±0.1126 |
| `Pclass_1` | +1.1061 | ±0.1146 |
| `Sex_female` | +1.0312 | ±0.2561 |
| `Pclass_3` | -1.0076 | ±0.0755 |
| `Sex_male` | -0.9671 | ±0.2342 |
| `FamilySizeGroup_Small` | +0.9534 | ±0.1940 |
| `TitleGroup_Rare` | -0.7690 | ±0.1629 |
| `IsAlone` | +0.4326 | ±0.1490 |
| `Age` | -0.4062 | ±0.0665 |
| `TitleGroup_Mrs` | +0.4049 | ±0.2018 |

- **Gini vs. Permutation Importance:** Gini importance measures training impurity reduction and favors continuous high-cardinality predictors (`Fare`, `Age`), whereas permutation importance measures out-of-sample validation accuracy drop (`TitleGroup_Mr`, `Pclass_3`, `Sex`, `Fare`) and directly highlights which predictors drive generalization.
- **Coefficient Caveats:** Numerical coefficients reflect 1-SD standardized changes while one-hot coefficients share intercept/collinear regularization weight (`drop=None`). Neither feature importance nor coefficients establish causal relationships.

## 11. Visualisations

- `reports/figures/20_nested_cv_accuracy_comparison.png`
- `reports/figures/21_nested_cv_per_fold_accuracy.png`
- `reports/figures/22_selected_model_oof_confusion_matrix.png`
- `reports/figures/23_selected_model_threshold_and_probs.png`
- `reports/figures/24_tree_gini_vs_permutation_importance.png`
- `reports/figures/25_selected_model_error_analysis.png`

## 12. Limitations & Recommended Final Candidate

- **Experiment A candidate (`Random Forest`):** Highest aggregate mean inner-CV accuracy (`83.58%`), with per-family outer accuracy `82.94% ± 0.60%`.
- **Experiment B (Nested model-family selection procedure):** Selecting the winning family independently inside each outer fold achieves **`82.83% ± 0.60%`** outer accuracy (OOF accuracy `82.83%`, default `0.50` threshold).
- **Technical notes:** Apple Silicon `numpy==2.0.2` + `Accelerate` BLAS `matmul` RuntimeWarnings persist for `LogisticRegression` (verified harmless in Milestone 2.1). `n = 891` limits statistical separation between top models within `~1 pp`.
- **Next step (Milestone 5):** Finalize the chosen pipeline (`E7` + selected model family), refit on full `train.csv` with a clean reproducible training script, run final verification tests, and generate + validate the Kaggle submission.
