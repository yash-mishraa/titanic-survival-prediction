# Baseline Model Comparison Report (Milestone 2)

## 1. Dataset and Validation Setup

- **Dataset:** `data/raw/train.csv` (`n = 891` observations; binary target `Survived`: `0` = negative, `1` = positive).
- **Test Set Safeguard:** `data/raw/test.csv` and `data/raw/gender_submission.csv` were **not** used for validation, preprocessing fitting, or model selection. No Kaggle submission was generated, and no claims are made about Kaggle leaderboard performance.
- **Primary Evaluation Metric:** Classification accuracy (`mean ± std` across 5 folds), supplemented by precision, recall, F1-score, and balanced accuracy (`zero_division=0`).

## 2. Features Used

- **Numerical features (4):** `Age`, `SibSp`, `Parch`, `Fare`
- **Categorical features (3):** `Pclass`, `Sex`, `Embarked`
- **Explicitly excluded columns (5):** `PassengerId`, `Name`, `Ticket`, `Cabin`, `Survived` (no derived or engineered features created in Milestone 2).

## 3. Preprocessing Decisions

All transformations are encapsulated inside a `scikit-learn` `ColumnTransformer` + `Pipeline` so they are cloned and fitted **strictly within each training fold**:
- **Numerical pipeline:** `SimpleImputer(strategy="median")` for all models; `StandardScaler()` added for Logistic Regression.
- **Categorical pipeline:** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

## 4. Cross-Validation Configuration

- **Splitter:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Shared splits:** All four models are evaluated on identical fold indices, and every training observation receives exactly one out-of-fold prediction.

## 5. Model Configurations

| Model | Configuration | Numerical Scaling |
| --- | --- | --- |
| Dummy (Most Frequent) | `DummyClassifier(strategy="most_frequent")` | No |
| Logistic Regression | `LogisticRegression(max_iter=1000, random_state=42)` | Yes (`StandardScaler`) |
| Decision Tree | `DecisionTreeClassifier(random_state=42)` | No |
| Random Forest | `RandomForestClassifier(n_estimators=200, random_state=42)` | No |

## 6. Per-Fold Accuracy Results

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean Accuracy | Std Dev |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (Most Frequent) | 61.45% | 61.80% | 61.80% | 61.80% | 61.24% | 61.62% | ±0.23% |
| Logistic Regression | 78.21% | 80.34% | 79.78% | 78.09% | 82.02% | 79.69% | ±1.46% |
| Decision Tree | 78.77% | 82.58% | 74.72% | 75.84% | 80.34% | 78.45% | ±2.88% |
| Random Forest | 83.80% | 79.21% | 78.09% | 81.46% | 82.58% | 81.03% | ±2.11% |

## 7. Overall Cross-Validation Summary

| Model | Mean CV Accuracy (±SD) | OOF Accuracy | Mean Precision | Mean Recall | Mean F1 | Mean Balanced Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (Most Frequent) | 61.62% (±0.23%) | 61.62% | 0.00% | 0.00% | 0.00% | 50.00% |
| Logistic Regression | 79.69% (±1.46%) | 79.69% | 75.47% | 70.16% | 72.58% | 77.88% |
| Decision Tree | 78.45% (±2.88%) | 78.45% | 71.52% | 73.11% | 72.18% | 77.45% |
| Random Forest | 81.03% (±2.11%) | 81.03% | 76.35% | 73.68% | 74.89% | 79.65% |

> **Milestone 1 Reference (Training-Set Only):** The simple gender-only rule (`Sex == "female"`) evaluated in Milestone 1 achieved **78.68%** (`701 / 891`) **training-set accuracy**. It is shown strictly as a historical reference and is **not** a cross-validation score.

## 8. Out-of-Fold Confusion Matrices & Classification Reports

### Dummy (Most Frequent) (OOF Accuracy: 61.62%)

| | Predicted 0 (No) | Predicted 1 (Yes) |
| --- | ---: | ---: |
| **Actual 0 (No)** | 549 | 0 |
| **Actual 1 (Yes)** | 342 | 0 |

```text
precision    recall  f1-score   support

0 (Did not survive)       0.62      1.00      0.76       549
       1 (Survived)       0.00      0.00      0.00       342

           accuracy                           0.62       891
          macro avg       0.31      0.50      0.38       891
       weighted avg       0.38      0.62      0.47       891
```
### Logistic Regression (OOF Accuracy: 79.69%)

| | Predicted 0 (No) | Predicted 1 (Yes) |
| --- | ---: | ---: |
| **Actual 0 (No)** | 470 | 79 |
| **Actual 1 (Yes)** | 102 | 240 |

```text
precision    recall  f1-score   support

0 (Did not survive)       0.82      0.86      0.84       549
       1 (Survived)       0.75      0.70      0.73       342

           accuracy                           0.80       891
          macro avg       0.79      0.78      0.78       891
       weighted avg       0.80      0.80      0.80       891
```
### Decision Tree (OOF Accuracy: 78.45%)

| | Predicted 0 (No) | Predicted 1 (Yes) |
| --- | ---: | ---: |
| **Actual 0 (No)** | 449 | 100 |
| **Actual 1 (Yes)** | 92 | 250 |

```text
precision    recall  f1-score   support

0 (Did not survive)       0.83      0.82      0.82       549
       1 (Survived)       0.71      0.73      0.72       342

           accuracy                           0.78       891
          macro avg       0.77      0.77      0.77       891
       weighted avg       0.79      0.78      0.78       891
```
### Random Forest (OOF Accuracy: 81.03%)

| | Predicted 0 (No) | Predicted 1 (Yes) |
| --- | ---: | ---: |
| **Actual 0 (No)** | 470 | 79 |
| **Actual 1 (Yes)** | 90 | 252 |

```text
precision    recall  f1-score   support

0 (Did not survive)       0.84      0.86      0.85       549
       1 (Survived)       0.76      0.74      0.75       342

           accuracy                           0.81       891
          macro avg       0.80      0.80      0.80       891
       weighted avg       0.81      0.81      0.81       891
```
## 9. Visualisations

- `reports/figures/13_baseline_cv_accuracy_comparison.png` — Mean 5-fold CV accuracy with ±1 SD error bars.
- `reports/figures/14_baseline_per_fold_accuracy.png` — Fold-by-fold accuracy across identical splits.
- `reports/figures/15_best_baseline_oof_confusion_matrix.png` — Out-of-fold confusion matrix for the best-performing baseline.

## 10. Model Comparison & Best-Performing Baseline

- **Best-performing baseline (by mean 5-fold CV accuracy):** **Random Forest** with **81.03% (±2.11%)** mean CV accuracy (OOF accuracy: **81.03%**).
- All three learned baselines beat the majority-class `DummyClassifier` (`61.62%`), confirming real predictive signal in the raw baseline features.
- Unpruned `DecisionTreeClassifier` trails both `LogisticRegression` and `RandomForestClassifier`, consistent with higher variance on a small (`n = 891`) tabular dataset.

## 11. Limitations of the Current Baseline

- **Excluded high-signal raw fields:** `Name` (titles/social roles), `Cabin` (deck/presence), and `Ticket` (group sharing) are excluded in Milestone 2.
- **Coarse missing-value handling:** Global fold-level median `Age` imputation ignores strong `Title`/`Pclass` age differences observed in EDA, and `Age` missingness itself is not yet encoded.
- **Unmodeled feature interactions & skew:** `Fare` remains unlogged, `SibSp`/`Parch` are not yet combined into `FamilySize`/`IsAlone`, and linear Logistic Regression lacks explicit `Sex × Pclass` interaction terms.
- **No hyperparameter tuning:** Models use simple defaults; tree depth/regularization have not been tuned.

## 12. Numerical Stability & RuntimeWarning Investigation (Milestone 2.1)

- **Observed warnings:** On Apple Silicon (`aarch64 darwin`) with `numpy==2.0.2` (built against Apple `Accelerate` BLAS) and `scikit-learn==1.6.1`, `LogisticRegression` emits `RuntimeWarning` (`divide by zero`, `overflow`, and `invalid value encountered in matmul`) at three `matmul` (`@`) call sites: `sklearn/linear_model/_linear_loss.py:200`, `sklearn/linear_model/_linear_loss.py:330`, and `sklearn/utils/extmath.py:203` (9 unique warnings per CV fold under Python's default warning filter; 0 warnings during preprocessing).
- **Root cause:** Upstream Apple Silicon `Accelerate` BLAS + `numpy==2.0.2` interaction, not invalid input data or pipeline instability. A minimal pure-NumPy reproduction with finite standard normal arrays (`rng.standard_normal((712, 12)) @ rng.standard_normal(12)`) triggers the exact same three warnings, whereas `max |A @ b - sum(A * b)| = 3.55e-15`. Removing one-hot collinearity (`drop="first"`, condition number `6.60`), setting `VECLIB_MAXIMUM_THREADS=1`, and switching to `solver="liblinear"` (which still triggers `extmath.py:203` during `predict`) do not eliminate the hardware FPU status-flag warnings.
- **Numerical reliability verification:** Across all 5 folds, preprocessed matrices are 100% finite, `LogisticRegression` converges in `14–22` iterations (`max_iter=1000`) with finite coefficients (`max |coef| = 1.4152`), `decision_function` and `predict_proba` match BLAS-free elementwise reference arithmetic within `1.78e-15` and `2.22e-16` respectively, and `lbfgs` vs. `liblinear` produce `100.00%` identical out-of-fold predictions (`891 / 891`, `79.69%` mean CV accuracy).
- **Resolution:** No warning suppression or arbitrary dependency change was introduced; numerical reliability is verified via regression tests in `tests/test_baseline_pipeline.py`.
