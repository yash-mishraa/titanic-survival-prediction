# Generalization Analysis — Cross-Validation vs. Kaggle Public Leaderboard (Milestone 10)

## 1. Executive Summary

This report investigates the evaluation gap between internal cross-validation estimates on the labelled Kaggle training manifest (`n = 891`) and the accepted external Kaggle public leaderboard score (**`0.77511` / `77.511%`**).
- No model hyperparameters, thresholds, features, or test predictions were modified in response to the leaderboard score.
- Ground-truth Kaggle test labels and the public/private leaderboard split ratio remain unknown and untouched.

## 2. Evaluation Regimes Compared (Not Directly Interchangeable)

| Metric | Score | Variability / Scope | What It Actually Measures |
| --- | ---: | --- | --- |
| Nested CV **Experiment B** (per-fold family selection) | **82.83%** | ±0.60% across 5 outer folds (`n = 891`) | Unbiased estimate of the *entire model-family + hyperparameter selection procedure* evaluated inside random 80/20 stratified splits of `train.csv`. |
| **Experiment A: SVM (RBF)** outer 5-fold CV | **83.39%** | ±1.06% across folds; descriptive OOF 95% Wilson CI `[80.80%, 85.69%]` | Out-of-fold accuracy of RBF SVM with inner-tuned `(C, gamma)` on `E7`, conditioned on having chosen SVM across the 5 folds. |
| Final full-data **inner 3-fold CV** | **83.39%** | ±1.66% across 3 inner folds (`n = 891`) | Post-selection inner-CV score used to pick `SVM (RBF, C=1.0, gamma=0.05)` among 6 families on all `891` training rows (carries selection optimism). |
| **Kaggle Public Leaderboard** | **77.511%** (`0.77511`) | External unlabelled subset of `test.csv` (`n = 418`) | Single-point accuracy on Kaggle's public leaderboard partition only — **not** an estimate of performance on the entire test set or unseen distributions. |

Compared to the public leaderboard (`77.511%`), the observed difference is **`+5.88` percentage points** relative to SVM outer CV (`83.39%`) and **`+5.32` percentage points** relative to Experiment B (`82.83%`).

## 3. Why These Metrics Differ

1. **Selection scope vs. final refit:** Experiment B (`82.83%`) includes the uncertainty of switching model families across folds (selecting Random Forest twice, SVM twice, and XGBoost once), whereas final inner CV (`83.39%`) optimizes across all six candidate families directly on all `891` rows.
2. **Internal random splits vs. external test partition:** Stratified CV tests generalization to i.i.d. random 20% slices of `train.csv`, whereas Kaggle's test set is a fixed, disjoint 418-passenger partition whose public leaderboard evaluates only a subset of `test.csv` (exact split proportion undisclosed).
3. **Single-point external draw vs. fold averaging:** Cross-validation averages across 5 folds (`891` distinct predictions); a single leaderboard number reflects one fixed finite realization with no cross-fold variance averaging.

## 4. SVM Outer-Fold Variation & Subgroup Error Patterns

| Outer Fold | N | Inner CV Acc | Outer Fold Acc | Fold 95% Wilson CI | Selected SVM Params |
| ---: | ---: | ---: | ---: | --- | --- |
| Fold 1 | 179 | 82.72% | **84.36%** | `[78.32%, 88.95%]` | `C=1.0, gamma=0.05` |
| Fold 2 | 178 | 84.01% | **82.58%** | `[76.34%, 87.45%]` | `C=5.0, gamma=0.05` |
| Fold 3 | 178 | 83.45% | **82.02%** | `[75.72%, 86.97%]` | `C=1.0, gamma=0.05` |
| Fold 4 | 178 | 83.45% | **83.15%** | `[76.96%, 87.93%]` | `C=2.0, gamma=0.05` |
| Fold 5 | 178 | 83.03% | **84.83%** | `[78.83%, 89.36%]` | `C=0.5, gamma=0.05` |

- **SVM Outer OOF Confusion Matrix (`n = 891`):** `TN=491`, `FP=58`, `FN=90`, `TP=252` (Accuracy `83.39%`, Balanced Accuracy `81.55%`, F1 `77.25%`).
- **Prediction Rate Calibration Check:** Actual training survival rate is `38.38%`, SVM outer OOF predicted positive rate is `34.79%`, and the refitted final model predicts positive on `38.76%` of `test.csv`.

### Subgroup Error Structure (`Sex`, `Pclass`, `TitleGroup`)

| Subgroup Slice | Count | Errors | FP | FN | Accuracy (%) | Error Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sex=male` | 577 | 86 | 1 | 85 | 85.10% | 14.90% |
| `Sex=female` | 314 | 62 | 57 | 5 | 80.25% | 19.75% |
| `Pclass=3` | 491 | 88 | 48 | 40 | 82.08% | 17.92% |
| `Pclass=1` | 216 | 44 | 4 | 40 | 79.63% | 20.37% |
| `Pclass=2` | 184 | 16 | 6 | 10 | 91.30% | 8.70% |
| `TitleGroup=Mr` | 517 | 80 | 1 | 79 | 84.53% | 15.47% |
| `TitleGroup=Miss` | 185 | 40 | 38 | 2 | 78.38% | 21.62% |
| `TitleGroup=Mrs` | 126 | 22 | 19 | 3 | 82.54% | 17.46% |
| `TitleGroup=Master` | 40 | 1 | 0 | 1 | 97.50% | 2.50% |
| `TitleGroup=Rare` | 23 | 5 | 0 | 5 | 78.26% | 21.74% |

- **Key asymmetric error pattern:** Male errors are predominantly False Negatives (`85 FN` vs. `1 FP`), reflecting adult men who survived unexpectedly under a predominantly negative baseline rule, whereas female errors are predominantly False Positives (`57 FP` vs. `5 FN`, concentrated in 3rd-class / `Miss` and `Mrs` subgroups).

## 5. Statistical Uncertainty Measures & Observable Predictor Differences

### Distinguishing Cross-Validation vs. Binomial Uncertainty

- **Outer-fold sample SD (`±1.06 pp`):** Measures spread across the `5` outer validation fold accuracies (`82.02%–84.83%`), not the standard error on an independent test set.
- **Nominal SE of the 5-fold mean (`1.06% / √5 = ±0.47 pp`):** Descriptive standard error across correlated folds; because every pair of 5-fold outer training sets shares `75%` of training rows, this nominal SE understates true generalization variance and cannot be added to test binomial SE.
- **Descriptive pooled OOF binomial SE (`±1.25 pp`, 95% Wilson CI `[80.80%, 85.69%]`):** Treats the `n = 891` out-of-fold indicators as Bernoulli trials; this is a **descriptive** uncertainty interval (not a fully calibrated generalization confidence interval), because fold training sets overlap by `75%` and predictions remain conditioned on the single 891-row manifest and fixed SVM choice.
- **Independent leaderboard uncertainty:** Kaggle's public/private partition size `n_public` is **not disclosed**, so exact leaderboard SE and confidence intervals are unknown. Any binomial calculation below for `test.csv` sizes is strictly **illustrative**, not observed test-set evidence.

| Scenario | Basis | N | Reference Score | Binomial SE | 95% Wilson CI |
| --- | --- | ---: | ---: | ---: | --- |
| SVM Outer CV OOF (labelled train) | Observed | 891 | 83.389% | ±1.25 pp | `[80.80%, 85.69%]` |
| Illustrative full test.csv size (if 100% public) | Illustrative | 418 | 77.511% | ±2.04 pp | `[73.27%, 81.25%]` |
| Illustrative half test.csv size (if 50% public) | Illustrative | 209 | 77.511% | ±2.89 pp | `[71.38%, 82.65%]` |

> **Boundary on Interpretation:** These separate intervals show that small samples carry substantial uncertainty, **not** that sampling variability explains or accounts for the observed `5.88 pp` difference. Without ground-truth test labels or the true public subset size, finite-sample noise, undisclosed public-split selection, and outcome differences across partitions cannot be separated.

### Observable Predictor Distribution Comparison (`train.csv` vs. Unlabelled `test.csv`)

| Group | Category | Train Share | Test Share | Test − Train (pp) |
| --- | --- | ---: | ---: | ---: |
| Sex | `female` | 35.24% (314) | 36.36% (152) | +1.12 |
| Sex | `male` | 64.76% (577) | 63.64% (266) | -1.12 |
| Pclass | `1` | 24.24% (216) | 25.60% (107) | +1.36 |
| Pclass | `2` | 20.65% (184) | 22.25% (93) | +1.60 |
| Pclass | `3` | 55.11% (491) | 52.15% (218) | -2.95 |
| Embarked | `C` | 18.86% (168) | 24.40% (102) | +5.55 |
| Embarked | `Q` | 8.64% (77) | 11.00% (46) | +2.36 |
| Embarked | `S` | 72.28% (644) | 64.59% (270) | -7.69 |
| TitleGroup | `Mr` | 58.02% (517) | 57.42% (240) | -0.61 |
| TitleGroup | `Miss` | 20.76% (185) | 18.90% (79) | -1.86 |
| TitleGroup | `Mrs` | 14.14% (126) | 17.22% (72) | +3.08 |
| TitleGroup | `Master` | 4.49% (40) | 5.02% (21) | +0.53 |
| TitleGroup | `Rare` | 2.58% (23) | 1.44% (6) | -1.15 |
| FamilySizeGroup | `Solo` | 60.27% (537) | 60.53% (253) | +0.26 |
| FamilySizeGroup | `Small` | 32.77% (292) | 34.69% (145) | +1.92 |
| FamilySizeGroup | `Large` | 6.96% (62) | 4.78% (20) | -2.17 |
| Missingness | `Age Missing` | 19.87% (177) | 20.57% (86) | +0.71 |
| Missingness | `Cabin Missing` | 77.10% (687) | 78.23% (327) | +1.13 |
| Missingness | `Fare Missing` | 0.00% (0) | 0.24% (1) | +0.24 |

### Visualizations

![CV Regimes vs Kaggle Public Leaderboard](figures/29_cv_vs_kaggle_generalization_comparison.png)

![SVM OOF Error Asymmetry and Train vs Test Predictor Differences](figures/30_svm_oof_errors_and_train_test_shift.png)

## 6. Evidence Boundaries & Limitations

- **No causal attribution of the leaderboard gap:** Small predictor shifts exist (`test.csv` differs in `Embarked=C` `+5.55 pp`, `TitleGroup=Mrs` `+3.08 pp`, and `Embarked=S` `-7.69 pp`), and unlabelled `test.csv` outcomes could differ in hard-to-predict subgroups (`Pclass=1` men or `Pclass=3` women), **but without ground-truth test labels we cannot separate distribution shift from finite-sample variance or public/private split selection.**
- **No evidence of CV leakage:** All feature transformers, age imputers, scalers, and hyperparameter searches were strictly isolated within training folds and verified by unit tests.
- **Single leaderboard score discipline:** Tuning thresholds, features, or model families against `77.511%` would leak the public leaderboard and invalidate generalization estimates.

## 7. Reproducibility

```bash
source .venv/bin/activate
PYTHONPATH=src python -m titanic.generalization
```
