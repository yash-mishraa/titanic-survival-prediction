# Feature Engineering & Controlled Ablation Report (Milestone 3)

## 1. Motivation for Each Feature Group

- **Title & TitleGroup (`Name`):** EDA showed strong survival and age separation between `Master` (`57.50%` survival, median age `3.5`), `Mr` (`15.67%`, median `30.0`), `Miss` (`70.27%`), `Mrs` (`79.37%`), and honorifics (`Rare`).
- **Family features (`SibSp`, `Parch`):** Survival followed a non-linear arch — solo travelers (`30.35%`) and large families (`5+`, `0%`–`33.33%`) fared substantially worse than small families (`2–4`, `55.28%`–`72.41%`).
- **Cabin features (`Cabin`):** Missingness is strongly tied to `Pclass` (`18.52%` Class 1 vs. `97.56%` Class 3), and `HasCabin` separates survival (`66.67%` vs. `29.99%`).
- **LogFare (`Fare`):** Raw `Fare` has skewness `4.79`; `log1p(Fare)` reduces skewness to `0.39` while preserving zero-fare entries.
- **Ticket features (`Ticket`):** `TicketPrefix` captures booking class/office prefixes, while `TicketGroupSize` approximates shared-ticket party size beyond `SibSp`/`Parch`.
- **Fold-safe `Age` imputation:** Global median `Age` ignores `TitleGroup` and `Pclass` differences (e.g., `Master` vs. `Mr` across classes).

## 2. Transformer Architecture

All custom transformers live in [`src/titanic/features.py`](../src/titanic/features.py) and follow `scikit-learn` `BaseEstimator` / `TransformerMixin` conventions:
- `TitleExtractor` → `Title`, `TitleGroup`
- `FamilyFeatureExtractor` → `FamilySize`, `IsAlone`, `FamilySizeGroup`
- `CabinFeatureExtractor` → `HasCabin`, `CabinDeck`
- `FareFeatureExtractor` → `LogFare`
- `TicketPrefixExtractor` → `TicketPrefix`
- `TicketGroupSizeTransformer` → `TicketGroupSize`
- `ConditionalAgeImputer` → fold-safe hierarchical median `Age` imputation

Pipeline flow per experiment: `Raw DataFrame (excluding PassengerId, Survived) → Feature Engineering Pipeline → ColumnTransformer → Classifier`.

## 3. Leakage-Prevention Design

- `PassengerId` and `Survived` are excluded from predictor inputs before pipeline fitting.
- Every transformer is cloned independently per CV fold and `fit()` is called strictly on the training fold.
- `TicketGroupSizeTransformer` learns normalized ticket frequencies strictly from training-fold rows; unseen or missing tickets receive fallback `1`.
- `TicketPrefixExtractor` determines frequent prefixes (`count >= 5`) strictly from training-fold rows; rare/unseen prefixes map to `RARE`.
- `ConditionalAgeImputer` learns medians strictly from observed training-fold ages using the hierarchy `(TitleGroup, Pclass) → TitleGroup → Pclass → global training median`, preserving all observed `Age` values.
- `OneHotEncoder(handle_unknown="ignore")` safely handles unseen validation categories.

## 4. Exact Feature Definitions

- `Title`: regex `r",\s*([^\.]+)\."` extracted from `Name` (missing → `Unknown`).
- `TitleGroup`: equivalent mapping (`Mlle`/`Ms` → `Miss`, `Mme` → `Mrs`), retaining `{Mr, Mrs, Miss, Master}` and mapping all other/unseen titles to `Rare`.
- `FamilySize`: `SibSp + Parch + 1`; `IsAlone`: `1` if `FamilySize == 1` else `0`; `FamilySizeGroup`: `Solo` (`1`), `Small` (`2–4`), `Large` (`>= 5`).
- `HasCabin`: `1` if non-empty `Cabin` else `0`; `CabinDeck`: first alphabetical character uppercased (missing → `Missing`).
- `LogFare`: `log1p(Fare)` for finite `Fare >= 0`, else `NaN` (imputed downstream by fold-level `SimpleImputer(strategy="median")`).
- `TicketPrefix`: normalized uppercase non-digit prefix tokens (`NUMERIC` if digits-only, `MISSING` if null), collapsed to `RARE` when training-fold frequency `< 5`.
- `TicketGroupSize`: training-fold count of normalized `Ticket` string (`1` for unseen/missing tickets).

## 5. Ablation Experiment Setup

- **CV splitter:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (`n = 891` rows, identical splits across all experiments).
- **Model families (Milestone 2 configurations, no tuning):**
  - `LogisticRegression(max_iter=1000, random_state=42)` with `StandardScaler` on numerical features.
  - `RandomForestClassifier(n_estimators=200, random_state=42)` without numerical scaling.

| Code | Description | Numerical Features | Categorical Features |
| --- | --- | --- | --- |
| E0 | Original 7 baseline features | Age, SibSp, Parch, Fare | Pclass, Sex, Embarked |
| E1 | E0 + TitleGroup from Name | Age, SibSp, Parch, Fare | Pclass, Sex, Embarked, TitleGroup |
| E2 | E1 + FamilySize, IsAlone, FamilySizeGroup | Age, SibSp, Parch, Fare, FamilySize, IsAlone | Pclass, Sex, Embarked, TitleGroup, FamilySizeGroup |
| E3 | E2 + HasCabin, CabinDeck | Age, SibSp, Parch, Fare, FamilySize, IsAlone, HasCabin | Pclass, Sex, Embarked, TitleGroup, FamilySizeGroup, CabinDeck |
| E4 | E3 + LogFare = log1p(Fare) | Age, SibSp, Parch, Fare, FamilySize, IsAlone, HasCabin, LogFare | Pclass, Sex, Embarked, TitleGroup, FamilySizeGroup, CabinDeck |
| E5 | E4 + normalized TicketPrefix | Age, SibSp, Parch, Fare, FamilySize, IsAlone, HasCabin, LogFare | Pclass, Sex, Embarked, TitleGroup, FamilySizeGroup, CabinDeck, TicketPrefix |
| E6 | Justified E2 base + fold-fitted TicketGroupSize | Age, SibSp, Parch, Fare, FamilySize, IsAlone, TicketGroupSize | Pclass, Sex, Embarked, TitleGroup, FamilySizeGroup |
| E7 | Justified E2 base + TitleGroup/Pclass ConditionalAgeImputer | Age, SibSp, Parch, Fare, FamilySize, IsAlone | Pclass, Sex, Embarked, TitleGroup, FamilySizeGroup |

> **Sequence Rationale:** After evaluating `E0`–`E5`, `E2` (`E0 + TitleGroup + Family`) achieved the strongest/cleanest performance without sparse noisy `CabinDeck`/`TicketPrefix` columns (`82.94%` LR, `81.03%` RF). Therefore `E6` (`+ TicketGroupSize`) and `E7` (`+ ConditionalAgeImputer`) were evaluated directly on `E2` to isolate their incremental impact cleanly.

## 6. Per-Fold Results

### Logistic Regression

| Exp | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean Acc | Std Dev | Δ vs E0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 78.21% | 80.34% | 79.78% | 78.09% | 82.02% | 79.69% | ±1.46% | +0.00 pp |
| E1 | 82.68% | 80.90% | 84.27% | 82.02% | 84.27% | 82.83% | ±1.31% | +3.14 pp |
| E2 | 84.36% | 81.46% | 83.15% | 82.58% | 83.15% | 82.94% | ±0.94% | +3.25 pp |
| E3 | 84.36% | 83.71% | 80.34% | 82.58% | 83.71% | 82.94% | ±1.42% | +3.25 pp |
| E4 | 84.36% | 83.15% | 80.34% | 82.58% | 82.58% | 82.60% | ±1.30% | +2.91 pp |
| E5 | 84.92% | 81.46% | 80.34% | 82.02% | 81.46% | 82.04% | ±1.54% | +2.35 pp |
| E6 | 83.80% | 81.46% | 83.15% | 82.58% | 83.71% | 82.94% | ±0.86% | +3.25 pp |
| E7 | 83.80% | 82.02% | 83.15% | 82.58% | 83.15% | 82.94% | ±0.60% | +3.25 pp |

### Random Forest

| Exp | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean Acc | Std Dev | Δ vs E0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 83.80% | 79.21% | 78.09% | 81.46% | 82.58% | 81.03% | ±2.11% | +0.00 pp |
| E1 | 82.12% | 79.78% | 79.78% | 81.46% | 82.02% | 81.03% | ±1.05% | +0.00 pp |
| E2 | 82.12% | 79.21% | 78.09% | 82.02% | 83.71% | 81.03% | ±2.06% | +0.00 pp |
| E3 | 83.80% | 78.09% | 78.65% | 80.90% | 81.46% | 80.58% | ±2.06% | -0.45 pp |
| E4 | 83.24% | 78.65% | 78.65% | 80.90% | 83.15% | 80.92% | ±2.03% | -0.11 pp |
| E5 | 85.47% | 77.53% | 78.65% | 82.58% | 82.58% | 81.36% | ±2.90% | +0.34 pp |
| E6 | 83.24% | 79.21% | 76.97% | 81.46% | 83.15% | 80.81% | ±2.41% | -0.22 pp |
| E7 | 81.56% | 80.34% | 80.90% | 83.15% | 82.58% | 81.71% | ±1.04% | +0.68 pp |

## 7. Mean CV Results & Metric Summary

### Logistic Regression

| Exp | Mean Acc (±SD) | Δ vs E0 | Mean Prec | Mean Recall | Mean F1 | Mean Bal Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 79.69% (±1.46%) | +0.00 pp | 75.47% | 70.16% | 72.58% | 77.88% |
| E1 | 82.83% (±1.31%) | +3.14 pp | 79.27% | 75.12% | 77.03% | 81.37% |
| E2 | 82.94% (±0.94%) | +3.25 pp | 79.65% | 74.83% | 77.07% | 81.40% |
| E3 | 82.94% (±1.42%) | +3.25 pp | 78.43% | 76.59% | 77.45% | 81.74% |
| E4 | 82.60% (±1.30%) | +2.91 pp | 77.79% | 76.59% | 77.11% | 81.46% |
| E5 | 82.04% (±1.54%) | +2.35 pp | 77.61% | 74.83% | 76.15% | 80.67% |
| E6 | 82.94% (±0.86%) | +3.25 pp | 79.65% | 74.83% | 77.07% | 81.41% |
| E7 | 82.94% (±0.60%) | +3.25 pp | 79.25% | 75.42% | 77.22% | 81.52% |

### Random Forest

| Exp | Mean Acc (±SD) | Δ vs E0 | Mean Prec | Mean Recall | Mean F1 | Mean Bal Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 81.03% (±2.11%) | +0.00 pp | 76.35% | 73.68% | 74.89% | 79.65% |
| E1 | 81.03% (±1.05%) | +0.00 pp | 75.63% | 74.85% | 75.17% | 79.87% |
| E2 | 81.03% (±2.06%) | +0.00 pp | 75.60% | 74.84% | 75.15% | 79.86% |
| E3 | 80.58% (±2.06%) | -0.45 pp | 75.73% | 73.10% | 74.32% | 79.17% |
| E4 | 80.92% (±2.03%) | -0.11 pp | 75.86% | 73.97% | 74.87% | 79.61% |
| E5 | 81.36% (±2.90%) | +0.34 pp | 75.89% | 75.72% | 75.77% | 80.30% |
| E6 | 80.81% (±2.41%) | -0.22 pp | 75.24% | 74.54% | 74.78% | 79.62% |
| E7 | 81.71% (±1.04%) | +0.68 pp | 77.79% | 73.40% | 75.49% | 80.15% |

## 8. Comparison Against Original Baselines

- **Logistic Regression:** Improved substantially from `79.69% ± 1.46%` (`E0`) to **`82.94% ± 0.60%`** (`E7`, `+3.25 pp`, fold SD halved from `±1.46%` to `±0.60%`). Nearly all gain came from `TitleGroup` (`E1`: `+3.14 pp`) and `FamilySize`/`FamilySizeGroup` (`E2`: `+0.11 pp`), while `CabinDeck`, `LogFare`, and `TicketPrefix` slightly diluted linear generalization.
- **Random Forest:** Improved from `81.03% ± 2.11%` (`E0`) to **`81.71% ± 1.04%`** (`E7`, `+0.68 pp`, fold SD halved from `±2.11%` to `±1.04%`). Conditional `Age` imputation was the decisive gain for Random Forest, whereas sparse categorical additions (`CabinDeck`, `TicketPrefix`) and training-only `TicketGroupSize` increased fold variance or slightly lowered mean accuracy.
- **Statistical caution:** On `n = 891`, small differences between `0.5–1.0 pp` (~4–9 passengers) remain within fold-to-fold standard error (`~0.6–2.1 pp`) and should not be over-interpreted as statistically significant in isolation.

## 9. Best Feature Configuration by Model Family

- **Logistic Regression best:** **E7** (`82.94% ± 0.60%`, OOF `82.94%`).
- **Random Forest best:** **E7** (`81.71% ± 1.04%`, OOF `81.71%`).
- Across both families, **`E7` (`E0 + TitleGroup + Family + ConditionalAgeImputer`)** is the strongest, lowest-variance engineered configuration overall.

## 10. Feature Importance & Coefficient Interpretation (E7, Training Folds Only)

### Random Forest Top 12 Transformed Features (Fold-Averaged Gini Importance)

| Transformed Feature | Feature Group | Mean Importance | Std Dev |
| --- | --- | ---: | ---: |
| `Fare` | `Fare` | 0.2235 | ±0.0035 |
| `Age` | `Age` | 0.2157 | ±0.0046 |
| `TitleGroup_Mr` | `TitleGroup` | 0.0973 | ±0.0047 |
| `Sex_female` | `Sex` | 0.0886 | ±0.0041 |
| `Sex_male` | `Sex` | 0.0820 | ±0.0045 |
| `Pclass_3` | `Pclass` | 0.0416 | ±0.0034 |
| `FamilySize` | `FamilySize` | 0.0319 | ±0.0020 |
| `Pclass_1` | `Pclass` | 0.0257 | ±0.0029 |
| `TitleGroup_Miss` | `TitleGroup` | 0.0241 | ±0.0032 |
| `SibSp` | `SibSp` | 0.0219 | ±0.0023 |
| `Parch` | `Parch` | 0.0191 | ±0.0013 |
| `TitleGroup_Mrs` | `TitleGroup` | 0.0189 | ±0.0027 |

### Random Forest Grouped Importance (Summed Across One-Hot Levels)

| Feature Group | Summed Mean Importance |
| --- | ---: |
| `Fare` | 0.2235 |
| `Age` | 0.2157 |
| `Sex` | 0.1706 |
| `TitleGroup` | 0.1575 |
| `Pclass` | 0.0805 |
| `FamilySizeGroup` | 0.0400 |
| `Embarked` | 0.0335 |
| `FamilySize` | 0.0319 |
| `SibSp` | 0.0219 |
| `Parch` | 0.0191 |
| `IsAlone` | 0.0060 |

### Logistic Regression Top 12 Coefficients by Magnitude (Fold-Averaged)

| Transformed Feature | Feature Group | Mean Coef | Std Dev |
| --- | --- | ---: | ---: |
| `TitleGroup_Master` | `TitleGroup` | +1.5921 | ±0.1173 |
| `TitleGroup_Mr` | `TitleGroup` | -1.2280 | ±0.0560 |
| `Pclass_1` | `Pclass` | +1.0660 | ±0.0695 |
| `Pclass_3` | `Pclass` | -0.9883 | ±0.0497 |
| `FamilySizeGroup_Large` | `FamilySizeGroup` | -0.9820 | ±0.1223 |
| `Sex_female` | `Sex` | +0.8554 | ±0.0549 |
| `FamilySizeGroup_Small` | `FamilySizeGroup` | +0.8313 | ±0.0909 |
| `Sex_male` | `Sex` | -0.8031 | ±0.0527 |
| `TitleGroup_Rare` | `TitleGroup` | -0.7640 | ±0.1574 |
| `TitleGroup_Mrs` | `TitleGroup` | +0.5800 | ±0.0496 |
| `Age` | `Age` | -0.4089 | ±0.0666 |
| `IsAlone` | `IsAlone` | +0.3502 | ±0.0821 |

**Interpretation & Caveats:**
- Both models align closely with EDA: `TitleGroup` (`Mr`, `Master`, `Mrs`, `Miss`), `Sex`, `Age`, `Fare`, `Pclass`, and `FamilySize`/`FamilySizeGroup` drive predictions.
- Gini importance favors high-cardinality continuous features (`Fare`, `Age`) over binary indicators and reflects in-sample split impurity reduction rather than causal effect.
- Logistic Regression coefficients reflect associations conditional on all other features; numerical coefficients are per 1-SD change (`StandardScaler`), whereas one-hot coefficients reflect redundant (`drop=None`) L2-regularized dummy weights and cannot be interpreted causally or independently.

## 11. Visualisations

- `reports/figures/16_ablation_mean_accuracy_comparison.png` — Mean 5-fold CV accuracy (`E0`–`E7`).
- `reports/figures/17_ablation_fold_accuracy_comparison.png` — Fold-wise accuracy comparison (`E0` vs. best engineered).
- `reports/figures/18_engineered_rf_feature_importances.png` — Individual and grouped Gini importances for `E7` Random Forest.
- `reports/figures/19_baseline_vs_engineered_comparison.png` — Multi-metric comparison (`E0` vs. `E7`).

## 12. Limitations, Remaining Opportunities & Next Milestone

- **Fold-only `TicketGroupSize` shrinkage:** Because 20% of passengers sit in each validation fold, training-only ticket counts underestimate true party size for split groups. `FarePerPerson = Fare / FamilySize` (row-local, zero cross-row leakage) is worth testing later.
- **Apple Silicon `matmul` RuntimeWarnings:** As established in Milestone 2.1, `numpy==2.0.2` + Apple Silicon `Accelerate` BLAS continues to emit spurious `matmul` `RuntimeWarning`s for `LogisticRegression` without affecting numerical accuracy.
- **Recommendation for Milestone 4:** Benchmark additional model families (e.g., Gradient Boosting, `XGBoost`, SVM/ExtraTrees) and disciplined nested/CV hyperparameter tuning on the `E7` (and `E2`/`E4` variant) feature set, followed by error analysis on 3rd-class females and 1st-class males.
