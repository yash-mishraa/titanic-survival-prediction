# Final Model Training, Serialization & Kaggle Submission Report (Milestone 5)

## 1. Final Model-Selection Methodology

- **Complete labelled training dataset:** All `891` rows and `10` raw predictor features (`E7` specification: original 7 features + `TitleGroup`, `FamilySize`, `IsAlone`, `FamilySizeGroup`, and fold-safe `ConditionalAgeImputer`).
- **Selection CV:** `StratifiedKFold(n_splits=3, shuffle=True, random_state=123)` executed identically to Experiment B's inner model-family selection across all six candidate families (`Logistic Regression`, `Random Forest`, `Extra Trees`, `Gradient Boosting`, `XGBoost`, `SVM (RBF)`).
- **Safeguards:** `data/raw/test.csv` was excluded from model selection, preprocessing fitting, and threshold choice (`0.50` fixed). No hidden test labels were accessed.

## 2. Full-Training Inner-CV Results (All Six Model Families)

| Model Family | Search | Configs / Space | Mean Inner-CV Accuracy (±SD) | Best Inner Hyperparameters |
| --- | --- | ---: | ---: | --- |
| Logistic Regression | grid | 5 / 5 | 82.94% (±1.61%) | `C=0.5` |
| Random Forest | randomized | 20 / 144 | 83.16% (±1.92%) | `max_depth=5, max_features=sqrt, min_samples_leaf=4, min_samples_split=5, n_estimators=400` |
| Extra Trees | randomized | 20 / 144 | 82.94% (±1.38%) | `max_depth=5, max_features=sqrt, min_samples_leaf=4, min_samples_split=5, n_estimators=400` |
| Gradient Boosting | randomized | 18 / 36 | 82.72% (±2.22%) | `learning_rate=0.1, max_depth=1, min_samples_leaf=5, n_estimators=100` |
| XGBoost | randomized | 20 / 144 | 83.05% (±0.69%) | `colsample_bytree=1.0, learning_rate=0.1, max_depth=3, n_estimators=200, reg_lambda=1, subsample=0.8` |
| SVM (RBF) | grid | 12 / 12 | 83.39% (±1.66%) | `C=1.0, gamma=0.05` |

> **Metric Distinction:**
> - **Milestone 4.1 Experiment B nested outer-CV accuracy:** **`82.83% ± 0.60%`** (the unbiased generalization estimate of the full per-fold family-selection procedure).
> - **Milestone 5 full-training (`n = 891`) inner-CV score:** **`83.39%`** (used solely to select and configure the final model on all labelled data).
> - **Kaggle test-set accuracy:** **Unknown** (ground-truth test labels are withheld by Kaggle; no leaderboard score is claimed or estimated).

## 3. Selected Final Model Family & Hyperparameters

- **Selected family:** **SVM (RBF)**
- **Selected hyperparameters:** `C=1.0, gamma=0.05`
- **Mean inner-CV accuracy (`n = 891`):** `83.39% (±1.66%)`
- **Authoritative classification rule:** `estimator.predict` (`Uses estimator.predict(X) directly (matching inner-CV and Experiment B scoring); predict_proba() is retained for diagnostic analysis only.`)

## 3B. Classification Rule Consistency Audit (Milestone 5.1)

- **CV scoring mechanism:** Both inner-CV (`GridSearchCV`/`RandomizedSearchCV`) and Experiment B outer-fold evaluations compute accuracy using **`estimator.predict()`** (`SVC` hard-margin `decision_function(X) > 0`).
- **Pre-audit submission mechanism:** Milestone 5 originally applied `(predict_proba(X)[:, 1] >= 0.50)`, which relies on Platt scaling (`1 / (1 + exp(A * f(x) + B))`) and is **not** mathematically equivalent to `SVC.predict()` when `B != 0`.
- **Post-audit aligned rule:** Submission generation now uses **`estimator.predict()`** directly so final inference matches CV evaluation identically (`predict_proba` is retained only for diagnostics).
- **5-fold outer OOF CV disagreements (`predict()` vs `predict_proba >= 0.50`):** `0 / 891` (`0.00%`); OOF accuracy `83.39%` vs `83.39%`.
- **3-fold inner OOF CV disagreements:** `0 / 891` (`0.00%`); OOF accuracy `83.39%` vs `83.39%`.
- **Final refitted model disagreements (train / test):** `0 / 891` (`0.00%`) on train; `0 / 418` (`0.00%`) on test.
- **Did `submissions/submission.csv` predictions change?** `No` (`0` test rows differed).

## 4. Final Refitting Procedure

- After inner-CV selection, the winning pipeline (`TitleExtractor → FamilyFeatureExtractor → ConditionalAgeImputer → ColumnTransformer → Classifier`) was cloned and refitted on all `891` rows of `data/raw/train.csv` (`random_state=42`).
- Because all feature engineering and preprocessing steps reside inside the `sklearn.pipeline.Pipeline`, inference requires only raw test columns (`RAW_FEATURE_COLUMNS`).

## 5. Serialized Artifact Locations

- **Model pipeline artifact:** `artifacts/final_model.joblib` (serialized with `joblib==1.6.0`)
- **Metadata JSON:** `artifacts/final_model_metadata.json`
- **Reload equivalence check:** `True` (predictions and probabilities from reloaded artifact match in-memory fitted model identically).

## 6. Submission-Generation Procedure

- Loaded untouched `data/raw/test.csv` (`418` rows), selected `RAW_FEATURE_COLUMNS`, and generated binary predictions using `estimator.predict` (`reloaded_estimator.predict(X_test)`), matching the CV evaluation rule.
- Wrote `submissions/submission.csv` without a pandas index column.

## 7. Submission Validation Results

- **Rows:** `418` (matches `test.csv`)
- **Columns:** `['PassengerId', 'Survived']`
- **PassengerId integrity:** Unique, non-null, and exact order match with `data/raw/test.csv`
- **Survived values:** Non-null integer `{0, 1}`
- **Test prediction distribution (unlabelled):** `162` predicted survived (`38.76%`), `256` predicted not survived.

## 8. Reproducibility Instructions

```bash
source .venv/bin/activate
PYTHONPATH=src python -m titanic.final_training
pytest -v
```

- Runtime environment: Python `3.11.18`, `pandas==2.3.3`, `numpy==2.0.2`, `scikit-learn==1.6.1`, `xgboost==2.1.4`.

## 9. Known Limitations

- Test-set ground truth is unavailable locally; actual Kaggle leaderboard performance cannot be measured without submitting to Kaggle.
- Inner-CV accuracy (`n = 891`) slightly overestimates expected out-of-sample accuracy compared to Experiment B's unbiased nested outer estimate (`82.83% ± 0.60%`).
- Apple Silicon `numpy==2.0.2` + `Accelerate` BLAS `matmul` `RuntimeWarning`s remain unsuppressed when `LogisticRegression` runs during inner CV (verified harmless in Milestone 2.1).
