# Reports Index

This directory preserves the chronological experimental reports and visualisations across every milestone of the Titanic Survival Prediction project. Historical reports are kept intact so baseline, ablation, and nested model-selection comparisons remain transparent.

| Report | Milestone | Purpose |
| --- | --- | --- |
| [EDA Summary](eda_summary.md) | Milestone 1 | Data quality audit, missingness patterns, survival breakdowns, statistical tests, and train/test alignment from [the EDA notebook](../notebooks/01_data_exploration.ipynb). |
| [Baseline Model Comparison](baseline_model_comparison.md) | Milestones 2 & 2.1 | 5-fold stratified CV baselines on the original 7 features (`Dummy`, `Logistic Regression`, `Decision Tree`, `Random Forest`) and the Apple Silicon `numpy`/`Accelerate` `matmul` warning investigation. |
| [Feature Engineering & Ablation](feature_engineering_ablation.md) | Milestone 3 | Incremental `E0`–`E7` ablation study, leakage-free transformer definitions, and `E7` feature importance/coefficient analysis. |
| [Model Selection & Nested CV](model_selection_nested_cv.md) | Milestones 4 & 4.1 | Six-family constrained hyperparameter search separating **Experiment A** (per-family nested tuning) from **Experiment B** (independent per-fold nested model-family selection), plus error and threshold analysis. |
| [Final Model & Submission](final_model_and_submission.md) | Milestones 5 & 5.1 | Full-training (`n = 891`) inner-CV selection (`SVM (RBF)`), artifact serialization, Kaggle submission validation (`418` rows), and the `estimator.predict()` consistency audit. |

## Visualisations

All 25 generated figures are stored in [`figures/`](figures/):

- `01`–`12`: Exploratory data analysis charts
- `13`–`15`: Milestone 2 baseline model comparison and confusion matrix
- `16`–`19`: Milestone 3 feature engineering ablation and feature importances
- `20`–`25`: Milestone 4 nested CV comparison, error analysis, threshold sweep, and permutation vs. Gini importance

Return to the [project README](../README.md).
