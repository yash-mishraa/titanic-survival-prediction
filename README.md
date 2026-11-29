# Titanic Survival Prediction

[![Python 3.11](https://img.shields.io/badge/Python-3.11.18-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-31118/)
[![CI](https://github.com/yash-mishraa/titanic-survival-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/yash-mishraa/titanic-survival-prediction/actions/workflows/ci.yml)
[![scikit-learn 1.6.1](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/1.6/)
[![XGBoost 2.1.4](https://img.shields.io/badge/XGBoost-2.1.4-189FDD)](https://xgboost.readthedocs.io/)
[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Titanic-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/titanic)
[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/meowshra/titanic-survival-prediction)

An end-to-end, leakage-free machine learning engineering workflow for the Kaggle [Titanic — Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) competition. Given passenger manifest attributes (`Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`), the task is a **supervised binary classification** problem predicting whether each passenger survived (`1`) or did not survive (`0`), evaluated using classification accuracy.

---

## Companion Kaggle Notebook

The companion [Kaggle notebook — Titanic Survival Prediction](https://www.kaggle.com/code/meowshra/titanic-survival-prediction) presents the competition workflow in an executable, notebook-first format, including dataset exploration, visual analysis, feature engineering, model evaluation, threshold analysis, and permutation-importance interpretation. The repository remains the source for the modular Python implementation, reproducible workflows, reports, and automated tests.

---

## Results Overview

| Metric | Result | Scope & Interpretation |
| --- | ---: | --- |
| Nested outer-CV accuracy (Experiment B) | **82.83% ± 0.60%** | Unbiased 5×3 nested CV estimate of per-fold model-family selection (`n = 891`) |
| Experiment A: SVM (RBF) outer CV | **83.39% ± 1.06%** | Outer 5-fold CV of inner-tuned RBF SVM on `E7` (`n = 891`) |
| Final full-training inner-CV accuracy | **83.39% ± 1.66%** | 3-fold inner CV over all `891` training rows (`SVM (RBF)`, `C=1.0`, `gamma=0.05`) |
| Kaggle public leaderboard | **77.511%** (`0.77511`) | External evaluation on Kaggle's public subset of `test.csv` (accepted submission; not tuned against) |
| Training rows | **891** | Labelled historical manifest (`data/raw/train.csv`) |
| Test rows | **418** | Unlabelled Kaggle evaluation set (`data/raw/test.csv`) |
| Passing tests (local) | **41** | Automated `pytest` suite (`34` offline unit/reproducibility tests + `7` dataset/artifact integration tests) |

> **Important Distinction:** **82.83% ± 0.60%** (**Experiment B**) is the unbiased nested CV estimate of the complete model-family selection procedure; **83.39% ± 1.06%** (**Experiment A SVM**) evaluates tuned RBF SVM across outer CV folds; **83.39% ± 1.66%** is the post-selection inner-CV score across all `891` rows; and **77.511%** (`0.77511`) is the external **Kaggle public leaderboard** score measured on Kaggle's public test split only. The public leaderboard score is **not** a generalization estimate for the entire hidden test set, and test labels remain withheld by Kaggle.

---

## Technical Stack

All dependencies are pinned in [`requirements.txt`](requirements.txt) and verified on **Python 3.11.18** (macOS Apple Silicon, with Homebrew `libomp` for OpenMP):

- **Core data & scientific stack:** `pandas==2.3.3`, `numpy==2.0.2`, `scipy==1.13.1`
- **Machine learning & serialization:** `scikit-learn==1.6.1`, `xgboost==2.1.4`, `joblib==1.6.0`
- **Visualization & notebooks:** `matplotlib==3.9.4`, `seaborn==0.13.2`, `jupyter==1.1.1`, `ipykernel==6.31.0`
- **Testing:** `pytest==8.4.2`

---

## Dataset Description

The raw Kaggle files live under `data/raw/` (git-ignored and read-only):

- `data/raw/train.csv` (`891` rows × `12` columns): Predictor attributes plus the binary target `Survived` (`549` negative / `61.62%`, `342` positive / `38.38%`).
- `data/raw/test.csv` (`418` rows × `11` columns): Identical predictor schema without `Survived` (`PassengerId` `892..1309`). Kaggle test labels are unavailable locally.
- `data/raw/gender_submission.csv` (`418` rows × `2` columns): Sample submission format (`PassengerId`, `Survived`); inspected only for schema/ID integrity during bootstrap and never used as ground-truth labels.

**Predictor groups & missing-value profile:**
- **Numerical:** `Age` (`19.87%` train / `20.57%` test missing), `SibSp`, `Parch`, `Fare` (`0%` train / `0.24%` test missing — 1 passenger in `test.csv`).
- **Categorical & semi-structured:** `Pclass`, `Sex`, `Embarked` (`0.22%` train / `0%` test missing), `Name`, `Ticket`, `Cabin` (`77.10%` train / `78.23%` test missing).
- **Dataset limitations:** Small sample size (`n = 891`), non-random missingness (`Cabin` missing in `18.52%` of 1st-class vs. `97.56%` of 3rd-class train rows; `Age` missing in `27.70%` of 3rd-class train rows), and zero-fare entries (`15` training rows).

---

## Exploratory Data Analysis

Full analysis is documented in [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) and summarized in [`reports/eda_summary.md`](reports/eda_summary.md):

- **Sex & Class interaction:** Overall survival was `74.20%` (`233/314`) for females vs. `18.89%` (`109/577`) for males, and `62.96%` (1st class), `47.28%` (2nd class), and `24.24%` (3rd class). Across `Sex × Pclass`, 1st- and 2nd-class females survived at `96.81%` and `92.11%`, respectively, whereas 3rd-class females dropped to `50.00%`.
- **Embarkation confounding:** Cherbourg (`C`) had higher overall survival (`55.36%` vs. `33.70%` at `S`), largely confounded by `50.60%` 1st-class share at `C` vs. `19.72%` at `S`.
- **Family-size pattern:** Non-linear curve — solo travelers survived at `30.35%`, small families (`2–4`) at `55.28%–72.41%`, and large families (`5+`) dropped to `0.00%–33.33%`.
- **Fare distribution:** Heavily right-skewed (`skew = 4.79`, median `14.45`, max `512.33`); quartile survival rose monotonically from `19.73%` (Q1) to `58.11%` (Q4).
- **Cabin & Title signals:** Passengers with a cabin record survived at `66.67%` vs. `29.99%` without. Extracting `Title` separated boys (`Master`: `57.50%` survival, median age `3.5`) from adult men (`Mr`: `15.67%` survival, median age `30.0`).

![Survival Rate by Pclass and Sex and Embarkation Port Class Composition](reports/figures/06_multivariate_sex_pclass_embarked.png)

---

## Feature Engineering

All feature transformers live in [`src/titanic/features.py`](src/titanic/features.py) as clone-compatible `scikit-learn` `BaseEstimator`/`TransformerMixin` classes executed inside the `Pipeline` so every learned statistic is fit strictly on training folds.

### Retained `E7` Pipeline Features

| Component | Output Features | Definition & Leakage Control |
| --- | --- | --- |
| `TitleExtractor` | `Title`, `TitleGroup` | Extracts regex title from `Name`, maps `Mlle`/`Ms` → `Miss` and `Mme` → `Mrs`, retains `{Mr, Mrs, Miss, Master}`, and folds rare/unseen titles to `Rare`. |
| `FamilyFeatureExtractor` | `FamilySize`, `IsAlone`, `FamilySizeGroup` | `FamilySize = SibSp + Parch + 1`, `IsAlone = 1` if `FamilySize == 1`, `FamilySizeGroup` ∈ `{Solo (1), Small (2–4), Large (>= 5)}`. |
| `ConditionalAgeImputer` | Imputed `Age` | Learns training-fold median `Age` along `(TitleGroup, Pclass) → TitleGroup → Pclass → global training median`, preserving observed ages. |
| `ColumnTransformer` | Scaled numeric & OHE categoricals | Numerical (`Age`, `SibSp`, `Parch`, `Fare`, `FamilySize`, `IsAlone`): fold median imputation (+ `StandardScaler` for linear/SVM models). Categorical (`Pclass`, `Sex`, `Embarked`, `TitleGroup`, `FamilySizeGroup`): fold most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`. |

### Experimental Features Evaluated but Not Retained in `E7`

During the [Milestone 3 ablation study](reports/feature_engineering_ablation.md) and [Milestone 4 variant check](reports/model_selection_nested_cv.md), `CabinFeatureExtractor` (`HasCabin`, `CabinDeck`), `FareFeatureExtractor` (`LogFare`), `TicketPrefixExtractor` (`TicketPrefix`), fold-fitted `TicketGroupSizeTransformer` (`TicketGroupSize`), and row-local `FarePerPersonExtractor` (`FarePerPerson`) were evaluated and omitted from the final `E7` pipeline because sparse indicators (`CabinDeck`, `TicketPrefix`) and fold-shrunk `TicketGroupSize` did not consistently improve generalization over `E7`.

![Controlled Feature Engineering Ablation E0 to E7](reports/figures/16_ablation_mean_accuracy_comparison.png)

---

## Modelling Methodology & Architecture

```mermaid
flowchart TD
    A["Raw Titanic CSVs (data/raw/)"] --> B["Load & Split Predictors (src/titanic/data.py)\nExclude PassengerId & Survived"]
    B --> C["E7 Feature Pipeline\nTitleExtractor -> FamilyFeatureExtractor -> ConditionalAgeImputer"]
    C --> D["Fold-Local ColumnTransformer\nMedian/Mode Imputation, OneHotEncoder, Optional StandardScaler"]

    subgraph NestCV ["Nested CV Evaluation (Offline, Train Only)"]
        direction TB
        E["Outer CV: StratifiedKFold(5, random_state=42)"] --> F["Inner CV: StratifiedKFold(3, random_state=123)\n6 Model Families, Constrained Search"]
        F --> G["Exp A: Per-Family Outer Scores\nExp B: Per-Fold Family Selection (82.83% ± 0.60%)"]
    end

    D --> NestCV

    subgraph FinalTrain ["Final Training & Inference Path"]
        direction TB
        H["Inner 3-Fold CV on All 891 Training Rows"] --> I["Select Winning Family & Params\n(SVM RBF: C=1.0, gamma=0.05)"]
        I --> J["Refit Complete Pipeline on All 891 Rows"]
        J --> K["Serialize Artifacts\nartifacts/final_model.joblib + metadata JSON"]
        T["data/raw/test.csv (418 rows, untouched during selection/fit)"] --> L["Reloaded Model Inference\nRule: estimator.predict()"]
        K --> L
        L --> M["Validate Submission Contract\nsubmissions/submission.csv"]
    end

    D --> H
```

1. **Baselines ([`src/titanic/baseline.py`](src/titanic/baseline.py)):** Evaluated `DummyClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, and `RandomForestClassifier` on the original 7 features using `StratifiedKFold(5, shuffle=True, random_state=42)`.
2. **Controlled Ablation ([`src/titanic/ablation.py`](src/titanic/ablation.py)):** Incrementally evaluated `E0`–`E7` on identical folds across `LogisticRegression` and `RandomForestClassifier`, establishing `E7` (`82.94% ± 0.60%` LR, `81.71% ± 1.04%` RF).
3. **Nested CV & Constrained Tuning ([`src/titanic/model_selection.py`](src/titanic/model_selection.py)):** Evaluated six families (`Logistic Regression`, `Random Forest`, `Extra Trees`, `Gradient Boosting`, `XGBoost`, `SVM (RBF)`) with `Outer: StratifiedKFold(5, shuffle=True, random_state=42)` and `Inner: StratifiedKFold(3, shuffle=True, random_state=123)`:
   - **Experiment A (Per-Family Nested Tuning):** Evaluates constrained hyperparameter tuning within each family independently.
   - **Experiment B (Nested Model-Family Selection):** Independently runs inner CV across all six families *inside each outer fold*, selects the winning family and hyperparameters from that fold's inner CV alone, refits on the full outer training split, and predicts the outer validation split once. Because Experiment B includes the model-family selection step inside the outer loop, **`82.83% ± 0.60%`** is the unbiased generalization estimate of the overall selection methodology.

---

## Model Comparison

### Baseline vs. Engineered (`E7`) Development CV (`StratifiedKFold(5, random_state=42)`)

| Model | Original 7 Features (`E0`) | Engineered `E7` (Untuned) |
| --- | ---: | ---: |
| Dummy (`most_frequent`) | `61.62% ± 0.23%` | — |
| Decision Tree | `78.45% ± 2.88%` | — |
| Logistic Regression | `79.69% ± 1.46%` | `82.94% ± 0.60%` |
| Random Forest (`200` trees) | `81.03% ± 2.11%` | `81.71% ± 1.04%` |

### Experiment A — Per-Family Nested 5×3 CV (`E7`, Constrained Search)

| Model Family | Configs / Space | Mean Inner CV | Mean Outer CV (±SD) | Outer F1 | Outer Bal Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (`GridSearchCV`) | 5 / 5 | 83.08% | **83.05% (±0.67%)** | 77.34% | 81.61% |
| Random Forest (`RandomizedSearchCV`) | 20 / 144 | 83.58% | **82.94% (±0.60%)** | 76.70% | 81.13% |
| Extra Trees (`RandomizedSearchCV`) | 20 / 144 | 83.30% | **82.94% (±1.37%)** | 76.40% | 80.96% |
| Gradient Boosting (`RandomizedSearchCV`) | 18 / 36 | 83.19% | **83.05% (±0.45%)** | 76.49% | 80.96% |
| XGBoost (`RandomizedSearchCV`) | 20 / 144 | 83.33% | **83.28% (±0.86%)** | 76.68% | 81.08% |
| SVM (RBF) (`GridSearchCV`) | 12 / 12 | 83.33% | **83.39% (±1.06%)** | 77.25% | 81.55% |

### Experiment B — Complete Nested Model-Family Selection (`E7`)

| Outer Fold | Selected Family | Selected Hyperparameters | Inner CV Acc | Outer Fold Acc |
| --- | --- | --- | ---: | ---: |
| Fold 1 | Random Forest | `max_depth=5, max_features=sqrt, min_samples_leaf=4, min_samples_split=5, n_estimators=400` | 83.56% | 83.80% |
| Fold 2 | SVM (RBF) | `C=5.0, gamma=0.05` | 84.01% | 82.58% |
| Fold 3 | SVM (RBF) | `C=1.0, gamma=0.05` | 83.45% | 82.02% |
| Fold 4 | Random Forest | `max_depth=None, max_features=sqrt, min_samples_leaf=4, min_samples_split=2, n_estimators=200` | 84.57% | 83.15% |
| Fold 5 | XGBoost | `colsample_bytree=1.0, learning_rate=0.05, max_depth=4, n_estimators=200, reg_lambda=1, subsample=1.0` | 83.03% | 82.58% |
| **Mean / OOF** | — | — | **83.73%** | **82.83% ± 0.60%** |

*(Experiment B overall OOF metrics across `n = 891`: Accuracy `82.83%`, Precision `80.98%`, Recall `72.22%`, F1 `76.35%`, Balanced Accuracy `80.83%`; `TN=491, FP=58, FN=95, TP=247`.)*

![Experiment A Per-Family Nested CV Comparison](reports/figures/20_nested_cv_accuracy_comparison.png)
![Random Forest Permutation vs Gini Feature Importance](reports/figures/24_tree_gini_vs_permutation_importance.png)

---

## Final Model & Prediction Consistency

Running the Experiment B selection procedure (`StratifiedKFold(3, shuffle=True, random_state=123)`) across all `891` labelled training rows selected **SVM (RBF)**:

- **Model & Hyperparameters:** `SVC(kernel="rbf", C=1.0, gamma=0.05, probability=True, random_state=42)` inside the `E7` pipeline (with `StandardScaler` on numerical features and `OneHotEncoder(handle_unknown="ignore")` on categoricals).
- **Full-training inner-CV score:** `83.39% ± 1.66%` (refitted afterward on all `891` rows).
- **Artifacts:** `artifacts/final_model.joblib` and `artifacts/final_model_metadata.json` (git-ignored and regenerated reproducibly via `python -m titanic.final_training`, avoiding committing environment-coupled binary pickles).

**Prediction-Rule Consistency Audit ([Milestone 5.1](reports/final_model_and_submission.md#3b-classification-rule-consistency-audit-milestone-51)):**
- Both inner CV and Experiment B outer evaluation score models using `estimator.predict()` (`SVC` decision boundary `decision_function(X) > 0`), whereas `SVC.predict_proba() >= 0.50` relies on 5-fold Platt scaling (`f(x) = -B / A = -0.0656` on the fitted model) and is not universally equivalent.
- The submission pipeline explicitly uses **`estimator.predict()`** to match CV evaluation. Quantitative checks confirmed `0` disagreements between `predict()` and `(predict_proba >= 0.50)` across 5-fold outer OOF (`0/891`), 3-fold inner OOF (`0/891`), full training (`0/891`), and test (`0/418`).

---

## Model Interpretability

To explain the selected **RBF SVM** (`E7` pipeline) without introducing post-hoc correlation artifacts, [Milestone 10 interpretability analysis](reports/model_interpretability.md) evaluates **raw-feature permutation importance** (`n_repeats=30`, `seed=42`) strictly inside the **SVM-specific 5-fold outer CV** on held-out validation partitions (`83.39% ± 1.06%`):

- **Primary driver — `Sex` (`+20.41 ± 1.83 pp`):** Rank `1` in all `5/5` folds; permuting `Sex` before feature engineering reduces held-out accuracy by ~20.4 percentage points.
- **Secondary signals — `SibSp` (`+3.73 ± 1.04 pp`), `Name` (`+3.64 ± 1.58 pp`), `Parch` (`+1.82 ± 1.30 pp`):** Positive in `5/5` folds via `FamilySize`/`IsAlone`/`FamilySizeGroup`, `TitleGroup`, and `ConditionalAgeImputer`.
- **Active vs. excluded zero-importance signals (`Age` `+0.55 ± 0.12 pp`, `Fare` `+0.50 ± 0.62 pp`, `Pclass` `+0.01 ± 0.20 pp`, `Embarked` `0.00 pp`, `Cabin`/`Ticket` excluded):** `Pclass` and `Embarked` *are* consumed by `E7`, where correlated features (`Fare`, `TitleGroup`, `Sex`) and wide SVM margins result in near-zero / zero binary boundary flips under single-column permutation; by contrast, **`Cabin` and `Ticket` are explicitly excluded from `E7`** (`ColumnTransformer` drops both), serving as exact `0.00 pp` controls.
- **SHAP omitted by design:** `TreeExplainer` does not apply to RBF SVM, `shap` is outside pinned `requirements.txt`, and model-agnostic perturbation across deterministically linked `E7` features (`Sex` ↔ `TitleGroup`, `SibSp`/`Parch` ↔ `FamilySize`) generates impossible passenger profiles; full rationale is documented in [`reports/model_interpretability.md`](reports/model_interpretability.md).

![RBF SVM Mean Raw-Feature Permutation Importance](reports/figures/26_svm_permutation_importance_mean.png)

---

## Generalization Analysis

[Milestone 10 generalization analysis](reports/generalization_analysis.md) examines why the external **Kaggle public leaderboard score (`77.511%` / `0.77511`)** differs from internal CV scores (`82.83%–83.39%`) without tuning or peeking at hidden test labels:

- **Distinct evaluation scopes:** Experiment B (`82.83% ± 0.60%`) estimates the per-fold family-selection procedure; Experiment A SVM (`83.39% ± 1.06%`) evaluates SVM outer CV (`82.02%–84.83%` across folds); final inner CV (`83.39% ± 1.66%`) selects `(C=1.0, gamma=0.05)` across all `891` rows; and **`77.511%` is the single-point public leaderboard score** on Kaggle's undisclosed public test subset, **not** an overall hidden test-set generalization guarantee.
- **Small-sample uncertainty (no causal claim on the gap):** For `891` training rows, SVM outer CV has `±1.06 pp` fold SD (nominal correlated-fold SE `±0.47 pp`) and a descriptive pooled OOF binomial SE of `±1.25 pp` (descriptive 95% Wilson CI `[80.80%, 85.69%]`, not a fully calibrated generalization confidence interval due to overlapping training folds). Because Kaggle's actual public/private split size `n_public` is undisclosed, test-side binomial CIs (such as illustrative `n = 418` or `n = 209` scenarios in the report) are illustrative only, and finite-sample variance cannot be separated from undisclosed subsetting or outcome differences without hidden test labels.
- **Subgroup error structure & observable input differences:** SVM OOF errors (`58 FP`, `90 FN`) concentrate asymmetrically in `male`/`Mr` False Negatives (`79 FN / 1 FP`) and `female`/`Miss`/`Mrs` False Positives (`57 FP / 5 FN`), while unlabelled `test.csv` (`n = 418`) exhibits modest predictor shifts (`Embarked=C` `+5.55 pp`, `TitleGroup=Mrs` `+3.08 pp`, `Embarked=S` `-7.69 pp`) whose impact on test accuracy cannot be separated from sampling noise without true test labels.

![CV Regimes vs Kaggle Public Leaderboard](reports/figures/29_cv_vs_kaggle_generalization_comparison.png)

---

## Repository Structure

```text
titanic/
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI (offline synthetic test suite)
├── artifacts/                  # Serialized model & metadata JSON (git-ignored, reproducible)
├── data/
│   ├── processed/              # Reserved for processed datasets (git-ignored)
│   └── raw/                    # Original Kaggle CSVs (git-ignored, read-only)
├── models/                     # Reserved model directory (git-ignored)
├── notebooks/
│   └── 01_data_exploration.ipynb
├── reports/
│   ├── README.md               # Reports & visualisations index
│   ├── eda_summary.md
│   ├── baseline_model_comparison.md
│   ├── feature_engineering_ablation.md
│   ├── model_selection_nested_cv.md
│   ├── final_model_and_submission.md
│   ├── model_interpretability.md
│   ├── generalization_analysis.md
│   └── figures/                # 30 publication-quality figures (01..30)
├── src/
│   └── titanic/
│       ├── __init__.py
│       ├── data.py
│       ├── features.py
│       ├── preprocessing.py
│       ├── evaluation.py
│       ├── baseline.py
│       ├── ablation.py
│       ├── model_selection.py
│       ├── final_training.py
│       ├── interpretability.py
│       └── generalization.py
├── submissions/                # Generated Kaggle submission.csv (git-ignored)
├── tests/
│   ├── test_bootstrap.py
│   ├── test_baseline_pipeline.py
│   ├── test_feature_engineering.py
│   ├── test_model_selection.py
│   ├── test_final_training.py
│   ├── test_interpretability.py
│   └── test_generalization.py
├── .gitignore
├── pytest.ini
├── README.md
└── requirements.txt
```

---

## Installation and Reproduction

Verified on **macOS** with **Python 3.11.18**:

1. **Clone the repository and install system prerequisites (macOS):**

```bash
git clone https://github.com/yash-mishraa/titanic-survival-prediction.git
cd titanic-survival-prediction
brew install python@3.11 libomp
```

2. **Create and activate the virtual environment, then install pinned dependencies:**

```bash
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3. **Run the offline CI-equivalent tests (works on a fresh clone without Kaggle CSVs):**

```bash
PYTHONPATH=src pytest -v -m "not dataset and not artifacts"
```

4. **Download and place the Kaggle Titanic datasets in `data/raw/` (for full local reproduction):**

Download `train.csv`, `test.csv`, and `gender_submission.csv` from the [Kaggle Titanic Data page](https://www.kaggle.com/competitions/titanic/data) and place them under `data/raw/`.

5. **Run the full local test suite (after placing raw CSVs and running workflows):**

```bash
pytest -v
```

6. **Execute the EDA notebook (optional):**

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
```

7. **Run the end-to-end Python workflows:**

```bash
PYTHONPATH=src python -m titanic.baseline
PYTHONPATH=src python -m titanic.ablation
PYTHONPATH=src python -m titanic.model_selection
PYTHONPATH=src python -m titanic.final_training
PYTHONPATH=src python -m titanic.interpretability
PYTHONPATH=src python -m titanic.generalization
```

---

## Kaggle Submission

`PYTHONPATH=src python -m titanic.final_training` writes `submissions/submission.csv` (git-ignored under `submissions/*.csv`, reproducible on demand) from `data/raw/test.csv` using the reloaded `artifacts/final_model.joblib` pipeline and `estimator.predict()`:

- **Schema:** `PassengerId,Survived` (no index column)
- **Rows:** `418` (`PassengerId` `892..1309`, exact order match with `test.csv`, zero missing values, integer `{0, 1}`)
- **Prediction split (unlabelled):** `162` predicted survived (`38.76%`), `256` predicted not survived

---

## Testing

Tests are separated via markers defined in [`pytest.ini`](pytest.ini) (`--strict-markers`) so a fresh repository clone can be verified without committing raw Kaggle CSVs or binary model artifacts:

- **Offline unit & reproducibility tests (`34` tests, no external files):** Use deterministic synthetic fixtures to verify feature transformations, `E0`/`E5`/`E7` pipeline construction, fold-local preprocessing, BLAS-free `LogisticRegression` consistency, nested CV outer-validation isolation, deterministic artifact reload, submission schema validation, `estimator.predict()` consistency, permutation importance structure/isolation, and generalization uncertainty/distribution checks.
- **Dataset-dependent integration tests (`@pytest.mark.dataset`, `6` tests):** Verify local workspace scaffolding, raw Kaggle CSV contracts, and exact baseline/ablation/nested-CV behavior on `data/raw/train.csv`.
- **Artifact integration test (`@pytest.mark.artifacts`, `@pytest.mark.dataset`, `1` test):** Reloads `artifacts/final_model.joblib` in a fresh Python subprocess and verifies exact agreement with `submissions/submission.csv` on `data/raw/test.csv`.

**Local & CI commands:**

```bash
# Offline CI-equivalent suite (matches .github/workflows/ci.yml; no Kaggle CSVs required)
PYTHONPATH=src pytest -v -m "not dataset and not artifacts"

# Full local suite (requires data/raw/*.csv; run after python -m titanic.final_training for artifact check)
pytest -v
```

**GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Runs on `push` and `pull_request` targeting `main` (plus `workflow_dispatch`) on `ubuntu-latest` with Python `3.11`, installs pinned packages from `requirements.txt`, sets `PYTHONPATH=src`, and runs the offline test suite (`-m "not dataset and not artifacts"`) with `contents: read` permissions and zero Kaggle credentials.

Test modules:

- **Bootstrap & dataset contracts (`tests/test_bootstrap.py`):** Tracked repository layout (offline) plus local workspace directories and raw Kaggle CSV schema/ID alignment (`dataset`).
- **Baseline & numerical audit (`tests/test_baseline_pipeline.py`):** Feature exclusion, missing-value & unseen-category handling, OOF uniqueness, reproducibility, fold-isolation leakage checks, and BLAS-free `LogisticRegression` numerical verification (`1e-12` tolerance) on both synthetic and Kaggle data.
- **Feature engineering (`tests/test_feature_engineering.py`):** `TitleExtractor`, `FamilyFeatureExtractor`, `CabinFeatureExtractor`, `FareFeatureExtractor`, `TicketPrefixExtractor`, fold-isolated `TicketGroupSizeTransformer`, 4-tier `ConditionalAgeImputer`, `clone` compatibility, and exact `E0` baseline reproduction on both synthetic and Kaggle data.
- **Nested CV (`tests/test_model_selection.py`):** `FarePerPersonExtractor`, nested OOF coverage/reproducibility (synthetic and Kaggle), outer-validation isolation from inner search, inner-only candidate selection, and instrumented Experiment B per-fold model-family selection tests.
- **Final training & submission (`tests/test_final_training.py`):** End-to-end inner-CV selection (including `SVM (RBF)`), metadata completeness, `joblib` reload determinism, strict `estimator.predict()` usage over `predict_proba >= 0.50`, controlled Platt-scaling disagreement detection, submission schema validation, and local production artifact verification (`artifacts`, `dataset`).
- **Interpretability & generalization (`tests/test_interpretability.py`, `tests/test_generalization.py`):** Raw-column permutation importance structure/determinism, strict held-out validation isolation (`load_test_data` guarded), missing/invalid column error handling, Wilson confidence intervals, observable predictor shift checks without test labels, and synthetic figure/report generation.

---

## Limitations and Future Work

- **Small sample size (`n = 891`):** Sub-percentage differences across top models (`82.83%–83.39%`) fall within CV sampling uncertainty.
- **Missing information & withheld test labels:** `Cabin` (`77.10%`) and `Age` (`19.87%`) missingness limit fine-grained inference, and actual Kaggle leaderboard performance cannot be measured locally without submitting `submissions/submission.csv` to Kaggle.
- **Apple Silicon BLAS warnings:** `numpy==2.0.2` linked against Apple `Accelerate` emits spurious `RuntimeWarning`s (`divide by zero`, `overflow`, `invalid value encountered in matmul`) during `LogisticRegression` matrix multiplications; numerical accuracy was verified to `~1e-15` in [Milestone 2.1](reports/baseline_model_comparison.md#12-numerical-stability--runtimewarning-investigation-milestone-21), and warnings are intentionally not suppressed.
- **Potential future work (not yet implemented):** Testing a `numpy`/OpenBLAS runtime update to resolve the Apple Silicon `matmul` warnings, evaluating calibrated stacking or soft-voting ensembles strictly inside nested CV, and testing domain-aware `FarePerPerson` / `HasCabin` combinations inside nested model selection.
