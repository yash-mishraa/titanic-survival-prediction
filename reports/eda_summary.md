# Titanic Exploratory Data Analysis Summary (Milestone 1)

## 1. Executive Summary

Exploratory analysis of the Kaggle Titanic dataset (`n = 891` training passengers, `n = 418` test passengers) confirms a clean tabular structure with strong demographic, socioeconomic, and group-travel signals alongside systematic missingness in `Cabin` and `Age`.

Key takeaways:
- **Strongest survival drivers:** `Sex` (`74.20%` female vs. `18.89%` male survival) and `Pclass` (`62.96%` 1st class vs. `47.28%` 2nd vs. `24.24%` 3rd) dominate survival, with a pronounced interaction (`96.81%` and `92.11%` survival for 1st- and 2nd-class females vs. `50.00%` for 3rd-class females).
- **Important non-linear and hidden signals:** `Age` interacts with `Sex` (boys captured by `Master` survived at `57.50%` vs. `15.67%` for `Mr`), `FamilySize` peaks at 2–4 (`55.28%`–`72.41%`) before collapsing at 5+ (`0%`–`33.33%`), and `Cabin` availability (`66.67%` vs. `29.99%`) acts as a strong socioeconomic proxy.
- **Training baseline:** A simple gender rule (`Sex == "female"`) achieves `78.68%` accuracy (`701 / 891` correct) on the training set (training performance only).
- **Train vs. test stability:** Input feature distributions align closely between `train.csv` and `test.csv` (all KS-test `p >= 0.70`), supporting standard stratified cross-validation.

---

## 2. Dataset Overview

| Artifact | Shape | Role | Notes |
| --- | --- | --- | --- |
| `data/raw/train.csv` | `(891, 12)` | Labelled training set | Includes `Survived` (`549` = `0` [61.62%], `342` = `1` [38.38%]) |
| `data/raw/test.csv` | `(418, 11)` | Unlabelled evaluation set | Identical feature schema minus `Survived` |
| `data/raw/gender_submission.csv` | `(418, 2)` | Sample submission template | `PassengerId` matches `test.csv` order exactly (`892..1309`) |

- **Integrity checks:** Zero duplicate rows in either dataset (with or without `PassengerId`), unique `PassengerId` values (`1..891` in train, `892..1309` in test), and zero overlap between train and test IDs.

---

## 3. Missing-Value Findings

| Column | Train Missing | Train Missing (%) | Test Missing | Test Missing (%) | Pattern / Context |
| --- | ---: | ---: | ---: | ---: | --- |
| `Cabin` | 687 | 77.10% | 327 | 78.23% | Missingness increases sharply by class: 18.52% (Class 1), 91.30% (Class 2), 97.56% (Class 3) |
| `Age` | 177 | 19.87% | 86 | 20.57% | Highest missingness in Class 3 (27.70%) vs. Class 1 (13.89%) and Class 2 (5.98%) |
| `Embarked` | 2 | 0.22% | 0 | 0.00% | Both rows are Class 1 females sharing Ticket `113572`, Fare `80.0`, Cabin `B28` |
| `Fare` | 0 | 0.00% | 1 | 0.24% | PassengerId `1044` (Class 3, male, age `60.5`, Embarked `S`, solo) |

Missingness in `Cabin` and `Age` is **not Missing Completely at Random (MCAR)** — it correlates strongly with `Pclass`. Passengers with missing `Age` survived at `29.38%` (below the `38.38%` overall mean), and passengers without `Cabin` survived at `29.99%` vs. `66.67%` for those with a cabin record.

---

## 4. Survival Patterns

- **Sex:** Female `74.20%` (`233 / 314`) vs. Male `18.89%` (`109 / 577`).
- **Pclass:** Class 1 `62.96%` (`136 / 216`), Class 2 `47.28%` (`87 / 184`), Class 3 `24.24%` (`119 / 491`).
- **Sex x Pclass interaction:**
  - Female: Class 1 `96.81%`, Class 2 `92.11%`, Class 3 `50.00%`
  - Male: Class 1 `36.89%`, Class 2 `15.74%`, Class 3 `13.54%`
- **Age groups (train):** Child (0–12) `57.97%` (`40/69`), Teen (12–18) `42.86%` (`30/70`), Young Adult (18–35) `38.27%` (`137/358`), Adult (35–60) `40.00%` (`78/195`), Senior (60+) `22.73%` (`5/22`), Missing `29.38%` (`52/177`).
- **Fare quartiles:** Monotonic rise from Q1 `19.73%` -> Q2 `30.36%` -> Q3 `45.50%` -> Q4 `58.11%`.
- **Embarked:** `C` `55.36%` (`93/168`), `Q` `38.96%` (`30/77`), `S` `33.70%` (`217/644`). Much of Cherbourg's advantage is confounded by class composition (`50.60%` of `C` passengers were in 1st class vs. `19.72%` at `S` and `2.60%` at `Q`), though `C` also outperforms `S` within Classes 1 and 3.
- **Family & Ticket size:** Solo passengers (`FamilySize=1`) survived at `30.35%`; small families (`2–4`) at `55.28%`–`72.41%`; large families (`5+`) dropped to `0%`–`33.33%`. Shared tickets (`TicketGroupSize=2–3`) survived at `57.45%`–`69.84%` vs. `29.80%` for single-passenger tickets.

---

## 5. Important Visual Findings

All figures are saved in `reports/figures/`:
1. `01_missing_values_comparison.png` — Confirms nearly identical train/test missingness and reveals strong `Pclass` dependence in `Age` and `Cabin`.
2. `02_univariate_categorical.png` — Shows target balance (`61.6%` / `38.4%`) and dominance of males (`64.8%`), 3rd class (`55.1%`), and Southampton (`72.3%`).
3. `03_univariate_numerical.png` — Highlights severe right-skewness in `Fare` (`skew = 4.79`, median `14.45`, max `512.33`) and zero-inflated `SibSp`/`Parch`.
4. `04_survival_by_key_categories.png` — Contrasts survival gaps across `Sex`, `Pclass`, `Embarked`, and `HasCabin`.
5. `05_survival_by_age_fare_family.png` — Highlights elevated child survival, monotonic fare-quartile progression, and steep drop-off for high `SibSp`/`Parch`.
6. `06_multivariate_sex_pclass_embarked.png` — Reveals the sharp survival drop for 3rd-class females (`50.0%`) and the 1st-class confounding behind Cherbourg's high survival rate.
7. `07_multivariate_age_fare_survival.png` — Shows the young-boy survival tail in males and higher `log1p(Fare)` among survivors within class.
8. `08_exploratory_features_family_title_deck.png` — Demonstrates clear signal separation in `FamilySize`, `IsAlone`, `TitleGroup` (`Master` vs. `Mr`), and `CabinDeck`.
9. `09_exploratory_tickets_and_fare_skew.png` — Captures the ticket-group non-linearity and skewness reduction from `log1p(Fare)` (`4.79 -> 0.39`).
10. `10_correlation_heatmap.png` — Summarizes linear dependencies and multicollinearity among `Pclass`, `LogFare` (`r = -0.66`), and `HasCabin` (`r = -0.73`).
11. `11_train_test_distribution_comparison.png` — Confirms strong train/test covariate alignment across `Pclass`, `Sex`, `Age`, and `log1p(Fare)`.
12. `12_gender_baseline_confusion_matrix.png` — Visualizes the training-set error breakdown of the naive gender rule (`TN=468, FP=81, FN=109, TP=233`).

---

## 6. Potential Feature Engineering Opportunities

*(Exploratory candidates to validate via CV in future milestones; not yet implemented)*
- **`TitleGroup` from `Name`:** Captures gender, age group (`Master` median age `3.5` vs. `Mr` `30.0`), and social honorifics; rare titles (`Dona` in test, `Lady`, `Sir`, `Dr`, `Rev`, etc.) should be grouped into `'Rare'`.
- **`FamilySize`, `IsAlone`, and `FamilySizeGroup`:** Captures the non-monotonic solo / small (`2–4`) / large (`5+`) survival curve that linear `FamilySize` correlation (`r = 0.017`) misses.
- **`HasCabin` and `CabinDeck`:** Retaining cabin presence and deck letter (with `'Unknown'` for missing and grouping sparse decks like `T`/`G`) preserves socioeconomic information.
- **`TicketGroupSize` and `FarePerPerson`:** `Fare` appears to represent total ticket cost for shared tickets; dividing by ticket group size or family size may separate wealthy solo travelers from large families. *(Must be computed carefully to prevent leakage across CV folds.)*
- **`LogFare` (`np.log1p(Fare)`):** Reduces `Fare` skewness from `4.79` to `0.39`.
- **Missingness indicators (`Age_is_missing`):** May add modest signal given lower survival when `Age` is unobserved.

---

## 7. Data Quality Observations

- **Zero-fare passengers:** `15` training passengers have `Fare == 0.0` (e.g., crew/complimentary/special tickets); verify whether treating `0` as literal or missing improves CV.
- **Unseen test title:** `test.csv` contains 1 rare title not present in `train.csv` (`'Dona'`); any title encoder must include a fallback `'Rare'` / unknown bucket.
- **Unusual `Cabin` deck `'T'`:** Appears only once in `train.csv` and nowhere in `test.csv`.
- **Shared tickets across non-relatives:** Some passengers share identical `Ticket` strings despite `SibSp=0` and `Parch=0` (e.g., companions or domestic staff such as PassengerIds `62` and `830` sharing Ticket `113572`).

---

## 8. Recommended Preprocessing Decisions

All stateful preprocessing transformers must be fit **strictly inside training folds** via scikit-learn `Pipeline` / `ColumnTransformer` to prevent data leakage:
1. **`Age` imputation:** Group-wise median imputation by `TitleGroup` (or `Pclass` x `Sex`) fit on training folds, optionally paired with an `Age_is_missing` binary indicator.
2. **`Fare` imputation & transform:** Impute missing test `Fare` using training-fold `Pclass=3` median (fallback global median), and test `np.log1p(Fare)` for linear/margin models.
3. **`Embarked` imputation:** Training-fold mode (`'S'`) or class-conditional mode.
4. **`Cabin` handling:** Extract `HasCabin` and `CabinDeck` with `'Unknown'` for missing and rare-category consolidation.
5. **Encoding:** One-hot encode low-cardinality nominal features (`Sex`, `Embarked`, `TitleGroup`, `CabinDeck`) with `handle_unknown="ignore"`.

---

## 9. Potential Risks and Limitations

- **Small sample size (`n = 891`):** High risk of overfitting rare categories (e.g., specific ticket prefixes, deck `'T'`, large families) or tuning too aggressively to local CV fluctuations.
- **Multicollinearity:** `Pclass`, `Fare`/`LogFare`, and `HasCabin` are strongly correlated (`|r| = 0.55–0.73`), which can inflate coefficient variance in unregularized linear models.
- **Confounding:** Observed associations (such as `Embarked` or `HasCabin` with `Survived`) partially reflect `Pclass` and `Sex` rather than direct causal effects.
- **Leakage hazard in group features:** Computing `TicketGroupSize` or target encoding across train+test or full train before splitting would leak distribution/target information into validation folds.

---

## 10. Questions to Investigate During Modelling

1. **Cross-validation baseline vs. gender heuristic:** What 5-fold / 10-fold stratified CV accuracy do Logistic Regression, Random Forest, Gradient Boosting, and XGBoost achieve on raw cleaned features vs. the `78.68%` training-set gender rule?
2. **Value of `Title` & `FamilySizeGroup`:** How much out-of-fold CV accuracy gain comes from `Title` + `FamilySize` interactions beyond `Sex` + `Pclass`?
3. **3rd-class females & 1st-class males:** Where do baseline models fail most (`FP` in 3rd-class females: `72` survived / `72` died; `FN` in 1st-class males and boys), and do `Age`, `FarePerPerson`, and `Embarked` resolve those borderline segments?
4. **`Fare` vs. `FarePerPerson`:** Does normalizing `Fare` by `TicketGroupSize` (computed strictly without target leakage) outperform raw/log `Fare`?
5. **Regularization & model complexity:** Given `n = 891`, do simpler regularized models (Logistic Regression / shallow trees / constrained XGBoost) generalize better on CV than deep trees?
