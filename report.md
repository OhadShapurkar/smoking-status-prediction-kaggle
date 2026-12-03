# Notebook Report: Smoking Status Prediction with XGBoost + Optuna

**Notebook:** `notebooks/smoking_status_xgboost_optuna.ipynb`
**Environment (from notebook metadata):** Kaggle kernel, Python 3.12.12, CPU only (no GPU), internet disabled
**Competition data:** `/kaggle/input/quitting-smoking-bgu-2026/` (`train.csv`, `test.csv`, `sample_submission.csv`)
**Run date (from Optuna logs):** 2026-01-17

---

## 1. Executive Summary

The notebook builds a binary classifier that predicts whether a person smokes (`smoking` = 1) from 22 physiological and lab measurements. ROC-AUC is the target metric. The work goes through four stages:

1. Exploratory plots of every feature, split by smoking status.
2. A baseline XGBoost model on raw features.
3. Feature engineering plus Optuna hyperparameter tuning.
4. A final ensemble of 25 XGBoost models (5 random seeds × 5-fold stratified CV), whose averaged test predictions are written to `submission.csv`.

**Main takeaways**

| Stage | Evaluation | ROC-AUC |
|---|---|---|
| Baseline XGBoost (raw features) | 80/20 hold-out | **0.8659** (accuracy 0.7827) |
| Best Optuna trial (engineered features) | Same 80/20 hold-out | **0.8683** |
| Refit with best params (cell 6) | Same 80/20 hold-out, last logged iteration | **0.86764** |
| Seed-averaged 5×5 CV ensemble | Mean of 25 out-of-fold AUCs | **0.87132** |

- Each modelling stage scored a bit higher than the one before, but the total gain is small: about +0.005 AUC from baseline to final CV. Part of that gap comes from changing the evaluation protocol, not only from better modelling (see §4).
- Results barely move across seeds. Mean CV AUC per seed falls between 0.87109 and 0.87167, a spread of 0.00058.
- The strongest separators in the EDA are hemoglobin, height, weight, Gtp, triglyceride, HDL and age. Smokers in this data tend to be taller and heavier, with higher hemoglobin, Gtp and triglycerides, lower HDL, and a slightly lower age.

---

## 2. Data & Methodology

### 2.1 Data

- **Training set:** 159,256 rows × 23 columns after the `id` column is dropped (22 features + `smoking` target), as shown in the cell 2 output.
- **Test set:** loaded from `test.csv`. The notebook never prints its size.
- **Features:** `age`, `height(cm)`, `weight(kg)`, `waist(cm)`, `eyesight(left/right)`, `hearing(left/right)`, `systolic`, `relaxation`, `fasting blood sugar`, `Cholesterol`, `triglyceride`, `HDL`, `LDL`, `hemoglobin`, `Urine protein`, `serum creatinine`, `AST`, `ALT`, `Gtp`, `dental caries`.
- **Class balance:** never computed in the notebook. Reading roughly from the `dental caries` histogram counts, there are about 89k non-smokers and 70k smokers (≈56% / 44%). That is a moderate imbalance, not a severe one.
- The notebook does not check for missing values, duplicates or data types.

### 2.2 Preprocessing & Feature Engineering (cell 6)

The baseline uses no preprocessing. The `engineer_features()` function adds:

| Transformation | Definition |
|---|---|
| `BMI` (new) | `weight(kg) / (height(cm)/100)²` |
| `Waist_Height_Ratio` (new) | `waist(cm) / height(cm)` |
| `log1p` transform (in place) | `Gtp`, `triglyceride`, `ALT`, `AST` |

There is no scaling, encoding or outlier handling. Tree models do not need scaling.

### 2.3 Models & Procedures

**Baseline (cell 5)**
- `XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=6, early_stopping_rounds=50, eval_metric='auc', random_state=42)`
- 80/20 `train_test_split` (random_state=42, not stratified). The 20% hold-out is used for early stopping and also for reporting the score.

**Hyperparameter tuning (cell 6)**
- Optuna with the default sampler (TPE) and no sampler seed. It runs 20 trials and maximizes hold-out AUC on the same 80/20 split.
- Search space: `learning_rate` ∈ [0.01, 0.1], `max_depth` ∈ [3, 9], `subsample` ∈ [0.6, 1.0], `colsample_bytree` ∈ [0.6, 1.0], `reg_alpha` ∈ [0, 10], `reg_lambda` ∈ [0, 10]. Each trial uses 1000 trees with early stopping at 50 rounds.
- The best params are then refit with `n_estimators=1500` and early stopping.

**Final ensemble (cell 7)**
- Seeds `[42, 2026, 123, 777, 8888]`. Each seed gets its own `StratifiedKFold(n_splits=5, shuffle=True)`, giving 25 models in total.
- Every model uses the tuned params (1500 trees, early stopping on its own validation fold).
- Test predictions are the probabilities averaged over all 25 models. These go into `submission.csv` as `id, smoking`.

---

## 3. Key Findings & Results

### 3.1 Baseline training curve (validation AUC)

| Iteration | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 999 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AUC | 0.82908 | 0.85795 | 0.86189 | 0.86330 | 0.86397 | 0.86450 | 0.86503 | 0.86533 | 0.86564 | 0.86580 | 0.86586 |

- Final result: **Validation AUC 0.8659, Accuracy 0.7827**.
- Early stopping never triggered, so the model used all 1000 trees. AUC was still rising slowly at that point (+0.00006 over the last 100 rounds).

### 3.2 Optuna trials (all 20)

| Trial | AUC | lr | depth | subsample | colsample | α | λ |
|---|---|---|---|---|---|---|---|
| 0 | 0.86734 | 0.034 | 7 | 0.87 | 0.93 | 7.40 | 4.04 |
| 1 | 0.86492 | 0.060 | 3 | 0.81 | 0.78 | 8.64 | 7.34 |
| 2 | 0.86649 | 0.049 | 8 | 0.83 | 0.94 | 9.13 | 6.30 |
| 3 | 0.86645 | 0.054 | 7 | 0.67 | 0.87 | 5.21 | 6.99 |
| 4 | 0.86619 | 0.030 | 5 | 0.82 | 0.65 | 8.65 | 0.30 |
| 5 | 0.86715 | 0.045 | 7 | 0.84 | 0.95 | 9.94 | 5.95 |
| 6 | 0.86603 | 0.048 | 4 | 0.67 | 0.79 | 9.13 | 5.19 |
| 7 | 0.86677 | 0.085 | 6 | 0.76 | 0.84 | 3.22 | 6.29 |
| 8 | 0.86233 | 0.033 | 3 | 0.78 | 0.69 | 7.35 | 2.20 |
| 9 | 0.86718 | 0.046 | 5 | 0.63 | 0.71 | 6.62 | 8.16 |
| 10 | 0.86509 | 0.018 | 9 | 0.98 | 1.00 | 0.57 | 2.85 |
| **11** | **0.86832** | **0.074** | **5** | **0.92** | **0.72** | **6.17** | **9.97** |
| 12 | 0.86790 | 0.078 | 6 | 0.94 | 0.73 | 3.89 | 3.46 |
| 13 | 0.86800 | 0.082 | 5 | 0.97 | 0.60 | 3.36 | 9.97 |
| 14 | 0.86821 | 0.099 | 5 | 0.91 | 0.60 | 1.72 | 9.91 |
| 15 | 0.86716 | 0.100 | 4 | 0.90 | 0.60 | 0.45 | 9.74 |
| 16 | 0.86790 | 0.097 | 4 | 0.91 | 0.67 | 1.63 | 8.29 |
| 17 | 0.86792 | 0.068 | 5 | 1.00 | 0.77 | 5.15 | 8.75 |
| 18 | 0.86792 | 0.090 | 6 | 0.89 | 0.64 | 6.13 | 9.07 |
| 19 | 0.86738 | 0.072 | 4 | 0.73 | 0.74 | 2.19 | 7.65 |

**Best parameters (trial 11):** `learning_rate=0.0742, max_depth=5, subsample=0.919, colsample_bytree=0.721, reg_alpha=6.17, reg_lambda=9.97`, hold-out AUC **0.86832**.

Refitting the best params with up to 1500 trees gave the following validation AUC log:

| Iteration | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 785 (last) |
|---|---|---|---|---|---|---|---|---|---|
| AUC | 0.80383 | 0.85916 | 0.86253 | 0.86445 | 0.86566 | 0.86641 | 0.86707 | 0.86746 | 0.86764 |

Training stopped at iteration 785, which means early stopping triggered (best iteration ≈ 735).

### 3.3 Seed-averaged CV ensemble

| Seed | 42 | 2026 | 123 | 777 | 8888 | **Overall (25 models)** |
|---|---|---|---|---|---|---|
| Mean 5-fold AUC | 0.87138 | 0.87121 | 0.87123 | 0.87167 | 0.87109 | **0.87132** |

The notebook does not print per-fold AUCs, their standard deviation, or an AUC for the out-of-fold predictions pooled together.

---

## 4. Interpretation & Analysis

### 4.1 EDA charts (cells 3–4, also saved in `figures/eda/`)

The class-conditional histograms and box plots show these patterns:

- **Hemoglobin** has the clearest separation. Non-smokers peak around 13–14 and smokers around 15.5–16. The non-smoker distribution has two peaks, which suggests a mix of subgroups. A plausible explanation is sex, since hemoglobin and height both differ by sex, but the dataset has no sex column and the notebook does not check this.
- **Height and weight:** smokers are taller (median ≈170 cm vs ≈160 cm) and heavier (median ≈70 kg vs ≈60 kg). Height comes in 5 cm steps.
- **Gtp:** heavily right-skewed, with a long tail reaching about 1000. Smokers have a wider distribution and sit higher. This skew is the reason for the `log1p` transform.
- **Triglyceride:** higher in smokers (median ≈145 vs ≈95), with many high outliers in both groups.
- **HDL:** lower in smokers (median ≈49 vs ≈57).
- **Age:** smokers are slightly younger (median ≈40 vs ≈45). Age values come in 5-year steps.
- **Dental caries** (binary): the share with caries is visibly higher among smokers.
- **LDL and serum creatinine** have extreme outliers (LDL up to about 1,850; creatinine up to about 10) that are probably data-entry or synthetic-generation artifacts. The notebook does not handle them. Tree models are fairly robust to such outliers.

Many of these signals (height, weight, hemoglobin, creatinine) also differ by sex. Some of the predictive power may therefore come from the model indirectly picking up sex.

### 4.2 Modelling results

- **Tuning gain is small.** On the same hold-out, the best trial beats the baseline by about +0.0024 AUC (0.8683 vs 0.8659). All 20 trials fall in a narrow band, 0.8623–0.8683. The model seems close to what these features allow, and the hyperparameters matter only slightly.
- **Pattern in the tuning results.** Trials 11–18 settle on a learning rate of 0.07–0.10, depth 4–6, high `subsample` (≈0.9–1.0) and strong L2 regularization (`reg_lambda` ≈ 8–10). Several of the best values sit at or near the top of their ranges (`learning_rate` near 0.1, `reg_lambda` near 10, `subsample` near 1.0). The ranges may therefore be cutting off the optimum. Shallow trees (depth 3) did worst.
- **Effect of feature engineering is not isolated.** Feature engineering and tuning were introduced together, so their separate contributions are unknown. Also, `log1p` is a monotonic transform, so it should not change which splits a tree model can make. Any gain more likely comes from BMI/WHR or from the tuning.
- **The cell 6 refit underperforms its own trial** (0.86764 vs 0.86832). `study.best_params` holds only the six tuned values. The refit therefore lost `random_state=42` and `n_jobs=-1` from the trial setup, and `n_estimators` was changed to 1500. The gap is most likely seed-related variance. The refit's `final_preds` is never used, because cell 7 builds the submission.
- **The CV result (0.87132) is not directly comparable to the hold-out numbers.** It averages 25 different validation folds, while the earlier numbers come from one fixed split. The ~0.003 jump from hold-out to CV probably reflects split-to-split variation as much as any real improvement. The averaged ensemble itself is never scored, since only the individual models' fold AUCs are reported.
- **Seed stability is high** (0.87109–0.87167), so test predictions averaged over 25 models should be stable.

### 4.3 Possible optimistic bias in reported scores

- In cell 6, the same 20% hold-out is used for early stopping and for choosing among 20 trials. The 0.8683 best-trial score is therefore optimistically biased.
- In cell 7, each fold's validation data also decides early stopping, which inflates each fold AUC slightly.
- The tuned hyperparameters were picked using a split that overlaps the CV data.

All of these biases are probably small at this data size (~32k validation rows per fold), but no score in the notebook comes from a truly untouched dataset.

---

## 5. Conclusions & Next Steps

### Conclusions

- A tuned XGBoost model predicts smoking status from these bio-signals with **≈0.871 cross-validated ROC-AUC**. The tuning and ensembling steps add only about 0.005 AUC over a reasonable baseline (0.866).
- The most informative features are body size (height, weight), hemoglobin and liver/lipid markers (Gtp, triglyceride, HDL).
- The final pipeline is stable across seeds and produces a submission file. The project README reports a Public Leaderboard AUC of 0.87515, but that number does not appear anywhere in the notebook, so this report cannot verify it.

### Limitations

1. No data quality checks (missing values, duplicates, the extreme LDL/creatinine values).
2. Feature engineering was not tested on its own (no ablation).
3. The scores carry the optimistic biases described in §4.3, and the averaged ensemble is never scored directly.
4. Results are not fully reproducible because the Optuna sampler has no seed.
5. Only 20 Optuna trials were run, and several best values sit at the edge of the search ranges.
6. Only AUC and accuracy are reported (accuracy for the baseline only). There is no confusion matrix, calibration check or feature-importance analysis.
7. The notebook has leftovers: Kaggle boilerplate in cell 0, repeated imports, and the unused `final_preds` from cells 5 and 6.

### Recommendations

1. **Add a feature-importance or SHAP analysis** to confirm which features drive predictions.
2. **Run an ablation**: raw features vs +BMI/WHR vs +log transforms, all under the same CV, to see whether the engineered features help.
3. **Tune inside CV** (e.g., 5-fold AUC as the Optuna objective) with a fixed `TPESampler(seed=...)`. Widen the ranges for `learning_rate`, `reg_lambda` and `subsample`, and run more trials.
4. **Compute the AUC of the pooled out-of-fold predictions** so the ensemble is evaluated directly. Report the fold-level standard deviation too.
5. **Look into the bimodal hemoglobin distribution and other proxies for sex**, for example interaction features such as hemoglobin relative to height.
6. **Try model diversity**, such as LightGBM, CatBoost or logistic regression, and blend them. With hyperparameter gains this small, combining different models is a more promising lever.
7. **Add basic data validation** (nulls, duplicates, clipping of implausible lab values) and check how the train and test distributions compare.
