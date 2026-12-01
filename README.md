# Smoking Status Prediction from Bio-Signals (Kaggle Competition)

A machine learning solution for the **Quitting Smoking BGU 2026** Kaggle competition, predicting individual smoking status from physiological bio-signal measurements. Submissions are evaluated using the **Area Under the ROC Curve (ROC-AUC)**. The final model reaches **0.87132 cross-validated AUC** and a **0.87515 Public Leaderboard AUC**.

## Overview
Identifying smoking status from objective bio-signals helps clinicians tailor evidence-based cessation interventions. The dataset is tabular: **159,256 labeled training rows** with 22 physiological and health indicators (age, height, weight, waist, eyesight, hearing, blood pressure, fasting blood sugar, cholesterol, triglyceride, HDL, LDL, hemoglobin, urine protein, serum creatinine, AST, ALT, Gtp, dental caries) and a binary `smoking` target, plus an unlabeled test set scored on a 33% public / 67% private leaderboard split.

## Methodology & Modeling Pipeline

### 1. Exploratory Data Analysis
For every feature, the notebook plots class-conditional histograms with KDE and box plots split by `smoking`. This exposes strongly right-skewed liver and lipid markers (`Gtp`, `triglyceride`, `ALT`, `AST`) and shows which features differ most between smokers and non-smokers. The plots are saved in [figures/eda/](figures/eda/).

### 2. Baseline Model
An **XGBoost** classifier (1,000 trees, learning rate 0.05, max depth 6, early stopping on AUC) trained on the raw features with an 80/20 hold-out split. It reaches **0.8659 validation AUC** (0.7827 accuracy).

### 3. Feature Engineering
* **BMI**: `weight(kg) / (height(cm) / 100)^2`
* **Waist-to-Height Ratio**: `waist(cm) / height(cm)`
* **Log transform** (`log1p`) of the skewed lab values `Gtp`, `triglyceride`, `ALT`, `AST`

### 4. Hyperparameter Tuning
**Optuna** (TPE Bayesian search, 20 trials) tunes `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `reg_alpha` and `reg_lambda` to maximize hold-out ROC-AUC. Best parameters found:

| learning_rate | max_depth | subsample | colsample_bytree | reg_alpha | reg_lambda |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0742 | 5 | 0.919 | 0.721 | 6.17 | 9.97 |

### 5. Seed-Averaged Cross-Validation Ensemble
The tuned model is retrained with **5 random seeds × 5-fold Stratified K-Fold** (25 models, up to 1,500 trees each with early stopping). Test predictions are averaged across all 25 models. This reduces variance and makes the model more stable on the 67% private test set.

| Seed | 42 | 2026 | 123 | 777 | 8888 | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Mean CV AUC | 0.87138 | 0.87121 | 0.87123 | 0.87167 | 0.87109 | **0.87132** |

## Results Summary

| Approach / Model | Key Configuration | Validation AUC | Public LB AUC |
| :--- | :--- | :---: | :---: |
| XGBoost baseline | Raw features, default-style params, 80/20 hold-out | 0.8659 | – |
| XGBoost + feature engineering | Optuna-tuned (20 trials), 80/20 hold-out | 0.8676 | – |
| **Seed-averaged XGBoost ensemble** | **Optuna params, 5 seeds × 5-fold Stratified K-Fold** | **0.87132 (CV)** | **0.87515** |

## Repository Structure
```text
├── notebooks/
│   └── smoking_status_xgboost_optuna.ipynb   # EDA, baseline, feature engineering, Optuna tuning, seed-averaged CV
├── src/
│   ├── features.py                           # Data loading and feature engineering
│   └── train_ensemble.py                     # Optuna tuning + 5-seed × 5-fold training, writes submission.csv
├── figures/
│   └── eda/
│       ├── distributions/                    # Per-feature histograms + KDE split by smoking status
│       └── boxplots/                         # Per-feature box plots split by smoking status
├── requirements.txt                          # Python dependencies
└── README.md
```

## Setup & Usage
1. Clone the repository:
   ```bash
   git clone https://github.com/OhadShapurkar/smoking-status-prediction-kaggle.git
   cd smoking-status-prediction-kaggle
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download `train.csv` and `test.csv` from the Kaggle competition page into a `data/` folder.
4. Run the training and inference pipeline:
   ```bash
   python src/train_ensemble.py --data-dir data --n-trials 20 --output submission.csv
   ```
   You can also run the notebook in [notebooks/](notebooks/) directly on Kaggle, where it reads from `/kaggle/input/quitting-smoking-bgu-2026/`.
