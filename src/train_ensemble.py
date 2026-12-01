"""Train the final model: Optuna-tuned XGBoost, averaged over 5 seeds x 5-fold Stratified K-Fold.

Usage:
    python src/train_ensemble.py --data-dir data --n-trials 20 --output submission.csv
"""
import argparse

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from features import ID_COL, build_matrices, load_data

SEEDS = [42, 2026, 123, 777, 8888]
N_SPLITS = 5


def tune_hyperparameters(X: pd.DataFrame, y: pd.Series, n_trials: int) -> dict:
    """Bayesian (TPE) search over XGBoost hyperparameters on an 80/20 hold-out split."""
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": 1000,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 10),
            "eval_metric": "auc",
            "n_jobs": -1,
            "random_state": 42,
            "early_stopping_rounds": 50,
            "tree_method": "auto",
        }
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        return roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    print(f"Best hold-out AUC: {study.best_value:.5f}")
    print(f"Best params: {study.best_params}")

    best_params = dict(study.best_params)
    best_params.update(n_estimators=1500, eval_metric="auc", early_stopping_rounds=50, n_jobs=-1)
    return best_params


def seed_averaged_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, params: dict) -> np.ndarray:
    """Train 5 seeds x 5 folds and return test predictions averaged over all 25 models."""
    final_test_preds = np.zeros(len(X_test))
    all_scores = []

    for i, seed in enumerate(SEEDS, start=1):
        seed_params = {**params, "random_state": seed}
        kfold = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        seed_test_preds = np.zeros(len(X_test))
        seed_scores = []

        for train_idx, val_idx in kfold.split(X, y):
            X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
            X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

            model = xgb.XGBClassifier(**seed_params)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

            seed_scores.append(roc_auc_score(y_va, model.predict_proba(X_va)[:, 1]))
            seed_test_preds += model.predict_proba(X_test)[:, 1] / N_SPLITS

        all_scores.extend(seed_scores)
        final_test_preds += seed_test_preds / len(SEEDS)
        print(f"Seed {seed} ({i}/{len(SEEDS)}) mean AUC: {np.mean(seed_scores):.5f}")

    print(f"Final averaged CV AUC across {len(all_scores)} models: {np.mean(all_scores):.5f}")
    return final_test_preds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data", help="Directory containing train.csv and test.csv")
    parser.add_argument("--n-trials", type=int, default=20, help="Number of Optuna trials")
    parser.add_argument("--output", default="submission.csv", help="Path of the submission file to write")
    args = parser.parse_args()

    train, test = load_data(args.data_dir)
    X, y, X_test = build_matrices(train, test)

    best_params = tune_hyperparameters(X, y, args.n_trials)
    preds = seed_averaged_cv(X, y, X_test, best_params)

    pd.DataFrame({ID_COL: test[ID_COL], "smoking": preds}).to_csv(args.output, index=False)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
