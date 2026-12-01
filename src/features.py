"""Data loading and feature engineering for the smoking-status prediction task."""
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "smoking"
ID_COL = "id"
SKEWED_COLS = ["Gtp", "triglyceride", "ALT", "AST"]


def load_data(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the competition train/test CSVs from ``data_dir``."""
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    return train, test


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add body-composition ratios and log-transform right-skewed lab values."""
    df_eng = df.copy()

    df_eng["BMI"] = df_eng["weight(kg)"] / ((df_eng["height(cm)"] / 100) ** 2)
    df_eng["Waist_Height_Ratio"] = df_eng["waist(cm)"] / df_eng["height(cm)"]

    for col in SKEWED_COLS:
        if col in df_eng.columns:
            df_eng[col] = np.log1p(df_eng[col])

    return df_eng


def build_matrices(train: pd.DataFrame, test: pd.DataFrame):
    """Return (X, y, X_test) after feature engineering, with id/target columns removed."""
    train_eng = engineer_features(train)
    test_eng = engineer_features(test)

    X = train_eng.drop(columns=[c for c in (TARGET, ID_COL) if c in train_eng.columns])
    y = train_eng[TARGET]
    X_test = test_eng.drop(columns=[c for c in (ID_COL,) if c in test_eng.columns])
    return X, y, X_test
