"""
train.py
--------
Handles class balancing (SMOTE) and model training for the fraud
detection task: a Logistic Regression baseline and a Random Forest
classifier, both tuned with GridSearchCV.
"""

from typing import Tuple

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from src.utils import get_logger

logger = get_logger(__name__)

RANDOM_STATE = 42


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """Oversample the minority (fraud) class in the training set only.

    SMOTE must never touch the test set — doing so would leak synthetic
    information into evaluation and produce an overly optimistic score.
    """
    logger.info(f"Class distribution before SMOTE: {y_train.value_counts().to_dict()}")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    logger.info(f"Class distribution after SMOTE: {y_resampled.value_counts().to_dict()}")
    return X_resampled, y_resampled


def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    """Grid search a Logistic Regression classifier over regularization strength."""
    param_grid = {
        "C": [0.01, 0.1, 1, 10],
        "solver": ["lbfgs"],
        "max_iter": [1000],
    }
    base_model = LogisticRegression(random_state=RANDOM_STATE)
    grid = GridSearchCV(
        base_model, param_grid, scoring="f1", cv=5, n_jobs=-1, verbose=0
    )
    logger.info("Running GridSearchCV for Logistic Regression...")
    grid.fit(X_train, y_train)
    logger.info(f"Best LR params: {grid.best_params_} | Best CV F1: {grid.best_score_:.4f}")
    return grid


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    """Grid search a Random Forest classifier over depth, tree count, and leaf size."""
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [8, 12, None],
        "min_samples_leaf": [1, 3],
    }
    base_model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    grid = GridSearchCV(
        base_model, param_grid, scoring="f1", cv=3, n_jobs=-1, verbose=0
    )
    logger.info("Running GridSearchCV for Random Forest...")
    grid.fit(X_train, y_train)
    logger.info(f"Best RF params: {grid.best_params_} | Best CV F1: {grid.best_score_:.4f}")
    return grid
