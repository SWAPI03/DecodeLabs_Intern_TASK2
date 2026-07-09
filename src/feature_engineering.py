"""
feature_engineering.py
-----------------------
Derives additional signal from the cleaned transaction data. These features
are informed by common fraud-detection heuristics: unusual timing, spending
that deviates from a customer's normal pattern, and behaviour around new
accounts / high transaction velocity.
"""

import numpy as np
import pandas as pd

from src.utils import get_logger

logger = get_logger(__name__)


def add_time_based_features(df: pd.DataFrame) -> pd.DataFrame:
    """Flag transactions that happen during unusual, high-risk hours (late night)."""
    df = df.copy()
    df["is_night_transaction"] = df["transaction_hour"].apply(
        lambda h: 1 if (h <= 5 or h >= 23) else 0
    )
    return df


def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Capture transaction 'velocity' — how much activity is happening in a short window."""
    df = df.copy()
    df["high_txn_velocity"] = (df["num_transactions_last_24h"] > df["num_transactions_last_24h"].quantile(0.9)).astype(int)
    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features around spend amount relative to the customer's own history."""
    df = df.copy()
    df["amount_to_limit_ratio"] = df["amount"] / df["credit_limit"].replace(0, np.nan)
    df["amount_to_limit_ratio"] = df["amount_to_limit_ratio"].fillna(df["amount_to_limit_ratio"].median())
    df["log_amount"] = np.log1p(df["amount"])
    return df


def add_account_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Flag newer accounts and recent decline history as elevated-risk signals."""
    df = df.copy()
    df["new_account"] = (df["account_age_days"] < 90).astype(int)
    df["recent_decline_flag"] = (df["declined_last_month"] > 0).astype(int)
    return df


def add_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    """Combine the two distance signals into a single anomaly-style score."""
    df = df.copy()
    df["distance_anomaly_score"] = (
        df["distance_from_home"] + df["distance_from_last_transaction"]
    ) / 2
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the full feature engineering chain in sequence."""
    logger.info("Starting feature engineering...")
    df = add_time_based_features(df)
    df = add_velocity_features(df)
    df = add_amount_features(df)
    df = add_account_risk_features(df)
    df = add_distance_features(df)
    logger.info(f"Feature engineering complete. Shape now {df.shape}")
    return df
