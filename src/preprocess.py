"""
preprocess.py
-------------
Cleans the raw transaction data and prepares it for modelling:

    1. Drop duplicate records
    2. Impute missing values
    3. Encode categorical variables
    4. Scale numerical features
    5. Split into train/test sets

Each step is exposed as its own function so it can be unit tested or
reused independently (e.g. from a notebook), and `run_preprocessing`
chains them together for the CLI pipeline.
"""

from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils import get_logger

logger = get_logger(__name__)

TARGET_COL = "is_fraud"
ID_COL = "transaction_id"
CATEGORICAL_COLS = ["merchant_category", "channel"]


def load_raw_data(path) -> pd.DataFrame:
    """Load the raw CSV dataset from disk."""
    df = pd.read_csv(path)
    logger.info(f"Loaded raw data with shape {df.shape}")
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows, ignoring the transaction id column."""
    before = len(df)
    dedup_subset = [c for c in df.columns if c != ID_COL]
    df = df.drop_duplicates(subset=dedup_subset).reset_index(drop=True)
    removed = before - len(df)
    logger.info(f"Removed {removed} duplicate rows ({before} -> {len(df)})")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values: median for numeric columns, mode for categoricals."""
    df = df.copy()
    missing_before = df.isnull().sum().sum()

    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    numeric_cols = [c for c in numeric_cols if c != TARGET_COL]

    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)

    missing_after = df.isnull().sum().sum()
    logger.info(f"Imputed missing values: {missing_before} -> {missing_after}")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode low-cardinality categorical columns."""
    df = df.copy()
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, prefix=CATEGORICAL_COLS, drop_first=True)
    logger.info(f"Encoded categorical columns {CATEGORICAL_COLS}; new shape {df.shape}")
    return df


def scale_numeric_features(
    df: pd.DataFrame, feature_cols: list, scaler: StandardScaler = None
) -> Tuple[pd.DataFrame, StandardScaler]:
    """Standardize numeric features to zero mean / unit variance."""
    df = df.copy()
    if scaler is None:
        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
    else:
        df[feature_cols] = scaler.transform(df[feature_cols])
    return df, scaler


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate the feature matrix from the target vector, dropping the id column."""
    X = df.drop(columns=[TARGET_COL, ID_COL], errors="ignore")
    y = df[TARGET_COL]
    return X, y


def train_test_split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split so the class ratio is preserved in both sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def run_preprocessing(raw_path, processed_path) -> pd.DataFrame:
    """End-to-end cleaning pipeline: load -> dedupe -> impute -> encode -> save."""
    df = load_raw_data(raw_path)
    df = drop_duplicates(df)
    df = handle_missing_values(df)
    df = encode_categoricals(df)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)
    logger.info(f"Saved processed data to {processed_path}")
    return df
