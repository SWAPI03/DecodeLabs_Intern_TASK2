"""
generate_dataset.py
--------------------
One-off utility used to synthesize the raw dataset for this project.

NOTE: This script is NOT part of the production pipeline. It exists purely
to create `data/raw/fraud_dataset.csv` for demonstration purposes, since a
real-world labeled fraud dataset could not be redistributed here. The
pipeline itself (src/preprocess.py, src/train.py, etc.) treats the CSV as
an opaque input and knows nothing about how it was generated.
"""

import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_SAMPLES = 12000
FRAUD_RATE = 0.017  # ~1.7% fraud, typical of real-world card fraud data

rng = np.random.default_rng(RANDOM_STATE)


def generate_transactions(n_samples: int = N_SAMPLES, fraud_rate: float = FRAUD_RATE) -> pd.DataFrame:
    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    def base_block(n, is_fraud):
        # NOTE: distributions deliberately overlap a fair amount between the
        # two classes (rather than being cleanly separable) to mimic the
        # ambiguity of real-world fraud data, where no single feature is a
        # perfect signal on its own.
        amount = rng.gamma(shape=2.2, scale=48 if not is_fraud else 95, size=n)
        hour = rng.normal(loc=14 if not is_fraud else 9, scale=6.5, size=n) % 24
        distance_from_home = rng.exponential(scale=9 if not is_fraud else 28, size=n)
        distance_from_last_txn = rng.exponential(scale=6 if not is_fraud else 18, size=n)
        ratio_to_median = rng.normal(loc=1.0 if not is_fraud else 2.3, scale=0.9, size=n).clip(0.01)
        num_txn_last_24h = rng.poisson(lam=3 if not is_fraud else 5.5, size=n)
        account_age_days = rng.integers(30, 3650, size=n) if not is_fraud else rng.integers(1, 1200, size=n)
        merchant_category = rng.choice(
            ["grocery", "electronics", "travel", "restaurant", "online", "fuel", "entertainment", "jewelry"],
            size=n,
            p=[0.22, 0.13, 0.08, 0.17, 0.18, 0.12, 0.06, 0.04] if not is_fraud
            else [0.10, 0.18, 0.14, 0.09, 0.24, 0.07, 0.08, 0.10],
        )
        channel = rng.choice(["chip", "swipe", "online", "contactless"], size=n,
                              p=[0.35, 0.15, 0.35, 0.15] if not is_fraud else [0.18, 0.12, 0.50, 0.20])
        card_present = rng.choice([1, 0], size=n, p=[0.75, 0.25] if not is_fraud else [0.35, 0.65])
        repeat_retailer = rng.choice([1, 0], size=n, p=[0.85, 0.15] if not is_fraud else [0.50, 0.50])
        declined_last_month = rng.poisson(lam=0.2 if not is_fraud else 1.1, size=n)
        credit_limit = rng.normal(loc=8000 if not is_fraud else 11500, scale=3500, size=n).clip(500)

        return pd.DataFrame({
            "amount": amount.round(2),
            "transaction_hour": hour.round(2),
            "distance_from_home": distance_from_home.round(2),
            "distance_from_last_transaction": distance_from_last_txn.round(2),
            "ratio_to_median_purchase": ratio_to_median.round(3),
            "num_transactions_last_24h": num_txn_last_24h,
            "account_age_days": account_age_days,
            "merchant_category": merchant_category,
            "channel": channel,
            "card_present": card_present,
            "repeat_retailer": repeat_retailer,
            "declined_last_month": declined_last_month,
            "credit_limit": credit_limit.round(2),
            "is_fraud": 1 if is_fraud else 0,
        })

    legit_df = base_block(n_legit, is_fraud=False)
    fraud_df = base_block(n_fraud, is_fraud=True)

    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TXN{100000 + i}" for i in range(len(df))])

    # Inject some realistic mess: missing values and duplicates
    missing_cols = ["distance_from_last_transaction", "credit_limit", "merchant_category"]
    for col in missing_cols:
        missing_idx = rng.choice(df.index, size=int(0.015 * len(df)), replace=False)
        df.loc[missing_idx, col] = np.nan

    dup_rows = df.sample(n=25, random_state=RANDOM_STATE)
    df = pd.concat([df, dup_rows], ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_STATE + 1).reset_index(drop=True)

    # A small amount of label noise: a handful of borderline transactions get
    # mislabeled, which is realistic (human review isn't perfect) and keeps
    # the classification task from being trivially separable.
    flip_idx = rng.choice(df.index, size=int(0.004 * len(df)), replace=False)
    df.loc[flip_idx, "is_fraud"] = 1 - df.loc[flip_idx, "is_fraud"]

    return df


if __name__ == "__main__":
    dataset = generate_transactions()
    dataset.to_csv("data/raw/fraud_dataset.csv", index=False)
    print(f"Saved dataset with shape {dataset.shape}")
    print(dataset["is_fraud"].value_counts(normalize=True))
