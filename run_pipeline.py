"""
run_pipeline.py
----------------
End-to-end runner for the Fraud Detection project.

Usage:
    python run_pipeline.py

This script stitches together every stage of the pipeline — preprocessing,
feature engineering, SMOTE balancing, model training with hyperparameter
tuning, evaluation, and visualization — and writes all resulting artifacts
(processed data, trained models, figures, and metrics) to the appropriate
folders under `outputs/` and `models/`.
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent))

from src import evaluate, preprocess, train
from src.feature_engineering import engineer_features
from src.utils import (
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    REPORTS_DIR,
    ensure_dirs,
    get_logger,
    save_json,
    save_model,
)

logger = get_logger("run_pipeline")

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

NUMERIC_FEATURES = [
    "amount",
    "transaction_hour",
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase",
    "num_transactions_last_24h",
    "account_age_days",
    "declined_last_month",
    "credit_limit",
    "amount_to_limit_ratio",
    "log_amount",
    "distance_anomaly_score",
]


def plot_eda_visuals(raw_df: pd.DataFrame, processed_df: pd.DataFrame) -> None:
    """Generate the EDA figures required by the project spec (01-05)."""

    # 01: class distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x="is_fraud", data=raw_df, hue="is_fraud", palette=["#4C72B0", "#C44E52"], legend=False, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Fraud"])
    ax.set_title("Class Distribution: Legitimate vs Fraudulent Transactions")
    for container in ax.containers:
        ax.bar_label(container)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_class_distribution.png")
    plt.close(fig)

    # 02: missing values
    fig, ax = plt.subplots(figsize=(8, 5))
    missing = raw_df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) == 0:
        missing = pd.Series({"no_missing_values": 0})
    sns.barplot(x=missing.values, y=missing.index, ax=ax, color="#DD8452")
    ax.set_title("Missing Values per Column (Raw Data)")
    ax.set_xlabel("Count of Missing Values")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_missing_values.png")
    plt.close(fig)

    # 03: correlation heatmap
    numeric_df = processed_df.select_dtypes(include=["float64", "int64"])
    fig, ax = plt.subplots(figsize=(12, 9))
    corr = numeric_df.corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax)
    ax.set_title("Correlation Heatmap — Engineered Feature Set")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_correlation_heatmap.png")
    plt.close(fig)

    # 04: feature distributions
    plot_cols = ["amount", "transaction_hour", "distance_from_home", "ratio_to_median_purchase"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for col, ax in zip(plot_cols, axes.flatten()):
        sns.histplot(data=raw_df, x=col, hue="is_fraud", bins=40, kde=True,
                     palette=["#4C72B0", "#C44E52"], element="step", stat="density", ax=ax)
        ax.set_title(f"Distribution of {col}")
    fig.suptitle("Feature Distributions by Class", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_feature_distributions.png", bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved EDA figures 01-04")


def plot_smote_comparison(y_before: pd.Series, y_after: pd.Series) -> None:
    """05: class balance before vs after SMOTE."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, y, title in zip(axes, [y_before, y_after], ["Before SMOTE", "After SMOTE"]):
        counts = y.value_counts().sort_index()
        sns.barplot(x=counts.index.astype(str), y=counts.values, hue=counts.index.astype(str),
                    palette=["#4C72B0", "#C44E52"], legend=False, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Class (0=Legit, 1=Fraud)")
        ax.set_ylabel("Count")
        for container in ax.containers:
            ax.bar_label(container)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_smote_before_after.png")
    plt.close(fig)
    logger.info("Saved SMOTE before/after comparison")


def main():
    start_time = time.time()
    ensure_dirs()
    logger.info("========== FRAUD DETECTION PIPELINE START ==========")

    # 1. Preprocessing
    raw_df = preprocess.load_raw_data(RAW_DATA_PATH)
    df = preprocess.drop_duplicates(raw_df)
    df = preprocess.handle_missing_values(df)

    # 2. Feature engineering (on the cleaned, pre-encoding data)
    df = engineer_features(df)

    # 3. Encode categoricals
    df = preprocess.encode_categoricals(df)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    logger.info(f"Saved processed dataset to {PROCESSED_DATA_PATH}")

    # EDA figures (uses raw_df for missing-value/class visuals, df for correlation)
    plot_eda_visuals(raw_df, df)

    # 4. Train/test split
    X, y = preprocess.split_features_target(df)
    X_train, X_test, y_train, y_test = preprocess.train_test_split_data(X, y)

    # 5. Scale numeric features (fit on train, apply to test)
    scale_cols = [c for c in NUMERIC_FEATURES if c in X_train.columns]
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
    X_test[scale_cols] = scaler.transform(X_test[scale_cols])
    save_model(scaler, MODELS_DIR / "scaler.pkl")

    # 6. SMOTE (train set only)
    X_train_res, y_train_res = train.apply_smote(X_train, y_train)
    plot_smote_comparison(y_train, y_train_res)

    # 7. Train models with GridSearchCV
    lr_grid = train.train_logistic_regression(X_train_res, y_train_res)
    rf_grid = train.train_random_forest(X_train_res, y_train_res)

    lr_model = lr_grid.best_estimator_
    rf_model = rf_grid.best_estimator_

    save_model(lr_model, MODELS_DIR / "logistic_regression.pkl")
    save_model(rf_model, MODELS_DIR / "random_forest.pkl")

    # 8. Evaluate
    results = {}
    all_metrics = {}

    for name, model, fig_suffix in [
        ("Logistic Regression", lr_model, "lr"),
        ("Random Forest", rf_model, "rf"),
    ]:
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = evaluate.compute_metrics(y_test, y_pred, y_proba)
        all_metrics[name] = metrics
        results[name] = {"y_true": y_test, "y_pred": y_pred, "y_proba": y_proba}

        evaluate.plot_confusion_matrix(
            y_test, y_pred, name, FIGURES_DIR / f"0{6 if fig_suffix == 'lr' else 7}_confusion_matrix_{fig_suffix}.png"
        )

    evaluate.plot_roc_curve(results, FIGURES_DIR / "08_roc_curve.png")
    evaluate.plot_precision_recall_curve(results, FIGURES_DIR / "09_precision_recall_curve.png")
    evaluate.plot_feature_importance(rf_model, X_train.columns, FIGURES_DIR / "10_feature_importance.png")

    # 9. Save metrics + comparison table
    comparison_table = evaluate.build_comparison_table(all_metrics)
    comparison_table.to_csv(METRICS_DIR / "model_comparison.csv")
    save_json(all_metrics, METRICS_DIR / "metrics.json")
    save_json(
        {"logistic_regression": lr_grid.best_params_, "random_forest": rf_grid.best_params_},
        METRICS_DIR / "best_hyperparameters.json",
    )

    logger.info("\n" + comparison_table.to_string())

    # 10. Write a short markdown report
    report_lines = [
        "# Fraud Detection — Results Report\n",
        f"Pipeline run completed in {time.time() - start_time:.1f} seconds.\n",
        "## Model Comparison\n",
        comparison_table.to_markdown(),
        "\n## Best Hyperparameters\n",
        f"- **Logistic Regression:** {lr_grid.best_params_}",
        f"- **Random Forest:** {rf_grid.best_params_}",
        "\n## Notes\n",
        "Accuracy was intentionally excluded from the headline metrics because the dataset "
        "is highly imbalanced (~1.7% fraud). Precision, Recall, F1, and ROC-AUC give a far "
        "more honest picture of minority-class detection performance.",
    ]
    (REPORTS_DIR / "report.md").write_text("\n".join(report_lines))

    logger.info(f"========== PIPELINE COMPLETE in {time.time() - start_time:.1f}s ==========")


if __name__ == "__main__":
    main()
