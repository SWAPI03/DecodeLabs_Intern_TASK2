"""
evaluate.py
-----------
Evaluation utilities for the fraud detection models. Since fraud is a
heavily imbalanced problem, accuracy is intentionally NOT used as a
headline metric — precision, recall, F1 and ROC-AUC give a far more
honest picture of how well the minority (fraud) class is detected.
"""

from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils import get_logger

logger = get_logger(__name__)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110


def compute_metrics(y_true, y_pred, y_proba) -> Dict[str, float]:
    """Compute the core imbalanced-classification metrics for one model."""
    metrics = {
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1_score": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
        "average_precision": round(average_precision_score(y_true, y_proba), 4),
    }
    logger.info(f"Metrics: {metrics}")
    return metrics


def plot_confusion_matrix(y_true, y_pred, model_name: str, save_path: Path) -> None:
    """Save a confusion matrix heatmap for the given model's predictions."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Legit", "Fraud"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    logger.info(f"Saved confusion matrix to {save_path}")


def plot_roc_curve(results: Dict[str, Dict[str, Any]], save_path: Path) -> None:
    """Overlay ROC curves for all models on a single chart for direct comparison."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for model_name, res in results.items():
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_proba"])
        auc_val = roc_auc_score(res["y_true"], res["y_proba"])
        ax.plot(fpr, tpr, label=f"{model_name} (AUC = {auc_val:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    logger.info(f"Saved ROC curve to {save_path}")


def plot_precision_recall_curve(results: Dict[str, Dict[str, Any]], save_path: Path) -> None:
    """Overlay precision-recall curves — the most informative view for rare-class detection."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for model_name, res in results.items():
        precision, recall, _ = precision_recall_curve(res["y_true"], res["y_proba"])
        ap = average_precision_score(res["y_true"], res["y_proba"])
        ax.plot(recall, precision, label=f"{model_name} (AP = {ap:.3f})", linewidth=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve Comparison")
    ax.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    logger.info(f"Saved precision-recall curve to {save_path}")


def plot_feature_importance(model, feature_names, save_path: Path, top_n: int = 15) -> None:
    """Plot the top-N most important features from a fitted Random Forest."""
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=importances[idx], y=np.array(feature_names)[idx], ax=ax, color="#4C72B0")
    ax.set_title("Top Feature Importances — Random Forest")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    logger.info(f"Saved feature importance plot to {save_path}")


def build_comparison_table(all_metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Assemble a tidy comparison table across models for the report/README."""
    return pd.DataFrame(all_metrics).T.sort_values("f1_score", ascending=False)
