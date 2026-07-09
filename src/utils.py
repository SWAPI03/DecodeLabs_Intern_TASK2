"""
utils.py
--------
Small shared helpers used across the fraud detection pipeline: consistent
project paths, a lightweight logger, and a couple of I/O helpers so the
same logic isn't repeated in every script.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

import joblib

# Resolve project root relative to this file so scripts work regardless of
# the current working directory they are invoked from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "fraud_dataset.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_data.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
MODELS_DIR = PROJECT_ROOT / "models"


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger with a consistent, readable format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def save_json(data: Dict[str, Any], path: Path) -> None:
    """Write a dictionary to disk as pretty-printed JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=4, default=str)


def load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON file into a dictionary."""
    with open(path, "r") as f:
        return json.load(f)


def save_model(model: Any, path: Path) -> None:
    """Persist a fitted model/estimator to disk with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> Any:
    """Load a previously persisted model from disk."""
    return joblib.load(path)


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes to, if missing."""
    for directory in [
        RAW_DATA_PATH.parent,
        PROCESSED_DATA_PATH.parent,
        FIGURES_DIR,
        METRICS_DIR,
        REPORTS_DIR,
        MODELS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
