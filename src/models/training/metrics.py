from typing import Dict, Tuple, Optional

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    log_loss,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    precision_score,
    recall_score,
    average_precision_score,
)


CLASSIFICATION_PRIMARY = "roc_auc"
REGRESSION_PRIMARY = "rmse"


def compute_classification_metrics(y_true, y_proba, y_pred) -> Dict[str, float]:
    """
    y_proba: predicted probabilities for positive class (binary) or full matrix (multiclass)
    y_pred: predicted class labels
    """
    metrics: Dict[str, float] = {}
    avg = "macro" if len(np.unique(y_true)) > 2 else "binary"

    # ROC-AUC
    try:
        if y_proba.ndim == 1:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        else:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba, multi_class="ovr")
    except ValueError:
        metrics["roc_auc"] = np.nan

    # PR-AUC (average precision) - binary only; NaN for multiclass
    try:
        if y_proba.ndim == 1:
            metrics["pr_auc"] = average_precision_score(y_true, y_proba)
        else:
            metrics["pr_auc"] = np.nan
    except ValueError:
        metrics["pr_auc"] = np.nan

    # F1
    metrics["f1"] = f1_score(y_true, y_pred, average=avg, zero_division=0)
   

    # Precision
  
    metrics["precision"] = precision_score(y_true, y_pred, average=avg, zero_division=0)
  

    # Recall

    metrics["recall"] = recall_score(y_true, y_pred, average=avg, zero_division=0)


    # Accuracy

    metrics["accuracy"] = accuracy_score(y_true, y_pred)


    # Log loss
    try:
        metrics["log_loss"] = log_loss(y_true, y_proba)
    except Exception:
        metrics["log_loss"] = np.nan

    return metrics


def compute_regression_metrics(y_true, y_pred) -> Dict[str, float]:
    metrics: Dict[str, float] = {}

    # RMSE — compatible with all sklearn versions
    try:
        metrics["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
    except Exception:
        metrics["rmse"] = np.nan

    try:
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
    except Exception:
        metrics["mae"] = np.nan

    try:
        metrics["r2"] = r2_score(y_true, y_pred)
    except Exception:
        metrics["r2"] = np.nan

    return metrics


def get_primary_metric_name(task: str, override: Optional[str] = None) -> str:
    if task == "classification":
        default = CLASSIFICATION_PRIMARY
    elif task == "regression":
        default = REGRESSION_PRIMARY
    else:
        raise ValueError(f"Unknown task type: {task}")
    return override if override is not None else default


def extract_primary_metric(
    task: str,
    metrics: Dict[str, float],
    primary_metric: Optional[str] = None,
) -> Tuple[str, float]:
    name = get_primary_metric_name(task, primary_metric)
    return name, metrics.get(name, np.nan)

LOWER_IS_BETTER = {"rmse", "mae", "log_loss"}


def is_lower_better(metric_name: str) -> bool:
    """True for error-type metrics where a smaller value is better."""
    return metric_name in LOWER_IS_BETTER


 