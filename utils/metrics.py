"""
Evaluation metrics for wave height forecasting (Section 4.2.1).

Metrics:
  - MSE:  Mean Squared Error
  - MAE:  Mean Absolute Error
  - RMSE: Root Mean Squared Error        [Eq. 19]
  - R²:   Coefficient of Determination
  - PCC:  Pearson Correlation Coefficient [Eq. 20]
"""

import numpy as np


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson Correlation Coefficient (Eq. 20)."""
    y_true_c = y_true - np.mean(y_true)
    y_pred_c = y_pred - np.mean(y_pred)
    num = np.sum(y_true_c * y_pred_c)
    den = np.sqrt(np.sum(y_true_c ** 2) * np.sum(y_pred_c ** 2))
    if den == 0:
        return 0.0
    return float(num / den)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute all evaluation metrics."""
    return {
        "MSE": mse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "R2": r_squared(y_true, y_pred),
        "PCC": pearson_corr(y_true, y_pred),
    }
