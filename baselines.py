"""
Evaluation metrics matching Section 3.3 of the paper: MAE, RMSE, and R^2.
"""
from __future__ import annotations

import numpy as np


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    mae = np.mean(np.abs(y_pred - y_true))
    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)}


if __name__ == "__main__":
    # Sanity check against known values
    y_true = np.array([0.1, 0.5, 0.9, 0.3])
    y_pred = np.array([0.15, 0.45, 0.85, 0.35])
    print(compute_metrics(y_true, y_pred))
