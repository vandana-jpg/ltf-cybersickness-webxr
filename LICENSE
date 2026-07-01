"""
Minimal smoke tests. Run with: python -m pytest tests/ (or just `python tests/test_smoke.py`)
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from model import LTF, DEFAULT_MODALITY_DIMS
from data_generation import generate_dataset
from evaluate import compute_metrics


def test_model_forward_pass():
    model = LTF()
    batch_size, T = 4, 30
    dummy_input = {m: torch.randn(batch_size, T, d) for m, d in DEFAULT_MODALITY_DIMS.items()}
    y_hat, attn = model(dummy_input)
    assert y_hat.shape == (batch_size,)
    assert (y_hat >= 0).all() and (y_hat <= 1).all()
    print("test_model_forward_pass: PASS")


def test_data_generation_shapes():
    signals, labels = generate_dataset(n_participants=5, n_windows=10)
    assert signals["EDA"].shape == (5, 10, 30, 1)
    assert labels.shape == (5, 10)
    assert (labels >= 0).all() and (labels <= 1).all()
    print("test_data_generation_shapes: PASS")


def test_metrics_sane():
    import numpy as np
    y_true = np.array([0.0, 1.0])
    y_pred = np.array([0.0, 1.0])
    m = compute_metrics(y_true, y_pred)
    assert abs(m["MAE"]) < 1e-9
    assert abs(m["R2"] - 1.0) < 1e-9
    print("test_metrics_sane: PASS")


if __name__ == "__main__":
    test_model_forward_pass()
    test_data_generation_shapes()
    test_metrics_sane()
    print("\nAll smoke tests passed.")
