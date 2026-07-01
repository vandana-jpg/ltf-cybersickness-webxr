"""
Training script for LTF (and baselines) on the synthetic dataset.

Usage:
    python src/train.py --model ltf --epochs 10 --n_participants 2000
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

from model import LTF, DEFAULT_MODALITY_DIMS
from baselines import LSTMBaseline, CNNBaseline, CNNLSTMBaseline, TransformerBaseline
from data_generation import generate_dataset
from evaluate import compute_metrics

MODEL_REGISTRY = {
    "ltf": LTF,
    "lstm": LSTMBaseline,
    "cnn": CNNBaseline,
    "cnn_lstm": CNNLSTMBaseline,
    "transformer": TransformerBaseline,
}


class CybersicknessDataset(Dataset):
    """Wraps the synthetic dataset for use with a PyTorch DataLoader.
    Flattens the (participant, window) axes into a single sample axis."""

    def __init__(self, signals: dict[str, np.ndarray], labels: np.ndarray):
        self.signals = {
            k: torch.tensor(v.reshape(-1, *v.shape[2:]), dtype=torch.float32)
            for k, v in signals.items()
        }
        self.labels = torch.tensor(labels.reshape(-1), dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = {k: v[idx] for k, v in self.signals.items()}
        y = self.labels[idx]
        return x, y


def collate_fn(batch):
    xs, ys = zip(*batch)
    modalities = xs[0].keys()
    batched_x = {m: torch.stack([x[m] for x in xs]) for m in modalities}
    batched_y = torch.stack(ys)
    return batched_x, batched_y


def train_one_model(model_name: str, n_participants: int, n_windows: int, epochs: int,
                     batch_size: int = 64, lr: float = 1e-3, seed: int = 42):
    print(f"\n=== Training {model_name} ===")
    torch.manual_seed(seed)

    print("Generating synthetic dataset...")
    signals, labels = generate_dataset(n_participants=n_participants, n_windows=n_windows, seed=seed)
    dataset = CybersicknessDataset(signals, labels)

    n_val = int(0.2 * len(dataset))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val],
                                       generator=torch.Generator().manual_seed(seed))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model_cls = MODEL_REGISTRY[model_name]
    model = model_cls(DEFAULT_MODALITY_DIMS) if model_name != "ltf" else model_cls(DEFAULT_MODALITY_DIMS)
    n_params = model.count_parameters()
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()  # MAE, matching the paper's primary metric

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            if model_name == "ltf":
                y_hat, _ = model(x)
            else:
                y_hat = model(x)
            loss = loss_fn(y_hat, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        avg_loss = total_loss / n_train

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                if model_name == "ltf":
                    y_hat, _ = model(x)
                else:
                    y_hat = model(x)
                val_preds.append(y_hat)
                val_targets.append(y)
        val_preds = torch.cat(val_preds).numpy()
        val_targets = torch.cat(val_targets).numpy()
        metrics = compute_metrics(val_targets, val_preds)

        print(f"Epoch {epoch+1}/{epochs} | train MAE: {avg_loss:.4f} | "
              f"val MAE: {metrics['MAE']:.4f} | val RMSE: {metrics['RMSE']:.4f} | "
              f"val R2: {metrics['R2']:.4f}")

    return model, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), default="ltf")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--n_participants", type=int, default=2000)
    parser.add_argument("--n_windows", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_one_model(
        model_name=args.model,
        n_participants=args.n_participants,
        n_windows=args.n_windows,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
