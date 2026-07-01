"""
Baseline models matching Table 1 / Table 2 of the paper: LSTM, CNN, CNN-LSTM,
and Transformer, for comparison against LTF. These are standard, minimal
implementations -- not tuned to reproduce the paper's exact reported parameter
counts (18,432 / 14,208 / 21,504 / 48,640), which will vary with hyperparameter
choices not fully specified in the manuscript. Adjust hidden sizes below if you
need to match those figures exactly.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model import DEFAULT_MODALITY_DIMS


def _flatten_inputs(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Concatenate all modalities along the feature axis: (batch, T, sum(d_m))."""
    return torch.cat([inputs[m] for m in inputs], dim=-1)


class LSTMBaseline(nn.Module):
    def __init__(self, modality_dims: dict[str, int] | None = None, hidden_size: int = 48):
        super().__init__()
        modality_dims = modality_dims or DEFAULT_MODALITY_DIMS
        in_dim = sum(modality_dims.values())
        self.lstm = nn.LSTM(in_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, inputs):
        x = _flatten_inputs(inputs)
        out, _ = self.lstm(x)
        y_hat = torch.sigmoid(self.fc(out[:, -1, :])).squeeze(-1)
        return y_hat

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CNNBaseline(nn.Module):
    def __init__(self, modality_dims: dict[str, int] | None = None, channels: int = 32):
        super().__init__()
        modality_dims = modality_dims or DEFAULT_MODALITY_DIMS
        in_dim = sum(modality_dims.values())
        self.conv1 = nn.Conv1d(in_dim, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels, 1)

    def forward(self, inputs):
        x = _flatten_inputs(inputs).transpose(1, 2)  # (batch, in_dim, T)
        h = torch.relu(self.conv1(x))
        h = torch.relu(self.conv2(h))
        h = self.pool(h).squeeze(-1)
        y_hat = torch.sigmoid(self.fc(h)).squeeze(-1)
        return y_hat

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CNNLSTMBaseline(nn.Module):
    def __init__(self, modality_dims: dict[str, int] | None = None, channels: int = 16, hidden_size: int = 32):
        super().__init__()
        modality_dims = modality_dims or DEFAULT_MODALITY_DIMS
        in_dim = sum(modality_dims.values())
        self.conv = nn.Conv1d(in_dim, channels, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(channels, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, inputs):
        x = _flatten_inputs(inputs).transpose(1, 2)
        h = torch.relu(self.conv(x)).transpose(1, 2)
        out, _ = self.lstm(h)
        y_hat = torch.sigmoid(self.fc(out[:, -1, :])).squeeze(-1)
        return y_hat

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TransformerBaseline(nn.Module):
    def __init__(self, modality_dims: dict[str, int] | None = None, d_model: int = 64,
                 nhead: int = 4, num_layers: int = 2):
        super().__init__()
        modality_dims = modality_dims or DEFAULT_MODALITY_DIMS
        in_dim = sum(modality_dims.values())
        self.input_proj = nn.Linear(in_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, inputs):
        x = _flatten_inputs(inputs)
        h = self.input_proj(x)
        h = self.encoder(h)
        y_hat = torch.sigmoid(self.fc(h[:, -1, :])).squeeze(-1)
        return y_hat

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    for name, cls in [
        ("LSTM", LSTMBaseline), ("CNN", CNNBaseline),
        ("CNN-LSTM", CNNLSTMBaseline), ("Transformer", TransformerBaseline),
    ]:
        m = cls()
        print(f"{name}: {m.count_parameters():,} parameters")
