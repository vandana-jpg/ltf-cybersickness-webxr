"""
Lightweight Temporal Fusion (LTF) architecture for real-time cybersickness prediction.

Implements the three-stage pipeline described in Section 3.1 of the paper:
  1. Modality-specific temporal feature extraction via dilated causal convolutions (Eq. 1)
  2. Cross-temporal dependency modelling via bidirectional LSTM (Eq. 2)
  3. Adaptive cross-modal attention for feature integration (Eq. 3)
  4. Fully-connected output layer with sigmoid activation (Eq. 4)

NOTE ON FAITHFULNESS TO THE PAPER
----------------------------------
The manuscript specifies the *mathematical form* of each stage (dilation schedule,
hidden dimensions d_h=32 and d_k=16, window length T=30 @ 10Hz) but does not specify
the per-modality input feature dimensionality (d_m for EDA/HRV/EEG/HM) or the exact
channel widths inside the TCN branches. Those are genuine implementation choices left
open by the paper's description. Defaults below are chosen to (a) be physiologically
reasonable (e.g. EEG carries more channels than EDA) and (b) land close to the
paper's reported 22,658-parameter count, but the exact figure will shift with your
actual preprocessing pipeline. Run `python src/model.py` to print the live parameter
count for your chosen configuration and adjust `tcn_hidden`/`tcn_out` if you need to
match the published number exactly.
"""
from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 3.1.1 Temporal Convolutional Module (Eq. 1)
# ---------------------------------------------------------------------------
class CausalConv1d(nn.Module):
    """A single dilated causal 1D convolution: output at time t depends only on
    inputs at time <= t (left-padding + trim, no look-ahead)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=self.pad, dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return out[:, :, : -self.pad] if self.pad != 0 else out


class TCNBranch(nn.Module):
    """Modality-specific TCN branch. Applies K dilated causal convolutions with
    dilation rate r_k = 2^(k-1), as in Eq. 1, each followed by ReLU."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 8,
        out_channels: int = 8,
        num_layers: int = 2,
        kernel_size: int = 3,
    ):
        super().__init__()
        layers = []
        ch_in = in_channels
        for k in range(num_layers):
            dilation = 2 ** k  # r_k = 2^(k-1) for k = 1, 2, ... (0-indexed here)
            ch_out = hidden_channels if k < num_layers - 1 else out_channels
            layers.append(CausalConv1d(ch_in, ch_out, kernel_size, dilation))
            layers.append(nn.ReLU())
            ch_in = ch_out
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, in_channels, T) -> (batch, out_channels, T)
        return self.net(x)


# ---------------------------------------------------------------------------
# 3.1.3 Cross-Modal Attention (Eq. 3)
# ---------------------------------------------------------------------------
class ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention (Vaswani et al., 2017) applied to the fused
    BiLSTM output, as described in Section 3.1.3."""

    def __init__(self, embed_dim: int, d_k: int = 16):
        super().__init__()
        self.d_k = d_k
        self.W_q = nn.Linear(embed_dim, d_k)
        self.W_k = nn.Linear(embed_dim, d_k)
        self.W_v = nn.Linear(embed_dim, d_k)

    def forward(self, x: torch.Tensor):
        # x: (batch, T, embed_dim)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        attn_weights = torch.softmax(scores, dim=-1)  # alpha_ij, Eq. 3
        out = torch.matmul(attn_weights, V)
        return out, attn_weights


# ---------------------------------------------------------------------------
# Full LTF model
# ---------------------------------------------------------------------------
DEFAULT_MODALITY_DIMS = {
    "EDA": 1,   # skin conductance (1 channel)
    "HRV": 1,   # derived HRV feature (1 channel)
    "EEG": 4,   # reduced/consumer-grade EEG channel count
    "HM": 6,    # head movement: 3-axis accel + 3-axis gyro
}


class LTF(nn.Module):
    """Lightweight Temporal Fusion model (Section 3.1)."""

    def __init__(
        self,
        modality_dims: dict[str, int] | None = None,
        tcn_hidden: int = 8,
        tcn_out: int = 8,
        tcn_layers: int = 2,
        kernel_size: int = 3,
        lstm_hidden: int = 32,   # d_h = 32, per paper
        attn_dk: int = 16,       # d_k = 16, per paper
    ):
        super().__init__()
        self.modality_dims = modality_dims or DEFAULT_MODALITY_DIMS
        self.modalities = list(self.modality_dims.keys())

        # Stage 1: one TCN branch per modality (Eq. 1)
        self.tcn_branches = nn.ModuleDict({
            m: TCNBranch(d, tcn_hidden, tcn_out, tcn_layers, kernel_size)
            for m, d in self.modality_dims.items()
        })

        concat_dim = tcn_out * len(self.modalities)

        # Stage 2: bidirectional LSTM over concatenated TCN outputs (Eq. 2)
        self.bilstm = nn.LSTM(
            input_size=concat_dim,
            hidden_size=lstm_hidden,
            batch_first=True,
            bidirectional=True,
        )

        # Stage 3: cross-modal attention over the BiLSTM output (Eq. 3)
        self.attention = ScaledDotProductAttention(embed_dim=lstm_hidden * 2, d_k=attn_dk)

        # Stage 4: output layer (Eq. 4)
        self.fc_out = nn.Linear(attn_dk, 1)

    def forward(self, inputs: dict[str, torch.Tensor]):
        """
        Args:
            inputs: dict mapping modality name -> tensor of shape (batch, T, d_m)
        Returns:
            y_hat: (batch,) cybersickness severity score in [0, 1]
            attn_weights: (batch, T, T) attention weights for interpretability
        """
        branch_outputs = []
        for m in self.modalities:
            x = inputs[m].transpose(1, 2)          # (batch, d_m, T)
            h = self.tcn_branches[m](x)             # (batch, tcn_out, T)
            branch_outputs.append(h.transpose(1, 2))  # (batch, T, tcn_out)

        H = torch.cat(branch_outputs, dim=-1)       # (batch, T, concat_dim)
        s, _ = self.bilstm(H)                       # (batch, T, 2*lstm_hidden)
        z, attn_weights = self.attention(s)          # (batch, T, d_k)

        z_final = z[:, -1, :]                        # last time step's fused representation
        y_hat = torch.sigmoid(self.fc_out(z_final)).squeeze(-1)
        return y_hat, attn_weights

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = LTF()
    n_params = model.count_parameters()
    print(f"LTF model parameter count: {n_params:,}")
    print(f"Paper-reported parameter count: 22,658 (see README for reconciliation notes)")

    # Smoke test with a dummy batch
    batch_size, T = 4, 30
    dummy_input = {
        m: torch.randn(batch_size, T, d) for m, d in DEFAULT_MODALITY_DIMS.items()
    }
    y_hat, attn = model(dummy_input)
    print(f"Output shape: {y_hat.shape} (expected: ({batch_size},))")
    print(f"Attention weights shape: {attn.shape}")
    print(f"Sample predictions: {y_hat.detach().numpy()}")
