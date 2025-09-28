"""
This file contains various encoding and normalization functions for input features.

Author: Davide Di Croce & Jonathan Renusch
Date: 2025-15-04
"""

import torch
from torch.nn import (
    Linear,
)


class LinearFourierEncoding(torch.nn.Module):
    """Linear Fourier encoding for input features.
    Assmuption: input features are of shape (seq_len, n_features)."""

    def __init__(
        self,
        fourier_scales: list = [-3, -2, -1, 0, 1, 2, 3],
        fourier_base: int = 3,
        indcs_fourier: list | None = None,
        indcs_linear: list | None = None,
    ):
        super(LinearFourierEncoding, self).__init__()
        self.fourier_scales = fourier_scales
        self.fourier_base = fourier_base
        self.indcs_fourier = indcs_fourier
        self.indcs_linear = indcs_linear
        self.linear = Linear(len(indcs_linear), len(fourier_scales) * 2 * len(indcs_linear))  # type: ignore

    def forward(self, x: torch.Tensor):
        # Fourier encoding
        # print(x.size(), "x.size()")
        sin = [
            torch.sin(x[:, self.indcs_fourier] / (self.fourier_base**n))
            for n in self.fourier_scales
        ]
        cos = [
            torch.cos(x[:, self.indcs_fourier] / (self.fourier_base**n))
            for n in self.fourier_scales
        ]
        x_fourier = torch.cat(sin + cos, dim=-1)
        # Linear encoding
        x_linear = self.linear(x[:, self.indcs_linear])
        x = torch.cat([x_fourier, x_linear], dim=-1)
        return x


class PositionalEncoding(torch.nn.Module):
    """Positional encoding for transformer models.
    Assmuption: input features are of shape (batch_size, seq_len, n_features)."""

    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()  # Shape (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(torch.log(torch.tensor(10000.0)) / d_model)
        )  # Shape (d_model//2)

        # Apply sine to even indices in the d_model dimension
        pe[:, 0::2] = torch.sin(position * div_term)

        # Apply cosine to odd indices in the d_model dimension
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add a batch dimension and register as a buffer (not a parameter) to avoid updating during training
        pe = pe.unsqueeze(0)  # Shape (1, max_len, d_model)
        self.register_buffer("pe", pe)
        self.pe = pe

    def forward(self, x, padding_mask=None):
        # Add positional encoding to the input tensor (x is of shape (batch_size, seq_len, d_model))
        if padding_mask is not None:
            x = x[~padding_mask] + self.pe[:, : x.size(1)][~padding_mask.flatten()]
        else:
            x + self.pe[:, : x.size(1)]
        return x


def fourier_encode(
    x: torch.Tensor, fourier_scales: list = [-3, -2, -1, 0, 1, 2, 3], fourier_base: int = 3
):
    """Encode input tensor with Fourier features.
    Assmuption: input features are of shape (batch_size*seq_len, n_features)."""
    sin = [torch.sin(x / (fourier_base**n)) for n in fourier_scales]
    cos = [torch.cos(x / (fourier_base**n)) for n in fourier_scales]
    x = torch.cat(sin + cos, dim=-1)
    return x


def normalize01(
    x: torch.Tensor, normalization_stats: dict | None, variables_to_normalize: dict | None
):
    """Method maps all values into the same range between 0 and 1 while
    only using clipping for the bucket density."""
    x = x.clone()  # Avoid inplace operations for ONNX tracing
    for var, stats in normalization_stats.items():  # type: ignore
        # localPositionX, localPositionY, localPositionZ are normalized by max and min value
        if var == "localPositionX" or var == "localPositionY" or var == "localPositionZ":
            max_val = torch.tensor(stats["max"], dtype=torch.float32)
            min_val = torch.tensor(stats["min"], dtype=torch.float32)
            idx = variables_to_normalize[var]  # type: ignore
            x[:, idx] = (x[:, idx] - min_val) / (max_val - min_val)
        # id_stationIndex, driftR and neighbors are normalized by max value
        elif var == "id_stationIndex" or var == "driftR" or var == "neighbors":
            max_val = torch.tensor(stats["max"], dtype=torch.float32)
            idx = variables_to_normalize[var]  # type: ignore
            x[:, idx] = x[:, idx] / max_val
        # for relative layer no normalization is needed
        elif var == "relative_layer":
            pass
        # for density we devide by std and clip at 6 std
        elif var == "bucket_density":
            std = torch.tensor(stats["std"], dtype=torch.float32)  # type: ignore
            idx = variables_to_normalize[var]  # type: ignore
            x[:, idx] = torch.clip(x[:, idx], 0, 6 * std)
            x[:, idx] = x[:, idx] / std

    return x


def normalize_percentiles(
    x: torch.Tensor,
    normalization_stats: dict | None,
    variables_to_normalize: dict | None,
    variables_to_normalize_mean: dict | None,
    variables_to_normalize_max: dict | None,
):
    """Normalize input features based on precomputed statistics.
    Assmuption: input features are of shape (seq_len, n_features)."""
    for var, stats in normalization_stats.items():  # type: ignore

        mean = stats["mean"]
        std = stats["std"]
        q3 = stats["q3"]
        q1 = stats["q1"]
        max_val = stats["max"] if var == "driftR" else q3 + 1.5 * (q3 - q1)
        idx = variables_to_normalize[var]  # type: ignore

        if var in variables_to_normalize_mean:  # type: ignore
            x[:, idx] = torch.clip(x[:, idx], mean - 6 * std, mean + 6 * std)
            x[:, idx] = (x[:, idx] - mean) / std
        elif var in variables_to_normalize_max:  # type: ignore
            x[:, idx] = x[:, idx] / max_val
            x[:, idx] = torch.clip(x[:, idx], 0, 1)
    return x


class SinusoidalEmbedding(torch.nn.Module):
    """Scaled sinusoidal position embedding.
    https://github.com/DrHB/icecube-2nd-place/blob/main/src/models.py
    Args:
        dim (int): Embedding dimension.
        M (int): Maximum value of the input.
    """

    def __init__(self, dim=32, M=1000):
        super().__init__()
        assert (dim % 2) == 0
        self.scale = torch.nn.Parameter(torch.ones(1) * dim**-0.5)
        self.dim = dim
        self.M = torch.tensor(M)

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = torch.log(self.M) / half_dim
        emb = torch.exp(torch.arange(half_dim, device=device) * (-emb))
        emb = x[..., None] * emb[None, ...]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return torch.flatten(emb * self.scale, start_dim=1, end_dim=2)
