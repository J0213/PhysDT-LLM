"""
Dual-Tower Spatio-Temporal Encoder (Section 3.3)

Parallel architecture that decomposes wave dynamics into:
  - Time Tower:  causal conv1d + multi-head self-attention  [Eq. 7-8]
  - Frequency Tower: FFT -> learnable gating -> iFFT        [Eq. 9]
  - Concatenation for final representation                   [Eq. 10]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CausalConv1d(nn.Module):
    """Causal convolution that preserves temporal ordering.

    Applies left-padding so that the output at time t depends only on
    inputs at times <= t.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.padding = kernel_size - 1
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, D, N) — batch, channels, sequence
        Returns:
            (B, D, N) causally convolved features
        """
        x = F.pad(x, (self.padding, 0))
        return self.conv(x)


class TimeTower(nn.Module):
    """Time-domain branch for transient wind-driven dynamics (Eq. 7-8).

    Architecture:
        CausalConv1d -> LayerNorm -> MultiHeadSelfAttention -> Residual
    """

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.causal_conv = CausalConv1d(d_model, d_model, kernel_size)
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) input features
        Returns:
            H_time: (B, N, D) time-domain features
        """
        # Causal convolution (Eq. 7): H_local = CausalConv1d(H_in)
        # Conv1d expects (B, D, N)
        H_local = self.causal_conv(x.transpose(1, 2)).transpose(1, 2)

        # Self-attention with residual (Eq. 8):
        # H_time = Attention(LayerNorm(H_local)) + H_local
        normed = self.norm(H_local)
        attn_out, _ = self.attn(normed, normed, normed)
        H_time = self.dropout(attn_out) + H_local

        return H_time


class FrequencyTower(nn.Module):
    """Frequency-domain branch for swell periodic features (Eq. 9).

    Architecture:
        FFT -> Hadamard product with learnable W_freq -> iFFT -> Residual

    The learnable complex weight matrix acts as a frequency gating
    mechanism that amplifies dominant wave periods and suppresses
    high-frequency noise.
    """

    def __init__(self, d_model: int = 768, seq_len: int = 12):
        super().__init__()
        # Number of frequency bins after rFFT
        self.n_freq = seq_len // 2 + 1
        # Learnable complex gating weights (real and imaginary parts)
        self.W_freq_real = nn.Parameter(torch.ones(self.n_freq, d_model))
        self.W_freq_imag = nn.Parameter(torch.zeros(self.n_freq, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) input features
        Returns:
            H_freq: (B, N, D) frequency-domain features
        """
        # FFT along the sequence (patch) dimension
        X_fft = torch.fft.rfft(x, dim=1)  # (B, n_freq, D) complex

        # Learnable complex gating (Hadamard product)
        W_complex = torch.complex(self.W_freq_real, self.W_freq_imag)
        X_filtered = X_fft * W_complex  # element-wise complex multiply

        # Inverse FFT back to time domain
        H_filtered = torch.fft.irfft(X_filtered, n=x.shape[1], dim=1)

        # Residual connection (Eq. 9)
        H_freq = H_filtered + x

        return H_freq


class DualTowerEncoder(nn.Module):
    """Dual-Tower Spatio-Temporal Encoder (Section 3.3).

    Processes input features in parallel time and frequency domains,
    then concatenates the outputs (Eq. 10).

    Args:
        d_model:     Hidden dimension
        n_heads:     Number of attention heads for time tower
        kernel_size: Causal convolution kernel size
        seq_len:     Number of patches (sequence length for freq tower)
        dropout:     Dropout rate
    """

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        kernel_size: int = 3,
        seq_len: int = 12,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.time_tower = TimeTower(d_model, n_heads, kernel_size, dropout)
        self.freq_tower = FrequencyTower(d_model, seq_len)

        # After concatenation, project back to d_model
        self.concat_proj = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) input embeddings from tokenizer
        Returns:
            H_encoded: (B, N, D) encoded spatio-temporal features
        """
        # Parallel processing
        H_time = self.time_tower(x)   # (B, N, D)
        H_freq = self.freq_tower(x)   # (B, N, D)

        # Concatenation and projection (Eq. 10)
        H_cat = torch.cat([H_time, H_freq], dim=-1)  # (B, N, 2D)
        H_encoded = self.concat_proj(H_cat)           # (B, N, D)

        return H_encoded
