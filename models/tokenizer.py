"""
Physics-Aware Tokenization Module (Section 3.2)

Implements:
  - RevIN (Reversible Instance Normalization)  [Eq. 2]
  - Sliding-window patching                    [Eq. 3]
  - Dual-channel feature extraction            [Eq. 4-6]
    * Global branch:  all variables -> E_global
    * Physical branch: driver subset -> E_phys
"""

import torch
import torch.nn as nn
import math


class RevIN(nn.Module):
    """Reversible Instance Normalization (Eq. 2).

    Normalizes each variable channel independently per input instance,
    with learnable affine parameters. At inference the statistics are
    computed from the current look-back window only — no data leakage.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(num_features))
            self.beta = nn.Parameter(torch.zeros(num_features))
        self._mean = None
        self._std = None

    def forward(self, x: torch.Tensor, mode: str = "norm") -> torch.Tensor:
        """
        Args:
            x: (B, L, M) — batch, sequence length, variables
            mode: 'norm' for forward normalization, 'denorm' for reversal
        """
        if mode == "norm":
            self._mean = x.mean(dim=1, keepdim=True).detach()
            self._std = (x.std(dim=1, keepdim=True) + self.eps).detach()
            x = (x - self._mean) / self._std
            if self.affine:
                x = x * self.gamma + self.beta
        elif mode == "denorm":
            if self.affine:
                x = (x - self.beta) / self.gamma
            x = x * self._std + self._mean
        return x


class PhysicsAwareTokenizer(nn.Module):
    """Physics-Aware Tokenization Strategy (Section 3.2).

    Converts raw multivariate time series into patch-level embeddings
    with explicit disentanglement of physical driving factors.

    Args:
        seq_len:     Look-back window length L
        num_vars:    Total number of input variables M (target + drivers)
        num_drivers: Number of physical driving variables
        patch_len:   Patch length P
        patch_stride: Patch stride S
        d_model:     Embedding dimension D
        dropout:     Dropout rate
    """

    def __init__(
        self,
        seq_len: int = 96,
        num_vars: int = 5,
        num_drivers: int = 4,
        patch_len: int = 16,
        patch_stride: int = 8,
        d_model: int = 768,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.num_vars = num_vars
        self.num_drivers = num_drivers
        self.patch_len = patch_len
        self.patch_stride = patch_stride
        self.d_model = d_model

        # RevIN for distribution alignment
        self.revin = RevIN(num_features=num_vars, affine=True)

        # Number of patches (Eq. 3)
        self.num_patches = (seq_len - patch_len) // patch_stride + 2

        # Pad sequence if necessary to produce exact num_patches
        self.pad_len = (
            (self.num_patches - 2) * patch_stride + patch_len - seq_len
        )

        # Global feature extraction (Eq. 4): all M variables
        self.global_proj = nn.Linear(patch_len * num_vars, d_model)

        # Physical feature extraction (Eq. 5): driver subset only
        self.phys_proj = nn.Linear(patch_len * num_drivers, d_model)

        # Learnable positional encoding (Eq. 6)
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches, d_model) * 0.02
        )

        self.dropout = nn.Dropout(dropout)

    def _create_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Segment normalized sequence into overlapping patches.

        Args:
            x: (B, L, M)
        Returns:
            patches: (B, N, P, M)
        """
        B, L, M = x.shape

        # Pad at the beginning to preserve temporal order
        if self.pad_len > 0:
            x = torch.nn.functional.pad(x, (0, 0, self.pad_len, 0), mode="replicate")

        # Unfold along time dimension
        # x shape after pad: (B, L+pad, M)
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.patch_stride)
        # patches: (B, N, M, P) -> transpose to (B, N, P, M)
        patches = patches.permute(0, 1, 3, 2)
        return patches

    def forward(
        self, x: torch.Tensor, driver_indices: list = None
    ) -> tuple:
        """
        Args:
            x: (B, L, M) raw multivariate input
            driver_indices: list of column indices for physical drivers.
                           If None, assumes columns 1..num_drivers are drivers
                           and column 0 is SWH.
        Returns:
            E_in:    (B, N, D) fused input embeddings
            revin:   RevIN module (for de-normalization at output)
        """
        if driver_indices is None:
            driver_indices = list(range(1, self.num_drivers + 1))

        # Step 1: RevIN normalization (Eq. 2)
        x_norm = self.revin(x, mode="norm")

        # Step 2: Patching (Eq. 3)
        patches = self._create_patches(x_norm)  # (B, N, P, M)
        B, N, P, M = patches.shape

        # Step 3a: Global feature extraction (Eq. 4)
        global_input = patches.reshape(B, N, P * M)
        E_global = self.global_proj(global_input)  # (B, N, D)

        # Step 3b: Physical feature extraction (Eq. 5)
        phys_patches = patches[:, :, :, driver_indices]  # (B, N, P, |phys|)
        phys_input = phys_patches.reshape(B, N, P * len(driver_indices))
        E_phys = self.phys_proj(phys_input)  # (B, N, D)

        # Step 4: Fusion + positional encoding (Eq. 6)
        E_in = (E_global + E_phys) + self.pos_embed[:, :N, :]
        E_in = self.dropout(E_in)

        return E_in, self.revin
