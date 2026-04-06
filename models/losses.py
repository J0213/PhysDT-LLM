"""
Physically-Consistent Hybrid Loss Function (Section 3.5.2)

Implements:
  - L_MSE:  Numerical fidelity                     [Eq. 15]
  - L_PCC:  Trend consistency via Pearson corr.     [Eq. 16]
  - L_phy:  Conditional dynamics regularization     [Eq. 17]
  - L_total = L_MSE + λ·L_PCC + η·L_phy            [Eq. 18]

The physics constraint uses station-specific k_s calibrated per Eq. 18
(99th percentile of H_s / U_10^2 for wind > 5 m/s on training data).
"""

import torch
import torch.nn as nn
import numpy as np


class MSELoss(nn.Module):
    """Standard Mean Squared Error (Eq. 15)."""

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return torch.mean((y_pred - y_true) ** 2)


class PCCLoss(nn.Module):
    """Pearson Correlation Coefficient Loss (Eq. 16).

    L_PCC = 1 - Cov(Y, Y_hat) / (σ_Y · σ_Y_hat)

    Maximizes linear correlation between predicted and observed trends.
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Args:
            y_pred: (B, H) predictions
            y_true: (B, H) ground truth
        Returns:
            loss: scalar, 1 - mean PCC across batch
        """
        # Center the sequences
        pred_mean = y_pred.mean(dim=1, keepdim=True)
        true_mean = y_true.mean(dim=1, keepdim=True)
        pred_c = y_pred - pred_mean
        true_c = y_true - true_mean

        # Covariance and standard deviations
        cov = (pred_c * true_c).sum(dim=1)
        std_pred = torch.sqrt((pred_c ** 2).sum(dim=1) + self.eps)
        std_true = torch.sqrt((true_c ** 2).sum(dim=1) + self.eps)

        pcc = cov / (std_pred * std_true)
        loss = 1.0 - pcc.mean()
        return loss


class PhysicsConstraintLoss(nn.Module):
    """Conditional Dynamics Regularization (Eq. 17).

    L_phy = (1/H) Σ max(0, y_hat_i - k_s · z_wind_i²)²

    Penalizes predictions exceeding the station-specific wind-wave
    growth envelope. k_s is calibrated per station (Eq. 18).

    Args:
        k_s: Station-specific scaling coefficient.
             If None, uses a default conservative value of 0.05.
    """

    def __init__(self, k_s: float = 0.05):
        super().__init__()
        self.k_s = k_s

    def forward(
        self, y_pred: torch.Tensor, wind_speed: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            y_pred:     (B, H) predicted SWH
            wind_speed: (B, H) wind speed values at forecast steps
        Returns:
            loss: scalar physics violation penalty
        """
        upper_bound = self.k_s * (wind_speed ** 2)
        violation = torch.clamp(y_pred - upper_bound, min=0.0)
        loss = torch.mean(violation ** 2)
        return loss

    @staticmethod
    def calibrate_k(
        swh: np.ndarray,
        wind_speed: np.ndarray,
        percentile: int = 99,
        wind_threshold: float = 5.0,
    ) -> float:
        """Calibrate station-specific k_s from training data (Eq. 18).

        k_s = P_99(H_s / U_10² | U_10 > threshold, training set)

        Args:
            swh:            Array of observed SWH values
            wind_speed:     Array of observed wind speed values
            percentile:     Percentile for upper bound (default 99)
            wind_threshold: Minimum wind speed to include (m/s)
        Returns:
            k_s: Calibrated coefficient
        """
        mask = wind_speed > wind_threshold
        if mask.sum() < 10:
            # Insufficient strong-wind samples; use conservative default
            return 0.05

        ratio = swh[mask] / (wind_speed[mask] ** 2)
        # Remove infinities and NaN
        ratio = ratio[np.isfinite(ratio)]
        if len(ratio) == 0:
            return 0.05

        k_s = float(np.percentile(ratio, percentile))
        return k_s


class PhysDTLoss(nn.Module):
    """Combined loss: L_total = L_MSE + λ·L_PCC + η·L_phy  (Eq. 18).

    Args:
        lambda_pcc: Weight for PCC loss (default 0.5)
        eta_phy:    Weight for physics constraint (default 0.1)
        k_s:        Station-specific physics coefficient
    """

    def __init__(
        self,
        lambda_pcc: float = 0.5,
        eta_phy: float = 0.1,
        k_s: float = 0.05,
    ):
        super().__init__()
        self.mse_loss = MSELoss()
        self.pcc_loss = PCCLoss()
        self.phy_loss = PhysicsConstraintLoss(k_s)
        self.lambda_pcc = lambda_pcc
        self.eta_phy = eta_phy

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        wind_speed: torch.Tensor = None,
    ) -> dict:
        """
        Args:
            y_pred:     (B, H) predictions
            y_true:     (B, H) ground truth
            wind_speed: (B, H) wind speed at forecast steps (optional)
        Returns:
            dict with 'total', 'mse', 'pcc', 'phy' loss values
        """
        l_mse = self.mse_loss(y_pred, y_true)
        l_pcc = self.pcc_loss(y_pred, y_true)

        if wind_speed is not None:
            l_phy = self.phy_loss(y_pred, wind_speed)
        else:
            l_phy = torch.tensor(0.0, device=y_pred.device)

        total = l_mse + self.lambda_pcc * l_pcc + self.eta_phy * l_phy

        return {
            "total": total,
            "mse": l_mse.detach(),
            "pcc": l_pcc.detach(),
            "phy": l_phy.detach(),
        }
