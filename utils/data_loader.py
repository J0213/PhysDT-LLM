"""
Dataset and DataLoader utilities for coastal station wave data.

Handles:
  - Loading preprocessed station CSVs
  - Sliding window sample generation
  - Chronological train/val/test splitting
  - Future wind speed extraction for physics loss
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class WaveDataset(Dataset):
    """Sliding-window dataset for wave height forecasting.

    Each sample consists of:
      - x: (L, M)  look-back window of M variables
      - y: (H,)    future SWH values
      - w: (H,)    future wind speed values (for physics loss)

    Args:
        data:       (T, M) array, columns = [swh, wind_speed, wind_dir, pressure, temp]
        seq_len:    Look-back window length L
        pred_len:   Prediction horizon H
        swh_col:    Index of SWH column (default 0)
        wind_col:   Index of wind speed column (default 1)
    """

    def __init__(
        self,
        data: np.ndarray,
        seq_len: int = 96,
        pred_len: int = 96,
        swh_col: int = 0,
        wind_col: int = 1,
    ):
        self.data = data.astype(np.float32)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.swh_col = swh_col
        self.wind_col = wind_col
        self.total_len = len(data) - seq_len - pred_len + 1

    def __len__(self):
        return max(0, self.total_len)

    def __getitem__(self, idx):
        s = idx
        e = s + self.seq_len
        # Input: all variables over look-back window
        x = self.data[s:e, :]                          # (L, M)
        # Target: SWH over prediction horizon
        y = self.data[e : e + self.pred_len, self.swh_col]  # (H,)
        # Future wind speed for physics loss
        w = self.data[e : e + self.pred_len, self.wind_col]  # (H,)

        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(w),
        )


def load_station_data(
    data_dir: str,
    station: str,
    target_col: str = "swh",
    driver_cols: list = None,
) -> np.ndarray:
    """Load preprocessed CSV for a single station.

    Expected CSV columns: datetime, swh, wind_speed, wind_dir, pressure, air_temp

    Returns:
        data: (T, M) numpy array with columns ordered as
              [swh, wind_speed, wind_dir, pressure, air_temp]
    """
    if driver_cols is None:
        driver_cols = ["wind_speed", "wind_dir", "pressure", "air_temp"]

    filepath = os.path.join(data_dir, f"{station}.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Station data not found: {filepath}")

    df = pd.read_csv(filepath, parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    cols = [target_col] + driver_cols
    data = df[cols].values.astype(np.float32)

    return data


def create_dataloaders(
    data: np.ndarray,
    seq_len: int = 96,
    pred_len: int = 96,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    batch_size: int = 32,
    num_workers: int = 4,
) -> tuple:
    """Create chronological train/val/test DataLoaders.

    Args:
        data:        (T, M) array
        seq_len:     Look-back window
        pred_len:    Prediction horizon
        train_ratio: Fraction for training
        val_ratio:   Fraction for validation
        batch_size:  Batch size
        num_workers: DataLoader workers
    Returns:
        (train_loader, val_loader, test_loader)
    """
    T = len(data)
    train_end = int(T * train_ratio)
    val_end = int(T * (train_ratio + val_ratio))

    train_data = data[:train_end]
    val_data = data[train_end - seq_len : val_end]  # overlap for continuity
    test_data = data[val_end - seq_len :]

    train_set = WaveDataset(train_data, seq_len, pred_len)
    val_set = WaveDataset(val_data, seq_len, pred_len)
    test_set = WaveDataset(test_data, seq_len, pred_len)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, test_loader
