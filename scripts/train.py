"""
Training script for PhysDT-LLM.

Each run trains a single model for ONE station and ONE prediction horizon.
The checkpoint filename encodes both station and horizon for traceability.

Usage:
    python scripts/train.py --config configs/default.yaml --station XCS --pred_len 96

To train all station-horizon combinations:
    for station in XCS LHT ZFD XMD LYG LSI SSN DCN NJI BSG XMN DSN ZLG; do
        for h in 24 48 96 168 240; do
            python scripts/train.py --config configs/default.yaml \
                --station $station --pred_len $h
        done
    done
"""

import os
import sys
import argparse
import logging

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.physdt_llm import PhysDTLLM
from models.losses import PhysDTLoss, PhysicsConstraintLoss
from utils.data_loader import load_station_data, create_dataloaders
from utils.tools import set_seed, load_config, save_checkpoint, EarlyStopping

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train PhysDT-LLM")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--station", type=str, required=True)
    parser.add_argument("--pred_len", type=int, required=True,
                        help="Prediction horizon in hours")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip):
    model.train()
    total_loss, n = 0.0, 0
    for x, y, w in loader:
        x, y, w = x.to(device), y.to(device), w.to(device)
        optimizer.zero_grad()
        y_pred = model(x)
        losses = criterion(y_pred, y, w)
        losses["total"].backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += losses["total"].item()
        n += 1
    return total_loss / max(n, 1)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    for x, y, w in loader:
        x, y, w = x.to(device), y.to(device), w.to(device)
        losses = criterion(model(x), y, w)
        total_loss += losses["total"].item()
        n += 1
    return total_loss / max(n, 1)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    seed = args.seed or cfg["training"]["seed"]
    set_seed(seed)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device} | Station: {args.station} | "
                f"Horizon: {args.pred_len}h | Seed: {seed}")

    data = load_station_data(cfg["data"]["data_dir"], args.station,
                             cfg["data"]["target_col"], cfg["data"]["driver_cols"])
    logger.info(f"Data shape: {data.shape}")

    train_end = int(len(data) * cfg["data"]["train_ratio"])
    k_s = PhysicsConstraintLoss.calibrate_k(
        data[:train_end, 0], data[:train_end, 1],
        cfg["loss"]["k_percentile"], cfg["loss"]["k_wind_threshold"])
    logger.info(f"k_s = {k_s:.4f}")

    train_loader, val_loader, _ = create_dataloaders(
        data, cfg["model"]["seq_len"], args.pred_len,
        cfg["data"]["train_ratio"], cfg["data"]["val_ratio"],
        cfg["training"]["batch_size"], cfg["training"]["num_workers"])

    model = PhysDTLLM(
        seq_len=cfg["model"]["seq_len"], pred_len=args.pred_len,
        num_vars=cfg["model"]["num_variables"], num_drivers=cfg["model"]["num_drivers"],
        patch_len=cfg["model"]["patch_len"], patch_stride=cfg["model"]["patch_stride"],
        d_model=cfg["model"]["d_model"], n_heads=cfg["model"]["n_heads"],
        lora_rank=cfg["model"]["lora_rank"], lora_alpha=cfg["model"]["lora_alpha"],
        dropout=cfg["model"]["dropout"], gpt2_name=cfg["model"]["backbone"],
        conv_kernel=cfg["model"]["causal_conv_kernel"],
    ).to(device)

    params = model.count_parameters()
    logger.info(f"Params: total={params['total_M']:.2f}M, "
                f"trainable={params['trainable_M']:.2f}M ({params['trainable_pct']:.1f}%)")

    criterion = PhysDTLoss(cfg["loss"]["lambda_pcc"], cfg["loss"]["eta_phy"], k_s)
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                      lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])
    early_stop = EarlyStopping(patience=cfg["training"]["patience"])

    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = os.path.join("checkpoints", f"{args.station}_H{args.pred_len}_best.pt")
    best_val = float("inf")

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        t_loss = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                 cfg["training"]["gradient_clip"])
        v_loss = validate(model, val_loader, criterion, device)
        scheduler.step()
        logger.info(f"Epoch {epoch:3d} | Train: {t_loss:.4f} | Val: {v_loss:.4f}")
        if v_loss < best_val:
            best_val = v_loss
            save_checkpoint(model, optimizer, epoch, v_loss, ckpt_path)
            logger.info(f"  -> Saved: {ckpt_path}")
        if early_stop.step(v_loss):
            logger.info(f"Early stopping at epoch {epoch}")
            break

    logger.info(f"Done. Best val_loss: {best_val:.4f} | Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
