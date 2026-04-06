"""
Evaluation script for PhysDT-LLM.

Usage:
    python scripts/evaluate.py --config configs/default.yaml \
        --station XCS --pred_len 96 --checkpoint checkpoints/XCS_H96_best.pt
"""

import os, sys, argparse, logging
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.physdt_llm import PhysDTLLM
from utils.data_loader import load_station_data, create_dataloaders
from utils.metrics import compute_all_metrics
from utils.tools import set_seed, load_config, load_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate PhysDT-LLM")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--station", type=str, required=True)
    p.add_argument("--pred_len", type=int, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def run_inference(model, loader, pred_len, device):
    model.eval()
    all_preds, all_trues = [], []
    for x, y, _ in loader:
        x = x.to(device)
        y_pred = model(x)
        h = min(pred_len, y_pred.shape[1], y.shape[1])
        all_preds.append(y_pred[:, :h].cpu().numpy())
        all_trues.append(y[:, :h].numpy())
    return np.concatenate(all_preds, 0), np.concatenate(all_trues, 0)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["training"]["seed"])
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    data = load_station_data(
        cfg["data"]["data_dir"], args.station,
        cfg["data"]["target_col"], cfg["data"]["driver_cols"])

    model = PhysDTLLM(
        seq_len=cfg["model"]["seq_len"], pred_len=args.pred_len,
        num_vars=cfg["model"]["num_variables"],
        num_drivers=cfg["model"]["num_drivers"],
        patch_len=cfg["model"]["patch_len"],
        patch_stride=cfg["model"]["patch_stride"],
        d_model=cfg["model"]["d_model"], n_heads=cfg["model"]["n_heads"],
        lora_rank=cfg["model"]["lora_rank"],
        lora_alpha=cfg["model"]["lora_alpha"],
        dropout=cfg["model"]["dropout"],
        gpt2_name=cfg["model"]["backbone"],
        conv_kernel=cfg["model"]["causal_conv_kernel"],
    ).to(device)

    load_checkpoint(model, args.checkpoint, device=device)

    _, _, test_loader = create_dataloaders(
        data, cfg["model"]["seq_len"], args.pred_len,
        cfg["data"]["train_ratio"], cfg["data"]["val_ratio"],
        cfg["training"]["batch_size"], cfg["training"]["num_workers"])

    preds, trues = run_inference(model, test_loader, args.pred_len, device)
    m = compute_all_metrics(trues.flatten(), preds.flatten())

    logger.info(f"Station={args.station} H={args.pred_len}h")
    for k, v in m.items():
        logger.info(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
