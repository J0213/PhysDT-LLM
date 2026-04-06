# PhysDT-LLM

**Bridging the Numerical-Theoretical Gap in Ocean Wave Forecasting via Physics-Aware Knowledge Retrieval**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

PhysDT-LLM is a physics-aware time-series large language model framework for significant wave height (SWH) forecasting. It integrates oceanographic domain knowledge into a frozen GPT-2 backbone via cross-modal attention, achieving improved physical consistency and forecasting accuracy.

**Key components:**
- **Physics-Aware Tokenization**: Dual-channel embedding that disentangles meteorological drivers from target wave variables
- **Dual-Tower Spatio-Temporal Encoder**: Parallel time-domain (causal convolution + self-attention) and frequency-domain (FFT gating) branches
- **Prompt-Guided Semantic Conditioning**: Cross-attention mechanism fusing frozen GPT-2 semantic features with numerical time-series representations
- **LoRA-Adapted Generative Backbone**: Parameter-efficient fine-tuning of GPT-2 for wave height sequence generation
- **Hybrid Loss Function**: MSE + PCC trend loss + conditional physics regularization

## Prerequisites

- Python >= 3.8
- PyTorch >= 2.0
- **`transformers` library** (required for GPT-2 backbone; the first run will download ~500MB of GPT-2 weights from HuggingFace)
- CUDA-capable GPU recommended (tested on NVIDIA RTX 4090)

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/PhysDT-LLM.git
cd PhysDT-LLM
pip install -r requirements.txt
```

> **Note:** On first run, the model will automatically download GPT-2 weights from HuggingFace Hub. Ensure internet access is available, or pre-download using:
> ```bash
> python -c "from transformers import GPT2Model; GPT2Model.from_pretrained('gpt2')"
> ```

## Project Structure

```
PhysDT-LLM/
├── README.md
├── requirements.txt
├── LICENSE
├── configs/
│   └── default.yaml              # All hyperparameters
├── models/
│   ├── __init__.py                # Lazy imports (no heavy deps at package level)
│   ├── physdt_llm.py              # Main model (assembles all modules)
│   ├── tokenizer.py               # Section 3.2: RevIN + Patching + Dual-channel
│   ├── dual_tower.py              # Section 3.3: Time Tower + Frequency Tower
│   ├── knowledge_injection.py     # Section 3.4: Prompt-guided semantic conditioning
│   ├── backbone.py                # Section 3.5.1: LoRA-adapted GPT-2
│   └── losses.py                  # Section 3.5.2: MSE + PCC + Physics loss
├── utils/
│   ├── data_loader.py             # Dataset and DataLoader
│   ├── metrics.py                 # MSE, MAE, RMSE, R², PCC
│   └── tools.py                   # Seed, checkpoints, early stopping
├── scripts/
│   ├── train.py                   # Training (one station + one horizon per run)
│   ├── evaluate.py                # Evaluation (one checkpoint per run)
│   └── preprocess.py              # Raw NMDCNS data → clean CSV
├── data/
│   └── README.md                  # Data source and download instructions
├── checkpoints/                   # Saved model weights
└── logs/
```

## Quick Start

### 1. Data Preparation

Place raw station `.txt` files in `data/raw/`, then run:

```bash
python scripts/preprocess.py \
    --data_dir data/raw/ \
    --output_dir data/processed/ \
    --start_date 2021-08-01 \
    --end_date 2025-08-01
```

See [`data/README.md`](data/README.md) for download instructions.

### 2. Training

**Each run trains one model for one station and one prediction horizon:**

```bash
python scripts/train.py \
    --config configs/default.yaml \
    --station XCS \
    --pred_len 96
```

This saves the checkpoint as `checkpoints/XCS_H96_best.pt`.

To train all station-horizon combinations:

```bash
for station in XCS LHT ZFD XMD LYG LSI SSN DCN NJI BSG XMN DSN ZLG; do
    for h in 24 48 96 168 240; do
        python scripts/train.py \
            --config configs/default.yaml \
            --station $station \
            --pred_len $h
    done
done
```

### 3. Evaluation

**Each run evaluates one checkpoint (must match the horizon it was trained with):**

```bash
python scripts/evaluate.py \
    --config configs/default.yaml \
    --station XCS \
    --pred_len 96 \
    --checkpoint checkpoints/XCS_H96_best.pt
```

## Important Design Decisions

- **One model per station per horizon.** The output projection layer has a fixed size matching `pred_len`, so a checkpoint trained with `--pred_len 96` cannot be used for `--pred_len 168`.
- **Prompt embeddings are cached efficiently.** The frozen GPT-2 encodes prompts once; the trainable projection (`text_proj`) is applied every forward pass to maintain gradient flow.
- **LoRA is injected into both `c_attn` and `c_proj`** in every GPT-2 attention layer, matching the paper's description.

## Configuration

Key parameters in `configs/default.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `seq_len` | 96 | Look-back window (hours) |
| `patch_len` | 16 | Patch length |
| `patch_stride` | 8 | Patch stride |
| `d_model` | 768 | Hidden dimension (GPT-2) |
| `lora_rank` | 8 | LoRA rank |
| `lambda_pcc` | 0.5 | PCC loss weight |
| `eta_phy` | 0.1 | Physics constraint weight |
| `lr` | 1e-4 | Learning rate |
| `batch_size` | 32 | Batch size |
| `patience` | 10 | Early stopping patience |

## Citation

```bibtex
@article{jiang2025physdt,
  title={PhysDT-LLM: Bridging the Numerical-Theoretical Gap in Ocean Wave
         Forecasting via Physics-Aware Knowledge Retrieval},
  author={Jiang, Wentao and Li, Hongbo and Zhao, Ming},
  journal={Expert Systems with Applications},
  year={2025}
}
```

## License

MIT License - see [LICENSE](LICENSE).
