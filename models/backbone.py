"""
Physically-Aligned Generative Backbone with LoRA (Section 3.5.1)

LoRA is injected into both c_attn (Q/K/V) and c_proj (output projection)
of every GPT-2 attention block, matching the paper description.
"""

import torch
import torch.nn as nn
import math
from transformers import GPT2Model
from transformers.pytorch_utils import Conv1D


class LoRALinear(nn.Module):
    """Linear layer with Low-Rank Adaptation bypass (Eq. 14)."""

    def __init__(self, in_features, out_features, original_weight, original_bias,
                 rank=8, alpha=16.0, dropout=0.05):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Frozen original weight and bias
        self.register_buffer("weight_frozen", original_weight.detach().clone())
        if original_bias is not None:
            self.register_buffer("bias_frozen", original_bias.detach().clone())
        else:
            self.bias_frozen = None

        # Trainable low-rank matrices
        self.A = nn.Parameter(torch.randn(rank, in_features) * (1.0 / math.sqrt(rank)))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Frozen linear path
        h = torch.nn.functional.linear(x, self.weight_frozen, self.bias_frozen)
        # LoRA bypass
        lora_out = self.dropout(x) @ self.A.T @ self.B.T * self.scaling
        return h + lora_out


def _convert_conv1d(conv1d_module):
    """Extract weight/bias from HuggingFace Conv1D in standard (out, in) layout."""
    # Conv1D stores weight as (in_features, out_features), opposite to nn.Linear
    w = conv1d_module.weight.data  # (in, out)
    b = conv1d_module.bias.data if conv1d_module.bias is not None else None
    in_features = w.shape[0]
    out_features = w.shape[1]
    # Transpose to (out, in) for standard linear
    return in_features, out_features, w.T.contiguous(), b


def inject_lora(model, rank, alpha, dropout):
    """Inject LoRA into c_attn AND c_proj of every GPT-2 attention block."""
    for block in model.h:
        attn = block.attn

        # c_attn: projects input to Q, K, V concatenated
        if hasattr(attn, "c_attn") and isinstance(attn.c_attn, Conv1D):
            in_f, out_f, w, b = _convert_conv1d(attn.c_attn)
            attn.c_attn = LoRALinear(in_f, out_f, w, b, rank, alpha, dropout)

        # c_proj: projects attention output back
        if hasattr(attn, "c_proj") and isinstance(attn.c_proj, Conv1D):
            in_f, out_f, w, b = _convert_conv1d(attn.c_proj)
            attn.c_proj = LoRALinear(in_f, out_f, w, b, rank, alpha, dropout)


class LoRAGenerativeBackbone(nn.Module):
    """GPT-2 backbone with LoRA for wave height generation.

    Args:
        gpt2_name:    HuggingFace model name
        d_model:      Model dimension
        pred_len:     Prediction horizon H
        lora_rank:    LoRA rank r
        lora_alpha:   LoRA scaling
        lora_dropout: Dropout for LoRA path
    """

    def __init__(self, gpt2_name="gpt2", d_model=768, pred_len=96,
                 lora_rank=8, lora_alpha=16.0, lora_dropout=0.05):
        super().__init__()
        self.gpt2 = GPT2Model.from_pretrained(gpt2_name)

        # Freeze all, then inject LoRA (makes A, B trainable)
        for param in self.gpt2.parameters():
            param.requires_grad = False
        inject_lora(self.gpt2, lora_rank, lora_alpha, lora_dropout)

        self.output_proj = nn.Linear(d_model, pred_len)
        self.d_model = d_model
        self.pred_len = pred_len

    def forward(self, H_aligned):
        outputs = self.gpt2(inputs_embeds=H_aligned)
        last_hidden = outputs.last_hidden_state[:, -1, :]
        return self.output_proj(last_hidden)

    def count_trainable_params(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"total": total, "trainable": trainable,
                "frozen": total - trainable,
                "trainable_pct": 100.0 * trainable / total}
