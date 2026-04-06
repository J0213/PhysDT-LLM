"""
Prompt-Guided Cross-Modal Semantic Conditioning Module (Section 3.4)

Design note on caching:
  Only the frozen GPT-2 pooled output (_prompt_pooled_cache) is cached.
  The trainable text_proj is applied on every forward pass so that its
  gradients flow normally during back-propagation.
"""

import torch
import torch.nn as nn
import math
from transformers import GPT2Model, GPT2Tokenizer

DOMAIN_PROMPTS = [
    "Wind stress transfers momentum to the ocean surface, generating "
    "short-period wind waves whose height grows with wind speed and "
    "fetch distance.",
    "Under sustained wind forcing, wave height approaches a fully "
    "developed equilibrium state proportional to the square of wind speed.",
    "Swell waves propagate away from the generation area with decreasing "
    "frequency dispersion, maintaining long periods and low steepness "
    "over large distances.",
    "Wave energy dissipates through whitecapping, bottom friction in "
    "shallow waters, and turbulent interactions with opposing currents.",
    "Rapid atmospheric pressure drops associated with cyclonic systems "
    "intensify surface wind fields and accelerate wave growth.",
    "Abrupt changes in wind direction cause cross-sea conditions where "
    "newly generated wind waves interact with pre-existing swell from "
    "different directions.",
    "Monsoon seasonal transitions modulate the dominant wave regime, "
    "shifting between locally generated wind seas and remotely "
    "generated swells.",
    "Nonlinear wave-wave interactions redistribute spectral energy from "
    "the peak frequency toward both higher and lower frequencies.",
]


class KnowledgeInjectionModule(nn.Module):
    def __init__(self, d_model=768, n_heads=12, gpt2_name="gpt2",
                 dropout=0.1, freeze_gpt2=True):
        super().__init__()
        self.d_model = d_model
        self.gpt2 = GPT2Model.from_pretrained(gpt2_name)
        self.tokenizer = GPT2Tokenizer.from_pretrained(gpt2_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if freeze_gpt2:
            for param in self.gpt2.parameters():
                param.requires_grad = False

        gpt2_dim = self.gpt2.config.n_embd
        self.text_proj = nn.Linear(gpt2_dim, d_model)
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = math.sqrt(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self._prompt_pooled_cache = None  # cache frozen part only

    def _encode_prompts(self, device):
        if self._prompt_pooled_cache is None:
            encoded = self.tokenizer(
                DOMAIN_PROMPTS, return_tensors="pt", padding=True,
                truncation=True, max_length=64,
            ).to(device)
            with torch.no_grad():
                outputs = self.gpt2(**encoded)
                hidden = outputs.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            self._prompt_pooled_cache = pooled.detach().cpu()
        pooled = self._prompt_pooled_cache.to(device)
        return self.text_proj(pooled).unsqueeze(0)  # trainable, fresh each call

    def forward(self, H_encoded):
        B, N, D = H_encoded.shape
        K_text = self._encode_prompts(H_encoded.device).expand(B, -1, -1)
        M = K_text.shape[1]
        Q = self.W_Q(H_encoded)
        K = self.W_K(K_text)
        V = self.W_V(K_text)
        Q = Q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = self.dropout(torch.softmax(attn_scores, dim=-1))
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, N, D)
        attn_output = self.out_proj(attn_output)
        return self.norm(H_encoded + self.dropout(attn_output))

    def get_attention_weights(self, H_encoded):
        B, N, D = H_encoded.shape
        K_text = self._encode_prompts(H_encoded.device).expand(B, -1, -1)
        M = K_text.shape[1]
        Q = self.W_Q(H_encoded).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.W_K(K_text).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        return torch.softmax(torch.matmul(Q, K.transpose(-2, -1)) / self.scale, dim=-1)
