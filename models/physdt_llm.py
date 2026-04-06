"""
PhysDT-LLM: Physics-Aware Dual-Tower Large Language Model

Main model class that assembles all sub-modules:
  1. PhysicsAwareTokenizer  (Section 3.2)
  2. DualTowerEncoder       (Section 3.3)
  3. KnowledgeInjectionModule (Section 3.4)
  4. LoRAGenerativeBackbone (Section 3.5)
"""

import torch
import torch.nn as nn


class PhysDTLLM(nn.Module):
    """PhysDT-LLM end-to-end forecasting model.

    Pipeline:
        raw input (B, L, M)
          -> PhysicsAwareTokenizer -> E_in (B, N, D)
          -> DualTowerEncoder     -> H_encoded (B, N, D)
          -> KnowledgeInjection   -> H_aligned (B, N, D)
          -> LoRABackbone         -> Y_hat (B, H)
          -> RevIN denorm         -> Y_hat_raw (B, H)

    Args:
        seq_len:      Look-back window length L
        pred_len:     Prediction horizon H
        num_vars:     Total input variables M
        num_drivers:  Number of physical driver variables
        patch_len:    Patch length P
        patch_stride: Patch stride S
        d_model:      Hidden dimension D
        n_heads:      Attention heads
        lora_rank:    LoRA rank r
        lora_alpha:   LoRA scaling
        dropout:      Dropout rate
        gpt2_name:    HuggingFace GPT-2 identifier
        conv_kernel:  Causal convolution kernel size
    """

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 96,
        num_vars: int = 5,
        num_drivers: int = 4,
        patch_len: int = 16,
        patch_stride: int = 8,
        d_model: int = 768,
        n_heads: int = 12,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        dropout: float = 0.1,
        gpt2_name: str = "gpt2",
        conv_kernel: int = 3,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_vars = num_vars

        # Module 1: Physics-Aware Tokenization (Section 3.2)
        from .tokenizer import PhysicsAwareTokenizer

        self.tokenizer = PhysicsAwareTokenizer(
            seq_len=seq_len,
            num_vars=num_vars,
            num_drivers=num_drivers,
            patch_len=patch_len,
            patch_stride=patch_stride,
            d_model=d_model,
            dropout=dropout,
        )
        num_patches = self.tokenizer.num_patches

        # Module 2: Dual-Tower Encoder (Section 3.3)
        from .dual_tower import DualTowerEncoder

        self.dual_tower = DualTowerEncoder(
            d_model=d_model,
            n_heads=n_heads,
            kernel_size=conv_kernel,
            seq_len=num_patches,
            dropout=dropout,
        )

        # Module 3: Knowledge Injection (Section 3.4)
        from .knowledge_injection import KnowledgeInjectionModule

        self.knowledge_injection = KnowledgeInjectionModule(
            d_model=d_model,
            n_heads=n_heads,
            gpt2_name=gpt2_name,
            dropout=dropout,
            freeze_gpt2=True,
        )

        # Module 4: LoRA Generative Backbone (Section 3.5)
        from .backbone import LoRAGenerativeBackbone

        self.backbone = LoRAGenerativeBackbone(
            gpt2_name=gpt2_name,
            d_model=d_model,
            pred_len=pred_len,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )

    def forward(
        self,
        x: torch.Tensor,
        driver_indices: list = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, M) raw multivariate input
               Column 0: SWH (target)
               Columns 1..M-1: physical drivers
            driver_indices: indices of driver columns (default: 1..num_drivers)
        Returns:
            Y_hat: (B, H) predicted SWH in original scale
        """
        # Step 1: Physics-Aware Tokenization
        E_in, revin = self.tokenizer(x, driver_indices)  # (B, N, D)

        # Step 2: Dual-Tower Encoding
        H_encoded = self.dual_tower(E_in)                # (B, N, D)

        # Step 3: Knowledge Injection
        H_aligned = self.knowledge_injection(H_encoded)  # (B, N, D)

        # Step 4: LoRA Backbone Generation
        Y_hat = self.backbone(H_aligned)                 # (B, H)

        # Step 5: RevIN de-normalization (target channel only)
        # Expand to match RevIN expected shape, then extract channel 0
        Y_hat_expanded = Y_hat.unsqueeze(-1)             # (B, H, 1)
        # We need to de-normalize using saved stats from channel 0
        mean_0 = revin._mean[:, :, 0:1]                  # (B, 1, 1)
        std_0 = revin._std[:, :, 0:1]                    # (B, 1, 1)
        if revin.affine:
            Y_hat_denorm = (Y_hat_expanded - revin.beta[0]) / revin.gamma[0]
            Y_hat_denorm = Y_hat_denorm * std_0 + mean_0
        else:
            Y_hat_denorm = Y_hat_expanded * std_0 + mean_0

        return Y_hat_denorm.squeeze(-1)                  # (B, H)

    def get_attention_map(self, x: torch.Tensor) -> torch.Tensor:
        """Extract cross-modal attention weights for interpretability.

        Returns:
            attn_weights: (B, n_heads, N, num_prompts)
        """
        E_in, _ = self.tokenizer(x)
        H_encoded = self.dual_tower(E_in)
        return self.knowledge_injection.get_attention_weights(H_encoded)

    def count_parameters(self) -> dict:
        """Summarize parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_M": total / 1e6,
            "trainable_M": trainable / 1e6,
            "frozen_M": (total - trainable) / 1e6,
            "trainable_pct": 100.0 * trainable / total,
        }
