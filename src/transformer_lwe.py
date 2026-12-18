"""Custom Angular-Embedding Encoder Transformer for LWE Grokking & Mechanistic Interpretability.

Faithful to Alfarano et al. (arXiv:2604.03903, Sec. 3 & Appendix D), implemented without
nn.TransformerEncoder / F.scaled_dot_product_attention so exact per-head attention weights,
intermediate hidden states, max-pool indices, position masks, and head ablations are directly
accessible for XAI probes (M1-M6).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomMultiHeadAttention(nn.Module):
    """Explicit multi-head self-attention exposing (B, H, n, n) attention weights and head ablation."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.scale = 1.0 / math.sqrt(float(self.d_k))

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        ablate_heads: Optional[List[int]] = None,
        ablate_mode: str = "zero",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, n, d = x.shape
        qkv = self.qkv_proj(x).view(B, n, 3, self.n_heads, self.d_k)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, n, d_k)
        k = qkv[:, :, 1].transpose(1, 2)  # (B, H, n, d_k)
        v = qkv[:, :, 2].transpose(1, 2)  # (B, H, n, d_k)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, n, n)
        attn = F.softmax(scores, dim=-1)
        attn_drop = self.dropout(attn)

        context = torch.matmul(attn_drop, v)  # (B, H, n, d_k)
        if ablate_heads:
            if ablate_mode == "zero":
                context = context.clone()
                context[:, ablate_heads, :, :] = 0.0
            elif ablate_mode == "mean":
                context = context.clone()
                for h_idx in ablate_heads:
                    context[:, h_idx, :, :] = context[:, h_idx, :, :].mean(dim=0, keepdim=True)
            else:
                raise ValueError(f"Unknown ablate_mode={ablate_mode!r}")

        out = context.transpose(1, 2).contiguous().view(B, n, d)
        return self.out_proj(out), attn


class CustomEncoderBlock(nn.Module):
    """Transformer encoder block with configurable Pre-LN / Post-LN and explicit attention output."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        activation: str = "gelu",
        dropout: float = 0.0,
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.norm_first = norm_first
        self.ln1 = nn.LayerNorm(d_model)
        self.mha = CustomMultiHeadAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)
        act_layer: nn.Module = nn.GELU() if activation.lower() == "gelu" else nn.ReLU()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            act_layer,
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(ffn_dim, d_model),
        )
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        ablate_heads: Optional[List[int]] = None,
        ablate_mode: str = "zero",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.norm_first:
            attn_out, attn_w = self.mha(self.ln1(x), ablate_heads=ablate_heads, ablate_mode=ablate_mode)
            x = x + self.resid_drop(attn_out)
            x = x + self.resid_drop(self.ffn(self.ln2(x)))
        else:
            attn_out, attn_w = self.mha(x, ablate_heads=ablate_heads, ablate_mode=ablate_mode)
            x = self.ln1(x + self.resid_drop(attn_out))
            x = self.ln2(x + self.resid_drop(self.ffn(x)))
        return x, attn_w


class LWETransformerEncoder(nn.Module):
    """Angular-embedding encoder Transformer predicting (cos(2*pi*b/q), sin(2*pi*b/q))."""

    def __init__(
        self,
        n: int,
        n_layers: int = 4,
        d_model: int = 256,
        n_heads: int = 4,
        ffn_dim: int = 1024,
        activation: str = "gelu",
        dropout: float = 0.0,
        use_cool_cruel_emb: bool = True,
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.n = int(n)
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.ffn_dim = int(ffn_dim)
        self.use_cool_cruel_emb = bool(use_cool_cruel_emb)
        self.norm_first = bool(norm_first)

        self.ang_proj = nn.Linear(2, d_model)
        self.pos_emb = nn.Embedding(self.n, d_model)
        self.cc_emb = nn.Embedding(2, d_model) if self.use_cool_cruel_emb else None

        self.layers = nn.ModuleList(
            [
                CustomEncoderBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_dim=ffn_dim,
                    activation=activation,
                    dropout=dropout,
                    norm_first=norm_first,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

        self.register_buffer("pos_ids", torch.arange(self.n, dtype=torch.long), persistent=False)

    def forward(
        self,
        a_int: torch.Tensor,
        q: int,
        c_cruel: int,
        return_internals: bool = False,
        ablate_heads: Optional[Dict[int, List[int]]] = None,
        ablate_mode: str = "zero",
        mask_positions: Optional[torch.Tensor] = None,
        retain_ang_grad: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Forward pass from integer LWE vector a_int (B, n) to 2D torus prediction xy (B, 2)."""
        dev = a_int.device
        # Guardrail #1: compute angle 2*pi*a/q in float64 first, then cast to float32
        scale = (2.0 * math.pi) / float(q)
        theta = (a_int.to(torch.float64) * scale).to(torch.float32)  # (B, n)
        ang = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)  # (B, n, 2)

        if mask_positions is not None:
            mp = mask_positions.to(device=dev, dtype=torch.bool)
            ang = ang.masked_fill(mp[None, :, None], 0.0)

        if retain_ang_grad:
            ang = ang.detach().requires_grad_(True)

        pos_ids = self.pos_ids[: a_int.shape[1]].to(dev)
        x = self.ang_proj(ang) + self.pos_emb(pos_ids).unsqueeze(0)
        if self.use_cool_cruel_emb and self.cc_emb is not None:
            cc_idx = (pos_ids >= int(c_cruel)).long()  # 0 = cruel, 1 = cool
            x = x + self.cc_emb(cc_idx).unsqueeze(0)

        hidden_states: List[torch.Tensor] = [x] if return_internals else []
        attn_weights: List[torch.Tensor] = []

        for l_idx, layer in enumerate(self.layers):
            layer_ablate = ablate_heads.get(l_idx) if ablate_heads is not None else None
            x, attn_w = layer(x, ablate_heads=layer_ablate, ablate_mode=ablate_mode)
            if return_internals:
                hidden_states.append(x)
                attn_weights.append(attn_w)

        x_norm = self.final_ln(x)
        pooled, pool_indices = x_norm.max(dim=1)  # (B, d_model), (B, d_model)
        xy = self.head(pooled)  # (B, 2)

        if not return_internals:
            return xy

        return xy, {
            "ang": ang,
            "hidden_states": hidden_states,   # length L + 1 (0 = input emb, 1..L = post-block)
            "attn_weights": attn_weights,     # length L, each (B, H, n, n)
            "x_norm": x_norm,                 # (B, n, d_model)
            "pooled": pooled,                 # (B, d_model)
            "pool_indices": pool_indices,     # (B, d_model)
        }


def compute_angular_loss(
    xy: torch.Tensor,
    b_int: torch.Tensor,
    q: int,
    alpha: float = 0.1,
    beta: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Angular regression loss + origin-collapse penalty (arXiv:2604.03903 Appendix D)."""
    scale = (2.0 * math.pi) / float(q)
    theta_b = (b_int.to(torch.float64) * scale).to(xy.dtype)
    target = torch.stack([torch.cos(theta_b), torch.sin(theta_b)], dim=-1)  # (B, 2)

    mse = ((xy - target) ** 2).sum(dim=-1).mean()
    r2 = (xy ** 2).sum(dim=-1)
    penalty = (alpha * r2 + beta / (r2 + 1e-8)).mean()
    total = mse + penalty

    with torch.no_grad():
        pred_angle = torch.atan2(xy[:, 1], xy[:, 0])
        coherence = torch.cos(pred_angle - theta_b).mean().item()
        mean_r = r2.clamp_min(0.0).sqrt().mean().item()

    return total, {
        "loss": float(total.item()),
        "mse": float(mse.item()),
        "penalty": float(penalty.item()),
        "mean_r": float(mean_r),
        "coherence": float(coherence),
    }
