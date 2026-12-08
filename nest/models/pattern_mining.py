"""Pattern Mining Module.

Refines a bank of meta-queries with soft-masked cross-attention over the
decoder features at three scales. Inherits PAL's structure; see Sec. IV-B.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatternMiningModule(nn.Module):
    def __init__(self, embed_dim: int = 128, num_queries: int = 16,
                 scales: tuple[int, ...] = (8, 16, 32),
                 num_heads: int = 4) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_queries = num_queries
        self.scales = scales
        self.queries = nn.Parameter(torch.randn(num_queries, embed_dim) * 0.02)
        self.layers = nn.ModuleList(
            _CrossAttnBlock(embed_dim, num_heads) for _ in scales
        )

    def forward(self, features: torch.Tensor,
                coarse_mask_logits: torch.Tensor) -> torch.Tensor:
        """Return refined queries ``(B, num_queries, embed_dim)``.

        ``coarse_mask_logits`` is used to soft-mask attention so queries are
        drawn to lesion-like regions early in training; this becomes a soft
        prior as training progresses.
        """
        batch = features.size(0)
        q = self.queries.unsqueeze(0).expand(batch, -1, -1).contiguous()
        for scale, layer in zip(self.scales, self.layers, strict=True):
            keys = F.adaptive_avg_pool2d(features, output_size=scale)
            mask = torch.sigmoid(F.adaptive_avg_pool2d(coarse_mask_logits, output_size=scale))
            q = layer(q, keys, soft_mask=mask)
        return q


class _CrossAttnBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, q: torch.Tensor, keys: torch.Tensor,
                soft_mask: torch.Tensor) -> torch.Tensor:
        B, C, H, W = keys.shape
        kv = keys.flatten(2).transpose(1, 2)            # (B, HW, C)
        mask_flat = soft_mask.flatten(2).transpose(1, 2)  # (B, HW, 1)
        kv = kv * mask_flat                              # soft-mask the keys/values
        attended, _ = self.attn(self.norm1(q), kv, kv, need_weights=False)
        q = q + attended
        q = q + self.ffn(self.norm2(q))
        return q
