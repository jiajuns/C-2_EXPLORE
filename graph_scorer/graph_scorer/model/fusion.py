"""Spatiotemporal fusion neck for robot-frontier pair features."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class SpatiotemporalFusionNeck(nn.Module):
    """Cross-attends robot temporal contexts to current frontier embeddings."""

    def __init__(
        self,
        config=None,
        d_temporal: int = 128,
        d_frontier: int = 64,
        d_fusion: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        self.d_temporal = int(model_cfg.get("d_temporal", model_cfg.get("d_rc_context", d_temporal)))
        self.d_frontier = int(model_cfg.get("d_frontier", d_frontier))
        self.d_fusion = int(model_cfg.get("d_fusion", d_fusion))
        num_heads = int(model_cfg.get("fusion_num_heads", model_cfg.get("num_heads", num_heads)))
        dropout = float(model_cfg.get("dropout", dropout))

        self.query_proj = nn.Linear(self.d_temporal, self.d_fusion)
        self.frontier_proj = nn.Linear(self.d_frontier, self.d_fusion)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.d_fusion,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(self.d_fusion * 2, self.d_fusion),
            nn.LayerNorm(self.d_fusion),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_fusion, self.d_fusion),
        )
        self.output_norm = nn.LayerNorm(self.d_fusion)

    def forward(
        self,
        temporal_context: torch.Tensor,
        frontier_emb: torch.Tensor,
        frontier_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return pairwise spatiotemporal features with shape ``[N, M, d_fusion]``."""
        if temporal_context.dim() != 2:
            raise ValueError("temporal_context must have shape [N, d_temporal]")
        if frontier_emb.dim() != 2:
            raise ValueError("frontier_emb must have shape [M, d_frontier]")

        num_robots = temporal_context.size(0)
        num_frontiers = frontier_emb.size(0)
        device = temporal_context.device

        if num_robots == 0 or num_frontiers == 0:
            return temporal_context.new_empty((num_robots, num_frontiers, self.d_fusion))

        query = self.query_proj(temporal_context).unsqueeze(1)
        frontier_tokens = self.frontier_proj(frontier_emb)
        memory = frontier_tokens.unsqueeze(0).expand(num_robots, -1, -1)

        key_padding_mask = None
        if frontier_mask is not None:
            mask = frontier_mask.to(device=device, dtype=torch.bool)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0).expand(num_robots, -1)
            key_padding_mask = ~mask
            all_padded = key_padding_mask.all(dim=1)
            if all_padded.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_padded, 0] = False

        robot_context, _ = self.cross_attn(
            query,
            memory,
            memory,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        robot_context = robot_context.expand(-1, num_frontiers, -1)

        pair_input = torch.cat([robot_context, memory], dim=-1)
        pair_features = self.pair_mlp(pair_input)
        return self.output_norm(pair_features + memory)
