"""Temporal encoder for composite robot history sequences."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class RobotContextEncoder(nn.Module):
    """Encodes per-robot composite history into temporal context embeddings."""

    def __init__(
        self,
        config=None,
        max_seq_len: int = 20,
        d_model: int = 128,
        history_state_dim: int = 194,
        nhead: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        num_layers: int = 1,
    ):
        super().__init__()

        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        self.max_seq_len = int(model_cfg.get("history_max_seq_len", model_cfg.get("rc_max_seq_len", max_seq_len)))
        self.d_model = int(model_cfg.get("d_temporal", model_cfg.get("d_rc_context", d_model)))
        self.history_state_dim = int(model_cfg.get("history_state_dim", history_state_dim))
        nhead = int(model_cfg.get("rc_num_heads", nhead))
        num_layers = int(model_cfg.get("rc_num_layers", num_layers))
        dropout = float(model_cfg.get("dropout", dropout))
        dim_feedforward = int(model_cfg.get("d_rc_hidden", dim_feedforward))

        self.input_proj = nn.Linear(self.history_state_dim, self.d_model)
        self.positional_embed = nn.Parameter(torch.randn(1, self.max_seq_len, self.d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(self.d_model, self.d_model)
        self.output_norm = nn.LayerNorm(self.d_model)

    def forward(
        self,
        history_states: torch.Tensor,
        history_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode composite history states.

        Args:
            history_states: ``[N, T, history_state_dim]`` or ``[T, history_state_dim]``.
            history_mask: optional bool ``[N, T]`` where True marks valid timesteps.

        Returns:
            ``[N, d_model]`` temporal context embeddings.
        """
        if history_states.dim() == 2:
            history_states = history_states.unsqueeze(0)
        if history_states.dim() != 3:
            raise ValueError("history_states must have shape [N, T, D] or [T, D]")

        batch_size, seq_len, _ = history_states.shape
        if seq_len == 0:
            history_states = history_states.new_zeros((batch_size, 1, self.history_state_dim))
            seq_len = 1
            history_mask = history_states.new_ones((batch_size, 1), dtype=torch.bool)

        if seq_len > self.max_seq_len:
            history_states = history_states[:, -self.max_seq_len:, :]
            if history_mask is not None:
                history_mask = history_mask[:, -self.max_seq_len:]
            seq_len = self.max_seq_len

        if history_mask is None:
            history_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=history_states.device)
        else:
            history_mask = history_mask.to(device=history_states.device, dtype=torch.bool)
            if history_mask.dim() == 1:
                history_mask = history_mask.unsqueeze(0)
            if history_mask.size(1) > seq_len:
                history_mask = history_mask[:, -seq_len:]

        tokens = self.input_proj(history_states)
        tokens = tokens + self.positional_embed[:, :seq_len, :]

        key_padding_mask = ~history_mask
        all_padded = key_padding_mask.all(dim=1)
        if all_padded.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_padded, -1] = False

        encoded = self.transformer(tokens, src_key_padding_mask=key_padding_mask)

        last_indices = self._last_valid_indices(history_mask)
        batch_indices = torch.arange(batch_size, device=history_states.device)
        context = encoded[batch_indices, last_indices]

        context = self.output_proj(context)
        return self.output_norm(context)

    @staticmethod
    def _last_valid_indices(history_mask: torch.Tensor) -> torch.Tensor:
        """Return the last True index for each mask row, supporting left padding."""
        if history_mask.dim() != 2:
            raise ValueError("history_mask must have shape [N, T]")
        seq_len = history_mask.size(1)
        indices = torch.arange(seq_len, device=history_mask.device).unsqueeze(0)
        masked_indices = indices.masked_fill(~history_mask, 0)
        return masked_indices.max(dim=1).values
