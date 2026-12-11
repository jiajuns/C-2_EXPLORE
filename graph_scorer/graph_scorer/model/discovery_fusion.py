"""Discovery-field evidence fusion for the final pairwise ScoreHead.

The fusion is deliberately opt-in.  D=0 callers do not construct this module
and keep using ``score_mid`` directly, instead of passing a zero-filled field
through a nominally discovery-aware path.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_scorer.consequence_features import GAIN_PATH_PATCH_ENCODING_MAX


class DiscoveryFieldScoreFusion(nn.Module):
    """Inject a spatial discovery probability field before ``ScoreHead``.

    ``discovery_logits`` is the original Gain/Discovery patch prediction.  The
    decision-time eligible-cell channel is applied before spatial pooling, so
    the fused evidence represents expected newly discovered area rather than
    arbitrary logits in observed or otherwise ineligible cells.
    """

    def __init__(
        self,
        d_score: int,
        *,
        grid_size: int = 4,
        hidden_dim: int = 64,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_score = int(d_score)
        self.grid_size = int(grid_size)
        self.hidden_dim = int(hidden_dim)
        self.residual_scale = float(residual_scale)
        if self.d_score <= 0:
            raise ValueError("d_score must be positive")
        if self.grid_size <= 0:
            raise ValueError("discovery score grid_size must be positive")
        if self.hidden_dim <= 0:
            raise ValueError("discovery score hidden_dim must be positive")
        if not math.isfinite(self.residual_scale):
            raise ValueError("discovery score residual_scale must be finite")

        spatial_dim = self.grid_size * self.grid_size
        # Bias-free layers make an empty discovery field an exact zero
        # residual while retaining the spatial layout of non-empty fields.
        self.projection = nn.Sequential(
            nn.Linear(spatial_dim, self.hidden_dim, bias=False),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.d_score, bias=False),
        )
        # Preserve the initialized scorer exactly.  The discovery field still
        # emits predictions and receives its own supervision; only its final
        # decision residual starts at zero and is learned from score losses.
        nn.init.zeros_(self.projection[-1].weight)

    def forward(
        self,
        score_mid: torch.Tensor,
        discovery_logits: torch.Tensor,
        patch_features: torch.Tensor,
        *,
        eligible_channel: int,
        pooling_scale: int,
        physical_upper_bound: torch.Tensor | None = None,
        patch_input_valid: torch.Tensor | None = None,
        patch_resolution_m: float | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return fused ScoreHead input and the auditable pooled field."""

        if score_mid.dim() != 3 or score_mid.size(-1) != self.d_score:
            raise ValueError(
                "score_mid must have shape [N,M,d_score] matching the fusion"
            )
        expected_logits = tuple(score_mid.shape[:2])
        if (
            discovery_logits.dim() != 4
            or tuple(discovery_logits.shape[:2]) != expected_logits
        ):
            raise ValueError("discovery_logits must have shape [N,M,H,W]")
        if patch_features.dim() != 5:
            raise ValueError("patch_features must have shape [N,M,C,H,W]")
        if tuple(patch_features.shape[:2]) != expected_logits or tuple(
            patch_features.shape[-2:]
        ) != tuple(discovery_logits.shape[-2:]):
            raise ValueError(
                "patch_features must align with discovery_logits in pair and spatial axes"
            )
        channel = int(eligible_channel)
        if channel < 0 or channel >= int(patch_features.size(2)):
            raise ValueError("eligible discovery channel is out of range")
        scale = int(pooling_scale)
        if scale <= 0:
            raise ValueError("discovery pooling_scale must be positive")
        if not bool(torch.isfinite(discovery_logits).all()):
            raise ValueError("discovery_logits must be finite")

        # The legacy fusion path intentionally remains byte/parameter exact:
        # callers that do not provide the physical-upper contract continue to
        # use the eligible patch channel verbatim.  In the repaired path an
        # invalid A* anchor is represented by an all-zero patch, which is not
        # evidence of zero opportunity.  Replace only those rows with a
        # bounded, context-conditioned scalar field derived from the same
        # decision-time upper bound consumed by DeltaFrontierOpportunityHead.
        resolved_valid = None
        resolved_upper = None
        if patch_input_valid is not None:
            resolved_valid = torch.as_tensor(
                patch_input_valid,
                device=score_mid.device,
                dtype=torch.bool,
            )
            if tuple(resolved_valid.shape) != expected_logits:
                raise ValueError(
                    "discovery patch_input_valid must match [N,M] score shape"
                )
        if physical_upper_bound is not None:
            resolved_upper = torch.as_tensor(
                physical_upper_bound,
                device=score_mid.device,
                dtype=score_mid.dtype,
            )
            if tuple(resolved_upper.shape) != expected_logits:
                raise ValueError(
                    "discovery physical_upper_bound must match [N,M] score shape"
                )
            if not bool(torch.isfinite(resolved_upper).all()) or bool(
                (resolved_upper < 0.0).any()
            ):
                raise ValueError(
                    "discovery physical_upper_bound must be finite/non-negative"
                )
        if resolved_valid is not None and bool((~resolved_valid).any()):
            if resolved_upper is None:
                raise ValueError(
                    "invalid discovery patch input requires physical_upper_bound"
                )
            resolution = float(patch_resolution_m or 0.0)
            if not math.isfinite(resolution) or resolution <= 0.0:
                raise ValueError(
                    "invalid discovery patch input requires positive patch_resolution_m"
                )

        patch = patch_features.to(device=score_mid.device)
        if patch.dtype == torch.uint8:
            eligible_encoded = patch[..., channel, :, :].to(
                dtype=score_mid.dtype
            ) / float(GAIN_PATH_PATCH_ENCODING_MAX)
        else:
            patch = patch.to(dtype=score_mid.dtype)
            if not bool(torch.isfinite(patch).all()):
                raise ValueError("floating patch_features must be finite")
            if bool((patch < 0.0).any()) or bool((patch > 1.0).any()):
                raise ValueError("floating patch_features must be in [0,1]")
            eligible_encoded = patch[..., channel, :, :]

        capacity = float(scale**2)
        eligible_fraction = torch.round(eligible_encoded * capacity) / capacity
        discovery_field = (
            torch.sigmoid(discovery_logits.to(dtype=score_mid.dtype))
            * eligible_fraction
        )
        if resolved_valid is not None and bool((~resolved_valid).any()):
            # ``eligible_fraction`` is an area fraction per physical raster
            # cell.  Normalize the scalar upper bound by the complete raster
            # area, then distribute it uniformly.  This preserves magnitude
            # without inventing a privileged spatial location; the learned
            # fusion projection can use the row-level evidence while the
            # Opportunity head remains responsible for the detailed field.
            height, width = discovery_field.shape[-2:]
            raster_area_m2 = float(height * width * (scale**2)) * (resolution**2)
            upper_fraction = (
                torch.sigmoid(discovery_logits.mean(dim=(-2, -1)))
                * (resolved_upper / max(raster_area_m2, 1.0e-12)).clamp(0.0, 1.0)
            )
            fallback = upper_fraction.unsqueeze(-1).unsqueeze(-1).expand_as(
                discovery_field
            )
            discovery_field = torch.where(
                resolved_valid.unsqueeze(-1).unsqueeze(-1),
                discovery_field,
                fallback,
            )
        n, m, height, width = discovery_field.shape
        pooled = F.adaptive_avg_pool2d(
            discovery_field.reshape(n * m, 1, height, width),
            (self.grid_size, self.grid_size),
        ).reshape(n, m, self.grid_size, self.grid_size)
        residual = self.projection(pooled.flatten(start_dim=-2))
        fused = score_mid + self.residual_scale * residual
        return fused, pooled


__all__ = ["DiscoveryFieldScoreFusion"]
