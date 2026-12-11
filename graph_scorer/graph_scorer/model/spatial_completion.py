"""Causal local-map completion and auditable decision readouts.

This module is opt-in.  In particular, :class:`SpatialCompletionFusion`
returns the input score representation without evaluating the completion
network when ``g_map`` is zero.  That hard bypass is part of the checkpoint
compatibility contract: camera tensors, completion embeddings, viability and
uncertainty cannot leak into the historical scoring path.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


SPATIAL_COMPLETION_SCHEMA = "spatial_completion.v1"
SPATIAL_READOUT_NAMES = (
    "discovery_delta",
    "detour_delta",
    "reachability_logit",
    "occupancy_uncertainty",
)
WORLD_ATTENTION_ROLE_NAMES = ("path", "frontier", "beyond_frontier")
WORLD_ATTENTION_OUTCOME_NAMES = (
    "score",
    "opportunity",
    "reachability",
    "detour",
    "travel",
    "comm",
)


def _finite_gate(name: str, value: float) -> float:
    gate = float(value)
    if not math.isfinite(gate) or gate < 0.0 or gate > 1.0:
        raise ValueError(f"{name} must be finite and in [0,1]")
    return gate


def _pair_flatten(value: torch.Tensor, *, channels: int, name: str) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    if value.dim() < 4 or int(value.shape[-3]) != int(channels):
        raise ValueError(f"{name} must have shape [...,{channels},H,W]")
    leading = tuple(int(v) for v in value.shape[:-3])
    return value.reshape(-1, channels, value.shape[-2], value.shape[-1]), leading


def _restore_pair(value: torch.Tensor, leading: Sequence[int]) -> torch.Tensor:
    return value.reshape(*leading, *value.shape[1:])


class _ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        bias: bool = True,
    ) -> None:
        super().__init__()
        groups = max(1, min(8, int(out_channels)))
        while int(out_channels) % groups != 0:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=bias),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=bias),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


class _ZeroInitResidual(nn.Module):
    """Modality residual whose final logit projection starts exactly at zero."""

    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.body = _ConvBlock(in_channels, hidden_channels)
        self.out = nn.Conv2d(hidden_channels, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.out(self.body(value))


class _ZeroInitFeatureResidual(nn.Module):
    """Feature-map residual with an exact-zero checkpoint-compatible output."""

    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.body = _ConvBlock(in_channels, hidden_channels)
        self.out = nn.Conv2d(hidden_channels, hidden_channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.out(self.body(value))


class SemanticAffordanceCompletion(nn.Module):
    """Predict hidden non-structural semantics for physical consequence heads.

    This branch deliberately excludes structural wall/floor/ceiling channels
    through an explicit input-index contract.  It consumes only confidence-
    weighted semantic evidence; geometry is used solely as a non-learned
    relevance mask.  Consequently an all-zero or unavailable semantic input
    produces an exact zero decision residual and cannot buy the full arm an
    extra geometry-only parameter path.

    The class logits are supervised by an optional label-only Habitat oracle.
    The embedding projection is zero initialized, so enabling the branch starts
    from the existing geometry model and learns a contribution only through
    reachability/detour/opportunity/score supervision.
    """

    def __init__(
        self,
        semantic_channels: int,
        *,
        input_indices: Sequence[int],
        target_indices: Sequence[int],
        hidden_channels: int,
        embedding_dim: int,
        opportunity_delta_enabled: bool = False,
        dropout: float = 0.0,
        neighborhood_prior_enabled: bool = False,
        neighborhood_prior_kernel_size: int = 15,
        neighborhood_prior_logit_bound: float = 4.0,
        train_split_prior_enabled: bool = False,
        train_split_prior_residual_scale_bound: float = 2.0,
        train_split_prior_initial_learned_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.semantic_channels = int(semantic_channels)
        self.input_indices = tuple(int(value) for value in input_indices)
        self.target_indices = tuple(int(value) for value in target_indices)
        self.embedding_dim = int(embedding_dim)
        self.opportunity_delta_enabled = bool(opportunity_delta_enabled)
        self.dropout_probability = float(dropout)
        self.neighborhood_prior_enabled = bool(neighborhood_prior_enabled)
        self.neighborhood_prior_kernel_size = int(
            neighborhood_prior_kernel_size
        )
        self.neighborhood_prior_logit_bound = float(
            neighborhood_prior_logit_bound
        )
        self.train_split_prior_enabled = bool(train_split_prior_enabled)
        self.train_split_prior_residual_scale_bound = float(
            train_split_prior_residual_scale_bound
        )
        self.train_split_prior_initial_learned_scale = float(
            train_split_prior_initial_learned_scale
        )
        if self.semantic_channels <= 0 or int(hidden_channels) <= 0 or self.embedding_dim <= 0:
            raise ValueError("semantic affordance dimensions must be positive")
        if not self.input_indices or len(set(self.input_indices)) != len(self.input_indices):
            raise ValueError("semantic affordance input indices must be non-empty and unique")
        if not self.target_indices or len(set(self.target_indices)) != len(self.target_indices):
            raise ValueError("semantic affordance target indices must be non-empty and unique")
        if min(self.input_indices + self.target_indices) < 0 or max(
            self.input_indices + self.target_indices
        ) >= self.semantic_channels:
            raise ValueError("semantic affordance channel index is out of range")
        if not set(self.target_indices).issubset(set(self.input_indices)):
            raise ValueError("semantic target channels must be included in semantic inputs")
        if (
            not math.isfinite(self.dropout_probability)
            or self.dropout_probability < 0.0
            or self.dropout_probability >= 1.0
        ):
            raise ValueError("semantic affordance dropout must be in [0,1)")
        if (
            self.neighborhood_prior_kernel_size <= 0
            or self.neighborhood_prior_kernel_size % 2 == 0
        ):
            raise ValueError(
                "semantic neighborhood-prior kernel size must be positive and odd"
            )
        if (
            not math.isfinite(self.neighborhood_prior_logit_bound)
            or self.neighborhood_prior_logit_bound <= 0.0
        ):
            raise ValueError(
                "semantic neighborhood-prior logit bound must be positive"
            )
        if (
            not math.isfinite(self.train_split_prior_residual_scale_bound)
            or self.train_split_prior_residual_scale_bound <= 0.0
        ):
            raise ValueError(
                "semantic train-split-prior residual scale bound must be positive"
            )
        if (
            not math.isfinite(self.train_split_prior_initial_learned_scale)
            or self.train_split_prior_initial_learned_scale < 0.0
            or self.train_split_prior_initial_learned_scale
            >= self.train_split_prior_residual_scale_bound
        ):
            raise ValueError(
                "semantic initial learned scale must be in [0, residual bound)"
            )
        target_input_positions = [
            self.input_indices.index(index) for index in self.target_indices
        ]
        self.register_buffer(
            "_target_input_positions",
            torch.tensor(target_input_positions, dtype=torch.long),
            persistent=False,
        )

        width = int(hidden_channels)
        self.hidden_channels = width
        # Bias-free convolutions make zero semantic content an exact zero
        # representation even after training. GroupNorm also preserves zero.
        self.enc0 = _ConvBlock(len(self.input_indices), width, bias=False)
        self.enc1 = _ConvBlock(width, width * 2, bias=False)
        self.bottleneck = _ConvBlock(width * 2, width * 2, bias=False)
        self.dec0 = _ConvBlock(width * 3, width, bias=False)
        self.decoded_dropout = nn.Dropout2d(self.dropout_probability)
        self.semantic_logits = nn.Conv2d(
            width, len(self.target_indices), 1, bias=False
        )
        self.embedding = nn.Conv2d(width, self.embedding_dim, 1, bias=False)
        self.opportunity_delta_head: Optional[nn.Conv2d] = (
            nn.Conv2d(width, 1, 1, bias=False)
            if self.opportunity_delta_enabled
            else None
        )
        nn.init.zeros_(self.semantic_logits.weight)
        nn.init.zeros_(self.embedding.weight)
        if self.opportunity_delta_head is not None:
            # This is an additive residual in transformed Opportunity units.
            # It starts as the exact existing predictor and cannot learn a
            # constant shortcut because the projection has no bias.
            nn.init.zeros_(self.opportunity_delta_head.weight)
        if self.train_split_prior_enabled:
            # Formal v3 starts as the exact causal constant predictor computed
            # from training labels only.  Spatial and learned semantic terms
            # are bounded residuals whose zero initialization cannot degrade
            # that reference before optimization.
            self.register_buffer(
                "train_split_global_prior_logits",
                torch.zeros(len(self.target_indices)),
            )
            self.register_buffer(
                "train_split_global_prior_initialized",
                torch.tensor(False, dtype=torch.bool),
            )
            self.neighborhood_prior_residual_scale_raw = nn.Parameter(
                torch.zeros(())
            )
            initial_ratio = (
                self.train_split_prior_initial_learned_scale
                / self.train_split_prior_residual_scale_bound
            )
            self.learned_residual_scale_raw = nn.Parameter(
                torch.tensor(math.atanh(initial_ratio))
            )

    def set_train_split_global_prior_logits(
        self, logits: torch.Tensor
    ) -> None:
        """Install the fixed training-only semantic prior in checkpoint state."""

        if not self.train_split_prior_enabled:
            raise RuntimeError("semantic train-split prior is not enabled")
        resolved = torch.as_tensor(
            logits,
            device=self.train_split_global_prior_logits.device,
            dtype=self.train_split_global_prior_logits.dtype,
        )
        if tuple(resolved.shape) != (self.target_channels,):
            raise ValueError(
                "semantic train-split prior logits must match target classes"
            )
        if not bool(torch.isfinite(resolved).all()):
            raise ValueError("semantic train-split prior logits must be finite")
        normalized = torch.log_softmax(resolved, dim=0)
        with torch.no_grad():
            self.train_split_global_prior_logits.copy_(normalized)
            self.train_split_global_prior_initialized.fill_(True)

    def train_split_prior_state(self) -> Dict[str, object]:
        """Return a small auditable snapshot without exposing label tensors."""

        if not self.train_split_prior_enabled:
            return {"enabled": False, "initialized": False}
        bound = self.train_split_prior_residual_scale_bound
        return {
            "enabled": True,
            "initialized": bool(
                self.train_split_global_prior_initialized.detach().cpu().item()
            ),
            "global_prior_probability": torch.softmax(
                self.train_split_global_prior_logits.detach().cpu(), dim=0
            ).tolist(),
            "neighborhood_residual_scale": float(
                (
                    torch.tanh(
                        self.neighborhood_prior_residual_scale_raw.detach().cpu()
                    )
                    * bound
                ).item()
            ),
            "learned_residual_scale": float(
                (
                    torch.tanh(self.learned_residual_scale_raw.detach().cpu())
                    * bound
                ).item()
            ),
            "residual_scale_bound": float(bound),
        }

    def _neighborhood_prior_logits(
        self,
        evidence: torch.Tensor,
        support: torch.Tensor,
        content_present: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Propagate only causal observed class mass into nearby hidden cells."""

        target_evidence = evidence.index_select(
            1, self._target_input_positions
        )
        kernel = self.neighborhood_prior_kernel_size
        padding = kernel // 2
        local_mass = F.avg_pool2d(
            target_evidence,
            kernel_size=kernel,
            stride=1,
            padding=padding,
            count_include_pad=False,
        )
        local_support = F.avg_pool2d(
            support,
            kernel_size=kernel,
            stride=1,
            padding=padding,
            count_include_pad=False,
        )
        local_probability = local_mass / local_support.clamp_min(1.0e-8)
        selected_mass = local_probability.sum(dim=1, keepdim=True)
        uniform = torch.full_like(
            local_probability,
            1.0 / float(self.target_channels),
        )
        prior_probability = torch.where(
            selected_mass > 1.0e-8,
            local_probability / selected_mass.clamp_min(1.0e-8),
            uniform,
        )
        prior_logits = torch.log(prior_probability.clamp_min(1.0e-6))
        prior_logits = prior_logits - prior_logits.mean(dim=1, keepdim=True)
        prior_logits = prior_logits.clamp(
            -self.neighborhood_prior_logit_bound,
            self.neighborhood_prior_logit_bound,
        )
        prior_logits = prior_logits * content_present
        prior_probability = torch.softmax(prior_logits, dim=1)
        return prior_logits, prior_probability

    @property
    def target_channels(self) -> int:
        return len(self.target_indices)

    def forward(
        self,
        semantic: torch.Tensor,
        availability: torch.Tensor,
        confidence: torch.Tensor,
        relevance: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if semantic.dim() != 4 or int(semantic.shape[1]) != self.semantic_channels:
            raise ValueError("semantic affordance input has the wrong channel width")
        expected_mask = (semantic.shape[0], 1, semantic.shape[-2], semantic.shape[-1])
        for name, value in (
            ("availability", availability),
            ("confidence", confidence),
            ("relevance", relevance),
        ):
            if tuple(value.shape) != expected_mask:
                raise ValueError(f"semantic affordance {name} must align with semantic input")
        index = torch.as_tensor(
            self.input_indices, device=semantic.device, dtype=torch.long
        )
        support = availability * confidence
        evidence = semantic.index_select(1, index) * support
        e0 = self.enc0(evidence)
        e1 = self.enc1(F.avg_pool2d(e0, 2, ceil_mode=True))
        bottleneck = self.bottleneck(e1)
        up = F.interpolate(
            bottleneck, size=e0.shape[-2:], mode="bilinear", align_corners=False
        )
        decoded = self.decoded_dropout(
            self.dec0(torch.cat((e0, up), dim=1))
        )
        # GroupNorm affine biases are trainable.  Re-apply a content-presence
        # gate after the network so a missing/mask-only semantic tensor remains
        # an exact zero residual even after those biases have learned.
        content_present = (
            evidence.abs().sum(dim=(1, 2, 3), keepdim=True) > 0
        ).to(dtype=decoded.dtype)
        learned_logits = self.semantic_logits(decoded) * content_present
        if self.neighborhood_prior_enabled:
            prior_logits, prior_probability = self._neighborhood_prior_logits(
                evidence,
                support,
                content_present,
            )
        else:
            prior_logits = torch.zeros_like(learned_logits)
            prior_probability = torch.softmax(prior_logits, dim=1)
        if self.train_split_prior_enabled:
            if not bool(self.train_split_global_prior_initialized.item()):
                raise RuntimeError(
                    "semantic train-split global prior was not initialized"
                )
            bound = self.train_split_prior_residual_scale_bound
            neighborhood_scale = (
                torch.tanh(self.neighborhood_prior_residual_scale_raw) * bound
            )
            learned_scale = torch.tanh(self.learned_residual_scale_raw) * bound
            global_logits = self.train_split_global_prior_logits.view(
                1, self.target_channels, 1, 1
            )
            logits = (
                global_logits
                + neighborhood_scale * prior_logits
                + learned_scale * learned_logits
            )
        else:
            logits = learned_logits + prior_logits
        embedding_map = self.embedding(decoded) * content_present

        relevant = relevance.clamp(0.0, 1.0)
        relevant_count = relevant.sum(dim=(-2, -1)).clamp_min(1.0)
        embedding = (embedding_map * relevant).sum(dim=(-2, -1)) / relevant_count
        support_fraction = support.mean(dim=(-2, -1))
        relevant_support_fraction = (
            (support * relevant).sum(dim=(-2, -1)) / relevant_count
        )
        outputs = {
            "semantic_completion_logits": logits,
            "semantic_completion_probability": torch.softmax(logits, dim=1),
            "semantic_neighborhood_prior_probability": prior_probability,
            "semantic_learned_residual_logits": learned_logits,
            "semantic_affordance_embedding_map": embedding_map,
            "semantic_affordance_embedding": embedding,
            "semantic_affordance_decoded_map": decoded * content_present,
            "semantic_content_presence_map": (
                (evidence.abs().sum(dim=1, keepdim=True) > 0).to(
                    dtype=decoded.dtype
                )
            ),
            "semantic_support_fraction": support_fraction,
            "semantic_relevant_support_fraction": relevant_support_fraction,
        }
        if self.opportunity_delta_head is not None:
            opportunity_map = (
                self.opportunity_delta_head(decoded) * content_present
            )
            opportunity_delta = (
                (opportunity_map * relevant).sum(dim=(-2, -1))
                / relevant_count
            ).squeeze(1)
            outputs.update(
                {
                    "semantic_opportunity_delta_map": opportunity_map,
                    "semantic_opportunity_delta": opportunity_delta,
                }
            )
        return outputs


class GeometryCompletionUNet(nn.Module):
    """Geometry base plus separately gated depth/feature/semantic residuals.

    Inputs use ``[...,C,H,W]`` so the same implementation works for a flat
    batch or an ``[N,M]`` robot--frontier panel.  Availability and confidence
    are spatial masks ``[...,1,H,W]``.  Missing semantic evidence therefore
    disables only the semantic residual and cannot suppress valid depth/RGB
    feature evidence.
    """

    def __init__(
        self,
        geometry_channels: int,
        *,
        depth_channels: int = 2,
        feature_channels: int = 16,
        semantic_channels: int = 16,
        base_channels: int = 32,
        embedding_dim: int = 32,
        semantic_affordance_enabled: bool = False,
        semantic_affordance_input_indices: Optional[Sequence[int]] = None,
        semantic_affordance_target_indices: Optional[Sequence[int]] = None,
        semantic_to_occupancy: bool = True,
        semantic_occupancy_source: str = "raw",
        semantic_to_consequence_readouts: bool = True,
        semantic_opportunity_delta_enabled: bool = False,
        semantic_affordance_dropout: float = 0.0,
        semantic_neighborhood_prior_enabled: bool = False,
        semantic_neighborhood_prior_kernel_size: int = 15,
        semantic_neighborhood_prior_logit_bound: float = 4.0,
        semantic_train_split_prior_enabled: bool = False,
        semantic_train_split_prior_residual_scale_bound: float = 2.0,
        semantic_train_split_prior_initial_learned_scale: float = 0.0,
        geometry_context_residual_enabled: bool = False,
        geometry_context_kernel_sizes: Sequence[int] = (3, 7, 15, 31),
        geometry_context_residual_logit_bound: float = 2.0,
        geometry_global_context_residual_enabled: bool = False,
        geometry_global_context_pool_sizes: Sequence[int] = (1, 2, 4),
        geometry_global_context_residual_logit_bound: float = 2.0,
        camera_geometry_feature_residual_enabled: bool = False,
        camera_geometry_feature_residual_bound: float = 1.0,
        occupancy_ranking_residual_enabled: bool = False,
        occupancy_ranking_residual_logit_bound: float = 0.5,
        depth_residual_logit_bound: Optional[float] = None,
        feature_residual_logit_bound: Optional[float] = None,
        semantic_residual_logit_bound: Optional[float] = None,
        reachability_path_risk_prior_enabled: bool = False,
        reachability_path_risk_logit_scale: float = 4.0,
        reachability_path_risk_reference_probability: float = 0.0,
        reachability_path_risk_detach_occupancy: bool = False,
        reachability_learned_residual_row_centered: bool = False,
        consequence_detach_completion_features: bool = False,
        detour_hurdle_enabled: bool = False,
        detour_hurdle_presence_prior: float = 0.05,
        detour_hurdle_presence_positive_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.geometry_channels = int(geometry_channels)
        self.depth_channels = int(depth_channels)
        self.feature_channels = int(feature_channels)
        self.semantic_channels = int(semantic_channels)
        self.embedding_dim = int(embedding_dim)
        self.semantic_affordance_enabled = bool(semantic_affordance_enabled)
        self.semantic_to_occupancy = bool(semantic_to_occupancy)
        self.semantic_occupancy_source = str(
            semantic_occupancy_source or "raw"
        ).strip().lower()
        if self.semantic_occupancy_source not in {
            "raw",
            "decoded_affordance",
        }:
            raise ValueError(
                "semantic_occupancy_source must be raw or decoded_affordance"
            )
        self.semantic_to_consequence_readouts = bool(
            semantic_to_consequence_readouts
        )
        self.semantic_opportunity_delta_enabled = bool(
            semantic_opportunity_delta_enabled
        )
        self.geometry_context_residual_enabled = bool(
            geometry_context_residual_enabled
        )
        self.geometry_context_kernel_sizes = tuple(
            int(value) for value in geometry_context_kernel_sizes
        )
        self.geometry_context_residual_logit_bound = float(
            geometry_context_residual_logit_bound
        )
        self.geometry_global_context_residual_enabled = bool(
            geometry_global_context_residual_enabled
        )
        self.geometry_global_context_pool_sizes = tuple(
            int(value) for value in geometry_global_context_pool_sizes
        )
        self.geometry_global_context_residual_logit_bound = float(
            geometry_global_context_residual_logit_bound
        )
        self.camera_geometry_feature_residual_enabled = bool(
            camera_geometry_feature_residual_enabled
        )
        self.camera_geometry_feature_residual_bound = float(
            camera_geometry_feature_residual_bound
        )
        self.occupancy_ranking_residual_enabled = bool(
            occupancy_ranking_residual_enabled
        )
        self.occupancy_ranking_residual_logit_bound = float(
            occupancy_ranking_residual_logit_bound
        )
        if (
            not self.geometry_context_kernel_sizes
            or any(
                value <= 0 or value % 2 == 0
                for value in self.geometry_context_kernel_sizes
            )
        ):
            raise ValueError(
                "geometry_context_kernel_sizes must be positive odd integers"
            )
        if (
            not math.isfinite(self.geometry_context_residual_logit_bound)
            or self.geometry_context_residual_logit_bound <= 0.0
        ):
            raise ValueError(
                "geometry_context_residual_logit_bound must be positive"
            )
        if (
            not self.geometry_global_context_pool_sizes
            or len(set(self.geometry_global_context_pool_sizes))
            != len(self.geometry_global_context_pool_sizes)
            or any(
                value <= 0
                for value in self.geometry_global_context_pool_sizes
            )
        ):
            raise ValueError(
                "geometry_global_context_pool_sizes must be positive and unique"
            )
        if (
            not math.isfinite(
                self.geometry_global_context_residual_logit_bound
            )
            or self.geometry_global_context_residual_logit_bound <= 0.0
        ):
            raise ValueError(
                "geometry_global_context_residual_logit_bound must be positive"
            )
        if (
            not math.isfinite(self.camera_geometry_feature_residual_bound)
            or self.camera_geometry_feature_residual_bound <= 0.0
        ):
            raise ValueError(
                "camera_geometry_feature_residual_bound must be positive"
            )
        if (
            self.camera_geometry_feature_residual_enabled
            and self.geometry_channels < 6
        ):
            raise ValueError(
                "camera geometry feature residual requires six geometry channels"
            )
        if (
            not math.isfinite(self.occupancy_ranking_residual_logit_bound)
            or self.occupancy_ranking_residual_logit_bound <= 0.0
        ):
            raise ValueError(
                "occupancy_ranking_residual_logit_bound must be positive"
            )
        self.reachability_path_risk_prior_enabled = bool(
            reachability_path_risk_prior_enabled
        )
        self.reachability_path_risk_logit_scale = float(
            reachability_path_risk_logit_scale
        )
        self.reachability_path_risk_reference_probability = float(
            reachability_path_risk_reference_probability
        )
        self.reachability_path_risk_detach_occupancy = bool(
            reachability_path_risk_detach_occupancy
        )
        self.reachability_learned_residual_row_centered = bool(
            reachability_learned_residual_row_centered
        )
        self.consequence_detach_completion_features = bool(
            consequence_detach_completion_features
        )
        self.detour_hurdle_enabled = bool(detour_hurdle_enabled)
        self.detour_hurdle_presence_positive_weight = float(
            detour_hurdle_presence_positive_weight
        )
        detour_hurdle_presence_prior = float(
            detour_hurdle_presence_prior
        )
        if (
            not math.isfinite(detour_hurdle_presence_prior)
            or not 0.0 < detour_hurdle_presence_prior < 1.0
        ):
            raise ValueError(
                "detour_hurdle_presence_prior must be in (0,1)"
            )
        if (
            not math.isfinite(self.detour_hurdle_presence_positive_weight)
            or self.detour_hurdle_presence_positive_weight <= 0.0
        ):
            raise ValueError(
                "detour_hurdle_presence_positive_weight must be positive"
            )
        if (
            not math.isfinite(self.reachability_path_risk_logit_scale)
            or self.reachability_path_risk_logit_scale <= 0.0
        ):
            raise ValueError(
                "reachability_path_risk_logit_scale must be finite and positive"
            )
        if (
            not math.isfinite(
                self.reachability_path_risk_reference_probability
            )
            or not 0.0
            <= self.reachability_path_risk_reference_probability
            <= 1.0
        ):
            raise ValueError(
                "reachability_path_risk_reference_probability must be in [0,1]"
            )
        self.residual_logit_bounds = {
            "depth": self._validate_residual_bound(
                "depth_residual_logit_bound", depth_residual_logit_bound
            ),
            "feature": self._validate_residual_bound(
                "feature_residual_logit_bound", feature_residual_logit_bound
            ),
            "semantic": self._validate_residual_bound(
                "semantic_residual_logit_bound", semantic_residual_logit_bound
            ),
        }
        if self.semantic_opportunity_delta_enabled and not self.semantic_affordance_enabled:
            raise ValueError(
                "semantic Opportunity delta requires semantic affordance completion"
            )
        if min(
            self.geometry_channels,
            self.depth_channels,
            self.feature_channels,
            self.semantic_channels,
            int(base_channels),
            self.embedding_dim,
        ) <= 0:
            raise ValueError("all spatial-completion channel dimensions must be positive")

        width = int(base_channels)
        self.enc0 = _ConvBlock(self.geometry_channels, width)
        self.enc1 = _ConvBlock(width, width * 2)
        self.bottleneck = _ConvBlock(width * 2, width * 2)
        self.dec0 = _ConvBlock(width * 3, width)
        self.geometry_logits = nn.Conv2d(width, 1, 1)
        self.geometry_context_residual: Optional[nn.Module] = None
        if self.geometry_context_residual_enabled:
            context_channels = 4 * len(self.geometry_context_kernel_sizes)
            self.geometry_context_residual = _ZeroInitResidual(
                context_channels, width
            )
        global_context_channels = (width + 4) * len(
            self.geometry_global_context_pool_sizes
        )
        self.geometry_global_context_residual: Optional[nn.Module] = None
        if self.geometry_global_context_residual_enabled:
            self.geometry_global_context_residual = _ZeroInitResidual(
                global_context_channels, width
            )
        self.occupancy_ranking_residual: Optional[nn.Module] = None
        if self.occupancy_ranking_residual_enabled:
            self.occupancy_ranking_residual = _ZeroInitResidual(
                global_context_channels, width
            )
        self.camera_geometry_feature_residual: Optional[nn.Module] = None
        if self.camera_geometry_feature_residual_enabled:
            self.camera_geometry_feature_residual = _ZeroInitFeatureResidual(
                3, width
            )
        self.embedding = nn.Conv2d(width, self.embedding_dim, 1)

        # Availability and confidence are explicit inputs, rather than being
        # inferred from all-zero modality tensors.
        self.depth_residual = _ZeroInitResidual(self.depth_channels + 2, width)
        self.feature_residual = _ZeroInitResidual(self.feature_channels + 2, width)
        self.semantic_residual = _ZeroInitResidual(self.semantic_channels + 2, width)
        self.semantic_affordance: Optional[SemanticAffordanceCompletion] = None
        self.semantic_occupancy_residual: Optional[_ZeroInitResidual] = None
        if self.semantic_affordance_enabled:
            target_indices = (
                tuple(int(value) for value in semantic_affordance_target_indices)
                if semantic_affordance_target_indices is not None
                else tuple(range(3, min(16, self.semantic_channels)))
            )
            input_indices = (
                tuple(int(value) for value in semantic_affordance_input_indices)
                if semantic_affordance_input_indices is not None
                else target_indices
                + ((self.semantic_channels - 1,) if self.semantic_channels > 16 else ())
            )
            self.semantic_affordance = SemanticAffordanceCompletion(
                self.semantic_channels,
                input_indices=input_indices,
                target_indices=target_indices,
                hidden_channels=width,
                embedding_dim=self.embedding_dim,
                opportunity_delta_enabled=self.semantic_opportunity_delta_enabled,
                dropout=semantic_affordance_dropout,
                neighborhood_prior_enabled=semantic_neighborhood_prior_enabled,
                neighborhood_prior_kernel_size=(
                    semantic_neighborhood_prior_kernel_size
                ),
                neighborhood_prior_logit_bound=(
                    semantic_neighborhood_prior_logit_bound
                ),
                train_split_prior_enabled=semantic_train_split_prior_enabled,
                train_split_prior_residual_scale_bound=(
                    semantic_train_split_prior_residual_scale_bound
                ),
                train_split_prior_initial_learned_scale=(
                    semantic_train_split_prior_initial_learned_scale
                ),
            )
            if self.semantic_occupancy_source == "decoded_affordance":
                # Decoded semantics, class probabilities, entropy,
                # availability, confidence and content presence are fused by
                # a dedicated zero-initialized occupancy projection.  The
                # final semantic logit remains bounded below, so this richer
                # branch cannot bypass the physical semantic safety limit.
                semantic_occupancy_channels = (
                    self.semantic_affordance.hidden_channels
                    + self.semantic_affordance.target_channels
                    + 4
                )
                self.semantic_occupancy_residual = _ZeroInitResidual(
                    semantic_occupancy_channels,
                    width,
                )
        elif self.semantic_occupancy_source == "decoded_affordance":
            raise ValueError(
                "decoded semantic occupancy requires semantic affordance completion"
            )

        # These widths describe parameter-free maps exposed to the optional
        # pair-conditioned world-attention block.  Keeping token projections
        # outside this completion network lets old completion checkpoints load
        # unchanged; the new block is one auditable fresh prefix.
        self.world_geometry_channels = self.embedding_dim + 8
        self.world_semantic_channels = (
            self.embedding_dim + self.semantic_affordance.target_channels + 5
            if self.semantic_affordance is not None
            else 0
        )

        readout_dim = self.embedding_dim + 4
        self.detour_head = nn.Sequential(
            nn.Linear(readout_dim, width), nn.SiLU(), nn.Linear(width, 1)
        )
        self.detour_has_head: Optional[nn.Sequential] = None
        if self.detour_hurdle_enabled:
            self.detour_has_head = nn.Sequential(
                nn.Linear(readout_dim, width),
                nn.SiLU(),
                nn.Linear(width, 1),
            )
            nn.init.zeros_(self.detour_has_head[-1].weight)
            nn.init.constant_(
                self.detour_has_head[-1].bias,
                math.log(detour_hurdle_presence_prior)
                - math.log1p(-detour_hurdle_presence_prior)
                + math.log(self.detour_hurdle_presence_positive_weight),
            )
        self.reachability_head = nn.Sequential(
            nn.Linear(readout_dim, width), nn.SiLU(), nn.Linear(width, 1)
        )

    @staticmethod
    def _validate_residual_bound(
        name: str, value: Optional[float]
    ) -> Optional[float]:
        if value is None:
            return None
        bound = float(value)
        if not math.isfinite(bound) or bound <= 0.0:
            raise ValueError(f"{name} must be finite and positive when set")
        return bound

    def _bound_residual(
        self, name: str, residual: torch.Tensor
    ) -> torch.Tensor:
        bound = self.residual_logit_bounds[name]
        if bound is None:
            return residual
        # Dividing before tanh preserves an identity slope at zero while still
        # imposing a strict logit-amplitude safety bound.
        return bound * torch.tanh(residual / bound)

    @staticmethod
    def _mask(
        value: Optional[torch.Tensor],
        reference: torch.Tensor,
        *,
        name: str,
        default: float,
    ) -> torch.Tensor:
        if value is None:
            return torch.full_like(reference[:, :1], float(default))
        value = value.to(device=reference.device, dtype=reference.dtype)
        if value.shape != reference[:, :1].shape:
            raise ValueError(f"{name} must have shape {tuple(reference[:, :1].shape)}")
        if not bool(torch.isfinite(value).all()) or bool((value < 0).any()) or bool((value > 1).any()):
            raise ValueError(f"{name} must be finite and in [0,1]")
        return value

    def _optional_modality(
        self,
        value: Optional[torch.Tensor],
        *,
        channels: int,
        geometry_flat: torch.Tensor,
        leading: Tuple[int, ...],
        name: str,
    ) -> Optional[torch.Tensor]:
        if value is None:
            return None
        flat, modality_leading = _pair_flatten(value, channels=channels, name=name)
        if modality_leading != leading or flat.shape[-2:] != geometry_flat.shape[-2:]:
            raise ValueError(f"{name} must align with geometry_patch")
        flat = flat.to(device=geometry_flat.device, dtype=geometry_flat.dtype)
        if not bool(torch.isfinite(flat).all()):
            raise ValueError(f"{name} must be finite")
        return flat

    def forward(
        self,
        geometry_patch: torch.Tensor,
        *,
        depth_patch: Optional[torch.Tensor] = None,
        feature_patch: Optional[torch.Tensor] = None,
        semantic_patch: Optional[torch.Tensor] = None,
        depth_availability: Optional[torch.Tensor] = None,
        rgb_availability: Optional[torch.Tensor] = None,
        semantic_availability: Optional[torch.Tensor] = None,
        depth_confidence: Optional[torch.Tensor] = None,
        feature_confidence: Optional[torch.Tensor] = None,
        semantic_confidence: Optional[torch.Tensor] = None,
        g_vis: float = 1.0,
        g_depth: float = 1.0,
        g_feat: float = 1.0,
        g_sem: float = 1.0,
        unknown_mask: Optional[torch.Tensor] = None,
        cell_area_m2: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        gates = {
            "g_vis": _finite_gate("g_vis", g_vis),
            "g_depth": _finite_gate("g_depth", g_depth),
            "g_feat": _finite_gate("g_feat", g_feat),
            "g_sem": _finite_gate("g_sem", g_sem),
        }
        cell_area = float(cell_area_m2)
        if not math.isfinite(cell_area) or cell_area <= 0.0:
            raise ValueError("cell_area_m2 must be finite and positive")

        geometry, leading = _pair_flatten(
            geometry_patch, channels=self.geometry_channels, name="geometry_patch"
        )
        geometry = geometry.to(dtype=torch.float32 if not geometry_patch.is_floating_point() else geometry_patch.dtype)
        if not bool(torch.isfinite(geometry).all()):
            raise ValueError("geometry_patch must be finite")
        camera_geometry = None
        if self.camera_geometry_feature_residual is not None:
            camera_geometry = (
                geometry[:, 3:6]
                if gates["g_vis"] > 0.0
                else torch.zeros_like(geometry[:, 3:6])
            )
            # Preserve the accepted hard-map main path exactly.  Camera-derived
            # height/view-count/age can enter only through the fresh bounded
            # residual below, never through untrained legacy enc0 channels.
            geometry = geometry.clone()
            geometry[:, 3:6] = 0.0
        e0 = self.enc0(geometry)
        e1 = self.enc1(F.avg_pool2d(e0, 2, ceil_mode=True))
        bottleneck = self.bottleneck(e1)
        up = F.interpolate(bottleneck, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        decoded = self.dec0(torch.cat((e0, up), dim=1))
        camera_geometry_feature_residual = None
        if self.camera_geometry_feature_residual is not None:
            if camera_geometry is None:
                raise RuntimeError("camera geometry evidence was not retained")
            raw_camera_residual = self.camera_geometry_feature_residual(
                camera_geometry
            )
            bound = self.camera_geometry_feature_residual_bound
            camera_geometry_feature_residual = bound * torch.tanh(
                raw_camera_residual / bound
            ) * gates["g_vis"]
            decoded = decoded + camera_geometry_feature_residual
        base_logits = self.geometry_logits(decoded)

        if unknown_mask is None:
            unknown = (geometry[:, :1] > 0.5).to(dtype=geometry.dtype)
        else:
            unknown, unknown_leading = _pair_flatten(
                unknown_mask, channels=1, name="unknown_mask"
            )
            if (
                unknown_leading != leading
                or unknown.shape[-2:] != geometry.shape[-2:]
            ):
                raise ValueError("unknown_mask must align with geometry_patch")
            unknown = unknown.to(device=geometry.device, dtype=geometry.dtype)
            if bool((unknown < 0).any()) or bool((unknown > 1).any()):
                raise ValueError("unknown_mask must be in [0,1]")

        # Geometry-only is a hard causal input gate.  Applying a numerical
        # zero after parsing RGB-D would still read an input that this arm is
        # forbidden to consume, and would fail on deliberately invalid camera
        # payloads.  Skip all modality validation/evaluation when g_vis=0.
        if gates["g_vis"] == 0.0:
            depth = feature = semantic = None
        else:
            depth = (
                self._optional_modality(
                    depth_patch,
                    channels=self.depth_channels,
                    geometry_flat=geometry,
                    leading=leading,
                    name="depth_patch",
                )
                if gates["g_depth"] > 0.0
                else None
            )
            feature = (
                self._optional_modality(
                    feature_patch,
                    channels=self.feature_channels,
                    geometry_flat=geometry,
                    leading=leading,
                    name="feature_patch",
                )
                if gates["g_feat"] > 0.0
                else None
            )
            semantic = (
                self._optional_modality(
                    semantic_patch,
                    channels=self.semantic_channels,
                    geometry_flat=geometry,
                    leading=leading,
                    name="semantic_patch",
                )
                if gates["g_sem"] > 0.0
                else None
            )

        # Keep the geometry/depth/RGB occupancy field distinct from the
        # optional semantic occupancy correction.  The final selector may use
        # both, while Geometry Cross-Attention must remain invariant to every
        # semantic input (including confidence and availability).
        geometry_logits = base_logits
        residual_outputs: Dict[str, torch.Tensor] = {}
        if self.geometry_context_residual is not None:
            path_geometry = (
                geometry[:, 6:7]
                if self.geometry_channels > 6
                else torch.zeros_like(geometry[:, :1])
            )
            context_source = torch.cat(
                (geometry[:, :3], path_geometry), dim=1
            )
            context_features = torch.cat(
                tuple(
                    F.avg_pool2d(
                        context_source,
                        kernel_size=kernel_size,
                        stride=1,
                        padding=kernel_size // 2,
                        count_include_pad=False,
                    )
                    for kernel_size in self.geometry_context_kernel_sizes
                ),
                dim=1,
            )
            context_residual = self.geometry_context_residual(
                context_features
            )
            bound = self.geometry_context_residual_logit_bound
            context_residual = bound * torch.tanh(
                context_residual / bound
            )
            geometry_logits = geometry_logits + context_residual
            residual_outputs["geometry_context_residual_logits"] = (
                _restore_pair(context_residual, leading)
            )
        global_context_features = None
        if (
            self.geometry_global_context_residual is not None
            or self.occupancy_ranking_residual is not None
        ):
            zero_hard_channel = torch.zeros_like(geometry[:, :1])
            hard_geometry = torch.cat(
                tuple(
                    geometry[:, index : index + 1]
                    if self.geometry_channels > index
                    else zero_hard_channel
                    for index in range(3)
                ),
                dim=1,
            )
            path_geometry = (
                geometry[:, 6:7]
                if self.geometry_channels > 6
                else zero_hard_channel
            )
            global_context_source = torch.cat(
                (decoded, hard_geometry, path_geometry), dim=1
            )
            height, width = global_context_source.shape[-2:]
            global_context_features = torch.cat(
                tuple(
                    F.interpolate(
                        F.adaptive_avg_pool2d(
                            global_context_source,
                            output_size=(
                                min(pool_size, height),
                                min(pool_size, width),
                            ),
                        ),
                        size=(height, width),
                        mode="bilinear",
                        align_corners=False,
                    )
                    for pool_size in self.geometry_global_context_pool_sizes
                ),
                dim=1,
            )
        if self.geometry_global_context_residual is not None:
            if global_context_features is None:
                raise RuntimeError("global geometry context was not materialized")
            global_context_residual = self.geometry_global_context_residual(
                global_context_features
            )
            bound = self.geometry_global_context_residual_logit_bound
            global_context_residual = bound * torch.tanh(
                global_context_residual / bound
            )
            geometry_logits = geometry_logits + global_context_residual
            residual_outputs[
                "geometry_global_context_residual_logits"
            ] = _restore_pair(global_context_residual, leading)
        modality_masks: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        modality_specs = (
            ("depth", depth, depth_availability, depth_confidence, gates["g_depth"], self.depth_residual),
            ("feature", feature, rgb_availability, feature_confidence, gates["g_feat"], self.feature_residual),
            ("semantic", semantic, semantic_availability, semantic_confidence, gates["g_sem"], self.semantic_residual),
        )
        for name, modality, availability, confidence, channel_gate, residual_module in modality_specs:
            if gates["g_vis"] > 0.0 and channel_gate > 0.0:
                if modality is None:
                    raise ValueError(
                        f"enabled {name} residual requires an explicit {name} patch"
                    )
                if availability is None or confidence is None:
                    raise ValueError(
                        f"enabled {name} residual requires explicit availability "
                        "and confidence"
                    )
            if modality is None:
                residual = torch.zeros_like(base_logits)
            else:
                availability_flat, mask_leading = _pair_flatten(
                    availability,
                    channels=1,
                    name=f"{name}_availability",
                )
                if mask_leading != leading:
                    raise ValueError(f"{name} masks must align with geometry_patch")
                confidence_flat, confidence_leading = _pair_flatten(
                    confidence,
                    channels=1,
                    name=f"{name}_confidence",
                )
                if confidence_leading != leading:
                    raise ValueError(f"{name} masks must align with geometry_patch")
                availability_flat = self._mask(
                    availability_flat, modality, name=f"{name}_availability", default=1.0
                )
                confidence_flat = self._mask(
                    confidence_flat, modality, name=f"{name}_confidence", default=1.0
                )
                residual = residual_module(
                    torch.cat((modality, availability_flat, confidence_flat), dim=1)
                ) * availability_flat * confidence_flat
                residual = self._bound_residual(name, residual)
                modality_masks[name] = (availability_flat, confidence_flat)
            residual_outputs[f"{name}_residual_logits"] = _restore_pair(residual, leading)
            occupancy_gate = (
                0.0
                if name == "semantic" and not self.semantic_to_occupancy
                else channel_gate
            )
            effective_residual = gates["g_vis"] * occupancy_gate * residual
            residual_outputs[f"{name}_effective_residual_logits"] = (
                _restore_pair(effective_residual, leading)
            )
            if name != "semantic":
                geometry_logits = geometry_logits + effective_residual

        raw_semantic_residual = residual_outputs[
            "semantic_residual_logits"
        ].reshape_as(base_logits)
        raw_semantic_effective_residual = residual_outputs[
            "semantic_effective_residual_logits"
        ].reshape_as(base_logits)
        residual_outputs["semantic_observation_residual_logits"] = (
            _restore_pair(raw_semantic_residual, leading)
        )
        geometry_probability = torch.sigmoid(geometry_logits)
        geometry_uncertainty = (
            4.0 * geometry_probability * (1.0 - geometry_probability)
        )

        embedding_map = self.embedding(decoded)
        geometry_embedding = F.adaptive_avg_pool2d(embedding_map, 1).flatten(1)
        semantic_embedding = torch.zeros_like(geometry_embedding)
        semantic_embedding_map = torch.zeros_like(embedding_map)
        semantic_world_embedding_map = torch.zeros_like(embedding_map)
        semantic_outputs: Dict[str, torch.Tensor] = {}
        semantic_availability_map = torch.zeros_like(unknown)
        semantic_confidence_map = torch.zeros_like(unknown)
        if self.semantic_affordance is not None:
            semantic_shape = (
                geometry.shape[0],
                self.semantic_affordance.target_channels,
                geometry.shape[-2],
                geometry.shape[-1],
            )
            if gates["g_vis"] > 0.0 and gates["g_sem"] > 0.0:
                if semantic is None or "semantic" not in modality_masks:
                    raise ValueError(
                        "enabled semantic affordance branch requires semantic evidence masks"
                    )
                semantic_availability, semantic_confidence = modality_masks["semantic"]
                semantic_availability_map = semantic_availability
                semantic_confidence_map = semantic_confidence
                path_relevance = (
                    geometry[:, 6:7]
                    if self.geometry_channels > 6
                    else torch.zeros_like(unknown)
                )
                relevance = torch.maximum(unknown, path_relevance.clamp(0.0, 1.0))
                semantic_outputs = self.semantic_affordance(
                    semantic,
                    semantic_availability,
                    semantic_confidence,
                    relevance,
                )
                # The decoded semantic representation belongs to the
                # dedicated Semantic K/V stream even when semantic evidence
                # is forbidden from entering the legacy physical readouts.
                semantic_world_embedding_map = semantic_outputs[
                    "semantic_affordance_embedding_map"
                ] * (gates["g_vis"] * gates["g_sem"])
                if self.semantic_to_consequence_readouts:
                    semantic_embedding = semantic_outputs[
                        "semantic_affordance_embedding"
                    ] * (gates["g_vis"] * gates["g_sem"])
                    semantic_embedding_map = semantic_world_embedding_map
                if self.semantic_opportunity_delta_enabled:
                    semantic_outputs["semantic_opportunity_delta"] = (
                        semantic_outputs["semantic_opportunity_delta"]
                        * (gates["g_vis"] * gates["g_sem"])
                    )
                    semantic_outputs["semantic_opportunity_delta_map"] = (
                        semantic_outputs["semantic_opportunity_delta_map"]
                        * (gates["g_vis"] * gates["g_sem"])
                    )
            else:
                semantic_outputs = {
                    "semantic_completion_logits": geometry.new_zeros(semantic_shape),
                    "semantic_completion_probability": geometry.new_full(
                        semantic_shape,
                        1.0 / float(self.semantic_affordance.target_channels),
                    ),
                    "semantic_neighborhood_prior_probability": geometry.new_full(
                        semantic_shape,
                        1.0 / float(self.semantic_affordance.target_channels),
                    ),
                    "semantic_learned_residual_logits": geometry.new_zeros(
                        semantic_shape
                    ),
                    "semantic_affordance_embedding_map": semantic_embedding_map,
                    "semantic_affordance_embedding": semantic_embedding,
                    "semantic_affordance_decoded_map": geometry.new_zeros(
                        (
                            geometry.shape[0],
                            self.semantic_affordance.hidden_channels,
                            *geometry.shape[-2:],
                        )
                    ),
                    "semantic_content_presence_map": geometry.new_zeros(
                        (geometry.shape[0], 1, *geometry.shape[-2:])
                    ),
                    "semantic_support_fraction": geometry.new_zeros(
                        (geometry.shape[0], 1)
                    ),
                    "semantic_relevant_support_fraction": geometry.new_zeros(
                        (geometry.shape[0], 1)
                    ),
                }
                if self.semantic_opportunity_delta_enabled:
                    semantic_outputs.update(
                        {
                            "semantic_opportunity_delta_map": geometry.new_zeros(
                                (geometry.shape[0], 1, *geometry.shape[-2:])
                            ),
                            "semantic_opportunity_delta": geometry.new_zeros(
                                (geometry.shape[0],)
                            ),
                        }
                    )
        semantic_completion_occupancy_residual = torch.zeros_like(base_logits)
        if self.semantic_occupancy_residual is not None:
            semantic_probability_for_occupancy = semantic_outputs[
                "semantic_completion_probability"
            ]
            semantic_content_for_occupancy = semantic_outputs[
                "semantic_content_presence_map"
            ]
            semantic_entropy_for_occupancy = -(
                semantic_probability_for_occupancy.clamp_min(1.0e-8)
                * semantic_probability_for_occupancy.clamp_min(1.0e-8).log()
            ).sum(dim=1, keepdim=True) / math.log(
                max(int(semantic_probability_for_occupancy.shape[1]), 2)
            )
            pair_has_semantic_for_occupancy = (
                semantic_content_for_occupancy.amax(
                    dim=(-2, -1), keepdim=True
                )
            )
            semantic_completion_occupancy_residual = (
                self.semantic_occupancy_residual(
                    torch.cat(
                        (
                            semantic_outputs[
                                "semantic_affordance_decoded_map"
                            ],
                            semantic_probability_for_occupancy,
                            semantic_entropy_for_occupancy,
                            semantic_availability_map,
                            semantic_confidence_map,
                            semantic_content_for_occupancy,
                        ),
                        dim=1,
                    )
                )
                * pair_has_semantic_for_occupancy
            )
            semantic_completion_occupancy_residual = self._bound_residual(
                "semantic", semantic_completion_occupancy_residual
            )

        residual_outputs[
            "semantic_completion_occupancy_residual_logits"
        ] = _restore_pair(semantic_completion_occupancy_residual, leading)
        selected_semantic_residual = (
            semantic_completion_occupancy_residual
            if self.semantic_occupancy_source == "decoded_affordance"
            else raw_semantic_residual
        )
        semantic_occupancy_gate = (
            gates["g_vis"] * gates["g_sem"]
            if self.semantic_to_occupancy
            else 0.0
        )
        semantic_occupancy_residual = (
            semantic_occupancy_gate * selected_semantic_residual
        )
        residual_outputs["semantic_residual_logits"] = _restore_pair(
            selected_semantic_residual, leading
        )
        residual_outputs["semantic_effective_residual_logits"] = (
            _restore_pair(semantic_occupancy_residual, leading)
        )
        # Retain the old value only as an explicit audit field.  It is not
        # summed when decoded_affordance owns the semantic occupancy route.
        residual_outputs["semantic_observation_effective_residual_logits"] = (
            _restore_pair(raw_semantic_effective_residual, leading)
        )

        proper_logits = geometry_logits + semantic_occupancy_residual
        occupancy_ranking_residual = torch.zeros_like(proper_logits)
        if self.occupancy_ranking_residual is not None:
            if global_context_features is None:
                raise RuntimeError("global ranking context was not materialized")
            raw_ranking_residual = self.occupancy_ranking_residual(
                # Rank supervision may shape only the dedicated bounded
                # residual.  Detaching the shared decoded/global context is
                # necessary in addition to detaching ``proper_logits`` below;
                # otherwise rank-only loss silently trains enc0/enc1/
                # bottleneck/dec0 through this module's input activations.
                global_context_features.detach()
            )
            # Bound each pre-centering value to half the public limit.  The
            # subtraction below can at most double its amplitude, so the final
            # residual remains strictly bounded while having exactly zero mean
            # over each pair's unknown/supervised region.
            half_bound = 0.5 * self.occupancy_ranking_residual_logit_bound
            bounded_ranking_residual = half_bound * torch.tanh(
                raw_ranking_residual / half_bound
            )
            # Hidden-bin metrics and pairwise ranking pool every supervised
            # bin in one DataLoader sample.  Training currently requires
            # batch_size=1, so this flattened N×M×H×W support is exactly the
            # metric group.  Boolean support also gives fractional boundary
            # bins the same weight as every other deployed bin.
            ranking_support = (unknown > 0.0).to(dtype=unknown.dtype)
            ranking_count = ranking_support.sum().clamp_min(1.0)
            ranking_mean = (
                bounded_ranking_residual * ranking_support
            ).sum() / ranking_count
            occupancy_ranking_residual = (
                bounded_ranking_residual - ranking_mean
            ) * ranking_support
        if self.occupancy_ranking_residual is not None:
            residual_outputs["occupancy_ranking_residual_logits"] = (
                _restore_pair(occupancy_ranking_residual, leading)
            )
        logits = proper_logits + occupancy_ranking_residual
        # Both training views are numerically identical to the deployed logit.
        # Proper objectives calibrate the actual deployed sum, while ranking
        # objectives update only the centered residual and cannot drag the
        # probability branch away from its proper-score optimum.
        proper_training_logits = logits
        ranking_training_logits = (
            proper_logits.detach() + occupancy_ranking_residual
        )
        probability = torch.sigmoid(logits)
        uncertainty = 4.0 * probability * (1.0 - probability)
        embedding = geometry_embedding + semantic_embedding

        # Geometry and semantic remain separate K/V sources.  Geometry tokens
        # contain decoded structure and explicit physical fields only.  The
        # semantic map is pair-gated by actual semantic content, so the
        # mask-only control cannot exploit position/confidence as a hidden
        # geometry shortcut after training.
        path_tube = (
            geometry[:, 6:7]
            if self.geometry_channels > 6
            else torch.zeros_like(unknown)
        )
        geometry_world_map = torch.cat(
            (
                embedding_map,
                geometry_probability,
                geometry_uncertainty,
                geometry[:, 0:1],
                geometry[:, 1:2],
                unknown,
                path_tube,
                residual_outputs["depth_effective_residual_logits"].reshape_as(
                    base_logits
                ),
                residual_outputs["feature_effective_residual_logits"].reshape_as(
                    base_logits
                ),
            ),
            dim=1,
        )
        semantic_world_map = None
        if self.semantic_affordance is not None:
            semantic_world_gate = gates["g_vis"] * gates["g_sem"]
            semantic_probability = semantic_outputs[
                "semantic_completion_probability"
            ]
            semantic_content = semantic_outputs[
                "semantic_content_presence_map"
            ]
            pair_has_semantic = semantic_content.amax(
                dim=(-2, -1), keepdim=True
            )
            class_count = int(semantic_probability.shape[1])
            entropy_denominator = math.log(max(class_count, 2))
            semantic_entropy = -(
                semantic_probability.clamp_min(1.0e-8)
                * semantic_probability.clamp_min(1.0e-8).log()
            ).sum(dim=1, keepdim=True) / entropy_denominator
            semantic_world_map = torch.cat(
                (
                    semantic_world_embedding_map,
                    semantic_probability,
                    semantic_entropy,
                    semantic_availability_map,
                    semantic_confidence_map,
                    residual_outputs["semantic_residual_logits"].reshape_as(
                        base_logits
                    ),
                    semantic_content,
                ),
                dim=1,
            ) * pair_has_semantic * semantic_world_gate

        consequence_probability = probability
        consequence_uncertainty = uncertainty
        consequence_embedding = embedding
        if self.consequence_detach_completion_features:
            consequence_probability = consequence_probability.detach()
            consequence_uncertainty = consequence_uncertainty.detach()
            consequence_embedding = consequence_embedding.detach()
        unknown_count = unknown.sum(dim=(-2, -1)).clamp_min(1.0)
        discovery_delta = (
            ((1.0 - consequence_probability) * unknown).sum(dim=(-2, -1))
            * cell_area
        )
        uncertainty_scalar = (
            (consequence_uncertainty * unknown).sum(dim=(-2, -1))
            / unknown_count
        )
        occupancy_mean = (
            (consequence_probability * unknown).sum(dim=(-2, -1))
            / unknown_count
        )
        free_mean = (
            ((1.0 - consequence_probability) * unknown).sum(dim=(-2, -1))
            / unknown_count
        )
        visible_fraction = (unknown <= 0.0).to(probability.dtype).mean(dim=(-2, -1))
        readout_input = torch.cat(
            (
                consequence_embedding,
                occupancy_mean,
                free_mean,
                uncertainty_scalar,
                visible_fraction,
            ),
            dim=1,
        )
        detour_positive_magnitude = F.softplus(
            self.detour_head(readout_input)
        )
        detour_has_logit = None
        detour_has_probability = None
        if self.detour_has_head is not None:
            detour_has_logit = self.detour_has_head(readout_input)
            # BCEWithLogits pos_weight changes the optimum raw logit by
            # +log(weight). Undo that train-only class-prior shift before the
            # probability enters the physical expected-detour product.
            detour_has_probability = torch.sigmoid(
                detour_has_logit
                - math.log(self.detour_hurdle_presence_positive_weight)
            )
            detour_delta = (
                detour_has_probability * detour_positive_magnitude
            )
        else:
            detour_delta = detour_positive_magnitude
        path_support = path_tube.clamp(0.0, 1.0)
        path_support_count = path_support.sum(dim=(-2, -1))
        path_obstacle_probability = (
            (probability * path_support).sum(dim=(-2, -1))
            / path_support_count.clamp_min(1.0)
        ) * (path_support_count > 0.0).to(probability.dtype)
        path_risk_probability = (
            path_obstacle_probability.detach()
            if self.reachability_path_risk_detach_occupancy
            else path_obstacle_probability
        )
        reachability_path_risk_logit = (
            -self.reachability_path_risk_logit_scale
            * (
                path_risk_probability
                - self.reachability_path_risk_reference_probability
            )
            * (path_support_count > 0.0).to(probability.dtype)
            if self.reachability_path_risk_prior_enabled
            else torch.zeros_like(path_obstacle_probability)
        )
        learned_reachability_logit = self.reachability_head(readout_input)
        learned_reachability_residual = learned_reachability_logit
        if self.reachability_learned_residual_row_centered:
            if len(leading) < 2:
                raise ValueError(
                    "row-centered Reachability requires explicit robot and "
                    "candidate axes"
                )
            reachability_output = self.reachability_head[-1]
            if (
                not isinstance(reachability_output, nn.Linear)
                or reachability_output.bias is None
                or int(reachability_output.out_features) != 1
            ):
                raise RuntimeError(
                    "row-centered Reachability requires a scalar biased output"
                )
            fixed_bias = reachability_output.bias.reshape(1)
            learned_reachability_residual = (
                learned_reachability_logit.reshape(*leading) - fixed_bias
            )
            learned_reachability_residual = (
                learned_reachability_residual
                - learned_reachability_residual.mean(dim=-1, keepdim=True)
            )
            reachability_logit = (
                fixed_bias
                + learned_reachability_residual
                + reachability_path_risk_logit.reshape(*leading)
            )
        else:
            reachability_logit = (
                learned_reachability_logit + reachability_path_risk_logit
            ).reshape(*leading)
            learned_reachability_residual = learned_reachability_logit.reshape(
                *leading
            )

        output: Dict[str, torch.Tensor] = {
            "geometry_occupancy_logits": _restore_pair(
                geometry_logits, leading
            ),
            "geometry_occupancy_probability": _restore_pair(
                geometry_probability, leading
            ),
            "geometry_occupancy_uncertainty_map": _restore_pair(
                geometry_uncertainty, leading
            ),
            "occupancy_logits": _restore_pair(logits, leading),
            "occupancy_probability": _restore_pair(probability, leading),
            "occupancy_uncertainty_map": _restore_pair(uncertainty, leading),
            "completion_embedding_map": _restore_pair(
                embedding_map + semantic_embedding_map, leading
            ),
            "geometry_world_feature_map": _restore_pair(
                geometry_world_map, leading
            ),
            "semantic_world_embedding_map": _restore_pair(
                semantic_world_embedding_map, leading
            ),
            "geometry_completion_embedding": geometry_embedding.reshape(
                *leading, self.embedding_dim
            ),
            "completion_embedding": embedding.reshape(*leading, self.embedding_dim),
            "discovery_delta": discovery_delta.reshape(*leading),
            "detour_delta": detour_delta.reshape(*leading),
            "reachability_logit": reachability_logit,
            "reachability_probability": torch.sigmoid(reachability_logit),
            "viability_probability": torch.sigmoid(reachability_logit),
            "reachability_learned_logit_residual": (
                learned_reachability_residual
            ),
            "reachability_path_obstacle_probability": (
                path_obstacle_probability.reshape(*leading)
            ),
            "reachability_path_support_map": _restore_pair(
                path_support, leading
            ),
            "reachability_path_risk_logit": (
                reachability_path_risk_logit.reshape(*leading)
            ),
            "reachability_path_risk_occupancy_detached": (
                self.reachability_path_risk_detach_occupancy
            ),
            "occupancy_uncertainty": uncertainty_scalar.reshape(*leading),
            "geometry_occupancy_uncertainty": (
                (
                    geometry_uncertainty * unknown
                ).sum(dim=(-2, -1))
                / unknown_count
            ).reshape(*leading),
            "unknown_cell_count": unknown_count.reshape(*leading),
            "map_freshness": (
                1.0
                - (
                    geometry[:, 5:6].clamp(0.0, 1.0) * unknown
                ).sum(dim=(-2, -1))
                / unknown_count
            ).reshape(*leading),
            "semantic_availability_fraction": semantic_availability_map.mean(
                dim=(-2, -1)
            ).reshape(*leading)
            * (gates["g_vis"] * gates["g_sem"]),
            "semantic_confidence_fraction": semantic_confidence_map.mean(
                dim=(-2, -1)
            ).reshape(*leading)
            * (gates["g_vis"] * gates["g_sem"]),
        }
        if detour_has_logit is not None:
            output.update(
                {
                    "detour_has_logit": detour_has_logit.reshape(*leading),
                    "detour_has_probability": (
                        detour_has_probability.reshape(*leading)
                    ),
                    "detour_positive_magnitude": (
                        detour_positive_magnitude.reshape(*leading)
                    ),
                }
            )
        if self.occupancy_ranking_residual is not None:
            # Default-off configurations intentionally omit these views so
            # historical rank losses retain their original base-logit gradient.
            output["occupancy_proper_logits"] = _restore_pair(
                proper_logits, leading
            )
            output["occupancy_proper_training_logits"] = _restore_pair(
                proper_training_logits, leading
            )
            output["occupancy_ranking_training_logits"] = _restore_pair(
                ranking_training_logits, leading
            )
        if semantic_world_map is not None:
            output["semantic_world_feature_map"] = _restore_pair(
                semantic_world_map, leading
            )
        for name, value in semantic_outputs.items():
            semantic_outputs[name] = _restore_pair(value, leading)
        output.update(semantic_outputs)
        output.update(residual_outputs)
        if camera_geometry_feature_residual is not None:
            output["camera_geometry_feature_residual_map"] = _restore_pair(
                camera_geometry_feature_residual, leading
            )
        return output


class PairConditionedWorldCrossAttention(nn.Module):
    """Robot--frontier conditioned dual attention over local world tokens.

    ``pair_query`` is the scorer representation produced after graph,
    temporal, frontier and path fusion.  Resource and teammate context are
    supplied separately so gates do not have to reconstruct those quantities
    from pixels.  Three role queries read path, frontier and beyond-frontier
    evidence from geometry and semantics independently.

    Every projection back into a public or physical outcome is zero
    initialized.  A newly enabled block is therefore an exact residual bypass
    of its checkpoint anchor while still receiving gradients in the first
    optimization step through the final projections.
    """

    _ROLE_PATCH_MIN_CHANNELS = 9
    _TARGET_POCKET_CHANNEL = 3
    _PATH_CHANNEL = 5
    _ROBOT_CHANNEL = 6
    _FRONTIER_CHANNEL = 8
    _RELIABILITY_DIM = 7

    def __init__(
        self,
        *,
        d_score: int,
        pair_context_dim: int,
        geometry_channels: int,
        semantic_channels: int,
        token_dim: int = 64,
        num_heads: int = 4,
        token_grid_size: int = 8,
        dropout: float = 0.0,
        physical_semantic_bound: float = 0.25,
        representation_residual_scale: float = 1.0,
        reachability_logit_residual_bound: float = 2.0,
        detour_log_residual_bound: float = 0.5,
        reachability_residual_row_centered: bool = False,
    ) -> None:
        super().__init__()
        self.d_score = int(d_score)
        self.pair_context_dim = int(pair_context_dim)
        self.geometry_channels = int(geometry_channels)
        self.semantic_channels = int(semantic_channels)
        self.token_dim = int(token_dim)
        self.num_heads = int(num_heads)
        self.token_grid_size = int(token_grid_size)
        self.physical_semantic_bound = float(physical_semantic_bound)
        self.representation_residual_scale = float(
            representation_residual_scale
        )
        self.reachability_logit_residual_bound = float(
            reachability_logit_residual_bound
        )
        self.detour_log_residual_bound = float(detour_log_residual_bound)
        self.reachability_residual_row_centered = bool(
            reachability_residual_row_centered
        )
        if min(
            self.d_score,
            self.pair_context_dim,
            self.geometry_channels,
            self.semantic_channels,
            self.token_dim,
            self.num_heads,
            self.token_grid_size,
        ) <= 0:
            raise ValueError("world-attention dimensions must be positive")
        if self.token_dim % self.num_heads != 0:
            raise ValueError("world-attention token_dim must divide num_heads")
        for name, value, upper in (
            ("dropout", float(dropout), 1.0),
            ("physical_semantic_bound", self.physical_semantic_bound, 1.0),
            (
                "representation_residual_scale",
                self.representation_residual_scale,
                float("inf"),
            ),
            (
                "reachability_logit_residual_bound",
                self.reachability_logit_residual_bound,
                float("inf"),
            ),
            (
                "detour_log_residual_bound",
                self.detour_log_residual_bound,
                float("inf"),
            ),
        ):
            if not math.isfinite(value) or value < 0.0 or value > upper:
                raise ValueError(f"{name} is outside its supported range")

        # Each spatial role owns an independent query function.  The shared
        # pair state is augmented with role support/presence/distance facts;
        # this is intentionally not Q_base + a learned role embedding.
        query_input_dim = self.d_score + self.pair_context_dim + 4
        self.role_query_projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(query_input_dim + 3, self.token_dim),
                    nn.LayerNorm(self.token_dim),
                    nn.SiLU(),
                    nn.Linear(self.token_dim, self.token_dim),
                )
                for name in WORLD_ATTENTION_ROLE_NAMES
            }
        )

        self.geometry_token_projection = nn.Linear(
            self.geometry_channels, self.token_dim, bias=False
        )
        self.semantic_token_projection = nn.Linear(
            self.semantic_channels, self.token_dim, bias=False
        )
        # Geometry and semantic positions are deliberately disjoint.  Semantic
        # confidence/availability must never alter Geometry K/V.
        # Geometry: x/y, distance-to-robot/frontier/path, beyond, unknown,
        # uncertainty.  Semantic: x/y, distance-to-frontier/path, confidence,
        # availability.
        self.geometry_position_projection = nn.Linear(
            8, self.token_dim, bias=False
        )
        self.semantic_position_projection = nn.Linear(
            6, self.token_dim, bias=False
        )
        self.geometry_token_norm = nn.LayerNorm(self.token_dim)
        self.semantic_token_norm = nn.LayerNorm(self.token_dim)
        self.map_attention = nn.MultiheadAttention(
            self.token_dim,
            self.num_heads,
            dropout=float(dropout),
            bias=False,
            batch_first=True,
        )
        self.semantic_attention = nn.MultiheadAttention(
            self.token_dim,
            self.num_heads,
            dropout=float(dropout),
            bias=False,
            batch_first=True,
        )
        gate_input_dim = (
            self.d_score + self.pair_context_dim + self._RELIABILITY_DIM
        )
        self.map_role_selectors = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(query_input_dim, self.token_dim),
                    nn.SiLU(),
                    nn.Linear(
                        self.token_dim, len(WORLD_ATTENTION_ROLE_NAMES)
                    ),
                )
                for name in WORLD_ATTENTION_OUTCOME_NAMES
            }
        )
        self.semantic_role_selectors = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(gate_input_dim, self.token_dim),
                    nn.SiLU(),
                    nn.Linear(
                        self.token_dim, len(WORLD_ATTENTION_ROLE_NAMES)
                    ),
                )
                for name in WORLD_ATTENTION_OUTCOME_NAMES
            }
        )
        self.joint_interactions = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(self.token_dim * 3, self.token_dim),
                    nn.SiLU(),
                    nn.Linear(self.token_dim, self.token_dim),
                )
                for name in WORLD_ATTENTION_OUTCOME_NAMES
            }
        )
        self.outcome_gates = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(gate_input_dim, self.token_dim),
                    nn.SiLU(),
                    nn.Linear(self.token_dim, 3),
                )
                for name in WORLD_ATTENTION_OUTCOME_NAMES
            }
        )
        # Affine-free per-modality normalization precedes gates.  There is no
        # LayerNorm after the weighted sum, so physical_semantic_bound remains
        # an actual amplitude bound instead of being divided away.
        self.context_normalization = nn.LayerNorm(
            self.token_dim, elementwise_affine=False
        )
        self.representation_projections = nn.ModuleDict(
            {
                name: nn.Linear(self.token_dim, self.d_score, bias=False)
                for name in ("score", "opportunity", "travel", "comm")
            }
        )
        self.reachability_projection = nn.Linear(
            self.token_dim, 1, bias=False
        )
        self.detour_projection = nn.Linear(self.token_dim, 1, bias=False)
        for projection in self.representation_projections.values():
            nn.init.zeros_(projection.weight)
        nn.init.zeros_(self.reachability_projection.weight)
        nn.init.zeros_(self.detour_projection.weight)

    @staticmethod
    def _pool_map(
        value: torch.Tensor,
        *,
        channels: int,
        leading: Tuple[int, int],
        grid_size: int,
        name: str,
        maximum: bool = False,
    ) -> torch.Tensor:
        expected_prefix = (*leading, int(channels))
        if value.dim() != 5 or tuple(value.shape[:3]) != expected_prefix:
            raise ValueError(
                f"{name} must have shape [N,M,{channels},H,W]"
            )
        flat = value.reshape(-1, channels, value.shape[-2], value.shape[-1])
        if not bool(torch.isfinite(flat).all()):
            raise ValueError(f"{name} must be finite")
        if maximum:
            return F.adaptive_max_pool2d(flat, (grid_size, grid_size))
        return F.adaptive_avg_pool2d(flat, (grid_size, grid_size))

    @staticmethod
    def _distance_to_support(
        support: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Normalized nearest-support distance for each pooled token."""

        active = support.flatten(1) > 0.0
        pairwise = torch.cdist(positions, positions, p=2) / math.sqrt(2.0)
        distances = pairwise.unsqueeze(0).masked_fill(
            ~active.unsqueeze(1), 2.0
        ).amin(dim=-1)
        fallback = torch.ones_like(distances)
        return torch.where(active.any(dim=1, keepdim=True), distances, fallback)

    def _role_maps(
        self,
        role_patch: torch.Tensor,
        *,
        leading: Tuple[int, int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        if role_patch.dim() != 5 or tuple(role_patch.shape[:2]) != leading:
            raise ValueError("world-attention role_patch must have shape [N,M,C,H,W]")
        if int(role_patch.shape[2]) < self._ROLE_PATCH_MIN_CHANNELS:
            raise ValueError("world-attention role_patch has too few channels")
        patch = role_patch.to(device=device)
        if patch.dtype == torch.uint8:
            patch = patch.to(dtype=dtype) / 255.0
        else:
            patch = patch.to(dtype=dtype)
            if not bool(torch.isfinite(patch).all()):
                raise ValueError("world-attention role_patch must be finite")
            if bool((patch < 0.0).any()):
                raise ValueError("world-attention role_patch must be non-negative")
            if bool((patch > 1.0 + 1.0e-6).any()):
                patch = patch / 255.0
        if bool((patch > 1.0 + 1.0e-6).any()):
            raise ValueError("world-attention role_patch must encode fractions")
        selected = torch.stack(
            (
                patch[:, :, self._TARGET_POCKET_CHANNEL],
                patch[:, :, self._PATH_CHANNEL],
                patch[:, :, self._ROBOT_CHANNEL],
                patch[:, :, self._FRONTIER_CHANNEL],
            ),
            dim=2,
        )
        pooled = self._pool_map(
            selected,
            channels=4,
            leading=leading,
            grid_size=self.token_grid_size,
            name="world-attention selected role patch",
            maximum=True,
        )
        return {
            "beyond": pooled[:, 0:1],
            "path": pooled[:, 1:2],
            "robot": pooled[:, 2:3],
            "frontier": pooled[:, 3:4],
        }

    @staticmethod
    def _pair_scalar(
        outputs: Mapping[str, torch.Tensor],
        name: str,
        *,
        leading: Tuple[int, int],
        reference: torch.Tensor,
    ) -> torch.Tensor:
        value = outputs.get(name)
        if value is None:
            raise ValueError(f"world attention requires completion output {name}")
        value = value.to(device=reference.device, dtype=reference.dtype)
        if tuple(value.shape) == leading:
            return value.reshape(-1, 1)
        if tuple(value.shape) == (*leading, 1):
            return value.reshape(-1, 1)
        raise ValueError(f"completion output {name} must align with [N,M]")

    def forward(
        self,
        pair_query: torch.Tensor,
        completion_outputs: Mapping[str, torch.Tensor],
        *,
        pair_context: torch.Tensor,
        role_patch: torch.Tensor,
        communication_freshness: torch.Tensor,
        use_semantic_tokens: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if pair_query.dim() != 3 or int(pair_query.shape[-1]) != self.d_score:
            raise ValueError("pair_query must have shape [N,M,d_score]")
        leading = (int(pair_query.shape[0]), int(pair_query.shape[1]))
        if tuple(pair_context.shape) != (*leading, self.pair_context_dim):
            raise ValueError(
                "pair_context must match [N,M,pair_context_dim]"
            )
        if not bool(torch.isfinite(pair_context).all()):
            raise ValueError("pair_context must be finite")

        geometry_value = completion_outputs.get("geometry_world_feature_map")
        if geometry_value is None:
            raise ValueError("world attention requires a geometry feature map")
        geometry_map = self._pool_map(
            geometry_value.to(device=pair_query.device, dtype=pair_query.dtype),
            channels=self.geometry_channels,
            leading=leading,
            grid_size=self.token_grid_size,
            name="geometry_world_feature_map",
        )
        semantic_map = None
        if use_semantic_tokens:
            semantic_value = completion_outputs.get("semantic_world_feature_map")
            if semantic_value is None:
                raise ValueError(
                    "enabled semantic world attention requires a semantic feature map"
                )
            semantic_map = self._pool_map(
                semantic_value.to(
                    device=pair_query.device, dtype=pair_query.dtype
                ),
                channels=self.semantic_channels,
                leading=leading,
                grid_size=self.token_grid_size,
                name="semantic_world_feature_map",
            )
        roles = self._role_maps(
            role_patch,
            leading=leading,
            dtype=pair_query.dtype,
            device=pair_query.device,
        )
        batch = int(geometry_map.shape[0])
        grid = self.token_grid_size
        token_count = grid * grid
        axis = torch.linspace(
            0.0, 1.0, grid, device=pair_query.device, dtype=pair_query.dtype
        )
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        positions = torch.stack((xx, yy), dim=-1).reshape(token_count, 2)
        d_robot = self._distance_to_support(roles["robot"], positions)
        d_frontier = self._distance_to_support(roles["frontier"], positions)
        d_path = self._distance_to_support(roles["path"], positions)
        d_beyond = self._distance_to_support(roles["beyond"], positions)

        geometry_tokens_raw = geometry_map.flatten(2).transpose(1, 2)
        # Geometry layout is embedding + probability, uncertainty, known-free,
        # known-occupied, unknown, path, depth residual and feature residual.
        geometry_embedding_dim = self.geometry_channels - 8
        uncertainty = geometry_tokens_raw[..., geometry_embedding_dim + 1]
        unknown = geometry_tokens_raw[..., geometry_embedding_dim + 4]
        expanded_positions = positions.unsqueeze(0).expand(batch, -1, -1)
        beyond_tokens = roles["beyond"].flatten(2).transpose(1, 2)
        geometry_position_features = torch.cat(
            (
                expanded_positions * 2.0 - 1.0,
                d_robot.unsqueeze(-1),
                d_frontier.unsqueeze(-1),
                d_path.unsqueeze(-1),
                beyond_tokens,
                unknown.unsqueeze(-1),
                uncertainty.unsqueeze(-1),
            ),
            dim=-1,
        )
        geometry_tokens = self.geometry_token_norm(
            self.geometry_token_projection(geometry_tokens_raw)
            + self.geometry_position_projection(geometry_position_features)
        )
        semantic_valid_tokens = torch.zeros(
            (batch, token_count),
            device=pair_query.device,
            dtype=torch.bool,
        )
        semantic_tokens = pair_query.new_zeros(
            (batch, token_count, self.token_dim)
        )
        if use_semantic_tokens:
            if semantic_map is None:
                raise RuntimeError("semantic map was not prepared")
            semantic_tokens_raw = semantic_map.flatten(2).transpose(1, 2)
            # Semantic layout ends in entropy, availability, confidence,
            # residual and content presence, independent of ontology width.
            semantic_availability = semantic_tokens_raw[..., -4]
            semantic_confidence = semantic_tokens_raw[..., -3]
            semantic_content = semantic_tokens_raw[..., -1].clamp(0.0, 1.0)
            semantic_position_features = torch.cat(
                (
                    expanded_positions * 2.0 - 1.0,
                    d_frontier.unsqueeze(-1),
                    d_path.unsqueeze(-1),
                    semantic_confidence.unsqueeze(-1),
                    semantic_availability.unsqueeze(-1),
                ),
                dim=-1,
            )
            semantic_tokens = self.semantic_token_norm(
                self.semantic_token_projection(semantic_tokens_raw)
                + self.semantic_position_projection(semantic_position_features)
            ) * semantic_content.unsqueeze(-1)
            semantic_valid_tokens = semantic_content > 0.0

        # This scalar is part of the Geometry query and role selection.  It
        # must therefore come from the pre-semantic geometry field rather than
        # the final semantic-corrected occupancy selector.
        map_uncertainty = self._pair_scalar(
            completion_outputs,
            "geometry_occupancy_uncertainty",
            leading=leading,
            reference=pair_query,
        ).clamp(0.0, 1.0)
        semantic_confidence_pair = pair_query.new_zeros((batch, 1))
        semantic_availability_pair = pair_query.new_zeros((batch, 1))
        if use_semantic_tokens:
            semantic_confidence_pair = self._pair_scalar(
                completion_outputs,
                "semantic_confidence_fraction",
                leading=leading,
                reference=pair_query,
            ).clamp(0.0, 1.0)
            semantic_availability_pair = self._pair_scalar(
                completion_outputs,
                "semantic_availability_fraction",
                leading=leading,
                reference=pair_query,
            ).clamp(0.0, 1.0)
        semantic_content_pair = semantic_valid_tokens.any(
            dim=1, keepdim=True
        ).to(dtype=pair_query.dtype)
        path_valid = (roles["path"].flatten(1).amax(dim=1, keepdim=True) > 0).to(
            dtype=pair_query.dtype
        )
        map_freshness = self._pair_scalar(
            completion_outputs,
            "map_freshness",
            leading=leading,
            reference=pair_query,
        ).clamp(0.0, 1.0)
        communication_freshness = communication_freshness.to(
            device=pair_query.device,
            dtype=pair_query.dtype,
        )
        if tuple(communication_freshness.shape) == leading:
            communication_freshness = communication_freshness.reshape(-1, 1)
        elif tuple(communication_freshness.shape) == (*leading, 1):
            communication_freshness = communication_freshness.reshape(-1, 1)
        else:
            raise ValueError(
                "communication_freshness must align with robot-frontier pairs"
            )
        if not bool(torch.isfinite(communication_freshness).all()):
            raise ValueError("communication_freshness must be finite")
        communication_freshness = communication_freshness.clamp(0.0, 1.0)
        reliability = torch.cat(
            (
                map_uncertainty,
                semantic_confidence_pair,
                semantic_availability_pair,
                semantic_content_pair,
                path_valid,
                map_freshness,
                communication_freshness,
            ),
            dim=-1,
        )
        flat_pair = pair_query.reshape(batch, self.d_score)
        flat_context = pair_context.reshape(batch, self.pair_context_dim)
        query_reliability = reliability[:, (0, 4, 5, 6)]
        common_query_input = torch.cat(
            (flat_pair, flat_context, query_reliability), dim=-1
        )
        role_supports = {
            "path": roles["path"],
            "frontier": roles["frontier"],
            "beyond_frontier": roles["beyond"],
        }
        role_distances = {
            "path": d_path,
            "frontier": d_frontier,
            "beyond_frontier": d_beyond,
        }
        projected_role_queries = []
        for role_name in WORLD_ATTENTION_ROLE_NAMES:
            support = role_supports[role_name].flatten(1)
            role_descriptor = torch.cat(
                (
                    support.mean(dim=1, keepdim=True),
                    support.amax(dim=1, keepdim=True),
                    role_distances[role_name].mean(dim=1, keepdim=True),
                ),
                dim=-1,
            )
            projected_role_queries.append(
                self.role_query_projections[role_name](
                    torch.cat((common_query_input, role_descriptor), dim=-1)
                )
            )
        role_queries = torch.stack(projected_role_queries, dim=1)
        map_roles, map_weights = self.map_attention(
            role_queries,
            geometry_tokens,
            geometry_tokens,
            need_weights=True,
            average_attn_weights=True,
        )
        semantic_roles = pair_query.new_zeros(
            (batch, len(WORLD_ATTENTION_ROLE_NAMES), self.token_dim)
        )
        semantic_weights = pair_query.new_zeros(
            (batch, len(WORLD_ATTENTION_ROLE_NAMES), token_count)
        )
        if use_semantic_tokens:
            safe_semantic_tokens = semantic_valid_tokens.clone()
            no_semantic = ~safe_semantic_tokens.any(dim=1)
            safe_semantic_tokens[no_semantic, 0] = True
            semantic_key_padding_mask = ~safe_semantic_tokens
            semantic_roles, semantic_weights = self.semantic_attention(
                role_queries,
                semantic_tokens,
                semantic_tokens,
                key_padding_mask=semantic_key_padding_mask,
                need_weights=True,
                average_attn_weights=True,
            )
            semantic_roles = (
                semantic_roles * semantic_content_pair.unsqueeze(-1)
            )
            semantic_weights = (
                semantic_weights
                * semantic_valid_tokens.unsqueeze(1).to(
                    dtype=semantic_weights.dtype
                )
                * semantic_content_pair.unsqueeze(-1)
            )

        gate_base = torch.cat(
            (flat_pair, flat_context, reliability), dim=-1
        )
        outcome_evidence = []
        outcome_gate_values = []
        outcome_map_contexts = []
        outcome_semantic_contexts = []
        outcome_joint_contexts = []
        outcome_map_role_weights = []
        outcome_semantic_role_weights = []
        outcome_modality_contributions = []
        for name in WORLD_ATTENTION_OUTCOME_NAMES:
            gate_input = gate_base
            gates = torch.sigmoid(self.outcome_gates[name](gate_input))
            map_role_weights = torch.softmax(
                self.map_role_selectors[name](common_query_input), dim=-1
            )
            semantic_role_weights = pair_query.new_zeros(
                (batch, len(WORLD_ATTENTION_ROLE_NAMES))
            )
            map_context = self.context_normalization(
                (
                    map_role_weights.unsqueeze(-1) * map_roles
                ).sum(dim=1)
            )
            semantic_context = pair_query.new_zeros((batch, self.token_dim))
            joint_context = pair_query.new_zeros((batch, self.token_dim))
            if use_semantic_tokens:
                semantic_role_weights = torch.softmax(
                    self.semantic_role_selectors[name](gate_input), dim=-1
                )
                semantic_context = self.context_normalization(
                    (
                        semantic_role_weights.unsqueeze(-1) * semantic_roles
                    ).sum(dim=1)
                ) * semantic_content_pair
                joint_context = self.context_normalization(
                    self.joint_interactions[name](
                        torch.cat(
                            (
                                map_context,
                                semantic_context,
                                map_context * semantic_context,
                            ),
                            dim=-1,
                        )
                    )
                    * semantic_content_pair
                )
            semantic_scale = 1.0
            joint_scale = 1.0
            if name in {"reachability", "detour", "travel", "comm"}:
                semantic_scale = self.physical_semantic_bound
                joint_scale = self.physical_semantic_bound
            modality_contributions = torch.stack(
                (
                    gates[:, 0:1] * map_context,
                    semantic_scale * gates[:, 1:2] * semantic_context,
                    joint_scale * gates[:, 2:3] * joint_context,
                ),
                dim=1,
            )
            evidence = modality_contributions.sum(dim=1)
            outcome_evidence.append(evidence)
            outcome_gate_values.append(gates)
            outcome_map_contexts.append(map_context)
            outcome_semantic_contexts.append(semantic_context)
            outcome_joint_contexts.append(joint_context)
            outcome_map_role_weights.append(map_role_weights)
            outcome_semantic_role_weights.append(semantic_role_weights)
            outcome_modality_contributions.append(modality_contributions)
        evidence_by_name = {
            name: outcome_evidence[index]
            for index, name in enumerate(WORLD_ATTENTION_OUTCOME_NAMES)
        }
        residuals = {
            name: (
                self.representation_residual_scale
                * self.representation_projections[name](
                    evidence_by_name[name]
                )
            ).reshape(*leading, self.d_score)
            for name in ("score", "opportunity", "travel", "comm")
        }
        reachability_residual = (
            self.reachability_logit_residual_bound
            * torch.tanh(
                self.reachability_projection(
                    evidence_by_name["reachability"]
                )
            )
        ).reshape(*leading)
        if self.reachability_residual_row_centered:
            reachability_residual = (
                reachability_residual
                - reachability_residual.mean(dim=-1, keepdim=True)
            )
            maximum = reachability_residual.abs().amax(
                dim=-1, keepdim=True
            )
            scale = torch.clamp(
                self.reachability_logit_residual_bound
                / maximum.clamp_min(torch.finfo(maximum.dtype).tiny),
                max=1.0,
            )
            reachability_residual = reachability_residual * scale
        residuals["reachability_logit"] = reachability_residual
        residuals["detour_log_scale"] = (
            self.detour_log_residual_bound
            * torch.tanh(
                self.detour_projection(evidence_by_name["detour"])
            )
        ).reshape(*leading)
        map_contexts = torch.stack(outcome_map_contexts, dim=1)
        semantic_contexts = torch.stack(outcome_semantic_contexts, dim=1)
        joint_contexts = torch.stack(outcome_joint_contexts, dim=1)
        map_role_weights_by_outcome = torch.stack(
            outcome_map_role_weights, dim=1
        )
        semantic_role_weights_by_outcome = torch.stack(
            outcome_semantic_role_weights, dim=1
        )
        return {
            **residuals,
            "pair_query": role_queries.mean(dim=1).reshape(
                *leading, self.token_dim
            ),
            "role_queries": role_queries.reshape(
                *leading, len(WORLD_ATTENTION_ROLE_NAMES), self.token_dim
            ),
            # Backward-compatible singular audit views refer to Score.  The
            # full tensors below expose every outcome's independent role mix.
            "map_context": map_contexts[:, 0].reshape(
                *leading, self.token_dim
            ),
            "semantic_context": semantic_contexts[:, 0].reshape(
                *leading, self.token_dim
            ),
            "joint_context": joint_contexts[:, 0].reshape(
                *leading, self.token_dim
            ),
            "map_contexts": map_contexts.reshape(
                *leading, len(WORLD_ATTENTION_OUTCOME_NAMES), self.token_dim
            ),
            "semantic_contexts": semantic_contexts.reshape(
                *leading, len(WORLD_ATTENTION_OUTCOME_NAMES), self.token_dim
            ),
            "joint_contexts": joint_contexts.reshape(
                *leading, len(WORLD_ATTENTION_OUTCOME_NAMES), self.token_dim
            ),
            "outcome_evidence": torch.stack(
                outcome_evidence, dim=1
            ).reshape(
                *leading, len(WORLD_ATTENTION_OUTCOME_NAMES), self.token_dim
            ),
            "outcome_modality_contributions": torch.stack(
                outcome_modality_contributions, dim=1
            ).reshape(
                *leading,
                len(WORLD_ATTENTION_OUTCOME_NAMES),
                3,
                self.token_dim,
            ),
            "map_role_weights": map_role_weights_by_outcome.reshape(
                *leading,
                len(WORLD_ATTENTION_OUTCOME_NAMES),
                len(WORLD_ATTENTION_ROLE_NAMES),
            ),
            "semantic_role_weights": semantic_role_weights_by_outcome.reshape(
                *leading,
                len(WORLD_ATTENTION_OUTCOME_NAMES),
                len(WORLD_ATTENTION_ROLE_NAMES),
            ),
            "outcome_gates": torch.stack(
                outcome_gate_values, dim=1
            ).reshape(*leading, len(WORLD_ATTENTION_OUTCOME_NAMES), 3),
            "reliability": reliability.reshape(
                *leading, self._RELIABILITY_DIM
            ),
            "communication_freshness": communication_freshness.reshape(
                *leading
            ),
            "map_attention_weights": map_weights.reshape(
                *leading, len(WORLD_ATTENTION_ROLE_NAMES), token_count
            ),
            "semantic_attention_weights": semantic_weights.reshape(
                *leading, len(WORLD_ATTENTION_ROLE_NAMES), token_count
            ),
            "semantic_key_padding_mask": (~semantic_valid_tokens).reshape(
                *leading, token_count
            ),
        }


class SpatialCompletionFusion(nn.Module):
    """Fuse completion readouts into the final ScoreHead representation."""

    def __init__(self, completion: GeometryCompletionUNet, d_score: int) -> None:
        super().__init__()
        self.completion = completion
        self.d_score = int(d_score)
        if self.d_score <= 0:
            raise ValueError("d_score must be positive")
        self.readout_projection = nn.Linear(len(SPATIAL_READOUT_NAMES), self.d_score, bias=False)
        # This module is added on top of an already trained scorer.  Its
        # physical predictions may be non-zero at construction time, but they
        # must not perturb the accepted decision function before learning has
        # attributed a useful residual to them.
        nn.init.zeros_(self.readout_projection.weight)

    def forward(
        self,
        score_mid: torch.Tensor,
        spatial_inputs: Optional[Mapping[str, torch.Tensor]],
        *,
        g_map: float,
        g_vis: float = 1.0,
        g_depth: float = 1.0,
        g_feat: float = 1.0,
        g_sem: float = 1.0,
        cell_area_m2: float = 1.0,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        map_gate = _finite_gate("g_map", g_map)
        if map_gate == 0.0:
            # Deliberately do not inspect spatial_inputs or evaluate any new
            # parameterized path.  This is the strict historical bypass.
            return score_mid, None
        if score_mid.dim() != 3 or int(score_mid.shape[-1]) != self.d_score:
            raise ValueError("score_mid must have shape [N,M,d_score]")
        if spatial_inputs is None or "geometry_patch" not in spatial_inputs:
            raise ValueError("g_map>0 requires spatial_inputs.geometry_patch")

        kwargs = dict(spatial_inputs)
        geometry_patch = kwargs.pop("geometry_patch")
        patch_valid = kwargs.pop("patch_valid_mask", None)
        leading = tuple(score_mid.shape[:2])
        if patch_valid is None:
            patch_valid_pair = score_mid.new_ones(leading)
        else:
            patch_valid_tensor = torch.as_tensor(
                patch_valid, device=score_mid.device, dtype=score_mid.dtype
            )
            if tuple(patch_valid_tensor.shape) == (*leading, 1):
                patch_valid_pair = patch_valid_tensor.squeeze(-1)
            elif tuple(patch_valid_tensor.shape) == leading:
                patch_valid_pair = patch_valid_tensor
            else:
                raise ValueError("patch_valid_mask must align with [N,M] or [N,M,1]")
            if (
                not bool(torch.isfinite(patch_valid_pair).all())
                or bool((patch_valid_pair < 0.0).any())
                or bool((patch_valid_pair > 1.0).any())
            ):
                raise ValueError("patch_valid_mask must be finite in [0,1]")
        outputs = self.completion(
            geometry_patch,
            g_vis=g_vis,
            g_depth=g_depth,
            g_feat=g_feat,
            g_sem=g_sem,
            cell_area_m2=cell_area_m2,
            **kwargs,
        )
        for name, value in tuple(outputs.items()):
            if (
                isinstance(value, torch.Tensor)
                and value.dim() >= 2
                and tuple(value.shape[:2]) == leading
            ):
                gate = patch_valid_pair.reshape(
                    *leading, *((1,) * (value.dim() - 2))
                ).to(device=value.device, dtype=value.dtype)
                outputs[name] = value * gate
        outputs["spatial_patch_valid_mask"] = patch_valid_pair
        evidence = torch.stack(
            tuple(outputs[name] for name in SPATIAL_READOUT_NAMES), dim=-1
        ).to(dtype=score_mid.dtype, device=score_mid.device)
        if tuple(evidence.shape[:2]) != tuple(score_mid.shape[:2]):
            raise ValueError("completion readouts must align with score_mid pairs")
        fused = score_mid + map_gate * self.readout_projection(evidence)
        outputs["score_evidence"] = evidence
        return fused, outputs


__all__ = [
    "GeometryCompletionUNet",
    "PairConditionedWorldCrossAttention",
    "SemanticAffordanceCompletion",
    "SPATIAL_COMPLETION_SCHEMA",
    "SPATIAL_READOUT_NAMES",
    "SpatialCompletionFusion",
    "WORLD_ATTENTION_OUTCOME_NAMES",
    "WORLD_ATTENTION_ROLE_NAMES",
]
