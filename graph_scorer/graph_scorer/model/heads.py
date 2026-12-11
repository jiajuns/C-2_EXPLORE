"""Pairwise heads for collaborative frontier scoring and one-step teacher targets."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from graph_scorer.consequence_features import (
    GAIN_PATH_PATCH_DIM,
    GAIN_PATH_PATCH_ENCODING_MAX,
    GAIN_PATH_PATCH_RESOLUTION_M,
    GAIN_PATH_PATCH_SIZE,
    GAIN_VISIBILITY_AREA_LOG_NORM_M2,
)
from graph_scorer.model.aux_features import GAIN_TEAM_CONTEXT_DIM
from graph_scorer.physical_switch import (
    PHYSICAL_SWITCH_ADVERSE_THRESHOLDS,
    PHYSICAL_SWITCH_FAVORABLE_SIGN,
    PHYSICAL_SWITCH_RISK_ADVERSE_MAGNITUDE_TANH,
    PHYSICAL_SWITCH_COMPONENTS,
    physical_switch_adverse_magnitude_risk,
    physical_switch_component_scales,
    physical_switch_risk_target_mode,
)
from graph_scorer.switch_public_identity import (
    EXPLICIT_KEEP_MATCH_CONTRACT,
    EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT,
    PublicKeepIdentity,
    explicit_public_keep_enabled,
    validate_public_keep_identity,
)


class PairwiseMLPHead(nn.Module):
    """Maps fused robot-frontier features ``[N, M, D]`` to a matrix ``[N, M]``."""

    def __init__(
        self,
        config=None,
        d_fusion: int = 128,
        d_hidden: int = 64,
        output_activation: Optional[nn.Module] = None,
        input_key: str = "d_fusion",
    ):
        super().__init__()
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        d_fusion = int(model_cfg.get(input_key, d_fusion))
        d_hidden = int(model_cfg.get("d_head_hidden", d_hidden))

        layers = [
            nn.Linear(d_fusion, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, 1),
        ]
        if output_activation is not None:
            layers.append(output_activation)
        self.net = nn.Sequential(*layers)

    def forward(self, fusion_emb: torch.Tensor) -> torch.Tensor:
        if fusion_emb.dim() != 3:
            raise ValueError("fusion_emb must have shape [N, M, d_fusion]")
        return self.net(fusion_emb).squeeze(-1)


class PairwiseMultiClassHead(nn.Module):
    """Maps fused robot-frontier features ``[N, M, D]`` to logits ``[N, M, C]``."""

    def __init__(self, num_classes: int, config=None, d_fusion: int = 128, d_hidden: int = 64, input_key: str = "d_fusion"):
        super().__init__()
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        d_fusion = int(model_cfg.get(input_key, d_fusion))
        d_hidden = int(model_cfg.get("d_head_hidden", d_hidden))
        self.num_classes = int(num_classes)
        self.net = nn.Sequential(
            nn.Linear(d_fusion, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, self.num_classes),
        )

    def forward(self, fusion_emb: torch.Tensor) -> torch.Tensor:
        if fusion_emb.dim() != 3:
            raise ValueError("fusion_emb must have shape [N, M, d_fusion]")
        return self.net(fusion_emb)


class PositivePairwiseHead(PairwiseMLPHead):
    """Pairwise scalar head with ``Softplus`` output for non-negative quantities."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64, input_key: str = "d_aux_head_input"):
        super().__init__(
            config=config,
            d_fusion=d_fusion,
            d_hidden=d_hidden,
            output_activation=nn.Softplus(),
            input_key=input_key,
        )


class HurdleHead(nn.Module):
    """Pairwise hurdle head returning ``(nonzero_logits, positive_value)``."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64, input_key: str = "d_aux_head_input"):
        super().__init__()
        self.nonzero_head = PairwiseMLPHead(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key=input_key)
        self.positive_head = PositivePairwiseHead(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key=input_key)

    def forward(self, fusion_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.nonzero_head(fusion_emb), self.positive_head(fusion_emb)


class ScoreHead(PairwiseMLPHead):
    """Predicts robot-frontier assignment logits."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64, input_key: str = "d_fusion"):
        super().__init__(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key=input_key)


class PrivateScoreHead(nn.Module):
    """Learned owner-private KEEP/NOOP score in the active-score scale."""

    def __init__(
        self,
        d_temporal: int,
        *,
        d_type: int = 8,
        d_hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.type_embedding = nn.Embedding(2, int(d_type))
        # scalar locked-valid flag + normalized locked target x/y
        self.net = nn.Sequential(
            nn.Linear(int(d_temporal) + int(d_type) + 3, int(d_hidden)),
            nn.LayerNorm(int(d_hidden)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_hidden), 1),
        )

    def forward(
        self,
        temporal_context: torch.Tensor,
        private_type: torch.Tensor,
        locked_features: torch.Tensor,
    ) -> torch.Tensor:
        if temporal_context.dim() != 2:
            raise ValueError("temporal_context must have shape [N,D]")
        if private_type.shape != (temporal_context.shape[0],):
            raise ValueError("private_type must have shape [N]")
        if locked_features.shape != (temporal_context.shape[0], 3):
            raise ValueError("locked_features must have shape [N,3]")
        embedded = self.type_embedding(private_type.to(torch.long))
        value = torch.cat(
            (
                temporal_context,
                embedded.to(dtype=temporal_context.dtype),
                locked_features.to(dtype=temporal_context.dtype),
            ),
            dim=-1,
        )
        return self.net(value).squeeze(-1)


class FutureCoverageGainHead(PairwiseMLPHead):
    """Legacy scalar gain head kept for compatibility/tests."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_aux_head_input")


class HurdleGainHead(HurdleHead):
    """Predicts coverage gain with a non-zero classifier plus positive magnitude."""


class FutureExecutedPathLengthHead(PairwiseMLPHead):
    """Predicts one-step future executed path length for each pair."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_aux_head_input")


class FutureProgressRateHead(PairwiseMLPHead):
    """Predicts one-step future progress rate for each pair."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_aux_head_input")


class RemainingDistanceHead(PairwiseMLPHead):
    """Legacy scalar remaining-distance head kept for compatibility/tests."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_aux_head_input")


class RemainingDistancePositiveHead(PositivePairwiseHead):
    """Predicts positive remaining distance conditioned on not-cleared outcomes."""


class TargetRegionOutcomeHead(PairwiseMultiClassHead):
    """Predicts one-step target-region outcome logits with 2 classes.

    0=persistent, 1=cleared_by_self
    """

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(num_classes=2, config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_aux_head_input")


class BatteryDrainHead(PositivePairwiseHead):
    """Predicts non-negative battery drain per pair."""


class ComputeCostHurdleHead(HurdleHead):
    """Predicts compute cost with a hurdle decomposition."""


class ResourceCostPredictionHead(nn.Module):
    """Legacy 2-channel resource head kept for compatibility/tests.

    Channel 0: battery_drain (percentage points consumed, 0-100)
    Channel 1: compute_cost (CPU usage increase, percentage points)
    """

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__()
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        d_fusion = int(model_cfg.get("d_aux_head_input", d_fusion))
        d_hidden = int(model_cfg.get("d_head_hidden", d_hidden))
        self.net = nn.Sequential(
            nn.Linear(d_fusion, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, 2),
        )

    def forward(self, fusion_emb: torch.Tensor) -> torch.Tensor:
        """[N, M, D] -> [N, M, 2]"""
        if fusion_emb.dim() != 3:
            raise ValueError("fusion_emb must have shape [N, M, d_fusion]")
        return self.net(fusion_emb)


class CommResidualHead(nn.Module):
    """Predict an unbounded logit residual around the analytic comm rule.

    Direct conditioning on the affine rule logit is opt-in.  With the option
    disabled this keeps the historical architecture and state-dict keys.
    """

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__()
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        d_fusion = int(model_cfg.get("d_score_mid", d_fusion))
        d_hidden = int(model_cfg.get("d_head_hidden", d_hidden))
        self.direct_rule_input = bool(
            model_cfg.get("comm_residual_direct_rule_input", False)
        )
        self.direct_pair_input = bool(
            model_cfg.get("comm_residual_direct_pair_input", False)
        )
        self.direct_pair_dim = (
            int(model_cfg.get("raw_frontier", 9))
            + int(model_cfg.get("d_aux_pair_features", 0))
            if self.direct_pair_input
            else 0
        )
        self.geometry_input = bool(
            model_cfg.get("comm_residual_geometry_input", False)
        )
        self.geometry_dim = (
            int(model_cfg.get("comm_residual_geometry_dim", 8))
            if self.geometry_input
            else 0
        )
        self.rule_input_scale = max(
            float(model_cfg.get("comm_residual_rule_input_scale", 1.0) or 1.0),
            1.0e-6,
        )
        self.net = nn.Sequential(
            nn.Linear(
                d_fusion
                + int(self.direct_rule_input)
                + self.direct_pair_dim
                + self.geometry_dim,
                d_hidden,
            ),
            nn.LayerNorm(d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, 1),
        )
        # A residual head must start at the analytic rule, not at a random
        # communication correction.  This is opt-in through construction of
        # CommResidualHead and leaves serialized legacy checkpoints untouched;
        # new k-step repair runs therefore begin from a stable rule-only
        # baseline and learn only the measured residual.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        score_mid: torch.Tensor,
        analytic_rule_logit: Optional[torch.Tensor] = None,
        direct_pair_features: Optional[torch.Tensor] = None,
        geometry_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if score_mid.dim() != 3:
            raise ValueError("score_mid must have shape [N, M, d_score_mid]")
        features = score_mid
        if self.direct_rule_input:
            if analytic_rule_logit is None:
                raise ValueError(
                    "direct-rule communication residual requires analytic_rule_logit"
                )
            if tuple(analytic_rule_logit.shape) != tuple(score_mid.shape[:2]):
                raise ValueError(
                    "analytic communication rule logit must match score_mid pair shape: "
                    f"{tuple(analytic_rule_logit.shape)} != {tuple(score_mid.shape[:2])}"
                )
            rule_feature = (
                analytic_rule_logit.to(device=score_mid.device, dtype=score_mid.dtype)
                / self.rule_input_scale
            ).unsqueeze(-1)
            features = torch.cat((score_mid, rule_feature), dim=-1)
        if self.direct_pair_input:
            if direct_pair_features is None:
                raise ValueError(
                    "direct-pair communication residual requires direct_pair_features"
                )
            expected = (*score_mid.shape[:2], self.direct_pair_dim)
            if tuple(direct_pair_features.shape) != tuple(expected):
                raise ValueError(
                    "direct communication features must match configured pair shape: "
                    f"{tuple(direct_pair_features.shape)} != {tuple(expected)}"
                )
            typed_pair = direct_pair_features.to(
                device=score_mid.device,
                dtype=score_mid.dtype,
            )
            features = torch.cat((features, typed_pair), dim=-1)
        if self.geometry_input:
            if geometry_features is None:
                raise ValueError(
                    "geometry-conditioned communication residual requires geometry_features"
                )
            expected = (*score_mid.shape[:2], self.geometry_dim)
            if tuple(geometry_features.shape) != tuple(expected):
                raise ValueError(
                    "communication geometry features must match configured pair shape: "
                    f"{tuple(geometry_features.shape)} != {tuple(expected)}"
                )
            features = torch.cat(
                (
                    features,
                    geometry_features.to(
                        device=score_mid.device,
                        dtype=score_mid.dtype,
                    ),
                ),
                dim=-1,
            )
        return self.net(features).squeeze(-1)


class TravelCostResidualHead(nn.Module):
    """Predict an unbounded metric residual around truncated belief A*.

    The exact analytic baseline is appended as a scalar input so the learned
    correction can condition on the quantity it is correcting.  The final
    layer is zero-initialized: a fresh head starts as the authoritative A*
    predictor rather than a random perturbation.
    """

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__()
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        d_fusion = int(model_cfg.get("d_score_mid", d_fusion))
        d_hidden = int(model_cfg.get("d_head_hidden", d_hidden))
        self.input_scale_m = max(
            float(model_cfg.get("travel_cost_input_scale_m", 5.0) or 5.0),
            1.0e-6,
        )
        self.net = nn.Sequential(
            nn.Linear(d_fusion + 1, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        score_mid: torch.Tensor,
        analytic_cost_m: torch.Tensor,
    ) -> torch.Tensor:
        if score_mid.dim() != 3:
            raise ValueError("score_mid must have shape [N, M, d_score_mid]")
        if tuple(analytic_cost_m.shape) != tuple(score_mid.shape[:2]):
            raise ValueError(
                "analytic travel cost must match score_mid pair shape: "
                f"{tuple(analytic_cost_m.shape)} != {tuple(score_mid.shape[:2])}"
            )
        baseline_feature = (analytic_cost_m / self.input_scale_m).unsqueeze(-1)
        return self.net(torch.cat((score_mid, baseline_feature), dim=-1)).squeeze(-1)


class CommPredictionHead(nn.Module):
    """Legacy learned-from-scratch comm head kept for compatibility/tests."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__()
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        d_fusion = int(model_cfg.get("d_aux_head_input", d_fusion))
        d_hidden = int(model_cfg.get("d_head_hidden", d_hidden))
        self.net = nn.Sequential(
            nn.Linear(d_fusion, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, fusion_emb: torch.Tensor) -> torch.Tensor:
        """[N, M, D] -> [N, M]"""
        if fusion_emb.dim() != 3:
            raise ValueError("fusion_emb must have shape [N, M, d_fusion]")
        return self.net(fusion_emb).squeeze(-1)


# ======================================================================
# v2.2 Phase 1: Score Representation Trunk + Auxiliary Heads
# ======================================================================


class ScoreRepresentationTrunk(nn.Module):
    """Residual FFN trunk that produces score_mid from candidate matrix Z.

    Architecture (designv2.2 §3.2):
        LayerNorm → Linear → GELU → Dropout → Linear → Residual → LayerNorm

    Input:  Z [N, M, d]
    Output: score_mid [N, M, d_s]
    """

    def __init__(self, d_in: int = 128, d_hidden: int = 256, d_out: int = 128, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_in)
        self.linear1 = nn.Linear(d_in, d_hidden)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_hidden, d_out)
        self.residual_proj = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm2 = nn.LayerNorm(d_out)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """[N, M, d_in] → [N, M, d_out]"""
        x = self.norm1(z)
        x = self.linear2(self.dropout(self.act(self.linear1(x))))
        return self.norm2(x + self.residual_proj(z))


class HasExplorationEventHead(PairwiseMLPHead):
    """Binary: did an exploration event happen after one step?"""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_score_mid")


class _GainPatchConvBlock(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        groups = min(8, int(d_out))
        while int(d_out) % groups:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv2d(d_in, d_out, kernel_size=3, padding=1),
            nn.GroupNorm(groups, d_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_out, d_out, kernel_size=3, padding=1),
            nn.GroupNorm(groups, d_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


class GainDiscoveryPatchNet(nn.Module):
    """Small UNet that predicts per-cell discovery logits from a causal map."""

    def __init__(self, d_context: int, channels: int, base: int = 16):
        super().__init__()
        base = max(int(base), 8)
        self.encoder_1 = _GainPatchConvBlock(int(channels), base)
        self.encoder_2 = _GainPatchConvBlock(base, base * 2)
        self.bottleneck = _GainPatchConvBlock(base * 2, base * 4)
        self.context = nn.Linear(int(d_context), base * 4)
        self.up_2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.decoder_2 = _GainPatchConvBlock(base * 4, base * 2)
        self.up_1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.decoder_1 = _GainPatchConvBlock(base * 2, base)
        self.output = nn.Conv2d(base, 1, kernel_size=1)

    def forward(
        self,
        patch: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        encoded_1 = self.encoder_1(patch)
        encoded_2 = self.encoder_2(torch.nn.functional.max_pool2d(encoded_1, 2))
        bottleneck = self.bottleneck(
            torch.nn.functional.max_pool2d(encoded_2, 2)
        )
        conditioning = self.context(context).view(context.shape[0], -1, 1, 1)
        bottleneck = bottleneck + conditioning
        decoded_2 = self.decoder_2(
            torch.cat((self.up_2(bottleneck), encoded_2), dim=1)
        )
        decoded_1 = self.decoder_1(
            torch.cat((self.up_1(decoded_2), encoded_1), dim=1)
        )
        return self.output(decoded_1).squeeze(1)


class GainPhysicalAmplitudeCalibrator(nn.Module):
    """Bounded, low-capacity calibration of a frozen physical Gain field.

    The discovery UNet is useful for candidate ordering but its summed area can
    drift across scenes with different pocket sizes.  This calibrator operates
    only after the per-cell probabilities have been integrated into square
    metres.  It uses decision-time pocket/visibility area and the existing
    teammate-motion summary; neither teacher scores nor branch after-states are
    inputs.

    A zero-initialized projection is an exact identity.  The calibrated value
    is always inside ``[0, eligible_area_m2]``.
    """

    def __init__(
        self,
        *,
        team_context_dim: int = GAIN_TEAM_CONTEXT_DIM,
        area_log_norm_m2: float = 1600.0,
        maximum_scale: float = 2.0,
        maximum_offset_fraction: float = 0.10,
    ) -> None:
        super().__init__()
        self.team_context_dim = int(team_context_dim)
        self.area_log_norm_m2 = float(area_log_norm_m2)
        self.maximum_scale = float(maximum_scale)
        self.maximum_offset_fraction = float(maximum_offset_fraction)
        if self.team_context_dim < 0:
            raise ValueError("Gain amplitude team context width must be non-negative")
        if (
            not math.isfinite(self.area_log_norm_m2)
            or self.area_log_norm_m2 <= 0.0
            or not math.isfinite(self.maximum_scale)
            or self.maximum_scale <= 1.0
            or not math.isfinite(self.maximum_offset_fraction)
            or not 0.0 < self.maximum_offset_fraction <= 1.0
        ):
            raise ValueError("Gain amplitude calibration bounds must be finite and valid")
        # Three physical summaries plus the fixed eight-column teammate schema.
        self.projection = nn.Linear(3 + self.team_context_dim, 2)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(
        self,
        base_gain_m2: torch.Tensor,
        eligible_area_m2: torch.Tensor,
        visible_area_m2: torch.Tensor,
        team_context: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not (
            base_gain_m2.shape
            == eligible_area_m2.shape
            == visible_area_m2.shape
        ):
            raise ValueError("Gain amplitude physical inputs must have equal shapes")
        expected_team_shape = (*base_gain_m2.shape, self.team_context_dim)
        if self.team_context_dim:
            if team_context is None or tuple(team_context.shape) != expected_team_shape:
                actual = None if team_context is None else tuple(team_context.shape)
                raise ValueError(
                    "Gain amplitude calibration requires the configured team "
                    f"context shape: {actual} != {expected_team_shape}"
                )
            typed_team = team_context.to(
                device=base_gain_m2.device,
                dtype=base_gain_m2.dtype,
            )
        else:
            typed_team = base_gain_m2.new_zeros(expected_team_shape)

        area = eligible_area_m2.to(
            device=base_gain_m2.device,
            dtype=base_gain_m2.dtype,
        ).clamp_min(0.0)
        visible = visible_area_m2.to(
            device=base_gain_m2.device,
            dtype=base_gain_m2.dtype,
        ).clamp_min(0.0)
        base = base_gain_m2.to(dtype=area.dtype)
        positive_area = area > 0.0
        safe_area = area.clamp_min(torch.finfo(area.dtype).tiny)
        normalized_area = torch.log1p(area) / math.log1p(self.area_log_norm_m2)
        discovery_fraction = torch.where(
            positive_area,
            base / safe_area,
            torch.zeros_like(base),
        ).clamp(0.0, 1.0)
        visible_fraction = torch.where(
            positive_area,
            visible / safe_area,
            torch.zeros_like(visible),
        ).clamp(0.0, 1.0)
        features = torch.cat(
            (
                torch.stack(
                    (normalized_area, discovery_fraction, visible_fraction),
                    dim=-1,
                ),
                typed_team,
            ),
            dim=-1,
        )
        raw_scale, raw_offset = self.projection(features).unbind(dim=-1)
        log_scale_bound = math.log(self.maximum_scale)
        scale = torch.exp(log_scale_bound * torch.tanh(raw_scale))
        offset = (
            self.maximum_offset_fraction * area * torch.tanh(raw_offset)
        )
        calibrated = torch.clamp_min(base * scale + offset, 0.0)
        # Tensor-valued upper bound keeps the physical contract candidate-wise.
        return torch.minimum(calibrated, area)

    def contract(self) -> dict[str, object]:
        return {
            "enabled": True,
            "formula": (
                "clip(G0*exp(log(max_scale)*tanh(s))+"
                "max_offset_fraction*A*tanh(b),0,A)"
            ),
            "features": [
                "log1p(eligible_area_m2)/log1p(area_log_norm_m2)",
                "base_gain_m2/eligible_area_m2",
                "visible_eligible_area_m2/eligible_area_m2",
                "gain_team_context",
            ],
            "team_context_dim": self.team_context_dim,
            "learned_parameter_count": sum(
                parameter.numel() for parameter in self.parameters()
            ),
            "area_log_norm_m2": self.area_log_norm_m2,
            "scale_bounds": [
                1.0 / self.maximum_scale,
                self.maximum_scale,
            ],
            "maximum_absolute_offset_fraction": self.maximum_offset_fraction,
            "physical_output_bounds": "0_to_eligible_area_m2",
            "identity_initialized": True,
            "teacher_scores_used": False,
            "branch_outcomes_used_as_input": False,
        }


class OpportunityFractionResidualCalibrator(nn.Module):
    """Candidate-local correction with an exact bounded fraction residual.

    The spatial field supplies ``base_gain / eligible_area``.  A small MLP
    predicts a signed step toward either zero or one, so the calibrated gain
    can express the full physical range without an unbounded area multiplier.
    The zero-initialized final layer makes the module an exact identity while
    retaining a non-zero gradient at initialization.
    """

    def __init__(
        self,
        *,
        team_context_dim: int,
        hidden_dim: int = 16,
        area_log_norm_m2: float = 1600.0,
        maximum_fraction_step: float = 1.0,
        detach_features: bool = True,
        residual_mode: str = "directional_capacity_v27",
        path_context_dim: int = 0,
    ) -> None:
        super().__init__()
        self.team_context_dim = int(team_context_dim)
        self.hidden_dim = int(hidden_dim)
        self.area_log_norm_m2 = float(area_log_norm_m2)
        self.maximum_fraction_step = float(maximum_fraction_step)
        self.detach_features = bool(detach_features)
        self.residual_mode = str(residual_mode).strip().lower()
        self.path_context_dim = int(path_context_dim)
        if self.team_context_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("Coverage fraction residual dimensions must be positive")
        if self.path_context_dim < 0:
            raise ValueError("Coverage fraction path-context width cannot be negative")
        if self.residual_mode not in {
            "directional_capacity_v27",
            "additive_clipped_v28",
        }:
            raise ValueError(
                "unsupported Coverage fraction residual mode: "
                f"{self.residual_mode!r}"
            )
        if (
            not math.isfinite(self.area_log_norm_m2)
            or self.area_log_norm_m2 <= 0.0
            or not math.isfinite(self.maximum_fraction_step)
            or not 0.0 < self.maximum_fraction_step <= 1.0
        ):
            raise ValueError("Coverage fraction residual bounds are invalid")
        self.net = nn.Sequential(
            nn.Linear(
                3 + self.team_context_dim + self.path_context_dim,
                self.hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        base_gain_m2: torch.Tensor,
        eligible_area_m2: torch.Tensor,
        visible_area_m2: torch.Tensor,
        team_context: torch.Tensor,
        path_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shape = tuple(base_gain_m2.shape)
        if (
            tuple(eligible_area_m2.shape) != shape
            or tuple(visible_area_m2.shape) != shape
            or tuple(team_context.shape) != (*shape, self.team_context_dim)
        ):
            raise ValueError(
                "Coverage fraction residual inputs must align with [N,M]"
            )
        if self.path_context_dim > 0:
            if path_context is None or tuple(path_context.shape) != (
                *shape,
                self.path_context_dim,
            ):
                actual = (
                    None if path_context is None else tuple(path_context.shape)
                )
                raise ValueError(
                    "Coverage fraction path context must align with [N,M,D]: "
                    f"{actual} != {(*shape, self.path_context_dim)}"
                )
        elif path_context is not None:
            raise ValueError(
                "Coverage fraction path context was supplied while disabled"
            )
        area = eligible_area_m2.to(
            device=base_gain_m2.device, dtype=base_gain_m2.dtype
        ).clamp_min(0.0)
        base = torch.minimum(base_gain_m2.clamp_min(0.0), area)
        visible = visible_area_m2.to(
            device=base.device, dtype=base.dtype
        ).clamp_min(0.0)
        positive_area = area > 0.0
        fraction = torch.where(
            positive_area,
            base / area.clamp_min(torch.finfo(area.dtype).tiny),
            torch.zeros_like(base),
        ).clamp(0.0, 1.0)
        visible_fraction = torch.where(
            positive_area,
            visible / area.clamp_min(torch.finfo(area.dtype).tiny),
            torch.zeros_like(visible),
        ).clamp(0.0, 1.0)
        feature_parts = [
                (
                    torch.log1p(area)
                    / math.log1p(self.area_log_norm_m2)
                ).unsqueeze(-1),
                fraction.unsqueeze(-1),
                visible_fraction.unsqueeze(-1),
                team_context.to(device=base.device, dtype=base.dtype),
        ]
        if path_context is not None:
            feature_parts.append(
                path_context.to(device=base.device, dtype=base.dtype)
            )
        features = torch.cat(feature_parts, dim=-1)
        if self.detach_features:
            features = features.detach()
        raw_step = self.net(features).squeeze(-1)
        signed_step = self.maximum_fraction_step * torch.tanh(raw_step)
        if self.residual_mode == "directional_capacity_v27":
            directional_capacity = torch.where(
                signed_step >= 0.0,
                1.0 - fraction,
                fraction,
            )
            fraction_delta = signed_step * directional_capacity
        else:
            # v28 removes the sign-dependent capacity multiplier.  Around the
            # identity point, equally sized positive and negative corrections
            # therefore receive the same gradient even when the base discovery
            # fraction is close to zero.  The final physical clamp is the sole
            # boundary operation and preserves the exact [0, eligible-area]
            # contract.
            fraction_delta = signed_step
        # Express the correction as a residual around ``base``.  When the
        # final layer is zero this is bit-exactly the incoming prediction.
        calibrated = base + area * fraction_delta
        return torch.minimum(calibrated.clamp_min(0.0), area)

    def contract(self) -> dict[str, object]:
        return {
            "enabled": True,
            "formula": (
                "G=clip(G0+A*max_step*tanh(mlp(x)),0,A)"
                if self.residual_mode == "additive_clipped_v28"
                else (
                    "G=clip(G0+A*tanh(mlp(x))*"
                    "where(step>=0,1-G0/A,G0/A),0,A)"
                )
            ),
            "features": [
                "log1p_eligible_area",
                "spatial_discovery_fraction",
                "visible_eligible_fraction",
                "gain_team_context",
            ]
            + (
                ["gain_path_visibility"]
                if self.path_context_dim > 0
                else []
            ),
            "team_context_dim": self.team_context_dim,
            "hidden_dim": self.hidden_dim,
            "maximum_fraction_step": self.maximum_fraction_step,
            "residual_mode": self.residual_mode,
            "path_context_dim": self.path_context_dim,
            "features_detached": self.detach_features,
            "identity_initialized": True,
            "physical_output_bounds": "0_to_eligible_area_m2",
            "teacher_scores_used": False,
            "branch_outcomes_used_as_input": False,
            "scene_id_used": False,
            "learned_parameter_count": sum(
                parameter.numel() for parameter in self.parameters()
            ),
        }


class OpportunityRowComparisonCalibrator(nn.Module):
    """Low-capacity candidate-vs-row calibration for a raw Gain field.

    Only the model's current raw predictions are visible.  The three inputs
    are the candidate value, its robot-row mean, and candidate-minus-row-mean.
    A zero-initialized four-parameter affine residual is an exact identity and
    cannot inspect teacher targets, branch outcomes, metadata, or scene IDs.
    """

    def __init__(
        self,
        *,
        input_scale: float = 1.0,
        residual_bound: float = 1.0,
        detach_features: bool = True,
    ) -> None:
        super().__init__()
        self.input_scale = float(input_scale)
        self.residual_bound = float(residual_bound)
        self.detach_features = bool(detach_features)
        if (
            not math.isfinite(self.input_scale)
            or self.input_scale <= 0.0
            or not math.isfinite(self.residual_bound)
            or self.residual_bound <= 0.0
        ):
            raise ValueError(
                "Opportunity row calibration scale and bound must be finite "
                "and positive"
            )
        self.projection = nn.Linear(3, 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(
        self,
        raw_prediction: torch.Tensor,
        upper_bound: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if raw_prediction.dim() != 2:
            raise ValueError(
                "Opportunity row calibration expects raw prediction [N,M]"
            )
        if raw_prediction.shape[1] == 0:
            return raw_prediction
        feature_source = (
            raw_prediction.detach() if self.detach_features else raw_prediction
        )
        if valid_mask is None:
            row_mean = feature_source.mean(dim=1, keepdim=True)
        else:
            mask = torch.as_tensor(
                valid_mask,
                device=feature_source.device,
                dtype=torch.bool,
            )
            if tuple(mask.shape) != tuple(raw_prediction.shape):
                raise ValueError(
                    "Opportunity row calibration valid mask must match [N,M]"
                )
            count = mask.sum(dim=1, keepdim=True)
            masked_mean = (
                feature_source.masked_fill(~mask, 0.0).sum(dim=1, keepdim=True)
                / count.clamp_min(1).to(dtype=feature_source.dtype)
            )
            # A row without any executable candidate has no decision-relative
            # context.  Preserve the historical finite fallback for that row;
            # its values are masked before assignment and never supervised.
            unmasked_mean = feature_source.mean(dim=1, keepdim=True)
            row_mean = torch.where(count > 0, masked_mean, unmasked_mean)
        features = torch.stack(
            (
                feature_source,
                row_mean.expand_as(feature_source),
                feature_source - row_mean,
            ),
            dim=-1,
        ) / self.input_scale
        raw_residual = self.projection(features).squeeze(-1)
        residual = self.residual_bound * torch.tanh(raw_residual)
        calibrated = raw_prediction + residual
        if upper_bound is not None:
            if tuple(upper_bound.shape) != tuple(raw_prediction.shape):
                raise ValueError(
                    "Opportunity row calibration upper bound must match [N,M]"
                )
            bound = upper_bound.to(
                device=calibrated.device, dtype=calibrated.dtype
            ).clamp_min(0.0)
            calibrated = torch.minimum(torch.clamp_min(calibrated, 0.0), bound)
        return calibrated

    def contract(self) -> dict[str, object]:
        return {
            "enabled": True,
            "formula": (
                "clip(raw + residual_bound*tanh(linear([raw,row_mean,"
                "raw-row_mean]/input_scale)),0,optional_physical_upper)"
            ),
            "features": [
                "raw_prediction",
                "robot_row_mean_raw_prediction",
                "candidate_minus_robot_row_mean_raw_prediction",
            ],
            "learned_parameter_count": sum(
                parameter.numel() for parameter in self.parameters()
            ),
            "input_scale": self.input_scale,
            "residual_bound": self.residual_bound,
            "features_detached": self.detach_features,
            "row_context_mask": "decision_time_valid_candidates_if_provided",
            "identity_initialized": True,
            "nonnegative_output_with_physical_upper_bound": True,
            "optional_physical_upper_bound": True,
            "teacher_scores_used": False,
            "branch_outcomes_used_as_input": False,
            "scene_id_used": False,
        }


class DeltaFrontierOpportunityHead(nn.Module):
    """Regression head for transformed local coverage gain.

    The optional direct-pair variant appends raw frontier and explicit
    auxiliary pair features to ``score_mid``.  It lets a head-only probe retain
    exact pocket/distance inputs that a frozen score trunk may compress.  The
    default variant has the historical architecture and state-dict keys.
    """

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__()
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        d_fusion = int(model_cfg.get("d_score_mid", d_fusion))
        d_hidden = int(model_cfg.get("d_head_hidden", d_hidden))
        self.direct_pair_input = bool(
            model_cfg.get("opportunity_direct_pair_input", False)
        )
        self.direct_pair_dim = (
            int(model_cfg.get("raw_frontier", 9))
            + int(model_cfg.get("d_aux_pair_features", 0))
            if self.direct_pair_input
            else 0
        )
        self.geometry_input = bool(
            model_cfg.get("opportunity_geometry_input", False)
        )
        self.geometry_dim = (
            int(model_cfg.get("opportunity_geometry_dim", 8))
            if self.geometry_input
            else 0
        )
        self.visibility_input = bool(
            model_cfg.get("opportunity_visibility_input", False)
        )
        self.visibility_dim = (
            int(model_cfg.get("opportunity_visibility_dim", 14))
            if self.visibility_input
            else 0
        )
        self.visibility_residual_output = bool(
            model_cfg.get("opportunity_visibility_residual_output", False)
        )
        self.patch_input = bool(
            model_cfg.get("opportunity_patch_input", False)
        )
        self.team_context_input = bool(
            model_cfg.get("opportunity_team_context_input", False)
        )
        self.team_logit_residual = bool(
            model_cfg.get("opportunity_team_logit_residual", False)
        )
        self.team_context_dim = (
            int(
                model_cfg.get(
                    "opportunity_team_context_dim", GAIN_TEAM_CONTEXT_DIM
                )
            )
            if self.team_context_input
            else 0
        )
        if self.team_context_input and not self.patch_input:
            raise ValueError(
                "opportunity team context currently requires opportunity_patch_input"
            )
        if self.team_context_input and self.team_context_dim != GAIN_TEAM_CONTEXT_DIM:
            raise ValueError(
                "opportunity team context width does not match the causal schema"
            )
        if self.team_logit_residual and not self.team_context_input:
            raise ValueError(
                "opportunity team logit residual requires team context input"
            )
        self.patch_channels = int(
            model_cfg.get("opportunity_patch_channels", GAIN_PATH_PATCH_DIM)
        )
        self.patch_size = int(
            model_cfg.get("opportunity_patch_size", GAIN_PATH_PATCH_SIZE)
        )
        self.patch_resolution_m = max(
            float(
                model_cfg.get(
                    "opportunity_patch_resolution_m",
                    GAIN_PATH_PATCH_RESOLUTION_M,
                )
            ),
            1.0e-6,
        )
        self.patch_pooling_scale = max(
            int(model_cfg.get("opportunity_patch_pooling_scale", 5)),
            1,
        )
        self.patch_eligible_channel = int(
            model_cfg.get("opportunity_patch_eligible_channel", 3)
        )
        self.amplitude_calibration_enabled = bool(
            model_cfg.get("opportunity_amplitude_calibration_enabled", False)
        )
        self.fraction_residual_calibration_enabled = bool(
            model_cfg.get(
                "opportunity_fraction_residual_calibration_enabled", False
            )
        )
        self.row_comparison_calibration_enabled = bool(
            model_cfg.get(
                "opportunity_row_comparison_calibration_enabled", False
            )
        )
        self.amplitude_calibration_visible_channel = int(
            model_cfg.get("opportunity_amplitude_calibration_visible_channel", 4)
        )
        self.fraction_residual_calibration_visible_channel = int(
            model_cfg.get(
                "opportunity_fraction_residual_calibration_visible_channel",
                self.amplitude_calibration_visible_channel,
            )
        )
        self.fraction_residual_path_context_input = bool(
            model_cfg.get(
                "opportunity_fraction_residual_path_context_input", False
            )
        )
        self.fraction_residual_path_context_dim = (
            int(
                model_cfg.get(
                    "opportunity_fraction_residual_path_context_dim", 14
                )
            )
            if self.fraction_residual_path_context_input
            else 0
        )
        if self.patch_channels != GAIN_PATH_PATCH_DIM:
            raise ValueError(
                "opportunity patch channel width does not match causal schema"
            )
        if self.patch_size <= 0 or self.patch_size % 4 != 0:
            raise ValueError("opportunity patch size must be positive and divisible by 4")
        if not 0 <= self.patch_eligible_channel < self.patch_channels:
            raise ValueError("opportunity patch eligible channel is out of range")
        if self.amplitude_calibration_enabled and not self.patch_input:
            raise ValueError(
                "opportunity amplitude calibration requires opportunity_patch_input"
            )
        if self.amplitude_calibration_enabled and not self.team_context_input:
            raise ValueError(
                "opportunity amplitude calibration requires opportunity_team_context_input"
            )
        if self.fraction_residual_calibration_enabled and not self.patch_input:
            raise ValueError(
                "opportunity fraction residual requires opportunity_patch_input"
            )
        if (
            self.fraction_residual_calibration_enabled
            and not self.team_context_input
        ):
            raise ValueError(
                "opportunity fraction residual requires opportunity_team_context_input"
            )
        if (
            self.fraction_residual_path_context_input
            and not self.fraction_residual_calibration_enabled
        ):
            raise ValueError(
                "Coverage fraction path context requires fraction calibration"
            )
        if (
            self.fraction_residual_path_context_input
            and self.fraction_residual_path_context_dim <= 0
        ):
            raise ValueError(
                "Coverage fraction path-context width must be positive"
            )
        if self.amplitude_calibration_enabled and not (
            0 <= self.amplitude_calibration_visible_channel < self.patch_channels
        ):
            raise ValueError(
                "opportunity amplitude calibration visible channel is out of range"
            )
        if self.fraction_residual_calibration_enabled and not (
            0
            <= self.fraction_residual_calibration_visible_channel
            < self.patch_channels
        ):
            raise ValueError(
                "opportunity fraction residual visible channel is out of range"
            )
        if (
            self.amplitude_calibration_enabled
            and self.fraction_residual_calibration_enabled
            and self.amplitude_calibration_visible_channel
            != self.fraction_residual_calibration_visible_channel
        ):
            raise ValueError(
                "Coverage amplitude and fraction residual must share the "
                "same causal visible channel"
            )
        self.visibility_area_index = int(
            model_cfg.get("opportunity_visibility_area_index", 0)
        )
        self.visibility_area_log_norm_m2 = max(
            float(
                model_cfg.get(
                    "opportunity_visibility_area_log_norm_m2",
                    GAIN_VISIBILITY_AREA_LOG_NORM_M2,
                )
            ),
            1.0e-6,
        )
        self.visibility_baseline_scale = float(
            model_cfg.get("opportunity_visibility_baseline_scale", 1.0)
        )
        self.visibility_baseline_bias = float(
            model_cfg.get("opportunity_visibility_baseline_bias", 0.0)
        )
        if self.visibility_residual_output and not self.visibility_input:
            raise ValueError(
                "opportunity visibility-residual output requires visibility input"
            )
        if self.patch_input and (
            self.visibility_residual_output
            or bool(model_cfg.get("opportunity_pocket_fraction_output", False))
        ):
            raise ValueError(
                "opportunity patch output is mutually exclusive with scalar "
                "visibility-residual and pocket-fraction outputs"
            )
        if self.visibility_input and not (
            0 <= self.visibility_area_index < self.visibility_dim
        ):
            raise ValueError(
                "opportunity visibility area index is outside visibility width"
            )
        self.pocket_fraction_output = bool(
            model_cfg.get("opportunity_pocket_fraction_output", False)
        )
        self.comparative_input = bool(
            model_cfg.get("opportunity_comparative_input", False)
        )
        if self.pocket_fraction_output and not self.geometry_input:
            raise ValueError(
                "opportunity pocket-fraction output requires geometry input"
            )
        self.pocket_max_area_m2 = max(
            float(model_cfg.get("opportunity_pocket_max_area_m2", 2000.0)),
            1.0e-6,
        )
        loss_cfg = (config or {}).get("loss", {}) if isinstance(config, dict) else {}
        self.target_transform = str(
            loss_cfg.get("opportunity_target_transform", "none") or "none"
        ).strip().lower()
        base_input_dim = (
            d_fusion
            + self.direct_pair_dim
            + self.geometry_dim
            + self.visibility_dim
        )
        head_input_dim = (
            3 * base_input_dim if self.comparative_input else base_input_dim
        )
        self.net = nn.Sequential(
            nn.Linear(
                head_input_dim,
                d_hidden,
            ),
            nn.LayerNorm(d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, 1),
        )
        self.patch_net = (
            GainDiscoveryPatchNet(
                d_context=d_fusion,
                channels=self.patch_channels,
                base=int(model_cfg.get("opportunity_patch_base_channels", 16)),
            )
            if self.patch_input
            else None
        )
        self.team_context_proj = (
            nn.Linear(self.team_context_dim, d_fusion, bias=False)
            if self.team_context_input
            else None
        )
        self.team_logit_residual_head = (
            nn.Linear(self.team_context_dim, 1)
            if self.team_logit_residual
            else None
        )
        self.amplitude_calibrator = (
            GainPhysicalAmplitudeCalibrator(
                team_context_dim=self.team_context_dim,
                area_log_norm_m2=float(
                    model_cfg.get(
                        "opportunity_amplitude_calibration_area_log_norm_m2",
                        1600.0,
                    )
                ),
                maximum_scale=float(
                    model_cfg.get(
                        "opportunity_amplitude_calibration_maximum_scale", 2.0
                    )
                ),
                maximum_offset_fraction=float(
                    model_cfg.get(
                        "opportunity_amplitude_calibration_maximum_offset_fraction",
                        0.10,
                    )
                ),
            )
            if self.amplitude_calibration_enabled
            else None
        )
        self.fraction_residual_calibrator = (
            OpportunityFractionResidualCalibrator(
                team_context_dim=self.team_context_dim,
                hidden_dim=int(
                    model_cfg.get(
                        "opportunity_fraction_residual_hidden_dim", 16
                    )
                ),
                area_log_norm_m2=float(
                    model_cfg.get(
                        "opportunity_fraction_residual_area_log_norm_m2",
                        1600.0,
                    )
                ),
                maximum_fraction_step=float(
                    model_cfg.get(
                        "opportunity_fraction_residual_maximum_fraction_step",
                        1.0,
                    )
                ),
                detach_features=bool(
                    model_cfg.get(
                        "opportunity_fraction_residual_detach_features", True
                    )
                ),
                residual_mode=str(
                    model_cfg.get(
                        "opportunity_fraction_residual_mode",
                        "directional_capacity_v27",
                    )
                ),
                path_context_dim=self.fraction_residual_path_context_dim,
            )
            if self.fraction_residual_calibration_enabled
            else None
        )
        self.row_comparison_calibrator = (
            OpportunityRowComparisonCalibrator(
                input_scale=float(
                    model_cfg.get(
                        "opportunity_row_comparison_calibration_input_scale",
                        1.0,
                    )
                ),
                residual_bound=float(
                    model_cfg.get(
                        "opportunity_row_comparison_calibration_residual_bound",
                        1.0,
                    )
                ),
                detach_features=bool(
                    model_cfg.get(
                        "opportunity_row_comparison_calibration_detach_features",
                        True,
                    )
                ),
            )
            if self.row_comparison_calibration_enabled
            else None
        )
        if self.team_context_proj is not None:
            # A V79 checkpoint plus this default-off path starts bit-exactly at
            # the accepted initializer.  Training learns only the correction
            # attributable to teammates' locked motion.
            nn.init.zeros_(self.team_context_proj.weight)
        if self.team_logit_residual_head is not None:
            # Directly calibrate discovery novelty under simultaneous teammate
            # motion.  Zero initialization keeps the V82 field bit-exact.
            nn.init.zeros_(self.team_logit_residual_head.weight)
            nn.init.zeros_(self.team_logit_residual_head.bias)
        if self.patch_net is not None:
            prior = min(
                max(
                    float(model_cfg.get("opportunity_patch_prior", 0.015)),
                    1.0e-5,
                ),
                1.0 - 1.0e-5,
            )
            nn.init.zeros_(self.patch_net.output.weight)
            nn.init.constant_(
                self.patch_net.output.bias,
                math.log(prior / (1.0 - prior)),
            )
        if self.pocket_fraction_output:
            prior = min(
                max(
                    float(
                        model_cfg.get(
                            "opportunity_pocket_fraction_prior", 0.02
                        )
                    ),
                    1.0e-5,
                ),
                1.0 - 1.0e-5,
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.constant_(self.net[-1].bias, math.log(prior / (1.0 - prior)))
        elif self.visibility_residual_output:
            # A fresh probe starts as the auditable analytic visibility
            # baseline.  Training learns only its execution/hidden-map error.
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        score_mid: torch.Tensor,
        direct_pair_features: Optional[torch.Tensor] = None,
        geometry_features: Optional[torch.Tensor] = None,
        visibility_features: Optional[torch.Tensor] = None,
        patch_features: Optional[torch.Tensor] = None,
        team_context_features: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        physical_upper_bound: Optional[torch.Tensor] = None,
        patch_input_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        prediction, _ = self.forward_with_discovery(
            score_mid,
            direct_pair_features,
            geometry_features,
            visibility_features,
            patch_features,
            team_context_features,
            valid_mask,
            physical_upper_bound,
            patch_input_valid,
        )
        return prediction

    def _apply_row_comparison_calibration(
        self,
        prediction: torch.Tensor,
        upper_bound: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.row_comparison_calibrator is None:
            return prediction
        return self.row_comparison_calibrator(
            prediction,
            upper_bound,
            valid_mask,
        )

    def forward_with_discovery(
        self,
        score_mid: torch.Tensor,
        direct_pair_features: Optional[torch.Tensor] = None,
        geometry_features: Optional[torch.Tensor] = None,
        visibility_features: Optional[torch.Tensor] = None,
        patch_features: Optional[torch.Tensor] = None,
        team_context_features: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        physical_upper_bound: Optional[torch.Tensor] = None,
        patch_input_valid: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.patch_input:
            if patch_features is None:
                raise ValueError(
                    "patch-conditioned opportunity head requires patch_features"
                )
            expected = (
                *score_mid.shape[:2],
                self.patch_channels,
                self.patch_size,
                self.patch_size,
            )
            if tuple(patch_features.shape) != expected:
                raise ValueError(
                    "opportunity patch features must match configured pair shape: "
                    f"{tuple(patch_features.shape)} != {expected}"
                )
            n, m = score_mid.shape[:2]
            resolved_patch_valid = None
            if patch_input_valid is not None:
                resolved_patch_valid = torch.as_tensor(
                    patch_input_valid,
                    device=score_mid.device,
                    dtype=torch.bool,
                )
                if tuple(resolved_patch_valid.shape) != (n, m):
                    raise ValueError(
                        "gain_patch_input_valid must match opportunity pair shape"
                    )
            resolved_physical_upper = None
            if physical_upper_bound is not None:
                resolved_physical_upper = torch.as_tensor(
                    physical_upper_bound,
                    device=score_mid.device,
                    dtype=score_mid.dtype,
                )
                if tuple(resolved_physical_upper.shape) != (n, m):
                    raise ValueError(
                        "Gain physical upper bound must match opportunity pair shape"
                    )
                if not bool(torch.isfinite(resolved_physical_upper).all()):
                    raise ValueError("Gain physical upper bound must be finite")
                resolved_physical_upper = resolved_physical_upper.clamp_min(0.0)
            patch = patch_features.to(device=score_mid.device)
            if patch.dtype == torch.uint8:
                patch = patch.to(dtype=score_mid.dtype) / float(
                    GAIN_PATH_PATCH_ENCODING_MAX
                )
            else:
                patch = patch.to(dtype=score_mid.dtype)
                if bool((patch < 0.0).any()) or bool((patch > 1.0).any()):
                    raise ValueError(
                        "floating opportunity patch features must be in [0,1]"
                    )
            flat_patch = patch.reshape(
                n * m,
                self.patch_channels,
                self.patch_size,
                self.patch_size,
            )
            patch_context = score_mid
            normalized_team_context = None
            if self.team_context_input:
                if team_context_features is None:
                    raise ValueError(
                        "team-conditioned opportunity head requires "
                        "team_context_features"
                    )
                expected_team = (*score_mid.shape[:2], self.team_context_dim)
                if tuple(team_context_features.shape) != expected_team:
                    raise ValueError(
                        "opportunity team context must match configured pair shape: "
                        f"{tuple(team_context_features.shape)} != {expected_team}"
                    )
                assert self.team_context_proj is not None
                normalized_team_context = team_context_features.to(
                    device=score_mid.device,
                    dtype=score_mid.dtype,
                )
                patch_context = patch_context + self.team_context_proj(
                    normalized_team_context
                )
            flat_context = patch_context.reshape(n * m, score_mid.shape[-1])
            assert self.patch_net is not None
            logits = self.patch_net(flat_patch, flat_context).reshape(
                n,
                m,
                self.patch_size,
                self.patch_size,
            )
            if self.team_logit_residual:
                assert normalized_team_context is not None
                assert self.team_logit_residual_head is not None
                team_logit = self.team_logit_residual_head(
                    normalized_team_context
                ).squeeze(-1).clamp(-4.0, 4.0)
                logits = logits + team_logit.unsqueeze(-1).unsqueeze(-1)
            capacity = float(self.patch_pooling_scale**2)
            eligible_encoded = patch[..., self.patch_eligible_channel, :, :]
            eligible_fraction = torch.round(
                eligible_encoded * capacity
            ) / capacity
            physical_gain_m2 = (
                torch.sigmoid(logits)
                * eligible_fraction
                * float(self.patch_resolution_m**2)
            ).sum(dim=(-2, -1))
            cell_area_m2 = float(self.patch_resolution_m**2)
            eligible_area_m2 = (
                eligible_fraction * cell_area_m2
            ).sum(dim=(-2, -1))
            # A* may fail for an otherwise executable candidate (represented
            # by anchor=(-1,-1)).  Before this branch existed, the all-zero
            # patch made its physical upper bound exactly zero.  With the
            # explicit validity bit and a decision-time pocket upper, use a
            # context-conditioned scalar fallback while preserving the old
            # expression bit-for-bit for valid-anchor rows.
            invalid_patch = (
                None
                if resolved_patch_valid is None
                else ~resolved_patch_valid
            )
            if invalid_patch is not None and bool(invalid_patch.any()):
                if resolved_physical_upper is None:
                    raise ValueError(
                        "invalid Gain patch input requires a decision-time "
                        "physical upper bound"
                    )
                effective_area_m2 = torch.where(
                    resolved_patch_valid,
                    eligible_area_m2,
                    resolved_physical_upper,
                )
                fallback_probability = torch.sigmoid(
                    logits.mean(dim=(-2, -1))
                )
                physical_gain_m2 = torch.where(
                    resolved_patch_valid,
                    physical_gain_m2,
                    fallback_probability * resolved_physical_upper,
                )
            else:
                effective_area_m2 = eligible_area_m2
            visible_area_m2 = None
            if (
                self.amplitude_calibrator is not None
                or self.fraction_residual_calibrator is not None
            ):
                assert normalized_team_context is not None
                visible_channel = (
                    self.fraction_residual_calibration_visible_channel
                    if self.fraction_residual_calibrator is not None
                    else self.amplitude_calibration_visible_channel
                )
                visible_encoded = patch[
                    ..., visible_channel, :, :
                ]
                visible_fraction = torch.round(
                    visible_encoded * capacity
                ) / capacity
                visible_area_m2 = (
                    visible_fraction * cell_area_m2
                ).sum(dim=(-2, -1))
            if self.amplitude_calibrator is not None:
                assert visible_area_m2 is not None
                physical_gain_m2 = self.amplitude_calibrator(
                    physical_gain_m2,
                    effective_area_m2,
                    visible_area_m2,
                    normalized_team_context,
                )
            if self.fraction_residual_calibrator is not None:
                assert visible_area_m2 is not None
                assert normalized_team_context is not None
                physical_gain_m2 = self.fraction_residual_calibrator(
                    physical_gain_m2,
                    effective_area_m2,
                    visible_area_m2,
                    normalized_team_context,
                    visibility_features
                    if self.fraction_residual_path_context_input
                    else None,
                )
            if self.target_transform == "signed_sqrt":
                # A candidate with no eligible unknown area has exactly zero
                # physical gain.  ``sqrt(clamp_min(x, 0))`` has an infinite
                # derivative at that point; even a zero upstream regression
                # gradient then becomes 0 * inf = NaN and contaminates every
                # UNet parameter.  Keep the forward value bit-exact while
                # making the inactive zero-area branch have zero gradient.
                positive_gain = physical_gain_m2 > 0.0
                safe_gain = physical_gain_m2.clamp_min(
                    torch.finfo(physical_gain_m2.dtype).tiny
                )
                prediction = torch.where(
                    positive_gain,
                    torch.sqrt(safe_gain),
                    torch.zeros_like(physical_gain_m2),
                )
                calibration_upper = torch.sqrt(effective_area_m2)
            elif self.target_transform in {"none", "identity"}:
                prediction = physical_gain_m2
                calibration_upper = effective_area_m2
            else:
                raise ValueError(
                    "opportunity patch output does not support target transform "
                    f"{self.target_transform!r}"
                )
            return self._apply_row_comparison_calibration(
                prediction,
                calibration_upper,
                valid_mask,
            ), logits
        return (
            self._forward_tabular(
                score_mid,
                direct_pair_features,
                geometry_features,
                visibility_features,
            ),
            None,
        )

    def _forward_tabular(
        self,
        score_mid: torch.Tensor,
        direct_pair_features: Optional[torch.Tensor] = None,
        geometry_features: Optional[torch.Tensor] = None,
        visibility_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if score_mid.dim() != 3:
            raise ValueError("score_mid must have shape [N, M, d_score_mid]")
        features = score_mid
        if self.direct_pair_input:
            if direct_pair_features is None:
                raise ValueError(
                    "direct-pair opportunity head requires direct_pair_features"
                )
            expected = (*score_mid.shape[:2], self.direct_pair_dim)
            if tuple(direct_pair_features.shape) != tuple(expected):
                raise ValueError(
                    "direct opportunity features must match configured pair shape: "
                    f"{tuple(direct_pair_features.shape)} != {tuple(expected)}"
                )
            features = torch.cat(
                (
                    score_mid,
                    direct_pair_features.to(
                        device=score_mid.device,
                        dtype=score_mid.dtype,
                    ),
                ),
                dim=-1,
            )
        if self.geometry_input:
            if geometry_features is None:
                raise ValueError(
                    "geometry-conditioned opportunity head requires geometry_features"
                )
            expected = (*score_mid.shape[:2], self.geometry_dim)
            if tuple(geometry_features.shape) != tuple(expected):
                raise ValueError(
                    "opportunity geometry features must match configured pair shape: "
                    f"{tuple(geometry_features.shape)} != {tuple(expected)}"
                )
            features = torch.cat(
                (
                    features,
                    geometry_features.to(
                        device=score_mid.device,
                        dtype=score_mid.dtype,
                    ),
                ),
                dim=-1,
            )
        if self.visibility_input:
            if visibility_features is None:
                raise ValueError(
                    "visibility-conditioned opportunity head requires "
                    "visibility_features"
                )
            expected = (*score_mid.shape[:2], self.visibility_dim)
            if tuple(visibility_features.shape) != tuple(expected):
                raise ValueError(
                    "opportunity visibility features must match configured pair "
                    f"shape: {tuple(visibility_features.shape)} != {tuple(expected)}"
                )
            features = torch.cat(
                (
                    features,
                    visibility_features.to(
                        device=score_mid.device,
                        dtype=score_mid.dtype,
                    ),
                ),
                dim=-1,
            )
        if self.comparative_input:
            # Gain is a choice among the current candidate set.  Candidate,
            # row context, and candidate-minus-context preserve absolute
            # physical evidence while making the within-row comparison
            # explicit.  This path is head-local and cannot alter ScoreHead.
            row_mean = features.mean(dim=1, keepdim=True).expand_as(features)
            features = torch.cat(
                (features, row_mean, features - row_mean), dim=-1
            )
        raw = self.net(features).squeeze(-1)
        if self.visibility_residual_output:
            assert visibility_features is not None
            normalized_log_area = visibility_features[
                ..., self.visibility_area_index
            ].to(device=raw.device, dtype=raw.dtype).clamp(0.0, 1.0)
            visible_area_m2 = torch.expm1(
                normalized_log_area
                * math.log1p(self.visibility_area_log_norm_m2)
            )
            analytic = visible_area_m2
            if self.target_transform == "signed_sqrt":
                analytic = torch.sqrt(visible_area_m2.clamp_min(0.0))
            analytic = (
                self.visibility_baseline_scale * analytic
                + self.visibility_baseline_bias
            )
            prediction = (analytic + raw).clamp_min(0.0)
            return self._apply_row_comparison_calibration(prediction)
        if not self.pocket_fraction_output:
            return self._apply_row_comparison_calibration(raw)
        assert geometry_features is not None
        normalized_log_area = geometry_features[..., 0].to(
            device=raw.device, dtype=raw.dtype
        ).clamp(0.0, 1.0)
        pocket_area_m2 = torch.expm1(
            normalized_log_area * math.log1p(self.pocket_max_area_m2)
        )
        physical_gain_m2 = pocket_area_m2 * torch.sigmoid(raw)
        if self.target_transform == "signed_sqrt":
            prediction = torch.sqrt(physical_gain_m2.clamp_min(0.0))
        else:
            prediction = physical_gain_m2
        return self._apply_row_comparison_calibration(prediction)


class TargetFrontierValidT1Head(PairwiseMLPHead):
    """Binary: is the target frontier still valid after one step?"""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_score_mid")


class EnergyUsedHead(PairwiseMLPHead):
    """Regression: energy consumed after one step."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        transform = str((model_cfg.get("energy_output_transform", "softplus") or "softplus")).strip().lower()
        output_activation = nn.Softplus() if transform == "softplus" else None
        super().__init__(
            config=config,
            d_fusion=d_fusion,
            d_hidden=d_hidden,
            output_activation=output_activation,
            input_key="d_score_mid",
        )


class ComputeDelayHead(PositivePairwiseHead):
    """Positive: compute delay in ms after one step."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_score_mid")


class CommRiskHead(PairwiseMLPHead):
    """Regression 0-1: communication risk after one step."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(
            config=config, d_fusion=d_fusion, d_hidden=d_hidden,
            output_activation=nn.Sigmoid(), input_key="d_score_mid",
        )


class BetterFrontierBeforeArrivalMarginKHead(PairwiseMLPHead):
    """Regression: utility margin of a better frontier discovered before arrival within K steps."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_score_mid")


class BetterFrontierAfterArrivalMarginKHead(PairwiseMLPHead):
    """Regression: utility margin of a better frontier discovered after arrival within K steps."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_score_mid")


class BetterFrontierAfterArrivalMarginKHurdleHead(HurdleHead):
    """Predicts after-arrival better-frontier margin with existence logits plus positive magnitude."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_score_mid")


class AfterArrivalBetterBucketKHead(PairwiseMultiClassHead):
    """Predicts a bucketed after-arrival better-frontier severity class."""

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64, num_classes: int = 5):
        super().__init__(num_classes=num_classes, config=config, d_fusion=d_fusion, d_hidden=d_hidden, input_key="d_score_mid")


class SwitchRegretHead(PairwiseMLPHead):
    """Binary classification: 1 = premature switch risk (locked target still valid
    but the candidate differs from it), 0 = no risk (same target or no locked target).

    v2 env-integrated: reads ``score_mid``, outputs logits f(B) where B is a float
    used as-is (treated as probability via separate BCE loss).
    """

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(
            config=config, d_fusion=d_fusion, d_hidden=d_hidden,
            input_key="d_score_mid",
        )


class SwitchAdvantageHead(PairwiseMLPHead):
    """Predicts an unbounded signed keep-vs-switch advantage.

    The output is normalized by ``loss.switch_advantage_scale`` during target
    construction.  No output activation is used: zero is the keep/switch
    indifference point and both favorable and unfavorable switches must remain
    representable.
    """

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 64):
        super().__init__(
            config=config,
            d_fusion=d_fusion,
            d_hidden=d_hidden,
            input_key="d_score_mid",
        )


class MonotonicPhysicalSwitchRiskCalibrator(nn.Module):
    """Calibrate Switch risk from decision-time candidate-minus-keep evidence."""

    def __init__(
        self,
        *,
        maximum_logit_scale: float = 4.0,
        maximum_bias: float = 4.0,
        maximum_evidence_weight: float = 4.0,
    ) -> None:
        super().__init__()
        self.maximum_logit_scale = float(maximum_logit_scale)
        self.maximum_bias = float(maximum_bias)
        self.maximum_evidence_weight = float(maximum_evidence_weight)
        if (
            not math.isfinite(self.maximum_logit_scale)
            or self.maximum_logit_scale <= 1.0
            or not math.isfinite(self.maximum_bias)
            or self.maximum_bias <= 0.0
            or not math.isfinite(self.maximum_evidence_weight)
            or self.maximum_evidence_weight <= 0.0
        ):
            raise ValueError(
                "physical Switch risk calibration bounds must be finite and positive"
            )
        self.log_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.astar_delta_weight = nn.Parameter(
            torch.zeros((), dtype=torch.float32)
        )
        self.comm_delta_weight = nn.Parameter(
            torch.zeros((), dtype=torch.float32)
        )

    @staticmethod
    def _bounded(value: torch.Tensor, bound: float) -> torch.Tensor:
        return float(bound) * torch.tanh(value / float(bound))

    def forward(
        self,
        raw_logit: torch.Tensor,
        astar_delta_normalized: torch.Tensor,
        comm_rule_delta: torch.Tensor,
    ) -> torch.Tensor:
        if not (
            raw_logit.shape
            == astar_delta_normalized.shape
            == comm_rule_delta.shape
        ):
            raise ValueError(
                "physical Switch risk calibration inputs must have equal shapes"
            )
        log_bound = math.log(self.maximum_logit_scale)
        positive_scale = torch.exp(
            self._bounded(self.log_scale, log_bound)
        )
        bias = self._bounded(self.bias, self.maximum_bias)
        astar_weight = self._bounded(
            self.astar_delta_weight, self.maximum_evidence_weight
        )
        comm_weight = self._bounded(
            self.comm_delta_weight, self.maximum_evidence_weight
        )
        return (
            positive_scale * raw_logit
            + bias
            + astar_weight * torch.tanh(astar_delta_normalized)
            + comm_weight * comm_rule_delta.clamp(-1.0, 1.0)
        )

    def contract(self) -> dict[str, object]:
        log_bound = math.log(self.maximum_logit_scale)
        return {
            "enabled": True,
            "formula": (
                "sigmoid(positive_scale*raw_logit+bias+"
                "astar_weight*tanh(candidate_minus_keep_astar_norm)+"
                "comm_weight*clip(candidate_minus_keep_comm_rule,-1,1))"
            ),
            "raw_logit_slope": float(
                torch.exp(
                    self._bounded(self.log_scale.detach(), log_bound)
                ).cpu()
            ),
            "raw_logit_slope_strictly_positive": True,
            "maximum_logit_scale": self.maximum_logit_scale,
            "maximum_absolute_bias": self.maximum_bias,
            "maximum_absolute_evidence_weight": self.maximum_evidence_weight,
            "teacher_scores_used": False,
            "branch_outcomes_used_as_input": False,
        }


class PhysicalSwitchProfileRiskCalibrator(nn.Module):
    """Calibrate scalar Switch risk from five predicted adverse severities.

    The profile is derived solely from the five signed physical predictions
    already emitted by :class:`PhysicalSwitchOutcomeHead`.  It does not read
    labels, teacher utilities, branch after-states, metadata, or scene IDs.
    Zero parameters make the module an exact identity.
    """

    def __init__(
        self,
        config=None,
        *,
        maximum_bias: float = 4.0,
        maximum_profile_weight: float = 4.0,
        detach_components: bool = True,
    ) -> None:
        super().__init__()
        self.maximum_bias = float(maximum_bias)
        self.maximum_profile_weight = float(maximum_profile_weight)
        self.detach_components = bool(detach_components)
        if (
            not math.isfinite(self.maximum_bias)
            or self.maximum_bias <= 0.0
            or not math.isfinite(self.maximum_profile_weight)
            or self.maximum_profile_weight <= 0.0
        ):
            raise ValueError(
                "physical Switch profile calibration bounds must be finite "
                "and positive"
            )
        targets = (config or {}).get("targets") or {}
        self.severity_scale_multiplier = float(
            targets.get("physical_switch_risk_severity_scale_multiplier", 2.0)
        )
        if self.severity_scale_multiplier <= 0.0:
            raise ValueError(
                "physical Switch profile severity multiplier must be positive"
            )
        self.profile_weight = nn.Parameter(
            torch.zeros(len(PHYSICAL_SWITCH_COMPONENTS), dtype=torch.float32)
        )
        self.bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.register_buffer(
            "favorable_sign",
            torch.tensor(
                [
                    PHYSICAL_SWITCH_FAVORABLE_SIGN[name]
                    for name in PHYSICAL_SWITCH_COMPONENTS
                ],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "adverse_threshold",
            torch.tensor(
                [
                    PHYSICAL_SWITCH_ADVERSE_THRESHOLDS[name]
                    for name in PHYSICAL_SWITCH_COMPONENTS
                ],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "component_scale",
            torch.tensor(
                physical_switch_component_scales(config), dtype=torch.float32
            ),
        )

    @staticmethod
    def _bounded(value: torch.Tensor, bound: float) -> torch.Tensor:
        return float(bound) * torch.tanh(value / float(bound))

    def adverse_profile(self, components: torch.Tensor) -> torch.Tensor:
        if components.size(-1) != len(PHYSICAL_SWITCH_COMPONENTS):
            raise ValueError(
                "physical Switch profile calibration expects five components"
            )
        source = components.detach() if self.detach_components else components
        favorable = self.favorable_sign.to(
            device=source.device, dtype=source.dtype
        )
        threshold = self.adverse_threshold.to(
            device=source.device, dtype=source.dtype
        )
        scale = self.component_scale.to(
            device=source.device, dtype=source.dtype
        )
        adverse_magnitude = torch.clamp_min(
            -(source * favorable) - threshold,
            0.0,
        )
        normalized = adverse_magnitude / (
            self.severity_scale_multiplier * scale
        ).clamp_min(1.0e-8)
        return torch.tanh(normalized)

    def forward(
        self,
        raw_logit: torch.Tensor,
        predicted_components: torch.Tensor,
    ) -> torch.Tensor:
        if tuple(predicted_components.shape[:-1]) != tuple(raw_logit.shape):
            raise ValueError(
                "physical Switch profile and raw logit pair shapes must match"
            )
        profile = self.adverse_profile(predicted_components)
        weight = self._bounded(
            self.profile_weight, self.maximum_profile_weight
        ).to(device=profile.device, dtype=profile.dtype)
        bias = self._bounded(self.bias, self.maximum_bias).to(
            device=profile.device, dtype=profile.dtype
        )
        return raw_logit + bias + (profile * weight).sum(dim=-1)

    def contract(self) -> dict[str, object]:
        return {
            "enabled": True,
            "formula": (
                "sigmoid(raw_logit + bounded_bias + "
                "sum_k(bounded_weight[k]*predicted_adverse_profile[k]))"
            ),
            "profile": (
                "tanh(max(-favorable_sign[k]*predicted_delta[k]-"
                "threshold[k],0)/(severity_multiplier*component_scale[k]))"
            ),
            "components": list(PHYSICAL_SWITCH_COMPONENTS),
            "learned_parameter_count": sum(
                parameter.numel() for parameter in self.parameters()
            ),
            "maximum_absolute_bias": self.maximum_bias,
            "maximum_absolute_profile_weight": self.maximum_profile_weight,
            "components_detached": self.detach_components,
            "identity_initialized": True,
            "teacher_scores_used": False,
            "branch_outcomes_used_as_input": False,
            "scene_id_used": False,
        }


class PhysicalSwitchOutcomeHead(nn.Module):
    """Structured keep-versus-switch physical counterfactual head.

    The candidate is never evaluated in isolation.  The head compares its
    learned state and decision-time physical evidence with the matched locked
    frontier, including explicit candidate-minus-keep differences and dwell
    time.  Same-as-locked outputs are hard constrained to exact zero.
    """

    def __init__(self, config=None, d_fusion: int = 128, d_hidden: int = 128):
        super().__init__()
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}
        d_fusion = int(model_cfg.get("d_score_mid", d_fusion))
        d_hidden = int(model_cfg.get("physical_switch_hidden", model_cfg.get("d_head_hidden", d_hidden)))
        self.evidence_dim = int(model_cfg.get("physical_switch_evidence_dim", 18))
        self.num_components = len(PHYSICAL_SWITCH_COMPONENTS)
        self.channel_risk = bool(
            model_cfg.get("physical_switch_channel_risk", False)
        )
        self.risk_target_mode = physical_switch_risk_target_mode(config)
        default_risk_from_components = (
            self.risk_target_mode
            == PHYSICAL_SWITCH_RISK_ADVERSE_MAGNITUDE_TANH
        )
        self.risk_from_components = bool(
            model_cfg.get(
                "physical_switch_risk_from_components",
                default_risk_from_components,
            )
        )
        self.risk_calibration_enabled = bool(
            model_cfg.get("physical_switch_risk_calibration_enabled", False)
        )
        self.profile_calibration_enabled = bool(
            model_cfg.get(
                "physical_switch_profile_calibration_enabled", False
            )
        )
        self.risk_calibration_astar_evidence_index = int(
            model_cfg.get(
                "physical_switch_risk_calibration_astar_evidence_index",
                self.evidence_dim - 2,
            )
        )
        self.risk_calibration_comm_evidence_index = int(
            model_cfg.get(
                "physical_switch_risk_calibration_comm_evidence_index",
                self.evidence_dim - 1,
            )
        )
        if self.risk_calibration_enabled and not (
            0
            <= self.risk_calibration_astar_evidence_index
            < self.evidence_dim
            and 0
            <= self.risk_calibration_comm_evidence_index
            < self.evidence_dim
        ):
            raise ValueError(
                "physical Switch risk calibration evidence indices are out of range"
            )
        self.risk_calibrator = (
            MonotonicPhysicalSwitchRiskCalibrator(
                maximum_logit_scale=float(
                    model_cfg.get(
                        "physical_switch_risk_calibration_maximum_logit_scale",
                        4.0,
                    )
                ),
                maximum_bias=float(
                    model_cfg.get(
                        "physical_switch_risk_calibration_maximum_bias", 4.0
                    )
                ),
                maximum_evidence_weight=float(
                    model_cfg.get(
                        "physical_switch_risk_calibration_maximum_evidence_weight",
                        4.0,
                    )
                ),
            )
            if self.risk_calibration_enabled
            else None
        )
        self.profile_calibrator = (
            PhysicalSwitchProfileRiskCalibrator(
                config,
                maximum_bias=float(
                    model_cfg.get(
                        "physical_switch_profile_calibration_maximum_bias", 4.0
                    )
                ),
                maximum_profile_weight=float(
                    model_cfg.get(
                        "physical_switch_profile_calibration_maximum_weight",
                        4.0,
                    )
                ),
                detach_components=bool(
                    model_cfg.get(
                        "physical_switch_profile_calibration_detach_components",
                        True,
                    )
                ),
            )
            if self.profile_calibration_enabled
            else None
        )
        self.config = config or {}
        self.keep_match_contract = str(
            (model_cfg.get("physical_switch_keep_match_contract")
             or "legacy_all_within_tolerance_v1")
        )
        self.public_keep_input_contract = str(
            (model_cfg.get("physical_switch_public_keep_input_contract")
             or "legacy_geometry_recompute_v0")
        )
        self.explicit_public_keep_identity = bool(
            explicit_public_keep_enabled(config)
        )
        explicit_match = self.keep_match_contract == EXPLICIT_KEEP_MATCH_CONTRACT
        explicit_input = (
            self.public_keep_input_contract
            == EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT
        )
        if explicit_match != explicit_input:
            raise ValueError(
                "Physical Switch explicit identity requires both v2 keep-match "
                "and decision-layer input contracts"
            )
        self.expert_input = bool(
            model_cfg.get("physical_switch_expert_input", False)
        )
        self.expert_dim = 3 if self.expert_input else 0
        comparator_dim = (
            3 * d_fusion
            + 3 * self.evidence_dim
            + 3 * self.expert_dim
            + 2
        )
        dropout = float(model_cfg.get("physical_switch_dropout", 0.1))
        risk_outputs = self.num_components if self.channel_risk else 1
        self.net = nn.Sequential(
            nn.Linear(comparator_dim, 2 * d_hidden),
            nn.LayerNorm(2 * d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, self.num_components + risk_outputs),
        )
        if bool(model_cfg.get("physical_switch_components_zero_init", False)):
            # New repair runs may opt into an analytic/neutral epoch-0
            # baseline.  Keep this opt-in so loading and reproducing legacy
            # checkpoints never changes their random initialization contract.
            final = self.net[-1]
            assert isinstance(final, nn.Linear)
            with torch.no_grad():
                final.weight[: self.num_components].zero_()
                final.bias[: self.num_components].zero_()
        if bool(model_cfg.get("physical_switch_risk_zero_init", False)):
            initial_probability = float(
                model_cfg.get("physical_switch_risk_initial_probability", 0.2)
            )
            if not 0.0 < initial_probability < 1.0:
                raise ValueError(
                    "physical_switch_risk_initial_probability must be in (0,1)"
                )
            initial_logit = torch.logit(torch.tensor(initial_probability))
            final = self.net[-1]
            assert isinstance(final, nn.Linear)
            with torch.no_grad():
                final.weight[-risk_outputs:].zero_()
                final.bias[-risk_outputs:].fill_(float(initial_logit.item()))
        self.register_buffer(
            "component_scales",
            torch.tensor(
                physical_switch_component_scales(config), dtype=torch.float32
            ),
        )
        if self.expert_input:
            expert_scales = model_cfg.get(
                "physical_switch_expert_scales", [25.0, 5.0, 1.0]
            )
            if not isinstance(expert_scales, (list, tuple)) or len(expert_scales) != 3:
                raise ValueError(
                    "physical_switch_expert_scales must contain Gain/Travel/Comm scales"
                )
            if any(float(value) <= 0.0 for value in expert_scales):
                raise ValueError("physical switch expert scales must be positive")
            self.register_buffer(
                "expert_scales",
                torch.tensor([float(value) for value in expert_scales]),
            )
        else:
            self.expert_scales = None

    def forward(
        self,
        score_mid: torch.Tensor,
        evidence: torch.Tensor,
        same_as_locked: torch.Tensor,
        locked_target_valid: torch.Tensor,
        dwell_time: torch.Tensor,
        expert_outcomes: Optional[torch.Tensor] = None,
        *,
        public_keep_index: Optional[torch.Tensor] = None,
        public_same_mask: Optional[torch.Tensor] = None,
        physical_switch_action_mask: Optional[torch.Tensor] = None,
        public_keep_identity: Optional[PublicKeepIdentity] = None,
        # Short aliases used by older integration probes.  They are accepted
        # only as explicit-v2 fields and never alter the legacy positional
        # contract.
        same_mask: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        if score_mid.dim() != 3:
            raise ValueError("score_mid must have shape [N, M, d_score_mid]")
        pair_shape = tuple(score_mid.shape[:2])
        expected_evidence = (*pair_shape, self.evidence_dim)
        if tuple(evidence.shape) != expected_evidence:
            raise ValueError(
                "physical switch evidence must match configured pair shape: "
                f"{tuple(evidence.shape)} != {expected_evidence}"
            )
        for name, value in (
            ("same_as_locked", same_as_locked),
            ("locked_target_valid", locked_target_valid),
            ("dwell_time", dwell_time),
        ):
            # ``locked_target_valid`` was historically [N,M].  Explicit v2
            # identity uses a row vector [N], while same/dwell remain pair
            # matrices.  Keep the old positional API intact.
            if (
                self.explicit_public_keep_identity
                and name == "locked_target_valid"
                and tuple(value.shape) == (pair_shape[0],)
            ):
                continue
            if tuple(value.shape) != pair_shape:
                raise ValueError(
                    f"physical switch {name} shape {tuple(value.shape)} != {pair_shape}"
                )
        if self.expert_input:
            expected_expert = (*pair_shape, 3)
            if expert_outcomes is None or tuple(expert_outcomes.shape) != expected_expert:
                actual = None if expert_outcomes is None else tuple(expert_outcomes.shape)
                raise ValueError(
                    "physical switch expert outcomes must be [N, M, 3] "
                    f"Gain/Travel/Comm levels: {actual} != {expected_expert}"
                )

        num_robots, num_frontiers = pair_shape
        explicit_identity = self.explicit_public_keep_identity
        if public_same_mask is None and same_mask is not None:
            public_same_mask = same_mask
        if physical_switch_action_mask is None and action_mask is not None:
            physical_switch_action_mask = action_mask
        if not explicit_identity and (
            public_keep_identity is not None
            or public_keep_index is not None
            or public_same_mask is not None
            or physical_switch_action_mask is not None
        ):
            raise ValueError(
                "explicit public KEEP identity inputs require the v2 Physical Switch contract"
            )
        identity = None
        if explicit_identity:
            if public_keep_identity is not None:
                identity = validate_public_keep_identity(
                    public_keep_identity,
                    action_mask=physical_switch_action_mask,
                    expected_shape=pair_shape,
                )
                public_keep_index = identity.public_keep_index
                public_same_mask = identity.public_same_mask
                locked_target_valid = identity.locked_target_present
                physical_switch_action_mask = identity.action_mask
            if (
                public_keep_index is None
                or public_same_mask is None
                or physical_switch_action_mask is None
            ):
                raise ValueError(
                    "explicit Physical Switch identity requires "
                    "public_keep_index, public_same_mask and "
                    "physical_switch_action_mask"
                )
            # Normalize/validate the explicit fields through the leaf contract.
            if identity is None:
                identity = validate_public_keep_identity(
                    {
                        "public_keep_index": public_keep_index,
                        "public_same_mask": public_same_mask,
                        "locked_target_present": locked_target_valid,
                        "action_mask": physical_switch_action_mask,
                        "nearest_index": torch.as_tensor(
                            public_keep_index, dtype=torch.long
                        ).clone(),
                        "physical_switch_keep_match_contract": self.keep_match_contract,
                        "public_keep_input_contract": self.public_keep_input_contract,
                    },
                    action_mask=physical_switch_action_mask,
                    expected_shape=pair_shape,
                )
            same = identity.public_same_mask.to(
                device=score_mid.device, dtype=torch.bool
            )
            action_mask = identity.action_mask.to(
                device=score_mid.device, dtype=torch.bool
            )
            lock_declared = identity.locked_target_present.to(
                device=score_mid.device, dtype=torch.bool
            )
            public_index = identity.public_keep_index.to(
                device=score_mid.device, dtype=torch.long
            )
            row_has_lock = lock_declared & (public_index >= 0)
        else:
            same = same_as_locked.to(device=score_mid.device, dtype=torch.bool)
            lock_declared = locked_target_valid.to(
                device=score_mid.device, dtype=score_mid.dtype
            ) > 0.5
            # Legacy behavior intentionally derives availability from the
            # geometry-produced same mask; do not change old checkpoints.
            row_has_lock = lock_declared.any(dim=1) & same.any(dim=1)
            action_mask = None
            public_index = same.to(dtype=torch.long).argmax(dim=1)
        if num_frontiers == 0:
            deltas = score_mid.new_zeros((num_robots, 0, self.num_components))
            empty = score_mid.new_zeros((num_robots, 0))
            result = {
                "deltas": deltas,
                "risk_logits": empty,
                "risk": empty,
                "uncalibrated_risk_logits": empty,
                "uncalibrated_risk": empty,
                "available_mask": same,
                "switch_required_mask": same,
            }
            if explicit_identity:
                result.update(
                    {
                        "public_keep_index": public_index,
                        "public_same_mask": same,
                        "locked_target_present": lock_declared,
                        "physical_switch_action_mask": action_mask,
                        "public_keep_input_contract": self.public_keep_input_contract,
                        "physical_switch_keep_match_contract": self.keep_match_contract,
                        "public_keep_identity_schema": identity.schema,
                        "public_keep_identity_provenance": dict(identity.provenance),
                    }
                )
            return result

        # Explicit v2 receives the decision-layer index.  Legacy keeps its
        # historical deterministic argmax fallback for compatibility.
        keep_index = public_index
        row_index = torch.arange(num_robots, device=score_mid.device)
        # Private/unmatched rows have no public KEEP column.  Index zero only
        # as a safe gather location; every resulting value is masked out by
        # ``row_has_lock`` below, so it cannot become apparent evidence.
        safe_keep_index = keep_index.clamp(min=0, max=max(num_frontiers - 1, 0))
        keep_state = score_mid[row_index, safe_keep_index]
        keep_evidence = evidence[row_index, safe_keep_index]
        expanded_state = keep_state.unsqueeze(1).expand(-1, num_frontiers, -1)
        expanded_evidence = keep_evidence.unsqueeze(1).expand(
            -1, num_frontiers, -1
        )
        typed_evidence = evidence.to(device=score_mid.device, dtype=score_mid.dtype)
        dwell = dwell_time.to(
            device=score_mid.device, dtype=score_mid.dtype
        ).unsqueeze(-1)
        valid_feature = row_has_lock.to(dtype=score_mid.dtype).view(
            num_robots, 1, 1
        ).expand(-1, num_frontiers, -1)
        expert_comparator = []
        expert_deltas = None
        if self.expert_input:
            assert expert_outcomes is not None
            typed_experts = expert_outcomes.detach().to(
                device=score_mid.device, dtype=score_mid.dtype
            )
            keep_experts = typed_experts[row_index, safe_keep_index]
            expanded_experts = keep_experts.unsqueeze(1).expand(
                -1, num_frontiers, -1
            )
            expert_deltas = typed_experts - expanded_experts
            assert self.expert_scales is not None
            expert_scales = self.expert_scales.to(
                device=score_mid.device, dtype=score_mid.dtype
            ).view(1, 1, -1)
            expert_comparator = [
                typed_experts / expert_scales,
                expanded_experts / expert_scales,
                expert_deltas / expert_scales,
            ]
        comparator = torch.cat(
            (
                score_mid,
                expanded_state,
                score_mid - expanded_state,
                typed_evidence,
                expanded_evidence,
                typed_evidence - expanded_evidence,
                *expert_comparator,
                dwell,
                valid_feature,
            ),
            dim=-1,
        )
        raw = self.net(comparator)
        scales = self.component_scales.to(
            device=score_mid.device, dtype=score_mid.dtype
        ).view(1, 1, -1)
        deltas = raw[..., : self.num_components] * scales
        if expert_deltas is not None:
            # These three channels are not re-learned by the switch head.  The
            # validated physical experts define their candidate-minus-keep
            # values directly; only progress/remaining and risk calibration
            # remain switch-specific.
            deltas = torch.cat((expert_deltas, deltas[..., 3:]), dim=-1)
        adverse_logits = None
        adverse_probabilities = None
        if self.risk_from_components:
            raw_risk = physical_switch_adverse_magnitude_risk(
                deltas,
                self.config,
            )
            risk_logits = torch.logit(
                raw_risk.clamp(1.0e-6, 1.0 - 1.0e-6)
            )
        elif self.channel_risk:
            adverse_logits = raw[..., self.num_components :]
            adverse_probabilities = torch.sigmoid(adverse_logits)
            raw_risk = adverse_probabilities.mean(dim=-1)
            # The existing loss API consumes a scalar logit.  This conversion
            # is exact up to the clamp and keeps the deployed probability equal
            # to the transparent mean of the five channel probabilities.
            risk_logits = torch.logit(raw_risk.clamp(1.0e-6, 1.0 - 1.0e-6))
        else:
            risk_logits = raw[..., self.num_components]
            raw_risk = torch.sigmoid(risk_logits)

        uncalibrated_risk_logits = risk_logits
        uncalibrated_risk = raw_risk
        if self.risk_calibrator is not None:
            evidence_delta = typed_evidence - expanded_evidence
            risk_logits = self.risk_calibrator(
                risk_logits,
                evidence_delta[
                    ..., self.risk_calibration_astar_evidence_index
                ],
                evidence_delta[
                    ..., self.risk_calibration_comm_evidence_index
                ],
            )
            raw_risk = torch.sigmoid(risk_logits)
        if self.profile_calibrator is not None:
            risk_logits = self.profile_calibrator(risk_logits, deltas)
            raw_risk = torch.sigmoid(risk_logits)

        if explicit_identity:
            assert action_mask is not None
            available = row_has_lock.unsqueeze(1) & action_mask
        else:
            available = row_has_lock.unsqueeze(1).expand(-1, num_frontiers)
        switch_required = available & ~same
        # Preserve exact controls and refuse to emit apparent evidence for a
        # row whose locked point cannot be matched at decision time.
        delta_mask = (available & ~same).unsqueeze(-1)
        deltas = torch.where(delta_mask, deltas, torch.zeros_like(deltas))
        risk = torch.where(
            switch_required,
            raw_risk,
            torch.zeros_like(risk_logits),
        )
        result = {
            "deltas": deltas,
            "risk_logits": risk_logits,
            "risk": risk,
            "uncalibrated_risk_logits": uncalibrated_risk_logits,
            "uncalibrated_risk": torch.where(
                switch_required,
                uncalibrated_risk,
                torch.zeros_like(uncalibrated_risk),
            ),
            "available_mask": available,
            "switch_required_mask": switch_required,
        }
        if explicit_identity:
            result.update(
                {
                    "public_keep_index": public_index,
                    "public_same_mask": same,
                    "locked_target_present": lock_declared,
                    "physical_switch_action_mask": action_mask,
                    "public_keep_input_contract": self.public_keep_input_contract,
                    "physical_switch_keep_match_contract": self.keep_match_contract,
                    "public_keep_identity_schema": identity.schema,
                    "public_keep_identity_provenance": dict(identity.provenance),
                }
            )
        if self.risk_calibrator is not None:
            result["risk_calibration_contract"] = (
                self.risk_calibrator.contract()
            )
        if self.profile_calibrator is not None:
            result["profile_calibration_contract"] = (
                self.profile_calibrator.contract()
            )
        if expert_deltas is not None:
            result["expert_deltas"] = torch.where(
                delta_mask[..., :1],
                expert_deltas,
                torch.zeros_like(expert_deltas),
            )
        if adverse_logits is not None and adverse_probabilities is not None:
            result["adverse_logits"] = adverse_logits
            result["adverse_probabilities"] = torch.where(
                switch_required.unsqueeze(-1),
                adverse_probabilities,
                torch.zeros_like(adverse_probabilities),
            )
        return result
