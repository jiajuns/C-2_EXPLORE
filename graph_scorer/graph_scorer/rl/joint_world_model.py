"""Joint discovery world-model utilities and a structured actor-critic.

The existing Gain patch head predicts a discovery logit field for every
robot-frontier pair in its own allocentric crop.  A scalar sum of each field
cannot represent two robots discovering the same cells.  This module provides
the missing contract:

1. convert one or more Gain-head logit fields to a common sparse global grid;
2. compute differentiable union/overlap/uncertainty for a legal joint action;
3. expose an exact categorical policy over feasible assignments, initialized
   as the sum of the existing pair scores plus a zero joint residual.

Nothing in this file consumes branch-after maps, teacher outcomes, or hidden
ground truth.  The only spatial inputs are decision-time prediction logits,
the causal eligible-pocket channel, and crop anchors.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class SparseDiscoveryField:
    """Canonical sparse discovery prediction for all robot-frontier pairs.

    Attributes:
        mean_probability: Effective probability mass ``[N, M, K]`` on a
            canonical global grid.  It already includes the causal eligible
            unknown-pocket fraction, so summing it times ``cell_area_m2`` is
            the expected individual discovery area.
        epistemic_variance: Historical API name for ensemble disagreement
            ``[N, M, K]`` after applying the same eligible fraction.  This is
            only an epistemic *proxy* until OOD and calibration tests pass.  A
            single predictor produces exact zero.
        global_cell_ids: Integer IDs ``[N, M, K]`` shared by overlapping crops.
        valid_mask: Deploy-time pair validity ``[N, M]``.  Invalid candidates
            carry zero probability and variance.
        cell_area_m2: Area represented by one canonical cell.
        ensemble_probability: Optional per-world-hypothesis probabilities
            ``[E, N, M, K]``.  Ensemble member ``e`` must represent the same
            shared hidden-world hypothesis for every candidate.  Keeping this
            axis is essential: averaging pair marginals before union would
            erase cross-candidate correlation and can overestimate gain.
    """

    mean_probability: torch.Tensor
    epistemic_variance: torch.Tensor
    global_cell_ids: torch.Tensor
    valid_mask: torch.Tensor
    cell_area_m2: float
    ensemble_probability: Optional[torch.Tensor] = None

    @property
    def ensemble_disagreement(self) -> torch.Tensor:
        """Explicit name for the legacy ``epistemic_variance`` field."""

        return self.epistemic_variance

    def validate(self) -> None:
        if self.mean_probability.dim() != 3:
            raise ValueError("mean_probability must have shape [N, M, K]")
        expected = tuple(self.mean_probability.shape)
        if tuple(self.epistemic_variance.shape) != expected:
            raise ValueError("epistemic_variance must match mean_probability")
        if tuple(self.global_cell_ids.shape) != expected:
            raise ValueError("global_cell_ids must match mean_probability")
        if tuple(self.valid_mask.shape) != expected[:2]:
            raise ValueError("valid_mask must have shape [N, M]")
        if self.global_cell_ids.dtype != torch.long:
            raise ValueError("global_cell_ids must use torch.long")
        if self.valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must use torch.bool")
        if float(self.cell_area_m2) <= 0.0:
            raise ValueError("cell_area_m2 must be positive")
        if not bool(torch.isfinite(self.mean_probability).all()):
            raise ValueError("mean_probability must be finite")
        if not bool(torch.isfinite(self.epistemic_variance).all()):
            raise ValueError("epistemic_variance must be finite")
        if bool((self.mean_probability < 0.0).any()) or bool(
            (self.mean_probability > 1.0).any()
        ):
            raise ValueError("mean_probability must lie in [0, 1]")
        if bool((self.epistemic_variance < 0.0).any()):
            raise ValueError("epistemic_variance must be non-negative")
        if bool((self.global_cell_ids < 0).any()):
            raise ValueError("global_cell_ids must be non-negative")
        if self.ensemble_probability is not None:
            if self.ensemble_probability.dim() != 4:
                raise ValueError(
                    "ensemble_probability must have shape [E,N,M,K]"
                )
            if tuple(self.ensemble_probability.shape[1:]) != expected:
                raise ValueError(
                    "ensemble_probability must align with mean_probability"
                )
            if int(self.ensemble_probability.shape[0]) <= 0:
                raise ValueError("ensemble_probability must contain a member")
            if not bool(torch.isfinite(self.ensemble_probability).all()):
                raise ValueError("ensemble_probability must be finite")
            if bool((self.ensemble_probability < 0.0).any()) or bool(
                (self.ensemble_probability > 1.0).any()
            ):
                raise ValueError("ensemble_probability must lie in [0, 1]")
            ensemble_mean = self.ensemble_probability.mean(dim=0)
            ensemble_variance = self.ensemble_probability.var(
                dim=0, unbiased=False
            )
            if not torch.allclose(
                ensemble_mean, self.mean_probability, atol=1.0e-5, rtol=1.0e-5
            ):
                raise ValueError(
                    "mean_probability must equal the ensemble member mean"
                )
            if not torch.allclose(
                ensemble_variance,
                self.epistemic_variance,
                atol=1.0e-5,
                rtol=1.0e-5,
            ):
                raise ValueError(
                    "epistemic_variance must equal ensemble disagreement"
                )


@dataclass(frozen=True)
class JointDiscoveryMetrics:
    """World-model consequences for every enumerated joint action."""

    individual_gain_m2: torch.Tensor
    union_gain_m2: torch.Tensor
    overlap_m2: torch.Tensor
    uncertainty_m2: torch.Tensor
    utility: torch.Tensor
    union_gain_by_world_m2: torch.Tensor
    union_cvar_m2: torch.Tensor

    @property
    def ensemble_disagreement_m2(self) -> torch.Tensor:
        """Action-level std across shared world hypotheses.

        ``uncertainty_m2`` is retained for actor-feature compatibility, but
        the explicit name avoids claiming calibrated epistemic uncertainty.
        """

        return self.uncertainty_m2


@dataclass(frozen=True)
class JointActorCriticOutput:
    """Exact joint categorical logits and centralized state value."""

    policy_logits: torch.Tensor
    value: torch.Tensor
    base_joint_logits: torch.Tensor
    residual_logits: torch.Tensor


def _normalize_patch_fraction(patch: torch.Tensor) -> torch.Tensor:
    if patch.dtype == torch.uint8:
        return patch.to(dtype=torch.float32) / 255.0
    value = patch.to(dtype=torch.float32)
    if not bool(torch.isfinite(value).all()):
        raise ValueError("gain_path_patch must be finite")
    if bool((value < 0.0).any()) or bool((value > 1.0).any()):
        raise ValueError("floating gain_path_patch must lie in [0, 1]")
    return value


def build_sparse_discovery_field(
    discovery_logits: torch.Tensor,
    gain_path_patch: torch.Tensor,
    anchor_grid: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    eligible_channel: int = 3,
    patch_resolution_m: float = 0.5,
    native_resolution_m: float = 0.1,
) -> SparseDiscoveryField:
    """Align local discovery fields on a canonical allocentric grid.

    ``discovery_logits`` may be ``[N,M,H,W]`` or an ensemble
    ``[E,N,M,H,W]``.  Patch pixels are mapped by their global centre to a
    canonical lattice at ``patch_resolution_m``.  This avoids storing a dense
    whole-scene tensor and makes overlap explicit across independently anchored
    crops.  Eligibility remains causal: channel 3 comes from the decision-time
    unknown target pocket, not a branch-after state.
    """

    if discovery_logits.dim() == 4:
        ensemble_logits = discovery_logits.unsqueeze(0)
    elif discovery_logits.dim() == 5:
        ensemble_logits = discovery_logits
    else:
        raise ValueError(
            "discovery_logits must have shape [N,M,H,W] or [E,N,M,H,W]"
        )
    if gain_path_patch.dim() != 5:
        raise ValueError("gain_path_patch must have shape [N,M,C,H,W]")
    n, m, channels, height, width = gain_path_patch.shape
    if tuple(ensemble_logits.shape[1:]) != (n, m, height, width):
        raise ValueError("discovery logits and gain patch shapes do not align")
    if height != width:
        raise ValueError("gain discovery patches must be square")
    if not 0 <= int(eligible_channel) < int(channels):
        raise ValueError("eligible_channel is outside gain_path_patch")
    if tuple(anchor_grid.shape) != (n, m, 2):
        raise ValueError("anchor_grid must have shape [N,M,2]")
    if tuple(valid_mask.shape) != (n, m) or valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be a bool tensor with shape [N,M]")
    if float(patch_resolution_m) <= 0.0 or float(native_resolution_m) <= 0.0:
        raise ValueError("map resolutions must be positive")

    pooling_scale_float = float(patch_resolution_m) / float(native_resolution_m)
    pooling_scale = int(round(pooling_scale_float))
    if pooling_scale <= 0 or abs(pooling_scale_float - pooling_scale) > 1.0e-6:
        raise ValueError("patch resolution must be an integer multiple of native resolution")

    device = ensemble_logits.device
    dtype = ensemble_logits.dtype
    patch = _normalize_patch_fraction(gain_path_patch).to(device=device, dtype=dtype)
    eligible_fraction = patch[:, :, int(eligible_channel)]
    probabilities = torch.sigmoid(ensemble_logits)
    ensemble_probability = probabilities * eligible_fraction.unsqueeze(0)

    anchors = anchor_grid.to(device=device, dtype=torch.long)
    candidate_valid = valid_mask.to(device=device) & (anchors >= 0).all(dim=-1)
    ensemble_probability = ensemble_probability * candidate_valid.unsqueeze(
        0
    ).unsqueeze(-1).unsqueeze(-1)
    probability_mean = ensemble_probability.mean(dim=0)
    probability_variance = ensemble_probability.var(dim=0, unbiased=False)

    # Match the crop construction in consequence_features._gain_patch_origin.
    half_span = (height // 2) * pooling_scale
    bin_half = pooling_scale // 2
    origin_x = anchors[..., 0] - half_span - bin_half
    origin_y = anchors[..., 1] - half_span - bin_half
    offsets_x = (
        torch.arange(width, device=device, dtype=torch.long) * pooling_scale
        + bin_half
    )
    offsets_y = (
        torch.arange(height, device=device, dtype=torch.long) * pooling_scale
        + bin_half
    )
    centre_x = origin_x[..., None, None] + offsets_x.view(1, 1, 1, width)
    centre_y = origin_y[..., None, None] + offsets_y.view(1, 1, height, 1)
    coarse_x = torch.div(centre_x, pooling_scale, rounding_mode="floor").expand(
        n, m, height, width
    )
    coarse_y = torch.div(centre_y, pooling_scale, rounding_mode="floor").expand(
        n, m, height, width
    )

    if bool(candidate_valid.any()):
        spatial_valid = candidate_valid.unsqueeze(-1).unsqueeze(-1).expand_as(coarse_x)
        min_x = coarse_x[spatial_valid].min()
        max_x = coarse_x[spatial_valid].max()
        min_y = coarse_y[spatial_valid].min()
        width_global = int((max_x - min_x + 1).item())
        global_ids = (coarse_y - min_y) * width_global + (coarse_x - min_x)
    else:
        global_ids = torch.zeros_like(coarse_x)
    global_ids = torch.where(
        candidate_valid.unsqueeze(-1).unsqueeze(-1),
        global_ids,
        torch.zeros_like(global_ids),
    )

    field = SparseDiscoveryField(
        mean_probability=probability_mean.reshape(n, m, height * width),
        epistemic_variance=probability_variance.reshape(n, m, height * width),
        global_cell_ids=global_ids.reshape(n, m, height * width).to(torch.long),
        valid_mask=candidate_valid,
        cell_area_m2=float(patch_resolution_m) ** 2,
        ensemble_probability=ensemble_probability.reshape(
            ensemble_probability.shape[0], n, m, height * width
        ),
    )
    field.validate()
    return field


def enumerate_feasible_assignments(
    valid_mask: torch.Tensor,
    *,
    allow_noop: bool = True,
    require_at_least_one_action: bool = True,
) -> torch.Tensor:
    """Enumerate collision-free joint assignments in deterministic order.

    Each row in the returned ``[A,N]`` tensor is one exact categorical action.
    A non-negative column may occur at most once; ``-1`` is an explicit NOOP
    and may occur for multiple robots.  This is intended for the current small
    two-robot shortlist.  Larger teams should replace enumeration with the same
    column-occupancy mask in an autoregressive policy.
    """

    if valid_mask.dim() != 2 or valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be a bool tensor with shape [N,M]")
    num_robots, _ = valid_mask.shape
    rows = valid_mask.detach().cpu()
    assignments: list[list[int]] = []

    def visit(robot_index: int, used: set[int], current: list[int]) -> None:
        if robot_index == num_robots:
            if not require_at_least_one_action or any(value >= 0 for value in current):
                assignments.append(list(current))
            return
        choices = torch.nonzero(rows[robot_index], as_tuple=False).flatten().tolist()
        if allow_noop:
            choices = [-1] + choices
        for frontier_index in choices:
            if frontier_index >= 0 and frontier_index in used:
                continue
            current.append(int(frontier_index))
            if frontier_index >= 0:
                used.add(int(frontier_index))
            visit(robot_index + 1, used, current)
            if frontier_index >= 0:
                used.remove(int(frontier_index))
            current.pop()

    visit(0, set(), [])
    if not assignments:
        # A completely masked state still has a well-defined safe joint NOOP.
        assignments = [[-1 for _ in range(num_robots)]]
    return torch.tensor(assignments, device=valid_mask.device, dtype=torch.long)


def _validate_assignments(assignments: torch.Tensor, valid_mask: torch.Tensor) -> None:
    if assignments.dim() != 2:
        raise ValueError("assignments must have shape [A,N]")
    if assignments.dtype != torch.long:
        raise ValueError("assignments must use torch.long")
    num_robots, num_frontiers = valid_mask.shape
    if assignments.shape[1] != num_robots:
        raise ValueError("assignment robot dimension does not match valid_mask")
    if bool((assignments < -1).any()) or bool((assignments >= num_frontiers).any()):
        raise ValueError("assignment contains an out-of-range frontier index")
    for action in assignments.detach().cpu().tolist():
        selected = [int(value) for value in action if int(value) >= 0]
        if len(selected) != len(set(selected)):
            raise ValueError("joint assignment selects the same frontier more than once")
    robot_ids = torch.arange(num_robots, device=assignments.device).view(1, -1)
    active = assignments >= 0
    selected_valid = valid_mask.to(assignments.device)[
        robot_ids.expand_as(assignments), assignments.clamp_min(0)
    ]
    if bool((active & ~selected_valid).any()):
        raise ValueError("joint assignment selects an invalid robot-frontier pair")


def joint_discovery_utility(
    field: SparseDiscoveryField,
    assignments: torch.Tensor,
    *,
    overlap_weight: float = 1.0,
    uncertainty_weight: float = 0.0,
    cvar_alpha: float = 0.2,
) -> JointDiscoveryMetrics:
    """Compute joint gain under shared ensemble/world hypotheses.

    Union is computed independently inside every ensemble member and only
    then aggregated.  This preserves candidate correlation induced by the
    shared hidden map.  Applying ``1-prod(1-mean_probability)`` directly would
    impose an unjustified marginal-independence approximation.
    """

    field.validate()
    assignments = assignments.to(
        device=field.mean_probability.device,
        dtype=torch.long,
    )
    _validate_assignments(assignments, field.valid_mask)
    if float(overlap_weight) < 0.0 or float(uncertainty_weight) < 0.0:
        raise ValueError("utility weights must be non-negative")
    if not 0.0 < float(cvar_alpha) <= 1.0:
        raise ValueError("cvar_alpha must lie in (0, 1]")

    action_count, num_robots = assignments.shape
    cell_count = field.mean_probability.shape[-1]
    robot_ids = torch.arange(num_robots, device=assignments.device).view(1, -1)
    frontier_ids = assignments.clamp_min(0)
    if field.ensemble_probability is None:
        # Backward-compatible deterministic field: one shared world member.
        ensemble_probability = field.mean_probability.unsqueeze(0)
    else:
        ensemble_probability = field.ensemble_probability
    world_count = int(ensemble_probability.shape[0])
    selected_probability = ensemble_probability[
        :, robot_ids.expand(action_count, -1), frontier_ids
    ]
    selected_cell_ids = field.global_cell_ids[
        robot_ids.expand(action_count, -1), frontier_ids
    ]
    active = (assignments >= 0).unsqueeze(0).unsqueeze(-1)
    selected_probability = selected_probability * active

    area = float(field.cell_area_m2)
    individual_by_world_robot = selected_probability.sum(dim=-1) * area
    individual_by_world = individual_by_world_robot.sum(dim=-1)
    individual_gain = individual_by_world.mean(dim=0)

    global_cell_count = max(1, int(field.global_cell_ids.max().item()) + 1)
    world_action_offsets = (
        torch.arange(
            world_count * action_count,
            device=assignments.device,
            dtype=torch.long,
        )
        .view(world_count, action_count, 1, 1)
        .mul(global_cell_count)
    )
    scatter_ids = selected_cell_ids.unsqueeze(0) + world_action_offsets
    eps = torch.finfo(selected_probability.dtype).eps
    log_survival = torch.log1p(-selected_probability.clamp(max=1.0 - eps))
    accumulated = torch.zeros(
        world_count * action_count * global_cell_count,
        device=selected_probability.device,
        dtype=selected_probability.dtype,
    )
    accumulated.scatter_add_(0, scatter_ids.reshape(-1), log_survival.reshape(-1))
    union_probability = 1.0 - torch.exp(
        accumulated.reshape(world_count, action_count, global_cell_count)
    )
    union_gain_by_world = union_probability.sum(dim=-1) * area
    union_gain = union_gain_by_world.mean(dim=0)
    overlap_by_world = (individual_by_world - union_gain_by_world).clamp_min(0.0)
    overlap = overlap_by_world.mean(dim=0)
    # This is ensemble disagreement, not claimed calibrated uncertainty.
    uncertainty = union_gain_by_world.std(dim=0, unbiased=False)
    cvar_count = max(1, int(math.ceil(float(cvar_alpha) * world_count)))
    union_cvar = torch.topk(
        union_gain_by_world,
        k=cvar_count,
        dim=0,
        largest=False,
    ).values.mean(dim=0)
    utility = (
        individual_gain
        - float(overlap_weight) * overlap
        - float(uncertainty_weight) * uncertainty
    )
    return JointDiscoveryMetrics(
        individual_gain_m2=individual_gain,
        union_gain_m2=union_gain,
        overlap_m2=overlap,
        uncertainty_m2=uncertainty,
        utility=utility,
        union_gain_by_world_m2=union_gain_by_world,
        union_cvar_m2=union_cvar,
    )


def joint_discovery_features(metrics: JointDiscoveryMetrics) -> torch.Tensor:
    """Return the four auditable world-model channels consumed by the actor."""

    return torch.stack(
        (
            metrics.individual_gain_m2,
            metrics.union_gain_m2,
            metrics.overlap_m2,
            metrics.uncertainty_m2,
        ),
        dim=-1,
    )


class JointResidualActorCritic(nn.Module):
    """Structured exact-matching actor with a centralized state critic.

    The actor receives existing pair embeddings, pair scores and explicit joint
    world-model features.  Its last layer is zero initialized, so before RL
    training the policy logits are exactly the sum of selected pair scores.
    PPO then learns only a joint residual from real closed-loop rewards; it is
    never supervised to reproduce a teacher scalarization.
    """

    def __init__(
        self,
        *,
        d_pair: int,
        num_robots: int,
        joint_feature_dim: int = 4,
        global_feature_dim: int = 0,
        d_hidden: int = 128,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if d_pair <= 0 or num_robots <= 0 or joint_feature_dim < 0:
            raise ValueError("actor-critic dimensions are invalid")
        if global_feature_dim < 0 or d_hidden <= 0 or residual_scale < 0.0:
            raise ValueError("actor-critic dimensions or residual scale are invalid")
        self.d_pair = int(d_pair)
        self.num_robots = int(num_robots)
        self.joint_feature_dim = int(joint_feature_dim)
        self.global_feature_dim = int(global_feature_dim)
        self.residual_scale = float(residual_scale)
        actor_input_dim = self.num_robots * self.d_pair + self.joint_feature_dim
        self.actor_residual = nn.Sequential(
            nn.Linear(actor_input_dim, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, 1),
        )
        final = self.actor_residual[-1]
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        critic_input_dim = 2 * self.d_pair + self.global_feature_dim
        self.critic = nn.Sequential(
            nn.Linear(critic_input_dim, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, 1),
        )

    def forward(
        self,
        pair_embeddings: torch.Tensor,
        base_pair_scores: torch.Tensor,
        valid_mask: torch.Tensor,
        assignments: torch.Tensor,
        *,
        joint_features: Optional[torch.Tensor] = None,
        global_features: Optional[torch.Tensor] = None,
    ) -> JointActorCriticOutput:
        if pair_embeddings.dim() != 3:
            raise ValueError("pair_embeddings must have shape [N,M,D]")
        n, m, d_pair = pair_embeddings.shape
        if n != self.num_robots or d_pair != self.d_pair:
            raise ValueError("pair embedding shape does not match actor config")
        if tuple(base_pair_scores.shape) != (n, m):
            raise ValueError("base_pair_scores must have shape [N,M]")
        if tuple(valid_mask.shape) != (n, m) or valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be bool [N,M]")
        assignments = assignments.to(device=pair_embeddings.device, dtype=torch.long)
        _validate_assignments(assignments, valid_mask)
        action_count = assignments.shape[0]

        robot_ids = torch.arange(n, device=pair_embeddings.device).view(1, n)
        frontier_ids = assignments.clamp_min(0)
        active = assignments >= 0
        selected_embeddings = pair_embeddings[
            robot_ids.expand(action_count, -1), frontier_ids
        ] * active.unsqueeze(-1)
        selected_scores = base_pair_scores[
            robot_ids.expand(action_count, -1), frontier_ids
        ] * active
        base_joint_logits = selected_scores.sum(dim=-1)

        if self.joint_feature_dim:
            if joint_features is None or tuple(joint_features.shape) != (
                action_count,
                self.joint_feature_dim,
            ):
                raise ValueError(
                    "joint_features must have shape [A,joint_feature_dim]"
                )
            normalized_joint_features = joint_features.to(
                device=pair_embeddings.device,
                dtype=pair_embeddings.dtype,
            )
            actor_input = torch.cat(
                (selected_embeddings.reshape(action_count, -1), normalized_joint_features),
                dim=-1,
            )
        else:
            actor_input = selected_embeddings.reshape(action_count, -1)
        raw_residual = self.actor_residual(actor_input).squeeze(-1)
        residual_logits = self.residual_scale * torch.tanh(raw_residual)
        policy_logits = base_joint_logits + residual_logits

        mask = valid_mask.unsqueeze(-1)
        if bool(valid_mask.any()):
            masked = pair_embeddings.masked_fill(~mask, 0.0)
            pooled_mean = masked.sum(dim=(0, 1)) / valid_mask.sum().clamp_min(1)
            pooled_max = pair_embeddings.masked_fill(~mask, -torch.inf).amax(dim=(0, 1))
        else:
            pooled_mean = torch.zeros(
                self.d_pair, device=pair_embeddings.device, dtype=pair_embeddings.dtype
            )
            pooled_max = torch.zeros_like(pooled_mean)
        critic_parts = [pooled_mean, pooled_max]
        if self.global_feature_dim:
            if global_features is None or tuple(global_features.shape) != (
                self.global_feature_dim,
            ):
                raise ValueError(
                    "global_features must have shape [global_feature_dim]"
                )
            critic_parts.append(
                global_features.to(
                    device=pair_embeddings.device,
                    dtype=pair_embeddings.dtype,
                )
            )
        value = self.critic(torch.cat(critic_parts, dim=-1)).squeeze(-1)
        return JointActorCriticOutput(
            policy_logits=policy_logits,
            value=value,
            base_joint_logits=base_joint_logits,
            residual_logits=residual_logits,
        )
