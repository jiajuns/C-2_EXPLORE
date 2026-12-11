"""Centralized collaborative scorer — v2.2 Phase 1 architecture.

Pipeline:
    GraphFloorEncoder → robot/frontier/visited embeddings
    RobotContextEncoder → temporal context
    SpatiotemporalFusionNeck → pair fusion
    PathEvidenceEncoder + PathRefinementBlock → refined fusion
    ScoreRepresentationTrunk → score_mid [N, M, d_s]
    ScoreHead → score [N, M]
    6 Auxiliary Heads → one-step predictions (truth-supervised)
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from .encoder import GraphFloorEncoder
from .ablations import (
    CurrentRobotContextEncoder,
    HomogeneousGraphFloorEncoder,
    apply_scorer_ablation_config,
    memoryless_aux_pair_feature_view,
    memoryless_frontier_anchor_view,
    memoryless_gain_patch_view,
    memoryless_graph_view,
    memoryless_history_view,
    resolve_scorer_ablation,
)
from .fusion import SpatiotemporalFusionNeck
from .aux_features import (
    AUX_RESOURCE_SLICE,
    AUX_PAIR_FEATURE_DIM,
    AUX_PAIR_FEATURE_DIM_WITH_PATH,
    CAMERA_SEEN_PAIR_FEATURE_DIM,
    camera_seen_pair_features,
    GAIN_TEAM_CONTEXT_DIM,
    WORLD_TEAM_CONTEXT_DIM,
    analytic_comm_risk_from_graph,
    build_aux_pair_features,
    gain_team_context_features,
    switch_semantic_features,
    world_team_context_features,
)
from .heads import (
    AfterArrivalBetterBucketKHead,
    BetterFrontierAfterArrivalMarginKHead,
    BetterFrontierAfterArrivalMarginKHurdleHead,
    BetterFrontierBeforeArrivalMarginKHead,
    CommResidualHead,
    CommRiskHead,
    ComputeDelayHead,
    DeltaFrontierOpportunityHead,
    EnergyUsedHead,
    HasExplorationEventHead,
    HurdleGainHead,
    PhysicalSwitchOutcomeHead,
    RemainingDistanceHead,
    RemainingDistancePositiveHead,
    PrivateScoreHead,
    ScoreHead,
    ScoreRepresentationTrunk,
    SwitchAdvantageHead,
    SwitchRegretHead,
    TargetFrontierValidT1Head,
    TravelCostResidualHead,
)
from .path_refinement import PathEvidenceEncoder, PathRefinementBlock
from .rc_encoder import RobotContextEncoder
from graph_scorer.switch_public_identity import (
    EXPLICIT_KEEP_MATCH_CONTRACT,
    EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT,
    PublicKeepIdentity,
    explicit_public_keep_enabled,
    resolve_keep_match_contract,
    resolve_public_keep_input_contract,
    validate_public_keep_identity,
)
from .discovery_fusion import DiscoveryFieldScoreFusion
from .consequence_score_fusion import ConsequenceScoreFusion
from .consequence_conditioned_score_head import (
    ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
    CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
    INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
    INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
    MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
    ConsequenceConditionedScoreHead,
    NeutralBaseResidualAdapter,
    consequence_conditioned_score_head_kwargs,
)
from .outcome_decomposed_score import OutcomeDecomposedScore
from .role_local_semantic_calibrator import (
    ROLE_CHANNELS,
    SEMANTIC_CLASS_COUNT,
    RoleLocalSemanticRankHead,
    extract_role_local_semantic_features,
)
from .spatial_completion import (
    GeometryCompletionUNet,
    PairConditionedWorldCrossAttention,
    SpatialCompletionFusion,
    WORLD_ATTENTION_OUTCOME_NAMES,
)
from ..travel_cost import TRAVEL_COST_ASTAR_HISTORY_KEY
from ..spatial_d4 import apply_spatial_d4
from ..consequence_features import (
    gain_patch_physical_upper_bound,
    resolve_gain_patch_eligible_channel,
)


# Canonical config name -> instantiated module attributes and emitted keys.
# Legacy modules remain always instantiated for state-dict compatibility. New
# opt-in modules may be constructed only when active so old strict checkpoint
# loaders retain their exact historical parameter schema.
AUX_HEAD_SPECS = {
    "event": {
        "modules": ("aux_exploration_head",),
        "outputs": ("has_exploration_event",),
    },
    "opportunity": {
        "modules": ("aux_delta_opportunity_head", "aux_delta_opportunity_hurdle_head"),
        "outputs": (
            "delta_frontier_opportunity",
            "delta_frontier_opportunity_raw",
            "delta_frontier_opportunity_has_gain_logits",
            "delta_frontier_opportunity_positive",
        ),
    },
    "valid": {
        "modules": ("aux_target_valid_head",),
        "outputs": ("target_frontier_valid_t1",),
    },
    "energy": {
        "modules": ("aux_energy_head",),
        "outputs": ("energy_used_wh",),
    },
    "compute": {
        "modules": ("aux_compute_head",),
        "outputs": ("compute_delay_ms",),
    },
    "comm": {
        "modules": ("aux_comm_risk_head",),
        "outputs": ("comm_risk",),
    },
    "comm_residual": {
        "modules": ("aux_comm_residual_head",),
        "outputs": (
            "comm_risk",
            "comm_risk_rule",
            "comm_risk_base",
            "comm_risk_residual",
        ),
        "default_active": False,
    },
    "travel_cost_residual": {
        "modules": ("aux_travel_cost_residual_head",),
        "outputs": (
            "future_executed_path_length",
            "travel_cost_astar_m",
            "travel_cost_residual_m",
        ),
        "default_active": False,
    },
    "before_arrival_margin": {
        "modules": ("aux_better_frontier_before_arrival_margin_k_head",),
        "outputs": ("better_frontier_before_arrival_margin_k",),
    },
    "after_arrival": {
        "modules": (
            "aux_better_frontier_after_arrival_margin_k_hurdle_head",
            "aux_after_arrival_better_bucket_k_head",
        ),
        "outputs": (
            "better_frontier_after_arrival_margin_k",
            "after_arrival_better_found_k_logits",
            "better_frontier_after_arrival_margin_positive",
            "after_arrival_better_bucket_k_logits",
        ),
    },
    "switch": {
        "modules": ("aux_switch_regret_head",),
        "outputs": ("switch_regret",),
    },
    "switch_advantage": {
        "modules": ("aux_switch_advantage_head",),
        "outputs": ("switch_advantage",),
        "default_active": False,
    },
    "physical_switch": {
        "modules": ("aux_physical_switch_head",),
        "outputs": (
            "physical_switch_deltas",
            "physical_switch_risk",
            "physical_switch_risk_logits",
            "physical_switch_available_mask",
            "physical_switch_required_mask",
            "physical_switch_local_gain_delta_m2",
            "physical_switch_travel_cost_delta_m",
            "physical_switch_comm_risk_delta",
            "physical_switch_progress_rate_delta",
            "physical_switch_remaining_distance_delta_m",
        ),
        "default_active": False,
    },
    "path_length": {
        "modules": ("aux_path_length_head",),
        "outputs": ("future_executed_path_length",),
    },
    "remaining": {
        "modules": ("aux_remaining_distance_head", "aux_remaining_distance_positive_head"),
        "outputs": ("remaining_distance", "remaining_distance_if_not_cleared"),
    },
}


# New auxiliary heads are opt-in.  The historical no-active_aux_heads config
# still constructs and emits exactly the legacy head set and preserves its
# forward call order.
DEFAULT_ACTIVE_AUX_HEADS = tuple(
    name for name, spec in AUX_HEAD_SPECS.items() if spec.get("default_active", True)
)


def _history_pair_geometry(
    history_data: Optional[Dict[str, Any]],
    key: str,
    score_mid: torch.Tensor,
    expected_dim: int,
    *,
    allow_frontier_only: bool,
) -> torch.Tensor:
    if not isinstance(history_data, dict) or history_data.get(key) is None:
        raise ValueError(f"geometry-conditioned consequence head requires history_data.{key}")
    value = torch.as_tensor(
        history_data[key],
        device=score_mid.device,
        dtype=score_mid.dtype,
    )
    if allow_frontier_only and value.dim() == 2:
        expected_frontier = (score_mid.size(1), int(expected_dim))
        if tuple(value.shape) != expected_frontier:
            raise ValueError(
                f"history_data.{key} must have frontier shape {expected_frontier}, "
                f"got {tuple(value.shape)}"
            )
        value = value.unsqueeze(0).expand(score_mid.size(0), -1, -1)
    expected_pair = (*score_mid.shape[:2], int(expected_dim))
    if tuple(value.shape) != tuple(expected_pair):
        raise ValueError(
            f"history_data.{key} must have pair shape {expected_pair}, "
            f"got {tuple(value.shape)}"
        )
    return value


def _resolve_spatial_completion_gates(
    configured: Dict[str, float],
    history_data: Optional[Any],
) -> Dict[str, float]:
    """Validate runtime gate overrides before any hard-bypass decision."""

    gates = dict(configured)
    runtime_gates = None
    if isinstance(history_data, dict):
        runtime_gates = history_data.get("spatial_completion_gates")
    if runtime_gates is not None:
        if not isinstance(runtime_gates, dict):
            raise ValueError("history_data.spatial_completion_gates must be a dict")
        unknown_gates = sorted(set(runtime_gates) - set(gates))
        if unknown_gates:
            raise ValueError(f"unknown spatial completion gates: {unknown_gates}")
        gates.update(runtime_gates)
    validated = {}
    for name, value in gates.items():
        try:
            gate = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be finite and in [0,1]") from exc
        if not math.isfinite(gate) or gate < 0.0 or gate > 1.0:
            raise ValueError(f"{name} must be finite and in [0,1]")
        validated[name] = gate
    return validated


class CollaborativeScorer(nn.Module):
    """Outputs pairwise robot-frontier scores and auxiliary predictions."""

    def __init__(self, config=None):
        super().__init__()
        config = apply_scorer_ablation_config(
            config if isinstance(config, dict) else {}
        )
        self.ablation = resolve_scorer_ablation(config)
        self._construction_config = (
            copy.deepcopy(config) if isinstance(config, dict) else {}
        )
        # A shadow is installed only by ``load_legacy_base_state_dict`` for
        # strict g_map=0 evaluation.  Keep it outside ``nn.Module``
        # registration so augmented checkpoints never acquire duplicate base
        # keys; _apply()/train() below still keep it device/mode aligned.
        object.__setattr__(self, "_legacy_base_shadow", None)
        model_cfg = (config or {}).get("model", {}) if isinstance(config, dict) else {}

        d_fusion = int(model_cfg.get("d_fusion", 128))
        d_temporal = int(
            model_cfg.get("d_temporal", model_cfg.get("d_rc_context", 128))
        )
        self.path_refinement_enabled = bool(model_cfg.get("path_refinement_enabled", True))
        self.aux_pair_features_enabled = bool(model_cfg.get("aux_pair_features_enabled", True))
        self.path_aux_features_enabled = bool(model_cfg.get("path_aux_features_enabled", True))
        # Opt-in camera-coverage aux block (validated v45/v45b).  Default OFF:
        # legacy configs and checkpoints stay bit-exact.  Enabling it requires
        # d_aux_pair_features to grow by CAMERA_SEEN_PAIR_FEATURE_DIM.
        self.camera_seen_features_enabled = bool(
            model_cfg.get("camera_seen_features_enabled", False)
        )
        # Opt-in physical contract for candidates whose belief A* crop has no
        # valid anchor.  Legacy patch checkpoints keep their historical
        # zero-capacity behavior unless this flag is explicitly enabled.
        self.opportunity_physical_upper_bound_enabled = bool(
            model_cfg.get("opportunity_physical_upper_bound_enabled", False)
        )
        self.active_aux_heads_configured = "active_aux_heads" in model_cfg
        self.switch_advantage_residual_to_score_diff = bool(
            model_cfg.get("switch_advantage_residual_to_score_diff", False)
        )
        loss_cfg = (config or {}).get("loss", {}) if isinstance(config, dict) else {}
        self.comm_rule_logit_scale = float(
            loss_cfg.get("comm_rule_logit_scale", 1.0)
        )
        self.comm_rule_logit_bias = float(
            loss_cfg.get("comm_rule_logit_bias", 0.0)
        )
        self.comm_residual_zero_init = bool(
            loss_cfg.get("comm_residual_zero_init", False)
        )
        self.switch_advantage_scale = float(
            loss_cfg.get("switch_advantage_scale", 1.0) or 1.0
        )
        if self.switch_advantage_scale <= 0.0:
            raise ValueError("loss.switch_advantage_scale must be positive")
        self.physical_switch_travel_input_scale_m = max(
            float(model_cfg.get("physical_switch_travel_input_scale_m", 5.0)),
            1.0e-6,
        )
        self.physical_switch_match_tolerance_m = float(
            model_cfg.get("physical_switch_match_tolerance_m", 1.5)
        )
        if not math.isfinite(self.physical_switch_match_tolerance_m) or (
            self.physical_switch_match_tolerance_m < 0.0
        ):
            raise ValueError(
                "model.physical_switch_match_tolerance_m must be finite and non-negative"
            )
        self.physical_switch_expert_sidecar_input = bool(
            model_cfg.get("physical_switch_expert_sidecar_input", False)
        )
        # Physical-only identity contract.  The shared aux pair feature path
        # remains legacy unless callers explicitly opt in; this prevents a
        # Switching repair from perturbing Coverage/Travel/Comm tensors.
        self.physical_switch_keep_match_contract = resolve_keep_match_contract(
            config
        )
        self.physical_switch_public_keep_input_contract = (
            resolve_public_keep_input_contract(config)
        )
        self.physical_switch_explicit_public_keep_identity = bool(
            explicit_public_keep_enabled(config)
        )
        explicit_match = (
            self.physical_switch_keep_match_contract
            == EXPLICIT_KEEP_MATCH_CONTRACT
        )
        explicit_input = (
            self.physical_switch_public_keep_input_contract
            == EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT
        )
        if explicit_match != explicit_input:
            raise ValueError(
                "Physical Switch explicit identity requires both "
                "physical_switch_keep_match_contract=nearest_then_action_v2 "
                "and physical_switch_public_keep_input_contract="
                "decision_layer_explicit_v1"
            )
        requested_aux_heads = model_cfg.get("active_aux_heads")
        if requested_aux_heads is None and not self.active_aux_heads_configured:
            self.active_aux_heads = DEFAULT_ACTIVE_AUX_HEADS
        else:
            if not isinstance(requested_aux_heads, (list, tuple)):
                raise ValueError("model.active_aux_heads must be a list of canonical aux head names")
            unknown = sorted(set(str(name) for name in requested_aux_heads) - set(AUX_HEAD_SPECS))
            if unknown:
                raise ValueError(f"unknown model.active_aux_heads: {unknown}")
            requested = set(str(name) for name in requested_aux_heads)
            if {"comm", "comm_residual"}.issubset(requested):
                raise ValueError("comm and comm_residual are mutually exclusive auxiliary heads")
            if {"path_length", "travel_cost_residual"}.issubset(requested):
                raise ValueError(
                    "path_length and travel_cost_residual are mutually exclusive auxiliary heads"
                )
            self.active_aux_heads = tuple(name for name in AUX_HEAD_SPECS if name in requested)

        # Core encoder pipeline
        self.encoder = (
            HomogeneousGraphFloorEncoder(config)
            if self.ablation.use_homogeneous_graph
            else GraphFloorEncoder(config)
        )
        if self.ablation.disable_memory:
            self.rc_encoder = None
            self.current_robot_context_encoder = CurrentRobotContextEncoder(
                self.encoder.d_robot,
                d_temporal,
            )
        else:
            self.rc_encoder = RobotContextEncoder(config)
            self.current_robot_context_encoder = None
        self.fusion_neck = SpatiotemporalFusionNeck(config)
        if self.path_refinement_enabled:
            self.path_evidence_encoder = PathEvidenceEncoder(
                config, d_model=d_fusion
            )
            self.path_refinement = PathRefinementBlock(
                d_pair=d_fusion,
                d_path=self.path_evidence_encoder.d_model,
            )
        else:
            self.path_evidence_encoder = None
            self.path_refinement = None

        aux_pair_default_dim = AUX_PAIR_FEATURE_DIM_WITH_PATH if self.path_aux_features_enabled else AUX_PAIR_FEATURE_DIM
        self.aux_pair_feature_dim = int(model_cfg.get("d_aux_pair_features", aux_pair_default_dim))
        self.aux_pair_feature_dim_mismatch_mode = str(
            model_cfg.get("aux_pair_feature_dim_mismatch_mode", "fit_legacy")
            or "fit_legacy"
        ).strip().lower()
        if self.aux_pair_feature_dim_mismatch_mode not in {
            "fit_legacy",
            "error",
        }:
            raise ValueError(
                "model.aux_pair_feature_dim_mismatch_mode must be "
                "fit_legacy or error"
            )
        self.aux_pair_proj = nn.Sequential(
            nn.Linear(self.aux_pair_feature_dim, d_fusion),
            nn.LayerNorm(d_fusion),
            nn.ReLU(),
            nn.Linear(d_fusion, d_fusion),
        )
        self.aux_pair_norm = nn.LayerNorm(d_fusion)
        # Opt-in zero-init camera side projection into the score path only.
        # The aux pair layout and every frozen head input contract keep their
        # legacy width; with the flag off (default) the model is bit-exact.
        self.camera_score_projection_enabled = bool(
            model_cfg.get("camera_score_projection_enabled", False)
        )
        self.camera_score_proj = None
        if self.camera_score_projection_enabled:
            self.camera_score_proj = nn.Linear(
                CAMERA_SEEN_PAIR_FEATURE_DIM, d_fusion
            )
            nn.init.zeros_(self.camera_score_proj.weight)
            nn.init.zeros_(self.camera_score_proj.bias)

        # Optional: inject the encoder's per-robot embedding into every
        # (robot, frontier) pair representation. Without this the robot's own
        # graph embedding (battery/comm/position context) never reaches the
        # score trunk directly (audit P0-3). Default off = bit-exact legacy.
        self.use_robot_emb_in_pair = bool(model_cfg.get("use_robot_emb_in_pair", False))
        if self.use_robot_emb_in_pair:
            d_robot_emb = int(model_cfg.get("d_robot", self.encoder.d_robot))
            self.robot_pair_proj = nn.Sequential(
                nn.Linear(d_robot_emb, d_fusion),
                nn.LayerNorm(d_fusion),
                nn.ReLU(),
                nn.Linear(d_fusion, d_fusion),
            )
            self.robot_pair_norm = nn.LayerNorm(d_fusion)
        else:
            self.robot_pair_proj = None
            self.robot_pair_norm = None

        # Optional: consume the graph builder's global_attr (coverage stage /
        # scene-level stats, [global_attr_dim]). The builder attaches it to
        # every sample's graph_data but no forward path ever read it, so the
        # model predicted stage-dependent labels (whole-map coverage gain)
        # blind to the stage. Default off = bit-exact legacy; when enabled it
        # works on EXISTING datasets (the attr is already stored, no
        # re-collection needed).
        self.use_global_attr = bool(model_cfg.get("use_global_attr", False))
        if self.use_global_attr:
            self.global_attr_dim = int(model_cfg.get("global_attr_dim", 6))
            # Injected into the pair fusion (like robot_pair_proj) so the
            # stage signal reaches the score trunk regardless of other flags.
            self.global_attr_proj = nn.Sequential(
                nn.Linear(self.global_attr_dim, d_fusion),
                nn.LayerNorm(d_fusion),
                nn.ReLU(),
                nn.Linear(d_fusion, d_fusion),
            )
            self.global_attr_norm = nn.LayerNorm(d_fusion)
        else:
            self.global_attr_dim = 0
            self.global_attr_proj = None
            self.global_attr_norm = None

        # Score representation trunk
        d_score_mid = int(model_cfg.get("d_score_mid", d_fusion))
        d_trunk_hidden = int(model_cfg.get("d_trunk_hidden", d_fusion * 2))
        dropout = float(model_cfg.get("dropout", 0.1))
        self.score_trunk = ScoreRepresentationTrunk(
            d_in=d_fusion, d_hidden=d_trunk_hidden, d_out=d_score_mid, dropout=dropout,
        )

        # Score head (reads from score_mid)
        score_config = dict(config) if isinstance(config, dict) else {}
        score_model_cfg = dict(score_config.get("model", {}))
        score_model_cfg.setdefault("d_score_mid", d_score_mid)
        score_config["model"] = score_model_cfg
        self.score_head = ScoreHead(score_config, input_key="d_score_mid")

        # Optional: looped pair-grid refiner (team-size-agnostic interaction
        # between robot-frontier pairs).  Default off: no parameters, no state
        # dict keys, bit-identical legacy forward.  Its output projection is
        # zero-initialised, so enabling it on a champion checkpoint starts as
        # an exact identity on score_mid.
        self.pair_grid_refiner_enabled = bool(model_cfg.get("pair_grid_refiner_enabled", False))
        if self.pair_grid_refiner_enabled:
            from graph_scorer.model.pair_grid_refiner import PairGridRefiner
            pg_cfg = dict(model_cfg.get("pair_grid_refiner", {}) or {})
            self.pair_grid_refiner = PairGridRefiner(d_score_mid, **pg_cfg)
        else:
            self.pair_grid_refiner = None
        self.pair_grid_loops_override = None
        # Optional: decision layer that reads the four consequence-head predictions as
        # pair evidence (PairGridDecisionHead).  Default off; zero-initialised readout.
        self.head_decision_layer_enabled = bool(model_cfg.get("head_decision_layer_enabled", False))
        if self.head_decision_layer_enabled:
            from graph_scorer.model.pair_grid_refiner import PairGridDecisionHead
            hd_cfg = dict(model_cfg.get("head_decision_layer", {}) or {})
            self.head_decision_layer = PairGridDecisionHead(d_score_mid, **hd_cfg)
        else:
            self.head_decision_layer = None
        self.outcome_decomposed_score_enabled = bool(
            model_cfg.get("outcome_decomposed_score_enabled", False)
        )
        self.outcome_decomposed_score = (
            OutcomeDecomposedScore(
                scales=model_cfg.get("outcome_decomposed_score_scales"),
                max_weights=model_cfg.get(
                    "outcome_decomposed_score_max_weights"
                ),
                detach_outcomes=bool(
                    model_cfg.get(
                        "outcome_decomposed_score_detach_outcomes", True
                    )
                ),
                initial_gate_fraction=float(
                    model_cfg.get(
                        "outcome_decomposed_score_initial_gate_fraction", 0.5
                    )
                ),
            )
            if self.outcome_decomposed_score_enabled
            else None
        )
        self.consequence_score_fusion_enabled = bool(
            model_cfg.get("consequence_score_fusion_enabled", False)
        )
        self.consequence_conditioned_score_head_enabled = bool(
            model_cfg.get(
                "consequence_conditioned_score_head_enabled", False
            )
        )
        self.consequence_neutral_base_adapter_enabled = bool(
            model_cfg.get("consequence_neutral_base_adapter_enabled", False)
        )
        if (
            self.consequence_neutral_base_adapter_enabled
            and not self.consequence_conditioned_score_head_enabled
        ):
            raise ValueError(
                "consequence neutral-base adapter requires the conditioned ScoreHead"
            )
        self.consequence_neutral_base_adapter = (
            NeutralBaseResidualAdapter(d_score_mid)
            if self.consequence_neutral_base_adapter_enabled
            else None
        )
        if (
            self.consequence_conditioned_score_head_enabled
            and str(
                model_cfg.get(
                    "consequence_conditioned_score_head_architecture",
                    "monotonic_context_v1",
                )
            )
            not in {
                "monotonic_context_v1",
                "direct_monotonic_context_v2",
                "row_monotonic_context_v3",
                "isolated_row_monotonic_v4",
                "hybrid_row_monotonic_v5",
                "staged_hybrid_monotonic_v6",
                "reliability_sparse_monotonic_v7",
                "deconfounded_targeted_reliability_v10",
                "deconfounded_global_calibration_v11",
                "deconfounded_stable_leverage_calibration_v12",
                "deconfounded_stable_leverage_mlp_v13",
                ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
                INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
                CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
            }
        ):
            raise ValueError(
                "unsupported consequence-conditioned ScoreHead architecture"
            )
        if sum(
            int(value)
            for value in (
                self.outcome_decomposed_score_enabled,
                self.consequence_score_fusion_enabled,
                self.consequence_conditioned_score_head_enabled,
            )
        ) > 1:
            raise ValueError(
                "model-integrated score architectures are mutually exclusive"
            )
        self.consequence_score_fusion = (
            ConsequenceScoreFusion(
                scales=model_cfg.get("consequence_score_fusion_scales"),
                max_weights=model_cfg.get(
                    "consequence_score_fusion_max_weights"
                ),
                detach_consequences=bool(
                    model_cfg.get(
                        "consequence_score_fusion_detach_consequences", True
                    )
                ),
                initial_gate_fraction=float(
                    model_cfg.get(
                        "consequence_score_fusion_initial_gate_fraction", 0.5
                    )
                ),
            )
            if self.consequence_score_fusion_enabled
            else None
        )
        self.consequence_conditioned_score_head = (
            ConsequenceConditionedScoreHead(
                **consequence_conditioned_score_head_kwargs(
                    model_cfg,
                    context_dim=d_score_mid,
                )
            )
            if self.consequence_conditioned_score_head_enabled
            else None
        )
        if self.outcome_decomposed_score_enabled:
            missing_outcomes = []
            if "opportunity" not in self.active_aux_heads:
                missing_outcomes.append("opportunity")
            if not set(self.active_aux_heads).intersection(
                {"travel_cost_residual", "path_length"}
            ):
                missing_outcomes.append("travel")
            if not set(self.active_aux_heads).intersection(
                {"comm_residual", "comm"}
            ):
                missing_outcomes.append("comm")
            if missing_outcomes:
                raise ValueError(
                    "outcome-decomposed score requires active physical heads: "
                    + ", ".join(missing_outcomes)
                )
            incompatible = sorted(
                set(self.active_aux_heads).intersection(
                    {"switch_advantage", "physical_switch"}
                )
            )
            if incompatible:
                raise ValueError(
                    "legacy five-outcome score is not compatible with "
                    "score-dependent switch heads: " + ", ".join(incompatible)
                )
        if (
            self.consequence_score_fusion_enabled
            or self.consequence_conditioned_score_head_enabled
        ):
            required_heads = {
                "opportunity",
                "physical_switch",
            }
            missing_consequences = sorted(
                required_heads - set(self.active_aux_heads)
            )
            if not set(self.active_aux_heads).intersection(
                {"travel_cost_residual", "path_length"}
            ):
                missing_consequences.append("travel_cost")
            if not set(self.active_aux_heads).intersection(
                {"comm_residual", "comm"}
            ):
                missing_consequences.append("communication_risk")
            if missing_consequences:
                raise ValueError(
                    "four-consequence score fusion requires active heads: "
                    + ", ".join(missing_consequences)
                )
        self.private_score_enabled = bool(
            model_cfg.get("private_score_enabled", False)
        )
        self.private_score_mode = str(
            model_cfg.get("private_score_mode", "absolute") or "absolute"
        ).strip().lower()
        if self.private_score_mode not in {"absolute", "relative_best_active"}:
            raise ValueError(
                "model.private_score_mode must be absolute or "
                "relative_best_active"
            )
        self.private_score_advantage_scale = float(
            model_cfg.get("private_score_advantage_scale", 1.0)
        )
        if (
            not math.isfinite(self.private_score_advantage_scale)
            or self.private_score_advantage_scale <= 0.0
        ):
            raise ValueError(
                "model.private_score_advantage_scale must be finite and positive"
            )
        self.private_score_head = (
            PrivateScoreHead(
                d_temporal,
                d_type=int(model_cfg.get("d_private_type", 8)),
                d_hidden=int(model_cfg.get("d_private_hidden", d_score_mid)),
                dropout=dropout,
            )
            if self.private_score_enabled
            else None
        )
        if (
            self.private_score_head is not None
            and self.private_score_mode == "relative_best_active"
        ):
            # A fresh relative head starts at KEEP/NOOP parity with the best
            # legal active action while retaining the legacy parameter schema.
            final = self.private_score_head.net[-1]
            if not isinstance(final, nn.Linear):
                raise RuntimeError("private score head must end in nn.Linear")
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

        # Auxiliary heads (all read from score_mid)
        self.aux_exploration_head = HasExplorationEventHead(score_config)
        self.aux_delta_opportunity_head = DeltaFrontierOpportunityHead(score_config)
        if (
            self.opportunity_physical_upper_bound_enabled
            and not self.aux_delta_opportunity_head.patch_input
        ):
            raise ValueError(
                "opportunity_physical_upper_bound_enabled requires "
                "opportunity_patch_input"
            )
        self.discovery_score_fusion_enabled = bool(
            model_cfg.get("discovery_score_fusion_enabled", False)
        )
        if (
            self.discovery_score_fusion_enabled
            and not self.aux_delta_opportunity_head.patch_input
        ):
            raise ValueError(
                "discovery_score_fusion_enabled requires opportunity_patch_input"
            )
        if (
            self.discovery_score_fusion_enabled
            and "opportunity" not in self.active_aux_heads
        ):
            raise ValueError(
                "discovery score fusion requires the supervised opportunity head"
            )
        self.discovery_score_fusion = (
            DiscoveryFieldScoreFusion(
                d_score_mid,
                grid_size=int(model_cfg.get("discovery_score_grid_size", 4)),
                hidden_dim=int(
                    model_cfg.get("discovery_score_hidden", max(d_score_mid // 2, 1))
                ),
                residual_scale=float(
                    model_cfg.get("discovery_score_residual_scale", 1.0)
                ),
            )
            if self.discovery_score_fusion_enabled
            else None
        )
        # Optional local hidden-geometry completion.  Construction and use are
        # both opt-in so historical configs retain their exact parameter
        # schema and forward path.  Even when constructed, g_map=0 is a hard
        # bypass inside SpatialCompletionFusion and does not inspect camera
        # tensors or evaluate completion parameters.
        self.spatial_completion_enabled = bool(
            model_cfg.get("spatial_completion_enabled", False)
        )
        self.spatial_completion_consequence_fusion_enabled = bool(
            model_cfg.get(
                "spatial_completion_consequence_fusion_enabled", False
            )
        )
        if (
            self.spatial_completion_consequence_fusion_enabled
            and not self.spatial_completion_enabled
        ):
            raise ValueError(
                "spatial consequence fusion requires spatial completion"
            )
        if (
            self.outcome_decomposed_score_enabled
            and not self.spatial_completion_enabled
        ):
            raise ValueError(
                "outcome-decomposed score requires spatial completion for "
                "Reachability and Detour"
            )
        self.pair_conditioned_world_attention_enabled = bool(
            model_cfg.get(
                "spatial_pair_conditioned_world_attention_enabled", False
            )
        )
        self.spatial_completion_gates = {
            "g_map": float(model_cfg.get("spatial_completion_g_map", 0.0)),
            "g_vis": float(model_cfg.get("spatial_completion_g_vis", 0.0)),
            "g_depth": float(model_cfg.get("spatial_completion_g_depth", 1.0)),
            "g_feat": float(model_cfg.get("spatial_completion_g_feat", 1.0)),
            "g_sem": float(model_cfg.get("spatial_completion_g_sem", 1.0)),
        }
        if (
            self.outcome_decomposed_score_enabled
            and float(self.spatial_completion_gates["g_map"]) <= 0.0
        ):
            raise ValueError(
                "outcome-decomposed score requires spatial_completion_g_map>0"
            )
        self.spatial_completion_arm = model_cfg.get("spatial_completion_arm")
        self.spatial_completion_shuffle_fields = model_cfg.get(
            "spatial_completion_shuffle_fields"
        )
        self.spatial_completion_mask_content_fields = model_cfg.get(
            "spatial_completion_mask_content_fields"
        )
        self.spatial_completion_mask_geometry_content = bool(
            model_cfg.get("spatial_completion_mask_geometry_content", True)
        )
        self.spatial_geometry_base_hard_only = bool(
            model_cfg.get("spatial_geometry_base_hard_only", False)
        )
        self.spatial_camera_geometry_feature_residual_enabled = bool(
            model_cfg.get(
                "spatial_camera_geometry_feature_residual_enabled", False
            )
        )
        self.spatial_world_detach_completion_features = bool(
            model_cfg.get(
                "spatial_world_detach_completion_features", False
            )
        )
        self.world_opportunity_fraction_calibrator_enabled = bool(
            model_cfg.get(
                "spatial_world_opportunity_fraction_calibrator_enabled",
                False,
            )
        )
        self.world_opportunity_fraction_residual_bound = float(
            model_cfg.get(
                "spatial_world_opportunity_fraction_residual_bound", 0.5
            )
        )
        self.world_opportunity_fraction_logit_scale = float(
            model_cfg.get(
                "spatial_world_opportunity_fraction_logit_scale", 1.0
            )
        )
        self.world_opportunity_fraction_logit_bias = float(
            model_cfg.get(
                "spatial_world_opportunity_fraction_logit_bias", 0.0
            )
        )
        self.world_opportunity_fraction_semantic_only = bool(
            model_cfg.get(
                "spatial_world_opportunity_fraction_semantic_only", False
            )
        )
        self.world_opportunity_fraction_row_centered = bool(
            model_cfg.get(
                "spatial_world_opportunity_fraction_row_centered", False
            )
        )
        self.role_local_semantic_rank_enabled = bool(
            model_cfg.get("spatial_role_local_semantic_rank_enabled", False)
        )
        self.role_local_semantic_rank_residual_bound = float(
            model_cfg.get(
                "spatial_role_local_semantic_rank_residual_bound", 0.5
            )
        )
        self.role_local_semantic_rank_head = (
            RoleLocalSemanticRankHead(
                residual_bound=self.role_local_semantic_rank_residual_bound
            )
            if self.role_local_semantic_rank_enabled
            else None
        )
        self.semantic_opportunity_delta_enabled = bool(
            model_cfg.get("spatial_semantic_opportunity_delta_enabled", False)
        )
        self.semantic_opportunity_delta_fusion_enabled = bool(
            model_cfg.get(
                "spatial_semantic_opportunity_delta_fusion_enabled",
                self.semantic_opportunity_delta_enabled,
            )
        )
        if (
            self.semantic_opportunity_delta_fusion_enabled
            and not self.semantic_opportunity_delta_enabled
        ):
            raise ValueError(
                "semantic Opportunity fusion requires the legacy semantic "
                "Opportunity branch"
            )
        if (
            self.aux_delta_opportunity_head.row_comparison_calibrator
            is not None
            and (
                self.world_opportunity_fraction_calibrator_enabled
                or self.role_local_semantic_rank_enabled
                or self.semantic_opportunity_delta_fusion_enabled
            )
        ):
            raise ValueError(
                "Opportunity row comparison calibration is mutually exclusive "
                "with downstream Opportunity output replacement/fusion"
            )
        self.semantic_score_delta_enabled = bool(
            model_cfg.get("spatial_semantic_score_delta_enabled", False)
        )
        self.semantic_score_delta_scale = float(
            model_cfg.get("spatial_semantic_score_delta_scale", 1.0)
        )
        if self.semantic_score_delta_enabled:
            if (
                self.outcome_decomposed_score_enabled
                or self.consequence_score_fusion_enabled
                or self.consequence_conditioned_score_head_enabled
            ):
                raise ValueError(
                    "model-integrated consequence score fusion forbids the "
                    "legacy direct semantic score delta"
                )
            if not self.semantic_opportunity_delta_enabled:
                raise ValueError(
                    "semantic Score delta requires semantic Opportunity delta"
                )
            if (
                not math.isfinite(self.semantic_score_delta_scale)
                or self.semantic_score_delta_scale <= 0.0
                or self.semantic_score_delta_scale > 1.0
            ):
                raise ValueError(
                    "spatial_semantic_score_delta_scale must be finite and in (0,1]"
                )
        if self.pair_conditioned_world_attention_enabled:
            if not self.spatial_completion_enabled:
                raise ValueError(
                    "pair-conditioned world attention requires spatial completion"
                )
            if not self.spatial_completion_consequence_fusion_enabled:
                raise ValueError(
                    "pair-conditioned world attention requires consequence fusion"
                )
            if float(self.spatial_completion_gates["g_map"]) <= 0.0:
                raise ValueError(
                    "pair-conditioned world attention requires spatial g_map>0"
                )
            if not bool(
                model_cfg.get("spatial_semantic_affordance_enabled", False)
            ):
                raise ValueError(
                    "pair-conditioned world attention requires semantic affordance completion"
                )
            if self.semantic_score_delta_enabled:
                raise ValueError(
                    "pair-conditioned world attention and direct semantic Score delta are mutually exclusive"
                )
            if self.semantic_opportunity_delta_fusion_enabled:
                raise ValueError(
                    "pair-conditioned world attention and legacy semantic "
                    "Opportunity fusion are mutually exclusive"
                )
        if self.world_opportunity_fraction_calibrator_enabled:
            if not self.pair_conditioned_world_attention_enabled:
                raise ValueError(
                    "world Opportunity fraction calibrator requires "
                    "pair-conditioned world attention"
                )
            if "opportunity" not in self.active_aux_heads:
                raise ValueError(
                    "world Opportunity fraction calibrator requires the "
                    "supervised Opportunity head"
                )
            opportunity_mode = str(
                loss_cfg.get("opportunity_mode", "hurdle") or "hurdle"
            ).strip().lower()
            if opportunity_mode != "signed_regression":
                raise ValueError(
                    "world Opportunity fraction calibrator requires "
                    "signed_regression mode"
                )
            if (
                not math.isfinite(
                    self.world_opportunity_fraction_residual_bound
                )
                or self.world_opportunity_fraction_residual_bound <= 0.0
            ):
                raise ValueError(
                    "world Opportunity fraction residual bound must be "
                    "finite and positive"
                )
            if (
                not math.isfinite(
                    self.world_opportunity_fraction_logit_scale
                )
                or self.world_opportunity_fraction_logit_scale <= 0.0
            ):
                raise ValueError(
                    "world Opportunity fraction logit scale must be finite "
                    "and positive"
                )
            if not math.isfinite(
                self.world_opportunity_fraction_logit_bias
            ):
                raise ValueError(
                    "world Opportunity fraction logit bias must be finite"
                )
        elif (
            self.world_opportunity_fraction_semantic_only
            or self.world_opportunity_fraction_row_centered
        ):
            raise ValueError(
                "world Opportunity fraction semantic-only/row-centered modes "
                "require the fraction calibrator"
            )
        if self.role_local_semantic_rank_enabled:
            if self.world_opportunity_fraction_calibrator_enabled:
                raise ValueError(
                    "role-local semantic rank and world fraction calibrators "
                    "are mutually exclusive"
                )
            if not self.spatial_completion_enabled:
                raise ValueError(
                    "role-local semantic rank requires spatial completion"
                )
            if not self.spatial_completion_consequence_fusion_enabled:
                raise ValueError(
                    "role-local semantic rank requires consequence fusion"
                )
            if float(self.spatial_completion_gates["g_map"]) <= 0.0:
                raise ValueError(
                    "role-local semantic rank requires spatial g_map>0"
                )
            if "opportunity" not in self.active_aux_heads:
                raise ValueError(
                    "role-local semantic rank requires the supervised "
                    "Opportunity head"
                )
            opportunity_mode = str(
                loss_cfg.get("opportunity_mode", "hurdle") or "hurdle"
            ).strip().lower()
            if opportunity_mode != "signed_regression":
                raise ValueError(
                    "role-local semantic rank requires signed_regression mode"
                )
            if int(model_cfg.get("spatial_semantic_channels", 0)) != (
                SEMANTIC_CLASS_COUNT + 1
            ):
                raise ValueError(
                    "role-local semantic rank requires P16 plus entropy"
                )
            if self.semantic_opportunity_delta_fusion_enabled:
                raise ValueError(
                    "role-local semantic rank forbids legacy semantic "
                    "Opportunity fusion"
                )
        if self.semantic_opportunity_delta_enabled:
            if not self.spatial_completion_enabled:
                raise ValueError(
                    "semantic Opportunity delta requires spatial completion"
                )
            if not self.spatial_completion_consequence_fusion_enabled:
                raise ValueError(
                    "semantic Opportunity delta requires consequence fusion"
                )
            if not bool(
                model_cfg.get("spatial_semantic_affordance_enabled", False)
            ):
                raise ValueError(
                    "semantic Opportunity delta requires semantic affordance completion"
                )
            if bool(model_cfg.get("spatial_semantic_to_occupancy", True)):
                raise ValueError(
                    "semantic Opportunity delta requires semantic-to-occupancy=false"
                )
            if "opportunity" not in self.active_aux_heads:
                raise ValueError(
                    "semantic Opportunity delta requires the supervised Opportunity head"
                )
            opportunity_mode = str(
                loss_cfg.get("opportunity_mode", "hurdle") or "hurdle"
            ).strip().lower()
            if opportunity_mode != "signed_regression":
                raise ValueError(
                    "semantic Opportunity delta requires signed_regression mode"
                )
        if self.spatial_completion_arm is not None:
            from graph_scorer.visual_completion_arms import (
                validate_visual_completion_arm_gates,
            )

            self.spatial_completion_arm = str(self.spatial_completion_arm)
            validate_visual_completion_arm_gates(
                self.spatial_completion_arm, self.spatial_completion_gates
            )
        self.spatial_completion_fusion = None
        self.pair_conditioned_world_attention = None
        self.world_pair_context_dim = (
            AUX_RESOURCE_SLICE.stop
            - AUX_RESOURCE_SLICE.start
            + WORLD_TEAM_CONTEXT_DIM
        )
        if self.spatial_completion_enabled:
            completion = GeometryCompletionUNet(
                int(model_cfg.get("spatial_geometry_channels", 7)),
                depth_channels=int(model_cfg.get("spatial_depth_channels", 2)),
                feature_channels=int(model_cfg.get("spatial_feature_channels", 16)),
                semantic_channels=int(model_cfg.get("spatial_semantic_channels", 17)),
                base_channels=int(model_cfg.get("spatial_base_channels", 32)),
                embedding_dim=int(model_cfg.get("spatial_embedding_dim", 32)),
                semantic_affordance_enabled=bool(
                    model_cfg.get("spatial_semantic_affordance_enabled", False)
                ),
                semantic_affordance_input_indices=model_cfg.get(
                    "spatial_semantic_affordance_input_indices"
                ),
                semantic_affordance_target_indices=model_cfg.get(
                    "spatial_semantic_affordance_target_indices"
                ),
                semantic_affordance_dropout=float(
                    model_cfg.get("spatial_semantic_affordance_dropout", 0.0)
                ),
                semantic_neighborhood_prior_enabled=bool(
                    model_cfg.get(
                        "spatial_semantic_neighborhood_prior_enabled", False
                    )
                ),
                semantic_neighborhood_prior_kernel_size=int(
                    model_cfg.get(
                        "spatial_semantic_neighborhood_prior_kernel_size", 15
                    )
                ),
                semantic_neighborhood_prior_logit_bound=float(
                    model_cfg.get(
                        "spatial_semantic_neighborhood_prior_logit_bound", 4.0
                    )
                ),
                semantic_train_split_prior_enabled=bool(
                    model_cfg.get(
                        "spatial_semantic_train_split_prior_enabled", False
                    )
                ),
                semantic_train_split_prior_residual_scale_bound=float(
                    model_cfg.get(
                        "spatial_semantic_train_split_prior_residual_scale_bound",
                        2.0,
                    )
                ),
                semantic_train_split_prior_initial_learned_scale=float(
                    model_cfg.get(
                        "spatial_semantic_train_split_prior_initial_learned_scale",
                        0.0,
                    )
                ),
                semantic_to_occupancy=bool(
                    model_cfg.get("spatial_semantic_to_occupancy", True)
                ),
                semantic_occupancy_source=str(
                    model_cfg.get("spatial_semantic_occupancy_source", "raw")
                ),
                semantic_to_consequence_readouts=bool(
                    model_cfg.get(
                        "spatial_semantic_to_consequence_readouts", True
                    )
                ),
                semantic_opportunity_delta_enabled=(
                    self.semantic_opportunity_delta_enabled
                ),
                geometry_context_residual_enabled=bool(
                    model_cfg.get(
                        "spatial_geometry_context_residual_enabled", False
                    )
                ),
                geometry_context_kernel_sizes=tuple(
                    model_cfg.get(
                        "spatial_geometry_context_kernel_sizes",
                        (3, 7, 15, 31),
                    )
                ),
                geometry_context_residual_logit_bound=float(
                    model_cfg.get(
                        "spatial_geometry_context_residual_logit_bound", 2.0
                    )
                ),
                geometry_global_context_residual_enabled=bool(
                    model_cfg.get(
                        "spatial_geometry_global_context_residual_enabled",
                        False,
                    )
                ),
                geometry_global_context_pool_sizes=tuple(
                    model_cfg.get(
                        "spatial_geometry_global_context_pool_sizes",
                        (1, 2, 4),
                    )
                ),
                geometry_global_context_residual_logit_bound=float(
                    model_cfg.get(
                        "spatial_geometry_global_context_residual_logit_bound",
                        2.0,
                    )
                ),
                camera_geometry_feature_residual_enabled=(
                    self.spatial_camera_geometry_feature_residual_enabled
                ),
                camera_geometry_feature_residual_bound=float(
                    model_cfg.get(
                        "spatial_camera_geometry_feature_residual_bound", 1.0
                    )
                ),
                occupancy_ranking_residual_enabled=bool(
                    model_cfg.get(
                        "spatial_occupancy_ranking_residual_enabled", False
                    )
                ),
                occupancy_ranking_residual_logit_bound=float(
                    model_cfg.get(
                        "spatial_occupancy_ranking_residual_logit_bound", 0.5
                    )
                ),
                depth_residual_logit_bound=model_cfg.get(
                    "spatial_depth_residual_logit_bound"
                ),
                feature_residual_logit_bound=model_cfg.get(
                    "spatial_feature_residual_logit_bound"
                ),
                semantic_residual_logit_bound=model_cfg.get(
                    "spatial_semantic_residual_logit_bound"
                ),
                reachability_path_risk_prior_enabled=bool(
                    model_cfg.get(
                        "spatial_reachability_path_risk_prior_enabled",
                        False,
                    )
                ),
                reachability_path_risk_logit_scale=float(
                    model_cfg.get(
                        "spatial_reachability_path_risk_logit_scale",
                        4.0,
                    )
                ),
                reachability_path_risk_reference_probability=float(
                    model_cfg.get(
                        "spatial_reachability_path_risk_reference_probability",
                        0.0,
                    )
                ),
                reachability_path_risk_detach_occupancy=bool(
                    model_cfg.get(
                        "spatial_reachability_path_risk_detach_occupancy",
                        False,
                    )
                ),
                reachability_learned_residual_row_centered=bool(
                    model_cfg.get(
                        "spatial_reachability_learned_residual_row_centered",
                        False,
                    )
                ),
                consequence_detach_completion_features=bool(
                    model_cfg.get(
                        "spatial_consequence_detach_completion_features",
                        False,
                    )
                ),
                detour_hurdle_enabled=bool(
                    model_cfg.get("spatial_detour_hurdle_enabled", False)
                ),
                detour_hurdle_presence_prior=float(
                    model_cfg.get(
                        "spatial_detour_hurdle_presence_prior", 0.05
                    )
                ),
                detour_hurdle_presence_positive_weight=float(
                    model_cfg.get(
                        "spatial_detour_hurdle_presence_positive_weight",
                        1.0,
                    )
                ),
            )
            self.spatial_completion_fusion = SpatialCompletionFusion(
                completion,
                d_score_mid,
            )
            self.spatial_reachability_physical_bias_trainable = bool(
                model_cfg.get(
                    "spatial_reachability_physical_bias_trainable", True
                )
            )
            if not self.spatial_reachability_physical_bias_trainable:
                reachability_output = completion.reachability_head[-1]
                if (
                    not isinstance(reachability_output, nn.Linear)
                    or reachability_output.out_features != 1
                    or reachability_output.bias is None
                ):
                    raise RuntimeError(
                        "frozen physical Reachability bias requires the exact "
                        "scalar completion output layer"
                    )
                # Freeze before TeacherTrainer constructs Adam so the scalar
                # physical prior cannot silently re-enter an optimizer group.
                reachability_output.bias.requires_grad_(False)
            if self.pair_conditioned_world_attention_enabled:
                self.pair_conditioned_world_attention = (
                    PairConditionedWorldCrossAttention(
                        d_score=d_score_mid,
                        pair_context_dim=self.world_pair_context_dim,
                        geometry_channels=completion.world_geometry_channels,
                        semantic_channels=completion.world_semantic_channels,
                        token_dim=int(
                            model_cfg.get("spatial_world_attention_dim", 64)
                        ),
                        num_heads=int(
                            model_cfg.get("spatial_world_attention_heads", 4)
                        ),
                        token_grid_size=int(
                            model_cfg.get(
                                "spatial_world_attention_token_grid_size", 8
                            )
                        ),
                        dropout=float(
                            model_cfg.get("spatial_world_attention_dropout", 0.0)
                        ),
                        physical_semantic_bound=float(
                            model_cfg.get(
                                "spatial_world_physical_semantic_bound", 0.25
                            )
                        ),
                        representation_residual_scale=float(
                            model_cfg.get(
                                "spatial_world_representation_residual_scale",
                                1.0,
                            )
                        ),
                        reachability_logit_residual_bound=float(
                            model_cfg.get(
                                "spatial_world_reachability_logit_residual_bound",
                                2.0,
                            )
                        ),
                        detour_log_residual_bound=float(
                            model_cfg.get(
                                "spatial_world_detour_log_residual_bound", 0.5
                            )
                        ),
                        reachability_residual_row_centered=bool(
                            model_cfg.get(
                                "spatial_world_reachability_residual_row_centered",
                                False,
                            )
                        ),
                    )
                )
        hurdle_config = dict(score_config)
        hurdle_model_cfg = dict(hurdle_config.get("model", {}))
        hurdle_model_cfg["d_aux_head_input"] = d_score_mid
        hurdle_config["model"] = hurdle_model_cfg
        self.aux_delta_opportunity_hurdle_head = HurdleGainHead(hurdle_config)
        self.aux_target_valid_head = TargetFrontierValidT1Head(score_config)
        self.aux_energy_head = EnergyUsedHead(score_config)
        self.aux_compute_head = ComputeDelayHead(score_config)
        self.aux_comm_risk_head = CommRiskHead(score_config)
        # Residual communication prediction is opt-in so legacy/default state
        # dicts and random-number consumption remain bit-exact.
        self.aux_comm_residual_head = (
            CommResidualHead(score_config)
            if "comm_residual" in self.active_aux_heads
            else None
        )
        if self.aux_comm_residual_head is not None and self.comm_residual_zero_init:
            final = self.aux_comm_residual_head.net[-1]
            if isinstance(final, nn.Linear):
                nn.init.zeros_(final.weight)
                nn.init.zeros_(final.bias)
        self.aux_travel_cost_residual_head = (
            TravelCostResidualHead(score_config)
            if "travel_cost_residual" in self.active_aux_heads
            else None
        )
        self.aux_remaining_distance_head = RemainingDistanceHead(hurdle_config)
        self.aux_remaining_distance_positive_head = RemainingDistancePositiveHead(hurdle_config)
        self.aux_better_frontier_before_arrival_margin_k_head = BetterFrontierBeforeArrivalMarginKHead(score_config)
        self.aux_better_frontier_after_arrival_margin_k_hurdle_head = BetterFrontierAfterArrivalMarginKHurdleHead(score_config)
        self.aux_after_arrival_better_bucket_k_head = AfterArrivalBetterBucketKHead(score_config)
        self.aux_switch_regret_head = SwitchRegretHead(score_config)
        self.aux_path_length_head = nn.Linear(d_score_mid, 1)
        # Opt-in construction is required for strict compatibility with old
        # champion checkpoints: inactive/default models retain their exact
        # historical state dict and random-number consumption.
        self.aux_switch_advantage_head = (
            SwitchAdvantageHead(score_config)
            if "switch_advantage" in self.active_aux_heads
            else None
        )
        if (
            self.aux_switch_advantage_head is not None
            and self.switch_advantage_residual_to_score_diff
        ):
            # A fresh residual probe starts as the exact strongest baseline.
            final = self.aux_switch_advantage_head.net[-1]
            if isinstance(final, nn.Linear):
                nn.init.zeros_(final.weight)
                nn.init.zeros_(final.bias)
        self.aux_physical_switch_head = (
            PhysicalSwitchOutcomeHead(score_config)
            if "physical_switch" in self.active_aux_heads
            else None
        )
        if (
            self.aux_physical_switch_head is not None
            and self.aux_physical_switch_head.expert_input
        ):
            required_experts = {
                "opportunity",
                "travel_cost_residual",
                "comm_residual",
            }
            missing_experts = sorted(required_experts - set(self.active_aux_heads))
            if missing_experts and not self.physical_switch_expert_sidecar_input:
                raise ValueError(
                    "physical_switch_expert_input requires active validated "
                    f"Gain/Travel/Comm heads; missing {missing_experts}"
                )
        if (
            self.physical_switch_expert_sidecar_input
            and (
                self.aux_physical_switch_head is None
                or not self.aux_physical_switch_head.expert_input
            )
        ):
            raise ValueError(
                "physical_switch_expert_sidecar_input requires "
                "physical_switch_expert_input"
            )

        # Dimensions
        self.d_robot = int(model_cfg.get("d_robot", self.encoder.d_robot))
        self.d_frontier = int(model_cfg.get("d_frontier", self.encoder.d_frontier))
        self.d_score_mid = d_score_mid
        self.d_temporal = d_temporal
        self.history_state_dim = int(model_cfg.get("history_state_dim", 2 + self.d_robot + self.d_frontier))
        self.history_max_seq_len = int(model_cfg.get("history_max_seq_len", model_cfg.get("rc_max_seq_len", 20)))

        # v12: camera evidence + blind-spot hazard (fifth consequence) head.  Built last so a
        # disabled/absent block leaves the v11 parameter set, state dict and RNG order intact.
        v12_cfg = dict(model_cfg.get("camera_evidence_v12", {}) or {})
        self.camera_evidence_v12 = None
        if bool(v12_cfg.get("enabled", False)):
            from .camera_evidence_v12 import CameraEvidenceV12
            self.camera_evidence_v12 = CameraEvidenceV12(d_score_mid, v12_cfg)
            if self.camera_evidence_v12.cfg["refiner_input"]:
                if self.pair_grid_refiner is None:
                    raise ValueError("camera_evidence_v12.refiner_input requires pair_grid_refiner_enabled")
                self.pair_grid_refiner.attach_extra_evidence(self.camera_evidence_v12.emb_dim)

    def forward(
        self,
        graph_data: HeteroData,
        history_data: Optional[Any] = None,
        frontier_mask: Optional[torch.Tensor] = None,
        emit_aux: bool = True,
        private_reference_mask: Optional[torch.Tensor] = None,
        spatial_only: bool = False,
        decision_valid_mask: Optional[torch.Tensor] = None,
        physical_switch_action_mask: Optional[torch.Tensor] = None,
        public_keep_identity: Optional[PublicKeepIdentity] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute score and auxiliary predictions in one pass.

        Returns:
            dict with keys:
                scores: [N, M]
                private_scores: optional [N] KEEP/NOOP logits
                score_mid: [N, M, d_score_mid]
                aux_predictions: dict of 6 auxiliary tensors
                robot_embeddings, frontier_embeddings, visited_embeddings,
                temporal_context, fusion_embeddings
        """
        spatial_only = bool(spatial_only)
        if spatial_only and emit_aux:
            raise ValueError("spatial_only forward requires emit_aux=False")
        if spatial_only and private_reference_mask is not None:
            raise ValueError(
                "private_reference_mask is not meaningful in spatial_only forward"
            )
        if spatial_only and decision_valid_mask is not None:
            raise ValueError(
                "decision_valid_mask is not meaningful in spatial_only forward"
            )
        if spatial_only and (
            physical_switch_action_mask is not None
            or public_keep_identity is not None
        ):
            raise ValueError(
                "physical Switch identity inputs are not meaningful in spatial_only forward"
            )
        if spatial_only and frontier_mask is not None:
            raise ValueError(
                "frontier_mask is not meaningful in spatial_only forward"
            )
        compute_aux = bool(
            not spatial_only
            and (
                emit_aux
                or self.outcome_decomposed_score_enabled
                or self.consequence_score_fusion_enabled
                or self.consequence_conditioned_score_head_enabled
                or self.discovery_score_fusion is not None
                or bool(getattr(self, "head_decision_layer_enabled", False))
            )
        )
        legacy_shadow = object.__getattribute__(self, "_legacy_base_shadow")
        if legacy_shadow is not None and not self.training and not spatial_only:
            gates = self._resolve_effective_spatial_completion_gates(
                history_data
            )
            if gates["g_map"] == 0.0:
                # This is the literal old-checkpoint execution object.  It
                # contains no completion module and therefore cannot inspect
                # visual inputs or be perturbed by augmented-module allocator
                # layout in low-level attention kernels.
                with torch.no_grad():
                    return legacy_shadow(
                        graph_data,
                        history_data=history_data,
                        frontier_mask=frontier_mask,
                        emit_aux=emit_aux,
                        private_reference_mask=private_reference_mask,
                    )
        if self.ablation.disable_memory:
            history_data = memoryless_history_view(history_data)
            graph_data = memoryless_graph_view(graph_data)
            history_data = memoryless_frontier_anchor_view(
                history_data, graph_data
            )
        # 1. Graph encoding
        robot_emb, frontier_emb, visited_emb = self.encoder(graph_data)

        # 2. Temporal context
        if self.current_robot_context_encoder is not None:
            temporal_context = self.current_robot_context_encoder(robot_emb)
        else:
            if self.rc_encoder is None:
                raise RuntimeError("history encoder was not constructed")
            history_states, history_mask = self._prepare_history(
                history_data, robot_emb, frontier_emb
            )
            temporal_context = self.rc_encoder(history_states, history_mask)

        # 3. Pair fusion
        fusion_emb = self.fusion_neck(temporal_context, frontier_emb, frontier_mask)

        # 4. Path refinement (optional)
        path_evidence = self._prepare_path_evidence(history_data, robot_emb)
        if (
            path_evidence is not None
            and self.path_refinement_enabled
            and self.path_refinement is not None
        ):
            refined_fusion_emb = self.path_refinement(fusion_emb, path_evidence)
        else:
            refined_fusion_emb = fusion_emb

        aux_pair_features = self._build_aux_pair_features(graph_data, history_data, refined_fusion_emb)
        camera_score_term = None
        if self.camera_score_proj is not None:
            camera_payload = (
                history_data.get("camera_seen_coverage")
                if isinstance(history_data, dict)
                else None
            )
            if camera_payload is None:
                raise ValueError(
                    "camera_score_projection_enabled requires the "
                    "camera_seen_coverage sidecar in history_data; refusing "
                    "to zero-fill (train/serve skew guard)"
                )
            camera_block = camera_seen_pair_features(
                camera_payload,
                int(refined_fusion_emb.size(0)),
                int(refined_fusion_emb.size(1)),
                device=refined_fusion_emb.device,
                dtype=refined_fusion_emb.dtype,
            )
            camera_score_term = self.camera_score_proj(camera_block)
        if aux_pair_features is not None:
            merged = refined_fusion_emb + self.aux_pair_proj(aux_pair_features)
            if camera_score_term is not None:
                merged = merged + camera_score_term
            refined_fusion_emb = self.aux_pair_norm(merged)
        elif camera_score_term is not None:
            refined_fusion_emb = self.aux_pair_norm(
                refined_fusion_emb + camera_score_term
            )

        if self.robot_pair_proj is not None and robot_emb.numel() > 0:
            robot_ctx = self.robot_pair_proj(robot_emb)  # [N, d_fusion]
            refined_fusion_emb = self.robot_pair_norm(refined_fusion_emb + robot_ctx.unsqueeze(1))

        if self.global_attr_proj is not None:
            g = getattr(graph_data, "global_attr", None)
            if g is not None:
                g = torch.as_tensor(g, dtype=refined_fusion_emb.dtype, device=refined_fusion_emb.device).flatten()
                if int(g.numel()) == int(self.global_attr_dim):
                    global_ctx = self.global_attr_proj(g)  # [d_fusion]
                    refined_fusion_emb = self.global_attr_norm(refined_fusion_emb + global_ctx.view(1, 1, -1))

        # 5. Score representation trunk
        score_mid = self.score_trunk(refined_fusion_emb)  # [N, M, d_score_mid]

        # Candidate-relative consequence features must use the same public
        # action support as the Hungarian decoder.  In particular, the
        # optional Coverage row calibrator must not let predictions for
        # unreachable/masked columns shift the mean of executable ones.
        opportunity_valid_mask = (
            decision_valid_mask
            if decision_valid_mask is not None
            else frontier_mask
        )
        if opportunity_valid_mask is not None:
            opportunity_valid_mask = torch.as_tensor(
                opportunity_valid_mask,
                device=score_mid.device,
                dtype=torch.bool,
            )
            if opportunity_valid_mask.dim() == 1:
                opportunity_valid_mask = opportunity_valid_mask.unsqueeze(
                    0
                ).expand(score_mid.size(0), -1)
            if tuple(opportunity_valid_mask.shape) != tuple(
                score_mid.shape[:2]
            ):
                raise ValueError(
                    "decision/frontier valid mask must align with public "
                    "Opportunity [N,M] predictions"
                )

        v12_camera = None
        if self.camera_evidence_v12 is not None:
            v12_camera = self.camera_evidence_v12.camera_block(
                history_data, int(score_mid.size(0)), int(score_mid.size(1)),
                device=score_mid.device, dtype=score_mid.dtype,
            )
        pair_grid_info = None
        if self.pair_grid_refiner is not None:
            pg_mask = (
                opportunity_valid_mask
                if opportunity_valid_mask is not None
                else torch.ones(score_mid.shape[:2], dtype=torch.bool, device=score_mid.device)
            )
            pg_xy = graph_data["frontier"].x[: score_mid.size(1), :2].to(score_mid.device)
            if v12_camera is not None and self.camera_evidence_v12.cfg["refiner_input"]:
                pg_delta, pair_grid_info = self.pair_grid_refiner(
                    score_mid, pg_mask, pg_xy, loops=self.pair_grid_loops_override,
                    extra=v12_camera["emb"],
                )
            else:
                pg_delta, pair_grid_info = self.pair_grid_refiner(
                    score_mid, pg_mask, pg_xy, loops=self.pair_grid_loops_override
                )
            score_mid = score_mid + pg_delta

        # 6. Final score evidence and ScoreHead.  The D=0 path remains the
        # historical direct call, with no zero-filled discovery surrogate.
        gain_patch_features = None
        gain_physical_upper_bound = None
        gain_patch_input_valid = None
        gain_team_context = None
        gain_visibility_features = None
        prefetched_gain_prediction = None
        discovery_score_evidence = None
        spatial_completion_outputs = None
        world_attention_outputs = None
        role_local_semantic_features = None
        role_local_semantic_valid_mask = None
        role_local_semantic_rank_outputs = None
        score_head_input = score_mid
        opportunity_score_mid = score_mid
        fraction_opportunity_score_mid = None
        travel_score_mid = score_mid
        comm_score_mid = score_mid
        world_score_residual = torch.zeros_like(score_mid)
        if (
            not spatial_only
            and compute_aux
            and self.aux_delta_opportunity_head.patch_input
        ):
            gain_patch_features = self._prepare_gain_patch_features(
                history_data,
                score_mid,
            )
            (
                gain_physical_upper_bound,
                gain_patch_input_valid,
            ) = self._prepare_gain_physical_contract(
                history_data,
                gain_patch_features,
                score_mid,
            )
        if (
            not spatial_only
            and self.discovery_score_fusion is not None
            and not self.spatial_completion_consequence_fusion_enabled
        ):
            if self.aux_delta_opportunity_head.team_context_input:
                gain_team_context = gain_team_context_features(
                    graph_data,
                    history_data,
                    int(score_mid.size(0)),
                    int(score_mid.size(1)),
                    device=score_mid.device,
                    dtype=score_mid.dtype,
                )
            if (
                self.aux_delta_opportunity_head
                .fraction_residual_path_context_input
            ):
                gain_visibility_features = _history_pair_geometry(
                    history_data,
                    "gain_path_visibility",
                    score_mid,
                    self.aux_delta_opportunity_head
                    .fraction_residual_path_context_dim,
                    allow_frontier_only=False,
                )
            prefetched_gain_prediction = (
                self.aux_delta_opportunity_head.forward_with_discovery(
                    score_mid,
                    visibility_features=gain_visibility_features,
                    patch_features=gain_patch_features,
                    team_context_features=gain_team_context,
                    valid_mask=opportunity_valid_mask,
                    physical_upper_bound=gain_physical_upper_bound,
                    patch_input_valid=gain_patch_input_valid,
                )
            )
            _, discovery_logits = prefetched_gain_prediction
            if discovery_logits is None:
                raise RuntimeError(
                    "discovery score fusion did not receive a discovery field"
                )
            score_head_input, discovery_score_evidence = (
                self.discovery_score_fusion(
                    score_mid,
                    discovery_logits,
                    gain_patch_features,
                    eligible_channel=(
                        self.aux_delta_opportunity_head.patch_eligible_channel
                    ),
                    pooling_scale=(
                        self.aux_delta_opportunity_head.patch_pooling_scale
                    ),
                    physical_upper_bound=gain_physical_upper_bound,
                    patch_input_valid=gain_patch_input_valid,
                    patch_resolution_m=(
                        self.aux_delta_opportunity_head.patch_resolution_m
                    ),
                )
            )
        if self.spatial_completion_fusion is not None:
            gates = self._resolve_effective_spatial_completion_gates(
                history_data
            )
            if spatial_only and float(gates["g_map"]) <= 0.0:
                raise ValueError("spatial_only forward requires effective g_map>0")
            completion_arm = self.spatial_completion_arm
            if isinstance(history_data, dict) and history_data.get("spatial_completion_arm") is not None:
                completion_arm = str(history_data["spatial_completion_arm"])
            if completion_arm is not None:
                from graph_scorer.visual_completion_arms import (
                    validate_visual_completion_arm_gates,
                )

                validate_visual_completion_arm_gates(completion_arm, gates)
            spatial_inputs = self._prepare_spatial_completion_inputs(
                history_data,
                score_mid,
                require_inputs=bool(float(gates["g_map"]) != 0.0),
                require_visual_inputs=bool(float(gates["g_vis"]) != 0.0),
                effective_gates=gates,
            )
            if spatial_inputs is not None and completion_arm is not None:
                from graph_scorer.visual_completion_arms import (
                    apply_visual_completion_arm,
                    stable_visual_arm_seed,
                )

                shuffle_identity = 0
                if isinstance(history_data, dict):
                    shuffle_identity = history_data.get(
                        "spatial_completion_shuffle_seed",
                        history_data.get("spatial_completion_snapshot_id", 0),
                    )
                    belief = history_data.get(
                        "visual_world_belief", history_data.get("semantic_belief")
                    )
                    if shuffle_identity == 0 and isinstance(belief, dict):
                        shuffle_identity = belief.get("snapshot_id", 0)
                spatial_inputs = apply_visual_completion_arm(
                    spatial_inputs,
                    arm=completion_arm,
                    shuffle_seed=stable_visual_arm_seed(shuffle_identity),
                    shuffle_fields=self.spatial_completion_shuffle_fields,
                    mask_content_fields=(
                        self.spatial_completion_mask_content_fields
                    ),
                    mask_geometry_content=(
                        self.spatial_completion_mask_geometry_content
                    ),
                )
            cell_area_m2 = 1.0
            if spatial_inputs is not None and "cell_area_m2" in spatial_inputs:
                cell_area_m2 = float(torch.as_tensor(spatial_inputs.pop("cell_area_m2")).item())
            score_head_input, spatial_completion_outputs = self.spatial_completion_fusion(
                score_head_input,
                spatial_inputs,
                cell_area_m2=cell_area_m2,
                **gates,
            )
        if spatial_only:
            if spatial_completion_outputs is None:
                raise RuntimeError(
                    "spatial_only forward requires evaluated spatial completion outputs"
                )
            # External world-model pretraining deliberately stops here.  In
            # particular, it must not manufacture later-added consequence
            # inputs (for example comm_path_geometry) merely to train dense
            # Occupancy/Semantic fields from an older compatible panel.  The
            # default full forward is unchanged, while the spatial tensors are
            # the exact objects that the full path would consume below.
            return {"spatial_completion": spatial_completion_outputs}
        if self.role_local_semantic_rank_enabled:
            if spatial_completion_outputs is None or spatial_inputs is None:
                raise RuntimeError(
                    "role-local semantic rank requires evaluated spatial inputs"
                )
            patch_valid = spatial_completion_outputs.get(
                "spatial_patch_valid_mask"
            )
            if patch_valid is None:
                raise ValueError(
                    "role-local semantic rank requires spatial patch validity"
                )
            patch_valid = torch.as_tensor(
                patch_valid,
                device=score_mid.device,
                dtype=torch.bool,
            )
            if tuple(patch_valid.shape) != tuple(score_mid.shape[:2]):
                raise ValueError(
                    "role-local semantic rank patch validity must match [N,M]"
                )
            resolved_valid = patch_valid
            for mask_name, candidate_mask in (
                ("frontier_mask", frontier_mask),
                ("private_reference_mask", private_reference_mask),
            ):
                if candidate_mask is None:
                    continue
                candidate_mask = torch.as_tensor(
                    candidate_mask,
                    device=score_mid.device,
                    dtype=torch.bool,
                )
                if candidate_mask.dim() == 1:
                    candidate_mask = candidate_mask.unsqueeze(0).expand(
                        score_mid.size(0), -1
                    )
                if tuple(candidate_mask.shape) != tuple(score_mid.shape[:2]):
                    raise ValueError(
                        f"{mask_name} must match role-local semantic rank "
                        "shape [N,M]"
                    )
                resolved_valid = resolved_valid & candidate_mask

            if float(gates["g_sem"]) > 0.0:
                required_semantic_inputs = (
                    "semantic_patch",
                    "semantic_availability",
                    "semantic_confidence",
                )
                missing_semantic = [
                    name
                    for name in required_semantic_inputs
                    if spatial_inputs.get(name) is None
                ]
                if missing_semantic:
                    raise ValueError(
                        "role-local semantic rank lacks spatial inputs: "
                        + ", ".join(missing_semantic)
                    )
                if gain_patch_features is None:
                    gain_patch_features = self._prepare_gain_patch_features(
                        history_data,
                        score_mid,
                    )
                normalized_gain_patch = gain_patch_features
                if normalized_gain_patch.dtype == torch.uint8:
                    normalized_gain_patch = normalized_gain_patch.to(
                        dtype=score_mid.dtype
                    ) / 255.0
                elif normalized_gain_patch.is_floating_point():
                    normalized_gain_patch = normalized_gain_patch.to(
                        dtype=score_mid.dtype
                    )
                else:
                    raise ValueError(
                        "role-local semantic rank gain patch must be uint8 "
                        "or floating point"
                    )
                extracted_features, extracted_valid = (
                    extract_role_local_semantic_features(
                        spatial_inputs["semantic_patch"],
                        spatial_inputs["semantic_availability"],
                        spatial_inputs["semantic_confidence"],
                        normalized_gain_patch,
                        patch_valid,
                    )
                )
                role_local_semantic_features = extracted_features.detach()
                resolved_valid = resolved_valid & extracted_valid
            else:
                role_local_semantic_features = score_mid.new_zeros(
                    *score_mid.shape[:2],
                    len(ROLE_CHANNELS),
                    SEMANTIC_CLASS_COUNT,
                )
            role_local_semantic_valid_mask = resolved_valid
        if self.spatial_completion_consequence_fusion_enabled:
            # The physical completion projection remains the base bypass for
            # Opportunity.  Pair-conditioned world evidence is residual to
            # this representation rather than a replacement for it.
            opportunity_score_mid = score_head_input
        if self.pair_conditioned_world_attention is not None:
            if spatial_completion_outputs is None:
                raise RuntimeError(
                    "pair-conditioned world attention requires evaluated completion outputs"
                )
            if gain_patch_features is None:
                gain_patch_features = self._prepare_gain_patch_features(
                    history_data,
                    score_mid,
                )
            if gain_team_context is None:
                gain_team_context = gain_team_context_features(
                    graph_data,
                    history_data,
                    int(score_mid.size(0)),
                    int(score_mid.size(1)),
                    device=score_mid.device,
                    dtype=score_mid.dtype,
                )
            robot_raw = graph_data["robot"].x.to(
                device=score_mid.device,
                dtype=score_mid.dtype,
            )
            if int(robot_raw.size(-1)) < int(AUX_RESOURCE_SLICE.stop):
                raise ValueError(
                    "pair-conditioned world attention requires robot resource features"
                )
            resources = robot_raw[:, AUX_RESOURCE_SLICE].unsqueeze(1).expand(
                -1,
                score_mid.size(1),
                -1,
            )
            world_team_context = world_team_context_features(
                graph_data,
                history_data,
                int(score_mid.size(0)),
                int(score_mid.size(1)),
                device=score_mid.device,
                dtype=score_mid.dtype,
            )
            world_pair_context = torch.cat(
                (resources, world_team_context), dim=-1
            )
            communication_freshness = (
                1.0 - analytic_comm_risk_from_graph(graph_data)
            ).to(device=score_mid.device, dtype=score_mid.dtype)
            world_completion_outputs = spatial_completion_outputs
            if self.spatial_world_detach_completion_features:
                world_completion_outputs = dict(spatial_completion_outputs)
                for name in (
                    "geometry_world_feature_map",
                    "semantic_world_feature_map",
                    "geometry_occupancy_uncertainty",
                    "occupancy_uncertainty",
                    "semantic_confidence_fraction",
                    "semantic_availability_fraction",
                ):
                    value = world_completion_outputs.get(name)
                    if isinstance(value, torch.Tensor):
                        world_completion_outputs[name] = value.detach()
            world_attention_outputs = self.pair_conditioned_world_attention(
                score_mid,
                world_completion_outputs,
                pair_context=world_pair_context,
                role_patch=gain_patch_features,
                communication_freshness=communication_freshness,
                use_semantic_tokens=bool(float(gates["g_sem"]) > 0.0),
            )
            patch_valid = spatial_completion_outputs.get(
                "spatial_patch_valid_mask"
            )
            if patch_valid is not None:
                patch_valid = torch.as_tensor(
                    patch_valid,
                    device=score_mid.device,
                    dtype=score_mid.dtype,
                )
                if tuple(patch_valid.shape) != tuple(score_mid.shape[:2]):
                    raise ValueError(
                        "spatial patch validity must align with robot-frontier pairs"
                    )
                for name in (
                    "score",
                    "opportunity",
                    "travel",
                    "comm",
                    "reachability_logit",
                    "detour_log_scale",
                ):
                    value = world_attention_outputs[name]
                    gate = patch_valid.reshape(
                        *patch_valid.shape,
                        *((1,) * (value.dim() - patch_valid.dim())),
                    )
                    world_attention_outputs[name] = value * gate
            world_score_residual = world_attention_outputs["score"]
            world_opportunity_residual = world_attention_outputs[
                "opportunity"
            ]
            if self.world_opportunity_fraction_calibrator_enabled:
                if self.world_opportunity_fraction_semantic_only:
                    outcome_index = WORLD_ATTENTION_OUTCOME_NAMES.index(
                        "opportunity"
                    )
                    modality_contributions = world_attention_outputs[
                        "outcome_modality_contributions"
                    ][..., outcome_index, :, :]
                    semantic_evidence = modality_contributions[
                        ..., 1:, :
                    ].sum(dim=-2)
                    world_opportunity_residual = (
                        self.pair_conditioned_world_attention.representation_residual_scale
                        * self.pair_conditioned_world_attention.representation_projections[
                            "opportunity"
                        ](semantic_evidence)
                    )
                    if patch_valid is not None:
                        world_opportunity_residual = (
                            world_opportunity_residual
                            * patch_valid.unsqueeze(-1).to(
                                dtype=world_opportunity_residual.dtype
                            )
                        )
                    world_attention_outputs[
                        "opportunity_fraction_semantic_residual"
                    ] = world_opportunity_residual
                residual_bound = (
                    self.world_opportunity_fraction_residual_bound
                )
                world_opportunity_residual = residual_bound * torch.tanh(
                    world_opportunity_residual / residual_bound
                )
                if self.world_opportunity_fraction_row_centered:
                    if patch_valid is None:
                        valid_gate = torch.ones_like(
                            world_opportunity_residual[..., :1]
                        )
                    else:
                        valid_gate = patch_valid.unsqueeze(-1).to(
                            dtype=world_opportunity_residual.dtype
                        )
                    for mask_name, candidate_mask in (
                        ("frontier_mask", frontier_mask),
                        ("private_reference_mask", private_reference_mask),
                    ):
                        if candidate_mask is None:
                            continue
                        candidate_mask = torch.as_tensor(
                            candidate_mask,
                            device=world_opportunity_residual.device,
                            dtype=torch.bool,
                        )
                        if candidate_mask.dim() == 1:
                            candidate_mask = candidate_mask.unsqueeze(0).expand(
                                world_opportunity_residual.size(0), -1
                            )
                        if tuple(candidate_mask.shape) != tuple(
                            world_opportunity_residual.shape[:2]
                        ):
                            raise ValueError(
                                f"{mask_name} must match Opportunity residual "
                                "shape [N,M]"
                            )
                        valid_gate = valid_gate * candidate_mask.unsqueeze(
                            -1
                        ).to(dtype=valid_gate.dtype)
                    valid_count = valid_gate.sum(
                        dim=1, keepdim=True
                    ).clamp_min(1.0)
                    row_mean = (
                        world_opportunity_residual * valid_gate
                    ).sum(dim=1, keepdim=True) / valid_count
                    world_opportunity_residual = (
                        world_opportunity_residual - row_mean
                    ) * valid_gate
                    maximum = world_opportunity_residual.abs().amax(
                        dim=1, keepdim=True
                    )
                    scale = torch.clamp(
                        residual_bound
                        / maximum.clamp_min(
                            torch.finfo(maximum.dtype).tiny
                        ),
                        max=1.0,
                    )
                    world_opportunity_residual = (
                        world_opportunity_residual * scale
                    )
                world_attention_outputs[
                    "opportunity_fraction_effective_residual"
                ] = world_opportunity_residual
                world_attention_outputs[
                    "opportunity_fraction_valid_mask"
                ] = valid_gate.squeeze(-1) if (
                    self.world_opportunity_fraction_row_centered
                ) else (
                    patch_valid
                    if patch_valid is not None
                    else torch.ones_like(
                        world_opportunity_residual[..., 0]
                    )
                )
            if self.world_opportunity_fraction_calibrator_enabled:
                # The transition-pocket calibrator is label-only.  Keep its
                # semantic residual out of the Opportunity-driven discovery
                # fusion below, which is already part of the public score
                # path.  The calibrated representation is consumed only by
                # the bounded fraction readout after ordinary aux emission.
                fraction_opportunity_score_mid = (
                    opportunity_score_mid + world_opportunity_residual
                )
            else:
                opportunity_score_mid = (
                    opportunity_score_mid + world_opportunity_residual
                )
            travel_score_mid = score_mid + world_attention_outputs["travel"]
            comm_score_mid = score_mid + world_attention_outputs["comm"]

            physical_reachability = spatial_completion_outputs[
                "reachability_logit"
            ]
            physical_detour = spatial_completion_outputs["detour_delta"]
            spatial_completion_outputs[
                "physical_reachability_logit"
            ] = physical_reachability
            spatial_completion_outputs[
                "physical_detour_delta"
            ] = physical_detour
            reachability_residual = world_attention_outputs[
                "reachability_logit"
            ]
            detour_log_scale = world_attention_outputs["detour_log_scale"]
            fused_reachability = physical_reachability + reachability_residual
            fused_detour = physical_detour * torch.exp(detour_log_scale)
            spatial_completion_outputs.update(
                {
                    "reachability_logit": fused_reachability,
                    "reachability_probability": torch.sigmoid(
                        fused_reachability
                    ),
                    "viability_probability": torch.sigmoid(
                        fused_reachability
                    ),
                    "detour_delta": fused_detour,
                    "world_reachability_logit_residual": reachability_residual,
                    "world_detour_log_scale": detour_log_scale,
                }
            )
        if self.spatial_completion_consequence_fusion_enabled:
            # The old implementation fused completion only into ScoreHead;
            # Gain/Opportunity continued to read the pre-completion score_mid.
            # This opt-in ordering makes physical completion evidence supervise
            # and condition Opportunity before its discovery field is fused.
            if self.discovery_score_fusion is not None:
                gain_patch_features = self._prepare_gain_patch_features(
                    history_data,
                    opportunity_score_mid,
                )
                if self.aux_delta_opportunity_head.team_context_input:
                    gain_team_context = gain_team_context_features(
                        graph_data,
                        history_data,
                        int(opportunity_score_mid.size(0)),
                        int(opportunity_score_mid.size(1)),
                        device=opportunity_score_mid.device,
                        dtype=opportunity_score_mid.dtype,
                    )
                if (
                    gain_visibility_features is None
                    and self.aux_delta_opportunity_head
                    .fraction_residual_path_context_input
                ):
                    gain_visibility_features = _history_pair_geometry(
                        history_data,
                        "gain_path_visibility",
                        opportunity_score_mid,
                        self.aux_delta_opportunity_head
                        .fraction_residual_path_context_dim,
                        allow_frontier_only=False,
                    )
                prefetched_gain_prediction = (
                    self.aux_delta_opportunity_head.forward_with_discovery(
                        opportunity_score_mid,
                        visibility_features=gain_visibility_features,
                        patch_features=gain_patch_features,
                        team_context_features=gain_team_context,
                        valid_mask=opportunity_valid_mask,
                        physical_upper_bound=gain_physical_upper_bound,
                        patch_input_valid=gain_patch_input_valid,
                    )
                )
                _, discovery_logits = prefetched_gain_prediction
                if discovery_logits is None:
                    raise RuntimeError(
                        "discovery score fusion did not receive a discovery field"
                    )
                score_head_input, discovery_score_evidence = (
                    self.discovery_score_fusion(
                        opportunity_score_mid,
                        discovery_logits,
                        gain_patch_features,
                        eligible_channel=(
                            self.aux_delta_opportunity_head.patch_eligible_channel
                        ),
                        pooling_scale=(
                            self.aux_delta_opportunity_head.patch_pooling_scale
                        ),
                        physical_upper_bound=gain_physical_upper_bound,
                        patch_input_valid=gain_patch_input_valid,
                        patch_resolution_m=(
                            self.aux_delta_opportunity_head.patch_resolution_m
                        ),
                    )
                )
        if self.pair_conditioned_world_attention is not None:
            # Score has its own gate and is added after the Opportunity-driven
            # discovery fusion, so neither outcome silently overwrites the
            # other one's residual.
            score_head_input = score_head_input + world_score_residual
        semantic_opportunity_delta = score_mid.new_zeros(score_mid.shape[:2])
        if self.semantic_opportunity_delta_enabled:
            if spatial_completion_outputs is not None:
                raw_semantic_delta = spatial_completion_outputs.get(
                    "semantic_opportunity_delta"
                )
                if raw_semantic_delta is None:
                    raise RuntimeError(
                        "enabled semantic Opportunity delta was not emitted"
                    )
                semantic_opportunity_delta = raw_semantic_delta.to(
                    device=score_mid.device, dtype=score_mid.dtype
                )
                if tuple(semantic_opportunity_delta.shape) != tuple(
                    score_mid.shape[:2]
                ):
                    raise ValueError(
                        "semantic Opportunity delta must align with robot-frontier pairs"
                    )
        # In decomposed mode the implicit base is deliberately restricted to
        # the original graph/history/frontier representation.  Discovery,
        # completion and the independent world-score projection may still
        # condition supervised outcome heads, but none can bypass the five
        # named contributions into the public Hungarian score.
        public_base_input = (
            score_mid
            if (
                self.outcome_decomposed_score_enabled
                or self.consequence_score_fusion_enabled
                or self.consequence_conditioned_score_head_enabled
            )
            else score_head_input
        )
        scores = self.score_head(public_base_input)  # [N, M]
        neutral_base_residual = None
        if self.consequence_neutral_base_adapter is not None:
            neutral_base_residual = self.consequence_neutral_base_adapter(
                score_mid
            )
            scores = scores + neutral_base_residual
        semantic_score_delta = scores.new_zeros(scores.shape)
        if self.semantic_score_delta_enabled:
            # Reuse the supervised, zero-initialized semantic Opportunity
            # residual as a direct public-frontier ranking residual.  This is
            # opt-in and state-dict compatible: an old/feature checkpoint has
            # an exactly zero projection, while g_sem=0 and mask-only inputs
            # remain exact score bypasses.  The fixed scale keeps the two loss
            # domains explicit without adding an unanchored parameter.
            semantic_score_delta = (
                self.semantic_score_delta_scale * semantic_opportunity_delta
            )
            scores = scores + semantic_score_delta
        private_scores = None
        if self.private_score_head is not None:
            private_type, locked_features = self._prepare_private_inputs(
                history_data,
                num_robots=int(temporal_context.shape[0]),
                device=temporal_context.device,
                dtype=temporal_context.dtype,
            )
            private_scores = self.private_score_head(
                temporal_context,
                private_type,
                locked_features,
            )

        direct_pair_features = None
        comm_direct_pair = (
            self.aux_comm_residual_head is not None
            and self.aux_comm_residual_head.direct_pair_input
        )
        if compute_aux and (
            self.aux_delta_opportunity_head.direct_pair_input or comm_direct_pair
        ):
            if aux_pair_features is None:
                raise ValueError(
                    "direct-pair consequence head requires auxiliary pair features"
                )
            frontier_raw = graph_data["frontier"].x.to(
                device=score_mid.device,
                dtype=score_mid.dtype,
            )
            if frontier_raw.dim() != 2 or frontier_raw.size(0) != score_mid.size(1):
                raise ValueError(
                    "frontier raw features must match score_mid frontier dimension"
                )
            expanded_frontier = frontier_raw.unsqueeze(0).expand(
                score_mid.size(0),
                -1,
                -1,
            )
            direct_pair_features = torch.cat(
                (expanded_frontier, aux_pair_features),
                dim=-1,
            )
        if compute_aux and self.aux_delta_opportunity_head.direct_pair_input:
            assert direct_pair_features is not None
            if direct_pair_features.size(-1) != self.aux_delta_opportunity_head.direct_pair_dim:
                raise ValueError(
                    "direct opportunity feature width does not match config: "
                    f"{direct_pair_features.size(-1)} != "
                    f"{self.aux_delta_opportunity_head.direct_pair_dim}"
                )
        if compute_aux and comm_direct_pair:
            assert direct_pair_features is not None
            assert self.aux_comm_residual_head is not None
            if direct_pair_features.size(-1) != self.aux_comm_residual_head.direct_pair_dim:
                raise ValueError(
                    "direct communication feature width does not match config: "
                    f"{direct_pair_features.size(-1)} != "
                    f"{self.aux_comm_residual_head.direct_pair_dim}"
                )

        gain_geometry_features = None
        if compute_aux and self.aux_delta_opportunity_head.geometry_input:
            gain_geometry_features = _history_pair_geometry(
                history_data,
                "frontier_gain_geometry",
                score_mid,
                self.aux_delta_opportunity_head.geometry_dim,
                allow_frontier_only=True,
            )
        if gain_visibility_features is None and compute_aux and (
            self.aux_delta_opportunity_head.visibility_input
            or self.aux_delta_opportunity_head.fraction_residual_path_context_input
        ):
            gain_visibility_features = _history_pair_geometry(
                history_data,
                "gain_path_visibility",
                score_mid,
                (
                    self.aux_delta_opportunity_head.visibility_dim
                    if self.aux_delta_opportunity_head.visibility_input
                    else self.aux_delta_opportunity_head.
                    fraction_residual_path_context_dim
                ),
                allow_frontier_only=False,
            )
        if (
            gain_patch_features is None
            and compute_aux
            and self.aux_delta_opportunity_head.patch_input
        ):
            gain_patch_features = self._prepare_gain_patch_features(
                history_data,
                score_mid,
            )
            (
                gain_physical_upper_bound,
                gain_patch_input_valid,
            ) = self._prepare_gain_physical_contract(
                history_data,
                gain_patch_features,
                score_mid,
            )
        if (
            gain_team_context is None
            and compute_aux
            and self.aux_delta_opportunity_head.team_context_input
        ):
            gain_team_context = gain_team_context_features(
                graph_data,
                history_data,
                int(score_mid.size(0)),
                int(score_mid.size(1)),
                device=score_mid.device,
                dtype=score_mid.dtype,
            )
        comm_geometry_features = None
        if (
            compute_aux
            and self.aux_comm_residual_head is not None
            and self.aux_comm_residual_head.geometry_input
        ):
            comm_geometry_features = _history_pair_geometry(
                history_data,
                "comm_path_geometry",
                score_mid,
                self.aux_comm_residual_head.geometry_dim,
                allow_frontier_only=False,
            )

        # Physical-only explicit identity validation is intentionally delayed
        # until the public score shape is known.  Do not feed the identity into
        # the shared aux pair projection: that would alter Base/Coverage/
        # Travel/Comm tensors and invalidate the isolated Switching ablation.
        if self.physical_switch_explicit_public_keep_identity:
            if self.aux_physical_switch_head is not None:
                if public_keep_identity is None:
                    raise ValueError(
                        "explicit Physical Switch scorer requires public_keep_identity"
                    )
                if physical_switch_action_mask is None:
                    public_keep_identity = validate_public_keep_identity(
                        public_keep_identity,
                        expected_shape=tuple(scores.shape),
                    )
                    physical_switch_action_mask = (
                        public_keep_identity.action_mask
                    )
                else:
                    public_keep_identity = validate_public_keep_identity(
                        public_keep_identity,
                        action_mask=physical_switch_action_mask,
                        expected_shape=tuple(scores.shape),
                    )
                physical_switch_action_mask = public_keep_identity.action_mask.to(
                    device=scores.device, dtype=torch.bool
                )
        elif public_keep_identity is not None or physical_switch_action_mask is not None:
            raise ValueError(
                "public KEEP identity inputs require the explicit Physical Switch contract"
            )

        physical_switch_inputs = None
        if compute_aux and self.aux_physical_switch_head is not None:
            physical_gain_geometry = _history_pair_geometry(
                history_data,
                "frontier_gain_geometry",
                score_mid,
                8,
                allow_frontier_only=True,
            )
            physical_comm_geometry = _history_pair_geometry(
                history_data,
                "comm_path_geometry",
                score_mid,
                8,
                allow_frontier_only=False,
            )
            if not isinstance(history_data, dict):
                raise ValueError(
                    "active physical_switch head requires decision-time history_data"
                )
            if history_data.get(TRAVEL_COST_ASTAR_HISTORY_KEY) is None:
                raise ValueError(
                    "active physical_switch head requires "
                    f"history_data.{TRAVEL_COST_ASTAR_HISTORY_KEY}"
                )
            if history_data.get("comm_rule_risk") is None:
                raise ValueError(
                    "active physical_switch head requires history_data.comm_rule_risk"
                )
            analytic_cost = torch.as_tensor(
                history_data[TRAVEL_COST_ASTAR_HISTORY_KEY],
                device=score_mid.device,
                dtype=score_mid.dtype,
            )
            comm_rule = torch.as_tensor(
                history_data["comm_rule_risk"],
                device=score_mid.device,
                dtype=score_mid.dtype,
            )
            for name, value in (
                (TRAVEL_COST_ASTAR_HISTORY_KEY, analytic_cost),
                ("comm_rule_risk", comm_rule),
            ):
                if tuple(value.shape) != tuple(scores.shape):
                    raise ValueError(
                        f"history_data.{name} must match score shape "
                        f"{tuple(scores.shape)}, got {tuple(value.shape)}"
                    )
            switch_features = switch_semantic_features(
                graph_data,
                history_data,
                int(scores.shape[0]),
                int(scores.shape[1]),
                device=scores.device,
                dtype=scores.dtype,
            )
            if self.physical_switch_explicit_public_keep_identity:
                assert public_keep_identity is not None
                # Identity is authoritative for the first two controls.  The
                # third switch feature (dwell time) remains the historical
                # decision-time history scalar and is not an identity claim.
                physical_same = public_keep_identity.public_same_mask.to(
                    device=scores.device, dtype=scores.dtype
                )
                physical_locked = public_keep_identity.locked_target_present.to(
                    device=scores.device, dtype=scores.dtype
                )
                physical_locked_matrix = physical_locked.unsqueeze(1).expand_as(
                    physical_same
                )
            else:
                physical_same = switch_features[..., 0]
                physical_locked_matrix = switch_features[..., 1]
            physical_evidence = torch.cat(
                (
                    physical_gain_geometry,
                    physical_comm_geometry,
                    (analytic_cost / self.physical_switch_travel_input_scale_m).unsqueeze(-1),
                    comm_rule.unsqueeze(-1),
                ),
                dim=-1,
            )
            if physical_evidence.size(-1) != self.aux_physical_switch_head.evidence_dim:
                raise ValueError(
                    "physical switch evidence width does not match config: "
                    f"{physical_evidence.size(-1)} != "
                    f"{self.aux_physical_switch_head.evidence_dim}"
                )
            expert_outcomes = None
            if self.aux_physical_switch_head.expert_input:
                if self.physical_switch_expert_sidecar_input:
                    sidecar = history_data.get(
                        "validated_consequence_expert_levels"
                    )
                    if sidecar is None:
                        raise ValueError(
                            "physical Switch expert sidecar mode requires "
                            "history_data.validated_consequence_expert_levels"
                        )
                    expert_outcomes = torch.as_tensor(
                        sidecar,
                        device=score_mid.device,
                        dtype=score_mid.dtype,
                    )
                    expected_experts = (*scores.shape, 3)
                    if tuple(expert_outcomes.shape) != expected_experts:
                        raise ValueError(
                            "validated consequence expert levels must be "
                            f"{expected_experts}, got {tuple(expert_outcomes.shape)}"
                        )
                    if not bool(torch.isfinite(expert_outcomes).all()):
                        raise ValueError(
                            "validated consequence expert levels must be finite"
                        )
                    expert_outcomes = expert_outcomes.detach()
                else:
                    assert self.aux_comm_residual_head is not None
                    assert self.aux_travel_cost_residual_head is not None
                    gain_level = self.aux_delta_opportunity_head(
                        opportunity_score_mid,
                        direct_pair_features,
                        gain_geometry_features,
                        gain_visibility_features,
                        gain_patch_features,
                        gain_team_context,
                        opportunity_valid_mask,
                        gain_physical_upper_bound,
                        gain_patch_input_valid,
                    )
                    if self.semantic_opportunity_delta_fusion_enabled:
                        gain_level = gain_level + semantic_opportunity_delta
                    if self.aux_delta_opportunity_head.target_transform == "signed_sqrt":
                        gain_level = torch.sign(gain_level) * gain_level.abs().square()
                    elif self.aux_delta_opportunity_head.target_transform not in {
                        "none",
                        "identity",
                    }:
                        raise ValueError(
                            "physical switch expert input does not support Gain "
                            f"transform {self.aux_delta_opportunity_head.target_transform!r}"
                        )
                    eps = 1.0e-4
                    bounded_rule = comm_rule.clamp(eps, 1.0 - eps)
                    raw_rule_logit = torch.log(bounded_rule) - torch.log1p(
                        -bounded_rule
                    )
                    rule_logit = (
                        self.comm_rule_logit_scale * raw_rule_logit
                        + self.comm_rule_logit_bias
                    )
                    comm_level = torch.sigmoid(
                        rule_logit
                        + self.aux_comm_residual_head(
                            comm_score_mid,
                            rule_logit,
                            direct_pair_features,
                            comm_geometry_features,
                        )
                    )
                    travel_level = torch.clamp_min(
                        analytic_cost
                        + self.aux_travel_cost_residual_head(
                            travel_score_mid,
                            analytic_cost,
                        ),
                        0.0,
                    )
                    # Validated experts are immutable evidence for Switch.  The
                    # Switch loss cannot back-propagate into any accepted head.
                    expert_outcomes = torch.stack(
                        (
                            gain_level.detach(),
                            travel_level.detach(),
                            comm_level.detach(),
                        ),
                        dim=-1,
                    )
            physical_switch_inputs = (
                physical_evidence,
                physical_same,
                physical_locked_matrix,
                switch_features[..., 2],
                expert_outcomes,
            )

        # 7. Auxiliary heads. The absent-key branch is intentionally the
        # legacy expression and call order for bit-exact existing configs.
        if not compute_aux:
            aux_predictions = {}
        elif not self.active_aux_heads_configured:
            gain_has_logits, gain_positive_value = self.aux_delta_opportunity_hurdle_head(
                opportunity_score_mid
            )
            gain_has_prob = torch.sigmoid(gain_has_logits)
            gain_hurdle_output = gain_has_prob * gain_positive_value
            after_arrival_has_logits, after_arrival_positive_value = self.aux_better_frontier_after_arrival_margin_k_hurdle_head(score_mid)
            after_arrival_prob = torch.sigmoid(after_arrival_has_logits)
            after_arrival_hurdle_output = after_arrival_prob * after_arrival_positive_value
            aux_predictions = {
                "has_exploration_event": self.aux_exploration_head(score_mid),
                "delta_frontier_opportunity": gain_hurdle_output,
                "delta_frontier_opportunity_raw": (
                    self.aux_delta_opportunity_head(
                        opportunity_score_mid,
                        direct_pair_features,
                        gain_geometry_features,
                        gain_visibility_features,
                        gain_patch_features,
                        gain_team_context,
                        opportunity_valid_mask,
                        gain_physical_upper_bound,
                        gain_patch_input_valid,
                    )
                    if prefetched_gain_prediction is None
                    else prefetched_gain_prediction[0]
                ),
                "delta_frontier_opportunity_has_gain_logits": gain_has_logits,
                "delta_frontier_opportunity_positive": gain_positive_value,
                "target_frontier_valid_t1": self.aux_target_valid_head(score_mid),
                "energy_used_wh": self.aux_energy_head(score_mid),
                "compute_delay_ms": self.aux_compute_head(score_mid),
                "comm_risk": self.aux_comm_risk_head(comm_score_mid),
                "remaining_distance": self.aux_remaining_distance_head(score_mid),
                "remaining_distance_if_not_cleared": self.aux_remaining_distance_positive_head(score_mid),
                "better_frontier_before_arrival_margin_k": self.aux_better_frontier_before_arrival_margin_k_head(score_mid),
                "better_frontier_after_arrival_margin_k": after_arrival_hurdle_output,
                "after_arrival_better_found_k_logits": after_arrival_has_logits,
                "better_frontier_after_arrival_margin_positive": after_arrival_positive_value,
                "after_arrival_better_bucket_k_logits": self.aux_after_arrival_better_bucket_k_head(score_mid),
                "switch_regret": self.aux_switch_regret_head(score_mid),
                "future_executed_path_length": self.aux_path_length_head(travel_score_mid).squeeze(-1),
            }
        else:
            active = set(self.active_aux_heads)
            aux_predictions = {}
            if "event" in active:
                aux_predictions["has_exploration_event"] = self.aux_exploration_head(score_mid)
            if "opportunity" in active:
                gain_has_logits, gain_positive_value = self.aux_delta_opportunity_hurdle_head(
                    opportunity_score_mid
                )
                if prefetched_gain_prediction is None:
                    gain_raw, gain_discovery_logits = (
                        self.aux_delta_opportunity_head.forward_with_discovery(
                            opportunity_score_mid,
                            direct_pair_features,
                            gain_geometry_features,
                            gain_visibility_features,
                            gain_patch_features,
                            gain_team_context,
                            opportunity_valid_mask,
                            gain_physical_upper_bound,
                            gain_patch_input_valid,
                        )
                    )
                else:
                    gain_raw, gain_discovery_logits = prefetched_gain_prediction
                aux_predictions.update(
                    {
                        "delta_frontier_opportunity": torch.sigmoid(gain_has_logits) * gain_positive_value,
                        "delta_frontier_opportunity_raw": gain_raw,
                        "delta_frontier_opportunity_has_gain_logits": gain_has_logits,
                        "delta_frontier_opportunity_positive": gain_positive_value,
                    }
                )
                if gain_discovery_logits is not None:
                    aux_predictions[
                        "delta_frontier_opportunity_discovery_logits"
                    ] = gain_discovery_logits
            if "valid" in active:
                aux_predictions["target_frontier_valid_t1"] = self.aux_target_valid_head(score_mid)
            if "energy" in active:
                aux_predictions["energy_used_wh"] = self.aux_energy_head(score_mid)
            if "compute" in active:
                aux_predictions["compute_delay_ms"] = self.aux_compute_head(score_mid)
            if "comm" in active:
                aux_predictions["comm_risk"] = self.aux_comm_risk_head(comm_score_mid)
            if "comm_residual" in active:
                if self.aux_comm_residual_head is None:
                    raise RuntimeError("active comm_residual head was not constructed")
                comm_rule = analytic_comm_risk_from_graph(graph_data).to(
                    device=score_mid.device,
                    dtype=score_mid.dtype,
                )
                if isinstance(history_data, dict) and history_data.get("comm_rule_risk") is not None:
                    supplied_rule = torch.as_tensor(
                        history_data["comm_rule_risk"],
                        device=score_mid.device,
                        dtype=score_mid.dtype,
                    )
                    if tuple(supplied_rule.shape) != tuple(scores.shape):
                        raise ValueError(
                            "history_data.comm_rule_risk must match score shape "
                            f"{tuple(scores.shape)}, got {tuple(supplied_rule.shape)}"
                        )
                    comm_rule = supplied_rule
                eps = 1.0e-4
                bounded_rule = comm_rule.clamp(eps, 1.0 - eps)
                raw_rule_logit = torch.log(bounded_rule) - torch.log1p(-bounded_rule)
                rule_logit = (
                    self.comm_rule_logit_scale * raw_rule_logit
                    + self.comm_rule_logit_bias
                )
                comm_residual = self.aux_comm_residual_head(
                    comm_score_mid,
                    rule_logit,
                    direct_pair_features,
                    comm_geometry_features,
                )
                comm_base = torch.sigmoid(rule_logit)
                aux_predictions.update(
                    {
                        "comm_risk": torch.sigmoid(rule_logit + comm_residual),
                        "comm_risk_rule": comm_rule,
                        "comm_risk_base": comm_base,
                        "comm_risk_residual": comm_residual,
                    }
                )
            if "travel_cost_residual" in active:
                if self.aux_travel_cost_residual_head is None:
                    raise RuntimeError("active travel_cost_residual head was not constructed")
                if not isinstance(history_data, dict) or history_data.get(
                    TRAVEL_COST_ASTAR_HISTORY_KEY
                ) is None:
                    raise ValueError(
                        "active travel_cost_residual head requires "
                        f"history_data.{TRAVEL_COST_ASTAR_HISTORY_KEY}"
                    )
                analytic_cost = torch.as_tensor(
                    history_data[TRAVEL_COST_ASTAR_HISTORY_KEY],
                    device=score_mid.device,
                    dtype=score_mid.dtype,
                )
                if tuple(analytic_cost.shape) != tuple(scores.shape):
                    raise ValueError(
                        f"history_data.{TRAVEL_COST_ASTAR_HISTORY_KEY} must match "
                        f"score shape {tuple(scores.shape)}, got {tuple(analytic_cost.shape)}"
                    )
                cost_residual = self.aux_travel_cost_residual_head(
                    travel_score_mid,
                    analytic_cost,
                )
                aux_predictions.update(
                    {
                        "future_executed_path_length": torch.clamp_min(
                            analytic_cost + cost_residual,
                            0.0,
                        ),
                        "travel_cost_astar_m": analytic_cost,
                        "travel_cost_residual_m": cost_residual,
                    }
                )
            if "remaining" in active:
                aux_predictions["remaining_distance"] = self.aux_remaining_distance_head(score_mid)
                aux_predictions["remaining_distance_if_not_cleared"] = self.aux_remaining_distance_positive_head(score_mid)
            if "before_arrival_margin" in active:
                aux_predictions["better_frontier_before_arrival_margin_k"] = self.aux_better_frontier_before_arrival_margin_k_head(score_mid)
            if "after_arrival" in active:
                after_logits, after_positive = self.aux_better_frontier_after_arrival_margin_k_hurdle_head(score_mid)
                aux_predictions.update(
                    {
                        "better_frontier_after_arrival_margin_k": torch.sigmoid(after_logits) * after_positive,
                        "after_arrival_better_found_k_logits": after_logits,
                        "better_frontier_after_arrival_margin_positive": after_positive,
                        "after_arrival_better_bucket_k_logits": self.aux_after_arrival_better_bucket_k_head(score_mid),
                    }
                )
            if "switch" in active:
                aux_predictions["switch_regret"] = self.aux_switch_regret_head(score_mid)
            if "switch_advantage" in active:
                if self.aux_switch_advantage_head is None:
                    raise RuntimeError("active switch_advantage head was not constructed")
                switch_correction = self.aux_switch_advantage_head(score_mid)
                if self.switch_advantage_residual_to_score_diff:
                    switch_features = switch_semantic_features(
                        graph_data,
                        history_data if isinstance(history_data, dict) else None,
                        int(scores.shape[0]),
                        int(scores.shape[1]),
                        device=scores.device,
                        dtype=scores.dtype,
                    )
                    same = switch_features[..., 0] > 0.5
                    row_has_lock = same.any(dim=1, keepdim=True)
                    same_f = same.to(dtype=scores.dtype)
                    locked_score = (scores * same_f).sum(dim=1, keepdim=True)
                    locked_correction = (switch_correction * same_f).sum(
                        dim=1,
                        keepdim=True,
                    )
                    raw_advantage = (
                        scores
                        - locked_score
                        + switch_correction
                        - locked_correction
                    )
                    raw_advantage = torch.where(
                        row_has_lock,
                        raw_advantage,
                        switch_correction,
                    )
                    aux_predictions["switch_advantage"] = (
                        raw_advantage / self.switch_advantage_scale
                    )
                else:
                    aux_predictions["switch_advantage"] = switch_correction
            if "physical_switch" in active:
                if self.aux_physical_switch_head is None:
                    raise RuntimeError("active physical_switch head was not constructed")
                if physical_switch_inputs is None:
                    raise RuntimeError("active physical_switch inputs were not constructed")
                physical = self.aux_physical_switch_head(
                    score_mid,
                    *physical_switch_inputs,
                    public_keep_identity=public_keep_identity,
                    physical_switch_action_mask=physical_switch_action_mask,
                )
                deltas = physical["deltas"]
                component_outputs = (
                    "physical_switch_local_gain_delta_m2",
                    "physical_switch_travel_cost_delta_m",
                    "physical_switch_comm_risk_delta",
                    "physical_switch_progress_rate_delta",
                    "physical_switch_remaining_distance_delta_m",
                )
                aux_predictions.update(
                    {
                        "physical_switch_deltas": deltas,
                        "physical_switch_risk": physical["risk"],
                        "physical_switch_risk_logits": physical["risk_logits"],
                        "physical_switch_uncalibrated_risk": physical[
                            "uncalibrated_risk"
                        ],
                        "physical_switch_uncalibrated_risk_logits": physical[
                            "uncalibrated_risk_logits"
                        ],
                        "physical_switch_available_mask": physical["available_mask"],
                        "physical_switch_required_mask": physical[
                            "switch_required_mask"
                        ],
                        **{
                            name: deltas[..., index]
                            for index, name in enumerate(component_outputs)
                        },
                    }
                )
                for identity_key in (
                    "public_keep_index",
                    "public_same_mask",
                    "locked_target_present",
                    "physical_switch_action_mask",
                    "public_keep_input_contract",
                    "physical_switch_keep_match_contract",
                    "public_keep_identity_schema",
                    "public_keep_identity_provenance",
                ):
                    if identity_key in physical:
                        aux_predictions[identity_key] = physical[identity_key]
                if physical.get("risk_calibration_contract") is not None:
                    aux_predictions[
                        "physical_switch_risk_calibration_contract"
                    ] = physical["risk_calibration_contract"]
                if physical.get("profile_calibration_contract") is not None:
                    aux_predictions[
                        "physical_switch_profile_calibration_contract"
                    ] = physical["profile_calibration_contract"]
                if physical.get("adverse_logits") is not None:
                    aux_predictions["physical_switch_adverse_logits"] = physical[
                        "adverse_logits"
                    ]
                    aux_predictions[
                        "physical_switch_adverse_probabilities"
                    ] = physical["adverse_probabilities"]
                if physical.get("expert_deltas") is not None:
                    aux_predictions["physical_switch_expert_deltas"] = physical[
                        "expert_deltas"
                    ]
            if "path_length" in active:
                aux_predictions["future_executed_path_length"] = self.aux_path_length_head(travel_score_mid).squeeze(-1)

        if (
            compute_aux
            and self.aux_delta_opportunity_head.row_comparison_calibrator
            is not None
            and "delta_frontier_opportunity_raw" in aux_predictions
        ):
            aux_predictions["opportunity_row_calibration_contract"] = (
                self.aux_delta_opportunity_head.row_comparison_calibrator.contract()
            )
        if (
            compute_aux
            and self.aux_delta_opportunity_head.fraction_residual_calibrator
            is not None
        ):
            aux_predictions["opportunity_fraction_residual_contract"] = (
                self.aux_delta_opportunity_head
                .fraction_residual_calibrator.contract()
            )

        if compute_aux and self.world_opportunity_fraction_calibrator_enabled:
            if world_attention_outputs is None:
                raise RuntimeError(
                    "world Opportunity fraction calibrator requires evaluated "
                    "world attention"
                )
            if "delta_frontier_opportunity_raw" not in aux_predictions:
                raise RuntimeError(
                    "world Opportunity fraction calibrator requires an emitted "
                    "Opportunity prediction"
                )
            if fraction_opportunity_score_mid is None:
                raise RuntimeError(
                    "world Opportunity fraction calibrator did not prepare "
                    "its auxiliary-only representation"
                )
            # The patch head predicts opened area in m² and its frozen,
            # zero-initialized output convolution blocks all gradients back to
            # world attention.  The transition target is instead a bounded
            # pocket-open fraction.  Reuse the inherited non-zero tabular head
            # as a frozen geometry baseline, then learn only the bounded world
            # representation residual upstream of it.
            fraction_logit = self.aux_delta_opportunity_head._forward_tabular(
                fraction_opportunity_score_mid,
                direct_pair_features,
                gain_geometry_features,
                gain_visibility_features,
            )
            fraction_logit = (
                self.world_opportunity_fraction_logit_scale * fraction_logit
                + self.world_opportunity_fraction_logit_bias
            )
            fraction_prediction = torch.sigmoid(fraction_logit)
            aux_predictions["delta_frontier_opportunity_raw"] = (
                fraction_prediction
            )
            aux_predictions["delta_frontier_opportunity"] = (
                fraction_prediction
            )
            aux_predictions["world_opportunity_fraction_logit"] = (
                fraction_logit
            )

        if compute_aux and self.role_local_semantic_rank_enabled:
            if self.role_local_semantic_rank_head is None:
                raise RuntimeError(
                    "enabled role-local semantic rank head was not constructed"
                )
            if (
                role_local_semantic_features is None
                or role_local_semantic_valid_mask is None
            ):
                raise RuntimeError(
                    "role-local semantic rank inputs were not prepared"
                )
            if "delta_frontier_opportunity_raw" not in aux_predictions:
                raise RuntimeError(
                    "role-local semantic rank requires an emitted Opportunity "
                    "prediction"
                )
            semantic_rank = self.role_local_semantic_rank_head(
                role_local_semantic_features,
                role_local_semantic_valid_mask,
            )
            baseline_fraction_logit = (
                self.aux_delta_opportunity_head._forward_tabular(
                    opportunity_score_mid,
                    direct_pair_features,
                    gain_geometry_features,
                    gain_visibility_features,
                ).detach()
            )
            fraction_logit = (
                baseline_fraction_logit
                + semantic_rank.effective_residual
            )
            fraction_prediction = torch.sigmoid(fraction_logit)
            aux_predictions["delta_frontier_opportunity_raw"] = (
                fraction_prediction
            )
            aux_predictions["delta_frontier_opportunity"] = (
                fraction_prediction
            )
            # Ranking is invariant under sigmoid, but differentiating the
            # RankNet term through a saturated frozen fraction baseline can
            # suppress the only trainable 48-weight residual by two orders of
            # magnitude.  Keep bounded-fraction regression/output unchanged
            # while exposing the equivalent pre-sigmoid ordering score.
            aux_predictions["delta_frontier_opportunity_rank_score"] = (
                fraction_logit
            )
            aux_predictions["role_local_semantic_rank_residual"] = (
                semantic_rank.effective_residual
            )
            role_local_semantic_rank_outputs = {
                "features": semantic_rank.features,
                "raw_residual": semantic_rank.raw_residual,
                "effective_residual": semantic_rank.effective_residual,
                "valid_mask": semantic_rank.valid_mask,
                "baseline_fraction_logit": baseline_fraction_logit,
                "fraction_logit": fraction_logit,
            }

        if compute_aux and self.semantic_opportunity_delta_fusion_enabled:
            if "delta_frontier_opportunity_raw" not in aux_predictions:
                raise RuntimeError(
                    "semantic Opportunity delta requires an emitted raw Opportunity prediction"
                )
            aux_predictions["delta_frontier_opportunity_raw"] = (
                aux_predictions["delta_frontier_opportunity_raw"]
                + semantic_opportunity_delta
            )
            aux_predictions["semantic_opportunity_delta"] = (
                semantic_opportunity_delta
            )
            if self.semantic_score_delta_enabled:
                aux_predictions["semantic_score_delta"] = semantic_score_delta

        score_decomposition = None
        if self.outcome_decomposed_score is not None:
            required_aux = {
                "delta_frontier_opportunity_raw",
                "future_executed_path_length",
                "comm_risk",
            }
            missing_aux = sorted(required_aux - set(aux_predictions))
            if missing_aux:
                raise RuntimeError(
                    "outcome-decomposed score is missing physical predictions: "
                    + ", ".join(missing_aux)
                )
            if spatial_completion_outputs is None:
                raise RuntimeError(
                    "outcome-decomposed score requires evaluated spatial "
                    "Reachability and Detour"
                )
            for name in ("reachability_probability", "detour_delta"):
                if spatial_completion_outputs.get(name) is None:
                    raise RuntimeError(
                        "outcome-decomposed score is missing spatial outcome "
                        + name
                    )
            opportunity_physical = aux_predictions[
                "delta_frontier_opportunity_raw"
            ]
            opportunity_transform = str(
                self.aux_delta_opportunity_head.target_transform
            ).strip().lower()
            if opportunity_transform == "signed_sqrt":
                opportunity_physical = (
                    torch.sign(opportunity_physical)
                    * opportunity_physical.abs().square()
                )
            elif opportunity_transform not in {"none", "identity"}:
                raise ValueError(
                    "outcome-decomposed score does not support Opportunity "
                    f"transform {opportunity_transform!r}"
                )
            robot_raw = graph_data["robot"].x.to(
                device=scores.device,
                dtype=scores.dtype,
            )
            if int(robot_raw.size(-1)) < int(AUX_RESOURCE_SLICE.stop):
                raise ValueError(
                    "outcome-decomposed score requires the five robot "
                    "resource features"
                )
            robot_resources = robot_raw[: scores.size(0), AUX_RESOURCE_SLICE]
            score_decomposition = self.outcome_decomposed_score(
                scores,
                robot_resources,
                opportunity=opportunity_physical,
                reachability=spatial_completion_outputs[
                    "reachability_probability"
                ],
                detour=spatial_completion_outputs["detour_delta"],
                travel=aux_predictions["future_executed_path_length"],
                comm=aux_predictions["comm_risk"],
            )
            score_decomposition["disabled_direct_score_paths"] = (
                "discovery_score_fusion",
                "spatial_completion_score_readout",
                "world_attention_score_projection",
                "semantic_score_delta",
            )
            scores = score_decomposition["score"]

        if self.consequence_score_fusion is not None:
            required_aux = {
                "delta_frontier_opportunity_raw",
                "future_executed_path_length",
                "comm_risk",
                "physical_switch_risk",
                "physical_switch_available_mask",
            }
            missing_aux = sorted(required_aux - set(aux_predictions))
            if missing_aux:
                raise RuntimeError(
                    "four-consequence score fusion is missing physical "
                    "predictions: " + ", ".join(missing_aux)
                )
            coverage_gain = aux_predictions[
                "delta_frontier_opportunity_raw"
            ]
            opportunity_transform = str(
                self.aux_delta_opportunity_head.target_transform
            ).strip().lower()
            if opportunity_transform == "signed_sqrt":
                coverage_gain = (
                    torch.sign(coverage_gain)
                    * coverage_gain.abs().square()
                )
            elif opportunity_transform not in {"none", "identity"}:
                raise ValueError(
                    "four-consequence score fusion does not support "
                    f"Opportunity transform {opportunity_transform!r}"
                )
            robot_raw = graph_data["robot"].x.to(
                device=scores.device,
                dtype=scores.dtype,
            )
            if int(robot_raw.size(-1)) < int(AUX_RESOURCE_SLICE.stop):
                raise ValueError(
                    "four-consequence score fusion requires the five robot "
                    "resource features"
                )
            robot_resources = robot_raw[: scores.size(0), AUX_RESOURCE_SLICE]
            score_decomposition = self.consequence_score_fusion(
                scores,
                robot_resources,
                coverage_gain=coverage_gain,
                travel_cost=aux_predictions[
                    "future_executed_path_length"
                ],
                communication_risk=aux_predictions["comm_risk"],
                target_switching_risk=aux_predictions[
                    "physical_switch_risk"
                ],
                target_switching_available=aux_predictions[
                    "physical_switch_available_mask"
                ],
            )
            score_decomposition["disabled_direct_score_paths"] = (
                "discovery_score_fusion",
                "spatial_completion_score_readout",
                "world_attention_score_projection",
                "semantic_score_delta",
                "model_external_consequence_rerank",
            )
            scores = score_decomposition["score"]

        if self.consequence_conditioned_score_head is not None:
            required_aux = {
                "delta_frontier_opportunity_raw",
                "future_executed_path_length",
                "comm_risk",
                "physical_switch_risk",
                "physical_switch_available_mask",
            }
            missing_aux = sorted(required_aux - set(aux_predictions))
            if missing_aux:
                raise RuntimeError(
                    "consequence-conditioned ScoreHead is missing physical "
                    "predictions: " + ", ".join(missing_aux)
                )
            coverage_gain = aux_predictions[
                "delta_frontier_opportunity_raw"
            ]
            opportunity_transform = str(
                self.aux_delta_opportunity_head.target_transform
            ).strip().lower()
            if opportunity_transform == "signed_sqrt":
                coverage_gain = (
                    torch.sign(coverage_gain)
                    * coverage_gain.abs().square()
                )
            elif opportunity_transform not in {"none", "identity"}:
                raise ValueError(
                    "consequence-conditioned ScoreHead does not support "
                    f"Opportunity transform {opportunity_transform!r}"
                )
            robot_raw = graph_data["robot"].x.to(
                device=scores.device,
                dtype=scores.dtype,
            )
            if int(robot_raw.size(-1)) < int(AUX_RESOURCE_SLICE.stop):
                raise ValueError(
                    "consequence-conditioned ScoreHead requires the five "
                    "robot resource features"
                )
            robot_resources = robot_raw[: scores.size(0), AUX_RESOURCE_SLICE]
            consequence_valid_mask = (
                decision_valid_mask
                if decision_valid_mask is not None
                else frontier_mask
            )
            if consequence_valid_mask is not None:
                consequence_valid_mask = torch.as_tensor(
                    consequence_valid_mask,
                    device=scores.device,
                    dtype=torch.bool,
                )
                if consequence_valid_mask.dim() == 1:
                    consequence_valid_mask = consequence_valid_mask.unsqueeze(
                        0
                    ).expand(scores.size(0), -1)
                if tuple(consequence_valid_mask.shape) != tuple(scores.shape):
                    raise ValueError(
                        "decision_valid_mask must align with public [N,M] scores"
                    )
            score_decomposition = self.consequence_conditioned_score_head(
                scores,
                score_mid,
                robot_resources,
                coverage_gain=coverage_gain,
                travel_cost=aux_predictions[
                    "future_executed_path_length"
                ],
                communication_risk=aux_predictions["comm_risk"],
                target_switching_risk=aux_predictions[
                    "physical_switch_risk"
                ],
                target_switching_available=aux_predictions[
                    "physical_switch_available_mask"
                ],
                valid_mask=consequence_valid_mask,
            )
            score_decomposition["disabled_direct_score_paths"] = (
                "discovery_score_fusion",
                "spatial_completion_score_readout",
                "world_attention_score_projection",
                "semantic_score_delta",
                "model_external_consequence_rerank",
                "fixed_additive_consequence_weights",
            )
            scores = score_decomposition["score"]

        v12_outputs = None
        if v12_camera is not None:
            v12_mask = (
                opportunity_valid_mask
                if opportunity_valid_mask is not None
                else torch.ones(scores.shape, dtype=torch.bool, device=scores.device)
            )
            v12_kept = bool(v12_camera["kept"])
            if v12_kept:
                v12_cam_delta = self.camera_evidence_v12.score_delta(v12_camera["emb"], score_mid)
                v12_cam_delta = v12_cam_delta * v12_mask.to(v12_cam_delta.dtype)
                scores = scores + v12_cam_delta
            else:
                v12_cam_delta = torch.zeros_like(scores)
            v12_outputs = {
                "camera_kept": v12_camera["kept"],
                "camera_available": v12_camera["available"],
                "camera_dropped": v12_camera["dropped"],
                "camera_embedding": v12_camera["emb"],
                "camera_score_delta": v12_cam_delta,
            }
            if self.camera_evidence_v12.hazard_enabled:
                v12_hz = self.camera_evidence_v12.hazard(v12_camera["emb"], score_mid)
                if v12_kept:
                    hz_cost_for_score = (
                        v12_hz["cost"].detach()
                        if getattr(self.camera_evidence_v12, "detach_hazard_cost_in_score", False)
                        else v12_hz["cost"]
                    )
                    v12_term = self.camera_evidence_v12.hazard_score_term(hz_cost_for_score, v12_hz["weight"], v12_mask)
                    scores = scores + v12_term
                else:
                    v12_term = torch.zeros_like(scores)
                v12_outputs.update({
                    "hazard_logits": v12_hz["logits"],
                    "hazard_calibrated_logits": v12_hz["calibrated_logits"],
                    "hazard_calibrated_probs": v12_hz["calibrated_probs"],
                    "hazard_pos_weight": v12_hz["pos_weight"],
                    "hazard_outcome": v12_hz["outcome"],
                    "hazard_cost": v12_hz["cost"],
                    "hazard_weight": v12_hz["weight"],
                    "hazard_score_term": v12_term,
                })

        hd_info = None
        if self.head_decision_layer is not None and compute_aux:
            hd_need = ("delta_frontier_opportunity_raw", "future_executed_path_length", "comm_risk",
                       "physical_switch_risk", "physical_switch_available_mask")
            hd_missing = [k for k in hd_need if aux_predictions.get(k) is None]
            if hd_missing:
                raise RuntimeError("head decision layer is missing head predictions: " + ", ".join(hd_missing))
            hd_gain = aux_predictions["delta_frontier_opportunity_raw"]
            if str(self.aux_delta_opportunity_head.target_transform).strip().lower() == "signed_sqrt":
                hd_gain = torch.sign(hd_gain) * hd_gain.abs().square()
            hd_mask = (
                opportunity_valid_mask
                if opportunity_valid_mask is not None
                else torch.ones(scores.shape, dtype=torch.bool, device=scores.device)
            )
            hd_hz_cost = None
            hd_hz_avail = None
            if getattr(self.head_decision_layer, "include_hazard", False):
                if v12_outputs is not None and v12_outputs.get("hazard_cost") is not None:
                    cam_kept = bool(v12_outputs.get("camera_kept", False))
                    if cam_kept:
                        hd_hz_cost = v12_outputs["hazard_cost"]
                        hd_hz_avail = torch.full(hd_mask.shape, True, dtype=torch.bool, device=hd_mask.device)
            hd_travel = aux_predictions["future_executed_path_length"]
            hd_comm = aux_predictions["comm_risk"]
            hd_switch = aux_predictions["physical_switch_risk"]
            if getattr(self.head_decision_layer, "detach_consequences", False):
                hd_gain = hd_gain.detach()
                hd_travel = hd_travel.detach()
                hd_comm = hd_comm.detach()
                hd_switch = hd_switch.detach()
                if hd_hz_cost is not None:
                    hd_hz_cost = hd_hz_cost.detach()
            hd_ev = self.head_decision_layer.evidence(
                hd_gain, hd_travel, hd_comm,
                hd_switch,
                aux_predictions["physical_switch_available_mask"].to(dtype=torch.bool), hd_mask,
                hazard_cost=hd_hz_cost,
                hazard_available=hd_hz_avail,
            )
            hd_xy = graph_data["frontier"].x[: score_mid.size(1), :2].to(score_mid.device)
            hd_delta, hd_info = self.head_decision_layer(score_mid, hd_mask, hd_ev, hd_xy)
            scores = scores + hd_delta
            aux_predictions["head_decision_delta"] = hd_delta

        outputs = {
            "scores": scores,
            "score_mid": score_mid,
            "aux_predictions": aux_predictions if emit_aux else {},
            "robot_embeddings": robot_emb,
            "frontier_embeddings": frontier_emb,
            "visited_embeddings": visited_emb,
            "temporal_context": temporal_context,
            "fusion_embeddings": refined_fusion_emb,
        }
        if private_scores is not None:
            outputs["private_scores"] = private_scores
        if v12_outputs is not None:
            outputs["camera_evidence_v12"] = v12_outputs
        probe_lists = []
        if isinstance(pair_grid_info, dict) and pair_grid_info.get("probe_logits_list"):
            probe_lists.extend(pair_grid_info["probe_logits_list"])
        if isinstance(hd_info, dict) and hd_info.get("probe_logits_list"):
            probe_lists.extend(hd_info["probe_logits_list"])
        if probe_lists:
            outputs["pair_grid_probe_logits"] = probe_lists
        if discovery_score_evidence is not None:
            outputs["discovery_score_evidence"] = discovery_score_evidence
        if spatial_completion_outputs is not None:
            outputs["spatial_completion"] = spatial_completion_outputs
        if world_attention_outputs is not None:
            outputs["world_cross_attention"] = world_attention_outputs
        if role_local_semantic_rank_outputs is not None:
            outputs["role_local_semantic_rank"] = (
                role_local_semantic_rank_outputs
            )
        if score_decomposition is not None:
            outputs["score_decomposition"] = score_decomposition
        if neutral_base_residual is not None:
            outputs["neutral_base_residual"] = neutral_base_residual

        # Apply frontier mask to scores
        if frontier_mask is not None and scores.numel() > 0:
            mask = frontier_mask.to(device=scores.device, dtype=torch.bool)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0).expand(scores.size(0), -1)
            masked_scores = scores.masked_fill(~mask, float("-inf"))
            outputs["scores"] = masked_scores
            if score_decomposition is not None:
                score_decomposition["score_before_frontier_mask"] = (
                    score_decomposition["score"]
                )
                score_decomposition["base_score"] = score_decomposition[
                    "base_score"
                ].masked_fill(~mask, float("-inf"))
                score_decomposition["score"] = masked_scores
                score_decomposition["reconstructed_score"] = masked_scores
                score_decomposition["reconstruction_error"] = (
                    torch.zeros_like(masked_scores)
                )
                score_decomposition["frontier_valid_mask"] = mask
                counterfactuals = score_decomposition.get(
                    "counterfactual_scores_without_outcome"
                )
                if isinstance(counterfactuals, dict):
                    masked_counterfactuals = {
                        name: value.masked_fill(~mask, float("-inf"))
                        for name, value in counterfactuals.items()
                    }
                    score_decomposition[
                        "counterfactual_scores_without_outcome"
                    ] = masked_counterfactuals
                    score_decomposition["signed_contributions"] = {
                        name: torch.where(
                            mask,
                            masked_scores - value,
                            torch.zeros_like(masked_scores),
                        )
                        for name, value in masked_counterfactuals.items()
                    }

        if (
            private_scores is not None
            and self.private_score_mode == "relative_best_active"
        ):
            active_scores = outputs["scores"]
            legal_active = torch.isfinite(active_scores)
            if private_reference_mask is not None:
                reference_mask = private_reference_mask.to(
                    device=active_scores.device,
                    dtype=torch.bool,
                )
                if reference_mask.dim() == 1:
                    reference_mask = reference_mask.unsqueeze(0).expand(
                        active_scores.size(0), -1
                    )
                if tuple(reference_mask.shape) != tuple(active_scores.shape):
                    raise ValueError(
                        "private_reference_mask must match scores shape [N,M]"
                    )
                legal_active = legal_active & reference_mask
            has_legal_active = legal_active.any(dim=1)
            if active_scores.size(1) == 0:
                best_active = active_scores.new_zeros(active_scores.size(0))
            else:
                best_active = active_scores.masked_fill(
                    ~legal_active, float("-inf")
                ).max(dim=1).values
                best_active = torch.where(
                    has_legal_active,
                    best_active,
                    torch.zeros_like(best_active),
                )
            private_advantage = (
                torch.tanh(private_scores)
                * self.private_score_advantage_scale
            )
            outputs["private_scores"] = best_active + private_advantage
            outputs["private_advantage"] = private_advantage
            outputs["private_active_reference"] = best_active
            outputs["private_active_reference_valid"] = has_legal_active

        return outputs

    def _resolve_effective_spatial_completion_gates(
        self,
        history_data: Optional[Any],
    ) -> Dict[str, float]:
        """Resolve runtime gates and enforce hard ablation boundaries."""

        gates = _resolve_spatial_completion_gates(
            self.spatial_completion_gates,
            history_data,
        )
        if self.ablation.disable_future_world_tokens:
            if gates["g_sem"] != 0.0:
                raise ValueError(
                    "future-world-token ablation forbids runtime g_sem>0"
                )
            gates["g_sem"] = 0.0
        return gates

    def _prepare_spatial_completion_inputs(
        self,
        history_data: Optional[Any],
        score_mid: torch.Tensor,
        *,
        require_inputs: bool,
        require_visual_inputs: bool,
        effective_gates: Optional[Dict[str, float]] = None,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Resolve pre-cropped inputs or lazily crop one snapshot-level belief."""

        if not require_inputs:
            # Do not inspect any visual/world-belief payload on the g_map=0
            # compatibility path.
            return None
        if not isinstance(history_data, dict):
            raise ValueError("g_map>0 requires decision-time history_data")
        raw = history_data.get("spatial_completion_inputs")
        if raw is None:
            from graph_scorer.visual_world_belief import resolve_world_belief_alias

            world_belief = resolve_world_belief_alias(
                history_data,
                semantic_blind=bool(
                    self.ablation.disable_future_world_tokens
                ),
            )
            anchors = history_data.get(
                "spatial_patch_anchor_grid",
                history_data.get("gain_path_patch_anchor_grid"),
            )
            if world_belief is None or anchors is None:
                raise ValueError(
                    "g_map>0 requires either spatial_completion_inputs or "
                    "visual_world_belief plus spatial_patch_anchor_grid"
                )
            from graph_scorer.visual_world_belief import lazy_crop_pair_patches

            crop_gates = (
                effective_gates
                if effective_gates is not None
                else self._resolve_effective_spatial_completion_gates(
                    history_data
                )
            )
            path_tube_mask = history_data.get("spatial_path_tube_mask")
            raw = lazy_crop_pair_patches(
                world_belief,
                torch.as_tensor(anchors),
                patch_size=int(
                    history_data.get("spatial_patch_size", 80)
                ),
                patch_resolution_m=float(
                    history_data.get("spatial_patch_resolution_m", 0.5)
                ),
                path_tube_mask=path_tube_mask,
                include_visual=bool(require_visual_inputs),
                include_semantic=bool(
                    require_visual_inputs
                    and float(crop_gates.get("g_sem", 0.0)) > 0.0
                ),
            )
            if path_tube_mask is None:
                completion = getattr(
                    self.spatial_completion_fusion, "completion", None
                )
                path_prior_enabled = bool(
                    getattr(
                        completion,
                        "reachability_path_risk_prior_enabled",
                        False,
                    )
                )
                gain_path_patch = history_data.get("gain_path_patch")
                gain_path_anchor = history_data.get(
                    "gain_path_patch_anchor_grid"
                )
                if gain_path_patch is None or gain_path_anchor is None:
                    if path_prior_enabled:
                        raise ValueError(
                            "Reachability path-risk prior requires either "
                            "spatial_path_tube_mask or the aligned "
                            "gain_path_patch plus gain_path_patch_anchor_grid"
                        )
                else:
                    gain_patch = torch.as_tensor(gain_path_patch)
                    gain_anchor = torch.as_tensor(
                        gain_path_anchor,
                        device=torch.as_tensor(anchors).device,
                        dtype=torch.long,
                    )
                    resolved_anchors = torch.as_tensor(
                        anchors,
                        device=gain_anchor.device,
                        dtype=torch.long,
                    )
                    geometry_patch = torch.as_tensor(raw["geometry_patch"])
                    if (
                        gain_patch.dim() != 5
                        or int(gain_patch.size(-3)) <= 5
                        or tuple(gain_patch.shape[:2])
                        != tuple(geometry_patch.shape[:2])
                        or tuple(gain_patch.shape[-2:])
                        != tuple(geometry_patch.shape[-2:])
                    ):
                        raise ValueError(
                            "gain_path_patch must align with the spatial "
                            "[N,M,H,W] crop and contain path channel 5"
                        )
                    if (
                        tuple(gain_anchor.shape) != tuple(resolved_anchors.shape)
                        or not torch.equal(gain_anchor, resolved_anchors)
                    ):
                        raise ValueError(
                            "gain_path_patch anchors differ from spatial "
                            "completion anchors"
                        )
                    path_patch = gain_patch[..., 5:6, :, :].to(
                        device=geometry_patch.device,
                        dtype=geometry_patch.dtype,
                    )
                    if not bool(torch.isfinite(path_patch).all()):
                        raise ValueError("gain path channel must be finite")
                    path_min = float(path_patch.min().item())
                    path_max = float(path_patch.max().item())
                    if path_min < 0.0 or path_max > 255.0:
                        raise ValueError(
                            "gain path channel must use [0,1] or uint8 [0,255]"
                        )
                    if path_max > 1.0:
                        path_patch = path_patch / 255.0
                    patch_valid = raw.get("patch_valid_mask")
                    if patch_valid is not None:
                        patch_valid = torch.as_tensor(
                            patch_valid,
                            device=path_patch.device,
                            dtype=path_patch.dtype,
                        )
                        if tuple(patch_valid.shape) != (
                            *tuple(path_patch.shape[:2]),
                            1,
                        ):
                            raise ValueError(
                                "patch_valid_mask must align with [N,M,1]"
                            )
                        path_patch = path_patch * patch_valid.unsqueeze(-1).unsqueeze(-1)
                    raw = dict(raw)
                    geometry_patch = geometry_patch.clone()
                    geometry_patch[..., 6:7, :, :] = path_patch
                    raw["geometry_patch"] = geometry_patch
        if not isinstance(raw, dict):
            raise ValueError("spatial completion inputs must be a dict")
        allowed = {
            "geometry_patch", "depth_patch", "feature_patch", "semantic_patch",
            "depth_availability", "rgb_availability", "semantic_availability",
            "depth_confidence", "feature_confidence", "semantic_confidence",
            "unknown_mask", "patch_valid_mask", "cell_area_m2",
        }
        unknown = sorted(set(raw) - allowed - {"relevance_mask", "world_to_patch"})
        if unknown:
            raise ValueError(f"unknown spatial completion inputs: {unknown}")
        if require_visual_inputs:
            required_by_gate = {
                "g_depth": (
                    "depth_patch",
                    "depth_availability",
                    "depth_confidence",
                ),
                "g_feat": (
                    "feature_patch",
                    "rgb_availability",
                    "feature_confidence",
                ),
                "g_sem": (
                    "semantic_patch",
                    "semantic_availability",
                    "semantic_confidence",
                ),
            }
            runtime_gates = (
                dict(effective_gates)
                if effective_gates is not None
                else self._resolve_effective_spatial_completion_gates(
                    history_data
                )
            )
            missing_visual = sorted(
                name
                for gate, names in required_by_gate.items()
                if float(runtime_gates.get(gate, 0.0)) > 0.0
                for name in names
                if name not in raw
            )
            if missing_visual:
                raise ValueError(
                    "enabled visual completion residuals require explicit "
                    f"availability/confidence inputs; missing {missing_visual}"
                )
        prepared: Dict[str, torch.Tensor] = {}
        visual_names = {
            "depth_patch", "feature_patch", "semantic_patch",
            "depth_availability", "rgb_availability", "semantic_availability",
            "depth_confidence", "feature_confidence", "semantic_confidence",
        }
        semantic_names = {
            "semantic_patch",
            "semantic_availability",
            "semantic_confidence",
        }
        enabled_visual_names = set()
        if require_visual_inputs:
            runtime_gates = (
                dict(effective_gates)
                if effective_gates is not None
                else self._resolve_effective_spatial_completion_gates(
                    history_data
                )
            )
            modality_names = {
                "g_depth": {
                    "depth_patch",
                    "depth_availability",
                    "depth_confidence",
                },
                "g_feat": {
                    "feature_patch",
                    "rgb_availability",
                    "feature_confidence",
                },
                "g_sem": semantic_names,
            }
            for gate, names in modality_names.items():
                if float(runtime_gates.get(gate, 0.0)) > 0.0:
                    enabled_visual_names.update(names)
        for name, value in raw.items():
            if name in {"relevance_mask", "world_to_patch"}:
                continue
            if not require_visual_inputs and name in visual_names:
                continue
            if (
                require_visual_inputs
                and name in visual_names
                and name not in enabled_visual_names
            ):
                continue
            if (
                self.ablation.disable_future_world_tokens
                and name in semantic_names
            ):
                continue
            tensor = torch.as_tensor(value, device=score_mid.device)
            if name == "patch_valid_mask":
                tensor = tensor.to(dtype=score_mid.dtype)
                if tuple(tensor.shape) != (*tuple(score_mid.shape[:2]), 1):
                    raise ValueError(
                        "spatial completion patch_valid_mask must align with [N,M,1]"
                    )
            elif name != "cell_area_m2":
                tensor = tensor.to(dtype=score_mid.dtype)
                if tensor.dim() < 4 or tuple(tensor.shape[:2]) != tuple(score_mid.shape[:2]):
                    raise ValueError(f"spatial completion {name} must align with [N,M]")
                if (
                    name == "geometry_patch"
                    and tensor.size(-3) >= 6
                    and (
                        not require_visual_inputs
                        or (
                            self.spatial_geometry_base_hard_only
                            and not self.spatial_camera_geometry_feature_residual_enabled
                        )
                    )
                ):
                    # The frozen seven-channel layout reserves channels 3:6
                    # for RGB-D-derived height/view-count/age.  Preserve input
                    # width for matched arms, but remove that camera evidence
                    # from strict Geometry and residual-safe v4 bases.
                    tensor = tensor.clone()
                    tensor[..., 3:6, :, :] = 0
                if (
                    name == "geometry_patch"
                    and self.ablation.disable_memory
                    and tensor.size(-3) > 6
                ):
                    # The seventh geometry channel is the executed/planned
                    # path tube.  Memory-off keeps the current map crop but
                    # cannot consume that path evidence.
                    tensor = tensor.clone()
                    tensor[..., 6:7, :, :] = 0
            prepared[name] = tensor
        transform_index = int(
            history_data.get("spatial_completion_d4_transform", 0)
        )
        if transform_index != 0:
            prepared = {
                name: (
                    tensor
                    if name == "cell_area_m2"
                    else apply_spatial_d4(tensor, transform_index)
                )
                for name, tensor in prepared.items()
            }
        return prepared

    def load_legacy_base_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        *,
        freeze_base: bool = True,
    ):
        """Strictly load an old base checkpoint into an opt-in map model.

        Only parameters under the opt-in spatial/world prefixes may be absent.
        Any missing or unexpected historical key still fails closed.
        """

        if self.spatial_completion_fusion is None:
            result = super().load_state_dict(state_dict, strict=True)
        else:
            merged = dict(state_dict)
            current = self.state_dict()
            fresh_prefixes = (
                "spatial_completion_fusion.",
                "pair_conditioned_world_attention.",
            )
            for name, value in current.items():
                if name.startswith(fresh_prefixes) and name not in merged:
                    merged[name] = value
            result = super().load_state_dict(merged, strict=True)
        if freeze_base:
            trainable_prefixes = (
                "spatial_completion_fusion.",
                "pair_conditioned_world_attention.",
            )
            for name, parameter in self.named_parameters():
                parameter.requires_grad_(name.startswith(trainable_prefixes))
        if (
            freeze_base
            and self.spatial_completion_fusion is not None
            and float(self.spatial_completion_gates["g_map"]) == 0.0
        ):
            legacy_config = copy.deepcopy(self._construction_config)
            legacy_model = legacy_config.setdefault("model", {})
            for name in list(legacy_model):
                if str(name).startswith("spatial_"):
                    del legacy_model[name]
            shadow = CollaborativeScorer(legacy_config)
            shadow.load_state_dict(state_dict, strict=True)
            reference_parameter = next(self.parameters(), None)
            if reference_parameter is not None:
                shadow.to(
                    device=reference_parameter.device,
                    dtype=reference_parameter.dtype,
                )
            shadow.train(self.training)
            # Keep the literal legacy parameters' ``requires_grad`` flags.
            # PyTorch selects a different MultiheadAttention evaluation
            # kernel when every parameter is frozen, and that otherwise
            # equivalent kernel changes Score/Gain in the final few bits.
            # The shadow is deliberately not a registered submodule, so it is
            # absent from ``parameters()``, optimizers and checkpoints even
            # though its own flags retain the legacy values.
            object.__setattr__(self, "_legacy_base_shadow", shadow)
        return result

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        """Fail closed instead of leaving an installed legacy shadow stale."""

        if object.__getattribute__(self, "_legacy_base_shadow") is not None:
            raise RuntimeError(
                "ordinary load_state_dict would leave the legacy base shadow stale; "
                "create a fresh model or call load_legacy_base_state_dict"
            )
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    def _apply(self, fn):
        result = super()._apply(fn)
        shadow = object.__getattribute__(self, "_legacy_base_shadow")
        if shadow is not None:
            shadow._apply(fn)
        return result

    def train(self, mode: bool = True):
        result = super().train(mode)
        shadow = object.__getattribute__(self, "_legacy_base_shadow")
        if shadow is not None:
            shadow.train(mode)
        return result

    def _prepare_gain_patch_features(
        self,
        history_data: Optional[Any],
        score_mid: torch.Tensor,
    ) -> torch.Tensor:
        """Load the exact causal patch required by Gain/Discovery."""

        if not isinstance(history_data, dict):
            raise ValueError(
                "patch-conditioned opportunity head requires decision-time history_data"
            )
        patch_value = history_data.get("gain_path_patch")
        if patch_value is None:
            raise ValueError(
                "patch-conditioned opportunity head requires "
                "history_data.gain_path_patch"
            )
        patch = torch.as_tensor(
            patch_value,
            device=score_mid.device,
        )
        if self.ablation.disable_memory:
            patch = memoryless_gain_patch_view(patch)
        return patch

    def _prepare_gain_physical_contract(
        self,
        history_data: Optional[Any],
        patch_features: torch.Tensor,
        score_mid: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Resolve and verify the decision-time Gain physical upper bound.

        The fallback is deliberately opt-in.  When enabled, invalid A* patch
        anchors must carry the full decision-time pocket geometry; silently
        interpreting a missing crop as zero would teach the head an impossible
        capacity and is the main source of the old invalid-row collapse.
        """

        if not self.opportunity_physical_upper_bound_enabled:
            return None, None
        if not isinstance(history_data, dict):
            raise ValueError(
                "Gain physical-upper contract requires decision-time history_data"
            )
        anchors = history_data.get("gain_path_patch_anchor_grid")
        geometry = history_data.get("frontier_gain_geometry")
        if anchors is None:
            raise ValueError(
                "Gain physical-upper contract requires "
                "history_data.gain_path_patch_anchor_grid"
            )
        if geometry is None:
            raise ValueError(
                "Gain physical-upper contract requires "
                "history_data.frontier_gain_geometry"
            )
        provenance = history_data.get("gain_path_patch_provenance")
        if not isinstance(provenance, dict):
            raise ValueError(
                "Gain physical-upper contract requires "
                "history_data.gain_path_patch_provenance"
            )
        declared_size = int(provenance.get("patch_size", 0) or 0)
        declared_scale = int(provenance.get("pooling_scale", 0) or 0)
        declared_resolution = float(
            provenance.get("patch_resolution_m", 0.0) or 0.0
        )
        head = self.aux_delta_opportunity_head
        declared_channel = resolve_gain_patch_eligible_channel(
            provenance,
            require_explicit=True,
            source="Gain patch provenance",
        )
        if declared_channel != int(head.patch_eligible_channel):
            raise ValueError(
                "Gain patch provenance.eligible_channel disagrees with "
                "model opportunity_patch_eligible_channel"
            )
        if declared_size != int(head.patch_size):
            raise ValueError(
                "Gain patch provenance.patch_size disagrees with model config"
            )
        if declared_scale != int(head.patch_pooling_scale):
            raise ValueError(
                "Gain patch provenance.pooling_scale disagrees with model config"
            )
        if not math.isfinite(declared_resolution) or not math.isclose(
            declared_resolution,
            float(head.patch_resolution_m),
            rel_tol=1.0e-6,
            abs_tol=1.0e-6,
        ):
            raise ValueError(
                "Gain patch provenance.patch_resolution_m disagrees with model config"
            )
        patch = torch.as_tensor(patch_features, device=score_mid.device)
        anchor_tensor = torch.as_tensor(anchors, device=score_mid.device)
        geometry_tensor = torch.as_tensor(
            geometry, device=score_mid.device, dtype=torch.float32
        )
        upper, valid = gain_patch_physical_upper_bound(
            patch,
            anchor_tensor,
            geometry_tensor,
            patch_resolution_m=declared_resolution,
            pooling_scale=declared_scale,
            eligible_channel=head.patch_eligible_channel,
        )
        # A serialized sidecar is useful for audit/provenance, but it is never
        # trusted blindly: recompute and compare it against the same causal
        # inputs before allowing it into the forward pass.
        supplied_valid = history_data.get("gain_patch_input_valid")
        if supplied_valid is not None:
            supplied_valid = torch.as_tensor(
                supplied_valid, device=score_mid.device, dtype=torch.bool
            )
            if tuple(supplied_valid.shape) != tuple(valid.shape) or not torch.equal(
                supplied_valid, valid
            ):
                raise ValueError(
                    "gain_patch_input_valid disagrees with anchor-derived validity"
                )
        supplied_upper = history_data.get("gain_physical_upper_bound_m2")
        if supplied_upper is not None:
            supplied_upper = torch.as_tensor(
                supplied_upper, device=score_mid.device, dtype=torch.float32
            )
            if tuple(supplied_upper.shape) != tuple(upper.shape) or not torch.allclose(
                supplied_upper, upper, atol=1.0e-5, rtol=1.0e-5
            ):
                raise ValueError(
                    "gain_physical_upper_bound_m2 disagrees with causal patch/geometry"
                )
        return upper.to(dtype=score_mid.dtype), valid

    @staticmethod
    def _prepare_private_inputs(
        history_data: Optional[Any],
        *,
        num_robots: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return private type codes and causal locked-target features."""

        private_type = torch.zeros(num_robots, dtype=torch.long, device=device)
        locked = torch.zeros((num_robots, 3), dtype=dtype, device=device)
        if not isinstance(history_data, dict) or num_robots == 0:
            return private_type, locked

        direct_valid = history_data.get("locked_target_valid")
        direct_xy = history_data.get("locked_target_xy")
        if direct_valid is not None:
            valid = torch.as_tensor(direct_valid, dtype=torch.bool, device=device).reshape(-1)
            if valid.numel() != num_robots:
                raise ValueError("locked_target_valid must have shape [N]")
            locked[:, 0] = valid.to(dtype=dtype)
            private_type = valid.to(dtype=torch.long)
            if direct_xy is not None:
                xy = torch.as_tensor(direct_xy, dtype=dtype, device=device)
                if xy.shape != (num_robots, 2):
                    raise ValueError("locked_target_xy must have shape [N,2]")
                locked[:, 1:] = torch.where(valid[:, None], xy, torch.zeros_like(xy))
        else:
            history_mask = history_data.get("history_mask")
            target_xy = history_data.get("history_target_xy")
            target_present = history_data.get("history_target_present")
            if history_mask is not None and target_xy is not None and target_present is not None:
                mask = torch.as_tensor(history_mask, dtype=torch.bool, device=device)
                xy = torch.as_tensor(target_xy, dtype=dtype, device=device)
                present = torch.as_tensor(target_present, dtype=torch.bool, device=device)
                if mask.dim() != 2 or mask.shape[0] != num_robots:
                    raise ValueError("history_mask must have shape [N,T]")
                if xy.shape[:2] != mask.shape or xy.shape[-1] < 2:
                    raise ValueError("history_target_xy must have shape [N,T,2]")
                if present.shape != mask.shape:
                    raise ValueError("history_target_present must have shape [N,T]")
                indices = torch.arange(mask.shape[1], device=device).view(1, -1)
                last = indices.masked_fill(~mask, 0).amax(dim=1)
                robots = torch.arange(num_robots, device=device)
                valid = mask.any(dim=1) & present[robots, last]
                locked[:, 0] = valid.to(dtype=dtype)
                selected_xy = xy[robots, last, :2]
                locked[:, 1:] = torch.where(
                    valid[:, None], selected_xy, torch.zeros_like(selected_xy)
                )
                private_type = valid.to(dtype=torch.long)

        semantic = history_data.get("private_column_semantic")
        if semantic is not None:
            if isinstance(semantic, torch.Tensor):
                explicit = semantic.to(device=device, dtype=torch.long).reshape(-1)
            else:
                values = [str(value).upper() for value in semantic]
                if any(value not in {"KEEP", "NOOP"} for value in values):
                    raise ValueError("private_column_semantic must contain KEEP|NOOP")
                explicit = torch.tensor(
                    [1 if value == "KEEP" else 0 for value in values],
                    dtype=torch.long,
                    device=device,
                )
            if explicit.numel() != num_robots or bool(((explicit < 0) | (explicit > 1)).any()):
                raise ValueError("private_column_semantic must have N binary entries")
            if not torch.equal(explicit.to(torch.bool), locked[:, 0].to(torch.bool)):
                raise ValueError(
                    "private_column_semantic disagrees with locked_target_valid"
                )
            private_type = explicit
        return private_type, locked

    def is_aux_head_active(self, name: str) -> bool:
        return str(name) in self.active_aux_heads

    def score_matrix(
        self,
        graph_data: HeteroData,
        history_data: Optional[Any] = None,
        frontier_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward(graph_data, history_data=history_data, frontier_mask=frontier_mask)["scores"]

    def select_frontier(
        self,
        graph_data: HeteroData,
        robot_idx: int,
        history_data: Optional[Any] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> int:
        """Select one frontier row from the matrix API."""
        outputs = self.forward(graph_data, history_data=history_data)
        scores = outputs["scores"][robot_idx]

        if action_mask is not None:
            mask = action_mask.to(device=scores.device, dtype=torch.bool)
            scores = scores.masked_fill(~mask, float("-inf"))

        if scores.numel() == 0:
            return -1
        return int(scores.argmax().item())

    def _build_aux_pair_features(
        self,
        graph_data: HeteroData,
        history_data: Optional[Any],
        pair_emb: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if not self.aux_pair_features_enabled or pair_emb.numel() == 0:
            return None
        path_data = history_data.get("path_data") if isinstance(history_data, dict) else None
        path_payload = path_data if self.path_aux_features_enabled else None
        camera_payload = None
        if (
            self.camera_seen_features_enabled
            and not self.ablation.disable_memory
            and isinstance(history_data, dict)
        ):
            # disable_memory pins the canonical 16-D layout, so the camera
            # block is withheld under that ablation rather than widening it.
            camera_payload = history_data.get("camera_seen_coverage")
        features = build_aux_pair_features(graph_data, path_data=path_payload, history_data=history_data if isinstance(history_data, dict) else None, camera_data=camera_payload).to(device=pair_emb.device, dtype=pair_emb.dtype)
        if self.ablation.disable_memory:
            features = memoryless_aux_pair_feature_view(features)
        if features.size(-1) == 0:
            return None
        if features.size(-1) == self.aux_pair_feature_dim:
            return features
        if self.aux_pair_feature_dim_mismatch_mode == "error":
            raise ValueError(
                "aux pair feature width violates the configured model contract: "
                f"produced={int(features.size(-1))}, "
                f"d_aux_pair_features={int(self.aux_pair_feature_dim)}. "
                "Use a matching 28-D path-aware checkpoint/config; the formal "
                "v3 path forbids silent truncation or zero-padding."
            )
        if not getattr(self, "_aux_dim_mismatch_warned", False):
            self._aux_dim_mismatch_warned = True
            import logging

            logging.getLogger(__name__).warning(
                "aux pair features produced %d dims but d_aux_pair_features=%d; "
                "%s (set d_aux_pair_features to the produced dim to use all features)",
                int(features.size(-1)),
                int(self.aux_pair_feature_dim),
                "TRUNCATING extra dims" if features.size(-1) > self.aux_pair_feature_dim else "zero-padding missing dims",
            )
        fitted = pair_emb.new_zeros((*features.shape[:2], self.aux_pair_feature_dim))
        width = min(self.aux_pair_feature_dim, features.size(-1))
        fitted[..., :width] = features[..., :width]
        return fitted

    def _prepare_path_evidence(self, history_data: Optional[Any], robot_emb: torch.Tensor) -> Optional[torch.Tensor]:
        if self.path_evidence_encoder is None:
            return None
        if not isinstance(history_data, dict):
            return None
        path_data = history_data.get("path_data")
        if path_data is None:
            return None
        if isinstance(path_data, dict):
            robot_paths = path_data.get("robot_paths")
            if isinstance(robot_paths, list) and len(robot_paths) != robot_emb.size(0):
                raise ValueError(
                    f"path_data robot count mismatch: expected {robot_emb.size(0)}, got {len(robot_paths)}"
                )
        path_evidence = self.path_evidence_encoder(path_data).to(device=robot_emb.device, dtype=robot_emb.dtype)
        if path_evidence.dim() == 1:
            path_evidence = path_evidence.unsqueeze(0)
        if path_evidence.size(0) != robot_emb.size(0):
            raise ValueError(
                f"path_data robot count mismatch after encoding: expected {robot_emb.size(0)}, got {path_evidence.size(0)}"
            )
        return path_evidence

    def _prepare_history(
        self,
        history_data: Optional[Any],
        robot_emb: torch.Tensor,
        frontier_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_robots = robot_emb.size(0)
        device = robot_emb.device

        if history_data is None:
            return self._zero_history(num_robots, device)

        if isinstance(history_data, torch.Tensor):
            states = history_data.to(device=device, dtype=robot_emb.dtype)
            mask = torch.ones(states.shape[:2], dtype=torch.bool, device=device)
            return self._fit_history(states), self._fit_mask(mask, states.size(1))

        states = history_data.get("history_states")
        if states is None:
            states = history_data.get("states")
        if states is None:
            return self._zero_history(num_robots, device)

        if not isinstance(states, torch.Tensor):
            states = torch.tensor(states, dtype=robot_emb.dtype, device=device)
        else:
            states = states.to(device=device, dtype=robot_emb.dtype)

        if states.dim() == 2:
            if states.size(-1) == self.history_state_dim and num_robots == 1:
                states = states.unsqueeze(0)
            else:
                states = states.unsqueeze(1)

        if states.size(0) != num_robots:
            fitted = states.new_zeros((num_robots, states.size(1), self.history_state_dim))
            n = min(num_robots, states.size(0))
            fitted[:n, :, : min(states.size(-1), self.history_state_dim)] = states[:n, :, : self.history_state_dim]
            states = fitted
        elif states.size(-1) != self.history_state_dim:
            fitted = states.new_zeros((states.size(0), states.size(1), self.history_state_dim))
            fitted[:, :, : min(states.size(-1), self.history_state_dim)] = states[:, :, : self.history_state_dim]
            states = fitted

        states = self._fit_history(states)

        mask = history_data.get("history_mask")
        if mask is None:
            mask = history_data.get("mask")
        if mask is None:
            mask = torch.ones(states.shape[:2], dtype=torch.bool, device=device)
        elif not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.bool, device=device)
        else:
            mask = mask.to(device=device, dtype=torch.bool)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
        mask = self._fit_mask(mask, states.size(1), num_robots=num_robots, device=device)
        return states, mask

    def _zero_history(self, num_robots: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        states = torch.zeros(num_robots, 1, self.history_state_dim, device=device)
        mask = torch.ones(num_robots, 1, dtype=torch.bool, device=device)
        return states, mask

    def _fit_history(self, states: torch.Tensor) -> torch.Tensor:
        if states.size(1) > self.history_max_seq_len:
            states = states[:, -self.history_max_seq_len:, :]
        return states

    def _fit_mask(
        self,
        mask: torch.Tensor,
        seq_len: int,
        num_robots: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if mask.size(1) > seq_len:
            mask = mask[:, -seq_len:]
        elif mask.size(1) < seq_len:
            pad = torch.zeros(mask.size(0), seq_len - mask.size(1), dtype=torch.bool, device=mask.device)
            mask = torch.cat([pad, mask], dim=1)

        if num_robots is not None and mask.size(0) != num_robots:
            fitted = torch.zeros(num_robots, seq_len, dtype=torch.bool, device=device or mask.device)
            n = min(num_robots, mask.size(0))
            fitted[:n] = mask[:n]
            mask = fitted
        return mask
