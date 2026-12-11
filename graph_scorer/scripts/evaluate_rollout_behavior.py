#!/usr/bin/env python3
"""Run rollout behavior evaluation for trained scorer models."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import math
import os
import random
import socket
import statistics
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from graph_scorer.graph.builder import ScorerGraphBuilder
from graph_scorer.inference.classical_baselines import (
    assignment_to_one_hot,
    auction_assignment,
    coexplore_rank_scores,
    costutil_assignment,
    hungarian_rule_scores,
    make_step_rng,
    minpos_assignment,
    pairwise_distances,
    random_assignment,
    rrt_assigner_assignment,
)
from graph_scorer.inference.decoder import decode_assignment
from graph_scorer.switch_public_identity import build_public_keep_identity
from graph_scorer.inference.explanations import (
    build_assignment_consequence_explanations,
)
from graph_scorer.inference.outcome_score_interventions import (
    bare_hungarian_decoder_contract,
    score_with_disabled_outcomes,
)
from graph_scorer.inference.random_audit import summarize_feasible_random_audits
from graph_scorer.inference.neuralcomapping import NeuralCoMappingScorer
from graph_scorer.inference.pipe_planner import pipe_scores
from graph_scorer.model.ablations import (
    apply_scorer_ablation_config,
    memoryless_history_view,
    resolve_scorer_ablation,
)
from graph_scorer.model.scorer import CollaborativeScorer
from graph_scorer.evaluation.efficiency_metrics import (
    DEFAULT_STAGNATION_MIN_COVERAGE_GAIN,
    RobotStepObservationRedundancy,
    classify_exploration_termination,
    mean_optional,
    summarize_decision_latencies,
    summarize_exploration_efficiency,
    summarize_fused_actual_coverage_maps,
    summarize_robot_coverage_masks,
)
from graph_scorer.evaluation.realism_profiles import (
    REALISM_PROFILES,
    realism_environment_kwargs,
)
from graph_scorer.evaluation.runtime_identity import (
    runtime_environment_identity,
)
from graph_scorer.runtime_visual_belief import (
    RuntimeVisualWorldBelief,
    load_visual_runtime_contract,
    validate_visual_runtime_contract,
)
from graph_scorer.consequence_inputs import build_decision_consequence_inputs
from graph_scorer.path_features import build_path_data
from graph_scorer.travel_cost import TRAVEL_COST_ASTAR_HISTORY_KEY
from graph_scorer.torch_compat import load_full_torch_object
from graph_scorer.training.aux_head_acceptance import (
    reconcile_head_acceptance_bindings,
    validate_head_acceptance_bindings,
)

# The formal collection contract truncates belief A* travel-cost inputs at the
# 25 m execution horizon (execution_horizon.total_m in the frozen launch
# configs).  Serve-time consequence inputs default to the same horizon so the
# model sees the training-label definition; pass an explicit
# --consequence-execution-horizon-m to align with a different protocol.
DEFAULT_CONSEQUENCE_INPUT_HORIZON_M = 25.0

# Consequence-input construction modes for scorer='model'.
# "auto": always build aligned analytic inputs (A* travel cost, comm rule,
#         distance-to-base, path_data) so inference matches training.  This is
#         the default; the historical behaviour of only building them under
#         --consequence-audit silently zero-filled 12 of the 28 aux pair
#         feature dims at rollout (train/serve skew).
# "off":  reproduce the legacy zero-filled protocol (for comparisons against
#         historical numbers only).
CONSEQUENCE_INPUT_MODES = ("auto", "off")
DEPLOYABLE_CONSEQUENCE_HEADS = (
    "coverage_gain",
    "travel_cost",
    "communication_risk",
    "target_switching_risk",
)


def _validate_consequence_intervention_decoder(
    *,
    disabled_consequence_heads: Sequence[str],
    assignment_decode: str,
    switch_penalty_alpha: float,
    switch_advantage_enabled: bool,
    comm_penalty_beta: float,
    consequence_rerank_weight: float,
    private_score_enabled: bool,
) -> None:
    """Fail closed unless a head intervention reaches bare Hungarian."""

    if not disabled_consequence_heads:
        return
    actual = {
        "assignment_decode": str(assignment_decode),
        "switch_penalty_alpha": float(switch_penalty_alpha),
        "switch_advantage_enabled": bool(switch_advantage_enabled),
        "comm_penalty_beta": float(comm_penalty_beta),
        "consequence_rerank_weight": float(consequence_rerank_weight),
        "private_score_enabled": bool(private_score_enabled),
    }
    expected = bare_hungarian_decoder_contract()
    mismatches = [
        name
        for name, value in actual.items()
        if value != expected[name]
    ]
    if mismatches:
        raise ValueError(
            "exact consequence-head intervention requires the bare Hungarian "
            "decoder contract; mismatched fields: " + ", ".join(mismatches)
        )


def _finite_score_intervention_max_abs(
    full_scores: torch.Tensor,
    intervened_scores: torch.Tensor,
) -> float:
    """Measure an intervention on valid finite cells without ``-inf - -inf``."""

    full = torch.as_tensor(full_scores).detach().cpu()
    intervened = torch.as_tensor(intervened_scores).detach().cpu()
    if tuple(full.shape) != tuple(intervened.shape):
        raise ValueError("intervened score shape must match the full score")
    full_finite = torch.isfinite(full)
    intervened_finite = torch.isfinite(intervened)
    if not torch.equal(full_finite, intervened_finite):
        raise ValueError(
            "consequence-head intervention changed the finite score mask"
        )
    if not bool(full_finite.any()):
        return 0.0
    return float(
        (full[full_finite] - intervened[full_finite]).abs().max().item()
    )
from graph_scorer.teacher.frontier_region import OUTCOME_CLEARED_BY_SELF, OUTCOME_PERSISTENT, classify_target_region_outcome
from graph_scorer.teacher.one_step_labeler import OneStepLabeler
from graph_scorer.teacher.oracle_headroom import (
    adaptive_weight_oracle_scores,
    collect_independent_teacher_labels,
    fixed_assignment_branch_isolation_audit,
    fixed_weight_oracle_scores,
    generate_weight_candidates,
    hstep_oracle_scores,
    joint_oracle_scores,
)
from graph_scorer.teacher.utility_teacher import build_teacher_scores
from graph_scorer.training.history import build_lite_history_batch
from simulation_habitat import HabitatVisionClient, make_lite_rl_explore_env
from simulation_habitat.lite_visual_env import MultiLiteVisualEnv
from simulation_habitat.rl_explore_adapter import LiteRLExploreEnv


LOGGER = logging.getLogger(__name__)


CLASSICAL_BASELINE_SCORERS = frozenset(
    {
        "costutil",
        "minpos",
        "auction",
        "hungarian_rule",
        "random",
        "rrt_assigner",
        "coexplore_rank",
        "pipe",
    }
)
LEARNED_BASELINE_SCORERS = frozenset({"neuralcomapping"})
OWNED_RL_SCORERS = frozenset({"owned_rl"})
PURE_BASELINE_SCORERS = (
    CLASSICAL_BASELINE_SCORERS | LEARNED_BASELINE_SCORERS | OWNED_RL_SCORERS
)
ORACLE_SCORERS = frozenset(
    {
        "oracle_adaptive_weights",
        "oracle_global_weights",
        "oracle_joint",
        "oracle_hstep",
        "oracle_best_response",
        "oracle_br2",
    }
)
ORACLE_DEVIATIONS = (
    "oracle_headroom_plan_zh.md was not present locally or on the two run "
    "nodes; the supplied task specification is the implementation authority.",
    "The live OneStepLabeler does not emit communication/resource label "
    "matrices, so w_comm_quality, w_comm_risk, w_battery_drain, and "
    "w_compute_cost are recorded but inactive in O2.",
    "The required live TeamChoiceTeacherSampler scores joint actions with "
    "coverage gain plus its configured clear/remain tie-breaks rather than "
    "the full O1 build_teacher_scores scalarization. O3 follows that live "
    "sampler exactly, so its scalarization is not numerically identical to O1.",
    "The live TeamChoiceTeacherSampler has execute_repeat but no rolling "
    "beam search. O4 therefore uses isolated H=2 rolling branches with the "
    "unchanged O1 labels/default weights, beam pruning, and shortlist pruning.",
    "The historical teacher coverage near 0.97 came from the repaired branch "
    "state leak and is not a valid post-fix smoke anchor.",
)
UTILITY_MODE_CELL_COUNT = "frontier_cell_count"
UTILITY_MODE_UNIFORM = "uniform"
CPU_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _cpu_thread_environment() -> Dict[str, Optional[str]]:
    return {key: os.environ.get(key) for key in CPU_THREAD_ENV_KEYS}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _initial_robot_pose_contract(env: Any) -> Dict[str, Any]:
    """Capture the actual post-reset poses used by every comparison arm."""

    poses = []
    positions = getattr(env, "robot_positions_dict", {})
    for robot_name in list(getattr(env, "robot_names", ())):
        raw = np.asarray(positions.get(robot_name), dtype=np.float64).reshape(-1)
        if raw.size < 3 or not bool(np.isfinite(raw[:3]).all()):
            raise RuntimeError(
                f"invalid initial pose for {robot_name}: {raw.tolist()}"
            )
        poses.append(
            {
                "robot": str(robot_name),
                "x_m": float(raw[0]),
                "y_m": float(raw[1]),
                "yaw_rad": float(raw[2]),
            }
        )
    return {
        "initial_robot_poses_xy_yaw": poses,
        "initial_pose_sha256": _canonical_json_sha256(poses),
    }


def _load_owned_rl_policy(
    checkpoint: Path,
    *,
    device: torch.device,
    robot_count: int,
    ownership_bias_per_meter: float,
) -> Tuple[Any, Any]:
    """Load the frozen ownership-aware RL actor and observation adapter."""

    import sys

    workspace_root = Path(__file__).resolve().parents[2]
    rl_root = workspace_root / "rl_explore"
    if not rl_root.is_dir():
        raise FileNotFoundError(
            f"owned_rl requires the sibling rl_explore repository: {rl_root}"
        )
    rl_path = str(rl_root)
    if rl_path not in sys.path:
        sys.path.insert(0, rl_path)
    from rl_explore.lite_finetune import LiteFineTuneEnv
    from rl_explore.owned_policy_teacher import (
        OwnershipBiasedMADDPGPolicyTeacher,
    )

    policy = OwnershipBiasedMADDPGPolicyTeacher(
        checkpoint,
        device=device,
        robot_count=int(robot_count),
        ownership_bias_per_meter=float(ownership_bias_per_meter),
    )
    return policy, LiteFineTuneEnv


def _ablation_checkpoint_requires_exact_load(config: Any) -> bool:
    """Return whether a checkpoint belongs to the controlled ablation matrix.

    The baseline arm has no active switch, so checking ``active_names`` alone
    would confuse it with an arbitrary legacy checkpoint.  Presence of the
    explicit ablation section/provenance or the materializer's full-retrain
    marker is therefore part of the identity contract.
    """

    if not isinstance(config, Mapping):
        return False
    training = config.get("offline_training")
    return bool(
        isinstance(config.get("ablation"), Mapping)
        or isinstance(config.get("ablation_provenance"), Mapping)
        or (
            isinstance(training, Mapping)
            and training.get("ablation_full_retrain", False) is True
        )
    )


def _validate_ablation_checkpoint_config(config: Mapping[str, Any]) -> None:
    """Fail closed on stale or internally contradictory ablation metadata."""

    effective = apply_scorer_ablation_config(config)
    if effective != dict(config):
        raise ValueError(
            "ablation checkpoint must embed its fully derived effective config"
        )
    resolved = resolve_scorer_ablation(config)
    provenance = config.get("ablation_provenance")
    if not isinstance(provenance, Mapping):
        return
    arm = provenance.get("arm")
    expected_arm = (
        "baseline"
        if not resolved.active_names
        else resolved.active_names[0]
        if len(resolved.active_names) == 1
        else None
    )
    if expected_arm is not None and arm is not None and str(arm) != expected_arm:
        raise ValueError(
            "ablation checkpoint provenance arm disagrees with effective switches"
        )
    if provenance.get("one_factor_at_a_time") is True and len(
        resolved.active_names
    ) > 1:
        raise ValueError(
            "one-factor ablation checkpoint enables multiple ablation switches"
        )


def _load_model(
    model_path: Path,
    device: torch.device,
    *,
    require_exact_state_dict: bool = False,
) -> Tuple[CollaborativeScorer, Optional[Dict[str, Any]]]:
    checkpoint = load_full_torch_object(model_path, map_location=device)
    config = checkpoint.get("config")
    exact_ablation_load = bool(
        require_exact_state_dict
        or _ablation_checkpoint_requires_exact_load(config)
    )
    if exact_ablation_load:
        if not isinstance(config, Mapping):  # defensive; helper already guards
            raise TypeError("ablation checkpoint config must be a mapping")
        _validate_ablation_checkpoint_config(config)
    model = CollaborativeScorer(config=config)
    raw_aux_contract = checkpoint.get("aux_contract")
    acceptance = (
        raw_aux_contract.get("head_acceptance")
        if isinstance(raw_aux_contract, Mapping)
        else None
    )
    has_content_bound_acceptance = isinstance(acceptance, Mapping)
    load_result = model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=exact_ablation_load or has_content_bound_acceptance,
    )
    if load_result.missing_keys or load_result.unexpected_keys:
        LOGGER.warning(
            "Loaded legacy rollout checkpoint with state-dict drift: "
            "missing_keys=%s unexpected_keys=%s",
            load_result.missing_keys,
            load_result.unexpected_keys,
        )
    dataset_metadata = checkpoint.get("dataset")
    embedded_visual_contract = (
        dataset_metadata.get("visual_runtime_contract")
        if isinstance(dataset_metadata, Mapping)
        else None
    )
    setattr(model, "checkpoint_visual_runtime_contract", embedded_visual_contract)
    model_cfg = (config or {}).get("model", {}) if isinstance(config, Mapping) else {}
    setattr(
        model,
        "checkpoint_frontier_extra_feature",
        model_cfg.get("frontier_extra_feature"),
    )
    model.to(device)
    model.eval()
    if isinstance(raw_aux_contract, Mapping):
        if has_content_bound_acceptance:
            bindings = acceptance.get("bindings")
            required = (
                tuple(str(name) for name in bindings)
                if isinstance(bindings, Mapping)
                else ()
            )
            acceptance_report = validate_head_acceptance_bindings(
                raw_aux_contract,
                model.state_dict(),
                config or {},
                required_heads=required,
            )
            if not acceptance_report["all_required_valid"]:
                raise RuntimeError(
                    "rollout checkpoint physical acceptance does not match "
                    f"loaded runtime: {acceptance_report['invalid_heads']}"
                )
        runtime_aux_contract = reconcile_head_acceptance_bindings(
            raw_aux_contract,
            model.state_dict(),
            config or {},
        )
    else:
        runtime_aux_contract = None
    return model, runtime_aux_contract


SPATIAL_COMPLETION_INTERVENTIONS = (
    "checkpoint",
    "map_off",
    "geometry",
    "depth",
    "feature",
    "full",
    "shuffled",
    "mask_view_count_only",
    "camera_off",
)

# camera_off = the "geometry" arm gates plus zeroed camera geometry channels
# (height/view_count/age), which otherwise enter the completion UNet directly
# when the checkpoint has no camera_geometry_feature_residual.  The model then
# reads only the hard map and path tube, so it can run in the Lite env.
CAMERA_OFF_BELIEF_FIELDS = (
    "depth", "height", "visual_feature", "semantic_probability",
    "semantic_entropy", "view_count", "age", "A_depth", "A_rgb", "A_sem",
    "C_depth", "C_feat", "C_sem",
)


def _camera_off_belief(belief: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the belief with every camera-derived field and frame removed."""

    from graph_scorer.visual_world_belief import _protocol_payload, _sha256_json

    inner = dict(belief["belief"])
    for key in CAMERA_OFF_BELIEF_FIELDS:
        inner[key] = torch.zeros_like(torch.as_tensor(inner[key]))
    output = dict(belief)
    output["belief"] = inner
    output["frame_provenance"] = []
    output["frame_ids"] = []
    output["protocol_sha256"] = _sha256_json(_protocol_payload(output))
    return output


def _apply_spatial_completion_intervention(
    model: CollaborativeScorer, intervention: str
) -> None:
    """Apply a fixed-checkpoint world-evidence intervention in place."""

    name = str(intervention)
    if name not in SPATIAL_COMPLETION_INTERVENTIONS:
        raise ValueError(f"unsupported spatial completion intervention: {name}")
    if name == "checkpoint":
        return
    if getattr(model, "spatial_completion_fusion", None) is None:
        raise ValueError(
            "spatial completion intervention requires a world-model checkpoint"
        )
    if name == "camera_off":
        from graph_scorer.visual_completion_arms import (
            VISUAL_COMPLETION_ARM_GATES,
        )

        model.spatial_completion_arm = "geometry"
        model.spatial_completion_gates = dict(
            VISUAL_COMPLETION_ARM_GATES["geometry"]
        )
        model.camera_off_intervention = True
        return
    if name == "map_off":
        # Preserve the checkpoint's graph/history/discovery/outcome heads while
        # hard-bypassing both spatial completion and its pair-conditioned world
        # reader.  This is the matched control for whether map/semantic world
        # evidence itself changes assignment and exploration.
        model.spatial_completion_arm = None
        model.spatial_completion_gates = {
            "g_map": 0.0,
            "g_vis": 0.0,
            "g_depth": 0.0,
            "g_feat": 0.0,
            "g_sem": 0.0,
        }
        model.pair_conditioned_world_attention = None
        model.pair_conditioned_world_attention_enabled = False
        return
    from graph_scorer.visual_completion_arms import (
        VISUAL_COMPLETION_ARM_GATES,
    )

    model.spatial_completion_arm = name
    model.spatial_completion_gates = dict(
        VISUAL_COMPLETION_ARM_GATES[name]
    )


def _memory_off_model_history(history: Any) -> Any:
    """Expose current belief inputs while removing temporal/private payloads."""

    sanitized = memoryless_history_view(history)
    if not isinstance(sanitized, Mapping):
        return sanitized
    return {
        key: value
        for key, value in sanitized.items()
        if not str(key).startswith("private_")
        and not str(key).startswith("locked_target_")
    }


def _memory_off_decoder_aux(aux_predictions: Any) -> Dict[str, Any]:
    """Remove switch-family outputs from the behavior-changing decoder view."""

    if not isinstance(aux_predictions, Mapping):
        return {}
    return {
        key: value
        for key, value in aux_predictions.items()
        if str(key) not in {"switch_regret", "switch_advantage"}
        and not str(key).startswith("physical_switch")
    }


def _valid_mask(env: Any, robot_names: Sequence[str], num_frontiers: int) -> torch.Tensor:
    mask = torch.ones((len(robot_names), num_frontiers), dtype=torch.bool)
    action_masks = env.get_action_masks()
    if not action_masks:
        return mask
    for ridx, robot_name in enumerate(robot_names):
        row = action_masks.get(robot_name)
        if row is None:
            continue
        row_t = row if isinstance(row, torch.Tensor) else torch.as_tensor(row)
        width = min(num_frontiers, row_t.numel())
        mask[ridx, :width] = row_t[:width].to(dtype=torch.bool)
        if width < num_frontiers:
            mask[ridx, width:] = False
    return mask


def _build_rollout_public_keep_identity(
    env: Any,
    history: Mapping[str, Any],
    robot_names: Sequence[str],
    num_frontiers: int,
    action_mask: torch.Tensor,
    *,
    tolerance_m: float = 1.5,
):
    """Construct one decision-layer identity for scorer and decoder.

    Only the current public frontier order, environment action support, and
    latest history lock are read.  No teacher/label/measurement data enter the
    identity contract.
    """

    frontiers = list(getattr(env, "selected_frontiers", []) or [])[:num_frontiers]
    if len(frontiers) != num_frontiers:
        raise ValueError(
            "explicit Physical Switch rollout requires complete public frontier order"
        )
    frontier_xys = [
        [float(frontier.centroid.x), float(frontier.centroid.y)]
        for frontier in frontiers
    ]
    history_mask = torch.as_tensor(history.get("history_mask"), dtype=torch.bool)
    target_xy = torch.as_tensor(history.get("history_target_xy"), dtype=torch.float64)
    target_present = torch.as_tensor(
        history.get("history_target_present"), dtype=torch.bool
    )
    n = len(robot_names)
    locked_xy = torch.zeros((n, 2), dtype=torch.float64)
    present = torch.zeros((n,), dtype=torch.bool)
    if history_mask.dim() != 2 or target_xy.dim() != 3 or target_present.dim() != 2:
        raise ValueError("explicit Physical Switch rollout history lock fields are malformed")
    for ridx in range(n):
        valid = torch.where(history_mask[ridx])[0]
        if valid.numel() == 0:
            continue
        last = int(valid[-1].item())
        present[ridx] = bool(target_present[ridx, last])
        if bool(present[ridx]):
            locked_xy[ridx] = target_xy[ridx, last, :2]
    return build_public_keep_identity(
        frontier_xys,
        action_mask,
        locked_xy,
        present,
        tolerance_m=float(tolerance_m),
        provenance={
            "source": "rollout_decision_layer_public_frontier_order",
            "teacher_labels_used": False,
            "after_state_used": False,
        },
    )


def _baseline_robot_pose_xy(env: Any, robot_name: str) -> np.ndarray:
    """Return delivered server robot XY pose when available, falling back to robot_positions_dict."""
    get_pose = getattr(env, "get_central_robot_pose", None)
    if callable(get_pose):
        pose = get_pose(robot_name)
    else:
        pose = env.robot_positions_dict.get(robot_name)
    return np.asarray(pose, dtype=np.float64)[:2]


def _greedy_scores(env: Any, robot_names: Sequence[str], num_frontiers: int) -> torch.Tensor:
    """Nearest-frontier utility: score = -euclidean distance (meters).

    Solved through the same Hungarian assignment as the model so the only
    difference between scorer modes is where the score matrix comes from.
    """
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    scores = torch.zeros((len(robot_names), num_frontiers), dtype=torch.float32)
    for ridx, name in enumerate(robot_names):
        pos = _baseline_robot_pose_xy(env, name)
        for fi, frontier in enumerate(frontiers[:num_frontiers]):
            d = float(((pos[0] - frontier.centroid.x) ** 2 + (pos[1] - frontier.centroid.y) ** 2) ** 0.5)
            scores[ridx, fi] = -d
    return scores


def _frontier_cell_count(frontier: Any) -> Optional[float]:
    """Read a belief-frontier cell count without consulting any map."""

    cells = frontier.get("cells") if isinstance(frontier, dict) else getattr(frontier, "cells", None)
    if cells is not None:
        array = np.asarray(cells)
        if array.ndim >= 1:
            return float(array.shape[0])
    size = frontier.get("size") if isinstance(frontier, dict) else getattr(frontier, "size", None)
    if size is None:
        return None
    try:
        value = float(size)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value >= 0.0 else None


def _classical_baseline_scores(
    env: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
    valid_mask: torch.Tensor,
    *,
    scorer: str,
    beta: float,
    visibility_radius_m: float,
    seed: Optional[int],
    step_index: int,
    rrt_information_multiplier: float = 3.0,
    rrt_hysteresis_radius_m: float = 3.0,
    rrt_hysteresis_gain: float = 2.0,
    coexplore_size_weight: float = 1.0,
    coexplore_distance_weight: float = 1.0,
    coexplore_spread_weight: float = 1.0,
    previous_target_xy=None,
) -> Tuple[torch.Tensor, str]:
    """Adapt server-belief objects to the env-independent baseline functions."""

    frontiers = list(getattr(env, "selected_frontiers", []) or [])[:num_frontiers]
    robot_xy = np.asarray(
        [_baseline_robot_pose_xy(env, name) for name in robot_names],
        dtype=np.float64,
    )
    frontier_xy = np.asarray(
        [[float(frontier.centroid.x), float(frontier.centroid.y)] for frontier in frontiers],
        dtype=np.float64,
    )

    counts = [_frontier_cell_count(frontier) for frontier in frontiers]
    if counts and all(value is not None for value in counts) and max(counts) > 0.0:
        count_array = np.asarray(counts, dtype=np.float64)
        frontier_utility = count_array / float(count_array.max())
        utility_mode = UTILITY_MODE_CELL_COUNT
    else:
        frontier_utility = np.ones((len(frontiers),), dtype=np.float64)
        utility_mode = UTILITY_MODE_UNIFORM

    raw_distances = pairwise_distances(robot_xy, frontier_xy)
    normalized_distances = np.empty_like(raw_distances)
    for robot_idx in range(raw_distances.shape[0]):
        for frontier_idx in range(raw_distances.shape[1]):
            normalized_distances[robot_idx, frontier_idx] = env.normalize_distance(
                float(raw_distances[robot_idx, frontier_idx])
            )
    mask_array = valid_mask.detach().cpu().numpy().astype(bool, copy=False)
    common = {
        "robot_xy": robot_xy,
        "frontier_xy": frontier_xy,
        "frontier_utility": frontier_utility,
        "valid_mask": mask_array,
        "distance_matrix": normalized_distances,
    }
    beta_common = {**common, "beta": float(beta)}
    if scorer == "hungarian_rule":
        scores = hungarian_rule_scores(**beta_common)
    elif scorer == "coexplore_rank":
        scores = coexplore_rank_scores(
            **common,
            size_weight=float(coexplore_size_weight),
            distance_weight=float(coexplore_distance_weight),
            spread_weight=float(coexplore_spread_weight),
        )
    elif scorer == "pipe":
        scores = pipe_scores(
            env,
            robot_names,
            num_frontiers,
            valid_mask.detach().cpu().numpy()
            if isinstance(valid_mask, torch.Tensor)
            else valid_mask,
        )
    else:
        if scorer == "costutil":
            assignment = costutil_assignment(
                **beta_common,
                visibility_radius_m=float(visibility_radius_m),
            )
        elif scorer == "minpos":
            assignment = minpos_assignment(**beta_common)
        elif scorer == "auction":
            assignment = auction_assignment(**beta_common)
        elif scorer == "random":
            assignment = random_assignment(
                **beta_common,
                rng=make_step_rng(seed, step_index),
            )
        elif scorer == "rrt_assigner":
            assignment = rrt_assigner_assignment(
                **common,
                information_multiplier=float(rrt_information_multiplier),
                hysteresis_radius_m=float(rrt_hysteresis_radius_m),
                hysteresis_gain=float(rrt_hysteresis_gain),
                previous_target_xy=previous_target_xy,
            )
        else:  # pragma: no cover - guarded by argparse and the caller
            raise ValueError(f"unknown classical baseline scorer: {scorer}")
        scores = assignment_to_one_hot(assignment, len(robot_names), num_frontiers)
    return torch.as_tensor(scores, dtype=torch.float32), utility_mode


def _teacher_scores(
    env: Any,
    labeler: "OneStepLabeler",
    robot_names: Sequence[str],
    num_frontiers: int,
    frontier_mask: torch.Tensor,
    max_candidates_per_robot: int = 12,
    gain_key: str = "future_coverage_gain",
    norm_mode: str = "global",
) -> torch.Tensor:
    """Privileged one-step teacher: branch the env per (robot, frontier),
    execute one step, label the real consequence, and utility-score it.

    Mirrors the collection-time teacher (build_teacher_scores over isolated
    one-step branch labels), so its rollout performance is a privileged
    imitation reference.  It is not a global upper bound: the policy is
    one-step, candidate-pruned, and scores marginal robot-frontier pairs.
    With gain_key=target_local_unknown_to_known_gain the pocket is measured
    live per branch (same protocol as the collector), so the local-gain
    teacher's privileged rollout can be evaluated before adopting it for data.
    """
    collected = collect_independent_teacher_labels(
        env,
        labeler,
        robot_names,
        num_frontiers,
        frontier_mask,
        max_candidates_per_robot=max_candidates_per_robot,
        gain_key=gain_key,
    )
    scores = build_teacher_scores(
        collected.labels,
        valid_mask=collected.label_mask,
        gain_key=gain_key,
        norm_mode=norm_mode,
    )
    return scores


def _synchronize_timing_device(device: torch.device) -> None:
    """Synchronize only for an explicit CUDA latency measurement boundary."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _predict_assignment(
    env: Any,
    model: Optional[CollaborativeScorer],
    device: torch.device,
    *,
    neuralcomapping_scorer: Optional[NeuralCoMappingScorer] = None,
    owned_rl_policy: Optional[Any] = None,
    switch_penalty_alpha: float = 0.0,
    switch_penalty_warmup_steps: int = 0,
    comm_penalty_beta: float = 0.0,
    consequence_rerank_weight: float = 0.0,
    consequence_rerank_score_weight: float = 1.0,
    consequence_rerank_mode: str = "borda",
    consequence_rerank_head_weights: Optional[Mapping[str, float]] = None,
    scorer: str = "model",
    assignment_decode: str = "hungarian",
    switch_penalty_mode: str = "head",
    switch_penalty_const: float = 0.15,
    switch_penalty_head_transform: str = "sigmoid",
    switch_advantage_enabled: bool = False,
    switch_advantage_margin: float = 0.0,
    aux_contract: Optional[Dict[str, Any]] = None,
    labeler: Optional[OneStepLabeler] = None,
    forward_frontier_mask: str = "valid",
    teacher_gain_key: str = "future_coverage_gain",
    teacher_norm_mode: str = "global",
    history_embedding_source: str = "zeros",
    baseline_beta: float = 1.0,
    baseline_visibility_radius_m: float = 3.0,
    rrt_information_multiplier: float = 3.0,
    rrt_hysteresis_radius_m: float = 3.0,
    rrt_hysteresis_gain: float = 2.0,
    coexplore_size_weight: float = 1.0,
    coexplore_distance_weight: float = 1.0,
    coexplore_spread_weight: float = 1.0,
    previous_target_xy=None,
    eval_seed: Optional[int] = 0,
    step_index: int = 0,
    consequence_audit: bool = False,
    consequence_inputs_mode: str = "auto",
    disabled_consequence_heads: Sequence[str] = (),
    consequence_execution_horizon_m: Optional[float] = None,
    audit_group_id: Optional[str] = None,
    counterfactual_rerank_specs: Optional[Sequence[Mapping[str, Any]]] = None,
    oracle_weight_candidates: Optional[Sequence[Mapping[str, float]]] = None,
    oracle_fixed_weight_index: int = 0,
    oracle_joint_shortlist: int = 12,
    oracle_joint_max_actions: int = 0,
    oracle_hstep_horizon: int = 2,
    oracle_hstep_beam_width: int = 8,
    oracle_hstep_shortlist: int = 4,
    oracle_hstep_discount: float = 1.0,
    visual_belief_runtime: Optional[RuntimeVisualWorldBelief] = None,
    visual_decision_id: Optional[str | int] = None,
    spatial_patch_size: int = 80,
    spatial_patch_resolution_m: float = 0.5,
) -> Tuple[Dict[str, int], Dict[str, float], Dict[str, float], Dict[str, Any]]:
    if consequence_inputs_mode not in CONSEQUENCE_INPUT_MODES:
        raise ValueError(
            "consequence_inputs_mode must be one of "
            f"{CONSEQUENCE_INPUT_MODES}, got {consequence_inputs_mode!r}"
        )
    if visual_belief_runtime is not None and (
        scorer != "model" or model is None
    ):
        raise ValueError("visual world belief requires scorer='model'")
    disabled_consequence_heads = tuple(
        str(name) for name in disabled_consequence_heads
    )
    if len(set(disabled_consequence_heads)) != len(
        disabled_consequence_heads
    ):
        raise ValueError("disabled consequence heads must be unique")
    unknown_disabled_heads = sorted(
        set(disabled_consequence_heads) - set(DEPLOYABLE_CONSEQUENCE_HEADS)
    )
    if unknown_disabled_heads:
        raise ValueError(
            f"unknown disabled consequence heads: {unknown_disabled_heads}"
        )
    if len(disabled_consequence_heads) > 1:
        raise ValueError(
            "formal rollout supports one exact consequence-head intervention "
            "at a time"
        )
    if disabled_consequence_heads and (scorer != "model" or model is None):
        raise ValueError(
            "consequence-head intervention requires scorer='model'"
        )
    if int(spatial_patch_size) <= 0:
        raise ValueError("spatial_patch_size must be positive")
    if not math.isfinite(float(spatial_patch_resolution_m)) or float(
        spatial_patch_resolution_m
    ) <= 0.0:
        raise ValueError("spatial_patch_resolution_m must be finite and positive")
    memory_off = bool(
        scorer == "model"
        and model is not None
        and getattr(getattr(model, "ablation", None), "disable_memory", False)
    )
    private_score_enabled = bool(
        scorer == "model"
        and model is not None
        and getattr(model, "private_score_enabled", False)
    )
    _validate_consequence_intervention_decoder(
        disabled_consequence_heads=disabled_consequence_heads,
        assignment_decode=assignment_decode,
        switch_penalty_alpha=switch_penalty_alpha,
        switch_advantage_enabled=switch_advantage_enabled,
        comm_penalty_beta=comm_penalty_beta,
        consequence_rerank_weight=consequence_rerank_weight,
        private_score_enabled=private_score_enabled,
    )
    if memory_off:
        if float(switch_penalty_alpha) != 0.0 or bool(
            switch_advantage_enabled
        ):
            raise ValueError(
                "memory-off checkpoint forbids history-based switch decoding"
            )
        if private_score_enabled:
            raise ValueError(
                "memory-off checkpoint forbids private KEEP/NOOP decoding"
            )
    frontier_extra_feature = (
        getattr(model, "checkpoint_frontier_extra_feature", None)
        if scorer == "model" and model is not None
        else None
    )
    if frontier_extra_feature is None:
        if hasattr(env, "_graph_frontier_extra_feature"):
            delattr(env, "_graph_frontier_extra_feature")
    else:
        setattr(
            env,
            "_graph_frontier_extra_feature",
            str(frontier_extra_feature).strip().lower(),
        )
    graph = ScorerGraphBuilder(env).build_graph(env)
    num_frontiers = int(graph["frontier"].x.size(0))
    robot_names = list(env.robot_names)
    no_decode_info = {
        "switch_penalty_applied": False,
        "switch_head_available": False,
        "switch_advantage_head_available": False,
        "consequence_rerank_applied": False,
        "oracle_debug": None,
        "decision_assignments": {},
        "private_assignments": {},
        "execution_targets": {},
        "decision_scores": None,
        "decision_valid_mask": None,
        "active_column_count": int(num_frontiers),
        "disabled_consequence_heads": list(disabled_consequence_heads),
        "score_intervention_mode": (
            "exact_model_counterfactual"
            if disabled_consequence_heads
            else "none"
        ),
        "score_intervention_decoder_contract": (
            bare_hungarian_decoder_contract()
            if disabled_consequence_heads
            else None
        ),
    }
    if num_frontiers <= 0 and not private_score_enabled:
        return {}, {}, {}, no_decode_info
    with torch.no_grad():
        if scorer == "model" and history_embedding_source == "model" and model is not None:
            # Ablation path: feed the encoder's REAL robot/frontier embeddings
            # into the composite history instead of the legacy zeros (which
            # leave the RobotContextEncoder only 2 live position dims).
            # NOTE: checkpoints trained on zero-embedding histories see a
            # train/eval input mismatch under this flag -- it is an ablation
            # probe, not a default.
            graph = graph.to(device)
            robot_emb, frontier_emb, _ = model.encoder(graph)
            robot_emb = robot_emb.detach().cpu()
            frontier_emb = frontier_emb.detach().cpu()
        else:
            robot_emb = torch.zeros((len(robot_names), 128), dtype=torch.float32)
            frontier_emb = torch.zeros((num_frontiers, 64), dtype=torch.float32)
        aligned_inputs = None
        needs_geometry = False
        needs_gain_visibility = False
        needs_gain_patch = False
        if consequence_audit:
            if scorer != "model" or model is None:
                raise ValueError("consequence audit requires scorer='model'")
            if consequence_execution_horizon_m is None or not float(
                consequence_execution_horizon_m
            ) > 0.0:
                raise ValueError(
                    "consequence audit requires a positive consequence_execution_horizon_m"
                )
        build_inputs = num_frontiers > 0 and (
            consequence_audit
            or visual_belief_runtime is not None
            or (
                consequence_inputs_mode == "auto"
                and scorer == "model"
                and model is not None
            )
        )
        if build_inputs:
            input_horizon_m = (
                float(consequence_execution_horizon_m)
                if consequence_execution_horizon_m is not None
                and float(consequence_execution_horizon_m) > 0.0
                else DEFAULT_CONSEQUENCE_INPUT_HORIZON_M
            )
            aligned_inputs = build_decision_consequence_inputs(
                env,
                robot_names,
                num_frontiers,
                execution_horizon_m=input_horizon_m,
            )
            opportunity_head = getattr(model, "aux_delta_opportunity_head", None)
            comm_residual_head = getattr(model, "aux_comm_residual_head", None)
            physical_switch_head = getattr(
                model, "aux_physical_switch_head", None
            )
            needs_geometry = bool(
                getattr(opportunity_head, "geometry_input", False)
                or (
                    comm_residual_head is not None
                    and getattr(comm_residual_head, "geometry_input", False)
                )
                or physical_switch_head is not None
            )
            needs_gain_visibility = bool(
                getattr(opportunity_head, "visibility_input", False)
            )
            needs_gain_patch = bool(
                getattr(opportunity_head, "patch_input", False)
                or visual_belief_runtime is not None
            )
            needs_gain_physical_contract = bool(
                getattr(model, "opportunity_physical_upper_bound_enabled", False)
            )
            if needs_gain_physical_contract:
                needs_gain_patch = True
                needs_geometry = True
        else:
            needs_gain_physical_contract = False
        history = build_lite_history_batch(
            env,
            robot_names,
            robot_emb,
            frontier_emb,
            use_richer_history=True,
            include_consequence_geometry=needs_geometry,
            include_gain_path_visibility=needs_gain_visibility,
            include_gain_path_patch=needs_gain_patch,
            include_gain_physical_contract=needs_gain_physical_contract,
            belief_astar_distance_m=(
                None
                if aligned_inputs is None
                else aligned_inputs["belief_astar_distance_m"]
            ),
            consequence_execution_horizon_m=(
                None if aligned_inputs is None else float(input_horizon_m)
            ),
            consequence_scan_spacing_m=1.0,
            gain_path_patch_size=int(spatial_patch_size),
            gain_path_patch_resolution_m=float(spatial_patch_resolution_m),
        )
        if aligned_inputs is not None:
            history.update(
                {
                    TRAVEL_COST_ASTAR_HISTORY_KEY: aligned_inputs[
                        TRAVEL_COST_ASTAR_HISTORY_KEY
                    ],
                    "distance_to_base_norm": aligned_inputs[
                        "distance_to_base_norm"
                    ],
                    "comm_rule_risk": aligned_inputs["comm_rule_risk"],
                    "path_data": build_path_data(env.get_visualization_state()),
                }
            )
        visual_belief = None
        if visual_belief_runtime is not None:
            anchors = history.get("gain_path_patch_anchor_grid")
            if anchors is None:
                raise ValueError(
                    "visual world belief requires gain_path_patch_anchor_grid"
                )
            camera_off = bool(getattr(model, "camera_off_intervention", False))
            build_belief = (
                visual_belief_runtime.build_map_only
                if camera_off and bool(getattr(visual_belief_runtime, "map_only", False))
                else visual_belief_runtime.build
            )
            visual_belief = build_belief(
                env.get_visualization_state(),
                robot_names,
                decision_id=(
                    int(step_index)
                    if visual_decision_id is None
                    else visual_decision_id
                ),
            )
            if camera_off:
                visual_belief = _camera_off_belief(visual_belief)
            history.update(
                {
                    "visual_world_belief": visual_belief,
                    "semantic_belief": visual_belief,
                    "spatial_patch_anchor_grid": torch.as_tensor(anchors),
                    "spatial_patch_size": int(spatial_patch_size),
                    "spatial_patch_resolution_m": float(
                        spatial_patch_resolution_m
                    ),
                }
            )
            if bool(getattr(model, "camera_seen_features_enabled", False)) or bool(
                getattr(model, "camera_score_projection_enabled", False)
            ):
                # Runtime twin of the collection-side sidecar: same pure
                # function, same pre-decision belief, so train and serve see
                # identical feature semantics (no silent zero-padding skew).
                from graph_scorer.consequence_features import (
                    camera_seen_coverage_features,
                )
                history["camera_seen_coverage"] = camera_seen_coverage_features(
                    history
                )
        frontier_mask = _valid_mask(env, robot_names, num_frontiers)
        if (
            getattr(model, "camera_evidence_v12", None) is not None
            and os.environ.get("V12_EVAL_CAMERA", "on") != "off"
        ):
            # v12 runtime twin of the vis_v1 collector camera sidecar (same function, same
            # frontier order, fp16 quantisation, zero padding).  Absent for every other model.
            from graph_scorer.v12_camera_runtime import camera_history_for_decision

            history.update(
                camera_history_for_decision(env, robot_names, num_frontiers)
            )
            if os.environ.get("V12_EVAL_DEBUG") == "1":
                _cam = history.get("camera_hazard_pair")
                print(
                    "[v12-eval] camera_hazard_pair",
                    None if _cam is None else tuple(_cam.shape),
                    None if _cam is None else round(float(_cam.mean()), 4),
                    None if _cam is None else round(float(_cam.max()), 4),
                    file=__import__("sys").stderr,
                    flush=True,
                )
        rollout_public_keep_identity = None
        if bool(
            getattr(model, "physical_switch_explicit_public_keep_identity", False)
        ):
            rollout_public_keep_identity = _build_rollout_public_keep_identity(
                env,
                history,
                robot_names,
                num_frontiers,
                frontier_mask,
                tolerance_m=float(
                    getattr(model, "physical_switch_match_tolerance_m", 1.5)
                ),
            )
        baseline_utility_mode = None
        oracle_debug = None
        neuralcomapping_prepared = None
        if scorer in LEARNED_BASELINE_SCORERS:
            if neuralcomapping_scorer is None:
                raise ValueError("neuralcomapping scorer was not initialized")
            neuralcomapping_prepared = neuralcomapping_scorer.prepare(
                env,
                robot_names,
                num_frontiers,
                frontier_mask,
            )
        # Formal latency window: scorer-specific score/forward plus the shared
        # assignment decoder. Graph/history construction, belief A*, visual
        # input preparation, environment stepping and IO are deliberately
        # outside this boundary.
        _synchronize_timing_device(device)
        decision_latency_started_ns = time.perf_counter_ns()
        score_intervention_max_abs = 0.0
        if scorer == "greedy":
            out = {"scores": _greedy_scores(env, robot_names, num_frontiers), "aux_predictions": {}}
        elif scorer == "teacher":
            out = {
                "scores": _teacher_scores(
                    env,
                    labeler,
                    robot_names,
                    num_frontiers,
                    frontier_mask,
                    gain_key=teacher_gain_key,
                    norm_mode=teacher_norm_mode,
                ),
                "aux_predictions": {},
            }
        elif scorer in {"oracle_adaptive_weights", "oracle_global_weights"}:
            collected = collect_independent_teacher_labels(
                env,
                labeler,
                robot_names,
                num_frontiers,
                frontier_mask,
                max_candidates_per_robot=12,
                gain_key=teacher_gain_key,
            )
            candidates = list(oracle_weight_candidates or ())
            if scorer == "oracle_adaptive_weights":
                oracle_result = adaptive_weight_oracle_scores(
                    env,
                    robot_names=robot_names,
                    labels=collected.labels,
                    label_mask=collected.label_mask,
                    weight_candidates=candidates,
                    gain_key=teacher_gain_key,
                    norm_mode=teacher_norm_mode,
                )
            else:
                oracle_result = fixed_weight_oracle_scores(
                    labels=collected.labels,
                    label_mask=collected.label_mask,
                    weight_candidates=candidates,
                    weight_index=oracle_fixed_weight_index,
                    gain_key=teacher_gain_key,
                    norm_mode=teacher_norm_mode,
                )
            oracle_debug = oracle_result.debug
            out = {"scores": oracle_result.scores, "aux_predictions": {}}
        elif scorer == "oracle_joint":
            oracle_result = joint_oracle_scores(
                env,
                labeler=labeler,
                robot_names=robot_names,
                valid_mask=frontier_mask,
                shortlist=oracle_joint_shortlist,
                max_root_joint_actions=oracle_joint_max_actions,
                seed=0 if eval_seed is None else int(eval_seed) + int(step_index),
            )
            oracle_debug = oracle_result.debug
            out = {"scores": oracle_result.scores, "aux_predictions": {}}
        elif scorer == "oracle_best_response":
            import os as _os
            from graph_scorer.teacher.best_response import best_response_plan
            from graph_scorer.teacher.oracle_headroom import select_frontier_candidates
            _cands = select_frontier_candidates(
                env, robot_names=robot_names, valid_mask=frontier_mask,
                shortlist=int(_os.environ.get("BR_SHORTLIST", "4")),
            )
            _br = best_response_plan(
                env, robot_names=robot_names, candidates=_cands,
                num_frontiers=int(frontier_mask.shape[1]),
                horizon=int(_os.environ.get("BR_HORIZON", "3")),
                passes=int(_os.environ.get("BR_PASSES", "2")),
                path_weight=float(_os.environ.get("BR_PATH_WEIGHT", "0.0")),
            )
            _enc = torch.full(frontier_mask.shape, float("-inf"), dtype=torch.float32)
            for _ri, _f in enumerate(_br.assignment):
                if 0 <= int(_f) < int(frontier_mask.shape[1]) and bool(frontier_mask[_ri, int(_f)]):
                    _enc[_ri, int(_f)] = 1.0
            oracle_debug = {k: v for k, v in _br.debug.items() if not str(k).startswith("_")}  # v11: _trials has tuple keys (not JSON)
            out = {"scores": _enc, "aux_predictions": {}}
        elif scorer == "oracle_br2":
            # v11 multiagent-rollout teacher over a base policy (graph_scorer/teacher/best_response_v2.py)
            from graph_scorer.teacher import best_response_v2 as _br2m
            _cfg2 = _br2m.BR2Config.from_env()
            _prev2 = {
                str(_n): (None if previous_target_xy is None or previous_target_xy[_i] is None
                          else tuple(float(_v) for _v in previous_target_xy[_i]))
                for _i, _n in enumerate(robot_names)
            }
            _br2_result = _br2m.br2_plan(
                env, robot_names=robot_names, valid_mask=frontier_mask, step_index=int(step_index),
                base=_br2m.cached_base_policy(_cfg2), cfg=_cfg2, prev_targets=_prev2,
            )
            _enc = torch.full(frontier_mask.shape, float("-inf"), dtype=torch.float32)
            for _ri, _f in enumerate(_br2_result.assignment):
                if 0 <= int(_f) < int(frontier_mask.shape[1]) and bool(frontier_mask[_ri, int(_f)]):
                    _enc[_ri, int(_f)] = 1.0
            oracle_debug = {k: v for k, v in _br2_result.debug.items() if not k.startswith("_")}
            out = {"scores": _enc, "aux_predictions": {}}
        elif scorer == "oracle_hstep":
            oracle_result = hstep_oracle_scores(
                env,
                labeler=labeler,
                robot_names=robot_names,
                valid_mask=frontier_mask,
                horizon=oracle_hstep_horizon,
                beam_width=oracle_hstep_beam_width,
                shortlist=oracle_hstep_shortlist,
                gain_key=teacher_gain_key,
                norm_mode=teacher_norm_mode,
                discount=oracle_hstep_discount,
            )
            oracle_debug = oracle_result.debug
            out = {"scores": oracle_result.scores, "aux_predictions": {}}
        elif scorer in CLASSICAL_BASELINE_SCORERS:
            baseline_scores, baseline_utility_mode = _classical_baseline_scores(
                env,
                robot_names,
                num_frontiers,
                frontier_mask,
                scorer=scorer,
                beta=float(baseline_beta),
                visibility_radius_m=float(baseline_visibility_radius_m),
                rrt_information_multiplier=float(rrt_information_multiplier),
                rrt_hysteresis_radius_m=float(rrt_hysteresis_radius_m),
                rrt_hysteresis_gain=float(rrt_hysteresis_gain),
                coexplore_size_weight=float(coexplore_size_weight),
                coexplore_distance_weight=float(coexplore_distance_weight),
                coexplore_spread_weight=float(coexplore_spread_weight),
                previous_target_xy=previous_target_xy,
                seed=eval_seed,
                step_index=int(step_index),
            )
            out = {"scores": baseline_scores, "aux_predictions": {}}
        elif scorer in LEARNED_BASELINE_SCORERS:
            out = {
                "scores": neuralcomapping_scorer.score_prepared(
                    *neuralcomapping_prepared
                ),
                "aux_predictions": {},
            }
        elif scorer in OWNED_RL_SCORERS:
            if owned_rl_policy is None:
                raise ValueError("owned_rl policy was not initialized")
            rl_output = owned_rl_policy.score(env)
            rl_mask = torch.as_tensor(rl_output.valid_mask, dtype=torch.bool)
            if rl_mask.shape != frontier_mask.shape or not torch.equal(
                rl_mask, frontier_mask
            ):
                raise RuntimeError(
                    "owned_rl action mask differs from the shared rollout mask"
                )
            out = {
                "scores": torch.as_tensor(
                    rl_output.logits, dtype=torch.float32
                ),
                "aux_predictions": {},
            }
        else:
            graph = graph.to(device)
            history = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in history.items()}
            fwd_mask = None if forward_frontier_mask == "none" else frontier_mask.to(device)
            model_history = (
                _memory_off_model_history(history) if memory_off else history
            )
            out = model(
                graph,
                history_data=model_history,
                frontier_mask=fwd_mask,
                physical_switch_action_mask=(
                    None
                    if rollout_public_keep_identity is None
                    else rollout_public_keep_identity.action_mask.to(
                        device, dtype=torch.bool
                    )
                ),
                public_keep_identity=rollout_public_keep_identity,
            )
            if memory_off and out.get("private_scores") is not None:
                raise ValueError(
                    "memory-off checkpoint emitted forbidden private scores"
                )
        if disabled_consequence_heads:
            decomposition = out.get("score_decomposition")
            if not isinstance(decomposition, Mapping):
                raise ValueError(
                    "checkpoint did not emit the score decomposition required "
                    "for an exact consequence-head intervention"
                )
            public_scores = torch.as_tensor(out["scores"])
            full_scores_cpu = public_scores.detach().cpu()
            replayed_full_scores = score_with_disabled_outcomes(
                decomposition, ()
            )
            if not torch.equal(full_scores_cpu, replayed_full_scores):
                raise ValueError(
                    "score decomposition does not replay the public score "
                    "bit-exactly"
                )
            intervened_scores = score_with_disabled_outcomes(
                decomposition, disabled_consequence_heads
            )
            score_intervention_max_abs = _finite_score_intervention_max_abs(
                full_scores_cpu,
                intervened_scores,
            )
            out = dict(out)
            out["scores"] = intervened_scores.to(
                device=public_scores.device,
                dtype=public_scores.dtype,
            )
    is_pure_baseline = scorer in (PURE_BASELINE_SCORERS | ORACLE_SCORERS)
    baseline_match_hysteresis = os.environ.get("V13_BASELINE_MATCH_HYSTERESIS", "0") == "1"
    decoder_history = None if memory_off else history
    decoder_private_scores = (
        None if memory_off else out.get("private_scores")
    )
    decoder_aux_predictions = (
        _memory_off_decoder_aux(out.get("aux_predictions"))
        if memory_off
        else out.get("aux_predictions") or {}
    )
    _dec_scores = out["scores"].detach().cpu()
    _dec_fxys = list(getattr(env, "selected_frontiers", []) or [])[:num_frontiers]
    if os.environ.get("V13_ALLOC_SPCR_PENALTY", "0") == "1":
        _srv_mem = getattr(env, "_server_ttt_memory", None)
        _vis_env = getattr(env, "visual_env", env)
        _le0 = (getattr(_vis_env, "_lite_envs", None) or [None])[0]
        _bs0 = getattr(_le0, "_blind_spots", None) if _le0 is not None else None
        if (
            _srv_mem is not None
            and _bs0 is not None
            and _bs0.static.correction in ("gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only")
            and hasattr(_srv_mem, "score_penalty_matrix_delivered")
        ):
            _gdn_pen = _srv_mem.score_penalty_matrix_delivered(env, robot_names, _dec_fxys)
            if _gdn_pen is not None and tuple(_gdn_pen.shape) == tuple(_dec_scores.shape[:2]):
                # Scale-normalize by valid score dispersion so rule and learned scorers
                # experience identical relative SPCR allocation penalty strength (RF-5 #9).
                _alloc_w = float(os.environ.get("V13_ALLOC_SPCR_WEIGHT", "0.35"))
                _spcr_valid_mask = frontier_mask[:_dec_scores.shape[0], :_dec_scores.shape[1]].detach().cpu().bool()
                _finite_valid = _spcr_valid_mask & torch.isfinite(_dec_scores)
                if int(_finite_valid.sum()) >= 2:
                    _score_scale = float(torch.std(_dec_scores[_finite_valid]).item())
                else:
                    _score_scale = 1.0
                _score_scale = max(_score_scale, 0.1)
                _pen_t = torch.from_numpy(_gdn_pen).to(dtype=_dec_scores.dtype) * (_alloc_w * _score_scale)
                _dec_scores = _dec_scores - _pen_t
    if os.environ.get("V13_CAUSAL_LOOKAHEAD", "0") == "1" and hasattr(env, "get_central_pose_confidence"):
        _keep_w = float(os.environ.get("V13_LOOKAHEAD_KEEP_WEIGHT", "0.25"))
        if _keep_w > 0.0 and len(_dec_fxys) > 0:
            _la_valid = frontier_mask[:_dec_scores.shape[0], :_dec_scores.shape[1]].detach().cpu().bool()
            _la_finite = _la_valid & torch.isfinite(_dec_scores)
            _la_scale = (
                max(float(torch.std(_dec_scores[_la_finite]).item()), 0.1)
                if int(_la_finite.sum()) >= 2
                else 1.0
            )
            _f_coords: List[Optional[Tuple[float, float]]] = []
            for _fobj in _dec_fxys:
                _cent = getattr(_fobj, "centroid", None)
                if _cent is not None:
                    _f_coords.append((float(_cent.x), float(_cent.y)))
                elif isinstance(_fobj, (tuple, list)) and len(_fobj) >= 2:
                    _f_coords.append((float(_fobj[0]), float(_fobj[1])))
                else:
                    _f_coords.append(None)
            _last_goals = getattr(env, "last_goal_positions", {}) or {}
            _dec_scores = _dec_scores.clone()
            for _ri, _rname in enumerate(robot_names[:_dec_scores.shape[0]]):
                _conf = float(env.get_central_pose_confidence(_rname))
                if _conf >= 0.99:
                    continue
                _lg = _last_goals.get(_rname)
                if _lg is None:
                    continue
                _lgx, _lgy = float(_lg[0]), float(_lg[1])
                _best_j = -1
                _best_d = 1.5
                for _fj, _fc in enumerate(_f_coords[:_dec_scores.shape[1]]):
                    if _fc is None or not bool(_la_valid[_ri, _fj]):
                        continue
                    _d = math.hypot(_fc[0] - _lgx, _fc[1] - _lgy)
                    if _d <= _best_d:
                        _best_d = _d
                        _best_j = _fj
                if _best_j >= 0:
                    _dec_scores[_ri, _best_j] = _dec_scores[_ri, _best_j] + (1.0 - _conf) * _keep_w * _la_scale
    decoded = decode_assignment(
        _dec_scores,
        frontier_mask,
        robot_names=robot_names,
        frontier_xys=_dec_fxys,
        assignment_decode=assignment_decode,
        history=decoder_history,
        aux_predictions=decoder_aux_predictions,
        switch_penalty_alpha=(
            0.0
            if (is_pure_baseline and not baseline_match_hysteresis) or memory_off
            else float(switch_penalty_alpha)
        ),
        switch_penalty_warmup_steps=int(switch_penalty_warmup_steps),
        comm_penalty_beta=0.0 if is_pure_baseline else float(comm_penalty_beta),
        consequence_rerank_weight=(
            0.0 if is_pure_baseline else float(consequence_rerank_weight)
        ),
        consequence_rerank_score_weight=float(consequence_rerank_score_weight),
        consequence_rerank_mode=str(consequence_rerank_mode),
        consequence_rerank_head_weights=consequence_rerank_head_weights,
        switch_penalty_mode=switch_penalty_mode,
        switch_penalty_const=float(switch_penalty_const),
        switch_penalty_head_transform=str(switch_penalty_head_transform),
        switch_advantage_enabled=(
            False
            if is_pure_baseline or memory_off
            else bool(switch_advantage_enabled)
        ),
        switch_advantage_margin=float(switch_advantage_margin),
        aux_contract=aux_contract,
        private_scores=decoder_private_scores,
        private_column_semantic=(
            decoder_history.get("private_column_semantic")
            if isinstance(decoder_history, Mapping)
            else None
        ),
        public_keep_identity=rollout_public_keep_identity,
        physical_switch_keep_match_contract=(
            getattr(model, "physical_switch_keep_match_contract", None)
            if model is not None
            else None
        ),
        physical_switch_public_keep_input_contract=(
            getattr(model, "physical_switch_public_keep_input_contract", None)
            if model is not None
            else None
        ),
    )
    _synchronize_timing_device(device)
    decision_latency_ms = float(
        (time.perf_counter_ns() - decision_latency_started_ns) / 1.0e6
    )
    decision_assignments = decoded["assignments"]
    assignments = decoded.get("active_assignments", decision_assignments)
    if isinstance(oracle_debug, dict):
        oracle_debug = dict(oracle_debug)
        decoded_assignment = [
            int(decision_assignments.get(robot_idx, -1))
            for robot_idx in range(len(robot_names))
        ]
        oracle_debug["shared_decoded_assignment"] = decoded_assignment
        selected_assignment = oracle_debug.get("selected_assignment")
        if isinstance(selected_assignment, list):
            oracle_debug["shared_decode_matches_selected"] = (
                [int(value) for value in selected_assignment]
                == decoded_assignment
            )
        elif isinstance(selected_assignment, dict):
            selected_by_row = [
                int(selected_assignment.get(robot_name, -1))
                for robot_name in robot_names
            ]
            oracle_debug["shared_decode_matches_selected"] = (
                selected_by_row == decoded_assignment
            )
        selected_first = oracle_debug.get("selected_first_assignment")
        if isinstance(selected_first, dict):
            selected_first_by_row = [
                int(selected_first.get(robot_name, -1))
                for robot_name in robot_names
            ]
            oracle_debug["shared_decode_matches_selected"] = (
                selected_first_by_row == decoded_assignment
            )
    if neuralcomapping_scorer is not None:
        neuralcomapping_scorer.record_goals(assignments)
    effective_scores = decoded["effective_scores"]
    chosen_scores = decoded["chosen_scores"]
    chosen_switch = decoded["chosen_switch"]
    decode_info = {
        "switch_penalty_applied": bool(decoded.get("switch_penalty_applied", False)),
        "switch_head_available": bool(decoded.get("switch_head_available", False)),
        "switch_advantage_head_available": bool(
            decoded.get("switch_advantage_head_available", False)
        ),
        "consequence_rerank_applied": bool(
            decoded.get("consequence_rerank_applied", False)
        ),
        "oracle_debug": oracle_debug,
        "decision_assignments": dict(decision_assignments),
        "private_assignments": dict(decoded.get("private_assignments", {})),
        "private_column_semantic": list(
            decoded.get("private_column_semantic", ())
        ),
        "execution_targets": dict(decoded.get("execution_targets", {})),
        # Read-only policy seam used by the Gate-P1 counterfactual pilot.  The
        # ordinary rollout path still executes ``decision_assignments`` above;
        # exposing these tensors does not introduce a second decoder or alter
        # model behavior.
        "decision_scores": effective_scores.detach().cpu().clone(),
        "decision_valid_mask": decoded["decision_valid_mask"]
        .detach()
        .cpu()
        .clone(),
        "active_column_count": int(num_frontiers),
        "disabled_consequence_heads": list(disabled_consequence_heads),
        "score_intervention_mode": (
            "exact_model_counterfactual"
            if disabled_consequence_heads
            else "none"
        ),
        "score_intervention_decoder_contract": (
            bare_hungarian_decoder_contract()
            if disabled_consequence_heads
            else None
        ),
        "score_intervention_max_abs": float(
            score_intervention_max_abs
        ),
        "decision_latency_ms": decision_latency_ms,
        "decision_latency_scope": "scorer_forward_or_score_plus_shared_decode",
    }
    if rollout_public_keep_identity is not None:
        decode_info["public_keep_identity"] = rollout_public_keep_identity.as_dict()
    if visual_belief is not None:
        decode_info["visual_world_belief"] = {
            "snapshot_id": str(visual_belief["snapshot_id"]),
            "frame_count": len(visual_belief.get("frame_ids", ())),
            "semantic_source": "segformer",
            "encoder_checkpoint_sha256": str(
                visual_belief.get("encoder_checkpoint_sha256", "")
            ),
            "ontology_sha256": str(
                visual_belief.get("ontology_sha256", "")
            ),
            "mapping_sha256": str(
                visual_belief.get("mapping_sha256", "")
            ),
        }
    if baseline_utility_mode is not None:
        decode_info["baseline_utility_mode"] = str(baseline_utility_mode)
    if consequence_audit:
        decode_info["consequence_explanations"] = (
            build_assignment_consequence_explanations(
                assignments,
                frontier_mask,
                robot_names=robot_names,
                frontier_xys=list(
                    getattr(env, "selected_frontiers", []) or []
                )[:num_frontiers],
                aux_predictions=decoder_aux_predictions,
                aux_contract=aux_contract,
                scores=decoded.get("active_effective_scores", effective_scores),
                audit_group_id=audit_group_id,
                selection_attribution=(
                    "validated_physical_rerank_before_hungarian"
                    if bool(decoded.get("consequence_rerank_applied", False))
                    else "audit_only_not_causal"
                ),
            )
        )
        counterfactual_audits: Dict[str, Any] = {}
        for spec in counterfactual_rerank_specs or ():
            name = str(spec["name"])
            alternate = decode_assignment(
                out["scores"].detach().cpu(),
                frontier_mask,
                robot_names=robot_names,
                frontier_xys=list(
                    getattr(env, "selected_frontiers", []) or []
                )[:num_frontiers],
                assignment_decode=assignment_decode,
                history=decoder_history,
                aux_predictions=out.get("aux_predictions") or {},
                switch_penalty_alpha=(
                    0.0
                    if is_pure_baseline or memory_off
                    else float(switch_penalty_alpha)
                ),
                switch_penalty_warmup_steps=int(switch_penalty_warmup_steps),
                comm_penalty_beta=(
                    0.0 if is_pure_baseline else float(comm_penalty_beta)
                ),
                switch_penalty_mode=switch_penalty_mode,
                switch_penalty_const=float(switch_penalty_const),
                switch_penalty_head_transform=str(
                    switch_penalty_head_transform
                ),
                switch_advantage_enabled=(
                    False
                    if is_pure_baseline or memory_off
                    else bool(switch_advantage_enabled)
                ),
                switch_advantage_margin=float(switch_advantage_margin),
                aux_contract=aux_contract,
                private_scores=decoder_private_scores,
                private_column_semantic=(
                    decoder_history.get("private_column_semantic")
                    if isinstance(decoder_history, Mapping)
                    else None
                ),
                public_keep_identity=rollout_public_keep_identity,
                physical_switch_keep_match_contract=(
                    getattr(model, "physical_switch_keep_match_contract", None)
                    if model is not None
                    else None
                ),
                physical_switch_public_keep_input_contract=(
                    getattr(model, "physical_switch_public_keep_input_contract", None)
                    if model is not None
                    else None
                ),
                consequence_rerank_weight=float(spec["rerank_weight"]),
                consequence_rerank_score_weight=float(spec["score_weight"]),
                consequence_rerank_mode=str(spec["mode"]),
                consequence_rerank_head_weights=spec["head_weights"],
            )
            alternate_explanation = build_assignment_consequence_explanations(
                alternate.get("active_assignments", alternate["assignments"]),
                frontier_mask,
                robot_names=robot_names,
                frontier_xys=list(
                    getattr(env, "selected_frontiers", []) or []
                )[:num_frontiers],
                aux_predictions=out.get("aux_predictions") or {},
                aux_contract=aux_contract,
                scores=alternate.get(
                    "active_effective_scores", alternate["effective_scores"]
                ),
                audit_group_id=audit_group_id,
            )
            counterfactual_audits[name] = alternate_explanation[
                "feasible_random_assignment_audit"
            ]
        decode_info["counterfactual_consequence_random_audits"] = (
            counterfactual_audits
        )
    if scorer == "oracle_br2" and locals().get("_br2_result") is not None:
        # execute exactly the joint action the rollout teacher valued (incl. shared frontiers)
        _r2 = locals()["_br2_result"]
        decode_info["execution_targets"] = {
            str(_n): (None if _r2.target_map.get(_n) is None else tuple(float(_v) for _v in _r2.target_map[_n]))
            for _n in robot_names
        }
        assignments = {_i: int(_f) for _i, _f in enumerate(_r2.assignment) if int(_f) >= 0}
        decode_info["decision_assignments"] = dict(assignments) if assignments else {
            _i: -1 for _i, _n in enumerate(robot_names) if _r2.target_map.get(_n) is not None}
    chosen: Dict[str, int] = {}
    for ridx, robot_name in enumerate(robot_names):
        frontier_idx = int(assignments.get(ridx, -1))
        if frontier_idx < 0:
            continue
        chosen[robot_name] = frontier_idx
    return chosen, chosen_scores, chosen_switch, decode_info


def _frontier_target(env: Any, frontier_idx: int) -> Optional[Tuple[float, float]]:
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    if frontier_idx < 0 or frontier_idx >= len(frontiers):
        return None
    frontier = frontiers[frontier_idx]
    return float(frontier.centroid.x), float(frontier.centroid.y)


def _rollout_execution_target_map(
    env: Any,
    robot_names: Sequence[str],
    active_assignments: Mapping[Any, int],
    decode_info: Mapping[str, Any],
) -> Optional[Dict[str, Optional[Tuple[float, float]]]]:
    """Translate a decoded decision into the exact targets the env executes.

    ``active_assignments`` intentionally excludes owner-private columns.  The
    full decision mapping therefore controls termination, while
    ``execution_targets`` carries KEEP/NOOP semantics without reinterpreting a
    private column as a frontier index.  The fallback keeps legacy injected
    decoders, which only returned active frontier assignments, working.
    """

    decision_assignments = decode_info.get(
        "decision_assignments", active_assignments
    )
    if not decision_assignments:
        return None
    decoded_targets = decode_info.get("execution_targets")
    target_map: Dict[str, Optional[Tuple[float, float]]] = {
        str(name): None for name in robot_names
    }
    for robot_idx, robot_name in enumerate(robot_names):
        if isinstance(decoded_targets, Mapping):
            decoded_target = decoded_targets.get(robot_name)
            if decoded_target is not None:
                target_map[str(robot_name)] = (
                    float(decoded_target[0]),
                    float(decoded_target[1]),
                )
            continue
        frontier_idx = active_assignments.get(
            str(robot_name), active_assignments.get(robot_idx, -1)
        )
        if isinstance(frontier_idx, int) and frontier_idx >= 0:
            target_map[str(robot_name)] = _frontier_target(env, frontier_idx)
    return target_map


def _target_region_outcome(
    *,
    before_snapshot: Dict[str, Any],
    after_snapshot: Dict[str, Any],
    robot_name: str,
    target_xy: Tuple[float, float],
    match_tolerance_m: float = 0.5,
    observe_tolerance_m: float = 0.5,
) -> int:
    future_frontiers = after_snapshot.get("selected_frontiers", [])
    future_frontier_centers = []
    for frontier in future_frontiers:
        centroid = frontier.get("centroid", (0.0, 0.0, 0.0))[:2] if isinstance(frontier, dict) else (float(frontier.centroid.x), float(frontier.centroid.y))
        future_frontier_centers.append(centroid)
    rb1 = after_snapshot.get("robot_positions", {}).get(robot_name)
    self_observed = False
    if rb1 is not None:
        d = ((float(rb1[0]) - float(target_xy[0])) ** 2 + (float(rb1[1]) - float(target_xy[1])) ** 2) ** 0.5
        self_observed = d <= float(observe_tolerance_m)
    return int(
        classify_target_region_outcome(
            target_center_xy=target_xy,
            future_frontier_centers_xy=future_frontier_centers,
            self_observed=self_observed,
            match_tolerance_m=float(match_tolerance_m),
        )
    )


_AUDITED_CONSEQUENCES = (
    "coverage_gain",
    "travel_cost",
    "communication_risk",
    "target_switching_risk",
)


def _summarize_selected_consequence_states(
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Prove that every actual selected point has four explicit states."""

    assigned_points = 0
    complete_points = 0
    state_records = {name: 0 for name in _AUDITED_CONSEQUENCES}
    available = {name: 0 for name in _AUDITED_CONSEQUENCES}
    unavailable_reasons: Dict[str, Dict[str, int]] = {
        name: {} for name in _AUDITED_CONSEQUENCES
    }
    for record in records:
        robots = (
            ((record.get("explanation") or {}).get("robots") or {}).values()
        )
        for robot in robots:
            if not bool(robot.get("assigned")):
                continue
            assigned_points += 1
            predictions = robot.get("predictions") or {}
            point_complete = True
            for name in _AUDITED_CONSEQUENCES:
                state = predictions.get(name)
                if not isinstance(state, dict) or "available" not in state:
                    point_complete = False
                    continue
                state_records[name] += 1
                if bool(state.get("available")):
                    available[name] += 1
                else:
                    reason = str(state.get("reason") or "unspecified")
                    reasons = unavailable_reasons[name]
                    reasons[reason] = reasons.get(reason, 0) + 1
            complete_points += int(point_complete)
    requirements = {
        "actual_selected_points_present": assigned_points > 0,
        "every_selected_point_has_four_state_records": assigned_points > 0
        and complete_points == assigned_points
        and all(count == assigned_points for count in state_records.values()),
    }
    return {
        "assigned_point_count": assigned_points,
        "complete_four_state_point_count": complete_points,
        "state_record_count": state_records,
        "available_prediction_count": available,
        "unavailable_reason_count": unavailable_reasons,
        "requirements": requirements,
        "verdict": "PASS" if all(requirements.values()) else "FAIL",
    }


def _scene_list(scene_list_path: Path, limit: Optional[int]) -> List[str]:
    lines = [line.strip() for line in scene_list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[:limit] if limit is not None else lines


def _write_episode_record_atomic(path: Path, record: Mapping[str, Any]) -> None:
    """Durably publish one completed episode without partial JSON files."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _coverage_mask_digest(mask: np.ndarray) -> str:
    packed = np.packbits(
        np.asarray(mask, dtype=np.uint8).reshape(-1), bitorder="little"
    )
    return hashlib.sha256(packed.tobytes()).hexdigest()


def _pack_coverage_masks(
    masks: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    """Serialize threshold-only mask evidence compactly for later audit."""

    encoded: Dict[str, Any] = {}
    for robot_name, mask in masks.items():
        boolean_mask = np.asarray(mask, dtype=bool)
        packed = np.packbits(
            boolean_mask.astype(np.uint8, copy=False).reshape(-1),
            bitorder="little",
        ).tobytes()
        compressed = zlib.compress(packed, level=9)
        encoded[str(robot_name)] = {
            "shape": [int(value) for value in boolean_mask.shape],
            "bitorder": "little",
            "compression": "zlib",
            "packed_sha256": hashlib.sha256(packed).hexdigest(),
            "covered_cells": int(boolean_mask.sum()),
            "data_base64": base64.b64encode(compressed).decode("ascii"),
        }
    return encoded


def _communication_trace_point(
    snapshot: Mapping[str, Any], *, step: int
) -> Dict[str, Any]:
    agents_payload = snapshot.get("agents", {}) or {}
    agents: Dict[str, Dict[str, Any]] = {}
    for robot_name in sorted(str(name) for name in agents_payload):
        payload = agents_payload.get(robot_name, {}) or {}
        agents[robot_name] = {
            "latency_ms": float(
                payload.get(
                    "comm_latency_mean",
                    payload.get("comm_latency_ms", 0.0),
                )
                or 0.0
            ),
            "latency_p95_ms": float(
                payload.get(
                    "comm_latency_p95",
                    payload.get("comm_latency_ms", 0.0),
                )
                or 0.0
            ),
            "packet_loss_rate": float(
                payload.get(
                    "comm_packet_loss_rate",
                    float(payload.get("comm_packet_loss", 0.0) or 0.0)
                    / 100.0,
                )
                or 0.0
            ),
            "bandwidth_mean_mbps": float(
                payload.get(
                    "comm_bandwidth_mean",
                    payload.get("comm_bandwidth_mbps", 0.0),
                )
                or 0.0
            ),
            "bandwidth_p10_mbps": float(
                payload.get(
                    "comm_bandwidth_p10",
                    payload.get("comm_bandwidth_mbps", 0.0),
                )
                or 0.0
            ),
            "blackout_ratio": float(
                payload.get("comm_blackout_ratio", 0.0) or 0.0
            ),
            "pose_stale": bool(payload.get("pose_stale", False)),
            "connection_status": int(payload.get("comm_status", 2)),
        }
    counters = {
        str(key): int(value)
        for key, value in (
            snapshot.get("comm_delivery_counters", {}) or {}
        ).items()
    }
    server_coverage = float(snapshot.get("coverage_rate", 0.0) or 0.0)
    true_coverage = float(
        snapshot.get("true_coverage_rate", server_coverage) or 0.0
    )
    return {
        "step": int(step),
        "time_s": float(snapshot.get("time_seconds", 0.0) or 0.0),
        "configured_fixed_latency_ms": snapshot.get(
            "comm_fixed_latency_ms"
        ),
        "configured_fixed_packet_loss_percent": snapshot.get(
            "comm_fixed_packet_loss_percent"
        ),
        "packet_accounting": snapshot.get("comm_packet_accounting"),
        "map_update_queue_size": int(
            snapshot.get("map_update_queue_size", 0) or 0
        ),
        "status_update_queue_size": int(
            snapshot.get("status_update_queue_size", 0) or 0
        ),
        "server_coverage": server_coverage,
        "true_coverage": true_coverage,
        "server_coverage_lag": float(
            max(true_coverage - server_coverage, 0.0)
        ),
        "delivery_counters": counters,
        "agents": agents,
    }


def _communication_trace_summary(
    trace: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    agent_samples = [
        payload
        for point in trace
        for payload in (point.get("agents", {}) or {}).values()
    ]

    def finite_values(key: str) -> List[float]:
        return [
            float(payload[key])
            for payload in agent_samples
            if key in payload and math.isfinite(float(payload[key]))
        ]

    def percentile(values: Sequence[float], q: float) -> Optional[float]:
        if not values:
            return None
        return float(np.quantile(np.asarray(values, dtype=np.float64), q))

    latencies = finite_values("latency_ms")
    loss_rates = finite_values("packet_loss_rate")
    bandwidths = finite_values("bandwidth_mean_mbps")
    blackout_ratios = finite_values("blackout_ratio")
    coverage_lags = [
        float(point.get("server_coverage_lag", 0.0) or 0.0)
        for point in trace
    ]
    final_counters = dict(
        (trace[-1].get("delivery_counters", {}) or {}) if trace else {}
    )
    packet_attempts = int(final_counters.get("map_packets_attempted", 0)) + int(
        final_counters.get("status_packets_attempted", 0)
    )
    packet_drops = int(final_counters.get("map_packets_dropped", 0)) + int(
        final_counters.get("status_packets_dropped", 0)
    )
    updates_enqueued = int(final_counters.get("map_updates_enqueued", 0)) + int(
        final_counters.get("status_updates_enqueued", 0)
    )
    updates_delivered = int(final_counters.get("map_updates_delivered", 0)) + int(
        final_counters.get("status_updates_delivered", 0)
    )
    stale_count = sum(bool(payload.get("pose_stale", False)) for payload in agent_samples)
    return {
        "trace_point_count": len(trace),
        "robot_step_sample_count": len(agent_samples),
        "configured_fixed_latency_ms": (
            None if not trace else trace[0].get("configured_fixed_latency_ms")
        ),
        "configured_fixed_packet_loss_percent": (
            None
            if not trace
            else trace[0].get("configured_fixed_packet_loss_percent")
        ),
        "packet_accounting": None if not trace else trace[0].get("packet_accounting"),
        "observed_latency_mean_ms": (
            None if not latencies else float(statistics.fmean(latencies))
        ),
        "observed_latency_p95_ms": percentile(latencies, 0.95),
        "observed_packet_loss_rate_mean": (
            None if not loss_rates else float(statistics.fmean(loss_rates))
        ),
        "observed_bandwidth_mean_mbps": (
            None if not bandwidths else float(statistics.fmean(bandwidths))
        ),
        "observed_bandwidth_p10_mbps": percentile(bandwidths, 0.10),
        "observed_blackout_ratio_mean": (
            None
            if not blackout_ratios
            else float(statistics.fmean(blackout_ratios))
        ),
        "pose_stale_fraction": (
            None if not agent_samples else float(stale_count / len(agent_samples))
        ),
        "server_coverage_lag_mean": (
            None
            if not coverage_lags
            else float(statistics.fmean(coverage_lags))
        ),
        "server_coverage_lag_p95": percentile(coverage_lags, 0.95),
        "server_coverage_lag_max": (
            None if not coverage_lags else float(max(coverage_lags))
        ),
        "packet_attempt_count": packet_attempts,
        "packet_drop_count": packet_drops,
        "realized_packet_drop_rate": (
            None if packet_attempts <= 0 else float(packet_drops / packet_attempts)
        ),
        "update_enqueue_count": updates_enqueued,
        "update_delivery_count": updates_delivered,
        "update_delivery_fraction": (
            None
            if updates_enqueued <= 0
            else float(updates_delivered / updates_enqueued)
        ),
        "final_delivery_counters": final_counters,
        "final_map_queue_size": (
            0 if not trace else int(trace[-1].get("map_update_queue_size", 0))
        ),
        "final_status_queue_size": (
            0
            if not trace
            else int(trace[-1].get("status_update_queue_size", 0))
        ),
        "max_map_queue_size": max(
            (int(point.get("map_update_queue_size", 0)) for point in trace),
            default=0,
        ),
        "max_status_queue_size": max(
            (int(point.get("status_update_queue_size", 0)) for point in trace),
            default=0,
        ),
    }


def _read_rollout_efficiency_state(
    env: Any,
    *,
    cumulative_robot_coverage_masks: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Read evaluator-only outcome state without exposing it to the policy."""

    snapshot = env.get_visualization_state()
    reported_server_coverage = float(
        snapshot.get("coverage_rate", getattr(env, "coverage_rate", 0.0))
    )
    # true_coverage_rate is used only after an action for outcome evaluation;
    # model inference continues to consume the causal server belief.
    true_coverage = float(
        snapshot.get("true_coverage_rate", reported_server_coverage)
    )
    path_m = float(
        snapshot.get(
            "path_length_meters", getattr(env, "path_length_meters", 0.0)
        )
        or 0.0
    )
    time_s = float(
        snapshot.get("time_seconds", getattr(env, "time_seconds", 0.0))
        or 0.0
    )
    ground_truth = np.asarray(snapshot.get("ground_truth_map"))
    if ground_truth.ndim != 2:
        raise RuntimeError("ground_truth_map must be a 2-D occupancy grid")
    reference_free = ground_truth == 0
    reference_free_cells = int(reference_free.sum())
    if reference_free_cells <= 0:
        raise RuntimeError("ground_truth_map has no reference-free cells")
    fused_map_value = snapshot.get("global_map")
    fused_map = (
        None
        if fused_map_value is None
        else np.asarray(fused_map_value)
    )
    robot_paths = {
        str(name): float(value)
        for name, value in (
            snapshot.get("robot_path_length_meters", {}) or {}
        ).items()
    }
    local_maps = snapshot.get("robot_local_maps", {}) or {}
    robot_names = [
        str(name) for name in snapshot.get("robot_names", list(local_maps))
    ]
    ordered_local_maps: Dict[str, np.ndarray] = {}
    for robot_name in robot_names:
        local_map = np.asarray(local_maps.get(robot_name))
        if local_map.shape != ground_truth.shape:
            raise RuntimeError(
                "robot-local and ground-truth coverage grids must match: "
                f"{robot_name} {local_map.shape} != {ground_truth.shape}"
            )
        ordered_local_maps[robot_name] = local_map
    if fused_map is not None and fused_map.shape == ground_truth.shape:
        map_coverage = summarize_fused_actual_coverage_maps(
            ground_truth_map=ground_truth,
            fused_map=fused_map,
            robot_local_maps=ordered_local_maps,
        )
        server_coverage = float(map_coverage["server_coverage"])
        actual_coverage = float(map_coverage["actual_coverage"])
        fused_covered_cells = int(map_coverage["fused_covered_cells"])
        robot_masks = dict(map_coverage.pop("_robot_coverage_masks"))
        coverage_quality = {
            key: value
            for key, value in map_coverage.items()
            if key
            not in {
                "reference_free_cells",
                "fused_covered_cells",
                "server_coverage",
                "actual_coverage",
            }
        }
    else:
        server_coverage = reported_server_coverage
        fused_covered_cells = int(
            round(server_coverage * reference_free_cells)
        )
        robot_masks = {
            name: (local_map == 0) & reference_free
            for name, local_map in ordered_local_maps.items()
        }
        coverage_quality = summarize_robot_coverage_masks(
            robot_masks,
            valid_mask=reference_free,
            overlap_denominator_cells=fused_covered_cells,
        )
        actual_coverage = float(
            coverage_quality["covered_union_cells"] / reference_free_cells
        )
    # ``robot_local_maps`` are mutable beliefs, not an observation ledger: a
    # later occupied hit may overwrite a cell that was previously observed as
    # traversable.  MR-SPACE Actual Coverage is the episode-wide union of
    # genuinely observed GT-free cells, so preserve that union monotonically
    # outside the environment and derive all robot contribution/overlap fields
    # from it.  Fused/server coverage deliberately remains delivery-aware.
    if cumulative_robot_coverage_masks is not None:
        unexpected = sorted(
            set(cumulative_robot_coverage_masks) - set(robot_masks)
        )
        if unexpected:
            raise RuntimeError(
                "cumulative coverage contains unknown robots: "
                + ", ".join(unexpected)
            )
        for robot_name, mask in robot_masks.items():
            observed = np.asarray(mask, dtype=bool)
            previous = cumulative_robot_coverage_masks.get(robot_name)
            if previous is None:
                cumulative_robot_coverage_masks[robot_name] = observed.copy()
            else:
                if np.asarray(previous).shape != observed.shape:
                    raise RuntimeError(
                        "cumulative robot coverage grid shape changed: "
                        f"{robot_name}"
                    )
                np.logical_or(previous, observed, out=previous)
        robot_masks = {
            name: np.asarray(mask, dtype=bool)
            for name, mask in cumulative_robot_coverage_masks.items()
        }
        coverage_quality = summarize_robot_coverage_masks(
            robot_masks,
            valid_mask=reference_free,
            overlap_denominator_cells=fused_covered_cells,
        )
        actual_coverage = float(
            coverage_quality["covered_union_cells"] / reference_free_cells
        )
    map_resolution_m = float(
        getattr(getattr(env, "visual_env", None), "map_resolution", 1.0)
    )
    if not math.isfinite(map_resolution_m) or map_resolution_m <= 0.0:
        raise RuntimeError("map resolution must be finite and positive")
    snapshot_agents = snapshot.get("agents", {}) or {}
    battery_soc_by_robot: Dict[str, Optional[float]] = {}
    for index, robot_name in enumerate(robot_names):
        agent = snapshot_agents.get(robot_name, {}) or {}
        value = agent.get("battery_soc")
        if value is None and index < len(getattr(env, "power_status", ())):
            value = getattr(env.power_status[index], "soc_percent", None)
        battery_soc_by_robot[robot_name] = (
            None if value is None else float(value)
        )
    depleted_robot_count = sum(
        value is not None and value <= 0.0
        for value in battery_soc_by_robot.values()
    )
    for name, value in (
        ("server_coverage", server_coverage),
        ("actual_coverage", actual_coverage),
        ("true_coverage", true_coverage),
    ):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise RuntimeError(f"{name} must be finite and within [0, 1]")
    for name, value in (("path_m", path_m), ("time_s", time_s)):
        if not math.isfinite(value) or value < 0.0:
            raise RuntimeError(f"{name} must be finite and nonnegative")
    return {
        "server_coverage": server_coverage,
        "reported_server_coverage": reported_server_coverage,
        "actual_coverage": actual_coverage,
        "true_coverage": true_coverage,
        "path_m": path_m,
        "time_s": time_s,
        "robot_path_m": robot_paths,
        "reference_free_cells": reference_free_cells,
        "fused_covered_cells": fused_covered_cells,
        "map_resolution_m": map_resolution_m,
        "cell_area_m2": float(map_resolution_m * map_resolution_m),
        "map_update_queue_size": int(
            snapshot.get("map_update_queue_size", 0) or 0
        ),
        "frontier_count": int(
            len(
                (
                    snapshot.get("selected_frontiers")
                    if snapshot.get("selected_frontiers") is not None
                    else getattr(env, "selected_frontiers", ())
                )
                or ()
            )
        ),
        "robot_count": int(len(robot_names)),
        "battery_soc_by_robot": battery_soc_by_robot,
        "depleted_robot_count": int(depleted_robot_count),
        **coverage_quality,
        "coverage_mask_sha256": {
            name: _coverage_mask_digest(mask)
            for name, mask in robot_masks.items()
        },
        "_communication_trace_point": _communication_trace_point(
            snapshot, step=int(snapshot.get("step_count", 0) or 0)
        ),
        "_robot_coverage_masks": robot_masks,
    }


def _relative_efficiency_point(
    state: Mapping[str, Any],
    origin: Mapping[str, Any],
    *,
    step: int,
) -> Dict[str, Any]:
    path_m = float(state["path_m"]) - float(origin["path_m"])
    time_s = float(state["time_s"]) - float(origin["time_s"])
    if path_m < -1.0e-9 or time_s < -1.0e-9:
        raise RuntimeError("rollout cumulative path/time moved backwards")
    robot_paths = {
        str(name): float(value)
        - float((origin.get("robot_path_m", {}) or {}).get(name, 0.0))
        for name, value in (state.get("robot_path_m", {}) or {}).items()
    }
    if any(value < -1.0e-9 for value in robot_paths.values()):
        raise RuntimeError("rollout cumulative per-robot path moved backwards")
    return {
        "step": int(step),
        "server_coverage": float(state["server_coverage"]),
        "reported_server_coverage": float(
            state.get("reported_server_coverage", state["server_coverage"])
        ),
        "actual_coverage": float(state["actual_coverage"]),
        "true_coverage": float(state["true_coverage"]),
        "path_m": float(max(path_m, 0.0)),
        "time_s": float(max(time_s, 0.0)),
        "robot_path_m": {
            name: float(max(value, 0.0)) for name, value in robot_paths.items()
        },
        "reference_free_cells": int(state["reference_free_cells"]),
        "fused_covered_cells": int(state["fused_covered_cells"]),
        "map_resolution_m": float(state["map_resolution_m"]),
        "cell_area_m2": float(state["cell_area_m2"]),
        "map_update_queue_size": int(
            state.get("map_update_queue_size", 0)
        ),
        "frontier_count": int(state.get("frontier_count", 0)),
        "robot_count": int(state.get("robot_count", 0)),
        "battery_soc_by_robot": dict(
            state.get("battery_soc_by_robot", {})
        ),
        "depleted_robot_count": int(
            state.get("depleted_robot_count", 0)
        ),
        "per_robot_covered_cells": dict(state["per_robot_covered_cells"]),
        "per_robot_coverage_fraction_of_union": dict(
            state["per_robot_coverage_fraction_of_union"]
        ),
        "per_robot_unique_contribution_cells": dict(
            state["per_robot_unique_contribution_cells"]
        ),
        "per_robot_unique_contribution_fraction_of_union": dict(
            state["per_robot_unique_contribution_fraction_of_union"]
        ),
        "agent_observed_cell_balance": state[
            "agent_observed_cell_balance"
        ],
        "covered_union_cells": int(state["covered_union_cells"]),
        "covered_by_two_or_more_cells": int(
            state["covered_by_two_or_more_cells"]
        ),
        "overlap_redundancy": float(state["overlap_redundancy"]),
        "overlap_denominator_cells": int(
            state["overlap_denominator_cells"]
        ),
        "overlap_denominator_source": str(
            state["overlap_denominator_source"]
        ),
        "coverage_mask_sha256": dict(state["coverage_mask_sha256"]),
    }


def _attach_new_threshold_mask_evidence(
    point: Dict[str, Any],
    state: Mapping[str, Any],
    recorded_thresholds: set[float],
) -> None:
    newly_reached = [
        threshold
        for threshold in (0.90, 0.95)
        if threshold not in recorded_thresholds
        and float(point["server_coverage"]) >= threshold
    ]
    if not newly_reached:
        return
    point["coverage_mask_packbits"] = _pack_coverage_masks(
        state["_robot_coverage_masks"]
    )
    point["coverage_mask_thresholds"] = newly_reached
    recorded_thresholds.update(newly_reached)


def _record_observation_scan_events(
    recorder: RobotStepObservationRedundancy,
    events: Any,
    *,
    expected_step: int,
) -> Dict[str, Any]:
    """Validate real scan provenance and merge it at the macro-step boundary."""

    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise RuntimeError("observation_events must be a sequence")
    source_counts: Dict[str, int] = {}
    for event in events:
        if not isinstance(event, Mapping):
            raise RuntimeError("each observation event must be a mapping")
        if event.get("scan_event_schema") != "lite_grid_scan_cells.v1":
            raise RuntimeError("unsupported or missing observation scan schema")
        event_step = int(event.get("step", -1))
        if event_step != int(expected_step):
            raise RuntimeError(
                "observation event macro step mismatch: "
                f"{event_step} != {int(expected_step)}"
            )
        capture_time_s = float(event.get("capture_time_s", float("nan")))
        if not math.isfinite(capture_time_s) or capture_time_s < 0.0:
            raise RuntimeError(
                "observation event capture_time_s must be finite and nonnegative"
            )
        scan_source = str(event.get("scan_source", "")).strip()
        if scan_source not in {"grid", "habitat_lidar"}:
            raise RuntimeError(
                f"unsupported observation scan_source={scan_source!r}"
            )
        robot_id = str(event.get("robot_id", "")).strip()
        if not robot_id:
            raise RuntimeError("observation event robot_id must be non-empty")
        cells = event.get("observed_cells_rc")
        if isinstance(cells, (str, bytes)) or not isinstance(cells, Sequence):
            raise RuntimeError("observed_cells_rc must be a sequence")
        normalized_cells = [tuple(cell) for cell in cells]
        declared_count = int(event.get("observed_cell_count", -1))
        if declared_count != len(normalized_cells):
            raise RuntimeError(
                "observation event cell count mismatch: "
                f"{declared_count} != {len(normalized_cells)}"
            )
        if len(set(normalized_cells)) != len(normalized_cells):
            raise RuntimeError(
                "one physical scan must deduplicate repeated ray cells"
            )
        recorder.record(robot_id, event_step, normalized_cells)
        source_counts[scan_source] = source_counts.get(scan_source, 0) + 1
    return {
        "scan_count": int(len(events)),
        "scan_source_counts": source_counts,
    }


def _attach_observation_redundancy_summary(
    point: Dict[str, Any],
    recorder: Optional[RobotStepObservationRedundancy],
    *,
    scan_count: int,
    scan_source_counts: Mapping[str, int],
) -> None:
    point["observation_redundancy_available"] = recorder is not None
    point["observation_scan_count"] = int(scan_count)
    point["observation_scan_source_counts"] = {
        str(name): int(value) for name, value in scan_source_counts.items()
    }
    if recorder is not None:
        point.update(recorder.summary())


def _model_requires_visual_belief(
    model: Optional[CollaborativeScorer],
) -> bool:
    """Whether the checkpoint's default forward requires a spatial belief."""

    if model is None:
        return False
    # The camera-coverage aux block is computed from the runtime belief, so a
    # camera-enabled checkpoint cannot run without it (its aux width contract
    # would be violated by a silently missing block).
    if bool(getattr(model, "camera_seen_features_enabled", False)):
        return True
    if getattr(model, "spatial_completion_fusion", None) is None:
        return False
    gates = getattr(model, "spatial_completion_gates", {}) or {}
    return float(gates.get("g_map", 0.0)) > 0.0


def _resolve_visual_scene_glb(
    map_yaml: str | Path,
    *,
    data_path: str | Path,
    scene_glb_root: Optional[str | Path] = None,
) -> Path:
    """Resolve the Habitat mesh without trusting stale machine-local paths."""

    map_path = Path(map_yaml).expanduser().resolve()
    metadata_paths = (
        map_path.with_name("sim_config.yaml"),
        map_path.with_name("habitat_alignment.yaml"),
    )
    for metadata_path in metadata_paths:
        if not metadata_path.is_file():
            continue
        payload = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
        if not isinstance(payload, Mapping):
            continue
        for key in ("scene_glb", "scene", "scene_path", "glb_path"):
            raw = payload.get(key)
            if not isinstance(raw, str) or not raw.strip():
                continue
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute():
                candidate = metadata_path.parent / candidate
            candidate = candidate.resolve()
            if candidate.is_file():
                return candidate

    map_name = map_path.parent.name
    identity = map_name[:-5] if map_name.endswith("_auto") else map_name
    parts = identity.split("_", 2)
    scene_id = parts[-1]
    numeric_id = parts[1] if len(parts) >= 3 else ""
    roots = []
    for raw_root in (scene_glb_root, data_path):
        if raw_root is None:
            continue
        root = Path(raw_root).expanduser().resolve()
        if root not in roots:
            roots.append(root)
    direct_candidates: list[Path] = []
    for root in roots:
        if identity.startswith("hm3d_") and numeric_id:
            direct_candidates.extend(
                (
                    root / f"{numeric_id}-{scene_id}" / f"{scene_id}.basis.glb",
                    root
                    / "hm3d"
                    / "train"
                    / f"{numeric_id}-{scene_id}"
                    / f"{scene_id}.basis.glb",
                    root
                    / "hm3d"
                    / "val"
                    / f"{numeric_id}-{scene_id}"
                    / f"{scene_id}.basis.glb",
                )
            )
        elif identity.startswith("mp3d_"):
            direct_candidates.extend(
                (
                    root / scene_id / f"{scene_id}.glb",
                    root / "mp3d" / scene_id / f"{scene_id}.glb",
                )
            )
        elif identity.startswith("hssd_"):
            hssd_full_id = identity[len("hssd_") :]
            direct_candidates.extend(
                (
                    root / "scenes" / f"{hssd_full_id}.scene_instance.json",
                    root / "hssd" / "scenes" / f"{hssd_full_id}.scene_instance.json",
                    root / "scenes-uncluttered" / f"{hssd_full_id}.scene_instance.json",
                    root / "hssd" / "scenes-uncluttered" / f"{hssd_full_id}.scene_instance.json",
                )
            )
    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate.resolve()

    patterns = (
        f"**/{scene_id}.basis.glb",
        f"**/{scene_id}.glb",
    )
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in patterns:
            matches = sorted(root.glob(pattern))
            if matches:
                return matches[0].resolve()
    raise FileNotFoundError(
        f"cannot resolve Habitat scene GLB for map {map_path}; "
        "set --visual-data-path or --scene-glb-root"
    )


# Opt-in lidar blind-spot protocol (asym branch).  ``None`` = legacy behaviour.
_BLIND_SPOT_CONFIG: Optional[Dict[str, Any]] = None


def _install_blind_spot_protocol(env: Any, map_yaml: str) -> Any:
    if _BLIND_SPOT_CONFIG is None:
        return env
    from st_entrygraph_lite.blind_spots import install_blind_spots

    env._blind_spot_install = install_blind_spots(
        env.visual_env,
        footprints_dir=Path(_BLIND_SPOT_CONFIG["footprints_dir"]),
        map_yaml=map_yaml,
        kinds=_BLIND_SPOT_CONFIG["kinds"],
        correction=_BLIND_SPOT_CONFIG["correction"],
        risk_memory_mode=str(_BLIND_SPOT_CONFIG.get("risk_memory_mode", "auto")),
        online_rgbd_mode=bool(_BLIND_SPOT_CONFIG.get("strict_online_rgbd", False)),
        camera_range_m=float(_BLIND_SPOT_CONFIG["camera_range_m"]),
        segformer_cache_dir=(
            None
            if bool(_BLIND_SPOT_CONFIG.get("strict_online_rgbd", False))
            else _BLIND_SPOT_CONFIG.get("segformer_cache_dir")
        ),
        segformer_rule=str(_BLIND_SPOT_CONFIG.get("segformer_rule", "argmax")),
        # v12 eval: track the team camera-seen mask (same env switch as the vis_v1 collector);
        # unset -> legacy install, byte-identical behaviour.
        camera_features=os.environ.get("BLIND_SPOT_CAMERA_FEATURES") == "1",
        **_BLIND_SPOT_CONFIG.get("hazard_kwargs", {}),
    )
    if bool(_BLIND_SPOT_CONFIG.get("strict_online_rgbd", False)):
        env._strict_online_rgbd = True
    return env


def _make_rollout_env(
    *,
    map_yaml: str,
    robots: int,
    scene_seed: Optional[int],
    target_switch_replan_distance_m: Optional[float],
    target_match_tolerance_m: float,
    simulate_comm_delivery: bool,
    comm_max_range_m: Optional[float],
    comm_fixed_latency_ms: Optional[float],
    comm_fixed_packet_loss_percent: Optional[float],
    live_resource_belief: bool,
    strict_map_delivery: bool,
    visual_world_belief: bool,
    vision_mode: str,
    vision_address: str,
    visual_data_path: str | Path,
    scene_glb_root: Optional[str | Path],
    visual_width: int,
    visual_height: int,
    visual_gpu_device_id: int,
    realism_profile: str,
) -> LiteRLExploreEnv:
    """Build either the bit-compatible Lite env or an RGB-D visual env."""

    profile_kwargs = realism_environment_kwargs(realism_profile)
    adapter_profile_keys = {
        "simulate_comm_delivery",
        "live_resource_belief",
        "strict_map_delivery",
        "frontier_failure_cooldown_updates",
        "frontier_failure_cooldown_radius_m",
    }
    visual_profile_kwargs = {
        key: value
        for key, value in profile_kwargs.items()
        if key not in adapter_profile_keys
    }
    adapter_kwargs = {
        "target_switch_replan_distance_m": target_switch_replan_distance_m,
        "target_match_tolerance_m": float(target_match_tolerance_m),
        "simulate_comm_delivery": bool(simulate_comm_delivery),
        "comm_max_range_m": comm_max_range_m,
        "comm_fixed_latency_ms": comm_fixed_latency_ms,
        "comm_fixed_packet_loss_percent": comm_fixed_packet_loss_percent,
        "live_resource_belief": bool(live_resource_belief),
        "strict_map_delivery": bool(strict_map_delivery),
    }
    for key in (
        "frontier_failure_cooldown_updates",
        "frontier_failure_cooldown_radius_m",
    ):
        if key in profile_kwargs:
            adapter_kwargs[key] = profile_kwargs[key]
    if not visual_world_belief:
        return _install_blind_spot_protocol(
            make_lite_rl_explore_env(
                map_yaml=map_yaml,
                num_agents=robots,
                seed=scene_seed,
                **visual_profile_kwargs,
                **adapter_kwargs,
            ),
            map_yaml,
        )

    mode = str(vision_mode)
    if mode not in {"embedded", "ipc"}:
        raise ValueError("vision_mode must be embedded or ipc")
    scene_glb = _resolve_visual_scene_glb(
        map_yaml,
        data_path=visual_data_path,
        scene_glb_root=scene_glb_root,
    )
    visual_kwargs: Dict[str, Any] = {
        "num_agents": int(robots),
        "map_yaml": map_yaml,
        "scene_glb": str(scene_glb),
        "data_path": str(visual_data_path),
        "width": int(visual_width),
        "height": int(visual_height),
        "gpu_device_id": int(visual_gpu_device_id),
        "seed": scene_seed,
        "render_mode": mode,
        # Deployment semantics must come from SegFormer, never Habitat GT.
        "gt_semantic_diagnostic": False,
    }
    visual_kwargs.update(visual_profile_kwargs)
    if mode == "ipc":
        client = HabitatVisionClient(address=str(vision_address))
        ping = client.ping()
        expected_robot_ids = {
            f"robot_{index + 1}" for index in range(int(robots))
        }
        actual_robot_ids = {
            str(value) for value in ping.get("robot_ids", ())
        }
        if actual_robot_ids != expected_robot_ids:
            client.close()
            raise RuntimeError(
                "Habitat vision sidecar robot IDs do not match rollout: "
                f"{sorted(actual_robot_ids)} != {sorted(expected_robot_ids)}"
            )
        sidecar_map = ping.get("map_yaml")
        if (
            sidecar_map is None
            or Path(str(sidecar_map)).expanduser().resolve()
            != Path(map_yaml).expanduser().resolve()
        ):
            client.close()
            raise RuntimeError(
                "Habitat vision sidecar map does not match rollout scene: "
                f"{sidecar_map!r} != {map_yaml!r}"
            )
        if ping.get("gt_semantic_diagnostic_enabled") is True:
            client.close()
            raise RuntimeError(
                "deployment rollout refuses a sidecar with GT semantic diagnostic enabled"
            )
        visual_kwargs["vision_client"] = client
    visual_env = MultiLiteVisualEnv(**visual_kwargs)
    return _install_blind_spot_protocol(
        LiteRLExploreEnv(
            visual_env=visual_env,
            rng_seed=scene_seed,
            **adapter_kwargs,
        ),
        map_yaml,
    )


def _parse_counterfactual_rerank_specs(
    raw_specs: Sequence[str],
) -> list[Dict[str, Any]]:
    """Parse name:mode:rerank:score:gain:travel:comm:switch specs."""

    parsed: list[Dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_specs:
        parts = str(raw).split(":")
        if len(parts) != 8:
            raise ValueError(
                "counterfactual rerank spec requires "
                "name:mode:rerank:score:gain:travel:comm:switch"
            )
        name, mode = parts[:2]
        if not name or name in seen:
            raise ValueError("counterfactual rerank names must be unique and nonempty")
        if mode not in {"borda", "nash"}:
            raise ValueError("counterfactual rerank mode must be borda or nash")
        values = [float(value) for value in parts[2:]]
        if values[0] <= 0.0 or any(value < 0.0 for value in values[1:]):
            raise ValueError("counterfactual rerank weights must be nonnegative")
        if not any(value > 0.0 for value in values[2:]):
            raise ValueError("counterfactual physical head weights cannot all be zero")
        seen.add(name)
        parsed.append(
            {
                "name": name,
                "mode": mode,
                "rerank_weight": values[0],
                "score_weight": values[1],
                "head_weights": {
                    "coverage_gain": values[2],
                    "travel_cost": values[3],
                    "communication_risk": values[4],
                    "target_switching_risk": values[5],
                },
            }
        )
    return parsed


def _finalize_consequence_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    required = {
        "coverage_gain",
        "travel_cost",
        "communication_risk",
        "target_switching_risk",
    }
    reported = set(summary.get("consequences") or {})
    missing = sorted(required - reported)
    summary["required_consequences"] = sorted(required)
    summary["missing_required_consequences"] = missing
    summary["verdict"] = (
        "PASS"
        if not missing
        and bool(summary.get("all_reported_consequences_better_than_random"))
        else "FAIL"
    )
    return summary


def evaluate_rollouts(
    *,
    model_path: Optional[Path],
    scene_list: Path,
    robots: int,
    max_steps: int,
    device: str,
    require_exact_state_dict: bool = False,
    stop_at_true_coverage: Optional[float] = None,
    stop_at_fused_coverage: Optional[float] = None,
    latency_warmup_decisions: int = 0,
    episode_output_dir: Optional[Path] = None,
    protocol_fingerprint: Optional[str] = None,
    campaign_manifest_sha256: Optional[str] = None,
    campaign_manifest_payload_sha256: Optional[str] = None,
    code_tree_sha256: Optional[str] = None,
    worker_id: Optional[str] = None,
    campaign_kind: Optional[str] = None,
    episode_schema: Optional[str] = None,
    scene_limit: Optional[int] = None,
    scene_start: int = 0,
    scene_indices: Optional[Sequence[int]] = None,
    emit_merge_components: bool = False,
    switch_penalty_alpha: float = 0.0,
    switch_penalty_warmup_steps: int = 0,
    comm_penalty_beta: float = 0.0,
    consequence_rerank_weight: float = 0.0,
    consequence_rerank_score_weight: float = 1.0,
    consequence_rerank_mode: str = "borda",
    consequence_rerank_head_weights: Optional[Mapping[str, float]] = None,
    use_env_replan_cost: bool = True,
    target_switch_replan_distance_m: Optional[float] = None,
    target_match_tolerance_m: float = 1.5,
    scorer: str = "model",
    assignment_decode: str = "hungarian",
    switch_penalty_mode: str = "head",
    switch_penalty_const: float = 0.15,
    switch_penalty_head_transform: str = "sigmoid",
    switch_advantage_enabled: bool = False,
    switch_advantage_margin: float = 0.0,
    strict_const_hysteresis: bool = False,
    simulate_comm_delivery: bool = False,
    comm_max_range_m: Optional[float] = None,
    comm_fixed_latency_ms: Optional[float] = None,
    comm_fixed_packet_loss_percent: Optional[float] = None,
    live_resource_belief: bool = False,
    strict_map_delivery: bool = False,
    realism_profile: str = "legacy",
    visual_world_belief: bool = False,
    segformer_checkpoint: Optional[Path] = None,
    visual_ontology_json: Optional[Path] = None,
    visual_runtime_contract_path: Optional[Path] = None,
    segformer_device: str = "cpu",
    vision_mode: str = "embedded",
    vision_address: str = "/tmp/habitat_vision.sock",
    visual_data_path: str | Path = "data",
    scene_glb_root: Optional[str | Path] = None,
    visual_width: int = 320,
    visual_height: int = 240,
    visual_gpu_device_id: int = 0,
    spatial_patch_size: int = 80,
    spatial_patch_resolution_m: float = 0.5,
    forward_frontier_mask: str = "valid",
    teacher_gain_key: str = "future_coverage_gain",
    teacher_norm_mode: str = "global",
    history_embedding_source: str = "zeros",
    baseline_beta: float = 1.0,
    baseline_visibility_radius_m: float = 3.0,
    rrt_information_multiplier: float = 3.0,
    rrt_hysteresis_radius_m: float = 3.0,
    rrt_hysteresis_gain: float = 2.0,
    coexplore_size_weight: float = 1.0,
    coexplore_distance_weight: float = 1.0,
    coexplore_spread_weight: float = 1.0,
    seed: Optional[int] = 0,
    consequence_audit: bool = False,
    consequence_inputs_mode: str = "auto",
    disabled_consequence_heads: Sequence[str] = (),
    consequence_execution_horizon_m: Optional[float] = None,
    ncm_checkpoint: Optional[Path] = None,
    allow_ncm_robot_count_ood: bool = False,
    allow_ncm_canvas_size_ood: bool = False,
    owned_rl_checkpoint: Optional[Path] = None,
    owned_rl_ownership_bias_per_meter: float = 1.0,
    counterfactual_rerank_specs: Optional[
        Sequence[Mapping[str, Any]]
    ] = None,
    oracle_weight_candidate_count: int = 8,
    oracle_weight_seed: int = 20260720,
    oracle_fixed_weight_index: int = 0,
    oracle_joint_shortlist: int = 12,
    oracle_joint_max_actions: int = 0,
    oracle_hstep_horizon: int = 2,
    oracle_hstep_beam_width: int = 8,
    oracle_hstep_shortlist: int = 4,
    oracle_hstep_discount: float = 1.0,
    oracle_branch_isolation_audit: bool = False,
    spatial_completion_intervention: str = "checkpoint",
) -> Dict[str, Any]:
    disabled_consequence_heads = tuple(
        str(name) for name in disabled_consequence_heads
    )
    if len(set(disabled_consequence_heads)) != len(
        disabled_consequence_heads
    ):
        raise ValueError("disabled consequence heads must be unique")
    if len(disabled_consequence_heads) > 1:
        raise ValueError(
            "formal rollout supports one exact consequence-head intervention "
            "at a time"
        )
    unknown_disabled_heads = sorted(
        set(disabled_consequence_heads) - set(DEPLOYABLE_CONSEQUENCE_HEADS)
    )
    if unknown_disabled_heads:
        raise ValueError(
            f"unknown disabled consequence heads: {unknown_disabled_heads}"
        )
    if disabled_consequence_heads and scorer != "model":
        raise ValueError(
            "consequence-head intervention requires scorer='model'"
        )
    for name, value in (
        ("stop_at_true_coverage", stop_at_true_coverage),
        ("stop_at_fused_coverage", stop_at_fused_coverage),
    ):
        if value is not None and (
            not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"{name} must be within [0, 1]")
    if (
        stop_at_true_coverage is not None
        and stop_at_fused_coverage is not None
        and not math.isclose(
            float(stop_at_true_coverage),
            float(stop_at_fused_coverage),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
    ):
        raise ValueError(
            "legacy and fused stop coverage thresholds must agree"
        )
    # ``stop_at_true_coverage`` remains a CLI/API compatibility alias.  Formal
    # completion is always evaluated against the delivery-aware fused map.
    stop_coverage = (
        stop_at_fused_coverage
        if stop_at_fused_coverage is not None
        else stop_at_true_coverage
    )
    if int(latency_warmup_decisions) < 0:
        raise ValueError("latency_warmup_decisions must be nonnegative")
    if comm_fixed_latency_ms is not None and (
        not math.isfinite(float(comm_fixed_latency_ms))
        or float(comm_fixed_latency_ms) < 0.0
    ):
        raise ValueError("comm_fixed_latency_ms must be finite and nonnegative")
    if comm_fixed_packet_loss_percent is not None and (
        not math.isfinite(float(comm_fixed_packet_loss_percent))
        or not 0.0 <= float(comm_fixed_packet_loss_percent) <= 100.0
    ):
        raise ValueError(
            "comm_fixed_packet_loss_percent must be finite and within [0, 100]"
        )

    from graph_scorer import grid_planner as _grid_planner

    _astar_backend_init = _grid_planner.warmup_astar_backend(strict=False)
    print(
        f"[astar-backend] active={_astar_backend_init['active_backend']} "
        f"cache={_astar_backend_init['cache_enabled']} "
        f"req_numba={_astar_backend_init['requested_numba']} "
        f"strict={_astar_backend_init['strict_numba']} "
        f"err={_astar_backend_init['error']}",
        flush=True,
    )
    for name, value in (
        ("protocol_fingerprint", protocol_fingerprint),
        ("campaign_manifest_sha256", campaign_manifest_sha256),
        (
            "campaign_manifest_payload_sha256",
            campaign_manifest_payload_sha256,
        ),
        ("code_tree_sha256", code_tree_sha256),
    ):
        if value is not None and (
            len(str(value)) != 64
            or any(character not in "0123456789abcdef" for character in str(value))
        ):
            raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    if episode_output_dir is not None:
        Path(episode_output_dir).mkdir(parents=True, exist_ok=True)
    _validate_oracle_configuration(
        scorer=scorer,
        assignment_decode=assignment_decode,
        oracle_weight_candidate_count=oracle_weight_candidate_count,
        oracle_fixed_weight_index=oracle_fixed_weight_index,
        oracle_joint_shortlist=oracle_joint_shortlist,
        oracle_joint_max_actions=oracle_joint_max_actions,
        oracle_hstep_horizon=oracle_hstep_horizon,
        oracle_hstep_beam_width=oracle_hstep_beam_width,
        oracle_hstep_shortlist=oracle_hstep_shortlist,
        oracle_hstep_discount=oracle_hstep_discount,
        switch_penalty_alpha=switch_penalty_alpha,
        comm_penalty_beta=comm_penalty_beta,
        consequence_rerank_weight=consequence_rerank_weight,
        switch_advantage_enabled=switch_advantage_enabled,
    )
    if seed is not None:
        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
    realism_profile = str(realism_profile).strip().lower()
    profile_environment_kwargs = realism_environment_kwargs(realism_profile)
    simulate_comm_delivery = bool(
        profile_environment_kwargs.get(
            "simulate_comm_delivery", simulate_comm_delivery
        )
    )
    live_resource_belief = bool(
        profile_environment_kwargs.get(
            "live_resource_belief", live_resource_belief
        )
    )
    strict_map_delivery = bool(
        profile_environment_kwargs.get(
            "strict_map_delivery", strict_map_delivery
        )
    )
    if (
        comm_fixed_latency_ms is not None
        or comm_fixed_packet_loss_percent is not None
    ) and not (
        simulate_comm_delivery
        and live_resource_belief
        and strict_map_delivery
    ):
        raise ValueError(
            "fixed communication impairment requires simulate_comm_delivery, "
            "live_resource_belief, and strict_map_delivery"
        )
    torch_device = torch.device(device)
    if scorer == "model":
        if model_path is None:
            raise ValueError("model_path is required for scorer='model'")
        model, model_aux_contract = _load_model(
            model_path,
            torch_device,
            require_exact_state_dict=bool(require_exact_state_dict),
        )
        _apply_spatial_completion_intervention(
            model, spatial_completion_intervention
        )
    else:
        if str(spatial_completion_intervention) != "checkpoint":
            raise ValueError(
                "spatial completion intervention requires scorer='model'"
            )
        model, model_aux_contract = None, None
    requires_visual_belief = _model_requires_visual_belief(model)
    # camera_off in the Lite env: the belief runtime is still built (same
    # SegFormer/ontology contract checks) but fed no frame; see _camera_off_belief.
    camera_off_lite = str(spatial_completion_intervention) == "camera_off" and not bool(
        visual_world_belief
    )
    if requires_visual_belief and not bool(visual_world_belief) and not camera_off_lite:
        raise ValueError(
            "checkpoint has spatial_completion_g_map>0; enable "
            "visual_world_belief with a local SegFormer/ontology contract"
        )
    visual_runtime: Optional[RuntimeVisualWorldBelief] = None
    resolved_visual_contract: Optional[Dict[str, Any]] = None
    if visual_world_belief or camera_off_lite:
        if scorer != "model" or model is None:
            raise ValueError("visual_world_belief requires scorer='model'")
        if segformer_checkpoint is None or not Path(
            segformer_checkpoint
        ).expanduser().is_dir():
            raise FileNotFoundError(
                "visual_world_belief requires a local SegFormer checkpoint directory"
            )
        if visual_ontology_json is None or not Path(
            visual_ontology_json
        ).expanduser().is_file():
            raise FileNotFoundError(
                "visual_world_belief requires a visual ontology JSON"
            )
        if int(visual_width) <= 0 or int(visual_height) <= 0:
            raise ValueError("visual width/height must be positive")
        visual_runtime = RuntimeVisualWorldBelief.from_segformer(
            segformer_checkpoint,
            visual_ontology_json,
            device=str(segformer_device),
        )
        visual_runtime.map_only = bool(camera_off_lite)
        embedded_contract = getattr(
            model, "checkpoint_visual_runtime_contract", None
        )
        external_contract = (
            None
            if visual_runtime_contract_path is None
            else load_visual_runtime_contract(visual_runtime_contract_path)
        )
        if embedded_contract is not None:
            embedded_contract = validate_visual_runtime_contract(
                embedded_contract
            )
        if embedded_contract is not None and external_contract is not None:
            if embedded_contract["contract_sha256"] != external_contract[
                "contract_sha256"
            ]:
                raise ValueError(
                    "external visual runtime contract differs from checkpoint"
                )
        resolved_visual_contract = (
            embedded_contract
            if embedded_contract is not None
            else external_contract
        )
        if resolved_visual_contract is None:
            raise ValueError(
                "visual rollout requires a checkpoint-embedded or explicit "
                "visual_runtime_contract"
            )
        resolved_visual_contract = validate_visual_runtime_contract(
            resolved_visual_contract,
            encoder=visual_runtime.encoder,
            patch_size=int(spatial_patch_size),
            patch_resolution_m=float(spatial_patch_resolution_m),
        )
    neuralcomapping_scorer = (
        NeuralCoMappingScorer(
            ncm_checkpoint,
            seed=0 if seed is None else int(seed),
            allow_canvas_size_ood=bool(allow_ncm_canvas_size_ood),
        )
        if scorer in LEARNED_BASELINE_SCORERS
        else None
    )
    ncm_training_robot_count: Optional[int] = None
    ncm_training_canvas_size: Optional[int] = None
    ncm_robot_count_ood = False
    if neuralcomapping_scorer is not None:
        metadata = neuralcomapping_scorer.checkpoint_metadata or {}
        if metadata.get("robot_count") is not None:
            ncm_training_robot_count = int(metadata["robot_count"])
        if metadata.get("canvas_size") is not None:
            ncm_training_canvas_size = int(metadata["canvas_size"])
        if (
            ncm_training_robot_count is not None
            and ncm_training_robot_count != int(robots)
        ):
            if not bool(allow_ncm_robot_count_ood):
                raise ValueError(
                    "NeuralCoMapping checkpoint robot_count does not match "
                    f"rollout: {ncm_training_robot_count} != {int(robots)}; "
                    "pass --allow-ncm-robot-count-ood only for an explicitly "
                    "reported zero-shot transfer evaluation"
                )
            neuralcomapping_scorer.expected_robot_count = None
            ncm_robot_count_ood = True
    owned_rl_policy = None
    owned_rl_env_class = None
    if scorer in OWNED_RL_SCORERS:
        if owned_rl_checkpoint is None:
            raise ValueError(
                "owned_rl_checkpoint is required for scorer='owned_rl'"
            )
        if float(owned_rl_ownership_bias_per_meter) < 0.0:
            raise ValueError(
                "owned_rl_ownership_bias_per_meter must be nonnegative"
            )
        owned_rl_policy, owned_rl_env_class = _load_owned_rl_policy(
            Path(owned_rl_checkpoint).expanduser().resolve(),
            device=torch_device,
            robot_count=int(robots),
            ownership_bias_per_meter=float(
                owned_rl_ownership_bias_per_meter
            ),
        )
    model_checkpoint_sha256 = (
        None if model_path is None else _file_sha256(model_path)
    )
    model_checkpoint_md5 = (
        None if model_path is None else _file_md5(model_path)
    )
    ncm_checkpoint_sha256 = (
        None if ncm_checkpoint is None else _file_sha256(ncm_checkpoint)
    )
    ncm_checkpoint_md5 = (
        None if ncm_checkpoint is None else _file_md5(ncm_checkpoint)
    )
    owned_rl_checkpoint_sha256 = (
        None
        if owned_rl_checkpoint is None
        else _file_sha256(Path(owned_rl_checkpoint))
    )
    owned_rl_checkpoint_md5 = (
        None
        if owned_rl_checkpoint is None
        else _file_md5(Path(owned_rl_checkpoint))
    )
    scene_list_sha256 = _file_sha256(scene_list)
    all_scenes = _scene_list(scene_list, None)
    scene_start = int(scene_start)
    if scene_indices is None:
        if scene_start < 0 or scene_start > len(all_scenes):
            raise ValueError(
                f"scene_start must be within [0, {len(all_scenes)}], got {scene_start}"
            )
        scene_stop = (
            len(all_scenes)
            if scene_limit is None
            else min(len(all_scenes), scene_start + max(0, int(scene_limit)))
        )
        global_scene_indices = list(range(scene_start, scene_stop))
    else:
        if scene_start != 0 or scene_limit is not None:
            raise ValueError(
                "scene_indices cannot be combined with scene_start/scene_limit"
            )
        global_scene_indices = [int(index) for index in scene_indices]
        if not global_scene_indices:
            raise ValueError("scene_indices must not be empty")
        if len(global_scene_indices) != len(set(global_scene_indices)):
            raise ValueError("scene_indices must be unique")
        if global_scene_indices != sorted(global_scene_indices):
            raise ValueError("scene_indices must be sorted")
        invalid = [
            index
            for index in global_scene_indices
            if index < 0 or index >= len(all_scenes)
        ]
        if invalid:
            raise ValueError(
                f"scene_indices outside [0, {len(all_scenes)}): {invalid[:10]}"
            )
        scene_stop = scene_start
    scenes = [all_scenes[index] for index in global_scene_indices]
    oracle_weight_candidates = (
        generate_weight_candidates(
            int(oracle_weight_candidate_count),
            seed=int(oracle_weight_seed),
        )
        if scorer in {"oracle_adaptive_weights", "oracle_global_weights"}
        else []
    )

    labeler = OneStepLabeler()
    episode_metrics: List[Dict[str, Any]] = []
    total_switches = 0
    total_switches_spatial = 0
    total_switch_after_clear = 0
    total_switch_after_clear_spatial = 0
    total_premature_switch = 0
    total_premature_switch_spatial = 0
    total_still_valid = 0
    run_switch_head_available = False
    run_switch_advantage_head_available = False
    run_hysteresis_applied = False
    run_consequence_rerank_applied = False
    total_one_step_arrival = 0
    total_decisions = 0
    total_lock_duration = 0
    total_lock_segments = 0
    # Spatial companions: exact-tuple lock durations reset whenever frontier
    # re-clustering drifts the same anchor slightly, deflating lock stats for
    # every arm. These use the same tolerance as the *_spatial switch counts.
    total_lock_duration_spatial = 0
    total_lock_segments_spatial = 0
    total_coverage = 0.0
    total_true_coverage = 0.0
    total_actual_coverage = 0.0
    total_path_m = 0.0
    total_replan_motion_loss = 0.0
    baseline_utility_modes: set[str] = set()
    consequence_audits: List[Dict[str, Any]] = []
    counterfactual_consequence_audits: Dict[str, List[Dict[str, Any]]] = {
        str(spec["name"]): [] for spec in counterfactual_rerank_specs or ()
    }
    consequence_explanation_records: List[Dict[str, Any]] = []
    oracle_step_records: List[Dict[str, Any]] = []
    visual_belief_records: List[Dict[str, Any]] = []
    oracle_isolation_audit_result: Optional[Dict[str, Any]] = None
    rollout_planner_contract: Optional[Dict[str, Any]] = None
    decision_latency_call_count = 0
    score_intervention_call_count = 0
    score_intervention_nonzero_call_count = 0
    score_intervention_max_abs = 0.0
    measured_decision_latencies_ms: List[float] = []
    rollout_runtime_environment = runtime_environment_identity()

    for scene_idx, map_yaml in enumerate(scenes):
        global_scene_idx = global_scene_indices[scene_idx]
        scene_seed = None if seed is None else int(seed) + global_scene_idx
        env = _make_rollout_env(
            map_yaml=map_yaml,
            robots=robots,
            scene_seed=scene_seed,
            target_switch_replan_distance_m=target_switch_replan_distance_m,
            target_match_tolerance_m=float(target_match_tolerance_m),
            simulate_comm_delivery=bool(simulate_comm_delivery),
            comm_max_range_m=comm_max_range_m,
            comm_fixed_latency_ms=comm_fixed_latency_ms,
            comm_fixed_packet_loss_percent=(
                comm_fixed_packet_loss_percent
            ),
            live_resource_belief=bool(live_resource_belief),
            strict_map_delivery=bool(strict_map_delivery),
            visual_world_belief=bool(visual_world_belief),
            vision_mode=str(vision_mode),
            vision_address=str(vision_address),
            visual_data_path=visual_data_path,
            scene_glb_root=scene_glb_root,
            visual_width=int(visual_width),
            visual_height=int(visual_height),
            visual_gpu_device_id=int(visual_gpu_device_id),
            realism_profile=realism_profile,
        )
        if scorer in OWNED_RL_SCORERS:
            if owned_rl_env_class is None:
                raise RuntimeError("owned_rl environment adapter is unavailable")
            env = owned_rl_env_class(
                env,
                reward_mode="independent",
                activate_observation=True,
                random_start=False,
            )
        observation_recorder: Optional[
            RobotStepObservationRedundancy
        ] = None
        set_observation_recording = getattr(
            env, "set_observation_event_recording", None
        )
        if callable(set_observation_recording):
            set_observation_recording(True)
            observation_recorder = RobotStepObservationRedundancy()
        scene_planner_contract = dict(env.visual_env.planner_contract)
        if rollout_planner_contract is None:
            rollout_planner_contract = scene_planner_contract
        elif rollout_planner_contract != scene_planner_contract:
            raise RuntimeError("rollout scenes do not share one planner contract")
        robot_names = list(env.robot_names)
        env.reset()
        online_rgbd_bridge = None
        if _BLIND_SPOT_CONFIG is not None and bool(_BLIND_SPOT_CONFIG.get("strict_online_rgbd", False)):
            from st_entrygraph_lite.online_rgbd_vision import (
                OnlineRGBDEpisodeBridge,
                OnlineRGBDSegFormerRuntime,
            )

            scene_glb = _resolve_visual_scene_glb(
                map_yaml,
                data_path=visual_data_path,
                scene_glb_root=scene_glb_root,
            )
            seg_ckpt = _BLIND_SPOT_CONFIG.get("online_segformer_checkpoint")
            ont_json = _BLIND_SPOT_CONFIG.get("online_visual_ontology_json")
            if not seg_ckpt or not ont_json:
                raise RuntimeError(
                    "--strict-online-rgbd requires --online-segformer-checkpoint (or --segformer-checkpoint) "
                    "and --online-visual-ontology-json (or --visual-ontology-json)"
                )
            online_rt = OnlineRGBDSegFormerRuntime(
                scene_glb=str(scene_glb),
                map_yaml=str(map_yaml),
                segformer_checkpoint=str(seg_ckpt),
                visual_ontology_json=str(ont_json),
                device=str(_BLIND_SPOT_CONFIG.get("online_vision_device", "cuda")),
                width=int(visual_width),
                height=int(visual_height),
            )
            online_rgbd_bridge = OnlineRGBDEpisodeBridge(
                online_rt,
                env,
                segformer_rule=str(_BLIND_SPOT_CONFIG.get("segformer_rule", "argmax")),
            )
            online_rgbd_bridge.observe_current_poses()
        initial_pose_contract = _initial_robot_pose_contract(env)
        episode_observation_scan_count = 0
        episode_observation_source_counts: Dict[str, int] = {}
        if observation_recorder is not None:
            get_observation_events = getattr(
                env, "get_last_observation_events", None
            )
            if not callable(get_observation_events):
                raise RuntimeError(
                    "observation recording was enabled without a read accessor"
                )
            observation_batch = _record_observation_scan_events(
                observation_recorder,
                get_observation_events(),
                expected_step=0,
            )
            episode_observation_scan_count += int(
                observation_batch["scan_count"]
            )
            for source, count in observation_batch[
                "scan_source_counts"
            ].items():
                episode_observation_source_counts[source] = (
                    episode_observation_source_counts.get(source, 0)
                    + int(count)
                )
        if visual_runtime is not None:
            visual_runtime.reset(str(Path(map_yaml).expanduser().resolve()))
        if neuralcomapping_scorer is not None:
            neuralcomapping_scorer.reset()
        previous_targets: Dict[str, Optional[Tuple[float, float]]] = {name: None for name in robot_names}
        previous_outcomes: Dict[str, Optional[int]] = {name: None for name in robot_names}
        current_lock_duration: Dict[str, int] = {name: 0 for name in robot_names}
        current_lock_duration_spatial: Dict[str, int] = {name: 0 for name in robot_names}
        episode_switches = 0
        episode_switches_spatial = 0
        episode_switch_after_clear = 0
        episode_switch_after_clear_spatial = 0
        episode_premature_switch = 0
        episode_premature_switch_spatial = 0
        episode_still_valid = 0
        episode_one_step_arrival = 0
        episode_replan_motion_loss = 0.0
        episode_decision_latency_trace: List[Dict[str, Any]] = []
        episode_measured_decision_latencies_ms: List[float] = []
        recorded_mask_thresholds: set[float] = set()
        episode_termination_reason = "max_steps"
        cumulative_robot_coverage_masks: Dict[str, np.ndarray] = {}
        initial_efficiency_state = _read_rollout_efficiency_state(
            env,
            cumulative_robot_coverage_masks=(
                cumulative_robot_coverage_masks
            ),
        )
        initial_efficiency_point = _relative_efficiency_point(
            initial_efficiency_state,
            initial_efficiency_state,
            step=0,
        )
        initial_efficiency_point["target_switch_count"] = 0
        initial_efficiency_point["target_switch_count_spatial"] = 0
        _attach_observation_redundancy_summary(
            initial_efficiency_point,
            observation_recorder,
            scan_count=episode_observation_scan_count,
            scan_source_counts=episode_observation_source_counts,
        )
        _attach_new_threshold_mask_evidence(
            initial_efficiency_point,
            initial_efficiency_state,
            recorded_mask_thresholds,
        )
        coverage_curve: List[Dict[str, Any]] = [initial_efficiency_point]
        communication_trace: List[Dict[str, Any]] = [
            dict(initial_efficiency_state["_communication_trace_point"])
        ]

        for _step in range(max_steps):
            if (
                stop_coverage is not None
                and float(coverage_curve[-1]["server_coverage"])
                >= float(stop_coverage)
            ):
                episode_termination_reason = "coverage_reached"
                break
            assignments, _, chosen_switch, decode_info = _predict_assignment(
                env,
                model,
                torch_device,
                neuralcomapping_scorer=neuralcomapping_scorer,
                owned_rl_policy=owned_rl_policy,
                # The learned switch-advantage penalty is exempt from the
                # strict-protocol alpha zeroing: its label already embeds the
                # env-billed replan cost, so applying it under
                # use_env_replan_cost is the intervention under test, not
                # double billing.
                switch_penalty_alpha=(
                    float(switch_penalty_alpha)
                    if (
                        bool(switch_advantage_enabled)
                        or bool(strict_const_hysteresis)
                        or not use_env_replan_cost
                    )
                    else 0.0
                ),
                switch_penalty_warmup_steps=int(switch_penalty_warmup_steps),
                comm_penalty_beta=float(comm_penalty_beta),
                consequence_rerank_weight=float(consequence_rerank_weight),
                consequence_rerank_score_weight=float(
                    consequence_rerank_score_weight
                ),
                consequence_rerank_mode=str(consequence_rerank_mode),
                consequence_rerank_head_weights=consequence_rerank_head_weights,
                scorer=scorer,
                assignment_decode=assignment_decode,
                switch_penalty_mode=switch_penalty_mode,
                switch_penalty_const=float(switch_penalty_const),
                switch_penalty_head_transform=str(switch_penalty_head_transform),
                switch_advantage_enabled=bool(switch_advantage_enabled),
                switch_advantage_margin=float(switch_advantage_margin),
                aux_contract=model_aux_contract,
                labeler=labeler,
                forward_frontier_mask=forward_frontier_mask,
                teacher_gain_key=teacher_gain_key,
                teacher_norm_mode=teacher_norm_mode,
                history_embedding_source=history_embedding_source,
                baseline_beta=float(baseline_beta),
                baseline_visibility_radius_m=float(baseline_visibility_radius_m),
                rrt_information_multiplier=float(rrt_information_multiplier),
                rrt_hysteresis_radius_m=float(rrt_hysteresis_radius_m),
                rrt_hysteresis_gain=float(rrt_hysteresis_gain),
                coexplore_size_weight=float(coexplore_size_weight),
                coexplore_distance_weight=float(coexplore_distance_weight),
                coexplore_spread_weight=float(coexplore_spread_weight),
                previous_target_xy=[previous_targets[name] for name in robot_names],
                eval_seed=seed,
                step_index=int(_step),
                consequence_audit=bool(consequence_audit),
                consequence_inputs_mode=str(consequence_inputs_mode),
                disabled_consequence_heads=disabled_consequence_heads,
                consequence_execution_horizon_m=consequence_execution_horizon_m,
                audit_group_id=str(map_yaml),
                counterfactual_rerank_specs=counterfactual_rerank_specs,
                oracle_weight_candidates=oracle_weight_candidates,
                oracle_fixed_weight_index=int(oracle_fixed_weight_index),
                oracle_joint_shortlist=int(oracle_joint_shortlist),
                oracle_joint_max_actions=int(oracle_joint_max_actions),
                oracle_hstep_horizon=int(oracle_hstep_horizon),
                oracle_hstep_beam_width=int(oracle_hstep_beam_width),
                oracle_hstep_shortlist=int(oracle_hstep_shortlist),
                oracle_hstep_discount=float(oracle_hstep_discount),
                visual_belief_runtime=visual_runtime,
                visual_decision_id=(
                    f"scene{global_scene_idx}:step{int(_step)}"
                ),
                spatial_patch_size=int(spatial_patch_size),
                spatial_patch_resolution_m=float(
                    spatial_patch_resolution_m
                ),
            )
            decision_latency_ms = decode_info.get("decision_latency_ms")
            if decision_latency_ms is not None:
                decision_latency_ms = float(decision_latency_ms)
                warmup_discarded = bool(
                    decision_latency_call_count
                    < int(latency_warmup_decisions)
                )
                episode_decision_latency_trace.append(
                    {
                        "step": int(_step) + 1,
                        "global_call_index": int(decision_latency_call_count),
                        "latency_ms": decision_latency_ms,
                        "warmup_discarded": warmup_discarded,
                    }
                )
                decision_latency_call_count += 1
                if not warmup_discarded:
                    episode_measured_decision_latencies_ms.append(
                        decision_latency_ms
                    )
                    measured_decision_latencies_ms.append(decision_latency_ms)
            oracle_debug = decode_info.get("oracle_debug")
            visual_record = decode_info.get("visual_world_belief")
            if isinstance(visual_record, Mapping):
                visual_belief_records.append(
                    {
                        "scene": str(map_yaml),
                        "step": int(_step),
                        **dict(visual_record),
                    }
                )
            if isinstance(oracle_debug, dict):
                oracle_step_records.append(
                    {
                        "scene": str(map_yaml),
                        "step": int(_step),
                        **oracle_debug,
                    }
                )
            utility_mode = decode_info.get("baseline_utility_mode")
            if utility_mode is not None:
                baseline_utility_modes.add(str(utility_mode))
            run_switch_head_available = run_switch_head_available or decode_info["switch_head_available"]
            run_switch_advantage_head_available = (
                run_switch_advantage_head_available
                or decode_info["switch_advantage_head_available"]
            )
            run_hysteresis_applied = run_hysteresis_applied or decode_info["switch_penalty_applied"]
            run_consequence_rerank_applied = (
                run_consequence_rerank_applied
                or bool(decode_info.get("consequence_rerank_applied", False))
            )
            if disabled_consequence_heads:
                intervention_delta = float(
                    decode_info.get("score_intervention_max_abs", 0.0)
                )
                score_intervention_call_count += 1
                score_intervention_nonzero_call_count += int(
                    intervention_delta > 0.0
                )
                score_intervention_max_abs = max(
                    score_intervention_max_abs, intervention_delta
                )
            if bool(consequence_audit):
                explanation = decode_info.get("consequence_explanations") or {}
                consequence_explanation_records.append(
                    {
                        "scene": str(map_yaml),
                        "step": int(_step),
                        "explanation": explanation,
                    }
                )
                random_audit = explanation.get(
                    "feasible_random_assignment_audit"
                )
                if isinstance(random_audit, dict):
                    consequence_audits.append(random_audit)
                for name, audit in (
                    decode_info.get(
                        "counterfactual_consequence_random_audits"
                    )
                    or {}
                ).items():
                    if isinstance(audit, dict):
                        counterfactual_consequence_audits.setdefault(
                            str(name), []
                        ).append(audit)
            target_map = _rollout_execution_target_map(
                env,
                robot_names,
                assignments,
                decode_info,
            )
            if target_map is None:
                current_state = _read_rollout_efficiency_state(
                    env,
                    cumulative_robot_coverage_masks=(
                        cumulative_robot_coverage_masks
                    ),
                )
                episode_termination_reason = (
                    classify_exploration_termination(
                        fused_coverage=float(current_state["server_coverage"]),
                        stop_coverage=stop_coverage,
                        frontier_count=int(current_state["frontier_count"]),
                        pending_map_updates=int(
                            current_state["map_update_queue_size"]
                        ),
                        depleted_robots=int(
                            current_state["depleted_robot_count"]
                        ),
                        robot_count=int(current_state["robot_count"]),
                        max_steps_reached=False,
                    )
                    or "no_assignment"
                )
                break
            before_snapshot = env.get_visualization_state()
            for robot_name in robot_names:
                target = target_map[robot_name]
                total_decisions += 1
                prev_target = previous_targets[robot_name]
                prev_outcome = previous_outcomes[robot_name]
                if prev_outcome == OUTCOME_PERSISTENT:
                    episode_still_valid += 1
                    total_still_valid += 1
                if prev_outcome == OUTCOME_CLEARED_BY_SELF:
                    episode_one_step_arrival += 1
                    total_one_step_arrival += 1
                if prev_target is None or target is None:
                    current_lock_duration[robot_name] = 1 if target is not None else 0
                    current_lock_duration_spatial[robot_name] = 1 if target is not None else 0
                else:
                    switched = target != prev_target
                    # Exact tuple comparison over-counts switches when frontier
                    # re-clustering drifts the same spatial anchor slightly, so
                    # a spatial variant (distance > tolerance) is tracked in
                    # parallel. Lock durations / replan loss stay exact-based
                    # for continuity with historical numbers.
                    spatial_switched = False
                    if switched:
                        dx = float(target[0]) - float(prev_target[0])
                        dy = float(target[1]) - float(prev_target[1])
                        spatial_switched = (dx * dx + dy * dy) ** 0.5 > float(target_match_tolerance_m)
                    if spatial_switched:
                        total_lock_duration_spatial += current_lock_duration_spatial[robot_name]
                        total_lock_segments_spatial += 1
                        current_lock_duration_spatial[robot_name] = 1
                        episode_switches_spatial += 1
                        total_switches_spatial += 1
                        if prev_outcome == OUTCOME_CLEARED_BY_SELF:
                            episode_switch_after_clear_spatial += 1
                            total_switch_after_clear_spatial += 1
                        elif prev_outcome == OUTCOME_PERSISTENT:
                            episode_premature_switch_spatial += 1
                            total_premature_switch_spatial += 1
                    else:
                        # Same anchor within tolerance (or no exact switch):
                        # the spatial lock continues even if the exact tuple
                        # drifted through re-clustering.
                        current_lock_duration_spatial[robot_name] += 1
                    if switched:
                        episode_switches += 1
                        total_lock_duration += current_lock_duration[robot_name]
                        total_lock_segments += 1
                        if not use_env_replan_cost:
                            episode_replan_motion_loss += float(chosen_switch.get(robot_name, 0.0))
                        if prev_outcome == OUTCOME_CLEARED_BY_SELF:
                            episode_switch_after_clear += 1
                            total_switch_after_clear += 1
                        elif prev_outcome == OUTCOME_PERSISTENT:
                            episode_premature_switch += 1
                            total_premature_switch += 1
                        current_lock_duration[robot_name] = 1
                    else:
                        current_lock_duration[robot_name] += 1
                previous_targets[robot_name] = target
            if (
                bool(oracle_branch_isolation_audit)
                and oracle_isolation_audit_result is None
            ):
                oracle_isolation_audit_result = (
                    fixed_assignment_branch_isolation_audit(
                        env,
                        target_map=target_map,
                    )
                )
                oracle_isolation_audit_result.update(
                    {
                        "scene": str(map_yaml),
                        "step": int(_step),
                    }
                )
                if not bool(oracle_isolation_audit_result["passed"]):
                    raise RuntimeError(
                        "fixed-assignment branch isolation audit failed: "
                        f"{oracle_isolation_audit_result}"
                    )
            _obs, _rewards, _done, step_info = env.step_targets(target_map)
            if online_rgbd_bridge is not None:
                # Captures only if env did not already invoke _pre_comm_online_observe_fn at this timestamp,
                # and ensures server memory is synced with the latest delivered online BEV.
                online_rgbd_bridge.observe_current_poses(sync_server=True)
            if observation_recorder is not None:
                event_contract = step_info.get("observation_event_contract")
                if (
                    not isinstance(event_contract, Mapping)
                    or not bool(event_contract.get("enabled", False))
                    or bool(event_contract.get("model_input", True))
                ):
                    raise RuntimeError(
                        "enabled observation recording lacks evaluator-only contract"
                    )
                observation_batch = _record_observation_scan_events(
                    observation_recorder,
                    step_info.get("observation_events"),
                    expected_step=int(_step) + 1,
                )
                episode_observation_scan_count += int(
                    observation_batch["scan_count"]
                )
                for source, count in observation_batch[
                    "scan_source_counts"
                ].items():
                    episode_observation_source_counts[source] = (
                        episode_observation_source_counts.get(source, 0)
                        + int(count)
                    )
            if use_env_replan_cost:
                infos_by_robot = step_info.get("infos_by_robot", {})
                for robot_name in robot_names:
                    robot_info = infos_by_robot.get(robot_name, {})
                    episode_replan_motion_loss += float(robot_info.get("replan_motion_loss_m", 0.0))
            after_snapshot = env.get_visualization_state()
            post_step_efficiency_state = _read_rollout_efficiency_state(
                env,
                cumulative_robot_coverage_masks=(
                    cumulative_robot_coverage_masks
                ),
            )
            post_step_efficiency_point = _relative_efficiency_point(
                post_step_efficiency_state,
                initial_efficiency_state,
                step=int(_step) + 1,
            )
            post_step_efficiency_point["target_switch_count"] = int(
                episode_switches
            )
            post_step_efficiency_point["target_switch_count_spatial"] = int(
                episode_switches_spatial
            )
            _attach_observation_redundancy_summary(
                post_step_efficiency_point,
                observation_recorder,
                scan_count=episode_observation_scan_count,
                scan_source_counts=episode_observation_source_counts,
            )
            _attach_new_threshold_mask_evidence(
                post_step_efficiency_point,
                post_step_efficiency_state,
                recorded_mask_thresholds,
            )
            coverage_curve.append(post_step_efficiency_point)
            communication_trace.append(
                dict(
                    post_step_efficiency_state[
                        "_communication_trace_point"
                    ]
                )
            )
            for robot_name in robot_names:
                target = target_map.get(robot_name)
                if target is None:
                    previous_outcomes[robot_name] = None
                    continue
                previous_outcomes[robot_name] = _target_region_outcome(
                    before_snapshot=before_snapshot,
                    after_snapshot=after_snapshot,
                    robot_name=robot_name,
                    target_xy=target,
                    match_tolerance_m=labeler.match_tolerance_m,
                    observe_tolerance_m=labeler.observe_tolerance_m,
                )
            if (
                stop_coverage is not None
                and float(post_step_efficiency_point["server_coverage"])
                >= float(stop_coverage)
            ):
                episode_termination_reason = "coverage_reached"
                break
            if len(getattr(env, "selected_frontiers", []) or []) == 0:
                episode_termination_reason = (
                    "communication_stall"
                    if int(
                        post_step_efficiency_point.get(
                            "map_update_queue_size", 0
                        )
                    )
                    > 0
                    else "no_frontier"
                )
                break

        final_efficiency_point = coverage_curve[-1]
        normalized_termination = classify_exploration_termination(
            fused_coverage=float(final_efficiency_point["server_coverage"]),
            stop_coverage=stop_coverage,
            frontier_count=int(final_efficiency_point.get("frontier_count", 0)),
            pending_map_updates=int(
                final_efficiency_point.get("map_update_queue_size", 0)
            ),
            depleted_robots=int(
                final_efficiency_point.get("depleted_robot_count", 0)
            ),
            robot_count=int(final_efficiency_point.get("robot_count", robots)),
            max_steps_reached=episode_termination_reason == "max_steps",
        )
        if normalized_termination is not None:
            episode_termination_reason = normalized_termination

        for robot_name in robot_names:
            if current_lock_duration[robot_name] > 0:
                total_lock_duration += current_lock_duration[robot_name]
                total_lock_segments += 1
            if current_lock_duration_spatial[robot_name] > 0:
                total_lock_duration_spatial += current_lock_duration_spatial[robot_name]
                total_lock_segments_spatial += 1
        efficiency = summarize_exploration_efficiency(
            coverage_curve,
            completion_threshold=(
                0.95 if stop_coverage is None else float(stop_coverage)
            ),
            stagnation_min_coverage_gain=(
                DEFAULT_STAGNATION_MIN_COVERAGE_GAIN
            ),
        )
        latency_summary = summarize_decision_latencies(
            episode_measured_decision_latencies_ms
        )
        communication_summary = _communication_trace_summary(
            communication_trace
        )
        # Packed masks are retained once in the threshold summary rather than
        # duplicated inside the full step curve.
        for coverage_point in coverage_curve:
            coverage_point.pop("coverage_mask_packbits", None)
        final_cov = float(coverage_curve[-1]["server_coverage"])
        final_true_cov = float(coverage_curve[-1]["true_coverage"])
        final_actual_cov = float(coverage_curve[-1]["actual_coverage"])
        for metric_name, metric_value in (
            ("coverage", final_cov),
            ("true_coverage", final_true_cov),
            ("actual_robot_coverage", final_actual_cov),
        ):
            if not 0.0 <= metric_value <= 1.0:
                raise RuntimeError(
                    f"{metric_name} must be within [0, 1], got "
                    f"{metric_value} for scene {map_yaml}"
                )
        path_m = float(efficiency["path_length_m"])
        total_switches += episode_switches
        total_coverage += final_cov
        total_true_coverage += final_true_cov
        total_actual_coverage += final_actual_cov
        total_path_m += path_m
        total_replan_motion_loss += episode_replan_motion_loss
        episode_record = {
                "episode_schema": episode_schema,
                "protocol_fingerprint": protocol_fingerprint,
                "campaign_manifest_sha256": campaign_manifest_sha256,
                "campaign_manifest_payload_sha256": (
                    campaign_manifest_payload_sha256
                ),
                "code_tree_sha256": code_tree_sha256,
                "worker_id": worker_id,
                "campaign_kind": campaign_kind,
                "hostname": socket.gethostname(),
                "scene": map_yaml,
                "scene_index": int(global_scene_idx),
                "scene_seed": (
                    None if scene_seed is None else int(scene_seed)
                ),
                "eval_seed": None if seed is None else int(seed),
                "scorer": str(scorer),
                "disabled_consequence_heads": list(
                    disabled_consequence_heads
                ),
                "score_intervention_mode": (
                    "exact_model_counterfactual"
                    if disabled_consequence_heads
                    else "none"
                ),
                "score_intervention_decoder_contract": (
                    bare_hungarian_decoder_contract()
                    if disabled_consequence_heads
                    else None
                ),
                "assignment_decode": str(assignment_decode),
                "robots": int(robots),
                "max_steps": int(max_steps),
                "stop_at_true_coverage": (
                    None
                    if stop_at_true_coverage is None
                    else float(stop_at_true_coverage)
                ),
                "stop_at_fused_coverage": (
                    None if stop_coverage is None else float(stop_coverage)
                ),
                "stop_coverage_source": "fused_server_coverage",
                "device": str(device),
                "scene_list_sha256": scene_list_sha256,
                "model_checkpoint_sha256": model_checkpoint_sha256,
                "model_checkpoint_md5": model_checkpoint_md5,
                "ncm_checkpoint_sha256": ncm_checkpoint_sha256,
                "ncm_checkpoint_md5": ncm_checkpoint_md5,
                "ncm_training_robot_count": ncm_training_robot_count,
                "ncm_robot_count_ood": bool(ncm_robot_count_ood),
                "ncm_training_canvas_size": ncm_training_canvas_size,
                "ncm_effective_canvas_size": (
                    neuralcomapping_scorer.adapter.last_effective_canvas_size
                    if neuralcomapping_scorer is not None
                    else None
                ),
                "ncm_canvas_size_ood": bool(
                    neuralcomapping_scorer is not None
                    and neuralcomapping_scorer.adapter.last_canvas_size_ood
                ),
                "owned_rl_checkpoint_sha256": owned_rl_checkpoint_sha256,
                "owned_rl_checkpoint_md5": owned_rl_checkpoint_md5,
                "owned_rl_ownership_bias_per_meter": (
                    float(owned_rl_ownership_bias_per_meter)
                    if scorer in OWNED_RL_SCORERS
                    else None
                ),
                **initial_pose_contract,
                "simulate_comm_delivery": bool(simulate_comm_delivery),
                "comm_max_range_m": (
                    None
                    if comm_max_range_m is None
                    else float(comm_max_range_m)
                ),
                "comm_fixed_latency_ms": (
                    None
                    if comm_fixed_latency_ms is None
                    else float(comm_fixed_latency_ms)
                ),
                "comm_fixed_packet_loss_percent": (
                    None
                    if comm_fixed_packet_loss_percent is None
                    else float(comm_fixed_packet_loss_percent)
                ),
                "live_resource_belief": bool(live_resource_belief),
                "strict_map_delivery": bool(strict_map_delivery),
                "target_switch_replan_distance_m": (
                    None
                    if target_switch_replan_distance_m is None
                    else float(target_switch_replan_distance_m)
                ),
                "target_match_tolerance_m": float(
                    target_match_tolerance_m
                ),
                "switch_penalty_alpha": float(switch_penalty_alpha),
                "switch_penalty_mode": str(switch_penalty_mode),
                "switch_penalty_const": float(switch_penalty_const),
                "use_env_replan_cost": bool(use_env_replan_cost),
                "realism_profile": str(realism_profile),
                "forward_frontier_mask": str(forward_frontier_mask),
                "baseline_beta": float(baseline_beta),
                "baseline_visibility_radius_m": float(
                    baseline_visibility_radius_m
                ),
                "rrt_information_multiplier": float(
                    rrt_information_multiplier
                ),
                "rrt_hysteresis_radius_m": float(rrt_hysteresis_radius_m),
                "rrt_hysteresis_gain": float(rrt_hysteresis_gain),
                "coexplore_size_weight": float(coexplore_size_weight),
                "coexplore_distance_weight": float(
                    coexplore_distance_weight
                ),
                "coexplore_spread_weight": float(coexplore_spread_weight),
                "teacher_gain_key": str(teacher_gain_key),
                "teacher_norm_mode": str(teacher_norm_mode),
                "history_embedding_source": str(history_embedding_source),
                "consequence_inputs_mode": str(consequence_inputs_mode),
                "visual_world_belief_enabled": bool(visual_world_belief),
                "coverage_metric_version": (
                    "mr_space_fused_actual_split_v3"
                ),
                "cpu_thread_environment": _cpu_thread_environment(),
                "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
                "runtime_environment": dict(rollout_runtime_environment),
                "pyg_native_fallback": os.environ.get(
                    "PYG_NATIVE_FALLBACK"
                )
                == "1",
                "coverage": final_cov,
                "true_coverage": final_true_cov,
                "actual_robot_coverage": final_actual_cov,
                "path_length_meters": path_m,
                "observation_redundancy_available": bool(
                    observation_recorder is not None
                ),
                "observation_scan_count": int(
                    episode_observation_scan_count
                ),
                "observation_scan_source_counts": dict(
                    episode_observation_source_counts
                ),
                "observation_event_contract": {
                    "schema": "lite_grid_scan_cells.v1",
                    "scope": "evaluator_only_reset_and_execution_outcome",
                    "cell_order": "row_col",
                    "macro_step_dedup_key": "robot_id,step,cell",
                    "model_input": False,
                },
                "coverage_curve": coverage_curve,
                "communication_trace": communication_trace,
                "communication_summary": communication_summary,
                **efficiency,
                **latency_summary,
                "decision_latency_scope": (
                    "scorer_forward_or_score_plus_shared_decode"
                ),
                "decision_latency_warmup_decisions": int(
                    latency_warmup_decisions
                ),
                "decision_latency_trace": episode_decision_latency_trace,
                "termination_reason": episode_termination_reason,
                "termination_schema": "mr_space_termination.v1",
                "reached_90": bool(efficiency["coverage_90_reached"]),
                "reached_95": bool(efficiency["coverage_95_reached"]),
                "reach_step_90": efficiency["coverage_step_90"],
                "reach_step_95": efficiency["coverage_step_95"],
                "total_path_length_m_at_90": efficiency[
                    "coverage_path_90_m"
                ],
                "total_path_length_m_at_95": efficiency[
                    "coverage_path_95_m"
                ],
                "robot_path_length_m_at_90": efficiency[
                    "coverage_path_90_by_robot_m"
                ],
                "robot_path_length_m_at_95": efficiency[
                    "coverage_path_95_by_robot_m"
                ],
                "overlap_redundancy_at_90": efficiency[
                    "overlap_redundancy_90"
                ],
                "overlap_redundancy_at_95": efficiency[
                    "overlap_redundancy_95"
                ],
                "target_switch_rate_at_90": efficiency[
                    "target_switch_rate_90"
                ],
                "target_switch_rate_at_95": efficiency[
                    "target_switch_rate_95"
                ],
                "target_switch_count": episode_switches,
                "target_switch_count_spatial": episode_switches_spatial,
                "switch_after_clear_count": episode_switch_after_clear,
                "switch_after_clear_count_spatial": episode_switch_after_clear_spatial,
                "premature_switch_count": episode_premature_switch,
                "premature_switch_count_spatial": episode_premature_switch_spatial,
                "prev_target_still_valid_count": episode_still_valid,
                "one_step_arrival_count": episode_one_step_arrival,
                "replan_motion_loss_total": episode_replan_motion_loss,
                "replan_motion_loss_m": episode_replan_motion_loss,
            }
        if _BLIND_SPOT_CONFIG is not None:
            from st_entrygraph_lite.blind_spots import collect_metrics

            episode_record["blind_spot_protocol"] = dict(
                getattr(env, "_blind_spot_install", {}) or {}
            )
            episode_record["blind_spot_metrics"] = collect_metrics(env.visual_env)
            if online_rgbd_bridge is not None:
                episode_record["online_rgbd_provenance"] = online_rgbd_bridge.provenance_summary()
                episode_record["sensor_source"] = "strict_online_rgbd"
            elif os.environ.get("BLIND_SPOT_CAMERA_FEATURES") == "1" or _BLIND_SPOT_CONFIG.get("correction") != "none":
                episode_record["sensor_source"] = "disk_segcache"
            else:
                episode_record["sensor_source"] = "lidar_only"
        else:
            episode_record["sensor_source"] = "zero_camera"
        try:
            import subprocess as _sp
            _repo_dir = Path(__file__).resolve().parents[2]
            episode_record["git_commit"] = _sp.check_output(
                ["git", "-C", str(_repo_dir), "rev-parse", "HEAD"], text=True, stderr=_sp.DEVNULL
            ).strip()
        except Exception:
            episode_record["git_commit"] = None
        episode_record["eval_git_commit"] = episode_record["git_commit"]
        # Capture actual instantiated / effective runtime state (never blindly echoing env vars)
        _eff_vis_env = getattr(env, "visual_env", env)
        _eff_le0 = (getattr(_eff_vis_env, "_lite_envs", None) or [None])[0]
        _eff_bs0 = getattr(_eff_le0, "_blind_spots", None) if _eff_le0 is not None else None
        _eff_mem = getattr(env, "_server_ttt_memory", None) or (
            getattr(_eff_bs0, "ttt_memory", None) if _eff_bs0 is not None else None
        )
        _eff_prior_only = bool(getattr(_eff_mem, "prior_only", False)) if _eff_mem is not None else False
        _eff_interactive = bool(_eff_mem is not None and getattr(_eff_mem, "interactive_updates_enabled", not _eff_prior_only))
        _eff_bayes = bool(_eff_mem is not None and getattr(_eff_mem, "bayes_intervention", False) and not _eff_prior_only)
        _eff_comm_mode = (
            "fixed_override"
            if (comm_fixed_latency_ms is not None or comm_fixed_packet_loss_percent is not None)
            else "analytic_default"
        )
        _eff_model_train_git = None
        if model_path is not None and Path(model_path).is_file():
            try:
                _ckpt_meta = torch.load(str(model_path), map_location="cpu", weights_only=False)
                if isinstance(_ckpt_meta, dict):
                    _raw_tgit = _ckpt_meta.get("git_commit") or (_ckpt_meta.get("provenance") or {}).get("git_commit")
                    if isinstance(_raw_tgit, str) and _raw_tgit.strip():
                        _eff_model_train_git = _raw_tgit.strip()
            except Exception:
                pass
        episode_record["model_training_git_commit"] = _eff_model_train_git
        episode_record["effective_runtime_protocol"] = {
            "schema": "c2_effective_runtime_protocol.v1",
            "comm_mode": _eff_comm_mode,
            "risk_memory_instantiated": bool(_eff_mem is not None),
            "risk_memory_class": type(_eff_mem).__name__ if _eff_mem is not None else None,
            "risk_memory_prior_only": _eff_prior_only,
            "risk_memory_interactive_updates_enabled": _eff_interactive,
            "v13_bayes_intervention": _eff_bayes,
            "v13_causal_lookahead": bool(
                os.environ.get("V13_CAUSAL_LOOKAHEAD", "0") == "1"
                and hasattr(env, "get_central_pose_confidence")
            ),
            "v13_node_pose_conf_feat": bool(
                os.environ.get("V13_NODE_POSE_CONF_FEAT", "0") == "1"
                and hasattr(env, "get_central_pose_confidence")
            ),
            "v13_debias_locked_shortcut": bool(
                os.environ.get("V13_DEBIAS_LOCKED_SHORTCUT", "0") == "1"
            ),
            "v13_brake_mode": str(getattr(_eff_mem, "brake_mode", "none")) if _eff_mem is not None else "none",
            "camera_features_active": bool(
                episode_record.get("sensor_source") in ("strict_online_rgbd", "disk_segcache")
            ),
            "astar_backend": _grid_planner.get_astar_backend_info(),
            "eval_git_commit": episode_record["eval_git_commit"],
            "model_training_git_commit": _eff_model_train_git,
        }
        episode_record["model_checkpoint_sha256"] = model_checkpoint_sha256
        episode_record["ncm_checkpoint_sha256"] = ncm_checkpoint_sha256
        episode_record["owned_rl_checkpoint_sha256"] = owned_rl_checkpoint_sha256
        active_ckpt_sha = (
            model_checkpoint_sha256
            or ncm_checkpoint_sha256
            or owned_rl_checkpoint_sha256
        )
        if active_ckpt_sha is None and model_path is not None and Path(model_path).is_file():
            import hashlib as _hl
            active_ckpt_sha = _hl.sha256(Path(model_path).read_bytes()).hexdigest()
        episode_record["checkpoint_sha256"] = active_ckpt_sha
        episode_metrics.append(episode_record)
        if episode_output_dir is not None:
            _write_episode_record_atomic(
                Path(episode_output_dir)
                / f"episode_{int(global_scene_idx):04d}.json",
                episode_record,
            )
        print(
            "[rollout-progress] "
            f"scene={scene_idx + 1}/{len(scenes)} "
            f"coverage={final_cov:.6f} "
            f"true_coverage={final_true_cov:.6f} "
            f"switches={episode_switches} "
            f"replan_motion_loss={episode_replan_motion_loss:.3f}",
            flush=True,
        )
        if online_rgbd_bridge is not None:
            online_rgbd_bridge.close()
        env.close()

    episode_count = max(len(episode_metrics), 1)
    mean_lock_duration = float(total_lock_duration / max(total_lock_segments, 1))
    mean_lock_duration_spatial = float(total_lock_duration_spatial / max(total_lock_segments_spatial, 1))
    mean_coverage = float(total_coverage / episode_count)
    mean_actual_coverage = float(total_actual_coverage / episode_count)
    covered_area_m2 = mean_optional(
        [item.get("covered_area_m2") for item in episode_metrics]
    )
    actual_covered_area_m2 = mean_optional(
        [item.get("actual_covered_area_m2") for item in episode_metrics]
    )
    covered_area_per_meter = mean_optional(
        [
            item.get("covered_area_per_meter_m2_per_m")
            for item in episode_metrics
        ]
    )
    path_length_per_covered_area = mean_optional(
        [
            item.get("path_length_per_covered_area_m_per_m2")
            for item in episode_metrics
        ]
    )
    completed_count = sum(bool(item.get("completed")) for item in episode_metrics)
    termination_reason_counts: Dict[str, int] = {}
    for item in episode_metrics:
        reason = str(item.get("termination_reason", "unknown"))
        termination_reason_counts[reason] = (
            termination_reason_counts.get(reason, 0) + 1
        )
    coverage_per_switch = float(total_coverage / max(total_switches, 1))
    mean_coverage_auc_pp = float(
        sum(float(item["coverage_auc_pp"]) for item in episode_metrics)
        / episode_count
    )
    mean_server_coverage_auc_pp = float(
        sum(
            float(item["server_coverage_auc_pp"])
            for item in episode_metrics
        )
        / episode_count
    )
    coverage_time_90_s = mean_optional(
        [item.get("coverage_time_90_s") for item in episode_metrics]
    )
    coverage_time_95_s = mean_optional(
        [item.get("coverage_time_95_s") for item in episode_metrics]
    )
    coverage_90_reached = sum(
        bool(item["coverage_90_reached"]) for item in episode_metrics
    )
    coverage_95_reached = sum(
        bool(item["coverage_95_reached"]) for item in episode_metrics
    )
    run_latency_summary = summarize_decision_latencies(
        measured_decision_latencies_ms
    )
    communication_packet_attempts = sum(
        int((item.get("communication_summary") or {}).get("packet_attempt_count", 0))
        for item in episode_metrics
    )
    communication_packet_drops = sum(
        int((item.get("communication_summary") or {}).get("packet_drop_count", 0))
        for item in episode_metrics
    )
    run_communication_summary = {
        "episode_count": len(episode_metrics),
        "observed_latency_mean_ms": mean_optional(
            [
                (item.get("communication_summary") or {}).get(
                    "observed_latency_mean_ms"
                )
                for item in episode_metrics
            ]
        ),
        "observed_packet_loss_rate_mean": mean_optional(
            [
                (item.get("communication_summary") or {}).get(
                    "observed_packet_loss_rate_mean"
                )
                for item in episode_metrics
            ]
        ),
        "observed_bandwidth_mean_mbps": mean_optional(
            [
                (item.get("communication_summary") or {}).get(
                    "observed_bandwidth_mean_mbps"
                )
                for item in episode_metrics
            ]
        ),
        "observed_blackout_ratio_mean": mean_optional(
            [
                (item.get("communication_summary") or {}).get(
                    "observed_blackout_ratio_mean"
                )
                for item in episode_metrics
            ]
        ),
        "pose_stale_fraction_mean": mean_optional(
            [
                (item.get("communication_summary") or {}).get(
                    "pose_stale_fraction"
                )
                for item in episode_metrics
            ]
        ),
        "server_coverage_lag_mean": mean_optional(
            [
                (item.get("communication_summary") or {}).get(
                    "server_coverage_lag_mean"
                )
                for item in episode_metrics
            ]
        ),
        "packet_attempt_count": communication_packet_attempts,
        "packet_drop_count": communication_packet_drops,
        "realized_packet_drop_rate": (
            None
            if communication_packet_attempts <= 0
            else float(
                communication_packet_drops / communication_packet_attempts
            )
        ),
    }
    mean_path_90_m = mean_optional(
        [item.get("total_path_length_m_at_90") for item in episode_metrics]
    )
    mean_path_95_m = mean_optional(
        [item.get("total_path_length_m_at_95") for item in episode_metrics]
    )
    mean_overlap_90 = mean_optional(
        [item.get("overlap_redundancy_at_90") for item in episode_metrics]
    )
    mean_overlap_95 = mean_optional(
        [item.get("overlap_redundancy_at_95") for item in episode_metrics]
    )
    mean_overlap_final = mean_optional(
        [item.get("overlap_redundancy_final") for item in episode_metrics]
    )
    mean_balance_final = mean_optional(
        [
            item.get("agent_observed_cell_balance_final")
            for item in episode_metrics
        ]
    )
    observation_redundancy_available_episodes = sum(
        bool(item.get("observation_redundancy_available", False))
        for item in episode_metrics
    )
    mean_observation_redundancy_final = mean_optional(
        [
            item.get("observation_redundancy_final")
            for item in episode_metrics
        ]
    )
    total_observation_scan_count = sum(
        int(item.get("observation_scan_count", 0))
        for item in episode_metrics
    )
    observation_scan_source_counts: Dict[str, int] = {}
    for item in episode_metrics:
        for source, count in (
            item.get("observation_scan_source_counts", {}) or {}
        ).items():
            observation_scan_source_counts[str(source)] = (
                observation_scan_source_counts.get(str(source), 0)
                + int(count)
            )
    mean_switch_rate_90 = mean_optional(
        [item.get("target_switch_rate_at_90") for item in episode_metrics]
    )
    mean_switch_rate_95 = mean_optional(
        [item.get("target_switch_rate_at_95") for item in episode_metrics]
    )
    total_stagnation_count = sum(
        int(item["stagnation_count"]) for item in episode_metrics
    )
    total_executed_steps = sum(
        int(item["executed_steps"]) for item in episode_metrics
    )
    if scorer not in CLASSICAL_BASELINE_SCORERS:
        baseline_utility_mode = "not_applicable"
    elif not baseline_utility_modes:
        baseline_utility_mode = "not_observed"
    elif len(baseline_utility_modes) == 1:
        baseline_utility_mode = next(iter(baseline_utility_modes))
    else:
        baseline_utility_mode = "mixed:" + ",".join(sorted(baseline_utility_modes))
    consequence_summary = (
        summarize_feasible_random_audits(consequence_audits)
        if bool(consequence_audit)
        else None
    )
    counterfactual_consequence_summaries = {
        name: _finalize_consequence_summary(
            summarize_feasible_random_audits(audits)
        )
        for name, audits in counterfactual_consequence_audits.items()
    }
    selected_state_summary = (
        _summarize_selected_consequence_states(consequence_explanation_records)
        if bool(consequence_audit)
        else None
    )
    if consequence_summary is not None:
        consequence_summary = _finalize_consequence_summary(consequence_summary)
    report = {
        "protocol_fingerprint": protocol_fingerprint,
        "campaign_manifest_sha256": campaign_manifest_sha256,
        "campaign_manifest_payload_sha256": (
            campaign_manifest_payload_sha256
        ),
        "code_tree_sha256": code_tree_sha256,
        "worker_id": worker_id,
        "campaign_kind": campaign_kind,
        "episode_schema": episode_schema,
        "hostname": socket.gethostname(),
        "cpu_thread_environment": _cpu_thread_environment(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "runtime_environment": dict(rollout_runtime_environment),
        "pyg_native_fallback": os.environ.get("PYG_NATIVE_FALLBACK") == "1",
        "model_path": None if model_path is None else str(model_path),
        "require_exact_state_dict": bool(require_exact_state_dict),
        "model_checkpoint_sha256": model_checkpoint_sha256,
        "model_checkpoint_md5": model_checkpoint_md5,
        "ncm_checkpoint": None if ncm_checkpoint is None else str(ncm_checkpoint),
        "ncm_checkpoint_sha256": ncm_checkpoint_sha256,
        "ncm_checkpoint_md5": ncm_checkpoint_md5,
        "ncm_training_robot_count": ncm_training_robot_count,
        "ncm_robot_count_ood": bool(ncm_robot_count_ood),
        "ncm_training_canvas_size": ncm_training_canvas_size,
        "ncm_canvas_size_ood_episode_count": sum(
            bool(item.get("ncm_canvas_size_ood")) for item in episode_metrics
        ),
        "owned_rl_checkpoint_sha256": owned_rl_checkpoint_sha256,
        "owned_rl_checkpoint_md5": owned_rl_checkpoint_md5,
        "owned_rl_ownership_bias_per_meter": (
            float(owned_rl_ownership_bias_per_meter)
            if scorer in OWNED_RL_SCORERS
            else None
        ),
        "scene_list": str(scene_list),
        "scene_list_sha256": scene_list_sha256,
        "scene_start": int(scene_start),
        "scene_stop": int(scene_stop),
        "scene_indices": (
            None if scene_indices is None else list(global_scene_indices)
        ),
        "episodes": len(episode_metrics),
        "robots": int(robots),
        "max_steps": int(max_steps),
        "stop_at_true_coverage": (
            None
            if stop_at_true_coverage is None
            else float(stop_at_true_coverage)
        ),
        "stop_at_fused_coverage": (
            None if stop_coverage is None else float(stop_coverage)
        ),
        "stop_coverage_source": "fused_server_coverage",
        "episode_output_dir": (
            None if episode_output_dir is None else str(episode_output_dir)
        ),
        "device": str(device),
        "scorer": scorer,
        "disabled_consequence_heads": list(disabled_consequence_heads),
        "score_intervention_mode": (
            "exact_model_counterfactual"
            if disabled_consequence_heads
            else "none"
        ),
        "score_intervention_decoder_contract": (
            bare_hungarian_decoder_contract()
            if disabled_consequence_heads
            else None
        ),
        "score_intervention_call_count": int(
            score_intervention_call_count
        ),
        "score_intervention_nonzero_call_count": int(
            score_intervention_nonzero_call_count
        ),
        "score_intervention_max_abs": float(
            score_intervention_max_abs
        ),
        "assignment_decode": str(assignment_decode),
        "baseline_beta": float(baseline_beta),
        "baseline_visibility_radius_m": float(baseline_visibility_radius_m),
        "rrt_information_multiplier": float(rrt_information_multiplier),
        "rrt_hysteresis_radius_m": float(rrt_hysteresis_radius_m),
        "rrt_hysteresis_gain": float(rrt_hysteresis_gain),
        "coexplore_size_weight": float(coexplore_size_weight),
        "coexplore_distance_weight": float(coexplore_distance_weight),
        "coexplore_spread_weight": float(coexplore_spread_weight),
        "baseline_utility_mode": baseline_utility_mode,
        "switch_penalty_mode": switch_penalty_mode,
        "switch_penalty_const": float(switch_penalty_const),
        "switch_penalty_head_transform": str(switch_penalty_head_transform),
        "switch_penalty_alpha": float(switch_penalty_alpha),
        "switch_advantage_enabled": bool(switch_advantage_enabled),
        "switch_advantage_margin": float(switch_advantage_margin),
        "strict_const_hysteresis": bool(strict_const_hysteresis),
        "switch_penalty_warmup_steps": int(switch_penalty_warmup_steps),
        "comm_penalty_beta": float(comm_penalty_beta),
        "consequence_rerank_weight": float(consequence_rerank_weight),
        "consequence_rerank_score_weight": float(
            consequence_rerank_score_weight
        ),
        "consequence_rerank_mode": str(consequence_rerank_mode),
        "consequence_rerank_head_weights": dict(
            consequence_rerank_head_weights or {}
        ),
        "consequence_rerank_applied": bool(run_consequence_rerank_applied),
        "use_env_replan_cost": bool(use_env_replan_cost),
        "realism_profile": realism_profile,
        "realism_environment_kwargs": dict(profile_environment_kwargs),
        "rollout_planner_contract": rollout_planner_contract,
        "simulate_comm_delivery": bool(simulate_comm_delivery),
        "comm_max_range_m": None if comm_max_range_m is None else float(comm_max_range_m),
        "comm_fixed_latency_ms": (
            None
            if comm_fixed_latency_ms is None
            else float(comm_fixed_latency_ms)
        ),
        "comm_fixed_packet_loss_percent": (
            None
            if comm_fixed_packet_loss_percent is None
            else float(comm_fixed_packet_loss_percent)
        ),
        "communication_summary": run_communication_summary,
        "live_resource_belief": bool(live_resource_belief),
        "strict_map_delivery": bool(strict_map_delivery),
        "visual_world_belief_enabled": bool(visual_world_belief),
        "visual_semantic_source": (
            "segformer" if bool(visual_world_belief) else "none"
        ),
        "habitat_gt_semantic_used": False,
        "spatial_completion_intervention": str(
            spatial_completion_intervention
        ),
        "camera_off_lite": bool(camera_off_lite),
        "model_spatial_completion_arm": (
            None
            if model is None
            else getattr(model, "spatial_completion_arm", None)
        ),
        "model_spatial_completion_gates": (
            None
            if model is None
            else {
                str(key): float(value)
                for key, value in (
                    getattr(model, "spatial_completion_gates", {}) or {}
                ).items()
            }
        ),
        "model_spatial_completion_shuffle_fields": (
            None
            if model is None
            or getattr(model, "spatial_completion_shuffle_fields", None)
            is None
            else list(model.spatial_completion_shuffle_fields)
        ),
        "model_spatial_completion_mask_content_fields": (
            None
            if model is None
            or getattr(
                model, "spatial_completion_mask_content_fields", None
            )
            is None
            else list(model.spatial_completion_mask_content_fields)
        ),
        "model_spatial_completion_mask_geometry_content": (
            None
            if model is None
            else bool(
                getattr(
                    model,
                    "spatial_completion_mask_geometry_content",
                    True,
                )
            )
        ),
        "vision_mode": str(vision_mode) if bool(visual_world_belief) else None,
        "segformer_checkpoint": (
            None
            if segformer_checkpoint is None
            else str(Path(segformer_checkpoint).expanduser().resolve())
        ),
        "visual_ontology_json": (
            None
            if visual_ontology_json is None
            else str(Path(visual_ontology_json).expanduser().resolve())
        ),
        "visual_runtime_contract": resolved_visual_contract,
        "visual_runtime_contract_path": (
            None
            if visual_runtime_contract_path is None
            else str(
                Path(visual_runtime_contract_path).expanduser().resolve()
            )
        ),
        "visual_runtime_contract_verified": bool(
            (visual_world_belief or camera_off_lite)
            and resolved_visual_contract is not None
        ),
        "visual_belief_encoder_call_count": (
            0 if visual_runtime is None else visual_runtime.encoder_call_count
        ),
        "visual_belief_records": visual_belief_records,
        "spatial_patch_size": int(spatial_patch_size),
        "spatial_patch_resolution_m": float(spatial_patch_resolution_m),
        "forward_frontier_mask": str(forward_frontier_mask),
        "consequence_audit_enabled": bool(consequence_audit),
        "consequence_execution_horizon_m": (
            None
            if consequence_execution_horizon_m is None
            else float(consequence_execution_horizon_m)
        ),
        "consequence_random_audit": consequence_summary,
        "counterfactual_consequence_random_audits": (
            counterfactual_consequence_summaries
        ),
        "counterfactual_consequence_rerank_specs": [
            dict(spec) for spec in counterfactual_rerank_specs or ()
        ],
        "consequence_explanation_records": (
            consequence_explanation_records if bool(consequence_audit) else None
        ),
        "selected_consequence_state_summary": selected_state_summary,
        "aligned_consequence_inputs": bool(
            consequence_audit
            or visual_runtime is not None
            or (
                str(consequence_inputs_mode) == "auto"
                and str(scorer) == "model"
            )
        ),
        "consequence_inputs_mode": str(consequence_inputs_mode),
        "consequence_inputs_default_horizon_m": DEFAULT_CONSEQUENCE_INPUT_HORIZON_M,
        "seed": None if seed is None else int(seed),
        "target_switch_replan_distance_m": (
            None if target_switch_replan_distance_m is None else float(target_switch_replan_distance_m)
        ),
        "target_switch_count": int(total_switches),
        "target_switch_count_spatial": int(total_switches_spatial),
        "switch_after_clear_count": int(total_switch_after_clear),
        "switch_after_clear_count_spatial": int(total_switch_after_clear_spatial),
        "premature_switch_count": int(total_premature_switch),
        "premature_switch_count_spatial": int(total_premature_switch_spatial),
        "spatial_switch_tolerance_m": float(target_match_tolerance_m),
        # Effective-penalty observability: what hysteresis the run ACTUALLY had,
        # not just the nominal alpha/mode (head mode on a head-less checkpoint
        # silently degrades to bare Hungarian).
        "effective_switch_penalty": (
            float(switch_penalty_alpha) * float(switch_penalty_const)
            if switch_penalty_mode == "const"
            else None
        ),
        "switch_head_available": bool(run_switch_head_available),
        "switch_advantage_head_available": bool(
            run_switch_advantage_head_available
        ),
        "inference_hysteresis_active": bool(run_hysteresis_applied),
        "history_embedding_source": str(history_embedding_source),
        "teacher_norm_mode": str(teacher_norm_mode),
        "teacher_branch_mode": (
            "isolated_fork"
            if scorer == "teacher" or scorer in ORACLE_SCORERS
            else "not_applicable"
        ),
        "teacher_is_global_upper_bound": False,
        "oracle_privileged": bool(scorer in ORACLE_SCORERS),
        "oracle_scorer": str(scorer) if scorer in ORACLE_SCORERS else None,
        "oracle_weight_candidates": [
            {str(key): float(value) for key, value in candidate.items()}
            for candidate in oracle_weight_candidates
        ],
        "oracle_weight_candidate_count": int(len(oracle_weight_candidates)),
        "oracle_weight_seed": (
            int(oracle_weight_seed)
            if scorer in {"oracle_adaptive_weights", "oracle_global_weights"}
            else None
        ),
        "oracle_fixed_weight_index": (
            int(oracle_fixed_weight_index)
            if scorer == "oracle_global_weights"
            else None
        ),
        "oracle_joint_shortlist": (
            int(oracle_joint_shortlist) if scorer == "oracle_joint" else None
        ),
        "oracle_joint_max_actions": (
            int(oracle_joint_max_actions) if scorer == "oracle_joint" else None
        ),
        "oracle_hstep_horizon": (
            int(oracle_hstep_horizon) if scorer == "oracle_hstep" else None
        ),
        "oracle_hstep_beam_width": (
            int(oracle_hstep_beam_width) if scorer == "oracle_hstep" else None
        ),
        "oracle_hstep_shortlist": (
            int(oracle_hstep_shortlist) if scorer == "oracle_hstep" else None
        ),
        "oracle_hstep_discount": (
            float(oracle_hstep_discount) if scorer == "oracle_hstep" else None
        ),
        "oracle_step_records": oracle_step_records,
        "oracle_branch_isolation_audit": bool(oracle_branch_isolation_audit),
        "oracle_branch_isolation_audit_result": oracle_isolation_audit_result,
        "oracle_deviations": (
            list(ORACLE_DEVIATIONS) if scorer in ORACLE_SCORERS else []
        ),
        "coverage_metric_version": "mr_space_fused_actual_split_v3",
        "prev_target_still_valid_rate": float(total_still_valid / max(total_decisions, 1)),
        "one_step_arrival_rate": float(total_one_step_arrival / max(total_decisions, 1)),
        "mean_lock_duration": mean_lock_duration,
        "mean_lock_duration_spatial": mean_lock_duration_spatial,
        "coverage_at_T": mean_coverage,
        "true_coverage_at_T": float(total_true_coverage / episode_count),
        "actual_robot_coverage_at_T": mean_actual_coverage,
        "completed_rate": float(completed_count / episode_count),
        "completed_scenes": int(completed_count),
        "termination_reason_counts": termination_reason_counts,
        "termination_schema": "mr_space_termination.v1",
        "causal_efficiency_metric_schema": "mr_space_exploration_efficiency.v2",
        "coverage_auc_pp": mean_coverage_auc_pp,
        "server_coverage_auc_pp": mean_server_coverage_auc_pp,
        "coverage_time_90_s": coverage_time_90_s,
        "coverage_time_95_s": coverage_time_95_s,
        "coverage_time_aggregation": "mean_reached_scenes_only",
        "coverage_90_reach_rate": float(
            coverage_90_reached / episode_count
        ),
        "coverage_95_reach_rate": float(
            coverage_95_reached / episode_count
        ),
        "coverage_path_90_m_reached_mean": mean_path_90_m,
        "coverage_path_95_m_reached_mean": mean_path_95_m,
        "overlap_redundancy_90_reached_mean": mean_overlap_90,
        "overlap_redundancy_95_reached_mean": mean_overlap_95,
        "overlap_redundancy_final_mean": mean_overlap_final,
        "agent_observed_cell_balance_final_mean": mean_balance_final,
        "observation_redundancy_final_mean": (
            mean_observation_redundancy_final
        ),
        "observation_redundancy_available_episodes": int(
            observation_redundancy_available_episodes
        ),
        "observation_scan_count": int(total_observation_scan_count),
        "observation_scan_source_counts": dict(
            observation_scan_source_counts
        ),
        "observation_event_contract": {
            "schema": "lite_grid_scan_cells.v1",
            "scope": "evaluator_only_reset_and_execution_outcome",
            "cell_order": "row_col",
            "macro_step_dedup_key": "robot_id,step,cell",
            "model_input": False,
        },
        "target_switch_rate_90_reached_mean": mean_switch_rate_90,
        "target_switch_rate_95_reached_mean": mean_switch_rate_95,
        **run_latency_summary,
        "decision_latency_scope": (
            "scorer_forward_or_score_plus_shared_decode"
        ),
        "decision_latency_warmup_decisions": int(
            latency_warmup_decisions
        ),
        "path_length_m": float(total_path_m),
        "mean_path_length_m": float(total_path_m / episode_count),
        "stagnation_count": int(total_stagnation_count),
        "mean_stagnation_count": float(
            total_stagnation_count / episode_count
        ),
        "stagnation_rate": float(
            total_stagnation_count / max(total_executed_steps, 1)
        ),
        "stagnation_min_coverage_gain": (
            DEFAULT_STAGNATION_MIN_COVERAGE_GAIN
        ),
        "covered_area_m2_mean": covered_area_m2,
        "actual_covered_area_m2_mean": actual_covered_area_m2,
        "covered_area_per_meter_m2_per_m_mean": covered_area_per_meter,
        "path_length_per_covered_area_m_per_m2_mean": (
            path_length_per_covered_area
        ),
        # Kept as a compatibility alias, now with the documented m^2/m unit.
        "coverage_per_meter": covered_area_per_meter,
        "coverage_per_meter_unit": "m2_per_m",
        "coverage_per_meter_aggregation": "mean_of_scene_metrics",
        "coverage_per_switch": coverage_per_switch,
        "replan_motion_loss_total": float(total_replan_motion_loss),
        "episode_metrics": episode_metrics,
    }
    if bool(emit_merge_components):
        report["rollout_shard"] = {
            "scene_start": int(scene_start),
            "scene_stop": int(scene_stop),
            "full_scene_count": int(len(all_scenes)),
        }
        report["_rollout_merge_components"] = {
            "total_switches": int(total_switches),
            "total_switches_spatial": int(total_switches_spatial),
            "total_switch_after_clear": int(total_switch_after_clear),
            "total_switch_after_clear_spatial": int(
                total_switch_after_clear_spatial
            ),
            "total_premature_switch": int(total_premature_switch),
            "total_premature_switch_spatial": int(
                total_premature_switch_spatial
            ),
            "total_still_valid": int(total_still_valid),
            "total_one_step_arrival": int(total_one_step_arrival),
            "total_decisions": int(total_decisions),
            "total_lock_duration": int(total_lock_duration),
            "total_lock_segments": int(total_lock_segments),
            "total_lock_duration_spatial": int(total_lock_duration_spatial),
            "total_lock_segments_spatial": int(total_lock_segments_spatial),
            "total_coverage": float(total_coverage),
            "total_true_coverage": float(total_true_coverage),
            "total_actual_coverage": float(total_actual_coverage),
            "total_path_m": float(total_path_m),
            "total_replan_motion_loss": float(total_replan_motion_loss),
            "run_switch_head_available": bool(run_switch_head_available),
            "run_switch_advantage_head_available": bool(
                run_switch_advantage_head_available
            ),
            "run_hysteresis_applied": bool(run_hysteresis_applied),
            "run_consequence_rerank_applied": bool(
                run_consequence_rerank_applied
            ),
            "baseline_utility_modes": sorted(baseline_utility_modes),
        }
    return report


def _validate_oracle_configuration(
    *,
    scorer: str,
    assignment_decode: str,
    oracle_weight_candidate_count: int,
    oracle_fixed_weight_index: int,
    oracle_joint_shortlist: int,
    oracle_joint_max_actions: int,
    oracle_hstep_horizon: int,
    oracle_hstep_beam_width: int,
    oracle_hstep_shortlist: int,
    oracle_hstep_discount: float,
    switch_penalty_alpha: float,
    comm_penalty_beta: float,
    consequence_rerank_weight: float,
    switch_advantage_enabled: bool,
) -> None:
    if scorer not in ORACLE_SCORERS:
        return
    if str(assignment_decode) != "hungarian":
        raise ValueError("oracle scorers require assignment_decode='hungarian'")
    if float(switch_penalty_alpha) != 0.0:
        raise ValueError("oracle scorers require switch_penalty_alpha=0")
    if float(comm_penalty_beta) != 0.0:
        raise ValueError("oracle scorers require comm_penalty_beta=0")
    if float(consequence_rerank_weight) != 0.0:
        raise ValueError("oracle scorers forbid consequence reranking")
    if bool(switch_advantage_enabled):
        raise ValueError("oracle scorers forbid switch-advantage inference penalties")
    if scorer in {"oracle_adaptive_weights", "oracle_global_weights"}:
        count = int(oracle_weight_candidate_count)
        if count < 1 or count > 256:
            raise ValueError("oracle weight candidate count must be in [1, 256]")
        if scorer == "oracle_global_weights" and not (
            0 <= int(oracle_fixed_weight_index) < count
        ):
            raise ValueError(
                "oracle fixed weight index must be within the candidate set"
            )
    if scorer == "oracle_joint":
        if not 1 <= int(oracle_joint_shortlist) <= 12:
            raise ValueError("oracle joint shortlist must be in [1, 12]")
        if int(oracle_joint_max_actions) < 0:
            raise ValueError("oracle joint max actions must be >= 0")
    if scorer == "oracle_hstep":
        if int(oracle_hstep_horizon) != 2:
            raise ValueError("oracle hstep horizon must equal 2")
        if int(oracle_hstep_beam_width) <= 0:
            raise ValueError("oracle hstep beam width must be > 0")
        if not 1 <= int(oracle_hstep_shortlist) <= 12:
            raise ValueError("oracle hstep shortlist must be in [1, 12]")
        if not math.isfinite(float(oracle_hstep_discount)) or float(
            oracle_hstep_discount
        ) < 0.0:
            raise ValueError("oracle hstep discount must be finite and >= 0")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=None)
    parser.add_argument(
        "--ncm-checkpoint",
        default=None,
        help="Optional NeuralCoMapping checkpoint; random CPU weights are used when omitted",
    )
    parser.add_argument(
        "--allow-ncm-robot-count-ood",
        action="store_true",
        help=(
            "Explicitly allow a NeuralCoMapping checkpoint trained with a "
            "different robot count; the zero-shot OOD status is recorded"
        ),
    )
    parser.add_argument(
        "--allow-ncm-canvas-size-ood",
        action="store_true",
        help=(
            "Explicitly expand an oversized NeuralCoMapping raster to the "
            "next multiple of eight without changing actor weights"
        ),
    )
    parser.add_argument(
        "--owned-rl-checkpoint",
        default=None,
        help="Ownership-aware MADDPG checkpoint for scorer=owned_rl",
    )
    parser.add_argument(
        "--owned-rl-ownership-bias-per-meter",
        type=float,
        default=1.0,
        help="Frozen ownership logit penalty used by scorer=owned_rl",
    )
    parser.add_argument("--scene-list", required=True)
    parser.add_argument("--robots", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument(
        "--stop-at-true-coverage",
        type=float,
        default=None,
        help=(
            "Deprecated compatibility alias for --stop-at-fused-coverage"
        ),
    )
    parser.add_argument(
        "--stop-at-fused-coverage",
        type=float,
        default=None,
        help=(
            "Stop after the delivery-aware fused map first reaches this "
            "coverage threshold"
        ),
    )
    parser.add_argument(
        "--latency-warmup-decisions",
        type=int,
        default=0,
        help="Discard this many initial real decision calls from latency summaries",
    )
    parser.add_argument(
        "--episode-output-dir",
        default=None,
        help="Atomically write one completed JSON record per scene",
    )
    parser.add_argument(
        "--protocol-fingerprint",
        default=None,
        help="Frozen campaign protocol SHA-256 copied into every episode",
    )
    parser.add_argument("--campaign-manifest-sha256", default=None)
    parser.add_argument("--campaign-manifest-payload-sha256", default=None)
    parser.add_argument("--code-tree-sha256", default=None)
    parser.add_argument("--worker-id", default=None)
    parser.add_argument("--campaign-kind", default=None)
    parser.add_argument("--episode-schema", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--require-exact-state-dict",
        action="store_true",
        help=(
            "Fail before rollout if the checkpoint has any missing or "
            "unexpected model tensor under the active runtime."
        ),
    )
    parser.add_argument("--scene-limit", type=int, default=None)
    parser.add_argument(
        "--scene-start",
        type=int,
        default=0,
        help="Zero-based offset into the original scene list; preserves global scene seeding",
    )
    parser.add_argument(
        "--scene-indices-file",
        default=None,
        help=(
            "Optional sorted unique zero-based indices into the original scene "
            "list, one integer per line. Preserves each global scene index and "
            "scene seed; cannot be combined with --scene-start/--scene-limit."
        ),
    )
    parser.add_argument(
        "--emit-merge-components",
        action="store_true",
        help="Emit exact additive accumulators for deadline-driven scene-shard merging",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--baseline-beta",
        type=float,
        default=1.0,
        help=(
            "Distance weight beta in costutil, auction, and hungarian_rule "
            "(unused by minpos/random/rrt_assigner/coexplore_rank)"
        ),
    )
    parser.add_argument(
        "--baseline-visibility-radius-m",
        type=float,
        default=3.0,
        help="Visibility radius in meters for costutil frontier-utility discounting",
    )
    parser.add_argument(
        "--rrt-information-multiplier",
        type=float,
        default=3.0,
        help="rrt_assigner information-gain multiplier (upstream default: 3.0)",
    )
    parser.add_argument(
        "--rrt-hysteresis-radius-m",
        type=float,
        default=3.0,
        help="rrt_assigner previous-target hysteresis radius (upstream default: 3.0 m)",
    )
    parser.add_argument(
        "--rrt-hysteresis-gain",
        type=float,
        default=2.0,
        help="rrt_assigner in-radius information-gain multiplier (upstream default: 2.0)",
    )
    parser.add_argument(
        "--coexplore-size-weight",
        type=float,
        default=1.0,
        help="Weight on coExplore's descending frontier-size rank",
    )
    parser.add_argument(
        "--coexplore-distance-weight",
        type=float,
        default=1.0,
        help="Weight on coExplore's normalized robot-frontier distance cost",
    )
    parser.add_argument(
        "--coexplore-spread-weight",
        type=float,
        default=1.0,
        help="Weight on coExplore's per-frontier relative robot-distance rank",
    )
    parser.add_argument("--switch-penalty-alpha", type=float, default=0.0)
    parser.add_argument("--switch-penalty-warmup-steps", type=int, default=0)
    parser.add_argument("--comm-penalty-beta", type=float, default=0.0)
    parser.add_argument("--consequence-rerank-weight", type=float, default=0.0)
    parser.add_argument(
        "--consequence-rerank-score-weight", type=float, default=1.0
    )
    parser.add_argument(
        "--consequence-rerank-mode",
        choices=["borda", "nash"],
        default="borda",
    )
    for name in (
        "coverage_gain",
        "travel_cost",
        "communication_risk",
        "target_switching_risk",
    ):
        parser.add_argument(
            f"--consequence-rerank-{name.replace('_', '-')}-weight",
            type=float,
            default=1.0,
        )
    parser.add_argument(
        "--legacy-inference-switch-penalty",
        action="store_true",
        help="Use predicted switch_regret as inference-time penalty and replan_motion_loss metric (historical smoke only)",
    )
    parser.add_argument(
        "--strict-const-hysteresis",
        action="store_true",
        help="Ablation control: allow a const-mode hysteresis penalty (alpha*const for j != locked) under the strict env-replan-cost protocol, to isolate whether the LEARNED advantage penalty beats a flat commitment bias",
    )
    parser.add_argument(
        "--target-switch-replan-distance-m",
        type=float,
        default=None,
        help="Env-integrated replan cost passed to Lite env during rollout eval",
    )
    parser.add_argument("--target-match-tolerance-m", type=float, default=1.5)
    parser.add_argument(
        "--teacher-gain-key",
        default="future_coverage_gain",
        help=(
            "Gain source for the privileged teacher scorer (scorer=teacher). "
            "target_local_unknown_to_known_gain measures the frontier pocket live per branch."
        ),
    )
    parser.add_argument(
        "--teacher-norm-mode",
        choices=["global", "per_row"],
        default="global",
        help="Teacher continuous-term normalization for scorer=teacher: global (legacy) or per_row (row-contrastive).",
    )
    parser.add_argument(
        "--history-embedding-source",
        choices=["zeros", "model"],
        default="zeros",
        help=(
            "zeros = legacy all-zero robot/frontier embeddings in the composite history "
            "(RobotContextEncoder sees only 2 live position dims); model = feed the encoder's "
            "real embeddings (ablation probe; mismatched for zero-history-trained checkpoints)."
        ),
    )
    parser.add_argument(
        "--scorer",
        choices=[
            "model",
            "greedy",
            "teacher",
            "oracle_adaptive_weights",
            "oracle_global_weights",
            "oracle_joint",
            "oracle_hstep",
            "oracle_best_response",
            "oracle_br2",
            "costutil",
            "minpos",
            "auction",
            "hungarian_rule",
            "random",
            "rrt_assigner",
            "coexplore_rank",
            "pipe",
            "neuralcomapping",
            "owned_rl",
        ],
        default="model",
        help=(
            "greedy = nearest-frontier; teacher = privileged isolated one-step reference "
            "(not a guaranteed global upper bound); "
            "oracle_adaptive_weights/oracle_global_weights/oracle_joint/"
            "oracle_hstep = privileged headroom diagnostics; "
            "costutil/minpos/auction/hungarian_rule/random/rrt_assigner/"
            "coexplore_rank = non-privileged classical baselines. "
            "neuralcomapping = learned non-privileged NeuralCoMapping baseline; "
            "owned_rl = frozen ownership-aware MADDPG actor logits. "
            "All use the shared masked assignment decode path."
        ),
    )
    parser.add_argument(
        "--assignment-decode",
        choices=["hungarian", "independent"],
        default="hungarian",
        help=(
            "hungarian = coordinated one-to-one assignment (legacy default); "
            "independent = masked per-robot argmax with duplicate frontiers allowed"
        ),
    )
    parser.add_argument(
        "--oracle-weight-candidates",
        type=int,
        default=8,
        help="Number of deterministic O2 weight candidates (1..256)",
    )
    parser.add_argument(
        "--oracle-weight-seed",
        type=int,
        default=20260720,
        help="Seed used only to declare the O2 candidate weight set",
    )
    parser.add_argument(
        "--oracle-fixed-weight-index",
        type=int,
        default=0,
        help="Candidate index for the O2 single-global-weight arm",
    )
    parser.add_argument(
        "--oracle-joint-shortlist",
        type=int,
        default=12,
        help="Per-robot O3 candidate shortlist (1..12)",
    )
    parser.add_argument(
        "--oracle-joint-max-actions",
        type=int,
        default=0,
        help="Optional O3 root joint-action cap; 0 evaluates all",
    )
    parser.add_argument(
        "--oracle-hstep-horizon",
        type=int,
        default=2,
        help="Registered O4 rolling horizon (must be 2)",
    )
    parser.add_argument(
        "--oracle-hstep-beam-width",
        type=int,
        default=8,
        help="O4 root beam width",
    )
    parser.add_argument(
        "--oracle-hstep-shortlist",
        type=int,
        default=4,
        help="Per-robot O4 candidate shortlist (1..12)",
    )
    parser.add_argument(
        "--oracle-hstep-discount",
        type=float,
        default=1.0,
        help="O4 second-step utility discount",
    )
    parser.add_argument(
        "--oracle-branch-isolation-audit",
        action="store_true",
        help="Fail if a fixed assignment differs with/without an extra branch",
    )
    parser.add_argument(
        "--switch-penalty-mode",
        choices=["head", "const"],
        default="head",
        help="const = flat alpha*const switch cost instead of the switch head prediction (hysteresis control)",
    )
    parser.add_argument("--switch-penalty-const", type=float, default=0.15)
    parser.add_argument(
        "--switch-advantage-enabled",
        action="store_true",
        help="Consume the learned signed switch-advantage head: score' = score - alpha*I(j!=locked)*ReLU(margin - A_hat*scale). Requires a checkpoint whose aux_contract contains the trained head; alpha comes from --switch-penalty-alpha and is NOT zeroed under env replan cost.",
    )
    parser.add_argument("--switch-advantage-margin", type=float, default=0.0)
    parser.add_argument(
        "--switch-penalty-head-transform",
        choices=["sigmoid", "relu"],
        default="sigmoid",
        help="How mode=head maps the switch_regret regression output to a cost: "
        "sigmoid = legacy squash (zero regret still costs 0.5*alpha); "
        "relu = linear in predicted regret, zero/negative regret is free",
    )
    parser.add_argument(
        "--simulate-comm-delivery",
        action="store_true",
        help="Route map/status updates through the comm QoS delivery queues (delayed, lossy server belief)",
    )
    parser.add_argument(
        "--comm-max-range-m",
        type=float,
        default=None,
        help="Override the comm QoS model's max_range_meters (smaller = harsher degradation with distance)",
    )
    parser.add_argument(
        "--comm-fixed-latency-ms",
        type=float,
        default=None,
        help=(
            "Replace connected-link analytic latency with this exact value; "
            "requires strict delayed map/resource delivery"
        ),
    )
    parser.add_argument(
        "--comm-fixed-packet-loss-percent",
        type=float,
        default=None,
        help=(
            "Replace connected-link analytic packet loss with this exact "
            "percentage and enable packet-level delivery accounting"
        ),
    )
    parser.add_argument(
        "--live-resource-belief",
        action="store_true",
        help="Enable delayed live battery/comm belief in server resource state (must match the model's training data regime)",
    )
    parser.add_argument(
        "--strict-map-delivery",
        action="store_true",
        help="Route map content through the comm latency queue for real (fixed harness; default keeps legacy bypass)",
    )
    parser.add_argument(
        "--realism-profile",
        choices=list(REALISM_PROFILES),
        default="legacy",
        help=(
            "Shared simulator realism/safety contract. "
            "guohua_v2_reachability plans on known-free belief cells, blocks "
            "unknown space, and retains ground truth only as a collision constraint."
        ),
    )
    parser.add_argument(
        "--visual-world-belief",
        action="store_true",
        help=(
            "Build the causal team RGB-D/SegFormer belief required by "
            "spatial-completion checkpoints. Habitat GT semantics are forbidden."
        ),
    )
    parser.add_argument("--segformer-checkpoint", default=None)
    parser.add_argument("--visual-ontology-json", default=None)
    parser.add_argument(
        "--visual-runtime-contract",
        default=None,
        help=(
            "Frozen JSON built from the training dataset; optional only when "
            "the checkpoint already embeds the identical contract."
        ),
    )
    parser.add_argument("--segformer-device", default="cpu")
    parser.add_argument(
        "--vision-mode", choices=["embedded", "ipc"], default="embedded"
    )
    parser.add_argument(
        "--vision-address", default="/tmp/habitat_vision.sock"
    )
    parser.add_argument("--visual-data-path", default="data")
    parser.add_argument("--scene-glb-root", default=None)
    parser.add_argument("--visual-width", type=int, default=320)
    parser.add_argument("--visual-height", type=int, default=240)
    parser.add_argument("--visual-gpu-device-id", type=int, default=0)
    parser.add_argument(
        "--lidar-blind-spots",
        default="none",
        help=(
            "Comma list of planar-lidar blind spots made transparent to rays: "
            "glass,drop,overhang (or all/none). Requires "
            "--blind-spot-footprints-dir. 'none' with a footprints dir runs the "
            "blind-spot protocol (motion hazards + metrics) with ideal sensing."
        ),
    )
    parser.add_argument("--blind-spot-footprints-dir", default=None)
    parser.add_argument(
        "--vision-blind-spot-correction",
        choices=["none", "oracle", "segformer", "ttt_memory", "gdnv2_memory", "gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only"],
        default="none",
    )
    parser.add_argument("--blind-spot-camera-range-m", type=float, default=4.0)
    parser.add_argument(
        "--hazard-dynamics", choices=["none", "realistic"], default="none",
        help="code_vis2: realistic = drop-off disables the robot (or --hazard-drop-mode stop), "
             "glass/overhang collision = safety stop + back-off; costs step budget and clock",
    )
    parser.add_argument("--hazard-drop-mode", choices=["disable", "stop"], default="disable")
    parser.add_argument("--hazard-drop-stop-s", type=float, default=60.0)
    parser.add_argument("--hazard-collision-stop-s", type=float, default=5.0)
    parser.add_argument("--hazard-backoff-m", type=float, default=0.3)
    parser.add_argument(
        "--blind-spot-segformer-rule", choices=["argmax", "mass", "geo", "argmax+geo", "mass+geo"], default="argmax"
    )
    parser.add_argument(
        "--blind-spot-segformer-cache-dir",
        default=None,
        help="Per-scene SegFormer cache (build_segformer_cache.py) used by --vision-blind-spot-correction segformer",
    )
    parser.add_argument(
        "--strict-online-rgbd",
        action="store_true",
        help="Run 100% real-time online Habitat-Sim RGB-D + live SegFormer; strictly forbids any disk segcache fallback",
    )
    parser.add_argument(
        "--online-segformer-checkpoint",
        default=None,
        help="SegFormer checkpoint path for --strict-online-rgbd (defaults to --segformer-checkpoint)",
    )
    parser.add_argument(
        "--online-visual-ontology-json",
        default=None,
        help="Visual ontology JSON for --strict-online-rgbd (defaults to --visual-ontology-json)",
    )
    parser.add_argument(
        "--online-vision-device",
        default="cuda",
        help="Torch device for --strict-online-rgbd SegFormer inference (default: cuda)",
    )
    parser.add_argument("--spatial-patch-size", type=int, default=80)
    parser.add_argument(
        "--spatial-patch-resolution-m", type=float, default=0.5
    )
    parser.add_argument(
        "--spatial-completion-intervention",
        choices=list(SPATIAL_COMPLETION_INTERVENTIONS),
        default="checkpoint",
        help=(
            "Fixed-checkpoint causal control: map_off hard-bypasses all "
            "world evidence; registered visual arms override only modality "
            "gates/content while preserving learned weights."
        ),
    )
    parser.add_argument(
        "--forward-frontier-mask",
        choices=["valid", "none"],
        default="valid",
        help="What frontier_mask the model forward sees: valid = action mask (legacy inference), none = match offline training (mask ablation)",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--consequence-audit",
        action="store_true",
        help=(
            "Emit validated physical predictions for the selected assignment and "
            "compare them with every feasible one-to-one assignment"
        ),
    )
    parser.add_argument(
        "--consequence-execution-horizon-m",
        type=float,
        default=None,
        help="Explicit physical horizon matching the consequence-head training labels",
    )
    parser.add_argument(
        "--consequence-inputs",
        choices=list(CONSEQUENCE_INPUT_MODES),
        default="auto",
        help=(
            "auto (default): always build aligned analytic consequence inputs "
            "(A* travel cost, comm rule, path_data) for scorer=model so "
            "inference matches training; off: reproduce the legacy protocol "
            "that zero-filled these inputs unless --consequence-audit was set"
        ),
    )
    parser.add_argument(
        "--disable-consequence-head",
        action="append",
        default=[],
        choices=list(DEPLOYABLE_CONSEQUENCE_HEADS),
        help=(
            "Closed-loop exact same-checkpoint intervention. The model's "
            "bit-exact counterfactual score with this one consequence feature "
            "neutralized is sent to the shared assignment decoder."
        ),
    )
    parser.add_argument(
        "--require-consequence-audit-pass",
        action="store_true",
        help="Exit nonzero unless all four validated consequences beat random",
    )
    parser.add_argument(
        "--counterfactual-consequence-rerank",
        action="append",
        default=[],
        metavar="SPEC",
        help=(
            "Audit without executing name:mode:rerank:score:gain:travel:comm:"
            "switch; may be repeated"
        ),
    )
    args = parser.parse_args()
    global _BLIND_SPOT_CONFIG
    if args.blind_spot_footprints_dir is not None:
        from st_entrygraph_lite.blind_spots import parse_kinds

        _BLIND_SPOT_CONFIG = {
            "footprints_dir": str(Path(args.blind_spot_footprints_dir).expanduser()),
            "kinds": parse_kinds(args.lidar_blind_spots),
            "correction": str(args.vision_blind_spot_correction),
            "risk_memory_mode": os.environ.get("BLIND_SPOT_RISK_MEMORY", "auto"),
            "camera_range_m": float(args.blind_spot_camera_range_m),
            "segformer_cache_dir": (
                None if bool(args.strict_online_rgbd) else args.blind_spot_segformer_cache_dir
            ),
            "segformer_rule": str(args.blind_spot_segformer_rule),
            "strict_online_rgbd": bool(args.strict_online_rgbd),
            "online_segformer_checkpoint": args.online_segformer_checkpoint or args.segformer_checkpoint,
            "online_visual_ontology_json": args.online_visual_ontology_json or args.visual_ontology_json,
            "online_vision_device": str(args.online_vision_device),
            **(
                {"hazard_kwargs": {
                    "hazard_dynamics": "realistic", "drop_mode": str(args.hazard_drop_mode),
                    "drop_stop_s": float(args.hazard_drop_stop_s), "collision_stop_s": float(args.hazard_collision_stop_s),
                    "backoff_m": float(args.hazard_backoff_m)}}
                if args.hazard_dynamics == "realistic" else {}
            ),
        }
    elif (
        str(args.lidar_blind_spots).strip().lower() not in {"none", "off", ""}
        or args.vision_blind_spot_correction != "none"
        or args.hazard_dynamics != "none"
    ):
        parser.error("--lidar-blind-spots / --vision-blind-spot-correction need --blind-spot-footprints-dir")

    if str(args.scorer) == "model" and args.model_path is None:
        raise SystemExit("--model-path is required when --scorer model")
    if str(args.scorer) == "owned_rl":
        if (
            args.owned_rl_checkpoint is None
            or not Path(args.owned_rl_checkpoint).expanduser().is_file()
        ):
            raise SystemExit(
                "--owned-rl-checkpoint is required when --scorer owned_rl"
            )
        if float(args.owned_rl_ownership_bias_per_meter) < 0.0:
            raise SystemExit(
                "--owned-rl-ownership-bias-per-meter must be nonnegative"
            )
    if bool(args.visual_world_belief):
        if str(args.scorer) != "model":
            raise SystemExit("--visual-world-belief requires --scorer model")
        if (
            args.segformer_checkpoint is None
            or not Path(args.segformer_checkpoint).expanduser().is_dir()
        ):
            raise SystemExit(
                "--visual-world-belief requires a local --segformer-checkpoint directory"
            )
        if (
            args.visual_ontology_json is None
            or not Path(args.visual_ontology_json).expanduser().is_file()
        ):
            raise SystemExit(
                "--visual-world-belief requires --visual-ontology-json"
            )
        if (
            args.visual_runtime_contract is not None
            and not Path(args.visual_runtime_contract).expanduser().is_file()
        ):
            raise SystemExit("--visual-runtime-contract does not exist")
        if int(args.spatial_patch_size) <= 0 or float(
            args.spatial_patch_resolution_m
        ) <= 0.0:
            raise SystemExit("spatial patch size/resolution must be positive")

    try:
        _validate_oracle_configuration(
            scorer=str(args.scorer),
            assignment_decode=str(args.assignment_decode),
            oracle_weight_candidate_count=int(args.oracle_weight_candidates),
            oracle_fixed_weight_index=int(args.oracle_fixed_weight_index),
            oracle_joint_shortlist=int(args.oracle_joint_shortlist),
            oracle_joint_max_actions=int(args.oracle_joint_max_actions),
            oracle_hstep_horizon=int(args.oracle_hstep_horizon),
            oracle_hstep_beam_width=int(args.oracle_hstep_beam_width),
            oracle_hstep_shortlist=int(args.oracle_hstep_shortlist),
            oracle_hstep_discount=float(args.oracle_hstep_discount),
            switch_penalty_alpha=float(args.switch_penalty_alpha),
            comm_penalty_beta=float(args.comm_penalty_beta),
            consequence_rerank_weight=float(args.consequence_rerank_weight),
            switch_advantage_enabled=bool(args.switch_advantage_enabled),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    use_env_replan_cost = not bool(args.legacy_inference_switch_penalty)
    if (
        use_env_replan_cost
        and float(args.switch_penalty_alpha) > 0.0
        and not bool(args.switch_advantage_enabled)
        and not (bool(args.strict_const_hysteresis) and str(args.switch_penalty_mode) == "const")
        and str(args.scorer) not in (PURE_BASELINE_SCORERS | ORACLE_SCORERS)
    ):
        raise SystemExit(
            "Formal rollout eval uses env replan_motion_loss_m by default. "
            "Pass --legacy-inference-switch-penalty to use inference-time switch_regret penalties, "
            "--switch-advantage-enabled for the learned advantage hysteresis (env-cost-aware labels), "
            "or --strict-const-hysteresis with --switch-penalty-mode const for the flat-bias ablation control."
        )
    if bool(args.consequence_audit) and (
        args.consequence_execution_horizon_m is None
        or not float(args.consequence_execution_horizon_m) > 0.0
    ):
        raise SystemExit(
            "--consequence-audit requires --consequence-execution-horizon-m > 0"
        )
    if bool(args.consequence_audit) and str(args.scorer) != "model":
        raise SystemExit("--consequence-audit requires --scorer model")
    if float(args.consequence_rerank_weight) > 0.0 and not bool(
        args.consequence_audit
    ):
        raise SystemExit(
            "--consequence-rerank-weight > 0 requires --consequence-audit "
            "for aligned physical inputs"
        )
    if bool(args.require_consequence_audit_pass) and not bool(
        args.consequence_audit
    ):
        raise SystemExit(
            "--require-consequence-audit-pass requires --consequence-audit"
        )
    try:
        counterfactual_rerank_specs = _parse_counterfactual_rerank_specs(
            args.counterfactual_consequence_rerank
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if counterfactual_rerank_specs and not bool(args.consequence_audit):
        raise SystemExit(
            "--counterfactual-consequence-rerank requires --consequence-audit"
        )
    if (
        bool(args.switch_advantage_enabled)
        and float(args.switch_penalty_alpha) <= 0.0
        and str(args.scorer) not in (PURE_BASELINE_SCORERS | ORACLE_SCORERS)
    ):
        raise SystemExit(
            "--switch-advantage-enabled needs --switch-penalty-alpha > 0 (it scales the ReLU penalty)."
        )

    scene_indices = None
    if args.scene_indices_file is not None:
        scene_indices_path = Path(args.scene_indices_file)
        scene_indices = [
            int(line.strip())
            for line in scene_indices_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

    report = evaluate_rollouts(
        model_path=None if args.model_path is None else Path(args.model_path),
        scene_list=Path(args.scene_list),
        robots=int(args.robots),
        max_steps=int(args.max_steps),
        device=str(args.device),
        require_exact_state_dict=bool(args.require_exact_state_dict),
        stop_at_true_coverage=args.stop_at_true_coverage,
        stop_at_fused_coverage=args.stop_at_fused_coverage,
        latency_warmup_decisions=int(args.latency_warmup_decisions),
        episode_output_dir=(
            None
            if args.episode_output_dir is None
            else Path(args.episode_output_dir)
        ),
        protocol_fingerprint=args.protocol_fingerprint,
        campaign_manifest_sha256=args.campaign_manifest_sha256,
        campaign_manifest_payload_sha256=(
            args.campaign_manifest_payload_sha256
        ),
        code_tree_sha256=args.code_tree_sha256,
        worker_id=args.worker_id,
        campaign_kind=args.campaign_kind,
        episode_schema=args.episode_schema,
        scene_limit=args.scene_limit,
        scene_start=int(args.scene_start),
        scene_indices=scene_indices,
        emit_merge_components=bool(args.emit_merge_components),
        switch_penalty_alpha=float(args.switch_penalty_alpha),
        switch_penalty_warmup_steps=int(args.switch_penalty_warmup_steps),
        comm_penalty_beta=float(args.comm_penalty_beta),
        consequence_rerank_weight=float(args.consequence_rerank_weight),
        consequence_rerank_score_weight=float(
            args.consequence_rerank_score_weight
        ),
        consequence_rerank_mode=str(args.consequence_rerank_mode),
        consequence_rerank_head_weights={
            "coverage_gain": float(
                args.consequence_rerank_coverage_gain_weight
            ),
            "travel_cost": float(args.consequence_rerank_travel_cost_weight),
            "communication_risk": float(
                args.consequence_rerank_communication_risk_weight
            ),
            "target_switching_risk": float(
                args.consequence_rerank_target_switching_risk_weight
            ),
        },
        use_env_replan_cost=use_env_replan_cost,
        target_switch_replan_distance_m=args.target_switch_replan_distance_m,
        scorer=str(args.scorer),
        assignment_decode=str(args.assignment_decode),
        switch_penalty_mode=str(args.switch_penalty_mode),
        switch_penalty_const=float(args.switch_penalty_const),
        switch_penalty_head_transform=str(args.switch_penalty_head_transform),
        switch_advantage_enabled=bool(args.switch_advantage_enabled),
        strict_const_hysteresis=bool(args.strict_const_hysteresis),
        switch_advantage_margin=float(args.switch_advantage_margin),
        target_match_tolerance_m=float(args.target_match_tolerance_m),
        simulate_comm_delivery=bool(args.simulate_comm_delivery),
        comm_max_range_m=args.comm_max_range_m,
        comm_fixed_latency_ms=args.comm_fixed_latency_ms,
        comm_fixed_packet_loss_percent=(
            args.comm_fixed_packet_loss_percent
        ),
        live_resource_belief=bool(args.live_resource_belief),
        strict_map_delivery=bool(args.strict_map_delivery),
        realism_profile=str(args.realism_profile),
        visual_world_belief=bool(args.visual_world_belief),
        segformer_checkpoint=(
            None
            if args.segformer_checkpoint is None
            else Path(args.segformer_checkpoint)
        ),
        visual_ontology_json=(
            None
            if args.visual_ontology_json is None
            else Path(args.visual_ontology_json)
        ),
        visual_runtime_contract_path=(
            None
            if args.visual_runtime_contract is None
            else Path(args.visual_runtime_contract)
        ),
        segformer_device=str(args.segformer_device),
        vision_mode=str(args.vision_mode),
        vision_address=str(args.vision_address),
        visual_data_path=str(args.visual_data_path),
        scene_glb_root=args.scene_glb_root,
        visual_width=int(args.visual_width),
        visual_height=int(args.visual_height),
        visual_gpu_device_id=int(args.visual_gpu_device_id),
        spatial_patch_size=int(args.spatial_patch_size),
        spatial_patch_resolution_m=float(args.spatial_patch_resolution_m),
        spatial_completion_intervention=str(
            args.spatial_completion_intervention
        ),
        forward_frontier_mask=str(args.forward_frontier_mask),
        teacher_gain_key=str(args.teacher_gain_key),
        teacher_norm_mode=str(args.teacher_norm_mode),
        history_embedding_source=str(args.history_embedding_source),
        baseline_beta=float(args.baseline_beta),
        baseline_visibility_radius_m=float(args.baseline_visibility_radius_m),
        rrt_information_multiplier=float(args.rrt_information_multiplier),
        rrt_hysteresis_radius_m=float(args.rrt_hysteresis_radius_m),
        rrt_hysteresis_gain=float(args.rrt_hysteresis_gain),
        coexplore_size_weight=float(args.coexplore_size_weight),
        coexplore_distance_weight=float(args.coexplore_distance_weight),
        coexplore_spread_weight=float(args.coexplore_spread_weight),
        seed=int(args.seed),
        consequence_audit=bool(args.consequence_audit),
        consequence_inputs_mode=str(args.consequence_inputs),
        disabled_consequence_heads=tuple(
            args.disable_consequence_head
        ),
        consequence_execution_horizon_m=args.consequence_execution_horizon_m,
        ncm_checkpoint=(
            None if args.ncm_checkpoint is None else Path(args.ncm_checkpoint)
        ),
        allow_ncm_robot_count_ood=bool(args.allow_ncm_robot_count_ood),
        allow_ncm_canvas_size_ood=bool(args.allow_ncm_canvas_size_ood),
        owned_rl_checkpoint=(
            None
            if args.owned_rl_checkpoint is None
            else Path(args.owned_rl_checkpoint)
        ),
        owned_rl_ownership_bias_per_meter=float(
            args.owned_rl_ownership_bias_per_meter
        ),
        counterfactual_rerank_specs=counterfactual_rerank_specs,
        oracle_weight_candidate_count=int(args.oracle_weight_candidates),
        oracle_weight_seed=int(args.oracle_weight_seed),
        oracle_fixed_weight_index=int(args.oracle_fixed_weight_index),
        oracle_joint_shortlist=int(args.oracle_joint_shortlist),
        oracle_joint_max_actions=int(args.oracle_joint_max_actions),
        oracle_hstep_horizon=int(args.oracle_hstep_horizon),
        oracle_hstep_beam_width=int(args.oracle_hstep_beam_width),
        oracle_hstep_shortlist=int(args.oracle_hstep_shortlist),
        oracle_hstep_discount=float(args.oracle_hstep_discount),
        oracle_branch_isolation_audit=bool(args.oracle_branch_isolation_audit),
    )
    if args.output:
        _write_episode_record_atomic(Path(args.output), report)
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    if bool(args.require_consequence_audit_pass):
        audit = report.get("consequence_random_audit") or {}
        if audit.get("verdict") != "PASS":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
