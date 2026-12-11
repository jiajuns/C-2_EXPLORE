"""Unit-preserving checkpoint contracts for interpretable consequence heads."""

from __future__ import annotations

from typing import Any, Dict, Mapping

from graph_scorer.travel_cost import TRAVEL_COST_ASTAR_HISTORY_KEY
from graph_scorer.consequence_features import (
    GAIN_PATH_PATCH_ELIGIBLE_CHANNEL,
    GAIN_PATH_PATCH_CHANNELS,
    resolve_gain_patch_eligible_channel,
)
from graph_scorer.consequence_target_contracts import (
    COMM_RISK_K_STEP_MODE,
    TRAVEL_COST_OVERHEAD_MODE,
    communication_risk_target_mode,
    travel_cost_target_mode,
)


LOCAL_COVERAGE_GAIN_TARGET = "target_local_unknown_to_known_gain"
CAUSAL_MARGINAL_COVERAGE_GAIN_SCHEMA = "causal_marginal_coverage_gain.v1"
CAUSAL_MARGINAL_COVERAGE_GAIN_TARGET = (
    "target_local_marginal_unknown_to_known_gain"
)
CAUSAL_MARGINAL_COVERAGE_GAIN_MASK = (
    f"{CAUSAL_MARGINAL_COVERAGE_GAIN_TARGET}_mask"
)
CAUSAL_MARGINAL_COVERAGE_REQUIRED_PROVENANCE = {
    "schema": CAUSAL_MARGINAL_COVERAGE_GAIN_SCHEMA,
    "label_key": CAUSAL_MARGINAL_COVERAGE_GAIN_TARGET,
    "mask_key": CAUSAL_MARGINAL_COVERAGE_GAIN_MASK,
    "legacy_label_overwritten": False,
    "baseline_policy": "candidate_idle_teammates_locked",
    "treatment_policy": "candidate_target_teammates_locked",
    "same_frozen_snapshot": True,
    "matched_branch_seed": True,
    "input_timing": "decision_time_server_belief",
    "label_map_source": "branch_real_merged_map",
    "student_after_state_used": False,
    "branch_after_state_role": "label_only",
    "branch_after_state_stored": False,
    "branch_after_state_student_input_allowed": False,
    "student_input_source": "pre_decision_only",
}
PHYSICAL_COVERAGE_GAIN_TARGETS = frozenset(
    {
        LOCAL_COVERAGE_GAIN_TARGET,
        CAUSAL_MARGINAL_COVERAGE_GAIN_TARGET,
        "future_coverage_gain",
    }
)


def coverage_gain_contract(config: Mapping[str, Any] | None) -> Dict[str, Any]:
    model = (config or {}).get("model") or {}
    targets = (config or {}).get("targets") or {}
    loss = (config or {}).get("loss") or {}
    target = str(targets.get("opportunity_target", "auto") or "auto")
    transform = str(
        loss.get("opportunity_target_transform", "none") or "none"
    ).strip().lower()
    contract = {
        "target_name": target,
        "prediction_output": "delta_frontier_opportunity_raw",
        "unit": (
            "m^2"
            if target in PHYSICAL_COVERAGE_GAIN_TARGETS
            else "target_native_unit"
        ),
        "direction": "higher_is_better",
        "target_transform": transform,
        "inverse_transform": (
            "sign(x)*abs(x)^2" if transform == "signed_sqrt" else "identity"
        ),
        "physical_target": target in PHYSICAL_COVERAGE_GAIN_TARGETS,
        "input_timing": "decision_time_server_belief",
    }
    if target == CAUSAL_MARGINAL_COVERAGE_GAIN_TARGET:
        contract["causal_estimand"] = (
            "same_snapshot_treatment_minus_candidate_idle_baseline_with_"
            "identical_locked_teammate_actions"
        )
        contract["label_after_state_used_as_input"] = False
    if bool(model.get("opportunity_visibility_input", False)):
        contract.update(
            {
                "analytic_baseline": "belief_astar_path_visible_unknown_upper_m2",
                "analytic_baseline_input": "gain_path_visibility[...,0]",
                "analytic_evidence": "gain_path_visibility[N,M,14]",
                "known_obstacle_occlusion": True,
                "unknown_cells_transparent_upper_bound": True,
                "visibility_baseline_scale": float(
                    model.get("opportunity_visibility_baseline_scale", 1.0)
                ),
                "visibility_baseline_bias": float(
                    model.get("opportunity_visibility_baseline_bias", 0.0)
                ),
                "visibility_calibration_split": "training_scenes_only",
            }
        )
    if bool(model.get("opportunity_visibility_residual_output", False)):
        contract["residual_output"] = "gain_visibility_residual"
        contract["formula"] = (
            "inverse_transform(max(0, scale*transform(visible_upper_m2) + "
            "bias + learned_residual))"
        )
    if bool(model.get("opportunity_patch_input", False)):
        patch_resolution = float(
            model.get("opportunity_patch_resolution_m", 0.5)
        )
        raw_channel = model.get(
            "opportunity_patch_eligible_channel",
            GAIN_PATH_PATCH_ELIGIBLE_CHANNEL,
        )
        eligible_channel = resolve_gain_patch_eligible_channel(
            {
                "channels": list(GAIN_PATH_PATCH_CHANNELS),
                "eligible_channel": raw_channel,
            },
            require_explicit=False,
            source="model opportunity patch contract",
        )
        configured_name = model.get("opportunity_patch_eligible_channel_name")
        if (
            configured_name is not None
            and str(configured_name)
            != GAIN_PATH_PATCH_CHANNELS[eligible_channel]
        ):
            raise ValueError(
                "model opportunity_patch_eligible_channel_name disagrees with "
                "opportunity_patch_eligible_channel"
            )
        eligible_name = GAIN_PATH_PATCH_CHANNELS[eligible_channel]
        contract.update(
            {
                "spatial_evidence": "gain_path_patch[N,M,10,80,80]",
                "spatial_prediction": "per_cell_discovery_probability",
                "eligible_input": eligible_name,
                "eligible_channel": eligible_channel,
                "patch_resolution_m": patch_resolution,
                "formula": (
                    "sum(sigmoid(discovery_logits) * "
                    f"{eligible_name} * patch_cell_area_m2)"
                ),
                "physical_bounds": "0_to_decision_time_unknown_pocket_area_m2",
                "branch_label_used_as_input": False,
            }
        )
    if bool(model.get("opportunity_amplitude_calibration_enabled", False)):
        contract["amplitude_calibration"] = {
            "schema": "coverage_gain_physical_amplitude_calibration.v19",
            "base_prediction": "frozen_patch_integral_m2",
            "features": [
                "eligible_pocket_area_m2",
                "base_discovery_fraction",
                "visible_eligible_fraction",
                "gain_team_context_8d",
            ],
            "formula": (
                "clip(G0*exp(log(2)*tanh(s))+0.10*A*tanh(b),0,A)"
            ),
            "physical_bounds": "0_to_decision_time_unknown_pocket_area_m2",
            "identity_initialized": True,
            "teacher_score_used_as_input": False,
            "branch_after_state_used_as_input": False,
        }
    return contract


def travel_cost_contract(config: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    contract = {
        "target_name": "future_executed_path_length",
        "prediction_output": "future_executed_path_length",
        "unit": "m",
        "direction": "lower_is_better",
        "analytic_baseline": "truncated_belief_astar_distance_m",
        "analytic_baseline_input": TRAVEL_COST_ASTAR_HISTORY_KEY,
        "residual_output": "travel_cost_residual_m",
        "formula": "max(0, analytic_astar_m + learned_residual_m)",
        "input_timing": "decision_time_server_belief",
    }
    if travel_cost_target_mode(config) == TRAVEL_COST_OVERHEAD_MODE:
        contract.update(
            {
                "target_name": "travel_cost_labels.executed_cost_residual_m",
                "target_schema": "travel_cost.executed_overhead_residual.v1",
                "analytic_baseline": "decision_time_belief_astar_distance_m",
                "residual_output": "travel_cost_residual_m",
                "formula": "max(0, decision_time_astar_m + learned_residual_m)",
                "estimand": "executed_cost_m_minus_decision_time_belief_astar_m",
                "label_after_state_used_as_input": False,
                "execution_contract": "candidate_fixed_until_reached",
            }
        )
    return contract


def communication_risk_contract(
    config: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    loss = (config or {}).get("loss") or {}
    scale = float(loss.get("comm_rule_logit_scale", 1.0))
    bias = float(loss.get("comm_rule_logit_bias", 0.0))
    contract = {
        "target_name": "branch_after_state_comm_severity",
        "prediction_output": "comm_risk",
        "unit": "probability",
        "range": [0.0, 1.0],
        "direction": "lower_is_better",
        "analytic_baseline": "decision_time_comm_rule_risk",
        "analytic_rule_output": "comm_risk_rule",
        "calibrated_baseline_output": "comm_risk_base",
        "residual_output": "comm_risk_residual",
        "rule_logit_scale": scale,
        "rule_logit_bias": bias,
        "formula": "sigmoid(scale*logit(rule_risk)+bias+learned_residual)",
        "input_timing": "decision_time_server_belief",
    }
    if communication_risk_target_mode(config) == COMM_RISK_K_STEP_MODE:
        contract.update(
            {
                "target_name": "comm_labels.future_comm_risk_mean_k",
                "target_schema": "communication_risk.k_step_mean_residual.v1",
                "analytic_baseline": "decision_time_comm_rule_risk",
                "estimand": "mean_per_step_link_severity_over_fixed_candidate_branch",
                "aggregation": "arithmetic_mean_of_per_step_severity",
                "label_after_state_used_as_input": False,
                "horizon_required": ">=2",
                "execution_contract": "candidate_fixed_teammates_locked",
            }
        )
    return contract
