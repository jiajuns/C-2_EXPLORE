"""Strict opt-in contracts for next-generation Travel and Communication labels.

The repository historically used ``future_executed_path_length`` and
``future_comm_*_k`` for more than one estimand.  This module gives the new
training arm an unambiguous, versioned payload while leaving the legacy path
untouched.  No collector is changed here: a collector/backfill must explicitly
write one of the schemas below before a new-mode trainer will consume it.

All validators are deliberately fail-closed.  In particular, a field with a
``_k`` suffix is *not* accepted as a k-step label unless its provenance says
how the k-step aggregate was formed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch

from graph_scorer.travel_cost import truncated_belief_astar_cost


TRAVEL_COST_LEGACY_MODE = "legacy_fixed_horizon"
TRAVEL_COST_OVERHEAD_MODE = "executed_cost_residual_v1"
TRAVEL_COST_OVERHEAD_SCHEMA = "travel_cost.executed_overhead_residual.v1"

COMM_RISK_LEGACY_MODE = "legacy_endpoint"
COMM_RISK_K_STEP_MODE = "k_step_mean_residual_v1"
COMM_RISK_K_STEP_SCHEMA = "communication_risk.k_step_mean_residual.v1"


@dataclass(frozen=True)
class TravelCostSupervision:
    """Resolved Travel tensors in the units consumed by the residual head."""

    analytic_cost_m: torch.Tensor
    executed_cost_m: torch.Tensor
    residual_target_m: Optional[torch.Tensor]
    measured_mask: torch.Tensor
    mode: str


@dataclass(frozen=True)
class CommunicationRiskSupervision:
    """Resolved Communication tensors and an explicit measured-cell mask."""

    risk: torch.Tensor
    rule_risk: torch.Tensor
    measured_mask: torch.Tensor
    mode: str


def _mapping(value: Any, *, name: str, source: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Sample {source} {name} must be a mapping")
    return value


def _tensor(
    value: Any,
    *,
    name: str,
    source: str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if value is None:
        raise KeyError(f"Sample {source} missing {name}")
    try:
        result = torch.as_tensor(value, dtype=dtype)
    except Exception as exc:  # pragma: no cover - defensive serialization guard
        raise ValueError(f"Sample {source} {name} is not tensor-like") from exc
    if result.dim() != 2:
        raise ValueError(
            f"Sample {source} {name} must have shape [N,M], got {tuple(result.shape)}"
        )
    return result


def _mask(value: Any, *, name: str, source: str, shape: Tuple[int, int]) -> torch.Tensor:
    result = _tensor(value, name=name, source=source, dtype=torch.bool)
    if tuple(result.shape) != tuple(shape):
        raise ValueError(
            f"Sample {source} {name} shape {tuple(result.shape)} != {shape}"
        )
    return result


def _finite_on_mask(
    value: torch.Tensor,
    mask: torch.Tensor,
    *,
    name: str,
    source: str,
) -> None:
    if bool(mask.any()) and not bool(torch.isfinite(value[mask]).all()):
        raise ValueError(f"Sample {source} {name} must be finite on measured cells")


def _shape_mask(sample: Mapping[str, Any], *, source: str) -> torch.Tensor:
    raw = sample.get("label_mask")
    if raw is None:
        raw = sample.get("valid_mask")
    if raw is None:
        raise KeyError(f"Sample {source} missing valid_mask/label_mask")
    result = torch.as_tensor(raw, dtype=torch.bool)
    if result.dim() != 2:
        raise ValueError(
            f"Sample {source} valid_mask/label_mask must be [N,M], got {tuple(result.shape)}"
        )
    return result


def travel_cost_target_mode(config: Optional[Mapping[str, Any]]) -> str:
    """Return the explicit Travel target mode, preserving legacy by default."""

    targets = (config or {}).get("targets") or {}
    value = targets.get("travel_cost_target", TRAVEL_COST_LEGACY_MODE)
    mode = str(value or TRAVEL_COST_LEGACY_MODE).strip().lower()
    aliases = {
        "legacy": TRAVEL_COST_LEGACY_MODE,
        "legacy_fixed_horizon_path_length": TRAVEL_COST_LEGACY_MODE,
        "overhead_residual": TRAVEL_COST_OVERHEAD_MODE,
        TRAVEL_COST_OVERHEAD_SCHEMA: TRAVEL_COST_OVERHEAD_MODE,
    }
    mode = aliases.get(mode, mode)
    if mode not in {TRAVEL_COST_LEGACY_MODE, TRAVEL_COST_OVERHEAD_MODE}:
        raise ValueError(
            "targets.travel_cost_target must be one of "
            f"{TRAVEL_COST_LEGACY_MODE!r}, {TRAVEL_COST_OVERHEAD_MODE!r}; got {value!r}"
        )
    return mode


def communication_risk_target_mode(config: Optional[Mapping[str, Any]]) -> str:
    """Return the explicit Communication target mode, legacy by default."""

    targets = (config or {}).get("targets") or {}
    value = targets.get("communication_risk_target", COMM_RISK_LEGACY_MODE)
    mode = str(value or COMM_RISK_LEGACY_MODE).strip().lower()
    aliases = {
        "legacy": COMM_RISK_LEGACY_MODE,
        "endpoint": COMM_RISK_LEGACY_MODE,
        "k_step": COMM_RISK_K_STEP_MODE,
        COMM_RISK_K_STEP_SCHEMA: COMM_RISK_K_STEP_MODE,
    }
    mode = aliases.get(mode, mode)
    if mode not in {COMM_RISK_LEGACY_MODE, COMM_RISK_K_STEP_MODE}:
        raise ValueError(
            "targets.communication_risk_target must be one of "
            f"{COMM_RISK_LEGACY_MODE!r}, {COMM_RISK_K_STEP_MODE!r}; got {value!r}"
        )
    return mode


def validate_training_target_modes(config: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """Validate cross-head settings for an explicitly selected new contract.

    This is called by the trainer before a dataset is opened.  It catches the
    common mistake of selecting a new label mode while leaving the old frozen
    analytic head or endpoint loss active.
    """

    config = config or {}
    model = config.get("model") or {}
    loss = config.get("loss") or {}
    offline = config.get("offline_training") or {}
    active = {str(value) for value in (model.get("active_aux_heads", ()) or ())}
    travel_mode = travel_cost_target_mode(config)
    comm_mode = communication_risk_target_mode(config)
    if travel_mode == TRAVEL_COST_OVERHEAD_MODE:
        if "travel_cost_residual" not in active:
            raise ValueError(
                "executed_cost_residual_v1 requires active_aux_heads to include "
                "travel_cost_residual"
            )
        if float(loss.get("path_length", 0.0)) <= 0.0:
            raise ValueError(
                "executed_cost_residual_v1 requires loss.path_length > 0"
            )
        if "path_length" in active:
            raise ValueError(
                "executed_cost_residual_v1 cannot activate the legacy "
                "path_length head alongside travel_cost_residual"
            )
        if offline.get("travel_residual_anchor_mode") == "frozen_zero_residual_astar":
            raise ValueError(
                "executed_cost_residual_v1 cannot use a frozen-zero Travel residual head"
            )
    if comm_mode == COMM_RISK_K_STEP_MODE:
        if "comm_residual" not in active:
            raise ValueError(
                "k_step_mean_residual_v1 requires active_aux_heads to include comm_residual"
            )
        if float(loss.get("comm", 0.0)) <= 0.0:
            raise ValueError("k_step_mean_residual_v1 requires loss.comm > 0")
        if str(loss.get("comm_mode", "regression")).strip().lower() != "logit_residual":
            raise ValueError(
                "k_step_mean_residual_v1 requires loss.comm_mode=logit_residual"
            )
        if not bool(model.get("comm_residual_direct_rule_input", False)):
            raise ValueError(
                "k_step_mean_residual_v1 requires explicit direct rule conditioning"
            )
        if "comm" in active:
            raise ValueError(
                "k_step_mean_residual_v1 cannot activate the legacy comm head "
                "alongside comm_residual"
            )
    return {"travel_cost_target": travel_mode, "communication_risk_target": comm_mode}


def validate_travel_overhead_labels(
    sample: Mapping[str, Any],
    *,
    source: str = "<sample>",
    allow_empty: bool = False,
) -> TravelCostSupervision:
    """Validate and resolve ``travel_cost_labels`` v1.

    The residual is signed (``executed - A*``); a negative value means the
    belief planner was conservative.  Calling it an overhead does not justify
    silently clipping that evidence.
    """

    payload = _mapping(sample.get("travel_cost_labels"), name="travel_cost_labels", source=source)
    schema = payload.get("schema")
    if schema != TRAVEL_COST_OVERHEAD_SCHEMA:
        raise ValueError(
            f"Sample {source} travel_cost_labels.schema={schema!r}; expected {TRAVEL_COST_OVERHEAD_SCHEMA!r}"
        )
    provenance = _mapping(payload.get("provenance"), name="travel_cost_labels.provenance", source=source)
    required = {
        "estimand": "executed_cost_m_minus_decision_time_belief_astar_m",
        "input_timing": "decision_time_server_belief",
        "baseline_source": "belief_astar_distance_m",
        "execution_source": "branch_robot_trajectory_delta_m",
        "branch_target_policy": "candidate_fixed_until_reached",
        "teammate_target_policy": "locked",
    }
    for key, expected in required.items():
        if provenance.get(key) != expected:
            raise ValueError(
                f"Sample {source} travel provenance {key!r} must be {expected!r}"
            )
    for key in ("same_frozen_snapshot", "after_state_used_as_student_input", "target_reached_required"):
        expected = key == "same_frozen_snapshot" or key == "target_reached_required"
        if bool(provenance.get(key)) is not expected:
            raise ValueError(
                f"Sample {source} travel provenance {key!r} must be {expected!r}"
            )
    max_steps = provenance.get("max_execution_steps")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
        raise ValueError(
            f"Sample {source} travel provenance.max_execution_steps must be a positive integer"
        )

    label_mask = _shape_mask(sample, source=source)
    shape = tuple(label_mask.shape)
    baseline = _tensor(
        payload.get("decision_time_astar_cost_m"),
        name="travel_cost_labels.decision_time_astar_cost_m",
        source=source,
    )
    executed = _tensor(
        payload.get("executed_cost_m"),
        name="travel_cost_labels.executed_cost_m",
        source=source,
    )
    residual = _tensor(
        payload.get("executed_cost_residual_m"),
        name="travel_cost_labels.executed_cost_residual_m",
        source=source,
    )
    measured = _mask(
        payload.get("measured_mask"),
        name="travel_cost_labels.measured_mask",
        source=source,
        shape=shape,
    )
    reached = _mask(
        payload.get("target_reached"),
        name="travel_cost_labels.target_reached",
        source=source,
        shape=shape,
    )
    raw_baseline_mask = sample.get("belief_astar_distance_mask")
    if raw_baseline_mask is not None:
        baseline_mask = _mask(
            raw_baseline_mask,
            name="belief_astar_distance_mask",
            source=source,
            shape=shape,
        )
    else:
        baseline_mask = torch.ones(shape, dtype=torch.bool)
    raw_branch_measured = payload.get("branch_measured_mask")
    if raw_branch_measured is not None:
        branch_measured = _mask(
            raw_branch_measured,
            name="travel_cost_labels.branch_measured_mask",
            source=source,
            shape=shape,
        )
    else:
        branch_measured = torch.ones(shape, dtype=torch.bool)
    for name, value in (("decision_time_astar_cost_m", baseline), ("executed_cost_m", executed), ("executed_cost_residual_m", residual)):
        if tuple(value.shape) != shape:
            raise ValueError(f"Sample {source} {name} shape {tuple(value.shape)} != {shape}")
        _finite_on_mask(value, measured, name=name, source=source)
    if bool((measured & ~label_mask).any()):
        raise ValueError(f"Sample {source} travel measured_mask exceeds label_mask")
    if bool((measured & ~baseline_mask).any()):
        raise ValueError(
            f"Sample {source} travel measured cells must have valid belief_astar_distance_mask=true"
        )
    if bool((measured & ~branch_measured).any()):
        raise ValueError(
            f"Sample {source} travel measured cells must have branch_measured_mask=true"
        )
    if not bool(measured.any()):
        measurable = (
            label_mask
            & branch_measured
            & reached
            & baseline_mask
            & torch.isfinite(baseline)
            & (baseline >= 0.0)
            & torch.isfinite(executed)
            & (executed >= 0.0)
        )
        if bool(measurable.any()):
            raise ValueError(
                f"Sample {source} travel overhead contract has measurable target_reached=True cells but no measured cells"
            )
        if not bool(allow_empty):
            raise ValueError(f"Sample {source} travel overhead contract has no measured cells")
    if bool((measured & ~reached).any()):
        raise ValueError(
            f"Sample {source} travel measured cells must have target_reached=true"
        )
    if bool((baseline[measured] < 0.0).any()) or bool((executed[measured] < 0.0).any()):
        raise ValueError(f"Sample {source} travel costs must be non-negative")
    if bool(measured.any()) and not torch.allclose(
        residual[measured], executed[measured] - baseline[measured], atol=1.0e-5, rtol=1.0e-5
    ):
        raise ValueError(
            f"Sample {source} travel residual is not executed_cost_m - decision_time_astar_cost_m"
        )
    raw_baseline = sample.get("belief_astar_distance_m")
    if raw_baseline is not None:
        raw_baseline = torch.as_tensor(raw_baseline, dtype=torch.float32)
        if tuple(raw_baseline.shape) != shape:
            raise ValueError(f"Sample {source} belief_astar_distance_m shape disagrees with travel labels")
        if bool(measured.any()) and not torch.allclose(
            raw_baseline[measured], baseline[measured], atol=1.0e-5, rtol=1.0e-5
        ):
            raise ValueError(
                f"Sample {source} travel baseline disagrees with belief_astar_distance_m"
            )
    raw_executed = sample.get("future_executed_path_length")
    if raw_executed is not None:
        raw_executed = torch.as_tensor(raw_executed, dtype=torch.float32)
        if tuple(raw_executed.shape) != shape:
            raise ValueError(f"Sample {source} future_executed_path_length shape disagrees with travel labels")
        if bool(measured.any()) and not torch.allclose(
            raw_executed[measured], executed[measured], atol=1.0e-5, rtol=1.0e-5
        ):
            raise ValueError(
                f"Sample {source} future_executed_path_length disagrees with travel labels"
            )
    safe_baseline = torch.where(torch.isfinite(baseline), baseline, torch.zeros_like(baseline))
    safe_executed = torch.where(torch.isfinite(executed), executed, torch.zeros_like(executed))
    safe_residual = torch.where(torch.isfinite(residual), residual, torch.zeros_like(residual))
    return TravelCostSupervision(safe_baseline, safe_executed, safe_residual, measured, TRAVEL_COST_OVERHEAD_MODE)


def build_travel_overhead_labels(
    decision_time_astar_cost_m: Any,
    executed_cost_m: Any,
    measured_mask: Any,
    target_reached: Any,
    *,
    provenance: Mapping[str, Any],
    source: str = "<builder>",
    allow_empty: bool = False,
    branch_measured_mask: Any = None,
    belief_astar_distance_mask: Any = None,
    label_mask: Any = None,
) -> Dict[str, Any]:
    """Construct a v1 Travel payload from a fixed-target branch replay.

    This pure helper is intentionally separate from the collector so remote
    post-processing can materialize labels without importing simulator code.
    It validates the resulting payload before returning it.
    """

    baseline = torch.as_tensor(decision_time_astar_cost_m, dtype=torch.float32)
    executed = torch.as_tensor(executed_cost_m, dtype=torch.float32)
    measured = torch.as_tensor(measured_mask, dtype=torch.bool)
    reached = torch.as_tensor(target_reached, dtype=torch.bool)
    if baseline.dim() != 2 or tuple(executed.shape) != tuple(baseline.shape):
        raise ValueError("Travel builder baseline/executed tensors must share [N,M] shape")
    if tuple(measured.shape) != tuple(baseline.shape) or tuple(reached.shape) != tuple(baseline.shape):
        raise ValueError("Travel builder masks must match baseline [N,M] shape")
    payload: Dict[str, Any] = {
        "schema": TRAVEL_COST_OVERHEAD_SCHEMA,
        "decision_time_astar_cost_m": baseline,
        "executed_cost_m": executed,
        "executed_cost_residual_m": executed - baseline,
        "measured_mask": measured,
        "target_reached": reached,
        "provenance": dict(provenance),
    }
    if branch_measured_mask is not None:
        branch_measured = torch.as_tensor(branch_measured_mask, dtype=torch.bool)
        if tuple(branch_measured.shape) != tuple(baseline.shape):
            raise ValueError("Travel builder branch_measured_mask must match baseline [N,M] shape")
        payload["branch_measured_mask"] = branch_measured
    validation_label_mask = measured
    if label_mask is not None:
        validation_label_mask = torch.as_tensor(label_mask, dtype=torch.bool)
        if tuple(validation_label_mask.shape) != tuple(baseline.shape):
            raise ValueError("Travel builder label_mask must match baseline [N,M] shape")
    sample: Dict[str, Any] = {
        "valid_mask": validation_label_mask,
        "belief_astar_distance_m": baseline,
        "future_executed_path_length": executed,
        "travel_cost_labels": payload,
    }
    if belief_astar_distance_mask is not None:
        baseline_mask = torch.as_tensor(belief_astar_distance_mask, dtype=torch.bool)
        if tuple(baseline_mask.shape) != tuple(baseline.shape):
            raise ValueError("Travel builder belief_astar_distance_mask must match baseline [N,M] shape")
        sample["belief_astar_distance_mask"] = baseline_mask
    validate_travel_overhead_labels(sample, source=source, allow_empty=allow_empty)
    return payload


def resolve_travel_cost_supervision(
    sample: Mapping[str, Any], *, mode: str = TRAVEL_COST_LEGACY_MODE, source: str = "<sample>"
) -> TravelCostSupervision:
    mode = str(mode or TRAVEL_COST_LEGACY_MODE)
    if mode == TRAVEL_COST_OVERHEAD_MODE:
        return validate_travel_overhead_labels(sample, source=source, allow_empty=True)
    if mode != TRAVEL_COST_LEGACY_MODE:
        raise ValueError(f"unsupported Travel target mode {mode!r}")
    analytic, measured = truncated_belief_astar_cost(dict(sample))
    executed = _tensor(sample.get("future_executed_path_length"), name="future_executed_path_length", source=source)
    if tuple(executed.shape) != tuple(analytic.shape):
        raise ValueError(f"Sample {source} future_executed_path_length shape disagrees with A* baseline")
    safe_executed = torch.where(torch.isfinite(executed), executed, torch.zeros_like(executed))
    residual = safe_executed - analytic
    return TravelCostSupervision(analytic, safe_executed, residual, measured, TRAVEL_COST_LEGACY_MODE)


def validate_communication_k_step_labels(
    sample: Mapping[str, Any],
    *,
    source: str = "<sample>",
    allow_empty: bool = False,
) -> CommunicationRiskSupervision:
    """Validate explicit k-step Communication aggregation and resolve targets."""

    labels = _mapping(sample.get("comm_labels"), name="comm_labels", source=source)
    if labels.get("schema") != COMM_RISK_K_STEP_SCHEMA:
        raise ValueError(
            f"Sample {source} comm_labels.schema={labels.get('schema')!r}; expected {COMM_RISK_K_STEP_SCHEMA!r}"
        )
    provenance = _mapping(labels.get("provenance"), name="comm_labels.provenance", source=source)
    required = {
        "estimand": "mean_per_step_link_severity_over_fixed_candidate_branch",
        "aggregation": "arithmetic_mean_of_per_step_severity",
        "risk_formula": "max(normalized_latency,normalized_packet_loss,blackout_ratio)",
        "input_timing": "decision_time_server_belief",
        "branch_target_policy": "candidate_fixed",
        "teammate_target_policy": "locked",
    }
    for key, expected in required.items():
        if provenance.get(key) != expected:
            raise ValueError(
                f"Sample {source} communication provenance {key!r} must be {expected!r}"
            )
    try:
        base_latency_ms = float(provenance["base_latency_ms"])
        max_latency_ms = float(provenance["max_latency_ms"])
        max_packet_loss = float(provenance["max_packet_loss_rate"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Sample {source} communication provenance must declare QoS normalization constants"
        ) from exc
    if not (
        math.isfinite(base_latency_ms)
        and math.isfinite(max_latency_ms)
        and math.isfinite(max_packet_loss)
        and max_latency_ms > base_latency_ms
        and max_packet_loss > 0.0
    ):
        raise ValueError(
            f"Sample {source} communication QoS normalization constants are invalid"
        )
    for key, expected in (
        ("same_frozen_snapshot", True),
        ("after_state_used_as_student_input", False),
        ("endpoint_only", False),
    ):
        if bool(provenance.get(key)) is not expected:
            raise ValueError(
                f"Sample {source} communication provenance {key!r} must be {expected!r}"
            )
    horizon = provenance.get("horizon_steps")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 2:
        raise ValueError(
            f"Sample {source} communication provenance.horizon_steps must be an integer >= 2"
        )
    label_mask = _shape_mask(sample, source=source)
    shape = tuple(label_mask.shape)
    risk = _tensor(labels.get("comm_risk"), name="comm_labels.comm_risk", source=source)
    rule = _tensor(labels.get("comm_rule_risk"), name="comm_labels.comm_rule_risk", source=source)
    measured = _mask(labels.get("comm_risk_mask"), name="comm_labels.comm_risk_mask", source=source, shape=shape)
    if tuple(risk.shape) != shape or tuple(rule.shape) != shape:
        raise ValueError(f"Sample {source} communication risk/rule shapes must equal {shape}")
    if bool((measured & ~label_mask).any()):
        raise ValueError(
            f"Sample {source} communication measured_mask exceeds label_mask"
        )
    aggregate_keys = (
        "future_comm_risk_mean_k",
        "future_comm_risk_max_k",
        "future_comm_latency_mean_ms_k",
        "future_comm_packet_loss_rate_mean_k",
        "future_comm_blackout_ratio_k",
        "future_comm_status_fresh_ratio_k",
    )
    aggregate = {}
    for key in aggregate_keys:
        value = _tensor(labels.get(key), name=f"comm_labels.{key}", source=source)
        if tuple(value.shape) != shape:
            raise ValueError(f"Sample {source} comm_labels.{key} shape {tuple(value.shape)} != {shape}")
        _finite_on_mask(value, measured, name=f"comm_labels.{key}", source=source)
        aggregate[key] = value
    # Keep the per-step severity trace so the declared mean/max estimand is
    # auditable.  Aggregate scalars alone cannot distinguish mean(max(...))
    # from max(mean(...)) and would allow a silent formula drift.
    step_risk_raw = labels.get("future_comm_risk_by_step_k")
    if step_risk_raw is None:
        raise KeyError(
            f"Sample {source} missing comm_labels.future_comm_risk_by_step_k"
        )
    step_risk = torch.as_tensor(step_risk_raw, dtype=torch.float32)
    if step_risk.dim() != 3 or tuple(step_risk.shape[:2]) != shape:
        raise ValueError(
            f"Sample {source} comm_labels.future_comm_risk_by_step_k must be [N,M,K], "
            f"got {tuple(step_risk.shape)}"
        )
    if int(step_risk.shape[-1]) != int(horizon):
        raise ValueError(
            f"Sample {source} comm severity trace K={step_risk.shape[-1]} "
            f"!= provenance.horizon_steps={horizon}"
        )
    _finite_on_mask(
        step_risk,
        measured.unsqueeze(-1).expand_as(step_risk),
        name="comm_labels.future_comm_risk_by_step_k",
        source=source,
    )
    if bool(measured.any()) and bool(
        ((step_risk[measured] < 0.0) | (step_risk[measured] > 1.0)).any()
    ):
        raise ValueError(
            f"Sample {source} comm_labels.future_comm_risk_by_step_k must lie in [0,1]"
        )
    primitive_steps = {}
    for key in (
        "future_comm_latency_ms_by_step_k",
        "future_comm_packet_loss_rate_by_step_k",
        "future_comm_blackout_ratio_by_step_k",
        "future_comm_status_fresh_by_step_k",
    ):
        raw_value = labels.get(key)
        if raw_value is None:
            raise KeyError(f"Sample {source} missing comm_labels.{key}")
        value = torch.as_tensor(raw_value, dtype=torch.float32)
        if value.dim() != 3 or tuple(value.shape) != tuple(step_risk.shape):
            raise ValueError(
                f"Sample {source} comm_labels.{key} must match [N,M,K] trace shape"
            )
        _finite_on_mask(
            value,
            measured.unsqueeze(-1).expand_as(value),
            name=f"comm_labels.{key}",
            source=source,
        )
        primitive_steps[key] = value
    for key in (
        "future_comm_packet_loss_rate_by_step_k",
        "future_comm_blackout_ratio_by_step_k",
        "future_comm_status_fresh_by_step_k",
    ):
        value = primitive_steps[key]
        if bool(measured.any()) and bool(
            ((value[measured] < 0.0) | (value[measured] > 1.0)).any()
        ):
            raise ValueError(f"Sample {source} comm_labels.{key} must lie in [0,1]")
    latency_steps = primitive_steps["future_comm_latency_ms_by_step_k"]
    if bool(measured.any()) and bool((latency_steps[measured] < 0.0).any()):
        raise ValueError(
            f"Sample {source} comm_labels.future_comm_latency_ms_by_step_k must be non-negative"
        )
    latency_trace = primitive_steps["future_comm_latency_ms_by_step_k"]
    if bool(measured.any()) and bool((latency_trace[measured] < 0.0).any()):
        raise ValueError(
            f"Sample {source} comm_labels.future_comm_latency_ms_by_step_k "
            "must be non-negative"
        )
    latency_norm = (
        (primitive_steps["future_comm_latency_ms_by_step_k"] - base_latency_ms)
        / (max_latency_ms - base_latency_ms)
    ).clamp(0.0, 1.0)
    loss_norm = (
        primitive_steps["future_comm_packet_loss_rate_by_step_k"]
        / max_packet_loss
    ).clamp(0.0, 1.0)
    recomputed_step_risk = torch.maximum(
        torch.maximum(latency_norm, loss_norm),
        primitive_steps["future_comm_blackout_ratio_by_step_k"],
    )
    if bool(measured.any()) and not torch.allclose(
        step_risk[measured],
        recomputed_step_risk[measured],
        atol=1.0e-5,
        rtol=1.0e-5,
    ):
        raise ValueError(
            f"Sample {source} per-step communication risk violates declared QoS formula"
        )
    if bool(measured.any()) and not torch.allclose(
        aggregate["future_comm_status_fresh_ratio_k"][measured],
        primitive_steps["future_comm_status_fresh_by_step_k"].mean(dim=-1)[measured],
        atol=1.0e-5,
        rtol=1.0e-5,
    ):
        raise ValueError(
            f"Sample {source} future_comm_status_fresh_ratio_k disagrees with freshness trace"
        )
    primitive_means = {
        "future_comm_latency_mean_ms_k": primitive_steps[
            "future_comm_latency_ms_by_step_k"
        ].mean(dim=-1),
        "future_comm_packet_loss_rate_mean_k": primitive_steps[
            "future_comm_packet_loss_rate_by_step_k"
        ].mean(dim=-1),
        "future_comm_blackout_ratio_k": primitive_steps[
            "future_comm_blackout_ratio_by_step_k"
        ].mean(dim=-1),
    }
    for aggregate_key, expected_value in primitive_means.items():
        if bool(measured.any()) and not torch.allclose(
            aggregate[aggregate_key][measured],
            expected_value[measured],
            atol=1.0e-5,
            rtol=1.0e-5,
        ):
            raise ValueError(
                f"Sample {source} {aggregate_key} disagrees with per-step trace"
            )
    trace_mean = step_risk.mean(dim=-1)
    trace_max = step_risk.max(dim=-1).values
    if bool(measured.any()) and not torch.allclose(
        aggregate["future_comm_risk_mean_k"][measured],
        trace_mean[measured],
        atol=1.0e-5,
        rtol=1.0e-5,
    ):
        raise ValueError(
            f"Sample {source} future_comm_risk_mean_k disagrees with per-step trace"
        )
    if bool(measured.any()) and not torch.allclose(
        aggregate["future_comm_risk_max_k"][measured],
        trace_max[measured],
        atol=1.0e-5,
        rtol=1.0e-5,
    ):
        raise ValueError(
            f"Sample {source} future_comm_risk_max_k disagrees with per-step trace"
        )
    for name, value in (("comm_risk", risk), ("comm_rule_risk", rule)):
        _finite_on_mask(value, measured, name=f"comm_labels.{name}", source=source)
        if bool(measured.any()) and bool(((value[measured] < 0.0) | (value[measured] > 1.0)).any()):
            raise ValueError(f"Sample {source} comm_labels.{name} must lie in [0,1]")
    for key in (
        "future_comm_risk_mean_k",
        "future_comm_risk_max_k",
        "future_comm_packet_loss_rate_mean_k",
        "future_comm_blackout_ratio_k",
        "future_comm_status_fresh_ratio_k",
    ):
        value = aggregate[key]
        if bool(measured.any()) and bool(((value[measured] < 0.0) | (value[measured] > 1.0)).any()):
            raise ValueError(f"Sample {source} comm_labels.{key} must lie in [0,1]")
    if bool(measured.any()) and bool((aggregate["future_comm_risk_max_k"][measured] + 1.0e-6 < aggregate["future_comm_risk_mean_k"][measured]).any()):
        raise ValueError(f"Sample {source} communication max-k risk must be >= mean-k risk")
    if bool(measured.any()) and not torch.allclose(
        risk[measured], aggregate["future_comm_risk_mean_k"][measured], atol=1.0e-5, rtol=1.0e-5
    ):
        raise ValueError(
            f"Sample {source} comm_labels.comm_risk must equal future_comm_risk_mean_k"
        )
    if not bool((measured & label_mask).any()) and not bool(allow_empty):
        raise ValueError(f"Sample {source} communication k-step contract has no measured cells")
    safe_risk = torch.where(torch.isfinite(risk), risk, torch.zeros_like(risk))
    safe_rule = torch.where(torch.isfinite(rule), rule, torch.zeros_like(rule))
    return CommunicationRiskSupervision(safe_risk, safe_rule, measured, COMM_RISK_K_STEP_MODE)


def build_communication_k_step_labels(
    latency_by_step_ms: Any,
    packet_loss_by_step: Any,
    blackout_by_step: Any,
    status_fresh_by_step: Any,
    rule_risk: Any,
    measured_mask: Any,
    *,
    provenance: Mapping[str, Any],
    source: str = "<builder>",
    allow_empty: bool = False,
) -> Dict[str, Any]:
    """Construct and validate a k-step Communication payload.

    Inputs are ``[N,M,K]`` per-step traces.  ``provenance`` must include the
    fixed-candidate policy, horizon and QoS normalization constants required by
    :func:`validate_communication_k_step_labels`.
    """

    latency = torch.as_tensor(latency_by_step_ms, dtype=torch.float32)
    packet = torch.as_tensor(packet_loss_by_step, dtype=torch.float32)
    blackout = torch.as_tensor(blackout_by_step, dtype=torch.float32)
    fresh = torch.as_tensor(status_fresh_by_step, dtype=torch.float32)
    if latency.dim() != 3:
        raise ValueError("Communication builder traces must have shape [N,M,K]")
    for name, value in (
        ("packet_loss_by_step", packet),
        ("blackout_by_step", blackout),
        ("status_fresh_by_step", fresh),
    ):
        if tuple(value.shape) != tuple(latency.shape):
            raise ValueError(f"Communication builder {name} shape must match latency trace")
    rule = torch.as_tensor(rule_risk, dtype=torch.float32)
    measured = torch.as_tensor(measured_mask, dtype=torch.bool)
    if tuple(rule.shape) != tuple(latency.shape[:2]) or tuple(measured.shape) != tuple(latency.shape[:2]):
        raise ValueError("Communication builder rule/mask must match [N,M] trace panel")
    try:
        base_latency_ms = float(provenance["base_latency_ms"])
        max_latency_ms = float(provenance["max_latency_ms"])
        max_packet_loss = float(provenance["max_packet_loss_rate"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Communication builder provenance lacks QoS normalization constants") from exc
    if not (
        math.isfinite(base_latency_ms)
        and math.isfinite(max_latency_ms)
        and math.isfinite(max_packet_loss)
        and max_latency_ms > base_latency_ms
        and max_packet_loss > 0.0
    ):
        raise ValueError("Communication builder QoS normalization constants are invalid")
    latency_norm = ((latency - base_latency_ms) / (max_latency_ms - base_latency_ms)).clamp(0.0, 1.0)
    loss_norm = (packet / max_packet_loss).clamp(0.0, 1.0)
    step_risk = torch.maximum(torch.maximum(latency_norm, loss_norm), blackout.clamp(0.0, 1.0))
    payload = {
        "schema": COMM_RISK_K_STEP_SCHEMA,
        "comm_risk": step_risk.mean(dim=-1),
        "comm_rule_risk": rule,
        "comm_risk_mask": measured,
        "future_comm_risk_mean_k": step_risk.mean(dim=-1),
        "future_comm_risk_max_k": step_risk.max(dim=-1).values,
        "future_comm_latency_mean_ms_k": latency.mean(dim=-1),
        "future_comm_packet_loss_rate_mean_k": packet.mean(dim=-1),
        "future_comm_blackout_ratio_k": blackout.mean(dim=-1),
        "future_comm_status_fresh_ratio_k": fresh.mean(dim=-1),
        "future_comm_risk_by_step_k": step_risk,
        "future_comm_latency_ms_by_step_k": latency,
        "future_comm_packet_loss_rate_by_step_k": packet,
        "future_comm_blackout_ratio_by_step_k": blackout,
        "future_comm_status_fresh_by_step_k": fresh,
        "provenance": dict(provenance),
    }
    validate_communication_k_step_labels(
        {"valid_mask": measured, "comm_labels": payload},
        source=source,
        allow_empty=allow_empty,
    )
    return payload


def resolve_communication_risk_supervision(
    sample: Mapping[str, Any], *, mode: str = COMM_RISK_LEGACY_MODE, source: str = "<sample>"
) -> CommunicationRiskSupervision:
    mode = str(mode or COMM_RISK_LEGACY_MODE)
    if mode == COMM_RISK_K_STEP_MODE:
        return validate_communication_k_step_labels(sample, source=source)
    if mode != COMM_RISK_LEGACY_MODE:
        raise ValueError(f"unsupported Communication target mode {mode!r}")
    labels = _mapping(sample.get("comm_labels"), name="comm_labels", source=source)
    risk = _tensor(labels.get("comm_risk"), name="comm_labels.comm_risk", source=source)
    rule = _tensor(labels.get("comm_rule_risk"), name="comm_labels.comm_rule_risk", source=source)
    if tuple(risk.shape) != tuple(rule.shape):
        raise ValueError(f"Sample {source} legacy communication risk/rule shapes disagree")
    measured = torch.ones_like(risk, dtype=torch.bool)
    return CommunicationRiskSupervision(risk, rule, measured, COMM_RISK_LEGACY_MODE)


def validate_declared_consequence_target_contracts(
    sample: Mapping[str, Any], *, source: str = "<sample>"
) -> None:
    """Validate any new payload marker present in a serialized sample.

    This hook is intentionally marker-driven so old datasets remain byte and
    behavior compatible.  A malformed opt-in payload fails before training.
    """

    travel = sample.get("travel_cost_labels")
    if (
        isinstance(travel, Mapping)
        and travel.get("schema") == TRAVEL_COST_OVERHEAD_SCHEMA
    ):
        # Legitimate boundary state (e.g. near-complete coverage where no candidate reaches its
        # target within max_execution_steps) yields target_reached.any()==False and measured.any()==False;
        # validate_travel_overhead_labels still fails closed if target_reached.any()==True yet measured is empty.
        validate_travel_overhead_labels(sample, source=source, allow_empty=True)
    labels = sample.get("comm_labels")
    if isinstance(labels, Mapping) and labels.get("schema") == COMM_RISK_K_STEP_SCHEMA:
        validate_communication_k_step_labels(sample, source=source)


__all__ = [
    "TRAVEL_COST_LEGACY_MODE",
    "TRAVEL_COST_OVERHEAD_MODE",
    "TRAVEL_COST_OVERHEAD_SCHEMA",
    "COMM_RISK_LEGACY_MODE",
    "COMM_RISK_K_STEP_MODE",
    "COMM_RISK_K_STEP_SCHEMA",
    "TravelCostSupervision",
    "CommunicationRiskSupervision",
    "travel_cost_target_mode",
    "communication_risk_target_mode",
    "validate_training_target_modes",
    "validate_travel_overhead_labels",
    "build_travel_overhead_labels",
    "resolve_travel_cost_supervision",
    "validate_communication_k_step_labels",
    "build_communication_k_step_labels",
    "resolve_communication_risk_supervision",
    "validate_declared_consequence_target_contracts",
]
