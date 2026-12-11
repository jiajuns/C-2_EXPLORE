"""Unified label/estimand/provenance contract for the four consequence heads.

The historical teacher files grew several partially-overlapping fields (for
example ``future_comm_*_k`` and ``future_executed_path_length``).  A model can
therefore appear to train all four heads while one or more targets are
actually ``None`` or placeholder zero tensors.  This module is an opt-in,
marker-driven contract for the next repair run.  Legacy files remain valid
when the contract is disabled or absent.

The contract intentionally describes *labels*, not model predictions.  A
descriptor records the target field, its estimand, execution horizon,
continuation policy, physical unit, measured-cell mask, frozen-snapshot
identity, and label source.  Full-four-head training fails closed when any
required descriptor or measured label is absent.  Visual-only data may declare
only the heads it really contains; it is never converted into fake zero
supervision for the omitted physical heads.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import torch


FOUR_HEAD_REPAIR_SCHEMA = "four_head_repair.v1"
FOUR_HEAD_REPAIR_KEY = "four_head_repair_contract"
FOUR_HEAD_REPAIR_LEGACY_KEY = "four_head_repair"

MODE_FULL = "full_four_head"
MODE_VISUAL_ONLY = "visual_only"
MODE_SUBSET = "head_subset"
SUPPORTED_MODES = frozenset({MODE_FULL, MODE_VISUAL_ONLY, MODE_SUBSET})

CANONICAL_HEADS = ("coverage", "travel", "communication", "switching")
FULL_HEADS = frozenset(CANONICAL_HEADS)

# A repair contract names physical outcomes (the canonical names above), while
# ``CollaborativeScorer.active_aux_heads`` names the concrete implementation
# modules.  Keep this mapping explicit instead of relying on the broad alias
# table below: accepting ``comm``/``path_length`` in a repair run would make a
# legacy endpoint/fixed-horizon head look like the repaired residual head.
REPAIR_MODEL_HEADS = {
    "coverage": "opportunity",
    "travel": "travel_cost_residual",
    "communication": "comm_residual",
    "switching": "physical_switch",
}
VISUAL_ONLY_HEADS = frozenset({"coverage"})
REPAIR_LEGACY_MODEL_HEADS = {
    "travel": frozenset({"path_length"}),
    "communication": frozenset({"comm"}),
    "switching": frozenset({"switch", "switch_advantage"}),
}

# Model/config names used by different generations of the scorer.
HEAD_ALIASES = {
    "coverage": "coverage",
    "gain": "coverage",
    "opportunity": "coverage",
    "coverage_gain": "coverage",
    "travel": "travel",
    "travel_cost": "travel",
    "travel_cost_residual": "travel",
    "path_length": "travel",
    "communication": "communication",
    "communication_risk": "communication",
    "comm": "communication",
    "comm_residual": "communication",
    "switching": "switching",
    "switch": "switching",
    "switch_advantage": "switching",
    "physical_switch": "switching",
}

_BAD_LABEL_SOURCES = frozenset(
    {
        "",
        "none",
        "null",
        "missing",
        "unknown",
        "placeholder",
        "zero",
        "zeros",
        "fake_zero",
        "synthetic_zero",
        "unavailable",
    }
)


class FourHeadRepairContractError(ValueError):
    """Raised when an opt-in four-head label contract is not reproducible."""


def canonical_head_name(value: Any) -> str:
    """Return the canonical four-head name, rejecting unknown aliases."""

    key = str(value or "").strip().lower()
    resolved = HEAD_ALIASES.get(key)
    if resolved is None:
        raise FourHeadRepairContractError(
            f"unsupported four-head repair head {value!r}; "
            f"expected one of {sorted(HEAD_ALIASES)}"
        )
    return resolved


def _canonical_head_list(values: Iterable[Any], *, field: str) -> tuple[str, ...]:
    result = []
    for value in values:
        head = canonical_head_name(value)
        if head not in result:
            result.append(head)
    if not result:
        raise FourHeadRepairContractError(f"{field} must contain at least one head")
    return tuple(result)


def resolve_four_head_repair_config(
    config: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Normalize the trainer-side opt-in configuration.

    Accepted locations are ``offline_training.four_head_repair`` (preferred)
    and top-level ``four_head_repair``.  A missing block is an explicit legacy
    opt-out.  This helper does not inspect any sample and is safe to call while
    constructing a trainer.
    """

    root = config or {}
    offline = root.get("offline_training") or {}
    raw = offline.get("four_head_repair")
    if raw is None:
        raw = offline.get(FOUR_HEAD_REPAIR_KEY)
    if raw is None:
        raw = root.get("four_head_repair")
    if raw is None:
        raw = root.get(FOUR_HEAD_REPAIR_KEY)
    if raw is None or raw is False:
        return {
            "enabled": False,
            "mode": None,
            "required_heads": (),
            "schema": FOUR_HEAD_REPAIR_SCHEMA,
        }
    if raw is True:
        raw = {"enabled": True, "mode": MODE_FULL}
    if not isinstance(raw, Mapping):
        raise FourHeadRepairContractError(
            "four_head_repair configuration must be a mapping or boolean"
        )
    enabled = bool(raw.get("enabled", True))
    if not enabled:
        return {
            "enabled": False,
            "mode": None,
            "required_heads": (),
            "schema": FOUR_HEAD_REPAIR_SCHEMA,
        }
    mode = str(raw.get("mode", MODE_FULL) or MODE_FULL).strip().lower()
    aliases = {
        "full": MODE_FULL,
        "all": MODE_FULL,
        "visual": MODE_VISUAL_ONLY,
        "visual-only": MODE_VISUAL_ONLY,
        "subset": MODE_SUBSET,
    }
    mode = aliases.get(mode, mode)
    if mode not in SUPPORTED_MODES:
        raise FourHeadRepairContractError(
            f"four_head_repair.mode must be one of {sorted(SUPPORTED_MODES)}, got {mode!r}"
        )
    if mode == MODE_FULL:
        required = CANONICAL_HEADS
    else:
        configured = raw.get("required_heads", raw.get("heads", ()))
        if configured is None:
            configured = ()
        if isinstance(configured, str):
            configured = (configured,)
        if mode == MODE_VISUAL_ONLY and not configured:
            # A visual-only repair stage is specifically the Coverage arm.  An
            # empty requirement would allow a marker with no supervised head to
            # pass the trainer-side audit and would make the stage's claim
            # ambiguous.
            required = tuple(sorted(VISUAL_ONLY_HEADS))
        else:
            required = _canonical_head_list(configured, field="required_heads") if configured else ()
        if mode == MODE_VISUAL_ONLY and not set(required).issubset(VISUAL_ONLY_HEADS):
            raise FourHeadRepairContractError(
                "four_head_repair visual_only may declare only the Coverage head"
            )
        if mode == MODE_SUBSET and not required:
            raise FourHeadRepairContractError(
                "four_head_repair head_subset requires at least one head"
            )
    schema = str(raw.get("schema", FOUR_HEAD_REPAIR_SCHEMA))
    if schema != FOUR_HEAD_REPAIR_SCHEMA:
        raise FourHeadRepairContractError(
            f"unsupported four_head_repair schema {schema!r}"
        )
    # ``allow_legacy_samples`` was an attractive escape hatch but is unsafe:
    # there is no way to infer a missing estimand from the historical fields
    # without silently mixing labels.  Reject it rather than returning a flag
    # that downstream callers might forget to consume.
    if bool(raw.get("allow_legacy_samples", False)):
        raise FourHeadRepairContractError(
            "four_head_repair.allow_legacy_samples is unsupported; "
            "collect samples with an explicit four_head_repair.v1 marker"
        )
    return {
        "enabled": True,
        "mode": mode,
        "required_heads": tuple(required),
        "schema": schema,
    }


def _get_path(value: Any, path: str, *, source: str) -> Any:
    """Resolve a dotted mapping path without treating missing as zero."""

    current = value
    for part in str(path).split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            raise FourHeadRepairContractError(
                f"Sample {source} contract field {path!r} is missing"
            )
    return current


def _optional_path(value: Any, path: str) -> Any:
    current = value
    for part in str(path).split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _require_text(value: Any, *, field: str, source: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FourHeadRepairContractError(
            f"Sample {source} contract {field} must be a non-empty string"
        )
    return value.strip()


def _validate_horizon(
    descriptor: Mapping[str, Any],
    sample: Mapping[str, Any],
    *,
    source: str,
) -> Dict[str, Any]:
    raw = descriptor.get("horizon")
    if isinstance(raw, int) and not isinstance(raw, bool):
        raw = {"steps": raw}
    if not isinstance(raw, Mapping):
        raise FourHeadRepairContractError(
            f"Sample {source} head descriptor horizon must be a mapping"
        )
    raw = dict(raw)
    steps = raw.get("steps", raw.get("repeat_count", raw.get("label_execute_repeat")))
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise FourHeadRepairContractError(
            f"Sample {source} head descriptor horizon.steps must be a positive integer"
        )
    kind = _require_text(
        raw.get("kind", raw.get("estimand_kind", "fixed_action")),
        field="horizon.kind",
        source=source,
    ).lower()
    continuation = descriptor.get("continuation", raw.get("continuation"))
    continuation = _require_text(
        continuation,
        field="continuation",
        source=source,
    ).lower()
    if continuation in {"unknown", "unspecified", "none_declared"}:
        raise FourHeadRepairContractError(
            f"Sample {source} continuation policy must be explicit"
        )
    # Bind the new descriptor to the collector's existing authoritative horizon
    # whenever that field is present.  A mismatch means two estimands were
    # silently mixed in one sample.
    existing = sample.get("execution_horizon_provenance")
    if isinstance(existing, Mapping) and existing.get("repeat_count") is not None:
        try:
            existing_steps = int(existing["repeat_count"])
        except (TypeError, ValueError) as exc:
            raise FourHeadRepairContractError(
                f"Sample {source} execution_horizon_provenance.repeat_count is invalid"
            ) from exc
        if existing_steps != steps:
            raise FourHeadRepairContractError(
                f"Sample {source} {descriptor.get('target')!r} horizon.steps={steps} "
                f"disagrees with execution_horizon_provenance.repeat_count={existing_steps}"
            )
    meta = sample.get("meta")
    if isinstance(meta, Mapping) and meta.get("label_execute_repeat") is not None:
        try:
            meta_steps = int(meta["label_execute_repeat"])
        except (TypeError, ValueError) as exc:
            raise FourHeadRepairContractError(
                f"Sample {source} meta.label_execute_repeat is invalid"
            ) from exc
        if meta_steps != steps:
            raise FourHeadRepairContractError(
                f"Sample {source} contract horizon.steps={steps} disagrees with "
                f"meta.label_execute_repeat={meta_steps}"
            )
    return {
        "steps": int(steps),
        "kind": kind,
        "continuation": continuation,
    }


def _validate_snapshot(
    descriptor: Mapping[str, Any],
    contract: Mapping[str, Any],
    sample: Mapping[str, Any],
    *,
    source: str,
) -> Dict[str, Any]:
    raw = descriptor.get("snapshot")
    if raw is None:
        raise FourHeadRepairContractError(
            f"Sample {source} head descriptor must record its frozen snapshot"
        )
    if isinstance(raw, str):
        raw = {"id": raw}
    if not isinstance(raw, Mapping):
        raise FourHeadRepairContractError(
            f"Sample {source} head descriptor snapshot must contain an id"
        )
    snapshot_id = _require_text(raw.get("id", raw.get("snapshot_id")), field="snapshot.id", source=source)
    for candidate in (
        sample.get("snapshot_id"),
        _optional_path(sample.get("meta"), "snapshot_id"),
    ):
        if candidate is not None and str(candidate) != snapshot_id:
            raise FourHeadRepairContractError(
                f"Sample {source} contract snapshot.id={snapshot_id!r} disagrees with "
                f"serialized snapshot_id={candidate!r}"
            )
    return {**dict(raw), "id": snapshot_id}


def _validate_target_and_mask(
    descriptor: Mapping[str, Any],
    sample: Mapping[str, Any],
    *,
    source: str,
) -> Dict[str, Any]:
    target_path = _require_text(descriptor.get("target"), field="target", source=source)
    mask_path = _require_text(descriptor.get("mask"), field="mask", source=source)
    if target_path in {
        "teacher_scores",
        "teacher_assignment",
        "teacher_logits",
    } or target_path.startswith("teacher_matrix_"):
        raise FourHeadRepairContractError(
            f"Sample {source} four-head target {target_path!r} is a teacher/deployment "
            "score, not a branch outcome label"
        )
    target = _get_path(sample, target_path, source=source)
    mask = _get_path(sample, mask_path, source=source)
    if target is None:
        raise FourHeadRepairContractError(
            f"Sample {source} target {target_path!r} is None; omitted labels must not be zero-filled"
        )
    if mask is None:
        raise FourHeadRepairContractError(
            f"Sample {source} mask {mask_path!r} is None"
        )
    try:
        target_tensor = torch.as_tensor(target)
        mask_tensor = torch.as_tensor(mask, dtype=torch.bool)
    except Exception as exc:
        raise FourHeadRepairContractError(
            f"Sample {source} target/mask for {target_path!r} are not tensor-like"
        ) from exc
    # Scalar consequence heads use an [N,M] mask.  Switching is a
    # component-wise physical outcome and therefore legitimately carries an
    # [N,M,C] mask (for example, local gain can be unavailable while travel,
    # communication and progress are measured).  Do not collapse that mask to
    # ``any(C)``: doing so would silently train an unmeasured component.
    if mask_tensor.dim() not in {2, 3}:
        raise FourHeadRepairContractError(
            f"Sample {source} mask {mask_path!r} must have shape [N,M] or [N,M,C], got {tuple(mask_tensor.shape)}"
        )
    if target_tensor.dim() not in {2, 3}:
        raise FourHeadRepairContractError(
            f"Sample {source} target {target_path!r} must have shape [N,M] or [N,M,C], got {tuple(target_tensor.shape)}"
        )
    if mask_tensor.dim() == 2:
        shape_matches = tuple(target_tensor.shape[:2]) == tuple(mask_tensor.shape)
    else:
        shape_matches = tuple(target_tensor.shape) == tuple(mask_tensor.shape)
    if not shape_matches:
        raise FourHeadRepairContractError(
            f"Sample {source} target {target_path!r} shape {tuple(target_tensor.shape)} "
            f"is incompatible with mask shape {tuple(mask_tensor.shape)}"
        )
    target_measurement_mask = (
        mask_tensor
        if mask_tensor.dim() == target_tensor.dim()
        else mask_tensor.unsqueeze(-1).expand_as(target_tensor)
    )
    if target_tensor.is_floating_point() and bool(target_measurement_mask.any()):
        if not bool(torch.isfinite(target_tensor[target_measurement_mask]).all()):
            raise FourHeadRepairContractError(
                f"Sample {source} target {target_path!r} is non-finite on measured cells"
            )
    if not bool(mask_tensor.any()):
        raise FourHeadRepairContractError(
            f"Sample {source} target {target_path!r} has no measured cells; "
            "None/zero placeholders cannot count as supervision"
        )
    valid = _optional_path(sample, "label_mask")
    if valid is None:
        valid = _optional_path(sample, "valid_mask")
    if valid is not None:
        valid_tensor = torch.as_tensor(valid, dtype=torch.bool)
        if tuple(valid_tensor.shape) == tuple(mask_tensor.shape):
            valid_expanded = valid_tensor
        elif (
            mask_tensor.dim() == 3
            and valid_tensor.dim() == 2
            and tuple(valid_tensor.shape) == tuple(mask_tensor.shape[:2])
        ):
            valid_expanded = valid_tensor.unsqueeze(-1)
        else:
            valid_expanded = None
        if valid_expanded is not None and bool(
            (mask_tensor & ~valid_expanded).any()
        ):
            raise FourHeadRepairContractError(
                f"Sample {source} mask {mask_path!r} exceeds valid_mask/label_mask"
            )
    return {
        "target": target_path,
        "mask": mask_path,
        "shape": tuple(int(v) for v in mask_tensor.shape),
        "measured_cells": int(mask_tensor.sum().item()),
    }


def _validate_descriptor(
    name: str,
    descriptor: Any,
    contract: Mapping[str, Any],
    sample: Mapping[str, Any],
    *,
    source: str,
) -> Dict[str, Any]:
    if not isinstance(descriptor, Mapping):
        raise FourHeadRepairContractError(
            f"Sample {source} head {name!r} descriptor must be a mapping"
        )
    descriptor = dict(descriptor)
    target_info = _validate_target_and_mask(descriptor, sample, source=source)
    # If the dedicated Travel/Communication v1 sidecars are present, reuse
    # their stronger estimand checks instead of accepting only a shape-valid
    # tensor under a misleading generic descriptor.
    # Visual/team-choice samples commonly carry an explicit
    # ``travel_cost_labels=None`` marker to document that this branch was not
    # evaluated.  Do not run the strict Travel validator for an omitted
    # container (or for an unrelated legacy payload) while validating a
    # Coverage-only contract.  When a versioned overhead sidecar is present,
    # however, validate it even if the current descriptor is another head so
    # a malformed sidecar cannot be silently mixed into a repair dataset.
    travel_labels = sample.get("travel_cost_labels")
    if (
        isinstance(travel_labels, Mapping)
        and travel_labels.get("schema")
        == "travel_cost.executed_overhead_residual.v1"
    ):
        from graph_scorer.consequence_target_contracts import (
            validate_travel_overhead_labels,
        )

        validate_travel_overhead_labels(sample, source=source)
    comm_labels = sample.get("comm_labels")
    if isinstance(comm_labels, Mapping) and comm_labels.get("schema") == (
        "communication_risk.k_step_mean_residual.v1"
    ):
        from graph_scorer.consequence_target_contracts import (
            validate_communication_k_step_labels,
        )

        validate_communication_k_step_labels(sample, source=source)
    # The physical repair heads are not generic regression slots.  A caller
    # must provide the versioned sidecar and bind the descriptor to its exact
    # target/mask/estimand; otherwise a legacy endpoint/path/switch-regret
    # tensor could be relabeled as a repaired head merely by adding a marker.
    if name == "travel":
        travel_labels = sample.get("travel_cost_labels")
        if not (
            isinstance(travel_labels, Mapping)
            and travel_labels.get("schema")
            == "travel_cost.executed_overhead_residual.v1"
        ):
            raise FourHeadRepairContractError(
                f"Sample {source} Travel repair requires the versioned "
                "executed-overhead sidecar"
            )
        expected = {
            "target": "travel_cost_labels.executed_cost_residual_m",
            "mask": "travel_cost_labels.measured_mask",
            "estimand": "executed_cost_m_minus_decision_time_belief_astar_m",
            "unit": "m",
        }
        for field, value in expected.items():
            if descriptor.get(field) != value:
                raise FourHeadRepairContractError(
                    f"Sample {source} Travel descriptor {field} must be {value!r}"
                )
    elif name == "communication":
        comm_labels = sample.get("comm_labels")
        if not (
            isinstance(comm_labels, Mapping)
            and comm_labels.get("schema")
            == "communication_risk.k_step_mean_residual.v1"
        ):
            raise FourHeadRepairContractError(
                f"Sample {source} Communication repair requires the versioned "
                "k-step sidecar"
            )
        expected = {
            "target": "comm_labels.comm_risk",
            "mask": "comm_labels.comm_risk_mask",
            "estimand": "mean_per_step_link_severity_over_fixed_candidate_branch",
            "unit": "probability",
        }
        for field, value in expected.items():
            if descriptor.get(field) != value:
                raise FourHeadRepairContractError(
                    f"Sample {source} Communication descriptor {field} must be {value!r}"
                )
    elif name == "switching":
        from graph_scorer.physical_switch import (
            has_track_a_keep_switch_schema,
            validate_track_a_keep_switch_schema,
        )

        if not has_track_a_keep_switch_schema(sample) or "public_keep_identity" not in sample:
            raise FourHeadRepairContractError(
                f"Sample {source} Switching repair requires Track-A paired "
                "physical outcomes and public_keep_identity"
            )
        validate_track_a_keep_switch_schema(sample, source=source)
        expected = {
            "target": "keep_switch_delta_outcomes",
            "mask": "keep_switch_delta_measured_mask",
            "estimand": "same_snapshot_candidate_minus_keep_physical_outcomes",
            "unit": "physical_component_vector",
        }
        for field, value in expected.items():
            if descriptor.get(field) != value:
                raise FourHeadRepairContractError(
                    f"Sample {source} Switching descriptor {field} must be {value!r}"
                )
    unit = _require_text(descriptor.get("unit"), field=f"{name}.unit", source=source)
    estimand = _require_text(
        descriptor.get("estimand"), field=f"{name}.estimand", source=source
    )
    label_source = _require_text(
        descriptor.get("label_source"), field=f"{name}.label_source", source=source
    )
    if label_source.lower() in _BAD_LABEL_SOURCES:
        raise FourHeadRepairContractError(
            f"Sample {source} head {name!r} has a placeholder label_source={label_source!r}"
        )
    if descriptor.get("after_state_used_as_input", False) is True:
        raise FourHeadRepairContractError(
            f"Sample {source} head {name!r} illegally uses branch after-state as student input"
        )
    horizon = _validate_horizon(descriptor, sample, source=source)
    snapshot = _validate_snapshot(descriptor, contract, sample, source=source)
    input_timing = _require_text(
        descriptor.get("input_timing", "decision_time_server_belief"),
        field=f"{name}.input_timing",
        source=source,
    )
    result = {
        **target_info,
        "unit": unit,
        "estimand": estimand,
        "label_source": label_source,
        "horizon": horizon,
        "continuation": horizon["continuation"],
        "snapshot": snapshot,
        "input_timing": input_timing,
    }
    return result


def _contract_from_sample(sample: Mapping[str, Any]) -> Any:
    value = sample.get(FOUR_HEAD_REPAIR_KEY)
    if value is None:
        value = sample.get(FOUR_HEAD_REPAIR_LEGACY_KEY)
    return value


def validate_four_head_repair_contract(
    sample: Mapping[str, Any],
    *,
    required_mode: Optional[str] = None,
    required_heads: Optional[Sequence[str]] = None,
    expected_target_bindings: Optional[Mapping[str, Mapping[str, Any]]] = None,
    source: str = "<sample>",
) -> Dict[str, Any]:
    """Validate a serialized sample's unified four-head contract.

    ``required_mode``/``required_heads`` are trainer-side requirements.  When
    both are ``None`` and no marker is present, the function returns a disabled
    report for legacy compatibility.  Once a mode is required, absence of the
    marker is always an error; legacy samples must be collected into a new
    explicit contract rather than opted through with a compatibility flag.
    """

    raw = _contract_from_sample(sample)
    if raw is None:
        if required_mode is None and not required_heads:
            return {
                "enabled": False,
                "schema": FOUR_HEAD_REPAIR_SCHEMA,
                "mode": None,
                "heads": (),
            }
        raise FourHeadRepairContractError(
            f"Sample {source} is missing {FOUR_HEAD_REPAIR_KEY}; "
            "a four-head repair training mode cannot infer labels"
        )
    if not isinstance(raw, Mapping):
        raise FourHeadRepairContractError(
            f"Sample {source} {FOUR_HEAD_REPAIR_KEY} must be a mapping"
        )
    contract = dict(raw)
    schema = contract.get("schema")
    if schema != FOUR_HEAD_REPAIR_SCHEMA:
        raise FourHeadRepairContractError(
            f"Sample {source} four-head contract schema={schema!r}; expected {FOUR_HEAD_REPAIR_SCHEMA!r}"
        )
    mode = str(contract.get("mode", "") or "").strip().lower()
    if mode not in SUPPORTED_MODES:
        raise FourHeadRepairContractError(
            f"Sample {source} four-head contract mode={mode!r} is unsupported"
        )
    if required_mode is not None:
        normalized_mode = {
            "full": MODE_FULL,
            "all": MODE_FULL,
            "visual": MODE_VISUAL_ONLY,
            "visual-only": MODE_VISUAL_ONLY,
            "subset": MODE_SUBSET,
        }.get(str(required_mode).strip().lower(), str(required_mode).strip().lower())
        if normalized_mode != mode:
            raise FourHeadRepairContractError(
                f"Sample {source} contract mode={mode!r} disagrees with required mode={normalized_mode!r}"
            )
    if required_heads is None:
        if mode == MODE_FULL:
            required = FULL_HEADS
        elif mode == MODE_VISUAL_ONLY:
            required = VISUAL_ONLY_HEADS
        else:
            required = frozenset()
    else:
        if isinstance(required_heads, str):
            required_heads = (required_heads,)
        required = frozenset(canonical_head_name(value) for value in required_heads)
    if mode == MODE_VISUAL_ONLY:
        if not required:
            required = VISUAL_ONLY_HEADS
        unsupported_required = required - VISUAL_ONLY_HEADS
        if unsupported_required:
            raise FourHeadRepairContractError(
                f"Sample {source} visual_only cannot require physical heads "
                f"{sorted(unsupported_required)}"
            )
    if mode == MODE_SUBSET and not required:
        raise FourHeadRepairContractError(
            f"Sample {source} head_subset must require at least one head"
        )
    if mode == MODE_FULL:
        required = FULL_HEADS if not required else required
        missing_from_required = FULL_HEADS - required
        if missing_from_required:
            raise FourHeadRepairContractError(
                f"Sample {source} full_four_head contract cannot narrow required heads: "
                f"missing {sorted(missing_from_required)}"
            )
    raw_heads = contract.get("heads")
    if not isinstance(raw_heads, Mapping):
        raise FourHeadRepairContractError(
            f"Sample {source} four-head contract heads must be a mapping"
        )
    normalized_heads: Dict[str, Any] = {}
    for key, descriptor in raw_heads.items():
        head = canonical_head_name(key)
        if head in normalized_heads:
            raise FourHeadRepairContractError(
                f"Sample {source} four-head contract declares duplicate alias for {head!r}"
            )
        normalized_heads[head] = descriptor
    if mode == MODE_VISUAL_ONLY:
        unsupported_declared = set(normalized_heads) - VISUAL_ONLY_HEADS
        if unsupported_declared:
            raise FourHeadRepairContractError(
                f"Sample {source} visual_only may declare only Coverage; "
                f"found {sorted(unsupported_declared)}"
            )
    if mode == MODE_SUBSET:
        # A subset marker is an exact declaration, not a request to train one
        # head while silently carrying other estimands in the same sample.
        # Requiring the complement also makes downstream provenance/audit
        # reports unambiguous about which physical heads were intentionally
        # omitted.
        declared_set = set(normalized_heads)
        if declared_set != set(required):
            raise FourHeadRepairContractError(
                f"Sample {source} head_subset declarations {sorted(declared_set)} "
                f"must exactly match required heads {sorted(required)}"
            )
        declared_omitted = contract.get("omitted_heads")
        if declared_omitted is None:
            raise FourHeadRepairContractError(
                f"Sample {source} head_subset contract must declare omitted_heads"
            )
        if isinstance(declared_omitted, str):
            declared_omitted = (declared_omitted,)
        omitted = frozenset(canonical_head_name(value) for value in declared_omitted)
        expected_omitted = FULL_HEADS - declared_set
        if omitted != expected_omitted:
            raise FourHeadRepairContractError(
                f"Sample {source} head_subset omitted_heads={sorted(omitted)} "
                f"does not match undeclared heads={sorted(expected_omitted)}"
            )
    missing = sorted(required - set(normalized_heads))
    if missing:
        raise FourHeadRepairContractError(
            f"Sample {source} four-head contract is missing required heads {missing}"
        )
    if mode == MODE_FULL:
        extra = sorted(set(normalized_heads) - FULL_HEADS)
        if extra:
            raise FourHeadRepairContractError(
                f"Sample {source} full_four_head contract has unsupported heads {extra}"
            )
    validated: Dict[str, Any] = {}
    for head, descriptor in normalized_heads.items():
        # Validate every declared descriptor, not only currently active heads;
        # stale fields must not silently become a second estimand.
        validated[head] = _validate_descriptor(
            head, descriptor, contract, sample, source=source
        )
    # A descriptor is sample provenance, while the trainer configuration is
    # the experiment-level estimand.  In strict mode these two declarations
    # must agree exactly; otherwise a perfectly valid marker could silently
    # train a different Coverage target (for example ``future_coverage_gain``
    # instead of ``target_local_unknown_to_known_gain``).  Keep this optional
    # for legacy callers and require it from the strict Trainer.
    if expected_target_bindings:
        for raw_head, expected in expected_target_bindings.items():
            head = canonical_head_name(raw_head)
            if head not in validated:
                continue
            if not isinstance(expected, Mapping):
                raise FourHeadRepairContractError(
                    f"Sample {source} expected target binding for {head!r} must be a mapping"
                )
            for field in ("target", "mask"):
                configured = expected.get(field)
                if configured is None:
                    continue
                actual = validated[head].get(field)
                if str(actual) != str(configured):
                    raise FourHeadRepairContractError(
                        f"Sample {source} {head} descriptor {field}={actual!r} "
                        f"disagrees with configured four-head binding {configured!r}"
                    )
    snapshot_ids = {
        str(item["snapshot"]["id"])
        for item in validated.values()
        if isinstance(item.get("snapshot"), Mapping)
    }
    if len(snapshot_ids) > 1:
        raise FourHeadRepairContractError(
            f"Sample {source} four-head descriptors refer to multiple snapshots "
            f"{sorted(snapshot_ids)}"
        )
    top_snapshot = contract.get("snapshot")
    if top_snapshot is not None:
        if isinstance(top_snapshot, str):
            top_snapshot_id = top_snapshot
        elif isinstance(top_snapshot, Mapping):
            top_snapshot_id = top_snapshot.get("id", top_snapshot.get("snapshot_id"))
        else:
            top_snapshot_id = None
        if top_snapshot_id is None:
            raise FourHeadRepairContractError(
                f"Sample {source} four-head contract snapshot must contain an id"
            )
        if snapshot_ids and str(top_snapshot_id) != next(iter(snapshot_ids)):
            raise FourHeadRepairContractError(
                f"Sample {source} top-level snapshot disagrees with head descriptors"
            )
    if mode == MODE_VISUAL_ONLY:
        # A visual-only sample can contain visual/coverage labels but must not
        # claim that an omitted physical head was supervised.  Presence of a
        # ``None`` container is explicitly acceptable and remains untouched.
        omitted = FULL_HEADS - set(normalized_heads)
        declared_omitted = contract.get("omitted_heads")
        if declared_omitted is None:
            raise FourHeadRepairContractError(
                f"Sample {source} visual_only contract must declare omitted_heads"
            )
        if isinstance(declared_omitted, str):
            declared_omitted = (declared_omitted,)
        declared = frozenset(canonical_head_name(value) for value in declared_omitted)
        if declared != omitted:
            raise FourHeadRepairContractError(
                f"Sample {source} visual-only omitted_heads={sorted(declared)} "
                f"does not match undeclared heads={sorted(omitted)}"
            )
    return {
        "enabled": True,
        "schema": FOUR_HEAD_REPAIR_SCHEMA,
        "mode": mode,
        "heads": tuple(head for head in CANONICAL_HEADS if head in validated),
        "required_heads": tuple(head for head in CANONICAL_HEADS if head in required),
        "validated_heads": validated,
    }


def build_four_head_repair_contract(
    sample: Mapping[str, Any],
    *,
    mode: str,
    snapshot_id: str,
    label_horizon_steps: int,
    continuation: str,
    descriptors: Optional[Mapping[str, Mapping[str, Any]]] = None,
    heads: Optional[Sequence[str]] = None,
    label_source: str = "branch_real_merged_map",
) -> Dict[str, Any]:
    """Build a contract payload for a collector/backfill.

    The function is deliberately conservative: callers must choose the target
    and mask explicitly for every declared head.  It only fills the repetitive
    provenance fields and then validates the resulting payload against the
    sample, so a collector cannot accidentally advertise a ``None`` label.
    """

    mode = str(mode or "").strip().lower()
    if mode not in SUPPORTED_MODES:
        raise FourHeadRepairContractError(f"unsupported four-head mode {mode!r}")
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        raise FourHeadRepairContractError("snapshot_id must be a non-empty string")
    if isinstance(label_horizon_steps, bool) or int(label_horizon_steps) < 1:
        raise FourHeadRepairContractError("label_horizon_steps must be positive")
    if not isinstance(descriptors, Mapping):
        descriptors = {}
    if heads is None:
        selected = CANONICAL_HEADS if mode == MODE_FULL else tuple(descriptors)
    else:
        selected = _canonical_head_list(heads, field="heads")
    if mode == MODE_FULL and set(selected) != FULL_HEADS:
        raise FourHeadRepairContractError("full_four_head builder requires all four heads")
    payload_heads: Dict[str, Dict[str, Any]] = {}
    for raw_head in selected:
        head = canonical_head_name(raw_head)
        raw = descriptors.get(head)
        if raw is None:
            # Also accept a legacy alias in the descriptor mapping.
            for alias, canonical in HEAD_ALIASES.items():
                if canonical == head and alias in descriptors:
                    raw = descriptors[alias]
                    break
        if not isinstance(raw, Mapping):
            raise FourHeadRepairContractError(
                f"builder requires an explicit descriptor for head {head!r}"
            )
        descriptor = dict(raw)
        descriptor.setdefault("horizon", {"steps": int(label_horizon_steps), "kind": "fixed_action"})
        descriptor.setdefault("continuation", continuation)
        descriptor.setdefault("snapshot", {"id": str(snapshot_id)})
        descriptor.setdefault("label_source", label_source)
        descriptor.setdefault("input_timing", "decision_time_server_belief")
        payload_heads[head] = descriptor
    payload: Dict[str, Any] = {
        "schema": FOUR_HEAD_REPAIR_SCHEMA,
        "mode": mode,
        "snapshot": {"id": str(snapshot_id)},
        "heads": payload_heads,
    }
    if mode in {MODE_VISUAL_ONLY, MODE_SUBSET}:
        payload["omitted_heads"] = [head for head in CANONICAL_HEADS if head not in payload_heads]
    # Validate immediately; callers can attach the returned mapping unchanged.
    validate_four_head_repair_contract(
        {**dict(sample), FOUR_HEAD_REPAIR_KEY: payload},
        required_mode=mode,
        required_heads=selected if mode != MODE_VISUAL_ONLY else (),
        source="<collector>" if not sample.get("source") else str(sample.get("source")),
    )
    return payload


# Short aliases keep call sites readable and provide a stable migration hook
# for scripts that used the provisional name during the repair audit.
validate_four_head_repair = validate_four_head_repair_contract
build_four_head_contract = build_four_head_repair_contract


__all__ = [
    "FOUR_HEAD_REPAIR_SCHEMA",
    "FOUR_HEAD_REPAIR_KEY",
    "FOUR_HEAD_REPAIR_LEGACY_KEY",
    "MODE_FULL",
    "MODE_VISUAL_ONLY",
    "MODE_SUBSET",
    "CANONICAL_HEADS",
    "FULL_HEADS",
    "REPAIR_MODEL_HEADS",
    "VISUAL_ONLY_HEADS",
    "REPAIR_LEGACY_MODEL_HEADS",
    "FourHeadRepairContractError",
    "canonical_head_name",
    "resolve_four_head_repair_config",
    "validate_four_head_repair_contract",
    "build_four_head_repair_contract",
    "validate_four_head_repair",
    "build_four_head_contract",
]
