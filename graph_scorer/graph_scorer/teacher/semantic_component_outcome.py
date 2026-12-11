"""Validation for label-only opened semantic-component consequences."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Optional

import torch

from graph_scorer.teacher.semantic_opened_trace import (
    TRACE_FIELD_PREFIX,
    validate_privileged_semantic_opened_trace,
)


OUTCOME_SCHEMA = "privileged_semantic_opened_component_outcomes.v2"
MEMBERSHIP_SCHEMA = "semantic_component_membership.csr.v1"
COMPONENT_NAMES = (
    "transition_opened_components",
    "room_opened_components",
)


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(
        character in "0123456789abcdef" for character in text
    )


def validate_privileged_semantic_component_outcome(
    sample: Mapping[str, Any],
    *,
    source: str,
    semantic_component_membership: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    required = {
        "privileged_semantic_component_joint_outcome_schema",
        "privileged_semantic_component_joint_component_names",
        "privileged_semantic_component_joint_outcomes_by_seed",
        "privileged_semantic_component_joint_outcome_provenance",
        "privileged_semantic_component_joint_outcome_sha256",
        "privileged_semantic_component_membership_provenance",
        "privileged_semantic_component_membership_sha256",
        "privileged_semantic_component_student_input_allowed",
        "privileged_semantic_grid_provenance",
        "privileged_semantic_grid_sha256",
        "joint_action_columns",
        "joint_action_hash",
        "snapshot_id",
        "rank_replay_repeat_count",
        "selection_seed_panel",
        "selection_seed_panel_sha256",
        "transition_pocket_cells_sha256",
        f"{TRACE_FIELD_PREFIX}_schema",
        f"{TRACE_FIELD_PREFIX}_opened_cell_offsets",
        f"{TRACE_FIELD_PREFIX}_opened_cell_xy",
        f"{TRACE_FIELD_PREFIX}_component_offsets",
        f"{TRACE_FIELD_PREFIX}_component_ids",
        f"{TRACE_FIELD_PREFIX}_component_class",
        f"{TRACE_FIELD_PREFIX}_provenance",
        f"{TRACE_FIELD_PREFIX}_sha256",
        f"{TRACE_FIELD_PREFIX}_student_input_allowed",
        f"{TRACE_FIELD_PREFIX}_stored_in_history",
        f"{TRACE_FIELD_PREFIX}_public_score_allowed",
    }
    present = required.intersection(sample)
    if not present:
        return {"present": False}
    missing = sorted(required - set(sample))
    if missing:
        raise KeyError(f"{source}: component outcome is incomplete: {missing}")
    if sample["privileged_semantic_component_joint_outcome_schema"] != (
        OUTCOME_SCHEMA
    ):
        raise ValueError(f"{source}: component outcome schema drifted")
    if [
        str(value)
        for value in sample[
            "privileged_semantic_component_joint_component_names"
        ]
    ] != list(COMPONENT_NAMES):
        raise ValueError(f"{source}: component outcome names drifted")
    if sample["privileged_semantic_component_student_input_allowed"] is not False:
        raise ValueError(f"{source}: component GT was allowed as student input")

    membership_provenance = sample[
        "privileged_semantic_component_membership_provenance"
    ]
    if not isinstance(membership_provenance, Mapping):
        raise ValueError(f"{source}: component membership provenance is missing")
    if (
        membership_provenance.get("schema") != MEMBERSHIP_SCHEMA
        or membership_provenance.get("semantic_input_used_for_label") is not False
        or membership_provenance.get("privileged_gt_label") is not True
        or membership_provenance.get("student_input_allowed") is not False
    ):
        raise ValueError(f"{source}: component membership isolation drifted")
    membership_sha256 = _canonical_sha256(dict(membership_provenance))
    if sample["privileged_semantic_component_membership_sha256"] != (
        membership_sha256
    ):
        raise ValueError(f"{source}: component membership hash is not reproducible")
    grid_provenance = sample["privileged_semantic_grid_provenance"]
    if not isinstance(grid_provenance, Mapping):
        raise ValueError(f"{source}: privileged semantic grid provenance is missing")
    if (
        grid_provenance.get("semantic_component_membership_schema")
        != MEMBERSHIP_SCHEMA
        or grid_provenance.get("semantic_component_membership_sha256")
        != membership_sha256
        or grid_provenance.get(
            "semantic_component_membership_bound_to_grid"
        )
        is not True
    ):
        raise ValueError(f"{source}: grid/component membership binding drifted")
    if sample["privileged_semantic_grid_sha256"] != _canonical_sha256(
        dict(grid_provenance)
    ):
        raise ValueError(f"{source}: privileged semantic grid hash is not reproducible")

    actions = torch.as_tensor(sample["joint_action_columns"], dtype=torch.long)
    replay_count = int(sample["rank_replay_repeat_count"])
    raw_outcomes = sample[
        "privileged_semantic_component_joint_outcomes_by_seed"
    ]
    if not isinstance(raw_outcomes, torch.Tensor):
        raise TypeError(f"{source}: component outcomes must be a tensor")
    outcomes = raw_outcomes.detach().cpu()
    expected_shape = (int(actions.shape[0]), replay_count, len(COMPONENT_NAMES))
    if outcomes.dtype != torch.float64 or tuple(outcomes.shape) != expected_shape:
        raise ValueError(
            f"{source}: component outcomes must be float64 [A,R,2]"
        )
    if not bool(torch.isfinite(outcomes).all()) or bool((outcomes < 0.0).any()):
        raise ValueError(f"{source}: component outcomes must be finite/non-negative")
    if not torch.equal(outcomes, outcomes.round()):
        raise ValueError(f"{source}: component outcomes must be integer counts")

    provenance = sample[
        "privileged_semantic_component_joint_outcome_provenance"
    ]
    if not isinstance(provenance, Mapping):
        raise ValueError(f"{source}: component outcome provenance is missing")
    expected_provenance = {
        "schema": OUTCOME_SCHEMA,
        "axes": ["joint_action", "selection_replay", "component"],
        "component_names": list(COMPONENT_NAMES),
        "joint_action_hash": sample["joint_action_hash"],
        "selection_seed_panel_sha256": sample["selection_seed_panel_sha256"],
        "privileged_semantic_grid_sha256": sample[
            "privileged_semantic_grid_sha256"
        ],
        "semantic_component_membership_sha256": membership_sha256,
        "opened_trace_sha256": sample[
            f"{TRACE_FIELD_PREFIX}_sha256"
        ],
        "opened_cell_support": (
            "unique_union_of_active_decision_pockets_unknown_before_"
            "and_known_at_branch_deadline"
        ),
        "component_reduction": (
            "unique_component_ids_touching_opened_world_cells"
        ),
        "overlapping_pockets_count_once_per_joint_action_replay": True,
        "component_area_used_as_weight": False,
        "semantic_input_used_for_label": False,
        "privileged_gt_label": True,
        "student_input_allowed": False,
        "derived_from_existing_selection_rollouts": True,
        "additional_rollout_count": 0,
        "canonical_teacher_mutated": False,
    }
    if dict(provenance) != expected_provenance:
        raise ValueError(f"{source}: component outcome provenance drifted")
    expected_hash = _canonical_sha256(
        {"provenance": expected_provenance, "outcomes": outcomes.tolist()}
    )
    if sample["privileged_semantic_component_joint_outcome_sha256"] != expected_hash:
        raise ValueError(f"{source}: component outcome hash is not reproducible")
    trace = validate_privileged_semantic_opened_trace(
        sample,
        source=f"{source}.opened_trace",
        semantic_component_membership=semantic_component_membership,
    )
    if not trace["present"]:
        raise ValueError(f"{source}: component outcome lacks opened-cell trace")
    for name in (
        "privileged_semantic_grid_sha256",
        "joint_action_hash",
        "selection_seed_panel_sha256",
        "privileged_semantic_component_joint_outcome_sha256",
        f"{TRACE_FIELD_PREFIX}_sha256",
    ):
        if not _is_sha256(sample[name]):
            raise ValueError(f"{source}: {name} is not SHA-256")
    return {
        "present": True,
        "outcomes": outcomes,
        "membership_sha256": membership_sha256,
        "outcome_sha256": expected_hash,
        "provenance": dict(provenance),
        "trace_sha256": trace["trace_sha256"],
        "trace_membership_verified": trace["membership_verified"],
    }


__all__ = [
    "COMPONENT_NAMES",
    "MEMBERSHIP_SCHEMA",
    "OUTCOME_SCHEMA",
    "validate_privileged_semantic_component_outcome",
]
