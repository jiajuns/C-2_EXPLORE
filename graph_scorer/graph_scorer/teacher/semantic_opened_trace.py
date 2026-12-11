"""Auditable label-only trace for opened semantic components.

The rollout collector already knows the native map cells that changed from
unknown to known inside every active decision pocket.  Component outcomes are
not independently auditable if those cells and their component identities are
discarded.  This module stores a compact action-major CSR trace and validates
that the published component counts can be recomputed from it.

The trace is privileged teacher output.  It is never a student feature and it
must not be used by the canonical Path-AUC score.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Optional, Sequence

import torch


TRACE_SCHEMA = "privileged_semantic_opened_component_trace.v1"
TRACE_FIELD_PREFIX = "privileged_semantic_opened_trace"
COMPONENT_OUTCOME_NAMES = (
    "transition_opened_components",
    "room_opened_components",
)
TRANSITION_CLASSES = (
    "door_opening",
    "window_glass_mirror",
    "stairs_railing",
)
ROOM_CLASSES = (
    "seating",
    "table_counter",
    "storage_shelf",
    "bed_bedding",
    "kitchen_appliance",
    "bathroom_fixture",
    "soft_furnishing",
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


def _strictly_sorted_unique_xy(value: torch.Tensor) -> bool:
    if int(value.shape[0]) <= 1:
        return True
    left = value[:-1]
    right = value[1:]
    return bool(
        (
            (right[:, 0] > left[:, 0])
            | ((right[:, 0] == left[:, 0]) & (right[:, 1] > left[:, 1]))
        ).all()
    )


def _trace_hash_payload(
    *,
    provenance: Mapping[str, Any],
    opened_cell_offsets: torch.Tensor,
    opened_cell_xy: torch.Tensor,
    component_offsets: torch.Tensor,
    component_ids: torch.Tensor,
    component_class: torch.Tensor,
) -> Dict[str, Any]:
    return {
        "provenance": dict(provenance),
        "opened_cell_offsets": opened_cell_offsets.tolist(),
        "opened_cell_xy": opened_cell_xy.tolist(),
        "component_offsets": component_offsets.tolist(),
        "component_ids": component_ids.tolist(),
        "component_class": component_class.tolist(),
    }


def build_privileged_semantic_opened_trace(
    records: Sequence[Sequence[Mapping[str, Any]]],
    *,
    action_count: int,
    replay_count: int,
    joint_action_hash: str,
    snapshot_id: str,
    selection_seed_panel: Sequence[int],
    selection_seed_panel_sha256: str,
    transition_pocket_cells_sha256: str,
    privileged_semantic_grid_sha256: str,
    membership_sha256: str,
    membership_component_count: int,
    ontology_names: Sequence[str],
    map_shape: Sequence[int],
    expected_outcomes: torch.Tensor,
) -> Dict[str, Any]:
    """Materialize one deterministic CSR trace from action/replay records."""

    action_count = int(action_count)
    replay_count = int(replay_count)
    if action_count <= 0 or replay_count <= 0:
        raise ValueError("semantic opened trace axes must be positive")
    if len(records) != action_count or any(
        len(row) != replay_count for row in records
    ):
        raise ValueError("semantic opened trace record axes drifted")
    names = [str(value) for value in ontology_names]
    seeds = [int(value) for value in selection_seed_panel]
    if len(seeds) != replay_count or len(seeds) != len(set(seeds)):
        raise ValueError("semantic opened trace selection seed panel drifted")
    if _canonical_sha256(seeds) != str(selection_seed_panel_sha256):
        raise ValueError("semantic opened trace selection seed hash drifted")
    if len(names) != len(set(names)) or not names:
        raise ValueError("semantic opened trace ontology names are invalid")
    if len(map_shape) != 2 or any(int(value) <= 0 for value in map_shape):
        raise ValueError("semantic opened trace map shape is invalid")
    if int(membership_component_count) < 0:
        raise ValueError("semantic opened trace component count is negative")

    cell_offsets = [0]
    component_offsets = [0]
    cell_parts = []
    component_id_parts = []
    component_class_parts = []
    for row in records:
        for record in row:
            cells = torch.as_tensor(
                record.get("opened_cell_xy"), dtype=torch.int64
            ).detach().cpu()
            component_ids = torch.as_tensor(
                record.get("component_ids"), dtype=torch.int32
            ).detach().cpu()
            component_class = torch.as_tensor(
                record.get("component_class"), dtype=torch.uint8
            ).detach().cpu()
            if cells.dim() != 2 or int(cells.shape[1]) != 2:
                raise ValueError("opened trace cells must have shape [K,2]")
            if component_ids.dim() != 1 or component_class.dim() != 1:
                raise ValueError("opened trace component vectors must be 1-D")
            if int(component_ids.numel()) != int(component_class.numel()):
                raise ValueError("opened trace component ID/class lengths differ")
            cell_parts.append(cells.clone())
            component_id_parts.append(component_ids.clone())
            component_class_parts.append(component_class.clone())
            cell_offsets.append(cell_offsets[-1] + int(cells.shape[0]))
            component_offsets.append(
                component_offsets[-1] + int(component_ids.numel())
            )
    opened_cell_xy = (
        torch.cat(cell_parts, dim=0)
        if cell_parts
        else torch.empty((0, 2), dtype=torch.int64)
    )
    component_ids = (
        torch.cat(component_id_parts, dim=0)
        if component_id_parts
        else torch.empty((0,), dtype=torch.int32)
    )
    component_class = (
        torch.cat(component_class_parts, dim=0)
        if component_class_parts
        else torch.empty((0,), dtype=torch.uint8)
    )
    opened_cell_offsets = torch.tensor(cell_offsets, dtype=torch.int64)
    opened_component_offsets = torch.tensor(
        component_offsets, dtype=torch.int64
    )
    provenance = {
        "schema": TRACE_SCHEMA,
        "axes": ["joint_action", "selection_replay"],
        "entry_order": "joint_action_major_selection_replay_minor",
        "action_count": action_count,
        "selection_replay_count": replay_count,
        "joint_action_hash": str(joint_action_hash),
        "snapshot_id": str(snapshot_id),
        "selection_seed_panel": seeds,
        "selection_seed_panel_sha256": str(selection_seed_panel_sha256),
        "transition_pocket_cells_sha256": str(
            transition_pocket_cells_sha256
        ),
        "privileged_semantic_grid_sha256": str(
            privileged_semantic_grid_sha256
        ),
        "semantic_component_membership_sha256": str(membership_sha256),
        "membership_component_count": int(membership_component_count),
        "ontology_names": names,
        "map_shape": [int(value) for value in map_shape],
        "opened_cell_coordinates": "native_grid_xy_int64_unique_lexicographic",
        "component_identity": (
            "unique_sorted_ids_touching_opened_cells_with_membership_class"
        ),
        "component_outcome_names": list(COMPONENT_OUTCOME_NAMES),
        "semantic_input_used_for_label": False,
        "privileged_gt_label": True,
        "student_input_allowed": False,
        "stored_in_history": False,
        "public_score_allowed": False,
        "canonical_teacher_mutated": False,
    }
    trace_sha256 = _canonical_sha256(
        _trace_hash_payload(
            provenance=provenance,
            opened_cell_offsets=opened_cell_offsets,
            opened_cell_xy=opened_cell_xy,
            component_offsets=opened_component_offsets,
            component_ids=component_ids,
            component_class=component_class,
        )
    )
    fields = {
        f"{TRACE_FIELD_PREFIX}_schema": TRACE_SCHEMA,
        f"{TRACE_FIELD_PREFIX}_opened_cell_offsets": opened_cell_offsets,
        f"{TRACE_FIELD_PREFIX}_opened_cell_xy": opened_cell_xy,
        f"{TRACE_FIELD_PREFIX}_component_offsets": opened_component_offsets,
        f"{TRACE_FIELD_PREFIX}_component_ids": component_ids,
        f"{TRACE_FIELD_PREFIX}_component_class": component_class,
        f"{TRACE_FIELD_PREFIX}_provenance": provenance,
        f"{TRACE_FIELD_PREFIX}_sha256": trace_sha256,
        f"{TRACE_FIELD_PREFIX}_student_input_allowed": False,
        f"{TRACE_FIELD_PREFIX}_stored_in_history": False,
        f"{TRACE_FIELD_PREFIX}_public_score_allowed": False,
    }
    probe = dict(fields)
    probe.update(
        {
            "joint_action_columns": torch.empty(
                (action_count, 0), dtype=torch.long
            ),
            "joint_action_hash": str(joint_action_hash),
            "snapshot_id": str(snapshot_id),
            "rank_replay_repeat_count": replay_count,
            "selection_seed_panel": seeds,
            "selection_seed_panel_sha256": str(selection_seed_panel_sha256),
            "transition_pocket_cells_sha256": str(
                transition_pocket_cells_sha256
            ),
            "privileged_semantic_grid_sha256": str(
                privileged_semantic_grid_sha256
            ),
            "privileged_semantic_grid_provenance": {
                "ontology_names": names,
                "map_shape": [int(value) for value in map_shape],
            },
            "privileged_semantic_component_membership_sha256": str(
                membership_sha256
            ),
            "privileged_semantic_component_membership_provenance": {
                "component_count": int(membership_component_count)
            },
            "privileged_semantic_component_joint_component_names": list(
                COMPONENT_OUTCOME_NAMES
            ),
            "privileged_semantic_component_joint_outcomes_by_seed": (
                torch.as_tensor(expected_outcomes).detach().cpu()
            ),
        }
    )
    validate_privileged_semantic_opened_trace(
        probe,
        source="build_privileged_semantic_opened_trace",
    )
    return fields


def validate_privileged_semantic_opened_trace(
    sample: Mapping[str, Any],
    *,
    source: str,
    semantic_component_membership: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate trace structure and independently reproduce component counts.

    Passing ``semantic_component_membership`` enables the strongest check: the
    validator derives component IDs directly from opened cells using a freshly
    reconstructed scene membership and compares them with the stored trace.
    """

    prefix = TRACE_FIELD_PREFIX
    required = {
        f"{prefix}_schema",
        f"{prefix}_opened_cell_offsets",
        f"{prefix}_opened_cell_xy",
        f"{prefix}_component_offsets",
        f"{prefix}_component_ids",
        f"{prefix}_component_class",
        f"{prefix}_provenance",
        f"{prefix}_sha256",
        f"{prefix}_student_input_allowed",
        f"{prefix}_stored_in_history",
        f"{prefix}_public_score_allowed",
    }
    present = required.intersection(sample)
    if not present:
        return {"present": False}
    missing = sorted(required - set(sample))
    if missing:
        raise KeyError(f"{source}: semantic opened trace is incomplete: {missing}")
    external_required = {
        "joint_action_columns",
        "joint_action_hash",
        "snapshot_id",
        "rank_replay_repeat_count",
        "selection_seed_panel",
        "selection_seed_panel_sha256",
        "transition_pocket_cells_sha256",
        "privileged_semantic_grid_sha256",
        "privileged_semantic_grid_provenance",
        "privileged_semantic_component_membership_sha256",
        "privileged_semantic_component_membership_provenance",
        "privileged_semantic_component_joint_component_names",
        "privileged_semantic_component_joint_outcomes_by_seed",
    }
    missing_external = sorted(external_required - set(sample))
    if missing_external:
        raise KeyError(
            f"{source}: semantic opened trace bindings are incomplete: "
            f"{missing_external}"
        )
    if sample[f"{prefix}_schema"] != TRACE_SCHEMA:
        raise ValueError(f"{source}: semantic opened trace schema drifted")
    if sample[f"{prefix}_student_input_allowed"] is not False:
        raise ValueError(f"{source}: semantic opened trace leaked to student input")
    if sample[f"{prefix}_stored_in_history"] is not False:
        raise ValueError(f"{source}: semantic opened trace leaked to history")
    if sample[f"{prefix}_public_score_allowed"] is not False:
        raise ValueError(f"{source}: semantic opened trace reached public score")

    actions = torch.as_tensor(sample["joint_action_columns"])
    if actions.dim() != 2 or int(actions.shape[0]) <= 0:
        raise ValueError(f"{source}: joint action table is invalid")
    replay_count = int(sample["rank_replay_repeat_count"])
    if replay_count <= 0:
        raise ValueError(f"{source}: selection replay count is invalid")
    entry_count = int(actions.shape[0]) * replay_count

    def exact_tensor(name: str, dtype: torch.dtype) -> torch.Tensor:
        raw = sample[f"{prefix}_{name}"]
        if not isinstance(raw, torch.Tensor):
            raise TypeError(f"{source}: trace {name} must be a tensor")
        value = raw.detach().cpu()
        if value.dtype != dtype:
            raise TypeError(f"{source}: trace {name} dtype drifted")
        return value

    cell_offsets = exact_tensor("opened_cell_offsets", torch.int64)
    cells = exact_tensor("opened_cell_xy", torch.int64)
    component_offsets = exact_tensor("component_offsets", torch.int64)
    component_ids = exact_tensor("component_ids", torch.int32)
    component_class = exact_tensor("component_class", torch.uint8)
    if tuple(cell_offsets.shape) != (entry_count + 1,) or tuple(
        component_offsets.shape
    ) != (entry_count + 1,):
        raise ValueError(f"{source}: semantic opened trace offset shape drifted")
    if cells.dim() != 2 or int(cells.shape[1]) != 2:
        raise ValueError(f"{source}: semantic opened cells must be [C,2]")
    if component_ids.dim() != 1 or component_class.dim() != 1:
        raise ValueError(f"{source}: semantic opened components must be 1-D")
    if int(component_ids.numel()) != int(component_class.numel()):
        raise ValueError(f"{source}: component ID/class lengths differ")
    for offsets, size, name in (
        (cell_offsets, int(cells.shape[0]), "cell"),
        (component_offsets, int(component_ids.numel()), "component"),
    ):
        if (
            int(offsets[0].item()) != 0
            or int(offsets[-1].item()) != size
            or bool((offsets[1:] < offsets[:-1]).any())
        ):
            raise ValueError(f"{source}: {name} CSR offsets are invalid")

    provenance = sample[f"{prefix}_provenance"]
    if not isinstance(provenance, Mapping):
        raise ValueError(f"{source}: semantic opened trace provenance is missing")
    grid_provenance = sample.get("privileged_semantic_grid_provenance")
    membership_provenance = sample.get(
        "privileged_semantic_component_membership_provenance"
    )
    if not isinstance(grid_provenance, Mapping) or not isinstance(
        membership_provenance, Mapping
    ):
        raise ValueError(f"{source}: trace grid/membership provenance is missing")
    ontology_names = [str(value) for value in grid_provenance.get(
        "ontology_names", ()
    )]
    map_shape = [int(value) for value in grid_provenance.get("map_shape", ())]
    membership_count = int(membership_provenance.get("component_count", -1))
    expected_provenance = {
        "schema": TRACE_SCHEMA,
        "axes": ["joint_action", "selection_replay"],
        "entry_order": "joint_action_major_selection_replay_minor",
        "action_count": int(actions.shape[0]),
        "selection_replay_count": replay_count,
        "joint_action_hash": sample["joint_action_hash"],
        "snapshot_id": sample["snapshot_id"],
        "selection_seed_panel": [
            int(value) for value in sample["selection_seed_panel"]
        ],
        "selection_seed_panel_sha256": sample[
            "selection_seed_panel_sha256"
        ],
        "transition_pocket_cells_sha256": sample[
            "transition_pocket_cells_sha256"
        ],
        "privileged_semantic_grid_sha256": sample[
            "privileged_semantic_grid_sha256"
        ],
        "semantic_component_membership_sha256": sample[
            "privileged_semantic_component_membership_sha256"
        ],
        "membership_component_count": membership_count,
        "ontology_names": ontology_names,
        "map_shape": map_shape,
        "opened_cell_coordinates": "native_grid_xy_int64_unique_lexicographic",
        "component_identity": (
            "unique_sorted_ids_touching_opened_cells_with_membership_class"
        ),
        "component_outcome_names": list(COMPONENT_OUTCOME_NAMES),
        "semantic_input_used_for_label": False,
        "privileged_gt_label": True,
        "student_input_allowed": False,
        "stored_in_history": False,
        "public_score_allowed": False,
        "canonical_teacher_mutated": False,
    }
    if dict(provenance) != expected_provenance:
        raise ValueError(f"{source}: semantic opened trace provenance drifted")
    if len(expected_provenance["selection_seed_panel"]) != replay_count or (
        _canonical_sha256(expected_provenance["selection_seed_panel"])
        != sample["selection_seed_panel_sha256"]
    ):
        raise ValueError(f"{source}: trace selection seed panel drifted")
    if len(map_shape) != 2 or any(value <= 0 for value in map_shape):
        raise ValueError(f"{source}: trace map shape is invalid")
    if not ontology_names or len(ontology_names) != len(set(ontology_names)):
        raise ValueError(f"{source}: trace ontology is invalid")
    if membership_count < 0:
        raise ValueError(f"{source}: trace membership component count is invalid")
    for name in TRANSITION_CLASSES + ROOM_CLASSES:
        if name not in ontology_names:
            raise ValueError(f"{source}: trace ontology misses frozen class {name}")
    if bool((cells < 0).any()) or bool(
        (cells[:, 0] >= map_shape[1]).any()
    ) or bool((cells[:, 1] >= map_shape[0]).any()):
        raise ValueError(f"{source}: opened trace cell lies outside map")
    if component_ids.numel() and (
        int(component_ids.min().item()) < 0
        or int(component_ids.max().item()) >= membership_count
    ):
        raise ValueError(f"{source}: opened trace component ID is out of range")
    if component_class.numel() and int(component_class.max().item()) >= len(
        ontology_names
    ):
        raise ValueError(f"{source}: opened trace component class is out of range")

    transition_ids = {
        ontology_names.index(name) for name in TRANSITION_CLASSES
    }
    room_ids = {ontology_names.index(name) for name in ROOM_CLASSES}
    recomputed = torch.zeros(
        (int(actions.shape[0]), replay_count, 2), dtype=torch.float64
    )
    class_by_component: Dict[int, int] = {}
    for entry in range(entry_count):
        cell_start = int(cell_offsets[entry].item())
        cell_end = int(cell_offsets[entry + 1].item())
        entry_cells = cells[cell_start:cell_end]
        if not _strictly_sorted_unique_xy(entry_cells):
            raise ValueError(
                f"{source}: opened cells are not unique/lexicographic"
            )
        component_start = int(component_offsets[entry].item())
        component_end = int(component_offsets[entry + 1].item())
        entry_ids = component_ids[component_start:component_end]
        entry_class = component_class[component_start:component_end]
        if int(entry_ids.numel()) > 1 and not bool(
            (entry_ids[1:] > entry_ids[:-1]).all()
        ):
            raise ValueError(
                f"{source}: opened component IDs are not unique/sorted"
            )
        for raw_id, raw_class in zip(entry_ids.tolist(), entry_class.tolist()):
            component_id = int(raw_id)
            class_id = int(raw_class)
            previous = class_by_component.setdefault(component_id, class_id)
            if previous != class_id:
                raise ValueError(
                    f"{source}: one component ID has inconsistent classes"
                )
        action = entry // replay_count
        replay = entry % replay_count
        recomputed[action, replay, 0] = float(
            sum(int(value) in transition_ids for value in entry_class.tolist())
        )
        recomputed[action, replay, 1] = float(
            sum(int(value) in room_ids for value in entry_class.tolist())
        )

    names = [
        str(value)
        for value in sample[
            "privileged_semantic_component_joint_component_names"
        ]
    ]
    if names != list(COMPONENT_OUTCOME_NAMES):
        raise ValueError(f"{source}: trace component outcome names drifted")
    outcomes = torch.as_tensor(
        sample["privileged_semantic_component_joint_outcomes_by_seed"]
    ).detach().cpu()
    if outcomes.dtype != torch.float64 or tuple(outcomes.shape) != tuple(
        recomputed.shape
    ):
        raise ValueError(f"{source}: component outcomes cannot match trace")
    if not torch.equal(outcomes, recomputed):
        raise ValueError(f"{source}: component outcomes disagree with opened trace")

    membership_verified = False
    if semantic_component_membership is not None:
        membership_sha = str(
            semantic_component_membership.get("membership_sha256", "")
        )
        if membership_sha != sample[
            "privileged_semantic_component_membership_sha256"
        ]:
            raise ValueError(f"{source}: reconstructed membership hash differs")
        membership_offsets = torch.as_tensor(
            semantic_component_membership.get("cell_offsets"), dtype=torch.int64
        ).detach().cpu()
        membership_ids = torch.as_tensor(
            semantic_component_membership.get("component_ids"), dtype=torch.int64
        ).detach().cpu()
        membership_class = torch.as_tensor(
            semantic_component_membership.get("component_class"),
            dtype=torch.int64,
        ).detach().cpu()
        if tuple(membership_offsets.shape) != (
            map_shape[0] * map_shape[1] + 1,
        ) or tuple(membership_class.shape) != (membership_count,):
            raise ValueError(f"{source}: reconstructed membership shape drifted")
        if int(membership_offsets[-1].item()) != int(membership_ids.numel()):
            raise ValueError(f"{source}: reconstructed membership CSR drifted")
        for entry in range(entry_count):
            cell_start = int(cell_offsets[entry].item())
            cell_end = int(cell_offsets[entry + 1].item())
            entry_cells = cells[cell_start:cell_end]
            touched_parts = []
            for x, y in entry_cells.tolist():
                flat = int(y) * map_shape[1] + int(x)
                start = int(membership_offsets[flat].item())
                end = int(membership_offsets[flat + 1].item())
                if end > start:
                    touched_parts.append(membership_ids[start:end])
            expected_ids = (
                torch.unique(torch.cat(touched_parts)).sort().values
                if touched_parts
                else torch.empty((0,), dtype=torch.int64)
            )
            component_start = int(component_offsets[entry].item())
            component_end = int(component_offsets[entry + 1].item())
            stored_ids = component_ids[
                component_start:component_end
            ].to(torch.int64)
            stored_class = component_class[
                component_start:component_end
            ].to(torch.int64)
            if not torch.equal(stored_ids, expected_ids):
                raise ValueError(
                    f"{source}: opened cells disagree with reconstructed component IDs"
                )
            if not torch.equal(stored_class, membership_class[expected_ids]):
                raise ValueError(
                    f"{source}: component classes disagree with reconstructed membership"
                )
        membership_verified = True

    expected_hash = _canonical_sha256(
        _trace_hash_payload(
            provenance=expected_provenance,
            opened_cell_offsets=cell_offsets,
            opened_cell_xy=cells,
            component_offsets=component_offsets,
            component_ids=component_ids,
            component_class=component_class,
        )
    )
    if sample[f"{prefix}_sha256"] != expected_hash:
        raise ValueError(f"{source}: semantic opened trace hash is not reproducible")
    for value in (
        sample[f"{prefix}_sha256"],
        sample["joint_action_hash"],
        sample["snapshot_id"],
        sample["selection_seed_panel_sha256"],
        sample["transition_pocket_cells_sha256"],
        sample["privileged_semantic_grid_sha256"],
        sample["privileged_semantic_component_membership_sha256"],
    ):
        if not _is_sha256(value):
            raise ValueError(f"{source}: semantic opened trace binding is not SHA-256")
    return {
        "present": True,
        "trace_sha256": expected_hash,
        "recomputed_outcomes": recomputed,
        "membership_verified": membership_verified,
        "opened_cell_count": int(cells.shape[0]),
        "component_reference_count": int(component_ids.numel()),
    }


__all__ = [
    "COMPONENT_OUTCOME_NAMES",
    "TRACE_FIELD_PREFIX",
    "TRACE_SCHEMA",
    "build_privileged_semantic_opened_trace",
    "validate_privileged_semantic_opened_trace",
]
