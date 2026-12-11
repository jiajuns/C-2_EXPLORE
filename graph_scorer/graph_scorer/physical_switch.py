"""Teacher-score-free keep-versus-switch physical outcome targets.

The old switch target is a difference of teacher utilities.  This module
instead pairs two branches that start from the same saved decision state: the
candidate branch and the branch that keeps the currently locked frontier.
Every returned channel keeps its physical unit and sign.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Sequence, Tuple

import torch

from graph_scorer.consequence_target_contracts import (
    COMM_RISK_K_STEP_SCHEMA,
    TRAVEL_COST_OVERHEAD_SCHEMA,
)
from graph_scorer.teacher.utility_teacher import recover_locked_frontier_columns
from graph_scorer.switch_public_identity import (
    EXPLICIT_KEEP_MATCH_CONTRACT,
    EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT,
    LEGACY_KEEP_MATCH_CONTRACT,
    LEGACY_PUBLIC_KEEP_INPUT_CONTRACT,
    PublicKeepIdentity,
    build_public_keep_identity,
    explicit_public_keep_enabled,
    resolve_keep_match_contract,
    resolve_public_keep_input_contract,
    validate_public_keep_identity,
)


PHYSICAL_SWITCH_TARGET_NAME = "paired_keep_vs_switch_physical_outcomes"
PHYSICAL_SWITCH_COMPONENTS = (
    "local_gain_delta_m2",
    "travel_cost_delta_m",
    "comm_risk_delta",
    "progress_rate_delta",
    "remaining_distance_delta_m",
)
PHYSICAL_SWITCH_FAVORABLE_SIGN = {
    "local_gain_delta_m2": 1,
    "travel_cost_delta_m": -1,
    "comm_risk_delta": -1,
    "progress_rate_delta": 1,
    "remaining_distance_delta_m": -1,
}

# Per-channel physical magnitudes used only to put the robust training losses
# on comparable numerical scales.  Predictions and reports are converted back
# to the physical units named by ``PHYSICAL_SWITCH_COMPONENTS``.
DEFAULT_PHYSICAL_SWITCH_COMPONENT_SCALES = {
    "local_gain_delta_m2": 1.0,
    "travel_cost_delta_m": 1.0,
    "comm_risk_delta": 0.1,
    "progress_rate_delta": 0.1,
    "remaining_distance_delta_m": 1.0,
}

# A switch is counted as adverse on a channel only when it exceeds that
# channel's physical tie/noise band.  The scalar risk label is the fraction of
# materially adverse channels, so no metres, square metres, or probabilities
# are ever added together.
PHYSICAL_SWITCH_ADVERSE_THRESHOLDS = {
    "local_gain_delta_m2": 0.05,
    "travel_cost_delta_m": 0.05,
    "comm_risk_delta": 0.005,
    "progress_rate_delta": 0.01,
    "remaining_distance_delta_m": 0.05,
}

PHYSICAL_SWITCH_RISK_ADVERSE_FRACTION = "adverse_component_fraction"
PHYSICAL_SWITCH_RISK_ADVERSE_MAGNITUDE_TANH = "adverse_magnitude_tanh"


def physical_switch_keep_match_contract(
    config: Mapping[str, Any] | None = None,
) -> str:
    """Return the versioned decision-time KEEP matching contract."""

    return resolve_keep_match_contract(config)


def physical_switch_public_keep_input_contract(
    config: Mapping[str, Any] | None = None,
) -> str:
    """Return the versioned public KEEP identity input contract."""

    return resolve_public_keep_input_contract(config)

TRACK_A_KEEP_SWITCH_SCHEMA_VERSION = 1
TRACK_A_KEEP_SWITCH_REQUIRED_FIELDS = (
    "snapshot_id",
    "branch_seed",
    "keep_switch_branch_seed_panel",
    "keep_frontier_index_i",
    "same_as_locked_target_ij",
    "locked_target_feasible_i",
    "keep_switch_feasible_mask",
    "keep_branch_measured_by_seed",
    "switch_branch_measured_by_seed",
    "keep_switch_measured_mask",
    "keep_branch_outcomes_by_seed",
    "switch_branch_outcomes_by_seed",
    "keep_branch_outcome_measured_by_seed",
    "switch_branch_outcome_measured_by_seed",
    "keep_switch_delta_measured_mask",
    "keep_switch_delta_outcomes",
    "keep_switch_component_order",
    "keep_switch_protocol",
    "keep_switch_protocol_hash",
)


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def keep_switch_protocol_hash(protocol: Mapping[str, Any]) -> str:
    """Return the canonical SHA256 for a Track-A branching protocol."""

    return _canonical_sha256(dict(protocol))


def build_track_a_snapshot_id(
    *,
    scene: str,
    sample_seed: int,
    episode_step: int,
    state_signature: Mapping[str, Any],
) -> str:
    """Build a stable identity for the pre-decision branch snapshot."""

    return _canonical_sha256(
        {
            "scene": str(scene),
            "sample_seed": int(sample_seed),
            "episode_step": int(episode_step),
            "state_signature": dict(state_signature),
        }
    )


def track_a_keep_switch_protocol(
    *,
    rollout_mode: str,
    label_execute_repeat: int,
    execution_horizon_provenance: Mapping[str, Any],
    branch_seed_count: int,
) -> Dict[str, Any]:
    """Build the frozen protocol payload hashed into every Track-A sample."""

    if int(label_execute_repeat) <= 0:
        raise ValueError("Track-A label_execute_repeat must be positive")
    if int(branch_seed_count) <= 0:
        raise ValueError("Track-A branch_seed_count must be positive")
    return {
        "schema_version": TRACK_A_KEEP_SWITCH_SCHEMA_VERSION,
        "label_kind": PHYSICAL_SWITCH_TARGET_NAME,
        "snapshot_branching": True,
        "branch_start_state": "same_pre_decision_snapshot",
        "branch_isolation": "fresh_env_deterministic_replay",
        "teammate_behavior": "fixed_locked_target_or_noop",
        "branch_others_policy": "locked",
        "keep_action": "continue_locked_physical_target",
        "switch_action": "execute_non_locked_active_candidate",
        "rollout_mode": str(rollout_mode),
        "label_execute_repeat": int(label_execute_repeat),
        "execution_horizon_provenance": dict(execution_horizon_provenance),
        "branch_seed_scheme": "sample_seed_per_snapshot_common_random_number",
        "branch_seed_count": int(branch_seed_count),
        "all_registered_branch_seeds_required": True,
        "coverage_denominator": "deployment_action_mask",
        "teacher_scores_used": False,
        "difference_order": "switch_minus_keep",
        "components": list(PHYSICAL_SWITCH_COMPONENTS),
    }


def _track_a_outcome_matrix(sample: Mapping[str, Any]) -> torch.Tensor:
    """Read the five absolute physical branch outcomes as ``[N,M,5]``."""

    action_value = sample.get("action_mask")
    if action_value is None:
        raise KeyError("Track-A Keep/Switch schema requires action_mask")
    action_mask = torch.as_tensor(action_value, dtype=torch.bool).detach().cpu()
    if action_mask.dim() != 2:
        raise ValueError(
            f"Track-A action_mask must be [N,M], got {tuple(action_mask.shape)}"
        )
    shape = tuple(action_mask.shape)
    comm_labels = sample.get("comm_labels")
    if not isinstance(comm_labels, Mapping):
        raise KeyError("Track-A Keep/Switch schema requires comm_labels")
    values = (
        _matrix(
            sample.get("target_local_unknown_to_known_gain"),
            name="target_local_unknown_to_known_gain",
            shape=shape,
            dtype=torch.float32,
        ),
        _matrix(
            sample.get("future_executed_path_length"),
            name="future_executed_path_length",
            shape=shape,
            dtype=torch.float32,
        ),
        _matrix(
            comm_labels.get("comm_risk"),
            name="comm_labels.comm_risk",
            shape=shape,
            dtype=torch.float32,
        ),
        _matrix(
            sample.get("future_progress_rate"),
            name="future_progress_rate",
            shape=shape,
            dtype=torch.float32,
        ),
        _matrix(
            sample.get("remaining_distance"),
            name="remaining_distance",
            shape=shape,
            dtype=torch.float32,
        ),
    )
    return torch.stack(values, dim=-1)


def build_track_a_keep_switch_schema(
    sample: Mapping[str, Any],
    *,
    branch_measured_by_seed: Any,
    branch_seed_panel: Sequence[int],
    protocol: Mapping[str, Any],
    snapshot_id: str,
    keep_frontier_index_i: Any | None = None,
    locked_target_feasible_i: Any | None = None,
    same_as_locked_target_ij: Any | None = None,
    keep_branch_measured_by_seed: Any | None = None,
    keep_branch_outcomes_by_seed: Any | None = None,
    keep_branch_outcome_measured_by_seed: Any | None = None,
    branch_outcomes_by_seed: Any | None = None,
    branch_outcome_measured_by_seed: Any | None = None,
    lock_match_tolerance_m: float = 1.5,
) -> Dict[str, Any]:
    """Build the explicit §5.2.1 Track-A schema from real branch executions.

    ``branch_measured_by_seed`` is an execution-completion mask, not a label
    finiteness proxy.  The function never reads ``label_mask`` or teacher
    scores.  Structural feasibility is computed solely from the deployment
    ``action_mask`` and the pre-branch legal lock.
    """

    action_value = sample.get("action_mask")
    if action_value is None:
        raise KeyError("Track-A Keep/Switch schema requires action_mask")
    action_mask = torch.as_tensor(action_value, dtype=torch.bool).detach().cpu()
    if action_mask.dim() != 2:
        raise ValueError(
            f"Track-A action_mask must be [N,M], got {tuple(action_mask.shape)}"
        )
    num_robots, num_frontiers = map(int, action_mask.shape)
    measured = torch.as_tensor(
        branch_measured_by_seed, dtype=torch.bool
    ).detach().cpu()
    if measured.dim() != 3 or tuple(measured.shape[1:]) != tuple(action_mask.shape):
        raise ValueError(
            "Track-A branch_measured_by_seed must be [R,N,M], got "
            f"{tuple(measured.shape)} for action_mask {tuple(action_mask.shape)}"
        )
    seed_panel = [int(seed) for seed in branch_seed_panel]
    if measured.shape[0] != len(seed_panel) or not seed_panel:
        raise ValueError(
            "Track-A branch seed panel must be non-empty and match the measured "
            "mask seed dimension"
        )
    if len(set(seed_panel)) != len(seed_panel):
        raise ValueError("Track-A branch seed panel must contain unique seeds")

    if keep_frontier_index_i is None:
        locked_cols = recover_locked_frontier_columns(
            dict(sample), num_robots, float(lock_match_tolerance_m)
        ).detach().cpu().to(dtype=torch.long)
    else:
        locked_cols = torch.as_tensor(
            keep_frontier_index_i, dtype=torch.long
        ).detach().cpu()
        if tuple(locked_cols.shape) != (num_robots,):
            raise ValueError(
                "Track-A keep_frontier_index_i must be [N], got "
                f"{tuple(locked_cols.shape)}"
            )

    if locked_target_feasible_i is None:
        locked_feasible = torch.zeros(num_robots, dtype=torch.bool)
        for robot_idx, keep_col in enumerate(locked_cols.tolist()):
            if 0 <= int(keep_col) < num_frontiers and bool(
                action_mask[robot_idx, int(keep_col)]
            ):
                locked_feasible[robot_idx] = True
            else:
                locked_cols[robot_idx] = -1
    else:
        locked_feasible = torch.as_tensor(
            locked_target_feasible_i, dtype=torch.bool
        ).detach().cpu()
        if tuple(locked_feasible.shape) != (num_robots,):
            raise ValueError("Track-A locked_target_feasible_i must be [N]")
    if same_as_locked_target_ij is None:
        same = torch.zeros_like(action_mask)
        for robot_idx, keep_col in enumerate(locked_cols.tolist()):
            if (
                bool(locked_feasible[robot_idx])
                and 0 <= int(keep_col) < num_frontiers
                and bool(action_mask[robot_idx, int(keep_col)])
            ):
                same[robot_idx, int(keep_col)] = True
    else:
        same = torch.as_tensor(
            same_as_locked_target_ij, dtype=torch.bool
        ).detach().cpu()
        if tuple(same.shape) != tuple(action_mask.shape):
            raise ValueError("Track-A same_as_locked_target_ij must be [N,M]")
        if bool((same & ~action_mask).any()) or bool(
            (same.sum(dim=1) > 1).any()
        ):
            raise ValueError(
                "Track-A same-target cells must be unique and inside action_mask"
            )
        for robot_idx in range(num_robots):
            indices = torch.nonzero(same[robot_idx], as_tuple=False).flatten()
            if indices.numel():
                locked_cols[robot_idx] = int(indices[0])
            elif not bool(locked_feasible[robot_idx]):
                locked_cols[robot_idx] = -1
    feasible = action_mask & locked_feasible[:, None] & ~same

    if keep_branch_measured_by_seed is None:
        keep_measured = torch.zeros(
            (measured.shape[0], num_robots), dtype=torch.bool
        )
        for robot_idx, keep_col in enumerate(locked_cols.tolist()):
            if keep_col >= 0:
                keep_measured[:, robot_idx] = measured[:, robot_idx, keep_col]
    else:
        keep_measured = torch.as_tensor(
            keep_branch_measured_by_seed, dtype=torch.bool
        ).detach().cpu()
        if tuple(keep_measured.shape) != (measured.shape[0], num_robots):
            raise ValueError(
                "Track-A keep_branch_measured_by_seed must be [R,N]"
            )
        if bool((keep_measured & ~locked_feasible.unsqueeze(0)).any()):
            raise ValueError(
                "Track-A KEEP completion exists without a feasible locked target"
            )
    switch_measured = measured & feasible.unsqueeze(0)
    paired_measured = (
        feasible
        & keep_measured.all(dim=0)[:, None]
        & switch_measured.all(dim=0)
    )

    if branch_outcomes_by_seed is None:
        absolute = _track_a_outcome_matrix(sample)
        outcomes = absolute.unsqueeze(0).expand(measured.shape[0], -1, -1, -1).clone()
    else:
        outcomes = torch.as_tensor(
            branch_outcomes_by_seed, dtype=torch.float32
        ).detach().cpu()
    expected_outcome_shape = (
        measured.shape[0],
        num_robots,
        num_frontiers,
        len(PHYSICAL_SWITCH_COMPONENTS),
    )
    if tuple(outcomes.shape) != expected_outcome_shape:
        raise ValueError(
            "Track-A branch_outcomes_by_seed shape "
            f"{tuple(outcomes.shape)} != {expected_outcome_shape}"
        )
    if bool(measured.any()) and not bool(torch.isfinite(outcomes[measured]).all()):
        raise ValueError("Track-A measured branch outcomes must be finite")

    if branch_outcome_measured_by_seed is None:
        outcome_measured = measured[..., None].expand(
            -1, -1, -1, len(PHYSICAL_SWITCH_COMPONENTS)
        ).clone()
        gain_mask_raw = sample.get("target_local_unknown_to_known_gain_mask")
        if gain_mask_raw is not None:
            gain_mask = torch.as_tensor(
                gain_mask_raw, dtype=torch.bool
            ).detach().cpu()
            if tuple(gain_mask.shape) != tuple(action_mask.shape):
                raise ValueError(
                    "Track-A local gain measured mask must match action_mask"
                )
            outcome_measured[..., 0] &= gain_mask.unsqueeze(0)
    else:
        outcome_measured = torch.as_tensor(
            branch_outcome_measured_by_seed, dtype=torch.bool
        ).detach().cpu()
    if tuple(outcome_measured.shape) != expected_outcome_shape:
        raise ValueError(
            "Track-A branch_outcome_measured_by_seed shape "
            f"{tuple(outcome_measured.shape)} != {expected_outcome_shape}"
        )
    if bool((outcome_measured & ~measured[..., None]).any()):
        raise ValueError(
            "Track-A outcome channel cannot be measured when its branch did not complete"
        )

    keep_shape = (
        measured.shape[0],
        num_robots,
        len(PHYSICAL_SWITCH_COMPONENTS),
    )
    if keep_branch_outcomes_by_seed is None:
        keep_outcomes = torch.zeros(keep_shape, dtype=torch.float32)
        for robot_idx, keep_col in enumerate(locked_cols.tolist()):
            if keep_col >= 0:
                keep_outcomes[:, robot_idx] = outcomes[:, robot_idx, keep_col]
    else:
        keep_outcomes = torch.as_tensor(
            keep_branch_outcomes_by_seed, dtype=torch.float32
        ).detach().cpu()
        if tuple(keep_outcomes.shape) != keep_shape:
            raise ValueError("Track-A keep_branch_outcomes_by_seed must be [R,N,C]")
    if keep_branch_outcome_measured_by_seed is None:
        keep_outcome_measured = torch.zeros(keep_shape, dtype=torch.bool)
        for robot_idx, keep_col in enumerate(locked_cols.tolist()):
            if keep_col >= 0:
                keep_outcome_measured[:, robot_idx] = outcome_measured[
                    :, robot_idx, keep_col
                ]
    else:
        keep_outcome_measured = torch.as_tensor(
            keep_branch_outcome_measured_by_seed, dtype=torch.bool
        ).detach().cpu()
        if tuple(keep_outcome_measured.shape) != keep_shape:
            raise ValueError(
                "Track-A keep_branch_outcome_measured_by_seed must be [R,N,C]"
            )
    if bool((keep_outcome_measured & ~keep_measured[..., None]).any()):
        raise ValueError(
            "Track-A KEEP outcome channel measured without KEEP completion"
        )
    switch_outcome_measured = outcome_measured & feasible[
        None, ..., None
    ]
    delta_measured = (
        feasible[..., None]
        & keep_outcome_measured.all(dim=0)[:, None, :]
        & switch_outcome_measured.all(dim=0)
    )
    delta = torch.zeros(
        (num_robots, num_frontiers, len(PHYSICAL_SWITCH_COMPONENTS)),
        dtype=torch.float32,
    )
    if bool(delta_measured.any()):
        mean_switch = outcomes.mean(dim=0)
        mean_keep = keep_outcomes.mean(dim=0)
        raw_delta = mean_switch - mean_keep[:, None, :]
        delta[delta_measured] = raw_delta[delta_measured]

    protocol_payload = dict(protocol)
    protocol_payload["branch_seed_count"] = int(measured.shape[0])
    payload = {
        "snapshot_id": str(snapshot_id),
        "branch_seed": int(seed_panel[0]),
        "keep_switch_branch_seed_panel": seed_panel,
        "keep_frontier_index_i": locked_cols,
        "same_as_locked_target_ij": same,
        "locked_target_feasible_i": locked_feasible,
        "keep_switch_feasible_mask": feasible,
        "keep_branch_measured_by_seed": keep_measured,
        "switch_branch_measured_by_seed": switch_measured,
        "keep_switch_measured_mask": paired_measured,
        "keep_branch_outcomes_by_seed": keep_outcomes,
        "switch_branch_outcomes_by_seed": outcomes,
        "keep_branch_outcome_measured_by_seed": keep_outcome_measured,
        "switch_branch_outcome_measured_by_seed": switch_outcome_measured,
        "keep_switch_delta_measured_mask": delta_measured,
        "keep_switch_delta_outcomes": delta,
        "keep_switch_component_order": list(PHYSICAL_SWITCH_COMPONENTS),
        "keep_switch_protocol": protocol_payload,
        "keep_switch_protocol_hash": keep_switch_protocol_hash(protocol_payload),
    }
    validate_track_a_keep_switch_schema(
        {**dict(sample), **payload}, source="<new Track-A schema>"
    )
    return payload


def has_track_a_keep_switch_schema(sample: Mapping[str, Any]) -> bool:
    """Return whether any explicit Track-A field is present."""

    return any(key in sample for key in TRACK_A_KEEP_SWITCH_REQUIRED_FIELDS)


def validate_track_a_keep_switch_schema(
    sample: Mapping[str, Any],
    *,
    source: str = "<sample>",
) -> Tuple[int, int, int]:
    """Fail-closed validation and pure recomputation of the Track-A schema."""

    missing = [key for key in TRACK_A_KEEP_SWITCH_REQUIRED_FIELDS if key not in sample]
    if missing:
        raise KeyError(f"Sample {source} Track-A schema missing fields: {missing}")
    action_raw = sample.get("action_mask")
    if action_raw is None:
        raise KeyError(f"Sample {source} Track-A schema requires action_mask")
    action_mask = torch.as_tensor(action_raw, dtype=torch.bool).detach().cpu()
    if action_mask.dim() != 2:
        raise ValueError(f"Sample {source} Track-A action_mask must be [N,M]")
    num_robots, num_frontiers = map(int, action_mask.shape)

    locked_cols = torch.as_tensor(
        sample["keep_frontier_index_i"], dtype=torch.long
    ).detach().cpu()
    locked = torch.as_tensor(
        sample["locked_target_feasible_i"], dtype=torch.bool
    ).detach().cpu()
    same = torch.as_tensor(
        sample["same_as_locked_target_ij"], dtype=torch.bool
    ).detach().cpu()
    feasible = torch.as_tensor(
        sample["keep_switch_feasible_mask"], dtype=torch.bool
    ).detach().cpu()
    if tuple(locked_cols.shape) != (num_robots,) or tuple(locked.shape) != (
        num_robots,
    ):
        raise ValueError(f"Sample {source} Track-A lock fields must be [N]")
    for name, value in (("same_as_locked_target_ij", same), ("keep_switch_feasible_mask", feasible)):
        if tuple(value.shape) != tuple(action_mask.shape):
            raise ValueError(
                f"Sample {source} Track-A {name} shape {tuple(value.shape)} "
                f"!= action_mask {tuple(action_mask.shape)}"
            )
    if bool((same & ~action_mask).any()) or bool((same.sum(dim=1) > 1).any()):
        raise ValueError(
            f"Sample {source} Track-A same-target mask must be unique/in action_mask"
        )
    for robot_idx, keep_col in enumerate(locked_cols.tolist()):
        same_cols = torch.nonzero(same[robot_idx], as_tuple=False).flatten()
        if not bool(locked[robot_idx]):
            if int(keep_col) != -1 or same_cols.numel():
                raise ValueError(
                    f"Sample {source} infeasible Track-A lock cannot have a same cell"
                )
            continue
        if same_cols.numel():
            if int(keep_col) != int(same_cols[0]):
                raise ValueError(
                    f"Sample {source} Track-A keep column and same cell disagree"
                )
        elif int(keep_col) != -1:
            raise ValueError(
                f"Sample {source} Track-A unmatched private KEEP must use column -1"
            )

    # New collectors persist the independent decision-layer identity.  It is
    # optional for historical Track-A files, but partial presence is rejected
    # and a complete payload must agree exactly with the label-side identity.
    # This is an audit comparison only; model inputs are built from the public
    # identity object, never from ``same_as_locked_target_ij``.
    public_identity_keys = (
        "public_keep_index",
        "public_same_mask",
        "locked_target_present",
        "physical_switch_action_mask",
    )
    present_public_identity_keys = [
        key for key in public_identity_keys if key in sample
    ]
    if "public_keep_identity" in sample and not present_public_identity_keys:
        public_identity = validate_public_keep_identity(
            sample["public_keep_identity"],
            action_mask=action_mask,
            expected_shape=tuple(action_mask.shape),
        )
        if not torch.equal(public_identity.public_keep_index, locked_cols):
            raise ValueError(
                f"Sample {source} public_keep_index disagrees with Track-A KEEP identity"
            )
        if not torch.equal(public_identity.public_same_mask, same):
            raise ValueError(
                f"Sample {source} public_same_mask disagrees with Track-A same mask"
            )
        if not torch.equal(public_identity.locked_target_present, locked):
            raise ValueError(
                f"Sample {source} locked_target_present disagrees with Track-A lock"
            )
    if present_public_identity_keys:
        missing_public_identity_keys = [
            key for key in public_identity_keys if key not in sample
        ]
        if missing_public_identity_keys:
            raise KeyError(
                f"Sample {source} partial public KEEP identity missing fields: "
                f"{missing_public_identity_keys}"
            )
        public_identity = validate_public_keep_identity(
            sample.get("public_keep_identity")
            or {
                "public_keep_index": sample["public_keep_index"],
                "public_same_mask": sample["public_same_mask"],
                "locked_target_present": sample["locked_target_present"],
                "action_mask": sample["physical_switch_action_mask"],
                "nearest_index": sample.get(
                    "public_keep_nearest_index",
                    torch.as_tensor(
                        sample["public_keep_index"], dtype=torch.long
                    ).clone(),
                ),
            },
            action_mask=action_mask,
            expected_shape=tuple(action_mask.shape),
        )
        if not torch.equal(public_identity.public_keep_index, locked_cols):
            raise ValueError(
                f"Sample {source} public_keep_index disagrees with Track-A KEEP identity"
            )
        if not torch.equal(public_identity.public_same_mask, same):
            raise ValueError(
                f"Sample {source} public_same_mask disagrees with Track-A same mask"
            )
        if not torch.equal(public_identity.locked_target_present, locked):
            raise ValueError(
                f"Sample {source} locked_target_present disagrees with Track-A lock"
            )
    expected_feasible = action_mask & locked[:, None] & ~same
    if not torch.equal(feasible, expected_feasible):
        raise ValueError(
            f"Sample {source} Track-A feasible mask must use action_mask denominator"
        )

    seed_panel = [int(seed) for seed in sample["keep_switch_branch_seed_panel"]]
    if not seed_panel or len(set(seed_panel)) != len(seed_panel):
        raise ValueError(f"Sample {source} Track-A seed panel must be non-empty/unique")
    if int(sample["branch_seed"]) != seed_panel[0]:
        raise ValueError(f"Sample {source} Track-A branch_seed must equal panel[0]")
    num_seeds = len(seed_panel)
    keep_measured = torch.as_tensor(
        sample["keep_branch_measured_by_seed"], dtype=torch.bool
    ).detach().cpu()
    switch_measured = torch.as_tensor(
        sample["switch_branch_measured_by_seed"], dtype=torch.bool
    ).detach().cpu()
    measured = torch.as_tensor(
        sample["keep_switch_measured_mask"], dtype=torch.bool
    ).detach().cpu()
    if tuple(keep_measured.shape) != (num_seeds, num_robots):
        raise ValueError(f"Sample {source} Track-A keep measured mask must be [R,N]")
    if tuple(switch_measured.shape) != (num_seeds, num_robots, num_frontiers):
        raise ValueError(
            f"Sample {source} Track-A switch measured mask must be [R,N,M]"
        )
    if tuple(measured.shape) != (num_robots, num_frontiers):
        raise ValueError(f"Sample {source} Track-A paired measured mask must be [N,M]")
    if bool((keep_measured & ~locked.unsqueeze(0)).any()):
        raise ValueError(
            f"Sample {source} Track-A KEEP completion exists without feasible lock"
        )
    if bool((switch_measured & ~feasible.unsqueeze(0)).any()):
        raise ValueError(
            f"Sample {source} Track-A switch measurements exist outside feasibility"
        )
    expected_measured = (
        feasible
        & keep_measured.all(dim=0)[:, None]
        & switch_measured.all(dim=0)
    )
    if not torch.equal(measured, expected_measured):
        raise ValueError(
            f"Sample {source} Track-A Q mask must require KEEP and SWITCH on all seeds"
        )

    component_order = list(sample["keep_switch_component_order"])
    if component_order != list(PHYSICAL_SWITCH_COMPONENTS):
        raise ValueError(f"Sample {source} Track-A physical component order is invalid")
    component_count = len(PHYSICAL_SWITCH_COMPONENTS)
    keep_outcomes = torch.as_tensor(
        sample["keep_branch_outcomes_by_seed"], dtype=torch.float32
    ).detach().cpu()
    switch_outcomes = torch.as_tensor(
        sample["switch_branch_outcomes_by_seed"], dtype=torch.float32
    ).detach().cpu()
    delta = torch.as_tensor(
        sample["keep_switch_delta_outcomes"], dtype=torch.float32
    ).detach().cpu()
    keep_outcome_measured = torch.as_tensor(
        sample["keep_branch_outcome_measured_by_seed"], dtype=torch.bool
    ).detach().cpu()
    switch_outcome_measured = torch.as_tensor(
        sample["switch_branch_outcome_measured_by_seed"], dtype=torch.bool
    ).detach().cpu()
    delta_measured = torch.as_tensor(
        sample["keep_switch_delta_measured_mask"], dtype=torch.bool
    ).detach().cpu()
    if tuple(keep_outcomes.shape) != (num_seeds, num_robots, component_count):
        raise ValueError(f"Sample {source} Track-A KEEP outcomes must be [R,N,C]")
    if tuple(switch_outcomes.shape) != (
        num_seeds,
        num_robots,
        num_frontiers,
        component_count,
    ):
        raise ValueError(f"Sample {source} Track-A SWITCH outcomes must be [R,N,M,C]")
    if tuple(delta.shape) != (num_robots, num_frontiers, component_count):
        raise ValueError(f"Sample {source} Track-A delta outcomes must be [N,M,C]")
    if tuple(keep_outcome_measured.shape) != (
        num_seeds,
        num_robots,
        component_count,
    ):
        raise ValueError(
            f"Sample {source} Track-A KEEP outcome mask must be [R,N,C]"
        )
    if tuple(switch_outcome_measured.shape) != (
        num_seeds,
        num_robots,
        num_frontiers,
        component_count,
    ):
        raise ValueError(
            f"Sample {source} Track-A SWITCH outcome mask must be [R,N,M,C]"
        )
    if tuple(delta_measured.shape) != (
        num_robots,
        num_frontiers,
        component_count,
    ):
        raise ValueError(
            f"Sample {source} Track-A delta measured mask must be [N,M,C]"
        )
    if bool((keep_outcome_measured & ~keep_measured[..., None]).any()):
        raise ValueError(
            f"Sample {source} Track-A KEEP outcome measured without branch completion"
        )
    if bool((switch_outcome_measured & ~switch_measured[..., None]).any()):
        raise ValueError(
            f"Sample {source} Track-A SWITCH outcome measured without branch completion"
        )
    if bool(keep_measured.any()) and not bool(
        torch.isfinite(keep_outcomes[keep_measured]).all()
    ):
        raise ValueError(f"Sample {source} measured Track-A KEEP outcomes must be finite")
    switch_completed = switch_measured
    if bool(switch_completed.any()) and not bool(
        torch.isfinite(switch_outcomes[switch_completed]).all()
    ):
        raise ValueError(f"Sample {source} measured Track-A SWITCH outcomes must be finite")
    expected_delta_measured = (
        feasible[..., None]
        & keep_outcome_measured.all(dim=0)[:, None, :]
        & switch_outcome_measured.all(dim=0)
    )
    if not torch.equal(delta_measured, expected_delta_measured):
        raise ValueError(
            f"Sample {source} Track-A delta measured mask is not seed-recomputable"
        )
    expected_delta = torch.zeros_like(delta)
    raw_delta = switch_outcomes.mean(dim=0) - keep_outcomes.mean(dim=0)[:, None, :]
    expected_delta[delta_measured] = raw_delta[delta_measured]
    if not torch.equal(delta, expected_delta):
        raise ValueError(f"Sample {source} Track-A deltas are not branch-recomputable")
    protocol = sample["keep_switch_protocol"]
    if not isinstance(protocol, Mapping):
        raise ValueError(f"Sample {source} Track-A protocol must be a mapping")
    required_protocol = {
        "schema_version": TRACK_A_KEEP_SWITCH_SCHEMA_VERSION,
        "snapshot_branching": True,
        "branch_start_state": "same_pre_decision_snapshot",
        "teammate_behavior": "fixed_locked_target_or_noop",
        "branch_others_policy": "locked",
        "coverage_denominator": "deployment_action_mask",
        "teacher_scores_used": False,
        "difference_order": "switch_minus_keep",
        "all_registered_branch_seeds_required": True,
        "branch_seed_count": num_seeds,
    }
    mismatched = {
        key: (protocol.get(key), expected)
        for key, expected in required_protocol.items()
        if protocol.get(key) != expected
    }
    if mismatched:
        raise ValueError(
            f"Sample {source} Track-A protocol mismatch: {mismatched}"
        )
    digest = str(sample["keep_switch_protocol_hash"])
    if len(digest) != 64 or digest != keep_switch_protocol_hash(protocol):
        raise ValueError(f"Sample {source} Track-A protocol hash is not reproducible")
    snapshot_id = str(sample["snapshot_id"])
    if len(snapshot_id) != 64:
        raise ValueError(f"Sample {source} Track-A snapshot_id must be SHA256")
    return num_seeds, num_robots, num_frontiers


def physical_switch_risk_target_mode(
    config: Mapping[str, Any] | None,
) -> str:
    """Resolve the default-compatible, teacher-score-free Risk target mode."""

    targets = (config or {}).get("targets") or {}
    mode = str(
        targets.get(
            "physical_switch_risk_target",
            PHYSICAL_SWITCH_RISK_ADVERSE_FRACTION,
        )
    ).strip().lower()
    allowed = {
        PHYSICAL_SWITCH_RISK_ADVERSE_FRACTION,
        PHYSICAL_SWITCH_RISK_ADVERSE_MAGNITUDE_TANH,
    }
    if mode not in allowed:
        raise ValueError(
            "targets.physical_switch_risk_target must be one of "
            f"{sorted(allowed)}, got {mode!r}"
        )
    return mode


def physical_switch_adverse_magnitude_risk(
    components: torch.Tensor,
    config: Mapping[str, Any],
) -> torch.Tensor:
    """Return mean robust adverse severity from five signed physical deltas."""

    if components.size(-1) != len(PHYSICAL_SWITCH_COMPONENTS):
        raise ValueError(
            "physical switch adverse-magnitude risk expects five components"
        )
    targets = config.get("targets") or {}
    multiplier = float(
        targets.get("physical_switch_risk_severity_scale_multiplier", 2.0)
    )
    if multiplier <= 0.0:
        raise ValueError(
            "physical_switch_risk_severity_scale_multiplier must be positive"
        )
    favorable = components.new_tensor(
        [PHYSICAL_SWITCH_FAVORABLE_SIGN[name] for name in PHYSICAL_SWITCH_COMPONENTS]
    )
    thresholds = components.new_tensor(
        [PHYSICAL_SWITCH_ADVERSE_THRESHOLDS[name] for name in PHYSICAL_SWITCH_COMPONENTS]
    )
    scales = components.new_tensor(
        physical_switch_component_scales(config)
    )
    adverse_magnitude = torch.clamp_min(
        -(components * favorable) - thresholds,
        0.0,
    )
    normalized = adverse_magnitude / (multiplier * scales).clamp_min(1.0e-8)
    return torch.tanh(normalized).mean(dim=-1)


def _matrix(
    value: Any,
    *,
    name: str,
    shape: Tuple[int, int],
    dtype: torch.dtype,
) -> torch.Tensor:
    if value is None:
        raise KeyError(f"physical switch target requires {name}")
    tensor = torch.as_tensor(value, dtype=dtype).detach().cpu()
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(
            f"physical switch {name} shape {tuple(tensor.shape)} != {tuple(shape)}"
        )
    return tensor


def derive_physical_switch_outcomes(
    sample: Mapping[str, Any],
    *,
    lock_match_tolerance_m: float = 1.5,
) -> tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Return signed physical candidate-minus-keep outcomes and a strict mask.

    The function deliberately never reads ``teacher_scores`` or any derived
    teacher utility.  A row is usable only when its historical locked target
    can be matched to a measured frontier and both branches have every
    physical component.  Missing values are masked rather than imputed.

    Same-as-locked cells are retained as exact-zero controls.  For all other
    cells, every component is ``candidate - keep``; use
    :data:`PHYSICAL_SWITCH_FAVORABLE_SIGN` to interpret whether a positive
    difference is favorable or adverse.
    """

    if has_track_a_keep_switch_schema(sample):
        validate_track_a_keep_switch_schema(sample)
        delta = torch.as_tensor(
            sample["keep_switch_delta_outcomes"], dtype=torch.float32
        ).detach().cpu()
        measured = torch.as_tensor(
            sample["keep_switch_measured_mask"], dtype=torch.bool
        ).detach().cpu()
        same = torch.as_tensor(
            sample["same_as_locked_target_ij"], dtype=torch.bool
        ).detach().cpu()
        locked_cols = torch.as_tensor(
            sample["keep_frontier_index_i"], dtype=torch.long
        ).detach().cpu()
        locked_feasible = torch.as_tensor(
            sample["locked_target_feasible_i"], dtype=torch.bool
        ).detach().cpu()
        keep_measured = torch.as_tensor(
            sample["keep_branch_measured_by_seed"], dtype=torch.bool
        ).detach().cpu().all(dim=0)
        delta_measured = torch.as_tensor(
            sample["keep_switch_delta_measured_mask"], dtype=torch.bool
        ).detach().cpu()
        switch_physical_measured = measured & delta_measured.all(dim=-1)
        keep_outcome_measured = torch.as_tensor(
            sample["keep_branch_outcome_measured_by_seed"], dtype=torch.bool
        ).detach().cpu().all(dim=0).all(dim=-1)
        paired_mask = switch_physical_measured | (
            same & (locked_feasible & keep_measured & keep_outcome_measured)[:, None]
        )
        labels: Dict[str, torch.Tensor] = {
            name: delta[..., index].clone()
            for index, name in enumerate(PHYSICAL_SWITCH_COMPONENTS)
        }
        labels.update(
            {
                "same_as_locked_target_ij": same,
                "switch_required_ij": switch_physical_measured,
                "keep_frontier_index_i": locked_cols,
                "locked_target_valid_i": locked_feasible,
            }
        )
        return labels, paired_mask

    valid_value = sample.get("label_mask")
    if valid_value is None:
        valid_value = sample.get("valid_mask")
    if valid_value is None:
        raise KeyError("physical switch target requires label_mask/valid_mask")
    valid = torch.as_tensor(valid_value, dtype=torch.bool).detach().cpu()
    if valid.dim() != 2:
        raise ValueError(
            f"physical switch valid mask must be [N, M], got {tuple(valid.shape)}"
        )
    shape = (int(valid.shape[0]), int(valid.shape[1]))

    local_gain = _matrix(
        sample.get("target_local_unknown_to_known_gain"),
        name="target_local_unknown_to_known_gain",
        shape=shape,
        dtype=torch.float32,
    )
    gain_measured = _matrix(
        sample.get("target_local_unknown_to_known_gain_mask"),
        name="target_local_unknown_to_known_gain_mask",
        shape=shape,
        dtype=torch.bool,
    )
    travel_labels = sample.get("travel_cost_labels")
    travel_cost = None
    travel_measured = sample.get("future_executed_path_length_mask")
    # A strict Travel sidecar owns both the executed value and its measured
    # mask.  Do not let the historical alias silently turn unmeasured cells
    # into Switching supervision.
    if isinstance(travel_labels, Mapping) and travel_labels.get("schema") == (
        TRAVEL_COST_OVERHEAD_SCHEMA
    ):
        from graph_scorer.consequence_target_contracts import (
            validate_travel_overhead_labels,
        )

        travel_contract = validate_travel_overhead_labels(sample)
        travel_cost = travel_contract.executed_cost_m
        travel_measured = travel_contract.measured_mask
    else:
        travel_cost = _matrix(
            sample.get("future_executed_path_length"),
            name="future_executed_path_length",
            shape=shape,
            dtype=torch.float32,
        )
    if travel_measured is None:
        travel_measured = valid
    travel_measured = _matrix(
        travel_measured,
        name="future_executed_path_length_mask",
        shape=shape,
        dtype=torch.bool,
    )
    progress_rate = _matrix(
        sample.get("future_progress_rate"),
        name="future_progress_rate",
        shape=shape,
        dtype=torch.float32,
    )
    remaining_distance = _matrix(
        sample.get("remaining_distance"),
        name="remaining_distance",
        shape=shape,
        dtype=torch.float32,
    )
    comm_labels = sample.get("comm_labels")
    if not isinstance(comm_labels, Mapping):
        raise KeyError("physical switch target requires comm_labels")
    comm_measured = comm_labels.get("comm_risk_mask")
    if comm_labels.get("schema") == COMM_RISK_K_STEP_SCHEMA:
        from graph_scorer.consequence_target_contracts import (
            validate_communication_k_step_labels,
        )

        comm_contract = validate_communication_k_step_labels(sample)
        comm_risk = comm_contract.risk
        comm_measured = comm_contract.measured_mask
    else:
        comm_risk = _matrix(
            comm_labels.get("comm_risk"),
            name="comm_labels.comm_risk",
            shape=shape,
            dtype=torch.float32,
        )
    if comm_measured is None:
        comm_measured = valid
    comm_measured = _matrix(
        comm_measured,
        name="comm_labels.comm_risk_mask",
        shape=shape,
        dtype=torch.bool,
    )

    progress_measured = sample.get("future_progress_rate_mask")
    if progress_measured is None:
        progress_measured = valid
    progress_measured = _matrix(
        progress_measured,
        name="future_progress_rate_mask",
        shape=shape,
        dtype=torch.bool,
    )
    remaining_measured = sample.get("remaining_distance_mask")
    if remaining_measured is None:
        remaining_measured = valid
    remaining_measured = _matrix(
        remaining_measured,
        name="remaining_distance_mask",
        shape=shape,
        dtype=torch.bool,
    )

    component_values = {
        "local_gain_delta_m2": local_gain,
        "travel_cost_delta_m": travel_cost,
        "comm_risk_delta": comm_risk,
        "progress_rate_delta": progress_rate,
        "remaining_distance_delta_m": remaining_distance,
    }
    component_masks = {
        "local_gain_delta_m2": gain_measured & valid,
        "travel_cost_delta_m": travel_measured & valid,
        "comm_risk_delta": comm_measured & valid,
        "progress_rate_delta": progress_measured & valid,
        "remaining_distance_delta_m": remaining_measured & valid,
    }
    finite_by_component = {
        name: component_masks[name] & torch.isfinite(value)
        for name, value in component_values.items()
    }
    finite = torch.ones_like(valid, dtype=torch.bool)
    for component_mask in finite_by_component.values():
        finite &= component_mask

    # This helper uses only graph geometry, history target sidecars, and map
    # bounds.  It does not inspect teacher scores despite living in the teacher
    # utility module for historical reasons.
    locked_cols = recover_locked_frontier_columns(
        dict(sample),
        shape[0],
        float(lock_match_tolerance_m),
    ).detach().cpu().to(dtype=torch.long)

    same = torch.zeros(shape, dtype=torch.bool)
    paired_mask = torch.zeros(shape, dtype=torch.bool)
    locked_valid = torch.zeros(shape[0], dtype=torch.bool)
    deltas = {
        name: torch.zeros(shape, dtype=torch.float32)
        for name in PHYSICAL_SWITCH_COMPONENTS
    }

    for robot_idx in range(shape[0]):
        keep_col = int(locked_cols[robot_idx].item())
        if keep_col < 0 or keep_col >= shape[1] or not bool(finite[robot_idx, keep_col]):
            locked_cols[robot_idx] = -1
            continue
        locked_valid[robot_idx] = True
        same[robot_idx, keep_col] = True
        row_mask = finite[robot_idx]
        paired_mask[robot_idx] = row_mask
        for name, value in component_values.items():
            row_delta = value[robot_idx] - value[robot_idx, keep_col]
            deltas[name][robot_idx, row_mask] = row_delta[row_mask]
            # Preserve exact-zero controls independently of serialization
            # rounding or subtraction implementation details.
            deltas[name][robot_idx, keep_col] = 0.0

    labels: Dict[str, torch.Tensor] = {
        **deltas,
        "same_as_locked_target_ij": same,
        "switch_required_ij": paired_mask & ~same,
        "keep_frontier_index_i": locked_cols,
        "locked_target_valid_i": locked_valid,
    }
    return labels, paired_mask


def stack_physical_switch_components(
    labels: Mapping[str, Any],
) -> torch.Tensor:
    """Stack the five signed component matrices as ``[N, M, 5]``."""

    matrices = [
        torch.as_tensor(labels[name], dtype=torch.float32).detach().cpu()
        for name in PHYSICAL_SWITCH_COMPONENTS
    ]
    if not matrices:
        raise ValueError("physical switch component contract is empty")
    shape = tuple(matrices[0].shape)
    if len(shape) != 2:
        raise ValueError(
            f"physical switch components must be [N, M], got {shape}"
        )
    for name, matrix in zip(PHYSICAL_SWITCH_COMPONENTS, matrices):
        if tuple(matrix.shape) != shape:
            raise ValueError(
                f"physical switch component {name} shape {tuple(matrix.shape)} != {shape}"
            )
    return torch.stack(matrices, dim=-1)


def derive_physical_switch_risk(
    labels: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Return the configured unit-free physical Risk target in ``[0, 1]``.

    The default remains the historical adverse-component fraction.  The
    opt-in adverse-magnitude mode retains severity after each physical noise
    band. Same-as-locked controls remain exact zero in either mode.
    """

    components = stack_physical_switch_components(labels)
    mode = physical_switch_risk_target_mode(config)
    if mode == PHYSICAL_SWITCH_RISK_ADVERSE_MAGNITUDE_TANH:
        if config is None:
            raise ValueError("adverse-magnitude physical Switch Risk requires config")
        risk = physical_switch_adverse_magnitude_risk(components, config)
        switched = torch.as_tensor(
            labels.get("switch_required_ij"), dtype=torch.bool
        ).detach().cpu()
        if tuple(switched.shape) != tuple(risk.shape):
            raise ValueError(
                "physical switch switch_required_ij shape "
                f"{tuple(switched.shape)} != {tuple(risk.shape)}"
            )
        return torch.where(switched, risk, torch.zeros_like(risk))
    device = components.device
    dtype = components.dtype
    favorable = torch.tensor(
        [PHYSICAL_SWITCH_FAVORABLE_SIGN[name] for name in PHYSICAL_SWITCH_COMPONENTS],
        device=device,
        dtype=dtype,
    )
    thresholds = torch.tensor(
        [PHYSICAL_SWITCH_ADVERSE_THRESHOLDS[name] for name in PHYSICAL_SWITCH_COMPONENTS],
        device=device,
        dtype=dtype,
    )
    favorable_outcome = components * favorable.view(1, 1, -1)
    adverse = favorable_outcome < -thresholds.view(1, 1, -1)
    risk = adverse.to(dtype=dtype).mean(dim=-1)
    switched = torch.as_tensor(
        labels.get("switch_required_ij"), dtype=torch.bool
    ).detach().cpu()
    if tuple(switched.shape) != tuple(risk.shape):
        raise ValueError(
            "physical switch switch_required_ij shape "
            f"{tuple(switched.shape)} != {tuple(risk.shape)}"
        )
    return torch.where(switched, risk, torch.zeros_like(risk))


def physical_switch_component_scales(
    config: Mapping[str, Any] | None,
) -> Tuple[float, ...]:
    """Resolve positive per-component normalizers from a model config."""

    target_scales = (config or {}).get("target_scales") or {}
    configured = target_scales.get("physical_switch_components")
    if configured is None:
        values: Sequence[Any] = [
            DEFAULT_PHYSICAL_SWITCH_COMPONENT_SCALES[name]
            for name in PHYSICAL_SWITCH_COMPONENTS
        ]
    elif isinstance(configured, Mapping):
        missing = [name for name in PHYSICAL_SWITCH_COMPONENTS if name not in configured]
        if missing:
            raise ValueError(
                "target_scales.physical_switch_components missing "
                f"components: {missing}"
            )
        values = [configured[name] for name in PHYSICAL_SWITCH_COMPONENTS]
    elif isinstance(configured, Sequence) and not isinstance(
        configured, (str, bytes)
    ):
        values = list(configured)
        if len(values) != len(PHYSICAL_SWITCH_COMPONENTS):
            raise ValueError(
                "target_scales.physical_switch_components must contain "
                f"{len(PHYSICAL_SWITCH_COMPONENTS)} values"
            )
    else:
        raise ValueError(
            "target_scales.physical_switch_components must be a mapping or sequence"
        )
    scales = tuple(float(value) for value in values)
    if any(not value > 1.0e-8 for value in scales):
        raise ValueError("physical switch component scales must all be positive")
    return scales


def physical_switch_contract(
    config: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Return unit/sign metadata for checkpoints and evaluation reports."""

    model_cfg = (config or {}).get("model") or {}
    targets_cfg = (config or {}).get("targets") or {}
    channel_risk = bool(model_cfg.get("physical_switch_channel_risk", False))
    expert_input = bool(model_cfg.get("physical_switch_expert_input", False))
    risk_mode = physical_switch_risk_target_mode(config)
    severity_mode = risk_mode == PHYSICAL_SWITCH_RISK_ADVERSE_MAGNITUDE_TANH
    risk_from_components = bool(
        model_cfg.get("physical_switch_risk_from_components", severity_mode)
    )
    risk_calibration_enabled = bool(
        model_cfg.get("physical_switch_risk_calibration_enabled", False)
    )
    profile_calibration_enabled = bool(
        model_cfg.get("physical_switch_profile_calibration_enabled", False)
    )
    keep_match = resolve_keep_match_contract(config)
    public_input = resolve_public_keep_input_contract(config)
    if (keep_match == EXPLICIT_KEEP_MATCH_CONTRACT) != (
        public_input == EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT
    ):
        raise ValueError(
            "Physical Switch explicit identity requires matching keep-match and "
            "public-input contracts"
        )
    contract = {
        "target_name": PHYSICAL_SWITCH_TARGET_NAME,
        "paired_from_same_decision_state": True,
        "teacher_scores_used": False,
        "components": list(PHYSICAL_SWITCH_COMPONENTS),
        "favorable_sign": dict(PHYSICAL_SWITCH_FAVORABLE_SIGN),
        "difference_order": "candidate_minus_keep",
        "same_as_locked_control": 0.0,
        "replan_cost_billing": "environment",
        "component_scales": {
            name: value
            for name, value in zip(
                PHYSICAL_SWITCH_COMPONENTS,
                physical_switch_component_scales(config),
            )
        },
        "risk_output": "physical_switch_risk",
        "risk_target_mode": risk_mode,
        "risk_unit": (
            "normalized_adverse_magnitude"
            if severity_mode
            else "adverse_component_fraction"
        ),
        "risk_range": [0.0, 1.0],
        "risk_formula": (
            "mean(tanh(max((-favorable_sign[channel] * delta[channel] - "
            "adverse_threshold[channel]) / (severity_scale_multiplier * "
            "component_scale[channel]), 0))) over five physical channels"
            if severity_mode
            else "mean(1[favorable_sign[channel] * delta[channel] < "
            "-adverse_threshold[channel]]) over five physical channels"
        ),
        "risk_prediction_formula": (
            "predicted_five_component_profile_calibration_after_"
            "monotonic_decision_time_calibration"
            if profile_calibration_enabled and risk_calibration_enabled
            else "predicted_five_component_profile_calibration_of_raw_risk_logit"
            if profile_calibration_enabled
            else "monotonic_decision_time_calibration_of_raw_risk_logit"
            if risk_calibration_enabled
            else "same_formula_applied_to_predicted_physical_components"
            if risk_from_components
            else (
                "mean(sigmoid(adverse_logit[channel])) over five physical channels"
                if channel_risk
                else "sigmoid(independent_scalar_risk_logit)"
            )
        ),
        "risk_from_components": risk_from_components,
        "risk_calibration": {
            "enabled": risk_calibration_enabled,
            "raw_logit_slope_strictly_positive": risk_calibration_enabled,
            "inputs": [
                "raw_switch_risk_logit",
                "candidate_minus_keep_astar_cost_normalized",
                "candidate_minus_keep_communication_rule_risk",
            ]
            if risk_calibration_enabled
            else [],
            "teacher_scores_used_as_input": False,
            "branch_outcomes_used_as_input": False,
        },
        "profile_calibration": {
            "enabled": profile_calibration_enabled,
            "inputs": [
                "raw_switch_risk_logit",
                *[
                    f"predicted_{name}"
                    for name in PHYSICAL_SWITCH_COMPONENTS
                ],
            ]
            if profile_calibration_enabled
            else [],
            "learned_parameter_count": (
                len(PHYSICAL_SWITCH_COMPONENTS) + 1
                if profile_calibration_enabled
                else 0
            ),
            "teacher_scores_used_as_input": False,
            "branch_outcomes_used_as_input": False,
            "scene_id_used": False,
        },
        "channel_adverse_probabilities": channel_risk and not risk_from_components,
        "adverse_thresholds": dict(PHYSICAL_SWITCH_ADVERSE_THRESHOLDS),
        "risk_teacher_utility_used": False,
        # Identity is versioned separately from the physical target schema.
        # Missing keys intentionally describe the legacy geometry path so old
        # checkpoints remain loadable and bit-exact.
        "keep_match_contract": keep_match,
        "public_keep_input_contract": public_input,
        "explicit_public_keep_identity": explicit_public_keep_enabled(config),
        "private_keep_representation": "unavailable_without_public_column",
        "public_keep_identity_schema": "public_keep_identity.v1",
        "public_keep_identity_provenance": {
            "teacher_labels_used": False,
            "teacher_scores_used": False,
            "measurement_mask_used": False,
            "after_state_used": False,
        },
    }
    if severity_mode:
        contract["severity_scale_multiplier"] = float(
            targets_cfg.get("physical_switch_risk_severity_scale_multiplier", 2.0)
        )
    if bool(model_cfg.get("physical_switch_risk_zero_init", False)):
        contract["risk_initialization"] = {
            "final_projection_weight": "exact_zero",
            "initial_probability": float(
                model_cfg.get("physical_switch_risk_initial_probability", 0.2)
            ),
        }
    if expert_input:
        contract.update(
            {
                "expert_input": True,
                "expert_components": list(PHYSICAL_SWITCH_COMPONENTS[:3]),
                "expert_heads": [
                    "coverage_gain",
                    "travel_cost_residual",
                    "communication_risk_residual",
                ],
                "expert_difference_order": "candidate_minus_keep",
                "expert_parameters_frozen": True,
                "expert_level_source": (
                    "canonical_checkpoint_sidecar"
                    if bool(
                        model_cfg.get(
                            "physical_switch_expert_sidecar_input", False
                        )
                    )
                    else "active_validated_heads"
                ),
                "learned_switch_components": list(PHYSICAL_SWITCH_COMPONENTS[3:]),
            }
        )
    return contract
