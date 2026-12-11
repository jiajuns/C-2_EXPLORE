"""Pure joint-table reprojection for transition-pocket consequences.

The collector records one transition-pocket outcome for every selected public
``(robot, frontier)`` edge of every exact joint action and selection replay.
This module first aggregates those edge outcomes at the *joint-action* level,
then invokes the existing exact replay calibration.  Consequently every
replay is projected from a complete ``[joint_action]`` return table before any
row-wise pair gap is formed.

Two scale-free diagnostic targets are supported:

``total_gain``
    Sum of selected public-pocket unknown-to-known area in square metres.

``area_weighted_fraction``
    ``total_gain / selected_pocket_area`` with an explicit zero value when a
    joint action selects no public pocket.  This is the area-weighted mean of
    the selected pocket open fractions.

These are supplemental teacher-only diagnostics.  They neither add a Path-AUC
bonus nor mutate any canonical teacher field.  Because the v1 sidecar stores
per-edge scalars rather than cell identities, ``total_gain`` is deliberately
described as *pair-pocket multiplicity area*: overlapping pockets can count
the same map cell more than once.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Mapping, Sequence

import torch

from graph_scorer.teacher.joint_projection import project_joint_table
from graph_scorer.teacher.rank_noise import (
    EXACT_REPLAY_METHOD,
    calibrate_exact_replay_rank_noise,
)


SCHEMA = "transition_joint_reprojection.v1"
BUNDLE_SCHEMA = "transition_joint_reprojection_bundle.v1"
JOINT_TABLE_SCHEMA = "transition_pocket_joint_outcomes.v1"

TARGET_TOTAL_GAIN = "total_gain"
TARGET_AREA_WEIGHTED_FRACTION = "area_weighted_fraction"
TARGET_KINDS = (
    TARGET_TOTAL_GAIN,
    TARGET_AREA_WEIGHTED_FRACTION,
)

GAIN_COMPONENT = "target_local_unknown_to_known_gain"
AREA_COMPONENT = "target_local_pocket_area_m2"
FRACTION_COMPONENT = "target_transition_pocket_open_fraction"
JOINT_COMPONENTS = (
    GAIN_COMPONENT,
    AREA_COMPONENT,
    FRACTION_COMPONENT,
)

_PROTECTED_CANONICAL_FIELDS = (
    "joint_returns",
    "joint_returns_by_seed",
    "joint_return_components",
    "joint_return_components_by_seed",
    "teacher_matrix_mplus",
    "teacher_matrix_mminus",
    "teacher_matrix_advantage",
    "canonical_best_action_index",
    "canonical_best_assignment",
    "rank_pair_indices",
    "rank_pair_gap",
    "rank_replay_pair_gap",
    "rank_noise_halfwidth",
    "rank_pair_mask",
    "joint_transition_pocket_outcomes_by_seed",
    "joint_transition_pocket_measured_by_seed",
    "joint_transition_pocket_active_pair_mask",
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


def _tensor_bit_sha256(value: Any) -> str:
    tensor = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _hashable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return {
            "kind": "tensor",
            "sha256": _tensor_bit_sha256(value),
        }
    if isinstance(value, Mapping):
        return {
            str(key): _hashable(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_hashable(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0.0 else "-Infinity"
        return float(value)
    try:
        tensor = torch.as_tensor(value)
    except Exception:
        return repr(value)
    return {
        "kind": "tensor",
        "sha256": _tensor_bit_sha256(tensor),
    }


def _value_sha256(value: Any) -> str:
    return _canonical_sha256(_hashable(value))


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(
        character in "0123456789abcdef" for character in text
    )


def _require_fields(
    sample: Mapping[str, Any], names: Sequence[str], *, source: str
) -> None:
    missing = sorted(name for name in names if name not in sample)
    if missing:
        raise KeyError(f"{source}: missing required fields {missing}")


def _assert_tensor_equal(
    left: Any,
    right: Any,
    *,
    key: str,
    source: str,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> None:
    left_tensor = torch.as_tensor(left).detach().cpu()
    right_tensor = torch.as_tensor(right).detach().cpu()
    if left_tensor.dtype != right_tensor.dtype or tuple(
        left_tensor.shape
    ) != tuple(right_tensor.shape):
        raise ValueError(f"{source}: {key} dtype/shape drifted")
    if left_tensor.dtype.is_floating_point:
        equal = torch.allclose(
            left_tensor,
            right_tensor,
            atol=float(atol),
            rtol=float(rtol),
            equal_nan=True,
        )
    else:
        equal = torch.equal(left_tensor, right_tensor)
    if not bool(equal):
        raise ValueError(f"{source}: {key} failed exact recomputation")


def _protected_hashes(
    sample: Mapping[str, Any], *, source: str
) -> Dict[str, str]:
    _require_fields(sample, _PROTECTED_CANONICAL_FIELDS, source=source)
    return {
        name: _value_sha256(sample[name])
        for name in _PROTECTED_CANONICAL_FIELDS
    }


def _validate_exact_path_auc_contract(
    sample: Mapping[str, Any], *, source: str
) -> Dict[str, Any]:
    required = (
        "pair_label_mask",
        "score_valid_mask",
        "joint_action_columns",
        "joint_action_hash",
        "joint_table_complete",
        "joint_allow_noop",
        "joint_require_at_least_one_action",
        "physical_target_id",
        "private_column_semantic",
        "return_tie_tolerance",
        "joint_return_objective",
        "joint_return_formula_id",
        "joint_return_component_names",
        "joint_returns",
        "joint_returns_by_seed",
        "joint_return_components",
        "joint_return_components_by_seed",
        "rank_noise_target_matrix",
        "rank_noise_method",
        "rank_noise_alpha",
        "rank_noise_train_return_iqr",
        "rank_noise_evidence_status",
        "rank_replay_seed",
        "rank_replay_repeat_count",
        "selection_seed_panel_sha256",
    )
    _require_fields(sample, required, source=source)
    if sample.get("teacher_label_exact_or_sampled") != "exact":
        raise ValueError(f"{source}: exact joint teacher sample is required")
    if sample["joint_table_complete"] is not True:
        raise ValueError(f"{source}: complete joint action table is required")
    if sample["joint_return_objective"] != "rollout_path_auc" or sample[
        "joint_return_formula_id"
    ] != "deadline_team_union_coverage_auc_path_v1":
        raise ValueError(f"{source}: exact rollout_path_auc objective is required")
    expected_return_components = [
        "coverage_auc_path_pp",
        "final_union_coverage",
        "team_path_m",
        "active_count",
    ]
    if [str(value) for value in sample["joint_return_component_names"]] != (
        expected_return_components
    ):
        raise ValueError(f"{source}: Path-AUC return component contract drifted")
    if sample["rank_noise_evidence_status"] != "sufficient" or sample[
        "rank_noise_method"
    ] != EXACT_REPLAY_METHOD:
        raise ValueError(f"{source}: sufficient exact replay rank evidence is required")
    if str(sample["rank_noise_target_matrix"]).lower() != "mplus":
        raise ValueError(f"{source}: canonical rank target must be mplus")
    replay_count = int(sample["rank_replay_repeat_count"])
    if replay_count < 3:
        raise ValueError(f"{source}: at least three selection replays are required")
    if not _is_sha256(sample["selection_seed_panel_sha256"]):
        raise ValueError(f"{source}: selection_seed_panel_sha256 must be SHA-256")

    pair_mask = torch.as_tensor(
        sample["pair_label_mask"], dtype=torch.bool
    ).detach().cpu()
    score_mask = torch.as_tensor(
        sample["score_valid_mask"], dtype=torch.bool
    ).detach().cpu()
    actions = torch.as_tensor(
        sample["joint_action_columns"], dtype=torch.long
    ).detach().cpu()
    if pair_mask.dim() != 2:
        raise ValueError(f"{source}: pair_label_mask must have shape [N,M]")
    num_robots, active_columns = map(int, pair_mask.shape)
    if tuple(score_mask.shape) != (
        num_robots,
        active_columns + num_robots,
    ):
        raise ValueError(f"{source}: score_valid_mask must have shape [N,M+N]")
    if actions.dim() != 2 or int(actions.shape[1]) != num_robots:
        raise ValueError(f"{source}: joint_action_columns must have shape [A,N]")
    action_count = int(actions.shape[0])

    returns_by_replay = torch.as_tensor(
        sample["joint_returns_by_seed"], dtype=torch.float64
    ).detach().cpu()
    components_by_replay = torch.as_tensor(
        sample["joint_return_components_by_seed"], dtype=torch.float64
    ).detach().cpu()
    central_returns = torch.as_tensor(
        sample["joint_returns"], dtype=torch.float64
    ).detach().cpu()
    central_components = torch.as_tensor(
        sample["joint_return_components"], dtype=torch.float64
    ).detach().cpu()
    if tuple(returns_by_replay.shape) != (action_count, replay_count):
        raise ValueError(f"{source}: joint_returns_by_seed must have shape [A,R]")
    if tuple(components_by_replay.shape) != (action_count, replay_count, 4):
        raise ValueError(
            f"{source}: joint_return_components_by_seed must have shape [A,R,4]"
        )
    if tuple(central_returns.shape) != (action_count,) or tuple(
        central_components.shape
    ) != (action_count, 4):
        raise ValueError(f"{source}: central joint return layout drifted")
    if not bool(torch.isfinite(returns_by_replay).all()) or not bool(
        torch.isfinite(components_by_replay).all()
    ):
        raise ValueError(f"{source}: canonical replay returns must be finite")
    if not torch.equal(returns_by_replay, components_by_replay[..., 0]):
        raise ValueError(f"{source}: Path-AUC replay return/component drifted")
    if not torch.equal(returns_by_replay.mean(dim=1), central_returns):
        raise ValueError(f"{source}: canonical joint return is not the replay mean")
    if not torch.equal(
        components_by_replay.mean(dim=1), central_components
    ):
        raise ValueError(f"{source}: canonical joint components are not replay means")

    projection_kwargs = {
        "score_valid_mask": score_mask,
        "active_column_count": active_columns,
        "private_column_semantic": sample["private_column_semantic"],
        "physical_target_ids": sample["physical_target_id"],
        "return_tie_tolerance": float(sample["return_tie_tolerance"]),
        "allow_noop": bool(sample["joint_allow_noop"]),
        "require_at_least_one_action": bool(
            sample["joint_require_at_least_one_action"]
        ),
    }
    canonical_projection = project_joint_table(
        actions,
        central_returns,
        **projection_kwargs,
    ).as_dict()
    for key in (
        "teacher_matrix_mplus",
        "teacher_matrix_mminus",
        "teacher_matrix_advantage",
        "canonical_best_assignment",
    ):
        _assert_tensor_equal(
            sample[key],
            canonical_projection[key],
            key=f"canonical.{key}",
            source=source,
        )
    if int(sample["canonical_best_action_index"]) != int(
        canonical_projection["canonical_best_action_index"]
    ):
        raise ValueError(f"{source}: canonical best action index drifted")
    if str(sample["joint_action_hash"]) != str(
        canonical_projection["joint_action_hash"]
    ):
        raise ValueError(f"{source}: joint action hash is not reproducible")

    canonical_rank = calibrate_exact_replay_rank_noise(
        actions,
        returns_by_replay,
        target_matrix="mplus",
        train_return_iqr=float(sample["rank_noise_train_return_iqr"]),
        replay_seed=int(sample["rank_replay_seed"]),
        alpha=float(sample["rank_noise_alpha"]),
        expected_joint_action_hash=str(sample["joint_action_hash"]),
        **projection_kwargs,
    )
    for key in (
        "rank_pair_indices",
        "rank_pair_gap",
        "rank_replay_pair_gap",
        "rank_noise_halfwidth",
        "rank_pair_mask",
    ):
        _assert_tensor_equal(
            sample[key],
            canonical_rank[key],
            key=f"canonical.{key}",
            source=source,
        )

    active_count = torch.zeros(
        (action_count,), dtype=torch.long
    )
    for action_index in range(action_count):
        for robot_index in range(num_robots):
            column = int(actions[action_index, robot_index].item())
            if column < active_columns:
                if not bool(pair_mask[robot_index, column]):
                    raise ValueError(
                        f"{source}: joint action selects an invalid public pair"
                    )
                active_count[action_index] += 1
    expected_active_count = active_count.to(dtype=torch.float64).view(-1, 1)
    if not torch.equal(
        components_by_replay[..., 3],
        expected_active_count.expand(-1, replay_count),
    ):
        raise ValueError(f"{source}: active_count component disagrees with actions")

    return {
        "actions": actions,
        "pair_mask": pair_mask,
        "score_mask": score_mask,
        "num_robots": num_robots,
        "active_columns": active_columns,
        "action_count": action_count,
        "replay_count": replay_count,
        "projection_kwargs": projection_kwargs,
    }


def _validate_and_aggregate_transition_table(
    sample: Mapping[str, Any],
    contract: Mapping[str, Any],
    *,
    source: str,
) -> Dict[str, torch.Tensor]:
    required = (
        "transition_pocket_sidecar_enabled",
        "transition_pocket_sidecar_required",
        "transition_pocket_cells_sha256",
        "joint_transition_pocket_table_schema",
        "joint_transition_pocket_component_names",
        "joint_transition_pocket_outcomes_by_seed",
        "joint_transition_pocket_measured_by_seed",
        "joint_transition_pocket_active_pair_mask",
        "joint_transition_pocket_table_provenance",
        "joint_transition_pocket_table_sha256",
    )
    _require_fields(sample, required, source=source)
    if sample["transition_pocket_sidecar_enabled"] is not True or sample[
        "transition_pocket_sidecar_required"
    ] is not True:
        raise ValueError(
            f"{source}: reprojection requires the fail-closed required sidecar"
        )
    if not _is_sha256(sample["transition_pocket_cells_sha256"]):
        raise ValueError(f"{source}: transition pocket cells hash must be SHA-256")
    if sample["joint_transition_pocket_table_schema"] != JOINT_TABLE_SCHEMA:
        raise ValueError(f"{source}: transition joint-table schema drifted")
    names = [
        str(value)
        for value in sample["joint_transition_pocket_component_names"]
    ]
    if names != list(JOINT_COMPONENTS):
        raise ValueError(f"{source}: transition joint component order drifted")

    action_count = int(contract["action_count"])
    num_robots = int(contract["num_robots"])
    active_columns = int(contract["active_columns"])
    replay_count = int(contract["replay_count"])
    actions = torch.as_tensor(contract["actions"], dtype=torch.long)
    pair_mask = torch.as_tensor(contract["pair_mask"], dtype=torch.bool)
    outcomes = torch.as_tensor(
        sample["joint_transition_pocket_outcomes_by_seed"],
        dtype=torch.float64,
    ).detach().cpu()
    measured = torch.as_tensor(
        sample["joint_transition_pocket_measured_by_seed"],
        dtype=torch.bool,
    ).detach().cpu()
    active = torch.as_tensor(
        sample["joint_transition_pocket_active_pair_mask"],
        dtype=torch.bool,
    ).detach().cpu()
    expected_outcome_shape = (
        action_count,
        num_robots,
        active_columns,
        replay_count,
        len(JOINT_COMPONENTS),
    )
    if tuple(outcomes.shape) != expected_outcome_shape or tuple(
        measured.shape
    ) != expected_outcome_shape:
        raise ValueError(
            f"{source}: transition outcomes must have shape {expected_outcome_shape}"
        )
    if tuple(active.shape) != (
        action_count,
        num_robots,
        active_columns,
    ):
        raise ValueError(f"{source}: transition active support shape drifted")

    expected_active = torch.zeros_like(active)
    for action_index in range(action_count):
        for robot_index in range(num_robots):
            column = int(actions[action_index, robot_index].item())
            if column < active_columns:
                if not bool(pair_mask[robot_index, column]):
                    raise ValueError(
                        f"{source}: action references an unlabeled public pair"
                    )
                expected_active[action_index, robot_index, column] = True
    if not torch.equal(active, expected_active):
        raise ValueError(f"{source}: transition active support is not reproducible")

    # A complete action-level return cannot be reconstructed from a partial
    # edge table.  The v1 collector leaves empty pockets unmeasured; such a
    # sample is intentionally rejected rather than silently treating a missing
    # measurement as zero.  A later schema can add an explicit empty-pocket
    # mask if those actions need to be retained.
    expected_measured = active.unsqueeze(-1).unsqueeze(-1).expand_as(measured)
    if not torch.equal(measured, expected_measured):
        raise ValueError(
            f"{source}: every selected public pair must be measured for every replay"
        )
    if not bool(torch.isfinite(outcomes[measured]).all()):
        raise ValueError(f"{source}: measured transition outcomes must be finite")
    if bool((~measured).any()) and not bool(
        torch.isnan(outcomes[~measured]).all()
    ):
        raise ValueError(f"{source}: unmeasured transition outcomes must be NaN")

    gain = outcomes[..., 0]
    area = outcomes[..., 1]
    fraction = outcomes[..., 2]
    support = measured[..., 0]
    if bool((gain[support] < 0.0).any()) or bool(
        (area[support] <= 0.0).any()
    ) or bool(
        ((fraction[support] < 0.0) | (fraction[support] > 1.0)).any()
    ):
        raise ValueError(f"{source}: transition values violate their ranges")
    if not torch.allclose(
        gain[support],
        area[support] * fraction[support],
        atol=1.0e-9,
        rtol=1.0e-9,
    ):
        raise ValueError(f"{source}: transition gain/area/fraction conservation failed")

    # Pocket membership is frozen at decision time.  Its area must therefore
    # be invariant to teammate action and selection replay for a fixed pair.
    for robot_index, frontier_index in torch.nonzero(
        pair_mask, as_tuple=False
    ).tolist():
        pair_support = support[:, robot_index, frontier_index, :]
        values = area[:, robot_index, frontier_index, :][pair_support]
        if values.numel() == 0:
            raise ValueError(
                f"{source}: legal pair {robot_index},{frontier_index} has no joint support"
            )
        if not torch.equal(values, values[0].expand_as(values)):
            raise ValueError(
                f"{source}: frozen pocket area changed across action/replay"
            )

    provenance = sample["joint_transition_pocket_table_provenance"]
    if not isinstance(provenance, Mapping):
        raise TypeError(f"{source}: joint transition provenance must be a mapping")
    expected_provenance = {
        "schema": JOINT_TABLE_SCHEMA,
        "axes": [
            "joint_action",
            "robot",
            "frontier",
            "selection_replay",
            "component",
        ],
        "component_names": list(JOINT_COMPONENTS),
        "joint_action_hash": sample["joint_action_hash"],
        "joint_action_count": action_count,
        "selection_replay_count": replay_count,
        "selection_seed_panel_sha256": sample["selection_seed_panel_sha256"],
        "transition_pocket_cells_sha256": sample[
            "transition_pocket_cells_sha256"
        ],
        "measurement_timing": "branch_deadline_after_full_rollout",
        "label_source": "branch_real_merged_map",
        "semantic_input_used": False,
        "student_input_allowed": False,
        "raw_per_replay_values": True,
        "joint_action_table_complete": True,
        "canonical_teacher_mutated": False,
    }
    if dict(provenance) != expected_provenance:
        raise ValueError(f"{source}: joint transition provenance drifted")
    table_hash_payload = {
        "provenance": expected_provenance,
        "outcomes_shape": list(outcomes.shape),
        "outcomes_nan_filled_zero": torch.nan_to_num(
            outcomes, nan=0.0, posinf=0.0, neginf=0.0
        ).tolist(),
        "measured": measured.tolist(),
        "active_pair_mask": active.tolist(),
    }
    expected_table_hash = _canonical_sha256(table_hash_payload)
    if sample["joint_transition_pocket_table_sha256"] != expected_table_hash:
        raise ValueError(f"{source}: joint transition table hash is not reproducible")

    selected = active.unsqueeze(-1)
    selected_gain = torch.where(selected, gain, torch.zeros_like(gain))
    selected_area = torch.where(selected, area, torch.zeros_like(area))
    total_gain = selected_gain.sum(dim=(1, 2))
    total_area = selected_area.sum(dim=(1, 2))
    weighted_fraction = torch.where(
        total_area > 0.0,
        total_gain / total_area.clamp_min(torch.finfo(torch.float64).tiny),
        torch.zeros_like(total_gain),
    )
    if not bool(torch.isfinite(total_gain).all()) or not bool(
        torch.isfinite(total_area).all()
    ) or not bool(torch.isfinite(weighted_fraction).all()):
        raise RuntimeError(f"{source}: action-level transition aggregation is non-finite")
    if bool((weighted_fraction < 0.0).any()) or bool(
        (weighted_fraction > 1.0 + 1.0e-12).any()
    ):
        raise RuntimeError(f"{source}: weighted transition fraction is outside [0,1]")
    if not torch.allclose(
        total_gain,
        total_area * weighted_fraction,
        atol=1.0e-9,
        rtol=1.0e-9,
    ):
        raise RuntimeError(f"{source}: action-level transition conservation failed")

    return {
        "joint_total_gain_m2_by_replay": total_gain,
        "joint_selected_pocket_area_m2_by_replay": total_area,
        "joint_area_weighted_open_fraction_by_replay": weighted_fraction,
        "joint_public_active_count": active.sum(dim=(1, 2)),
    }


def _target_formula(target_kind: str) -> str:
    if target_kind == TARGET_TOTAL_GAIN:
        return "sum_selected_public_pair_unknown_to_known_gain_m2"
    if target_kind == TARGET_AREA_WEIGHTED_FRACTION:
        return "sum_selected_public_pair_gain_m2/sum_selected_public_pair_pocket_area_m2"
    raise ValueError(f"unsupported transition reprojection target {target_kind!r}")


def _target_values(
    action_level: Mapping[str, torch.Tensor], target_kind: str
) -> torch.Tensor:
    if target_kind == TARGET_TOTAL_GAIN:
        return action_level["joint_total_gain_m2_by_replay"]
    if target_kind == TARGET_AREA_WEIGHTED_FRACTION:
        return action_level["joint_area_weighted_open_fraction_by_replay"]
    raise ValueError(f"unsupported transition reprojection target {target_kind!r}")


def _build_one_reprojection(
    sample: Mapping[str, Any],
    contract: Mapping[str, Any],
    action_level: Mapping[str, torch.Tensor],
    *,
    target_kind: str,
    train_return_iqr: float,
    source: str,
) -> Dict[str, Any]:
    if target_kind not in TARGET_KINDS:
        raise ValueError(f"{source}: unsupported target kind {target_kind!r}")
    frozen_iqr = float(train_return_iqr)
    if not math.isfinite(frozen_iqr) or frozen_iqr < 0.0:
        raise ValueError(f"{source}: target train_return_iqr must be finite/non-negative")
    values_by_replay = _target_values(action_level, target_kind).clone()
    calibration = calibrate_exact_replay_rank_noise(
        contract["actions"],
        values_by_replay,
        target_matrix="mplus",
        train_return_iqr=frozen_iqr,
        replay_seed=int(sample["rank_replay_seed"]),
        alpha=float(sample["rank_noise_alpha"]),
        expected_joint_action_hash=str(sample["joint_action_hash"]),
        **contract["projection_kwargs"],
    )
    central_projection = dict(calibration.pop("rank_replay_central_projection"))
    central_values = values_by_replay.mean(dim=1)
    _assert_tensor_equal(
        calibration["joint_returns"],
        central_values,
        key=f"{target_kind}.joint_returns",
        source=source,
    )
    _assert_tensor_equal(
        calibration["joint_returns_by_replay"],
        values_by_replay,
        key=f"{target_kind}.joint_returns_by_replay",
        source=source,
    )

    unit = "m2_pair_pocket_multiplicity" if target_kind == TARGET_TOTAL_GAIN else "fraction"
    provenance = {
        "schema": SCHEMA,
        "target_kind": target_kind,
        "formula": _target_formula(target_kind),
        "target_unit": unit,
        "input_joint_table_schema": JOINT_TABLE_SCHEMA,
        "input_joint_table_sha256": sample[
            "joint_transition_pocket_table_sha256"
        ],
        "joint_action_hash": sample["joint_action_hash"],
        "canonical_joint_returns_sha256": _tensor_bit_sha256(
            sample["joint_returns"]
        ),
        "canonical_teacher_matrix_mplus_sha256": _tensor_bit_sha256(
            sample["teacher_matrix_mplus"]
        ),
        "selection_seed_panel_sha256": sample[
            "selection_seed_panel_sha256"
        ],
        "selection_replay_count": int(contract["replay_count"]),
        "aggregation_order": (
            "selected_public_pairs_to_joint_action_per_replay;"
            "replay_mean_to_central;full_joint_projection"
        ),
        "rank_projection_order": "recompute_full_projection_then_pair_gap",
        "rank_target_matrix": "mplus",
        "rank_method": EXACT_REPLAY_METHOD,
        "rank_alpha": float(sample["rank_noise_alpha"]),
        "target_train_return_iqr": frozen_iqr,
        "target_train_return_iqr_source": "caller_frozen_source_split",
        "zero_public_pocket_policy": "zero_joint_consequence",
        "private_column_contribution": 0.0,
        "path_auc_bonus_added": False,
        "lambda_selected": False,
        "teacher_only_supplemental": True,
        "student_input_allowed": False,
        "semantic_input_used_for_label": False,
        "canonical_teacher_mutated": False,
        "pair_pocket_overlap_deduplicated": False,
        "overlap_disclosure": (
            "v1 stores scalar pair outcomes; overlapping selected pockets are "
            "summed with multiplicity and exact Path-AUC overlap is unavailable"
        ),
    }
    evidence = {
        "provenance": provenance,
        "joint_target_by_replay_sha256": _tensor_bit_sha256(values_by_replay),
        "joint_target_sha256": _tensor_bit_sha256(central_values),
        "teacher_matrix_mplus_sha256": _tensor_bit_sha256(
            central_projection["teacher_matrix_mplus"]
        ),
        "teacher_matrix_mminus_sha256": _tensor_bit_sha256(
            central_projection["teacher_matrix_mminus"]
        ),
        "teacher_matrix_advantage_sha256": _tensor_bit_sha256(
            central_projection["teacher_matrix_advantage"]
        ),
        "mplus_measured_mask_sha256": _tensor_bit_sha256(
            central_projection["mplus_measured_mask"]
        ),
        "canonical_best_assignment_sha256": _tensor_bit_sha256(
            central_projection["canonical_best_assignment"]
        ),
        "canonical_best_action_index": int(
            central_projection["canonical_best_action_index"]
        ),
        "rank_replay_teacher_matrix_mplus_sha256": _tensor_bit_sha256(
            calibration["rank_replay_teacher_matrix_mplus"]
        ),
        "rank_replay_teacher_matrix_mminus_sha256": _tensor_bit_sha256(
            calibration["rank_replay_teacher_matrix_mminus"]
        ),
        "rank_replay_teacher_matrix_advantage_sha256": _tensor_bit_sha256(
            calibration["rank_replay_teacher_matrix_advantage"]
        ),
        "rank_pair_indices_sha256": _tensor_bit_sha256(
            calibration["rank_pair_indices"]
        ),
        "rank_pair_gap_sha256": _tensor_bit_sha256(
            calibration["rank_pair_gap"]
        ),
        "rank_replay_pair_gap_sha256": _tensor_bit_sha256(
            calibration["rank_replay_pair_gap"]
        ),
        "rank_noise_halfwidth_sha256": _tensor_bit_sha256(
            calibration["rank_noise_halfwidth"]
        ),
        "rank_pair_measured_mask_sha256": _tensor_bit_sha256(
            calibration["rank_pair_measured_mask"]
        ),
        "rank_pair_mask_sha256": _tensor_bit_sha256(
            calibration["rank_pair_mask"]
        ),
        "rank_replay_protocol_hash": calibration[
            "rank_replay_protocol_hash"
        ],
        "rank_replay_evidence_hash": calibration[
            "rank_replay_evidence_hash"
        ],
    }
    reprojection_sha256 = _canonical_sha256(evidence)
    return {
        "schema": SCHEMA,
        "target_kind": target_kind,
        "joint_target_by_replay": values_by_replay,
        "joint_target": central_values,
        "central_projection": central_projection,
        "rank_calibration": calibration,
        "provenance": provenance,
        "evidence": evidence,
        "reprojection_sha256": reprojection_sha256,
    }


def build_transition_joint_reprojection(
    sample: Mapping[str, Any],
    *,
    target_kind: str,
    train_return_iqr: float,
    source: str = "<sample>",
) -> Dict[str, Any]:
    """Build one pure joint consequence target without mutating ``sample``."""

    if not isinstance(sample, Mapping):
        raise TypeError(f"{source}: sample must be a mapping")
    before = _protected_hashes(sample, source=source)
    contract = _validate_exact_path_auc_contract(sample, source=source)
    action_level = _validate_and_aggregate_transition_table(
        sample, contract, source=source
    )
    result = _build_one_reprojection(
        sample,
        contract,
        action_level,
        target_kind=str(target_kind),
        train_return_iqr=float(train_return_iqr),
        source=source,
    )
    after = _protected_hashes(sample, source=source)
    if after != before:
        raise RuntimeError(f"{source}: canonical teacher payload was mutated")
    result["canonical_field_sha256"] = before
    result["canonical_bundle_sha256"] = _canonical_sha256(before)
    result["canonical_teacher_mutated"] = False
    return result


def aggregate_transition_joint_consequences(
    sample: Mapping[str, Any],
    *,
    source: str = "<sample>",
) -> Dict[str, torch.Tensor]:
    """Validate and return action/replay consequences without calibrating rank.

    Audit scripts use this first pass on source scenes to freeze one central
    action-return IQR per target.  Development scenes must not participate in
    that calculation.
    """

    if not isinstance(sample, Mapping):
        raise TypeError(f"{source}: sample must be a mapping")
    before = _protected_hashes(sample, source=source)
    contract = _validate_exact_path_auc_contract(sample, source=source)
    action_level = _validate_and_aggregate_transition_table(
        sample, contract, source=source
    )
    after = _protected_hashes(sample, source=source)
    if after != before:
        raise RuntimeError(f"{source}: canonical teacher payload was mutated")
    return {
        key: value.clone()
        for key, value in action_level.items()
    }


def build_transition_joint_reprojections(
    sample: Mapping[str, Any],
    *,
    train_return_iqr_by_target: Mapping[str, float],
    source: str = "<sample>",
) -> Dict[str, Any]:
    """Build both frozen pure targets from one validated exact joint table."""

    if not isinstance(sample, Mapping):
        raise TypeError(f"{source}: sample must be a mapping")
    if not isinstance(train_return_iqr_by_target, Mapping):
        raise TypeError(f"{source}: train_return_iqr_by_target must be a mapping")
    missing_iqr = [
        target for target in TARGET_KINDS if target not in train_return_iqr_by_target
    ]
    extra_iqr = sorted(set(train_return_iqr_by_target) - set(TARGET_KINDS))
    if missing_iqr or extra_iqr:
        raise ValueError(
            f"{source}: target IQR keys must equal {list(TARGET_KINDS)}; "
            f"missing={missing_iqr} extra={extra_iqr}"
        )

    before = _protected_hashes(sample, source=source)
    contract = _validate_exact_path_auc_contract(sample, source=source)
    action_level = _validate_and_aggregate_transition_table(
        sample, contract, source=source
    )
    reprojections = {
        target: _build_one_reprojection(
            sample,
            contract,
            action_level,
            target_kind=target,
            train_return_iqr=float(train_return_iqr_by_target[target]),
            source=source,
        )
        for target in TARGET_KINDS
    }
    after = _protected_hashes(sample, source=source)
    if after != before:
        raise RuntimeError(f"{source}: canonical teacher payload was mutated")

    action_level_hashes = {
        key: _tensor_bit_sha256(value)
        for key, value in action_level.items()
    }
    bundle_provenance = {
        "schema": BUNDLE_SCHEMA,
        "target_kinds": list(TARGET_KINDS),
        "input_joint_table_sha256": sample[
            "joint_transition_pocket_table_sha256"
        ],
        "joint_action_hash": sample["joint_action_hash"],
        "selection_seed_panel_sha256": sample[
            "selection_seed_panel_sha256"
        ],
        "canonical_bundle_sha256": _canonical_sha256(before),
        "canonical_teacher_mutated": False,
        "path_auc_bonus_added": False,
        "lambda_selected": False,
    }
    bundle_hash = _canonical_sha256(
        {
            "provenance": bundle_provenance,
            "action_level_hashes": action_level_hashes,
            "target_reprojection_sha256": {
                target: reprojections[target]["reprojection_sha256"]
                for target in TARGET_KINDS
            },
        }
    )
    return {
        "schema": BUNDLE_SCHEMA,
        "action_level": action_level,
        "reprojections": reprojections,
        "canonical_field_sha256": before,
        "canonical_teacher_mutated": False,
        "provenance": bundle_provenance,
        "bundle_sha256": bundle_hash,
    }


def reproject_transition_joint_targets(
    sample: Mapping[str, Any],
    *,
    train_return_iqr_by_target: Mapping[str, float],
    source: str = "<sample>",
) -> Dict[str, Any]:
    """Compatibility-named public entry point for source/dev audit scripts."""

    return build_transition_joint_reprojections(
        sample,
        train_return_iqr_by_target=train_return_iqr_by_target,
        source=source,
    )


__all__ = [
    "BUNDLE_SCHEMA",
    "JOINT_TABLE_SCHEMA",
    "SCHEMA",
    "TARGET_AREA_WEIGHTED_FRACTION",
    "TARGET_KINDS",
    "TARGET_TOTAL_GAIN",
    "aggregate_transition_joint_consequences",
    "build_transition_joint_reprojection",
    "build_transition_joint_reprojections",
    "reproject_transition_joint_targets",
]
