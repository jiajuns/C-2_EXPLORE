"""Build a label-only Path-AUC transition-shaped rank target.

This module never mutates the canonical teacher matrix.  It adds a frozen
one-percentage-point, row-centred transition-pocket fraction only on measured
active cells and emits an independent full-shape mask.  The result is an
explicit post-projection shaping target, not the canonical Path-AUC teacher:
opened pocket cells already contribute to rollout coverage, so the extra term
intentionally rewards that consequence again.  Optional replay noise is
derived from already stored per-replay M+ matrices and fixed-cell pocket
outcomes; it is deliberately not described as a full joint-table replay.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import torch

from graph_scorer.teacher.rank_noise import (
    EXACT_REPLAY_METHOD,
    enumerate_rank_pairs,
)


SCHEMA = "path_auc_transition_shaped_rank.v1"
MATRIX_KEY = "teacher_matrix_transition_privileged"
MASK_KEY = "teacher_matrix_transition_privileged_mask"
PROVENANCE_KEY = "transition_privileged_target_provenance"

CANONICAL_KEY = "teacher_matrix_mplus"
CANONICAL_MASK_KEY = "mplus_measured_mask"
FRACTION_KEY = "target_transition_pocket_open_fraction"
FRACTION_MASK_KEY = f"{FRACTION_KEY}_mask"
PAIR_MASK_KEY = "pair_label_mask"
GAIN_KEY = "target_local_unknown_to_known_gain"
GAIN_MASK_KEY = f"{GAIN_KEY}_mask"
AREA_KEY = "target_local_pocket_area_m2"

SCALE_PERCENTAGE_POINTS = 1.0
# ``teacher_matrix_mplus`` is serialized in Path-AUC percentage points.  A
# unit transition fraction therefore contributes one stored teacher unit
# (1.0 pp), not 0.01 teacher units.
SCALE_ABSOLUTE = 1.0
RANK_ALPHA = 0.05
RANK_QUANTILE = 0.95
RANK_METHOD = "path_auc_transition_shaped_fixed_cell_replay_v1"

RANK_INDICES_KEY = "transition_privileged_rank_pair_indices"
RANK_GAP_KEY = "transition_privileged_rank_pair_gap"
RANK_REPLAY_GAP_KEY = "transition_privileged_rank_replay_pair_gap"
RANK_MEASURED_MASK_KEY = "transition_privileged_rank_pair_measured_mask"
RANK_HALFWIDTH_KEY = "transition_privileged_rank_noise_halfwidth"
RANK_MASK_KEY = "transition_privileged_rank_pair_mask"
RANK_REPLAY_MATRIX_KEY = (
    "transition_privileged_rank_replay_teacher_matrix"
)
RANK_PROTOCOL_KEY = "transition_privileged_rank_replay_protocol"
RANK_PROTOCOL_HASH_KEY = "transition_privileged_rank_replay_protocol_hash"
RANK_EVIDENCE_HASH_KEY = "transition_privileged_rank_replay_evidence_hash"
RANK_STATUS_KEY = "transition_privileged_rank_evidence_status"
RANK_REASON_KEY = "transition_privileged_rank_unavailable_reason"

EXPECTED_SIDECAR_PROVENANCE = {
    "transition_pocket_sidecar_schema": "transition_pocket_consequence.v1",
    "transition_pocket_measurement_timing": (
        "branch_deadline_after_full_rollout"
    ),
    "transition_pocket_input_timing": "decision_time_hard_map_frozen",
    "transition_pocket_label_source": "branch_real_merged_map",
    "transition_pocket_semantic_input_used": False,
}

_REPLAY_REQUIRED_FIELDS = (
    "rank_replay_teacher_matrix_mplus",
    "rank_replay_repeat_count",
    "rank_replay_indices",
    "rank_replay_protocol",
    "rank_replay_protocol_hash",
    "rank_replay_evidence_hash",
    "rank_noise_epsilon_num",
    "rank_replay_seed",
    "rank_noise_evidence_status",
    "rank_noise_method",
    "selection_seed_panel_sha256",
    "pair_best_joint_action_index",
    "pair_outcome_component_names",
    "pair_outcome_aggregation_protocol",
    "pair_outcome_aggregation_protocol_hash",
    "pair_outcomes_by_seed",
    "pair_outcome_measured_by_seed",
    "transition_pocket_cells_sha256",
)


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(
        character in "0123456789abcdef" for character in text
    )


def _tensor_payload(value: torch.Tensor) -> Dict[str, Any]:
    tensor = value.detach().cpu()
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "values": tensor.tolist(),
    }


def _tensor_bit_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
    digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _bit_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.dtype != right.dtype or tuple(left.shape) != tuple(right.shape):
        return False
    left_bytes = left.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    right_bytes = right.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return torch.equal(left_bytes, right_bytes)


def _require_tensor(
    sample: Mapping[str, Any], key: str, *, source: str
) -> torch.Tensor:
    if key not in sample:
        raise KeyError(f"{source}: missing required field {key}")
    try:
        return torch.as_tensor(sample[key]).detach().cpu()
    except Exception as exc:
        raise TypeError(f"{source}: {key} is not tensor-like") from exc


def _real_matrix(
    sample: Mapping[str, Any], key: str, *, source: str
) -> torch.Tensor:
    value = _require_tensor(sample, key, source=source)
    if value.dim() != 2:
        raise ValueError(f"{source}: {key} must have shape [N,K]")
    if value.dtype == torch.bool or value.dtype.is_complex:
        raise TypeError(f"{source}: {key} must be a real numeric matrix")
    return value


def _bool_matrix(
    sample: Mapping[str, Any], key: str, *, source: str
) -> torch.Tensor:
    value = _require_tensor(sample, key, source=source)
    if value.dim() != 2 or value.dtype != torch.bool:
        raise TypeError(f"{source}: {key} must be a boolean [N,K] matrix")
    return value


def _validate_sidecar_provenance(
    sample: Mapping[str, Any], *, source: str
) -> None:
    if sample.get("transition_pocket_sidecar_enabled") is not True:
        raise ValueError(
            f"{source}: transition_pocket_sidecar_enabled must be true"
        )
    for key, expected in EXPECTED_SIDECAR_PROVENANCE.items():
        actual = sample.get(key)
        if actual != expected:
            raise ValueError(
                f"{source}: {key}={actual!r}; expected {expected!r}"
            )


def _validate_and_resolve_support(
    sample: Mapping[str, Any], *, source: str
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _validate_sidecar_provenance(sample, source=source)
    canonical = _real_matrix(sample, CANONICAL_KEY, source=source)
    if not canonical.dtype.is_floating_point:
        raise TypeError(f"{source}: {CANONICAL_KEY} must be floating point")
    canonical_mask = _bool_matrix(
        sample, CANONICAL_MASK_KEY, source=source
    )
    score_valid = _bool_matrix(sample, "score_valid_mask", source=source)
    if tuple(canonical_mask.shape) != tuple(canonical.shape) or tuple(
        score_valid.shape
    ) != tuple(canonical.shape):
        raise ValueError(
            f"{source}: canonical matrix and full-shape masks disagree"
        )

    fraction = _real_matrix(sample, FRACTION_KEY, source=source).to(
        dtype=torch.float64
    )
    fraction_mask = _bool_matrix(
        sample, FRACTION_MASK_KEY, source=source
    )
    pair_mask = _bool_matrix(sample, PAIR_MASK_KEY, source=source)
    gain = _real_matrix(sample, GAIN_KEY, source=source).to(
        dtype=torch.float64
    )
    gain_mask = _bool_matrix(sample, GAIN_MASK_KEY, source=source)
    area = _real_matrix(sample, AREA_KEY, source=source).to(
        dtype=torch.float64
    )
    active_shape = tuple(fraction.shape)
    for key, value in (
        (FRACTION_MASK_KEY, fraction_mask),
        (PAIR_MASK_KEY, pair_mask),
        (GAIN_KEY, gain),
        (GAIN_MASK_KEY, gain_mask),
        (AREA_KEY, area),
    ):
        if tuple(value.shape) != active_shape:
            raise ValueError(
                f"{source}: {key} shape {tuple(value.shape)} != {active_shape}"
            )
    num_robots, active_columns = active_shape
    if int(canonical.shape[0]) != num_robots or int(
        canonical.shape[1]
    ) < active_columns:
        raise ValueError(
            f"{source}: canonical matrix does not contain the active support"
        )
    if not torch.equal(fraction_mask, gain_mask):
        raise ValueError(
            f"{source}: transition gain/fraction masks must match"
        )
    if bool((fraction_mask & ~pair_mask).any()):
        raise ValueError(
            f"{source}: fraction mask exceeds {PAIR_MASK_KEY}"
        )

    eligible = fraction_mask & pair_mask
    full_mask = torch.zeros_like(canonical_mask)
    full_mask[:, :active_columns] = eligible
    if bool((full_mask & ~canonical_mask).any()):
        raise ValueError(
            f"{source}: transition support exceeds {CANONICAL_MASK_KEY}"
        )
    if bool((full_mask & ~score_valid).any()):
        raise ValueError(
            f"{source}: transition support exceeds score_valid_mask"
        )
    if not bool(torch.isfinite(fraction).all()):
        raise ValueError(f"{source}: {FRACTION_KEY} must be finite")
    if not bool(torch.isfinite(gain).all()) or not bool(
        torch.isfinite(area).all()
    ):
        raise ValueError(f"{source}: transition gain/area must be finite")
    if bool(
        ((fraction[eligible] < 0.0) | (fraction[eligible] > 1.0)).any()
    ):
        raise ValueError(
            f"{source}: measured transition fraction must lie in [0,1]"
        )
    if bool((gain[eligible] < 0.0).any()) or bool(
        (area[eligible] <= 0.0).any()
    ):
        raise ValueError(
            f"{source}: measured transition gain/area has invalid sign"
        )
    if bool(eligible.any()) and not torch.allclose(
        gain[eligible],
        area[eligible] * fraction[eligible],
        atol=1.0e-6,
        rtol=1.0e-6,
    ):
        raise ValueError(
            f"{source}: transition gain/area/fraction conservation failed"
        )
    if not bool(torch.isfinite(canonical[full_mask]).all()):
        raise ValueError(
            f"{source}: canonical matrix is non-finite on transition support"
        )
    return canonical, canonical_mask, fraction, eligible, full_mask


def _row_centered(
    values: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    if tuple(values.shape) != tuple(mask.shape):
        raise ValueError("row-centering values/mask shape mismatch")
    gate = mask.to(dtype=values.dtype)
    count = gate.sum(dim=1, keepdim=True).clamp_min(1.0)
    # Per-seed sidecars encode unmeasured cells as NaN.  Multiplication by a
    # zero gate would not remove them (NaN * 0 is NaN), so replace outside
    # support before the reduction.
    masked_values = torch.where(mask, values, torch.zeros_like(values))
    mean = masked_values.sum(dim=1, keepdim=True) / count
    return torch.where(mask, values - mean, torch.zeros_like(values))


def _build_matrix(
    canonical: torch.Tensor,
    fraction: torch.Tensor,
    eligible: torch.Tensor,
    full_mask: torch.Tensor,
    *,
    source: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    active_columns = int(fraction.shape[1])
    centered = _row_centered(fraction, eligible)
    result = canonical.clone()
    active = result[:, :active_columns]
    active[eligible] = active[eligible] + (
        SCALE_ABSOLUTE * centered[eligible]
    ).to(dtype=result.dtype)
    if not _bit_equal(result[~full_mask], canonical[~full_mask]):
        raise RuntimeError(
            f"{source}: privileged construction changed an unmeasured/private cell"
        )
    return result, centered


def _rank_replay_availability(
    sample: Mapping[str, Any], *, source: str
) -> Tuple[bool, str]:
    raw_count = sample.get("rank_replay_repeat_count")
    if raw_count is None:
        return False, "rank_replay_repeat_count_missing"
    if isinstance(raw_count, bool):
        raise ValueError(f"{source}: rank replay count cannot be boolean")
    replay_count = int(raw_count)
    if replay_count == 2 or replay_count < 1:
        raise ValueError(f"{source}: rank replay count must be 1 or at least 3")
    if replay_count < 3:
        return False, "rank_replay_requires_at_least_three_replays"
    missing = [key for key in _REPLAY_REQUIRED_FIELDS if key not in sample]
    if missing:
        return False, "missing_replay_fields:" + ",".join(sorted(missing))
    if sample.get("rank_noise_evidence_status") != "sufficient":
        return False, "canonical_rank_noise_evidence_not_sufficient"
    if sample.get("rank_noise_method") != EXACT_REPLAY_METHOD:
        return False, "canonical_rank_noise_method_not_exact_replay"
    return True, "available"


def _component_indices(names: Sequence[Any], *, source: str) -> Dict[str, int]:
    normalized = [str(name) for name in names]
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{source}: pair outcome component names are duplicated")
    required = (GAIN_KEY, AREA_KEY, FRACTION_KEY)
    missing = [name for name in required if name not in normalized]
    if missing:
        raise ValueError(
            f"{source}: per-seed transition outcomes miss {missing}"
        )
    return {name: normalized.index(name) for name in required}


def _build_replay_rank_fields(
    sample: Mapping[str, Any],
    *,
    matrix: torch.Tensor,
    fraction: torch.Tensor,
    eligible: torch.Tensor,
    delta_mask: torch.Tensor,
    source: str,
) -> Dict[str, Any]:
    replay_count = int(sample["rank_replay_repeat_count"])
    replay_indices = torch.as_tensor(
        sample["rank_replay_indices"], dtype=torch.long
    ).detach().cpu()
    if not torch.equal(
        replay_indices, torch.arange(replay_count, dtype=torch.long)
    ):
        raise ValueError(
            f"{source}: rank replay indices must be contiguous from zero"
        )
    canonical_protocol = sample["rank_replay_protocol"]
    if not isinstance(canonical_protocol, Mapping):
        raise TypeError(f"{source}: rank_replay_protocol must be a mapping")
    if (
        int(canonical_protocol.get("replay_count", -1)) != replay_count
        or list(canonical_protocol.get("replay_indices", ()))
        != replay_indices.tolist()
        or int(canonical_protocol.get("replay_seed", -1))
        != int(sample["rank_replay_seed"])
    ):
        raise ValueError(f"{source}: canonical rank replay protocol drifted")
    for key in (
        "rank_replay_protocol_hash",
        "rank_replay_evidence_hash",
        "selection_seed_panel_sha256",
        "pair_outcome_aggregation_protocol_hash",
        "transition_pocket_cells_sha256",
    ):
        if not _is_sha256(sample[key]):
            raise ValueError(f"{source}: {key} must be a lowercase SHA-256")
    aggregation = sample["pair_outcome_aggregation_protocol"]
    if not isinstance(aggregation, Mapping):
        raise TypeError(
            f"{source}: pair_outcome_aggregation_protocol must be a mapping"
        )
    if aggregation.get("continuous") != (
        "arithmetic_mean_over_selection_seed_panel"
    ) or aggregation.get("selection_seed_panel_sha256") != sample[
        "selection_seed_panel_sha256"
    ]:
        raise ValueError(
            f"{source}: pair outcome aggregation/replay alignment drifted"
        )
    replay_base = torch.as_tensor(
        sample["rank_replay_teacher_matrix_mplus"]
    ).detach().cpu()
    expected_replay_shape = (replay_count, *matrix.shape)
    if tuple(replay_base.shape) != expected_replay_shape:
        raise ValueError(
            f"{source}: replay M+ shape {tuple(replay_base.shape)} != "
            f"{expected_replay_shape}"
        )
    if not replay_base.dtype.is_floating_point:
        raise TypeError(f"{source}: replay M+ matrices must be floating point")
    pair_best = torch.as_tensor(
        sample["pair_best_joint_action_index"], dtype=torch.long
    ).detach().cpu()
    if tuple(pair_best.shape) != tuple(fraction.shape):
        raise ValueError(
            f"{source}: pair_best_joint_action_index must have shape [N,M]"
        )
    if bool((pair_best[eligible] < 0).any()):
        raise ValueError(
            f"{source}: measured transition cell lacks a central best action"
        )

    names = sample["pair_outcome_component_names"]
    if not isinstance(names, Sequence) or isinstance(names, (str, bytes)):
        raise TypeError(f"{source}: pair outcome component names must be a sequence")
    indices = _component_indices(names, source=source)
    by_seed = torch.as_tensor(
        sample["pair_outcomes_by_seed"], dtype=torch.float64
    ).detach().cpu()
    measured_by_seed = torch.as_tensor(
        sample["pair_outcome_measured_by_seed"], dtype=torch.bool
    ).detach().cpu()
    expected_prefix = (*fraction.shape, replay_count)
    if (
        by_seed.dim() != 4
        or tuple(by_seed.shape[:3]) != expected_prefix
        or tuple(measured_by_seed.shape) != tuple(by_seed.shape)
        or int(by_seed.shape[3]) != len(names)
    ):
        raise ValueError(
            f"{source}: per-seed pair outcome layout must be [N,M,R,C]"
        )
    component_masks = {
        name: measured_by_seed[..., index]
        for name, index in indices.items()
    }
    reference_mask = component_masks[FRACTION_KEY]
    if any(
        not torch.equal(reference_mask, component_masks[name])
        for name in (GAIN_KEY, AREA_KEY)
    ):
        raise ValueError(
            f"{source}: per-seed transition component masks must match"
        )
    if not torch.equal(reference_mask.all(dim=2), eligible):
        raise ValueError(
            f"{source}: central transition mask is not the all-replay support"
        )

    seed_gain = by_seed[..., indices[GAIN_KEY]]
    seed_area = by_seed[..., indices[AREA_KEY]]
    seed_fraction = by_seed[..., indices[FRACTION_KEY]]
    if bool(reference_mask.any()):
        if not bool(torch.isfinite(seed_gain[reference_mask]).all()) or not bool(
            torch.isfinite(seed_area[reference_mask]).all()
        ) or not bool(torch.isfinite(seed_fraction[reference_mask]).all()):
            raise ValueError(f"{source}: per-seed transition values are non-finite")
        if bool((seed_area[reference_mask] <= 0.0).any()) or bool(
            (
                (seed_fraction[reference_mask] < 0.0)
                | (seed_fraction[reference_mask] > 1.0)
            ).any()
        ):
            raise ValueError(f"{source}: per-seed transition values are invalid")
        if not torch.allclose(
            seed_gain[reference_mask],
            seed_area[reference_mask] * seed_fraction[reference_mask],
            atol=1.0e-9,
            rtol=1.0e-9,
        ):
            raise ValueError(
                f"{source}: per-seed gain/area/fraction conservation failed"
            )
        seed_mean = seed_fraction.mean(dim=2)
        if not torch.allclose(
            seed_mean[eligible],
            fraction[eligible],
            atol=1.0e-6,
            rtol=1.0e-6,
        ):
            raise ValueError(
                f"{source}: central fraction is not the replay arithmetic mean"
            )

    replay_matrix = replay_base.clone()
    active_columns = int(fraction.shape[1])
    for replay_index in range(replay_count):
        replay_fraction = seed_fraction[:, :, replay_index]
        centered = _row_centered(replay_fraction, eligible)
        active = replay_matrix[replay_index, :, :active_columns]
        active[eligible] = active[eligible] + (
            SCALE_ABSOLUTE * centered[eligible]
        ).to(dtype=replay_matrix.dtype)
        if not _bit_equal(
            replay_matrix[replay_index][~delta_mask],
            replay_base[replay_index][~delta_mask],
        ):
            raise RuntimeError(
                f"{source}: replay construction changed private/unmeasured cells"
            )

    # This supplemental target is measured-active-only.  Canonical private
    # and transition-unmeasured active cells remain bit-exact in the stored
    # matrix but are deliberately absent from its independent rank support.
    pair_indices = enumerate_rank_pairs(delta_mask)
    pair_count = int(pair_indices.shape[0])
    pair_gap = torch.empty((pair_count,), dtype=torch.float64)
    replay_pair_gap = torch.empty(
        (replay_count, pair_count), dtype=torch.float64
    )
    measured_pair_mask = torch.zeros((pair_count,), dtype=torch.bool)
    if pair_count:
        rows, left, right = pair_indices.unbind(dim=1)
        central = matrix.to(dtype=torch.float64)
        replay = replay_matrix.to(dtype=torch.float64)
        pair_gap = central[rows, left] - central[rows, right]
        replay_pair_gap = replay[:, rows, left] - replay[:, rows, right]
        measured_pair_mask = torch.isfinite(pair_gap) & torch.isfinite(
            replay_pair_gap
        ).all(dim=0)
    epsilon = float(sample["rank_noise_epsilon_num"])
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError(
            f"{source}: rank_noise_epsilon_num must be finite/non-negative"
        )
    halfwidth = torch.full(
        (pair_count,), epsilon, dtype=torch.float64
    )
    if bool(measured_pair_mask.any()):
        errors = (
            replay_pair_gap[:, measured_pair_mask]
            - pair_gap[measured_pair_mask].unsqueeze(0)
        ).abs()
        empirical = torch.quantile(
            errors,
            RANK_QUANTILE,
            dim=0,
            interpolation="linear",
        )
        halfwidth[measured_pair_mask] = torch.maximum(
            empirical,
            torch.full_like(empirical, epsilon),
        )
    pair_mask = measured_pair_mask & (pair_gap.abs() > halfwidth)

    protocol = {
        "schema": "path_auc_transition_shaped_rank_replay.v1",
        "method": RANK_METHOD,
        "canonical_matrix": CANONICAL_KEY,
        "supplemental_matrix": MATRIX_KEY,
        "scale_percentage_points": SCALE_PERCENTAGE_POINTS,
        "centering": "per_robot_measured_active_eligible_support",
        "alpha": RANK_ALPHA,
        "quantile": "torch_linear_q95",
        "epsilon_num": epsilon,
        "replay_seed": int(sample["rank_replay_seed"]),
        "replay_count": replay_count,
        "replay_indices": replay_indices.tolist(),
        "canonical_rank_method": str(sample["rank_noise_method"]),
        "canonical_rank_protocol_hash": sample.get(
            "rank_replay_protocol_hash"
        ),
        "canonical_rank_evidence_hash": sample[
            "rank_replay_evidence_hash"
        ],
        "selection_seed_panel_sha256": sample[
            "selection_seed_panel_sha256"
        ],
        "pair_outcome_aggregation_protocol_hash": sample[
            "pair_outcome_aggregation_protocol_hash"
        ],
        "transition_pocket_cells_sha256": sample[
            "transition_pocket_cells_sha256"
        ],
        "pair_best_joint_action_index_sha256": _tensor_bit_sha256(pair_best),
        "transition_outcome_source": "pair_outcomes_by_seed[N,M,R,C]",
        "projection_scope": (
            "stored_replay_mplus_plus_fixed_cell_transition_outcome;"
            "not_full_joint_table_privileged_reprojection"
        ),
        "objective_relation": "post_projection_shaping_not_pure_path_auc",
    }
    protocol_hash = _stable_hash(protocol)
    evidence_hash = _stable_hash(
        {
            "protocol_hash": protocol_hash,
            RANK_INDICES_KEY: _tensor_payload(pair_indices),
            RANK_GAP_KEY: _tensor_payload(pair_gap),
            RANK_REPLAY_GAP_KEY: _tensor_payload(replay_pair_gap),
            RANK_REPLAY_MATRIX_KEY: _tensor_payload(replay_matrix),
            RANK_HALFWIDTH_KEY: _tensor_payload(halfwidth),
            RANK_MASK_KEY: _tensor_payload(pair_mask),
            MATRIX_KEY: _tensor_payload(matrix),
            MASK_KEY: _tensor_payload(delta_mask),
        }
    )
    return {
        RANK_REPLAY_MATRIX_KEY: replay_matrix,
        RANK_INDICES_KEY: pair_indices,
        RANK_GAP_KEY: pair_gap,
        RANK_REPLAY_GAP_KEY: replay_pair_gap,
        RANK_MEASURED_MASK_KEY: measured_pair_mask,
        RANK_HALFWIDTH_KEY: halfwidth,
        RANK_MASK_KEY: pair_mask,
        RANK_PROTOCOL_KEY: protocol,
        RANK_PROTOCOL_HASH_KEY: protocol_hash,
        RANK_EVIDENCE_HASH_KEY: evidence_hash,
        RANK_STATUS_KEY: "sufficient",
        RANK_REASON_KEY: None,
        "transition_privileged_rank_measured_pair_count": int(
            measured_pair_mask.sum().item()
        ),
        "transition_privileged_rank_resolvable_pair_count": int(
            pair_mask.sum().item()
        ),
    }


def build_transition_privileged_target(
    sample: Mapping[str, Any], *, source: str = "<sample>"
) -> Dict[str, Any]:
    """Return supplemental fields without mutating ``sample``.

    The canonical M+ matrix remains the public teacher.  Consumers must opt in
    to ``teacher_matrix_transition_privileged`` explicitly; the provenance
    marks the target as teacher-only and forbidden as a student input.
    """

    if not isinstance(sample, Mapping):
        raise TypeError(f"{source}: sample must be a mapping")
    canonical, _canonical_mask, fraction, eligible, delta_mask = (
        _validate_and_resolve_support(sample, source=source)
    )
    target_mask = delta_mask.clone()
    canonical_hash_before = _tensor_bit_sha256(canonical)
    matrix, centered = _build_matrix(
        canonical,
        fraction,
        eligible,
        delta_mask,
        source=source,
    )
    canonical_hash_after = _tensor_bit_sha256(
        torch.as_tensor(sample[CANONICAL_KEY])
    )
    if canonical_hash_after != canonical_hash_before:
        raise RuntimeError(f"{source}: canonical teacher matrix was mutated")

    replay_available, replay_reason = _rank_replay_availability(
        sample, source=source
    )
    rank_fields: Dict[str, Any]
    if replay_available:
        rank_fields = _build_replay_rank_fields(
            sample,
            matrix=matrix,
            fraction=fraction,
            eligible=eligible,
            delta_mask=delta_mask,
            source=source,
        )
    else:
        rank_fields = {
            RANK_STATUS_KEY: "unavailable",
            RANK_REASON_KEY: replay_reason,
        }

    private_columns = int(matrix.shape[1] - fraction.shape[1])
    provenance = {
        "schema": SCHEMA,
        "formula": (
            "teacher_matrix_mplus_pp + 1.0_pp * "
            "row_center(target_transition_pocket_open_fraction)"
        ),
        "scale_percentage_points": SCALE_PERCENTAGE_POINTS,
        "scale_absolute": SCALE_ABSOLUTE,
        "centering": "per_robot_measured_active_eligible_support",
        "canonical_matrix_key": CANONICAL_KEY,
        "canonical_matrix_sha256": canonical_hash_before,
        "canonical_teacher_mutated": False,
        "output_matrix_key": MATRIX_KEY,
        "output_mask_key": MASK_KEY,
        "output_mask_semantics": "measured_transition_active_only",
        "eligible_active_delta_cell_count": int(delta_mask.sum().item()),
        "target_mask_cell_count": int(target_mask.sum().item()),
        "active_column_count": int(fraction.shape[1]),
        "private_column_count": private_columns,
        "only_measured_active_cells_may_change": True,
        "private_cells_bit_exact": True,
        "unmeasured_cells_bit_exact": True,
        "label_source": "branch_real_merged_map",
        "semantic_input_used_for_label": False,
        "student_uses_ground_truth": False,
        "student_input_allowed": False,
        "teacher_only_supplemental": True,
        "objective_relation": "post_projection_shaping_not_pure_path_auc",
        "coverage_overlap_disclosure": (
            "opened pocket cells already contribute to rollout Path-AUC; "
            "the supplemental term intentionally rewards them again"
        ),
        "fraction_normalization_disclosure": (
            "pocket opening is area-normalized and is not an additive "
            "decomposition of union coverage"
        ),
        "rank_evidence_status": rank_fields[RANK_STATUS_KEY],
        "rank_unavailable_reason": rank_fields[RANK_REASON_KEY],
        "rank_projection_scope": (
            None
            if not replay_available
            else rank_fields[RANK_PROTOCOL_KEY]["projection_scope"]
        ),
    }
    # Verify the mathematical centering before returning.  The stored matrix
    # can incur its canonical dtype's final rounding, but the float64 target
    # contribution itself must sum to zero on every eligible row.
    centered_row_sum = (
        centered * eligible.to(dtype=centered.dtype)
    ).sum(dim=1)
    if not torch.allclose(
        centered_row_sum,
        torch.zeros_like(centered_row_sum),
        atol=1.0e-12,
        rtol=0.0,
    ):
        raise RuntimeError(f"{source}: transition fraction was not row-centred")

    return {
        MATRIX_KEY: matrix,
        MASK_KEY: target_mask,
        PROVENANCE_KEY: provenance,
        "transition_privileged_target_schema": SCHEMA,
        "transition_privileged_canonical_teacher_mutated": False,
        "transition_privileged_label_source": "branch_real_merged_map",
        "transition_privileged_semantic_input_used": False,
        "transition_privileged_student_uses_ground_truth": False,
        **rank_fields,
    }


def _equal_payload(left: Any, right: Any) -> bool:
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return False
        return set(left) == set(right) and all(
            _equal_payload(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(
            right, (list, tuple)
        ):
            return False
        return len(left) == len(right) and all(
            _equal_payload(a, b) for a, b in zip(left, right)
        )
    try:
        left_tensor = torch.as_tensor(left)
        right_tensor = torch.as_tensor(right)
    except Exception:
        return left == right
    if left_tensor.dtype != right_tensor.dtype or tuple(
        left_tensor.shape
    ) != tuple(right_tensor.shape):
        return False
    return _bit_equal(left_tensor, right_tensor)


def validate_transition_privileged_target(
    sample: Mapping[str, Any], *, source: str = "<sample>"
) -> Dict[str, Any]:
    """Independently rebuild and verify one materialized supplemental target."""

    marker_keys = {
        MATRIX_KEY,
        MASK_KEY,
        PROVENANCE_KEY,
        "transition_privileged_target_schema",
    }
    present = marker_keys.intersection(sample)
    if not present:
        raise KeyError(f"{source}: transition-shaped target is absent")
    if present != marker_keys:
        raise KeyError(
            f"{source}: transition-shaped target is incomplete; missing "
            f"{sorted(marker_keys - present)}"
        )
    expected = build_transition_privileged_target(sample, source=source)
    missing = sorted(set(expected) - set(sample))
    if missing:
        raise KeyError(
            f"{source}: transition-shaped target is incomplete; missing {missing}"
        )
    for key, value in expected.items():
        if not _equal_payload(sample[key], value):
            raise ValueError(
                f"{source}: transition-shaped target field failed "
                f"independent recomputation: {key}"
            )
    return {
        "schema": SCHEMA,
        "rank_evidence_status": expected[RANK_STATUS_KEY],
        "target_mask_cells": int(
            torch.as_tensor(expected[MASK_KEY], dtype=torch.bool).sum().item()
        ),
        "rank_measured_pairs": int(
            expected.get("transition_privileged_rank_measured_pair_count", 0)
        ),
        "rank_resolvable_pairs": int(
            expected.get("transition_privileged_rank_resolvable_pair_count", 0)
        ),
        "canonical_teacher_mutated": False,
        "pure_path_auc_claim_allowed": False,
    }


build_transition_privileged_teacher_target = build_transition_privileged_target


__all__ = [
    "MATRIX_KEY",
    "MASK_KEY",
    "PROVENANCE_KEY",
    "RANK_GAP_KEY",
    "RANK_HALFWIDTH_KEY",
    "RANK_INDICES_KEY",
    "RANK_MASK_KEY",
    "RANK_MEASURED_MASK_KEY",
    "RANK_REPLAY_GAP_KEY",
    "RANK_REPLAY_MATRIX_KEY",
    "RANK_STATUS_KEY",
    "SCALE_ABSOLUTE",
    "SCALE_PERCENTAGE_POINTS",
    "SCHEMA",
    "build_transition_privileged_target",
    "build_transition_privileged_teacher_target",
    "validate_transition_privileged_target",
]
