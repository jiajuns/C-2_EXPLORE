"""Pair-specific rank-noise calibration from exact joint-table replays.

The calibration contract deliberately starts from ``[A,R]`` branch returns.
For every replay index it projects the complete joint table again before any
pair gap is formed.  Bootstrapping or taking quantiles from an already
max-projected cell would underestimate noise whenever the maximizing action
changes between replays.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from typing import Any, Mapping, Optional, Sequence

import torch

from graph_scorer.teacher.joint_projection import project_joint_table


EXACT_REPLAY_METHOD = "deterministic_exact_joint_branch_replay_v1"
EXACT_REPLAY_PROTOCOL_VERSION = 1
EXACT_REPLAY_MIN_REPEATS = 3
EXACT_REPLAY_ALPHA = 0.05
EXACT_REPLAY_QUANTILE = "torch_linear"

_TARGET_FIELDS = {
    "mplus": ("teacher_matrix_mplus", "mplus_measured_mask"),
    "mminus": ("teacher_matrix_mminus", "mminus_measured_mask"),
    "advantage": ("teacher_matrix_advantage", "advantage_measured_mask"),
}


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _tensor_payload(value: torch.Tensor) -> Mapping[str, Any]:
    tensor = value.detach().cpu()
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "values": tensor.tolist(),
    }


def exact_rank_epsilon_num(train_return_iqr: float) -> float:
    """Frozen numerical floor from section 6.1."""

    iqr = float(train_return_iqr)
    if not math.isfinite(iqr) or iqr < 0.0:
        raise ValueError("train_return_iqr must be finite and non-negative")
    return 1.0e-6 * max(1.0, iqr)


def enumerate_rank_pairs(score_valid_mask: Any) -> torch.Tensor:
    """Enumerate each unordered legal pair in deterministic row-major order."""

    valid = torch.as_tensor(score_valid_mask, dtype=torch.bool).detach().cpu()
    if valid.dim() != 2:
        raise ValueError("score_valid_mask must have shape [N,K]")
    pairs: list[list[int]] = []
    for robot_idx in range(int(valid.shape[0])):
        columns = torch.nonzero(valid[robot_idx], as_tuple=False).flatten().tolist()
        pairs.extend(
            [robot_idx, int(left), int(right)]
            for left, right in itertools.combinations(columns, 2)
        )
    if not pairs:
        return torch.empty((0, 3), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long)


def calibrate_exact_replay_rank_noise(
    joint_action_columns: Any,
    joint_returns_by_replay: Any,
    *,
    score_valid_mask: Any,
    active_column_count: int,
    private_column_semantic: Sequence[str],
    physical_target_ids: Sequence[Optional[str]],
    target_matrix: str,
    train_return_iqr: float,
    replay_seed: int,
    alpha: float = EXACT_REPLAY_ALPHA,
    return_tie_tolerance: float = 0.0,
    allow_noop: bool = True,
    require_at_least_one_action: bool = False,
    expected_joint_action_hash: Optional[str] = None,
) -> dict[str, Any]:
    """Recompute exact targets per replay and derive pair-specific noise.

    ``joint_returns_by_replay`` must be ``[A,R]``.  Its columns are complete
    replays: every joint branch appears exactly once at every replay index.
    The central teacher table is projected from the per-action replay mean.
    """

    target = str(target_matrix).strip().lower()
    if target not in _TARGET_FIELDS:
        raise ValueError("target_matrix must be mplus, mminus, or advantage")
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be finite and strictly between 0 and 1")

    returns_by_replay = torch.as_tensor(
        joint_returns_by_replay, dtype=torch.float64
    ).detach().cpu()
    if returns_by_replay.dim() != 2:
        raise ValueError("joint_returns_by_replay must have shape [A,R]")
    action_count, replay_count = map(int, returns_by_replay.shape)
    if replay_count < EXACT_REPLAY_MIN_REPEATS:
        raise ValueError(
            "deterministic exact rank calibration requires at least 3 replays"
        )
    if not bool(torch.isfinite(returns_by_replay).all()):
        raise ValueError("joint_returns_by_replay must be finite")
    actions = torch.as_tensor(
        joint_action_columns, dtype=torch.long
    ).detach().cpu()
    if actions.dim() != 2 or int(actions.shape[0]) != action_count:
        raise ValueError(
            "joint_action_columns and joint_returns_by_replay disagree on A"
        )

    epsilon_num = exact_rank_epsilon_num(train_return_iqr)
    central_returns = returns_by_replay.mean(dim=1)
    projection_kwargs = {
        "score_valid_mask": score_valid_mask,
        "active_column_count": int(active_column_count),
        "private_column_semantic": private_column_semantic,
        "physical_target_ids": physical_target_ids,
        "return_tie_tolerance": float(return_tie_tolerance),
        "allow_noop": bool(allow_noop),
        "require_at_least_one_action": bool(require_at_least_one_action),
    }
    central = project_joint_table(
        actions, central_returns, **projection_kwargs
    ).as_dict()
    action_hash = str(central["joint_action_hash"])
    if expected_joint_action_hash is not None and action_hash != str(
        expected_joint_action_hash
    ):
        raise ValueError(
            "joint action hash disagrees with expected_joint_action_hash"
        )

    replay_projections = [
        project_joint_table(
            actions, returns_by_replay[:, replay_idx], **projection_kwargs
        ).as_dict()
        for replay_idx in range(replay_count)
    ]
    replay_mplus = torch.stack(
        [item["teacher_matrix_mplus"] for item in replay_projections], dim=0
    )
    replay_mminus = torch.stack(
        [item["teacher_matrix_mminus"] for item in replay_projections], dim=0
    )
    replay_advantage = torch.stack(
        [item["teacher_matrix_advantage"] for item in replay_projections], dim=0
    )

    matrix_key, measured_key = _TARGET_FIELDS[target]
    central_matrix = torch.as_tensor(central[matrix_key], dtype=torch.float64)
    measured = torch.as_tensor(central[measured_key], dtype=torch.bool)
    replay_matrix_by_target = {
        "mplus": replay_mplus,
        "mminus": replay_mminus,
        "advantage": replay_advantage,
    }
    replay_matrix = replay_matrix_by_target[target]
    pair_indices = enumerate_rank_pairs(score_valid_mask)
    pair_count = int(pair_indices.shape[0])
    pair_gap = torch.full((pair_count,), float("nan"), dtype=torch.float64)
    replay_pair_gap = torch.full(
        (replay_count, pair_count), float("nan"), dtype=torch.float64
    )
    halfwidth = torch.full(
        (pair_count,), float(epsilon_num), dtype=torch.float64
    )
    measured_pair_mask = torch.zeros((pair_count,), dtype=torch.bool)
    if pair_count:
        rows, left, right = pair_indices.unbind(dim=1)
        measured_pair_mask = measured[rows, left] & measured[rows, right]
        pair_gap = central_matrix[rows, left] - central_matrix[rows, right]
        replay_pair_gap = (
            replay_matrix[:, rows, left] - replay_matrix[:, rows, right]
        )
        finite_replays = torch.isfinite(replay_pair_gap).all(dim=0)
        measured_pair_mask &= torch.isfinite(pair_gap) & finite_replays
        if bool(measured_pair_mask.any()):
            error = (
                replay_pair_gap[:, measured_pair_mask]
                - pair_gap[measured_pair_mask].view(1, -1)
            ).abs()
            empirical = torch.quantile(
                error, 1.0 - alpha, dim=0, interpolation="linear"
            )
            halfwidth[measured_pair_mask] = torch.maximum(
                empirical,
                torch.full_like(empirical, float(epsilon_num)),
            )
    # The mask is deliberately the final eligibility mask, not merely a valid
    # cell mask.  Losses still repeat the strict gap check defensively.
    pair_mask = measured_pair_mask & (pair_gap.abs() > halfwidth)

    protocol_payload = {
        "protocol_version": EXACT_REPLAY_PROTOCOL_VERSION,
        "method": EXACT_REPLAY_METHOD,
        "joint_action_hash": action_hash,
        "target_matrix": target,
        "alpha": alpha,
        "quantile": EXACT_REPLAY_QUANTILE,
        "epsilon_num_formula": "1e-6*max(1,IQR_train(R))",
        "train_return_iqr": float(train_return_iqr),
        "epsilon_num": float(epsilon_num),
        "replay_seed": int(replay_seed),
        "replay_count": replay_count,
        "replay_indices": list(range(replay_count)),
        "replay_axis": "joint_returns_by_replay[A,replay_index]",
        "projection_order": "recompute_full_projection_then_pair_gap",
        "branch_isolation": "fresh_env_same_snapshot_same_joint_branch",
    }
    protocol_hash = _stable_hash(protocol_payload)
    evidence_hash = _stable_hash(
        {
            "protocol_hash": protocol_hash,
            "joint_action_columns": _tensor_payload(actions),
            "joint_returns_by_replay": _tensor_payload(returns_by_replay),
            "rank_pair_indices": _tensor_payload(pair_indices),
            "rank_pair_gap": _tensor_payload(pair_gap),
            "rank_replay_pair_gap": _tensor_payload(replay_pair_gap),
            "rank_noise_halfwidth": _tensor_payload(halfwidth),
            "rank_pair_mask": _tensor_payload(pair_mask),
        }
    )
    return {
        "joint_returns": central_returns,
        "joint_returns_by_replay": returns_by_replay,
        "rank_replay_teacher_matrix_mplus": replay_mplus,
        "rank_replay_teacher_matrix_mminus": replay_mminus,
        "rank_replay_teacher_matrix_advantage": replay_advantage,
        "rank_pair_indices": pair_indices,
        "rank_pair_gap": pair_gap,
        "rank_replay_pair_gap": replay_pair_gap,
        "rank_pair_measured_mask": measured_pair_mask,
        "rank_noise_halfwidth": halfwidth,
        "rank_pair_mask": pair_mask,
        "rank_noise_target_matrix": target,
        "rank_noise_method": EXACT_REPLAY_METHOD,
        "rank_noise_alpha": alpha,
        "rank_noise_quantile": EXACT_REPLAY_QUANTILE,
        "rank_noise_train_return_iqr": float(train_return_iqr),
        "rank_noise_epsilon_num": float(epsilon_num),
        "rank_replay_seed": int(replay_seed),
        "rank_replay_repeat_count": replay_count,
        "rank_replay_indices": torch.arange(replay_count, dtype=torch.long),
        "rank_replay_protocol": protocol_payload,
        "rank_replay_protocol_hash": protocol_hash,
        "rank_replay_evidence_hash": evidence_hash,
        "rank_noise_evidence_status": "sufficient",
        "rank_resolvable_pair_count": int(pair_mask.sum().item()),
        "rank_measured_pair_count": int(measured_pair_mask.sum().item()),
        "rank_replay_central_projection": central,
    }


__all__ = [
    "EXACT_REPLAY_ALPHA",
    "EXACT_REPLAY_METHOD",
    "EXACT_REPLAY_MIN_REPEATS",
    "calibrate_exact_replay_rank_noise",
    "enumerate_rank_pairs",
    "exact_rank_epsilon_num",
]
