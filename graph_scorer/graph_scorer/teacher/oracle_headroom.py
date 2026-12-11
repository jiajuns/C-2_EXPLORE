"""Privileged oracle helpers for rollout headroom diagnosis.

The helpers in this module never mutate the live rollout environment.  Every
counterfactual is evaluated in an independently forked environment and closed
before returning.  Existing scorer behavior is deliberately left untouched;
the rollout harness opts into these helpers only for explicit oracle scorers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from graph_scorer.assignment import solve_assignment
from graph_scorer.teacher.mpc_teacher import (
    FrontierCandidate,
    enumerate_joint_actions,
)
from graph_scorer.teacher.team_choice_sampler import (
    TeamChoiceTeacherConfig,
    TeamChoiceTeacherSampler,
)
from graph_scorer.teacher.utility_teacher import (
    DEFAULT_TEACHER_WEIGHTS,
    build_teacher_scores,
)


ORACLE_WEIGHT_SEARCH_DIMENSIONS = (
    "w_gain",
    "w_remain",
    "w_comm_quality",
    "w_comm_risk",
)

# The live one-step rollout labeler does not currently attach comm/resource
# matrices to the teacher label dictionary.  Keep these dimensions in the
# preregistered candidate vectors for provenance, but report them as inactive
# instead of pretending that they influence the score.
INACTIVE_LIVE_WEIGHT_DIMENSIONS = (
    "w_comm_quality",
    "w_comm_risk",
    "w_battery_drain",
    "w_compute_cost",
)


@dataclass
class IndependentTeacherLabels:
    labels: Dict[str, torch.Tensor]
    label_mask: torch.Tensor


@dataclass
class OracleScoreResult:
    scores: torch.Tensor
    debug: Dict[str, Any]


def fixed_assignment_branch_isolation_audit(
    env: Any,
    *,
    target_map: Mapping[str, Optional[Tuple[float, float]]],
) -> Dict[str, Any]:
    """Verify that an intervening branch cannot change a fixed action outcome."""

    main_before = env.get_visualization_state()
    direct = env.fork()
    try:
        direct.step_targets(dict(target_map))
        direct_after = direct.get_visualization_state()
    finally:
        direct.close()

    probe = env.fork()
    try:
        # The exact counterfactual is irrelevant: any branch step must be
        # observationally pure with respect to the live root.
        probe.step_targets(dict(target_map))
    finally:
        probe.close()

    after_probe = env.fork()
    try:
        after_probe.step_targets(dict(target_map))
        probed_after = after_probe.get_visualization_state()
    finally:
        after_probe.close()
    main_after = env.get_visualization_state()

    checks = {
        "fixed_assignment_coverage_equal": _snapshot_scalar_equal(
            direct_after,
            probed_after,
            "coverage_rate",
        ),
        "fixed_assignment_true_coverage_equal": _snapshot_scalar_equal(
            direct_after,
            probed_after,
            "true_coverage_rate",
        ),
        "fixed_assignment_map_equal": np.array_equal(
            np.asarray(direct_after.get("global_map")),
            np.asarray(probed_after.get("global_map")),
        ),
        "fixed_assignment_positions_equal": _positions_equal(
            direct_after.get("robot_positions", {}),
            probed_after.get("robot_positions", {}),
        ),
        "main_coverage_unchanged": _snapshot_scalar_equal(
            main_before,
            main_after,
            "coverage_rate",
        ),
        "main_map_unchanged": np.array_equal(
            np.asarray(main_before.get("global_map")),
            np.asarray(main_after.get("global_map")),
        ),
        "main_positions_unchanged": _positions_equal(
            main_before.get("robot_positions", {}),
            main_after.get("robot_positions", {}),
        ),
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
    }


def generate_weight_candidates(
    count: int,
    *,
    seed: int,
) -> list[Dict[str, float]]:
    """Generate a deterministic, bounded candidate set around teacher defaults."""

    count = int(count)
    if count < 1 or count > 256:
        raise ValueError(f"oracle weight candidate count must be in [1, 256], got {count}")
    base = {key: float(value) for key, value in DEFAULT_TEACHER_WEIGHTS.items()}
    candidates: list[Dict[str, float]] = [dict(base)]
    seen = {_weight_key(base)}

    # Axis probes are deterministic and make the small default set useful even
    # before random samples are added.
    for dimension in ORACLE_WEIGHT_SEARCH_DIMENSIONS:
        for scale in (0.0, 0.5, 2.0):
            candidate = dict(base)
            candidate[dimension] = float(base[dimension]) * float(scale)
            key = _weight_key(candidate)
            if key not in seen:
                candidates.append(candidate)
                seen.add(key)
            if len(candidates) >= count:
                return candidates[:count]

    rng = random.Random(int(seed))
    while len(candidates) < count:
        candidate = dict(base)
        for dimension in ORACLE_WEIGHT_SEARCH_DIMENSIONS:
            # Log-normal perturbation stays non-negative and is clipped to a
            # broad but finite range around the declared teacher weight.
            scale = min(4.0, max(0.0, math.exp(rng.gauss(0.0, 0.75))))
            candidate[dimension] = float(base[dimension]) * float(scale)
        key = _weight_key(candidate)
        if key in seen:
            continue
        candidates.append(candidate)
        seen.add(key)
    return candidates


def collect_independent_teacher_labels(
    env: Any,
    labeler: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
    frontier_mask: torch.Tensor,
    *,
    max_candidates_per_robot: int = 12,
    gain_key: str = "future_coverage_gain",
) -> IndependentTeacherLabels:
    """Collect the exact isolated one-step pair labels used by the O1 teacher."""

    measure_pocket = gain_key == "target_local_unknown_to_known_gain"
    frontiers = list(getattr(env, "selected_frontiers", []) or [])[:num_frontiers]
    labels = labeler.init_label_tensors(len(robot_names), num_frontiers)
    label_mask = torch.zeros((len(robot_names), num_frontiers), dtype=torch.bool)
    before_snapshot = env.get_visualization_state()
    if not hasattr(env, "fork"):
        raise RuntimeError("privileged oracle evaluation requires an isolated env.fork()")

    for robot_idx, robot_name in enumerate(robot_names):
        pos = np.asarray(env.robot_positions_dict.get(robot_name))[:2]
        candidates = [
            frontier_idx
            for frontier_idx in range(len(frontiers))
            if bool(frontier_mask[robot_idx, frontier_idx])
        ]
        if len(candidates) > int(max_candidates_per_robot):
            candidates.sort(
                key=lambda frontier_idx: (
                    pos[0] - frontiers[frontier_idx].centroid.x
                )
                ** 2
                + (
                    pos[1] - frontiers[frontier_idx].centroid.y
                )
                ** 2
            )
            candidates = candidates[: int(max_candidates_per_robot)]

        for frontier_idx in candidates:
            target_xy = (
                float(frontiers[frontier_idx].centroid.x),
                float(frontiers[frontier_idx].centroid.y),
            )
            branch = env.fork()
            try:
                pocket_cells = None
                pocket_known_before = 0
                if measure_pocket:
                    try:
                        pocket_cells = branch.frontier_pocket_cells(target_xy)
                        pocket_known_before = branch.pocket_known_count(pocket_cells)
                    except Exception:
                        pocket_cells = None
                target_map = {name: None for name in robot_names}
                target_map[robot_name] = target_xy
                branch.step_targets(target_map)
                after_snapshot = branch.get_visualization_state()
                pair = labeler.label_pair_from_snapshots(
                    before_snapshot,
                    after_snapshot,
                    robot_name,
                    target_xy,
                )
                if measure_pocket and pocket_cells is not None:
                    cell_area = float(branch.map_cell_area_m2)
                    opened = max(
                        0,
                        branch.pocket_known_count(pocket_cells)
                        - pocket_known_before,
                    )
                    pair["target_local_unknown_to_known_gain"] = (
                        float(opened) * cell_area
                    )
                    pair["target_local_pocket_area_m2"] = (
                        float(pocket_cells.shape[0]) * cell_area
                    )
                    pair["target_local_unknown_to_known_gain_mask"] = True
                for key, value in pair.items():
                    if key in labels:
                        labels[key][robot_idx, frontier_idx] = value
                label_mask[robot_idx, frontier_idx] = True
            finally:
                branch.close()
    return IndependentTeacherLabels(labels=labels, label_mask=label_mask)


def adaptive_weight_oracle_scores(
    env: Any,
    *,
    robot_names: Sequence[str],
    labels: Mapping[str, torch.Tensor],
    label_mask: torch.Tensor,
    weight_candidates: Sequence[Mapping[str, float]],
    gain_key: str,
    norm_mode: str,
) -> OracleScoreResult:
    """Choose the candidate weights with the best realized one-step true gain."""

    if not weight_candidates:
        raise ValueError("adaptive weight oracle requires at least one weight candidate")
    assignment_cache: Dict[Tuple[int, ...], float] = {}
    candidate_records: list[Dict[str, Any]] = []
    best_index = 0
    best_gain = float("-inf")
    best_scores: Optional[torch.Tensor] = None
    best_assignment: Optional[Tuple[int, ...]] = None

    for index, weights in enumerate(weight_candidates):
        scores = build_teacher_scores(
            dict(labels),
            weights=dict(weights),
            valid_mask=label_mask,
            gain_key=gain_key,
            norm_mode=norm_mode,
        )
        assignment = _assignment_tuple(scores, label_mask)
        realized_gain = assignment_cache.get(assignment)
        if realized_gain is None:
            realized_gain = _realized_assignment_true_gain(
                env,
                robot_names=robot_names,
                assignment=assignment,
            )
            assignment_cache[assignment] = float(realized_gain)
        candidate_records.append(
            {
                "weight_index": int(index),
                "assignment": [int(value) for value in assignment],
                "realized_true_coverage_gain": float(realized_gain),
            }
        )
        if float(realized_gain) > best_gain:
            best_index = int(index)
            best_gain = float(realized_gain)
            best_scores = scores
            best_assignment = assignment

    assert best_scores is not None
    assert best_assignment is not None
    return OracleScoreResult(
        scores=best_scores,
        debug={
            "oracle_kind": "adaptive_weights_per_step",
            "selected_weight_index": int(best_index),
            "selected_weights": {
                key: float(value)
                for key, value in weight_candidates[best_index].items()
            },
            "selected_realized_true_coverage_gain": float(best_gain),
            "selected_assignment": [int(value) for value in best_assignment],
            "unique_assignment_count": int(len(assignment_cache)),
            "candidate_records": candidate_records,
            "inactive_weight_dimensions": list(INACTIVE_LIVE_WEIGHT_DIMENSIONS),
        },
    )


def fixed_weight_oracle_scores(
    *,
    labels: Mapping[str, torch.Tensor],
    label_mask: torch.Tensor,
    weight_candidates: Sequence[Mapping[str, float]],
    weight_index: int,
    gain_key: str,
    norm_mode: str,
) -> OracleScoreResult:
    weight_index = int(weight_index)
    if weight_index < 0 or weight_index >= len(weight_candidates):
        raise ValueError(
            f"oracle fixed weight index {weight_index} is outside "
            f"[0, {len(weight_candidates) - 1}]"
        )
    weights = dict(weight_candidates[weight_index])
    scores = build_teacher_scores(
        dict(labels),
        weights=weights,
        valid_mask=label_mask,
        gain_key=gain_key,
        norm_mode=norm_mode,
    )
    assignment = _assignment_tuple(scores, label_mask)
    return OracleScoreResult(
        scores=scores,
        debug={
            "oracle_kind": "adaptive_weights_fixed_global_candidate",
            "selected_weight_index": int(weight_index),
            "selected_weights": {
                key: float(value) for key, value in weights.items()
            },
            "selected_assignment": [int(value) for value in assignment],
            "inactive_weight_dimensions": list(INACTIVE_LIVE_WEIGHT_DIMENSIONS),
        },
    )


def joint_oracle_scores(
    env: Any,
    *,
    labeler: Any,
    robot_names: Sequence[str],
    valid_mask: torch.Tensor,
    shortlist: int,
    max_root_joint_actions: int,
    seed: int,
) -> OracleScoreResult:
    """Run the existing one-step team-choice oracle on isolated live forks."""

    candidates = select_frontier_candidates(
        env,
        robot_names=robot_names,
        valid_mask=valid_mask,
        shortlist=shortlist,
    )
    sampler = TeamChoiceTeacherSampler(
        robot_names=robot_names,
        labeler=labeler,
        env_builder=lambda _prefix: env.fork(),
        step_fn=lambda branch_env, target_map: branch_env.step_targets(target_map),
        config=TeamChoiceTeacherConfig(
            execute_repeat=1,
            enforce_unique_frontiers=True,
            max_root_joint_actions=int(max_root_joint_actions),
            random_seed=int(seed),
        ),
    )
    result = sampler.plan(
        valid_mask=valid_mask,
        current_candidates=candidates,
    )
    planned_action: Dict[str, Optional[FrontierCandidate]] = {}
    for robot_name in robot_names:
        selected = int(result.execution_frontier_indices.get(robot_name, -1))
        planned_action[robot_name] = next(
            (
                candidate
                for candidate in candidates.get(robot_name, ())
                if int(candidate.frontier_index) == selected
            ),
            None,
        )
    # TeamChoice.plan() already selected its joint execution assignment.  Encode
    # that exact action and let the shared decoder reproduce it; feeding the
    # pair-conditioned score matrix to a second Hungarian solve can otherwise
    # synthesize a different combination that TeamChoice never selected.
    encoded = _encode_action_as_scores(
        planned_action,
        valid_mask=valid_mask,
        robot_names=robot_names,
    )
    return OracleScoreResult(
        scores=encoded,
        debug={
            "oracle_kind": "joint_one_step",
            "robot_count": int(len(robot_names)),
            "shortlist": int(shortlist),
            "selected_assignment": {
                str(name): int(index)
                for name, index in result.execution_frontier_indices.items()
            },
            **dict(result.debug),
        },
    )


def hstep_oracle_scores(
    env: Any,
    *,
    labeler: Any,
    robot_names: Sequence[str],
    valid_mask: torch.Tensor,
    horizon: int,
    beam_width: int,
    shortlist: int,
    gain_key: str,
    norm_mode: str,
    discount: float = 1.0,
) -> OracleScoreResult:
    """Two-step rolling oracle with fixed O1 labels, weights, and independence.

    Only the horizon assumption is relaxed: root and future actions are scored
    with the unchanged default teacher scalarization.  The best first action
    is encoded as a score matrix and still passes through the shared decoder.
    """

    if int(horizon) != 2:
        raise ValueError("the registered oracle_hstep implementation requires horizon=2")
    beam_width = max(1, int(beam_width))
    shortlist = max(1, int(shortlist))
    root = _state_action_space(
        env,
        labeler=labeler,
        robot_names=robot_names,
        valid_mask=valid_mask,
        shortlist=shortlist,
        gain_key=gain_key,
        norm_mode=norm_mode,
    )
    if not root.actions:
        return OracleScoreResult(
            scores=root.scores,
            debug={
                "oracle_kind": "hstep_fixed_teacher",
                "horizon": 2,
                "beam_width": beam_width,
                "shortlist": shortlist,
                "root_joint_action_count": 0,
                "beam_action_count": 0,
            },
        )

    ranked_root = sorted(
        root.actions,
        key=lambda action: _joint_score(root.scores, action, robot_names),
        reverse=True,
    )
    beam_actions = ranked_root[:beam_width]
    best_total = float("-inf")
    best_first = beam_actions[0]
    branch_records: list[Dict[str, Any]] = []

    for first_action in beam_actions:
        first_score = _joint_score(root.scores, first_action, robot_names)
        branch = env.fork()
        try:
            branch.step_targets(_target_map(first_action, robot_names))
            future_frontiers = list(getattr(branch, "selected_frontiers", []) or [])
            if future_frontiers:
                future_valid = _valid_mask_from_env(
                    branch,
                    robot_names=robot_names,
                    num_frontiers=len(future_frontiers),
                )
                future = _state_action_space(
                    branch,
                    labeler=labeler,
                    robot_names=robot_names,
                    valid_mask=future_valid,
                    shortlist=shortlist,
                    gain_key=gain_key,
                    norm_mode=norm_mode,
                )
                second_score = (
                    max(
                        _joint_score(future.scores, action, robot_names)
                        for action in future.actions
                    )
                    if future.actions
                    else 0.0
                )
                future_action_count = len(future.actions)
            else:
                second_score = 0.0
                future_action_count = 0
        finally:
            branch.close()
        total = float(first_score + float(discount) * second_score)
        branch_records.append(
            {
                "first_assignment": _jsonable_action(first_action, robot_names),
                "first_score": float(first_score),
                "best_second_score": float(second_score),
                "total_score": float(total),
                "future_joint_action_count": int(future_action_count),
            }
        )
        if total > best_total:
            best_total = total
            best_first = first_action

    encoded = _encode_action_as_scores(
        best_first,
        valid_mask=valid_mask,
        robot_names=robot_names,
    )
    return OracleScoreResult(
        scores=encoded,
        debug={
            "oracle_kind": "hstep_fixed_teacher",
            "horizon": 2,
            "beam_width": int(beam_width),
            "shortlist": int(shortlist),
            "discount": float(discount),
            "root_joint_action_count": int(len(root.actions)),
            "beam_action_count": int(len(beam_actions)),
            "selected_first_assignment": _jsonable_action(
                best_first,
                robot_names,
            ),
            "selected_total_score": float(best_total),
            "beam_records": branch_records,
        },
    )


def select_frontier_candidates(
    env: Any,
    *,
    robot_names: Sequence[str],
    valid_mask: torch.Tensor,
    shortlist: int,
) -> Dict[str, list[FrontierCandidate]]:
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    result: Dict[str, list[FrontierCandidate]] = {}
    for robot_idx, robot_name in enumerate(robot_names):
        pos = np.asarray(env.robot_positions_dict.get(robot_name), dtype=np.float64)[:2]
        indices = [
            frontier_idx
            for frontier_idx in range(min(len(frontiers), int(valid_mask.shape[1])))
            if bool(valid_mask[robot_idx, frontier_idx])
        ]
        indices.sort(
            key=lambda frontier_idx: (
                pos[0] - float(frontiers[frontier_idx].centroid.x)
            )
            ** 2
            + (
                pos[1] - float(frontiers[frontier_idx].centroid.y)
            )
            ** 2
        )
        result[robot_name] = [
            FrontierCandidate(
                frontier_index=int(frontier_idx),
                target_xy=(
                    float(frontiers[frontier_idx].centroid.x),
                    float(frontiers[frontier_idx].centroid.y),
                ),
            )
            for frontier_idx in indices[: max(1, int(shortlist))]
        ]
    return result


@dataclass
class _StateActionSpace:
    scores: torch.Tensor
    actions: list[Dict[str, Optional[FrontierCandidate]]]


def _state_action_space(
    env: Any,
    *,
    labeler: Any,
    robot_names: Sequence[str],
    valid_mask: torch.Tensor,
    shortlist: int,
    gain_key: str,
    norm_mode: str,
) -> _StateActionSpace:
    num_frontiers = int(valid_mask.shape[1])
    collected = collect_independent_teacher_labels(
        env,
        labeler,
        robot_names,
        num_frontiers,
        valid_mask,
        max_candidates_per_robot=shortlist,
        gain_key=gain_key,
    )
    scores = build_teacher_scores(
        collected.labels,
        valid_mask=collected.label_mask,
        gain_key=gain_key,
        norm_mode=norm_mode,
    )
    candidates = select_frontier_candidates(
        env,
        robot_names=robot_names,
        valid_mask=collected.label_mask,
        shortlist=shortlist,
    )
    actions = enumerate_joint_actions(
        robot_names,
        candidates,
        enforce_unique_frontiers=True,
    )
    # The shared Hungarian decoder assigns every robot when enough frontiers
    # exist, so keep the beam action space decode-representable.
    active_actions = [
        action
        for action in actions
        if all(action.get(name) is not None for name in robot_names)
    ]
    if active_actions:
        actions = active_actions
    return _StateActionSpace(scores=scores, actions=actions)


def _assignment_tuple(
    scores: torch.Tensor,
    valid_mask: torch.Tensor,
) -> Tuple[int, ...]:
    solved = solve_assignment(scores, valid_mask=valid_mask, maximize=True)
    return tuple(
        int(solved["assignments"].get(robot_idx, -1))
        for robot_idx in range(int(scores.shape[0]))
    )


def _realized_assignment_true_gain(
    env: Any,
    *,
    robot_names: Sequence[str],
    assignment: Sequence[int],
) -> float:
    branch = env.fork()
    try:
        before = branch.get_visualization_state()
        frontiers = list(getattr(branch, "selected_frontiers", []) or [])
        target_map: Dict[str, Optional[Tuple[float, float]]] = {}
        for robot_idx, robot_name in enumerate(robot_names):
            frontier_idx = int(assignment[robot_idx])
            if 0 <= frontier_idx < len(frontiers):
                frontier = frontiers[frontier_idx]
                target_map[robot_name] = (
                    float(frontier.centroid.x),
                    float(frontier.centroid.y),
                )
            else:
                target_map[robot_name] = None
        branch.step_targets(target_map)
        after = branch.get_visualization_state()
        before_cov = float(
            before.get("true_coverage_rate", before.get("coverage_rate", 0.0))
        )
        after_cov = float(
            after.get("true_coverage_rate", after.get("coverage_rate", 0.0))
        )
        return float(after_cov - before_cov)
    finally:
        branch.close()


def _joint_score(
    scores: torch.Tensor,
    action: Mapping[str, Optional[FrontierCandidate]],
    robot_names: Sequence[str],
) -> float:
    total = 0.0
    for robot_idx, robot_name in enumerate(robot_names):
        candidate = action.get(robot_name)
        if candidate is None:
            continue
        total += float(scores[robot_idx, int(candidate.frontier_index)].item())
    return float(total)


def _target_map(
    action: Mapping[str, Optional[FrontierCandidate]],
    robot_names: Sequence[str],
) -> Dict[str, Optional[Tuple[float, float]]]:
    return {
        robot_name: (
            None
            if action.get(robot_name) is None
            else (
                float(action[robot_name].target_xy[0]),
                float(action[robot_name].target_xy[1]),
            )
        )
        for robot_name in robot_names
    }


def _encode_action_as_scores(
    action: Mapping[str, Optional[FrontierCandidate]],
    *,
    valid_mask: torch.Tensor,
    robot_names: Sequence[str],
) -> torch.Tensor:
    # Only the planned cells are finite.  This lets the shared Hungarian path
    # reproduce an assignment that intentionally leaves a robot idle; a row of
    # finite zeros would otherwise cause the decoder to synthesize an action
    # that the oracle never selected.
    scores = torch.full(valid_mask.shape, float("-inf"), dtype=torch.float32)
    for robot_idx, robot_name in enumerate(robot_names):
        candidate = action.get(robot_name)
        if candidate is not None and bool(
            valid_mask[robot_idx, int(candidate.frontier_index)]
        ):
            scores[robot_idx, int(candidate.frontier_index)] = 1.0
    return scores


def _valid_mask_from_env(
    env: Any,
    *,
    robot_names: Sequence[str],
    num_frontiers: int,
) -> torch.Tensor:
    mask = torch.ones((len(robot_names), int(num_frontiers)), dtype=torch.bool)
    action_masks = env.get_action_masks()
    if not action_masks:
        return mask
    for robot_idx, robot_name in enumerate(robot_names):
        row = action_masks.get(robot_name)
        if row is None:
            continue
        row_t = row if isinstance(row, torch.Tensor) else torch.as_tensor(row)
        width = min(int(num_frontiers), int(row_t.numel()))
        mask[robot_idx, :width] = row_t[:width].to(dtype=torch.bool)
        if width < int(num_frontiers):
            mask[robot_idx, width:] = False
    return mask


def _jsonable_action(
    action: Mapping[str, Optional[FrontierCandidate]],
    robot_names: Sequence[str],
) -> Dict[str, int]:
    return {
        robot_name: (
            -1
            if action.get(robot_name) is None
            else int(action[robot_name].frontier_index)
        )
        for robot_name in robot_names
    }


def _weight_key(weights: Mapping[str, float]) -> Tuple[Tuple[str, float], ...]:
    return tuple(
        sorted((str(key), round(float(value), 12)) for key, value in weights.items())
    )


def _snapshot_scalar_equal(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    key: str,
) -> bool:
    return math.isclose(
        float(left.get(key, 0.0)),
        float(right.get(key, 0.0)),
        rel_tol=0.0,
        abs_tol=1.0e-12,
    )


def _positions_equal(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> bool:
    if set(left) != set(right):
        return False
    return all(
        np.array_equal(np.asarray(left[name]), np.asarray(right[name]))
        for name in left
    )
