"""Classical non-privileged multi-robot frontier-allocation baselines.

The implementations consume only current robot/frontier coordinates, current
frontier utilities, and the current valid-pair mask.  They do not branch the
environment or inspect a ground-truth map.

Included methods follow the usual decision-step granularity used by this
project: Burgard et al. (2005) coordinated cost-utility, Bautin et al. (2012)
MinPos, the sequential single-item auction (SSI) of Zlot et al. (2002) / the
market-based family of Gerkey and Mataric, centralized Hungarian matching on
a static cost-utility rule matrix (as compared by Faigl et al., 2015), the
rrt_exploration assigner of Umari and Mukhopadhyay (2017), and coExplore's
combined ordinal ranking.  With one target per robot per decision step, CBBA
with bundle size one degenerates to the same single-item auction used here.

MinPos originally permits multiple robots to select the same target.  For a
like-for-like comparison through this project's one-to-one decoder, this
implementation resolves collisions and assigns each frontier at most once.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np


Assignment = Dict[int, int]


def _xy_array(value, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError(f"{name} must have shape [count, 2]")
    return array[:, :2]


def pairwise_distances(robot_xy, frontier_xy) -> np.ndarray:
    """Return Euclidean robot-frontier distances with shape ``[N, M]``."""

    robots = _xy_array(robot_xy, name="robot_xy")
    frontiers = _xy_array(frontier_xy, name="frontier_xy")
    return np.linalg.norm(robots[:, None, :] - frontiers[None, :, :], axis=2)


def _validated_inputs(
    robot_xy,
    frontier_xy,
    frontier_utility,
    valid_mask,
    distance_matrix=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    robots = _xy_array(robot_xy, name="robot_xy")
    frontiers = _xy_array(frontier_xy, name="frontier_xy")
    utilities = np.asarray(frontier_utility, dtype=np.float64)
    if utilities.shape != (frontiers.shape[0],):
        raise ValueError("frontier_utility must have shape [num_frontiers]")
    mask = np.asarray(valid_mask, dtype=bool)
    expected_shape = (robots.shape[0], frontiers.shape[0])
    if mask.shape != expected_shape:
        raise ValueError("valid_mask must have shape [num_robots, num_frontiers]")
    if distance_matrix is None:
        distances = pairwise_distances(robots, frontiers)
    else:
        distances = np.asarray(distance_matrix, dtype=np.float64)
        if distances.shape != expected_shape:
            raise ValueError("distance_matrix must have shape [num_robots, num_frontiers]")
    if not np.all(np.isfinite(robots)) or not np.all(np.isfinite(frontiers)):
        raise ValueError("robot_xy and frontier_xy must contain only finite values")
    if not np.all(np.isfinite(utilities)) or not np.all(np.isfinite(distances)):
        raise ValueError("frontier_utility and distance_matrix must contain only finite values")
    if np.any(distances < 0.0):
        raise ValueError("distance_matrix must be non-negative")
    return robots, frontiers, utilities, mask, distances


def rule_score_matrix(
    robot_xy,
    frontier_xy,
    frontier_utility,
    valid_mask,
    *,
    beta: float = 1.0,
    distance_matrix=None,
) -> np.ndarray:
    """Return the static rule matrix ``U_f - beta * d_rf``.

    ``distance_matrix`` may contain already-normalized distances.  When it is
    omitted, ordinary Euclidean distances in the coordinate units are used.
    Invalid entries are deliberately left in the matrix because the shared
    assignment decoder applies ``valid_mask``.
    """

    _, _, utilities, _, distances = _validated_inputs(
        robot_xy, frontier_xy, frontier_utility, valid_mask, distance_matrix
    )
    return utilities[None, :] - float(beta) * distances


def hungarian_rule_scores(
    robot_xy,
    frontier_xy,
    frontier_utility,
    valid_mask,
    *,
    beta: float = 1.0,
    distance_matrix=None,
) -> np.ndarray:
    """Static cost-utility scores for centralized Hungarian assignment."""

    return rule_score_matrix(
        robot_xy,
        frontier_xy,
        frontier_utility,
        valid_mask,
        beta=beta,
        distance_matrix=distance_matrix,
    )


def auction_assignment(
    robot_xy,
    frontier_xy,
    frontier_utility,
    valid_mask,
    *,
    beta: float = 1.0,
    distance_matrix=None,
) -> Assignment:
    """Allocate targets with a sequential single-item auction.

    In each round every unassigned robot bids on its highest-valued remaining
    valid frontier.  The globally highest bid wins that frontier, after which
    both the robot and frontier leave the auction.
    """

    _, _, _, mask, _ = _validated_inputs(
        robot_xy, frontier_xy, frontier_utility, valid_mask, distance_matrix
    )
    scores = rule_score_matrix(
        robot_xy,
        frontier_xy,
        frontier_utility,
        valid_mask,
        beta=beta,
        distance_matrix=distance_matrix,
    )
    remaining_robots = set(range(mask.shape[0]))
    remaining_frontiers = set(range(mask.shape[1]))
    assignment: Assignment = {}

    while remaining_robots and remaining_frontiers:
        bids = []
        for robot_idx in sorted(remaining_robots):
            candidates = [
                frontier_idx
                for frontier_idx in sorted(remaining_frontiers)
                if mask[robot_idx, frontier_idx]
            ]
            if not candidates:
                continue
            # ``min`` over a negated bid gives deterministic frontier-index
            # tie breaking without changing the mathematical score.
            frontier_idx = min(
                candidates,
                key=lambda idx: (-float(scores[robot_idx, idx]), int(idx)),
            )
            bids.append((float(scores[robot_idx, frontier_idx]), robot_idx, frontier_idx))
        if not bids:
            break
        _, winner, frontier_idx = min(
            bids,
            key=lambda item: (-item[0], int(item[1]), int(item[2])),
        )
        assignment[int(winner)] = int(frontier_idx)
        remaining_robots.remove(winner)
        remaining_frontiers.remove(frontier_idx)
    return assignment


def costutil_assignment(
    robot_xy,
    frontier_xy,
    frontier_utility,
    valid_mask,
    *,
    beta: float = 1.0,
    visibility_radius_m: float = 3.0,
    distance_matrix=None,
) -> Assignment:
    """Burgard-style coordinated cost-utility with spatial utility discount.

    Awarded pairs maximize the current ``U_f - beta*d_rf``.  After frontier
    ``f`` is awarded, every remaining frontier ``g`` is discounted by
    ``min(1, distance(g, f) / visibility_radius_m)``.  Frontier-to-frontier
    distances use the raw coordinate units (meters in rollout evaluation),
    while ``distance_matrix`` may hold normalized robot-frontier distances.
    """

    _, frontiers, utilities, mask, distances = _validated_inputs(
        robot_xy, frontier_xy, frontier_utility, valid_mask, distance_matrix
    )
    radius = float(visibility_radius_m)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("visibility_radius_m must be finite and > 0")

    current_utility = utilities.copy()
    remaining_robots = set(range(mask.shape[0]))
    remaining_frontiers = set(range(mask.shape[1]))
    assignment: Assignment = {}

    while remaining_robots and remaining_frontiers:
        candidates = [
            (
                float(current_utility[frontier_idx] - float(beta) * distances[robot_idx, frontier_idx]),
                robot_idx,
                frontier_idx,
            )
            for robot_idx in sorted(remaining_robots)
            for frontier_idx in sorted(remaining_frontiers)
            if mask[robot_idx, frontier_idx]
        ]
        if not candidates:
            break
        _, winner, awarded_frontier = min(
            candidates,
            key=lambda item: (-item[0], int(item[1]), int(item[2])),
        )
        assignment[int(winner)] = int(awarded_frontier)
        remaining_robots.remove(winner)
        remaining_frontiers.remove(awarded_frontier)

        if remaining_frontiers:
            frontier_distances = np.linalg.norm(
                frontiers - frontiers[awarded_frontier], axis=1
            )
            discount = np.minimum(1.0, frontier_distances / radius)
            for frontier_idx in remaining_frontiers:
                current_utility[frontier_idx] *= float(discount[frontier_idx])
    return assignment


def _previous_targets(value, num_robots: int) -> list[Optional[np.ndarray]]:
    if value is None:
        return [None] * int(num_robots)
    if len(value) != int(num_robots):
        raise ValueError("previous_target_xy must have one entry per robot")
    targets: list[Optional[np.ndarray]] = []
    for target in value:
        if target is None:
            targets.append(None)
            continue
        array = np.asarray(target, dtype=np.float64)
        if array.ndim != 1 or array.shape[0] < 2:
            raise ValueError("each previous target must contain x and y")
        if not np.all(np.isfinite(array[:2])):
            raise ValueError("previous targets must contain only finite values")
        targets.append(array[:2])
    return targets


def rrt_assigner_assignment(
    robot_xy,
    frontier_xy,
    frontier_utility,
    valid_mask,
    *,
    information_multiplier: float = 3.0,
    hysteresis_radius_m: float = 3.0,
    hysteresis_gain: float = 2.0,
    previous_target_xy=None,
    distance_matrix=None,
) -> Assignment:
    """Allocate with the rrt_exploration assigner revenue rule.

    Umari and Mukhopadhyay, IROS 2017, ``rrt_exploration/scripts/assigner.py``
    uses ``information_multiplier * information_gain - navigation_cost`` and
    multiplies information gain by ``hysteresis_gain`` when a candidate is
    within ``hysteresis_radius`` of that robot's assigned point.  This port
    greedily awards the highest remaining valid revenue to enforce the
    harness's one-robot/one-frontier convention.

    ``previous_target_xy`` is caller-owned rollout state.  A missing entry
    means that robot receives no hysteresis term, including at the first step.
    Hysteresis proximity uses raw coordinate units; navigation cost comes from
    ``distance_matrix`` and may therefore be normalized by the caller.
    """

    _, frontiers, utilities, mask, distances = _validated_inputs(
        robot_xy, frontier_xy, frontier_utility, valid_mask, distance_matrix
    )
    multiplier = float(information_multiplier)
    radius = float(hysteresis_radius_m)
    gain = float(hysteresis_gain)
    if not np.isfinite(multiplier) or multiplier < 0.0:
        raise ValueError("information_multiplier must be finite and >= 0")
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("hysteresis_radius_m must be finite and > 0")
    if not np.isfinite(gain) or gain <= 0.0:
        raise ValueError("hysteresis_gain must be finite and > 0")

    previous_targets = _previous_targets(previous_target_xy, mask.shape[0])
    information_gain = np.broadcast_to(
        utilities[None, :], mask.shape
    ).astype(np.float64, copy=True)
    for robot_idx, previous_target in enumerate(previous_targets):
        if previous_target is None:
            continue
        target_distances = np.linalg.norm(frontiers - previous_target, axis=1)
        information_gain[robot_idx, target_distances < radius] *= gain
    revenues = multiplier * information_gain - distances

    remaining_robots = set(range(mask.shape[0]))
    remaining_frontiers = set(range(mask.shape[1]))
    assignment: Assignment = {}
    while remaining_robots and remaining_frontiers:
        candidates = [
            (float(revenues[robot_idx, frontier_idx]), robot_idx, frontier_idx)
            for robot_idx in sorted(remaining_robots)
            for frontier_idx in sorted(remaining_frontiers)
            if mask[robot_idx, frontier_idx]
        ]
        if not candidates:
            break
        _, robot_idx, frontier_idx = min(
            candidates,
            key=lambda item: (-item[0], int(item[1]), int(item[2])),
        )
        assignment[int(robot_idx)] = int(frontier_idx)
        remaining_robots.remove(robot_idx)
        remaining_frontiers.remove(frontier_idx)
    return assignment


def _normalized_ordinal_ranks(values: np.ndarray, *, axis: int) -> np.ndarray:
    """Mirror coExplore's zero-based double-``argsort`` rank normalization."""

    array = np.asarray(values, dtype=np.float64)
    ranks = np.argsort(np.argsort(array, axis=axis), axis=axis).astype(np.float64)
    maximum = float(np.max(ranks)) if ranks.size else 0.0
    return ranks / maximum if maximum != 0.0 else ranks


def coexplore_rank_scores(
    robot_xy,
    frontier_xy,
    frontier_utility,
    valid_mask,
    *,
    size_weight: float = 1.0,
    distance_weight: float = 1.0,
    spread_weight: float = 1.0,
    distance_matrix=None,
) -> np.ndarray:
    """Return coExplore's combined ordinal-ranking score matrix.

    Scheler and Dietrich's primary coExplore rule adds normalized frontier-size
    rank, normalized robot-frontier distance, and normalized per-frontier robot
    distance rank.  The last term is zero for the closest robot to a frontier
    and therefore provides the multi-robot spread/coordination signal.  The
    primary arm weights all terms equally; the repository's ``co122`` variant
    is reproduced by passing ``size_weight=1, distance_weight=2,
    spread_weight=2``.

    Ranks deliberately use the upstream zero-based double-``numpy.argsort``
    construction, including its index-dependent handling of equal values.
    Scores negate the upstream cost so the shared maximization decoder gives
    the same one-to-one Hungarian decision semantics.

    Source: Scheler and Dietrich, "coExplore: Combining multiple rankings for
    multi-robot exploration" (2023),
    ``tme_exploration/src/pseudo_decentralized_assign``.
    """

    _, _, utilities, mask, distances = _validated_inputs(
        robot_xy, frontier_xy, frontier_utility, valid_mask, distance_matrix
    )
    weights = np.asarray(
        [size_weight, distance_weight, spread_weight], dtype=np.float64
    )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("coExplore weights must be finite and non-negative")

    num_robots, num_frontiers = mask.shape
    if num_frontiers == 0:
        return np.empty((num_robots, 0), dtype=np.float64)
    size_cost = _normalized_ordinal_ranks(-utilities, axis=0)
    distance_maximum = float(np.max(distances)) if distances.size else 0.0
    distance_cost = (
        distances / distance_maximum
        if distance_maximum != 0.0
        else distances.copy()
    )
    robot_rank_cost = _normalized_ordinal_ranks(distances.T, axis=1).T
    combined_cost = (
        weights[0] * size_cost[None, :]
        + weights[1] * distance_cost
        + weights[2] * robot_rank_cost
    )
    return -combined_cost


def minpos_assignment(
    robot_xy,
    frontier_xy,
    frontier_utility,
    valid_mask,
    *,
    beta: float = 1.0,
    distance_matrix=None,
) -> Assignment:
    """One-to-one Bautin MinPos allocation.

    The utility and ``beta`` arguments are accepted for a uniform baseline
    interface but MinPos depends only on distance ranks.  A robot-frontier rank
    is the number of *other* robots strictly closer to that frontier.  Each
    robot first proposes its minimum ``(rank, distance)`` target; proposals are
    awarded in that order.  Robots losing a collision receive their nearest
    still-available valid frontier.
    """

    del beta
    _, _, _, mask, distances = _validated_inputs(
        robot_xy, frontier_xy, frontier_utility, valid_mask, distance_matrix
    )
    num_robots, num_frontiers = mask.shape
    if num_robots == 0 or num_frontiers == 0:
        return {}

    ranks = np.zeros_like(distances, dtype=np.int64)
    for robot_idx in range(num_robots):
        ranks[robot_idx] = np.sum(
            distances < distances[robot_idx : robot_idx + 1, :], axis=0
        )

    proposals = []
    for robot_idx in range(num_robots):
        candidates = [idx for idx in range(num_frontiers) if mask[robot_idx, idx]]
        if not candidates:
            continue
        frontier_idx = min(
            candidates,
            key=lambda idx: (
                int(ranks[robot_idx, idx]),
                float(distances[robot_idx, idx]),
                int(idx),
            ),
        )
        proposals.append(
            (
                int(ranks[robot_idx, frontier_idx]),
                float(distances[robot_idx, frontier_idx]),
                robot_idx,
                frontier_idx,
            )
        )

    assignment: Assignment = {}
    taken_frontiers: set[int] = set()
    for _, _, robot_idx, frontier_idx in sorted(proposals):
        if robot_idx in assignment or frontier_idx in taken_frontiers:
            continue
        assignment[int(robot_idx)] = int(frontier_idx)
        taken_frontiers.add(frontier_idx)

    remaining_robots = {idx for idx in range(num_robots) if idx not in assignment}
    remaining_frontiers = {idx for idx in range(num_frontiers) if idx not in taken_frontiers}
    while remaining_robots and remaining_frontiers:
        candidates = [
            (float(distances[robot_idx, frontier_idx]), robot_idx, frontier_idx)
            for robot_idx in sorted(remaining_robots)
            for frontier_idx in sorted(remaining_frontiers)
            if mask[robot_idx, frontier_idx]
        ]
        if not candidates:
            break
        _, robot_idx, frontier_idx = min(candidates)
        assignment[int(robot_idx)] = int(frontier_idx)
        remaining_robots.remove(robot_idx)
        remaining_frontiers.remove(frontier_idx)
    return assignment


def random_assignment(
    robot_xy,
    frontier_xy,
    frontier_utility,
    valid_mask,
    *,
    rng: np.random.Generator,
    beta: float = 1.0,
    distance_matrix=None,
) -> Assignment:
    """Random one-to-one allocation using only the supplied local generator."""

    del beta
    _, _, _, mask, _ = _validated_inputs(
        robot_xy, frontier_xy, frontier_utility, valid_mask, distance_matrix
    )
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")

    assignment: Assignment = {}
    remaining_frontiers = set(range(mask.shape[1]))
    # Randomize robot priority as well as its target so no fixed robot receives
    # permanent precedence when masks make the matching constrained.
    for raw_robot_idx in rng.permutation(mask.shape[0]):
        robot_idx = int(raw_robot_idx)
        candidates = np.asarray(
            [idx for idx in sorted(remaining_frontiers) if mask[robot_idx, idx]],
            dtype=np.int64,
        )
        if candidates.size == 0:
            continue
        frontier_idx = int(rng.choice(candidates))
        assignment[robot_idx] = frontier_idx
        remaining_frontiers.remove(frontier_idx)
        if not remaining_frontiers:
            break
    return assignment


def make_step_rng(seed: Optional[int], step_index: int) -> np.random.Generator:
    """Create a local RNG determined only by evaluation seed and step index."""

    base_seed = 0 if seed is None else int(seed)
    step = int(step_index)
    if base_seed < 0 or step < 0:
        raise ValueError("seed and step_index must be non-negative")
    return np.random.default_rng(np.random.SeedSequence([base_seed, step]))


def assignment_to_one_hot(
    assignment: Mapping[int, int],
    num_robots: int,
    num_frontiers: int,
) -> np.ndarray:
    """Encode a one-to-one assignment as a decoder-compatible score matrix."""

    rows = int(num_robots)
    columns = int(num_frontiers)
    if rows < 0 or columns < 0:
        raise ValueError("num_robots and num_frontiers must be non-negative")
    scores = np.zeros((rows, columns), dtype=np.float32)
    used_frontiers: set[int] = set()
    for raw_robot_idx, raw_frontier_idx in assignment.items():
        robot_idx = int(raw_robot_idx)
        frontier_idx = int(raw_frontier_idx)
        if not (0 <= robot_idx < rows) or not (0 <= frontier_idx < columns):
            raise ValueError("assignment index is outside the requested score shape")
        if frontier_idx in used_frontiers:
            raise ValueError("assignment must be one-to-one")
        scores[robot_idx, frontier_idx] = 1.0
        used_frontiers.add(frontier_idx)
    return scores


# Readable aliases for callers that use the literature name rather than the
# CLI spelling.
cost_utility_assignment = costutil_assignment
minpos = minpos_assignment
single_item_auction_assignment = auction_assignment


__all__ = [
    "Assignment",
    "assignment_to_one_hot",
    "auction_assignment",
    "coexplore_rank_scores",
    "cost_utility_assignment",
    "costutil_assignment",
    "hungarian_rule_scores",
    "make_step_rng",
    "minpos",
    "minpos_assignment",
    "pairwise_distances",
    "random_assignment",
    "rrt_assigner_assignment",
    "rule_score_matrix",
    "single_item_auction_assignment",
]
