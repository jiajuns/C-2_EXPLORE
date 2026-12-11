"""Tolerance-based frontier region matching and one-step outcome classification."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import math

OUTCOME_PERSISTENT = 0
OUTCOME_CLEARED_BY_SELF = 1


def _xy(point: Sequence[float]) -> Tuple[float, float]:
    return float(point[0]), float(point[1])


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return math.hypot(ax - bx, ay - by)


def find_region_frontiers(
    target_center_xy: Sequence[float],
    future_frontier_centers_xy: Iterable[Sequence[float]],
    match_tolerance_m: float,
) -> list[Tuple[float, float]]:
    matched: list[Tuple[float, float]] = []
    for center in future_frontier_centers_xy:
        if _distance(center, target_center_xy) <= float(match_tolerance_m):
            matched.append(_xy(center))
    return matched


def classify_target_region_outcome(
    target_center_xy: Sequence[float],
    future_frontier_centers_xy: Iterable[Sequence[float]],
    self_observed: bool,
    match_tolerance_m: float,
    other_observed: bool = False,
) -> int:
    matched = find_region_frontiers(target_center_xy, future_frontier_centers_xy, match_tolerance_m)
    if bool(self_observed):
        return OUTCOME_CLEARED_BY_SELF
    if other_observed:
        return OUTCOME_CLEARED_BY_SELF
    if matched:
        return OUTCOME_PERSISTENT
    return OUTCOME_PERSISTENT
