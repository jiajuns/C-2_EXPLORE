"""Coverage-efficiency metrics for fixed-horizon exploration rollouts.

The deployment policy must only consume its causal server belief.  Evaluation
may additionally measure ``true_coverage`` after each executed action.  The
primary closed-loop AUC below is intentionally based on that true exploration
outcome; the server-belief AUC is retained as an observability diagnostic.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np


DEFAULT_STAGNATION_MIN_COVERAGE_GAIN = 1.0e-6


def classify_exploration_termination(
    *,
    fused_coverage: float,
    stop_coverage: Optional[float],
    frontier_count: int,
    pending_map_updates: int,
    depleted_robots: int,
    robot_count: int,
    max_steps_reached: bool,
) -> Optional[str]:
    """Return the MR-SPACE termination reason visible at a rollout boundary.

    A frontier-free state is terminal only after the delivery queue drains.
    When the queue remains non-empty and the evaluator cannot make another
    assignment, the run is a communication stall rather than ``no_frontier``.
    Coverage has precedence, followed by complete team battery depletion.
    """

    coverage = float(fused_coverage)
    if not math.isfinite(coverage) or not 0.0 <= coverage <= 1.0:
        raise ValueError("fused_coverage must be finite within [0, 1]")
    if stop_coverage is not None:
        threshold = float(stop_coverage)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("stop_coverage must be finite within [0, 1]")
        if coverage >= threshold:
            return "coverage_reached"
    frontier_count = int(frontier_count)
    pending_map_updates = int(pending_map_updates)
    depleted_robots = int(depleted_robots)
    robot_count = int(robot_count)
    if min(
        frontier_count,
        pending_map_updates,
        depleted_robots,
        robot_count,
    ) < 0:
        raise ValueError("termination counts must be nonnegative")
    if robot_count > 0 and depleted_robots >= robot_count:
        return "battery_depleted"
    if frontier_count == 0:
        if pending_map_updates > 0:
            return "communication_stall"
        return "no_frontier"
    if bool(max_steps_reached):
        return "max_steps"
    return None


def summarize_robot_coverage_masks(
    robot_masks: Mapping[str, Any],
    *,
    valid_mask: Optional[Any] = None,
    overlap_denominator_cells: Optional[int] = None,
) -> Dict[str, Any]:
    """Summarize final multi-robot coverage without changing the masks.

    ``robot_masks`` contains one boolean observed-cell mask per robot.  Counts
    are restricted to ``valid_mask`` when supplied.  Per-robot *covered* counts
    include overlap, while *unique contribution* counts include only cells
    observed by exactly that robot.  Balance is diagnostic-only: a high value
    does not imply useful or non-overlapping exploration.  MR-SPACE defines
    inter-robot overlap with fused covered cells as denominator.  Callers that
    have that value should pass ``overlap_denominator_cells``; omitting it
    preserves the historical observed-union diagnostic.
    """

    names = [str(name) for name in robot_masks]
    if len(set(names)) != len(names):
        raise ValueError(
            "robot mask names must remain unique after string conversion"
        )
    if not names:
        return {
            "covered_union_cells": 0,
            "covered_by_two_or_more_cells": 0,
            "overlap_redundancy": 0.0,
            "overlap_denominator_cells": int(
                overlap_denominator_cells or 0
            ),
            "overlap_denominator_source": (
                "fused_covered_cells"
                if overlap_denominator_cells is not None
                else "actual_observed_union_cells"
            ),
            "per_robot_covered_cells": {},
            "per_robot_coverage_fraction_of_union": {},
            "per_robot_unique_contribution_cells": {},
            "per_robot_unique_contribution_fraction_of_union": {},
            "agent_observed_cell_balance": None,
        }

    normalized: list[np.ndarray] = []
    expected_shape: Optional[tuple[int, ...]] = None
    for original_name, name in zip(robot_masks, names):
        mask = np.asarray(robot_masks[original_name], dtype=bool)
        if mask.ndim != 2:
            raise ValueError(
                f"robot coverage mask must be 2-D: {name} {mask.shape}"
            )
        if expected_shape is None:
            expected_shape = tuple(mask.shape)
        elif tuple(mask.shape) != expected_shape:
            raise ValueError(
                "robot coverage masks must share one shape: "
                f"{name} {mask.shape} != {expected_shape}"
            )
        normalized.append(mask)

    assert expected_shape is not None
    if valid_mask is None:
        valid = np.ones(expected_shape, dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if tuple(valid.shape) != expected_shape:
            raise ValueError(
                "valid coverage mask shape must match robot masks: "
                f"{valid.shape} != {expected_shape}"
            )

    stack = np.stack([mask & valid for mask in normalized], axis=0)
    observer_count = stack.sum(axis=0, dtype=np.int32)
    union = observer_count >= 1
    exactly_one = observer_count == 1
    union_cells = int(union.sum())
    multi_robot_cells = int((observer_count >= 2).sum())
    covered = {
        name: int(stack[index].sum()) for index, name in enumerate(names)
    }
    unique = {
        name: int((stack[index] & exactly_one).sum())
        for index, name in enumerate(names)
    }
    if overlap_denominator_cells is None:
        overlap_denominator = union_cells
        overlap_denominator_source = "actual_observed_union_cells"
    else:
        overlap_denominator = int(overlap_denominator_cells)
        if (
            isinstance(overlap_denominator_cells, bool)
            or overlap_denominator != overlap_denominator_cells
            or overlap_denominator < 0
        ):
            raise ValueError(
                "overlap_denominator_cells must be a nonnegative integer"
            )
        overlap_denominator_source = "fused_covered_cells"
    union_denominator = max(union_cells, 1)
    maximum = max(covered.values(), default=0)
    return {
        "covered_union_cells": union_cells,
        "covered_by_two_or_more_cells": multi_robot_cells,
        "overlap_redundancy": float(
            multi_robot_cells / max(overlap_denominator, 1)
        ),
        "overlap_denominator_cells": int(overlap_denominator),
        "overlap_denominator_source": overlap_denominator_source,
        "per_robot_covered_cells": covered,
        "per_robot_coverage_fraction_of_union": {
            name: float(value / union_denominator)
            for name, value in covered.items()
        },
        "per_robot_unique_contribution_cells": unique,
        "per_robot_unique_contribution_fraction_of_union": {
            name: float(value / union_denominator)
            for name, value in unique.items()
        },
        "agent_observed_cell_balance": (
            None if maximum <= 0 else float(min(covered.values()) / maximum)
        ),
    }


def summarize_fused_actual_coverage_maps(
    *,
    ground_truth_map: Any,
    fused_map: Any,
    robot_local_maps: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute MR-SPACE ``C_fused`` and strict robot-observation union.

    The actual union is formed before any occupancy-map merge, so one robot's
    occupied estimate cannot erase a traversable cell genuinely observed free
    by another robot.  Ground truth is used only by the evaluator to restrict
    counts to benchmark-traversable cells; it is never a policy input.
    """

    ground_truth = np.asarray(ground_truth_map)
    if ground_truth.ndim != 2:
        raise ValueError("ground_truth_map must be a 2-D occupancy grid")
    reference_free = ground_truth == 0
    reference_free_cells = int(reference_free.sum())
    if reference_free_cells <= 0:
        raise ValueError("ground_truth_map has no reference-free cells")
    fused = np.asarray(fused_map)
    if fused.shape != ground_truth.shape:
        raise ValueError(
            "fused and ground-truth coverage grids must match: "
            f"{fused.shape} != {ground_truth.shape}"
        )
    fused_covered_cells = int(((fused == 0) & reference_free).sum())
    robot_masks: Dict[str, np.ndarray] = {}
    for robot_name, local_map_value in robot_local_maps.items():
        local_map = np.asarray(local_map_value)
        if local_map.shape != ground_truth.shape:
            raise ValueError(
                "robot-local and ground-truth coverage grids must match: "
                f"{robot_name} {local_map.shape} != {ground_truth.shape}"
            )
        robot_masks[str(robot_name)] = (local_map == 0) & reference_free
    quality = summarize_robot_coverage_masks(
        robot_masks,
        valid_mask=reference_free,
        overlap_denominator_cells=fused_covered_cells,
    )
    return {
        "reference_free_cells": reference_free_cells,
        "fused_covered_cells": fused_covered_cells,
        "server_coverage": float(fused_covered_cells / reference_free_cells),
        "actual_coverage": float(
            quality["covered_union_cells"] / reference_free_cells
        ),
        "_robot_coverage_masks": robot_masks,
        **quality,
    }


class RobotStepObservationRedundancy:
    """Count observation events after ``(robot, step, cell)`` deduplication.

    A sensor may report the same cell through many rays in one scan.  Such hits
    are one observation event, not many.  Seeing the cell again in a later step
    (or from another robot) is a new event and contributes to redundancy once
    the cell has already been observed by the team.

    The recorder is evaluator-only and copies normalized cell coordinates; it
    never mutates the supplied observations or any policy state.
    """

    def __init__(self) -> None:
        self._robot_step_cells: Dict[tuple[str, int], set[tuple[int, int]]] = {}
        self._cell_event_counts: Dict[tuple[int, int], int] = {}
        self._per_robot_event_counts: Dict[str, int] = {}

    @staticmethod
    def _normalize_step(step: int) -> int:
        value = int(step)
        if isinstance(step, bool) or value != step or value < 0:
            raise ValueError("observation step must be a nonnegative integer")
        return value

    @staticmethod
    def _normalize_cell(cell: Sequence[int]) -> tuple[int, int]:
        values = tuple(cell)
        if len(values) != 2:
            raise ValueError("observation cell must contain exactly (row, col)")
        row = int(values[0])
        col = int(values[1])
        if row != values[0] or col != values[1]:
            raise ValueError("observation cell coordinates must be integers")
        return row, col

    def record(
        self,
        robot: Any,
        step: int,
        cells: Iterable[Sequence[int]],
    ) -> int:
        """Record cells and return the number of new deduplicated events."""

        robot_name = str(robot)
        if not robot_name:
            raise ValueError("observation robot identifier must be non-empty")
        key = (robot_name, self._normalize_step(step))
        supplied = {self._normalize_cell(cell) for cell in cells}
        already_recorded = self._robot_step_cells.setdefault(key, set())
        new_cells = supplied.difference(already_recorded)
        if not new_cells:
            return 0
        already_recorded.update(new_cells)
        self._per_robot_event_counts[robot_name] = (
            self._per_robot_event_counts.get(robot_name, 0) + len(new_cells)
        )
        for cell in new_cells:
            self._cell_event_counts[cell] = self._cell_event_counts.get(cell, 0) + 1
        return len(new_cells)

    def record_step(
        self,
        step: int,
        observations_by_robot: Mapping[Any, Iterable[Sequence[int]]],
    ) -> int:
        """Record one step for every robot and return added event count."""

        return sum(
            self.record(robot, step, cells)
            for robot, cells in observations_by_robot.items()
        )

    def summary(self) -> Dict[str, Any]:
        total = int(sum(self._cell_event_counts.values()))
        unique = int(len(self._cell_event_counts))
        redundant = int(total - unique)
        return {
            "observation_redundancy_schema": "robot_step_cell_deduplicated.v1",
            "observation_event_count": total,
            "redundant_observation_event_count": redundant,
            "unique_observed_cells": unique,
            "observation_redundancy_ratio": float(
                redundant / total if total > 0 else 0.0
            ),
            "recorded_robot_steps": int(len(self._robot_step_cells)),
            "per_robot_observation_event_count": dict(
                self._per_robot_event_counts
            ),
        }

    def reset(self) -> None:
        self._robot_step_cells.clear()
        self._cell_event_counts.clear()
        self._per_robot_event_counts.clear()


def first_threshold_point(
    points: Sequence[Mapping[str, Any]],
    *,
    coverage_key: str = "true_coverage",
    threshold: float,
) -> Optional[Mapping[str, Any]]:
    """Return the first recorded state at or above ``threshold``.

    Rollout points are post-reset/post-action snapshots, so selecting the first
    matching point preserves the requested macro-step boundary without
    interpolation or access to future state.
    """

    target = float(threshold)
    if not math.isfinite(target) or not 0.0 <= target <= 1.0:
        raise ValueError("coverage threshold must be finite within [0, 1]")
    for point in points:
        coverage = float(point[coverage_key])
        if not math.isfinite(coverage):
            raise ValueError(f"{coverage_key} values must be finite")
        if coverage >= target:
            return point
    return None


def percentile_optional(
    values: Sequence[float], percentile: float
) -> Optional[float]:
    """Deterministic linear percentile, returning ``None`` for no samples."""

    measured = sorted(float(value) for value in values)
    if not measured:
        return None
    if not all(math.isfinite(value) and value >= 0.0 for value in measured):
        raise ValueError("latency samples must be finite and nonnegative")
    quantile = float(percentile)
    if not math.isfinite(quantile) or not 0.0 <= quantile <= 100.0:
        raise ValueError("percentile must be finite within [0, 100]")
    if len(measured) == 1:
        return measured[0]
    position = (len(measured) - 1) * quantile / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return measured[lower]
    fraction = position - lower
    return float(
        measured[lower] * (1.0 - fraction) + measured[upper] * fraction
    )


def summarize_decision_latencies(
    values_ms: Sequence[float],
) -> Dict[str, Optional[float] | int]:
    """Summarize post-warm-up scorer-plus-decoder wall-clock samples."""

    measured = [float(value) for value in values_ms]
    return {
        "decision_latency_sample_count": len(measured),
        "decision_latency_median_ms": percentile_optional(measured, 50.0),
        "decision_latency_p95_ms": percentile_optional(measured, 95.0),
    }


def _trapezoid_auc(
    points: Sequence[Mapping[str, float]], x_key: str
) -> tuple[float, float]:
    if not points:
        raise ValueError("coverage curve must contain at least one point")
    area = 0.0
    first_x = float(points[0][x_key])
    if not math.isfinite(first_x):
        raise ValueError(f"coverage curve {x_key} must be finite")
    previous_x = first_x
    previous_coverage = float(points[0]["coverage"])
    if not math.isfinite(previous_coverage):
        raise ValueError("coverage values must be finite")
    for point in points[1:]:
        current_x = float(point[x_key])
        current_coverage = float(point["coverage"])
        if not math.isfinite(current_x):
            raise ValueError(f"coverage curve {x_key} must be finite")
        if not math.isfinite(current_coverage):
            raise ValueError("coverage values must be finite")
        delta = current_x - previous_x
        if delta < -1.0e-9:
            raise ValueError(f"coverage curve {x_key} must be nondecreasing")
        area += max(delta, 0.0) * (previous_coverage + current_coverage) * 0.5
        previous_x = current_x
        previous_coverage = current_coverage
    span = max(previous_x - first_x, 0.0)
    normalized = area / span if span > 0.0 else previous_coverage
    return float(area), float(normalized)


def summarize_coverage_curve(
    points: Sequence[Mapping[str, float]],
    *,
    completion_threshold: float = 0.95,
) -> Dict[str, Optional[float]]:
    """Summarize completion, threshold cost, and coverage AUC.

    The first point should describe the state immediately after reset.  Later
    points describe post-action states and must contain cumulative team path
    length (``path_m``) and environment time (``time_s``).  Threshold costs are
    therefore step-level upper bounds, not interpolated values.
    """

    if not 0.0 <= float(completion_threshold) <= 1.0:
        raise ValueError("completion_threshold must be within [0, 1]")
    if not points:
        raise ValueError("coverage curve must contain at least one point")

    completion_point: Optional[Mapping[str, float]] = None
    for point in points:
        coverage = float(point["coverage"])
        if not math.isfinite(coverage):
            raise ValueError("coverage values must be finite")
        if not 0.0 <= coverage <= 1.0 + 1.0e-6:
            raise ValueError("coverage values must be within [0, 1]")
        if completion_point is None and coverage >= float(completion_threshold):
            completion_point = point

    auc_m, normalized_auc_m = _trapezoid_auc(points, "path_m")
    auc_s, normalized_auc_s = _trapezoid_auc(points, "time_s")
    return {
        "completed": 1.0 if completion_point is not None else 0.0,
        "meters_to_threshold": (
            None if completion_point is None else float(completion_point["path_m"])
        ),
        "time_to_threshold_s": (
            None if completion_point is None else float(completion_point["time_s"])
        ),
        "coverage_auc_m": auc_m,
        "coverage_auc_m_normalized": normalized_auc_m,
        "coverage_auc_s": auc_s,
        "coverage_auc_s_normalized": normalized_auc_s,
    }


def count_stagnant_steps(
    points: Sequence[Mapping[str, float]],
    *,
    coverage_key: str = "true_coverage",
    min_coverage_gain: float = DEFAULT_STAGNATION_MIN_COVERAGE_GAIN,
) -> int:
    """Count executed steps that produced no measurable exploration gain.

    ``points[0]`` is the post-reset state, so a curve with ``N`` executed
    actions contains ``N + 1`` points.  A step is stagnant when its coverage
    increase is no greater than the frozen numerical tolerance.  Negative
    deltas are also stagnant and remain visible in the raw curve.
    """

    threshold = float(min_coverage_gain)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("min_coverage_gain must be finite and nonnegative")
    if not points:
        raise ValueError("coverage curve must contain at least one point")
    previous = float(points[0][coverage_key])
    if not math.isfinite(previous):
        raise ValueError(f"{coverage_key} values must be finite")
    count = 0
    for point in points[1:]:
        current = float(point[coverage_key])
        if not math.isfinite(current):
            raise ValueError(f"{coverage_key} values must be finite")
        if current - previous <= threshold:
            count += 1
        previous = current
    return int(count)


def summarize_exploration_efficiency(
    points: Sequence[Mapping[str, Any]],
    *,
    completion_threshold: float = 0.95,
    stagnation_min_coverage_gain: float = (
        DEFAULT_STAGNATION_MIN_COVERAGE_GAIN
    ),
) -> Dict[str, Any]:
    """Summarize fused and actual closed-loop exploration efficiency.

    ``server_coverage`` is the delivery-aware fused-map coverage used for task
    completion and the 90/95 percent cost metrics.  ``actual_coverage`` is the
    strict union of ground-truth-traversable cells observed by at least one
    robot.  Legacy points without that explicit field fall back to
    ``true_coverage`` only for the actual-outcome diagnostics.  This separation
    prevents unsynchronised local observations from completing a fused-map
    task.  Unreached thresholds remain ``None`` and have explicit reach flags.
    """

    if not points:
        raise ValueError("coverage curve must contain at least one point")

    def project(key: str) -> list[Dict[str, float]]:
        return [
            {
                "coverage": float(point[key]),
                "path_m": float(point["path_m"]),
                "time_s": float(point["time_s"]),
            }
            for point in points
        ]

    if not 0.0 <= float(completion_threshold) <= 1.0:
        raise ValueError("completion_threshold must be within [0, 1]")
    actual_key = (
        "actual_coverage"
        if all("actual_coverage" in point for point in points)
        else "true_coverage"
    )
    actual_curve = project(actual_key)
    fused_curve = project("server_coverage")
    actual_90 = summarize_coverage_curve(
        actual_curve, completion_threshold=0.90
    )
    actual_95 = summarize_coverage_curve(
        actual_curve, completion_threshold=0.95
    )
    fused_90 = summarize_coverage_curve(
        fused_curve, completion_threshold=0.90
    )
    fused_95 = summarize_coverage_curve(
        fused_curve, completion_threshold=0.95
    )
    fused_completion = summarize_coverage_curve(
        fused_curve, completion_threshold=float(completion_threshold)
    )
    fused_90_point = first_threshold_point(
        points, coverage_key="server_coverage", threshold=0.90
    )
    fused_95_point = first_threshold_point(
        points, coverage_key="server_coverage", threshold=0.95
    )
    actual_90_point = first_threshold_point(
        points, coverage_key=actual_key, threshold=0.90
    )
    actual_95_point = first_threshold_point(
        points, coverage_key=actual_key, threshold=0.95
    )
    stagnation_count = count_stagnant_steps(
        points,
        coverage_key=actual_key,
        min_coverage_gain=float(stagnation_min_coverage_gain),
    )
    executed_steps = max(len(points) - 1, 0)

    def threshold_fields(
        suffix: str, point: Optional[Mapping[str, Any]]
    ) -> Dict[str, Any]:
        if point is None:
            return {
                f"coverage_step_{suffix}": None,
                f"coverage_path_{suffix}_by_robot_m": None,
                f"overlap_redundancy_{suffix}": None,
                f"overlap_union_cells_{suffix}": None,
                f"overlap_multi_robot_cells_{suffix}": None,
                f"per_robot_covered_cells_{suffix}": None,
                f"coverage_mask_sha256_{suffix}": None,
                f"coverage_masks_packbits_{suffix}": None,
                f"target_switch_count_{suffix}": None,
                f"target_switch_rate_{suffix}": None,
            }
        macro_steps = int(point.get("step", 0))
        switch_count = int(point.get("target_switch_count", 0))
        overlap_value = point.get("overlap_redundancy")
        union_cells = point.get("covered_union_cells")
        multi_robot_cells = point.get("covered_by_two_or_more_cells")
        return {
            f"coverage_step_{suffix}": macro_steps,
            f"coverage_path_{suffix}_by_robot_m": dict(
                point.get("robot_path_m", {})
            ),
            f"overlap_redundancy_{suffix}": (
                None if overlap_value is None else float(overlap_value)
            ),
            f"overlap_union_cells_{suffix}": (
                None if union_cells is None else int(union_cells)
            ),
            f"overlap_multi_robot_cells_{suffix}": (
                None
                if multi_robot_cells is None
                else int(multi_robot_cells)
            ),
            f"per_robot_covered_cells_{suffix}": dict(
                point.get("per_robot_covered_cells", {})
            ),
            f"coverage_mask_sha256_{suffix}": dict(
                point.get("coverage_mask_sha256", {})
            ),
            f"coverage_masks_packbits_{suffix}": dict(
                point.get("coverage_mask_packbits", {})
            ),
            f"target_switch_count_{suffix}": switch_count,
            f"target_switch_rate_{suffix}": float(
                switch_count / max(macro_steps, 1)
            ),
        }

    final_point = points[-1]
    final_overlap = final_point.get("overlap_redundancy")
    final_balance = final_point.get("agent_observed_cell_balance")
    final_observation_redundancy = final_point.get(
        "observation_redundancy_ratio"
    )
    path_length_m = float(final_point["path_m"])
    reference_free_cells = final_point.get("reference_free_cells")
    fused_covered_cells = final_point.get("fused_covered_cells")
    actual_covered_cells = final_point.get("covered_union_cells")
    cell_area_m2 = final_point.get("cell_area_m2")
    if fused_covered_cells is None and reference_free_cells is not None:
        fused_covered_cells = round(
            float(final_point["server_coverage"])
            * int(reference_free_cells)
        )
    if actual_covered_cells is None and reference_free_cells is not None:
        actual_covered_cells = round(
            float(final_point[actual_key]) * int(reference_free_cells)
        )
    covered_area_m2 = (
        None
        if fused_covered_cells is None or cell_area_m2 is None
        else float(int(fused_covered_cells) * float(cell_area_m2))
    )
    actual_covered_area_m2 = (
        None
        if actual_covered_cells is None or cell_area_m2 is None
        else float(int(actual_covered_cells) * float(cell_area_m2))
    )
    final_diagnostics = {
        "coverage_quality_schema": "robot_coverage_diagnostics.v2",
        "final_coverage": float(final_point["server_coverage"]),
        "actual_robot_coverage": float(final_point[actual_key]),
        "fused_covered_cells_final": (
            None
            if fused_covered_cells is None
            else int(fused_covered_cells)
        ),
        "actual_covered_cells_final": (
            None
            if actual_covered_cells is None
            else int(actual_covered_cells)
        ),
        "covered_area_m2": covered_area_m2,
        "actual_covered_area_m2": actual_covered_area_m2,
        "covered_area_per_meter_m2_per_m": (
            None
            if covered_area_m2 is None or path_length_m <= 0.0
            else float(covered_area_m2 / path_length_m)
        ),
        "path_length_per_covered_area_m_per_m2": (
            None
            if covered_area_m2 is None or covered_area_m2 <= 0.0
            else float(path_length_m / covered_area_m2)
        ),
        "overlap_redundancy_final": (
            None if final_overlap is None else float(final_overlap)
        ),
        "overlap_denominator_cells_final": (
            None
            if final_point.get("overlap_denominator_cells") is None
            else int(final_point["overlap_denominator_cells"])
        ),
        "overlap_denominator_source": final_point.get(
            "overlap_denominator_source"
        ),
        "overlap_union_cells_final": (
            None
            if final_point.get("covered_union_cells") is None
            else int(final_point["covered_union_cells"])
        ),
        "overlap_multi_robot_cells_final": (
            None
            if final_point.get("covered_by_two_or_more_cells") is None
            else int(final_point["covered_by_two_or_more_cells"])
        ),
        "per_robot_covered_cells_final": dict(
            final_point.get("per_robot_covered_cells", {})
        ),
        "per_robot_coverage_fraction_final": dict(
            final_point.get("per_robot_coverage_fraction_of_union", {})
        ),
        "per_robot_unique_contribution_cells_final": dict(
            final_point.get("per_robot_unique_contribution_cells", {})
        ),
        "per_robot_unique_contribution_fraction_final": dict(
            final_point.get(
                "per_robot_unique_contribution_fraction_of_union", {}
            )
        ),
        "agent_observed_cell_balance_final": (
            None if final_balance is None else float(final_balance)
        ),
        "observation_redundancy_final": (
            None
            if final_observation_redundancy is None
            else float(final_observation_redundancy)
        ),
        "observation_event_count_final": (
            None
            if final_point.get("observation_event_count") is None
            else int(final_point["observation_event_count"])
        ),
        "redundant_observation_event_count_final": (
            None
            if final_point.get("redundant_observation_event_count") is None
            else int(final_point["redundant_observation_event_count"])
        ),
    }

    return {
        "metric_schema": "mr_space_exploration_efficiency.v2",
        "primary_coverage_source": "fused_server_coverage",
        "actual_coverage_source": (
            "robot_observed_traversable_union"
            if actual_key == "actual_coverage"
            else "legacy_true_coverage_fallback"
        ),
        "coverage_auc_axis": "environment_time_s",
        # Historical coverage AUC remains the physical/actual exploration
        # outcome.  The fused AUC is explicitly named below.
        "coverage_auc_pp": float(
            100.0 * float(actual_90["coverage_auc_s_normalized"])
        ),
        "coverage_auc_path_pp": float(
            100.0 * float(actual_90["coverage_auc_m_normalized"])
        ),
        "server_coverage_auc_pp": float(
            100.0 * float(fused_90["coverage_auc_s_normalized"])
        ),
        "server_coverage_auc_path_pp": float(
            100.0 * float(fused_90["coverage_auc_m_normalized"])
        ),
        "coverage_time_90_s": fused_90["time_to_threshold_s"],
        "coverage_time_95_s": fused_95["time_to_threshold_s"],
        "coverage_path_90_m": fused_90["meters_to_threshold"],
        "coverage_path_95_m": fused_95["meters_to_threshold"],
        "coverage_90_reached": bool(fused_90["completed"]),
        "coverage_95_reached": bool(fused_95["completed"]),
        "server_coverage_time_90_s": fused_90["time_to_threshold_s"],
        "server_coverage_time_95_s": fused_95["time_to_threshold_s"],
        "server_coverage_90_reached": bool(fused_90["completed"]),
        "server_coverage_95_reached": bool(fused_95["completed"]),
        "actual_coverage_time_90_s": actual_90["time_to_threshold_s"],
        "actual_coverage_time_95_s": actual_95["time_to_threshold_s"],
        "actual_coverage_path_90_m": actual_90["meters_to_threshold"],
        "actual_coverage_path_95_m": actual_95["meters_to_threshold"],
        "actual_coverage_step_90": (
            None
            if actual_90_point is None
            else int(actual_90_point.get("step", 0))
        ),
        "actual_coverage_step_95": (
            None
            if actual_95_point is None
            else int(actual_95_point.get("step", 0))
        ),
        "actual_coverage_90_reached": bool(actual_90["completed"]),
        "actual_coverage_95_reached": bool(actual_95["completed"]),
        "completion_threshold": float(completion_threshold),
        "completed": bool(fused_completion["completed"]),
        "path_length_m": path_length_m,
        "environment_time_s": float(points[-1]["time_s"]),
        "executed_steps": int(executed_steps),
        "stagnation_count": int(stagnation_count),
        "stagnation_rate": float(
            stagnation_count / max(executed_steps, 1)
        ),
        "stagnation_min_coverage_gain": float(
            stagnation_min_coverage_gain
        ),
        **final_diagnostics,
        **threshold_fields("90", fused_90_point),
        **threshold_fields("95", fused_95_point),
    }


def mean_optional(values: Sequence[Optional[float]]) -> Optional[float]:
    measured = [float(value) for value in values if value is not None]
    if not measured:
        return None
    return float(sum(measured) / len(measured))
