"""Path-axis coverage-AUC reward shared by teacher collection and evaluation.

The helper in this module deliberately delegates the numerical integration to
``summarize_coverage_curve``.  A teacher labelled as path-AUC therefore cannot
silently drift from the closed-loop ``coverage_auc_path_pp`` metric.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Optional, Sequence

from graph_scorer.evaluation.efficiency_metrics import summarize_coverage_curve


PATH_AUC_OBJECTIVE_SCHEMA = "team_union_coverage_auc_over_team_path.v2"
PATH_AUC_COVERAGE_METRIC_VERSION = (
    "episode_cumulative_gt_traversable_robot_observed_union.v1"
)
PATH_AUC_INTEGRATION_RULE = (
    "trapezoid_every_action_repeat_normalized_by_branch_path_span.v2"
)
PATH_AUC_ZERO_PATH_POLICY = "final_union_coverage_fraction_times_100"
PATH_AUC_CONTINUATION_POLICY = "costutil_b2"


@dataclass(frozen=True)
class PathAUCRolloutResult:
    """Auditable result of one deadline branch rollout."""

    score_pp: float
    final_union_coverage: float
    path_m: float
    executed_steps: int
    curve: tuple[dict[str, float], ...]


def path_auc_objective_provenance(
    *, deadline_steps: int, action_repeat: int = 1
) -> dict[str, Any]:
    """Return the frozen, JSON-safe objective contract."""

    steps = int(deadline_steps)
    if steps <= 0:
        raise ValueError("deadline_steps must be positive")
    repeats = int(action_repeat)
    if repeats <= 0:
        raise ValueError("action_repeat must be positive")
    return {
        "objective_schema": PATH_AUC_OBJECTIVE_SCHEMA,
        "coverage_metric_version": PATH_AUC_COVERAGE_METRIC_VERSION,
        "auc_integration_rule": PATH_AUC_INTEGRATION_RULE,
        "zero_path_policy": PATH_AUC_ZERO_PATH_POLICY,
        "continuation_policy": PATH_AUC_CONTINUATION_POLICY,
        "deadline_steps_left": steps,
        "action_repeat_per_deadline_step": repeats,
        "score_unit": "percentage_points",
        "coverage_history_scope": "episode_reset_to_branch_deadline",
        "curve_sample_cadence": "after_every_action_repeat_execution",
        "curve_origin": (
            "decision_snapshot_path_zero_with_episode_cumulative_coverage"
        ),
    }


def summarize_path_auc_curve(
    points: Sequence[Mapping[str, float]],
) -> float:
    """Return normalized path-axis coverage AUC in percentage points.

    ``summarize_coverage_curve`` defines the zero-path behavior as the final
    coverage value.  Keeping that behavior here is important for NOOP/KEEP
    branches whose executed path can legitimately be zero.
    """

    summary = summarize_coverage_curve(points)
    score = 100.0 * float(summary["coverage_auc_m_normalized"])
    if not math.isfinite(score):
        raise ValueError("path-AUC score must be finite")
    return score


def execute_path_auc_rollout(
    env: Any,
    first_action: Mapping[str, Any],
    *,
    deadline_steps: int,
    action_repeat: int = 1,
    step_seconds: float,
    step_fn: Callable[[Any, Mapping[str, Any]], Any],
    continuation_fn: Callable[
        [Any], Optional[Mapping[str, Any]]
    ],
    metric_fn: Callable[[Any], tuple[float, float]],
) -> PathAUCRolloutResult:
    """Execute one first action plus a causal continuation to the deadline.

    ``metric_fn`` returns ``(team_union_coverage, cumulative_team_path_m)``.
    All branches are expected to start from the same frozen decision snapshot;
    this helper makes the path axis branch-relative by subtracting its initial
    cumulative path value.
    """

    steps = int(deadline_steps)
    if steps <= 0:
        raise ValueError("deadline_steps must be positive")
    dt = float(step_seconds)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("step_seconds must be finite and positive")
    repeats = int(action_repeat)
    if repeats <= 0:
        raise ValueError("action_repeat must be positive")

    initial_coverage, initial_path = metric_fn(env)
    initial_coverage = float(initial_coverage)
    initial_path = float(initial_path)
    _validate_metric(initial_coverage, initial_path)
    curve: list[dict[str, float]] = [
        {
            "coverage": initial_coverage,
            "path_m": 0.0,
            "time_s": 0.0,
        }
    ]

    action: Optional[Mapping[str, Any]] = dict(first_action)
    executed_steps = 0
    executed_repeats = 0
    last_relative_path = 0.0
    for step_index in range(steps):
        if action is None:
            break
        for _ in range(repeats):
            step_fn(env, action)
            executed_repeats += 1
            # Formal rollout evaluation updates its cumulative Actual Coverage
            # ledger after every env.step_targets call.  Sampling only after the
            # whole repeat group can both lose a transiently observed free cell
            # and move early coverage to the end of a long path segment.  Read
            # the metric at the same cadence while keeping the first-action /
            # continuation decision frequency unchanged.
            coverage, cumulative_path = metric_fn(env)
            coverage = float(coverage)
            cumulative_path = float(cumulative_path)
            _validate_metric(coverage, cumulative_path)
            relative_path = cumulative_path - initial_path
            if relative_path < -1.0e-8:
                raise ValueError(
                    "cumulative team path decreased during branch rollout"
                )
            relative_path = max(relative_path, 0.0)
            if relative_path + 1.0e-8 < last_relative_path:
                raise ValueError(
                    "branch-relative team path must be nondecreasing"
                )
            last_relative_path = max(last_relative_path, relative_path)
            curve.append(
                {
                    "coverage": coverage,
                    "path_m": last_relative_path,
                    "time_s": float(executed_repeats) * dt,
                }
            )
        executed_steps += 1
        if step_index + 1 < steps:
            action = continuation_fn(env)

    final = curve[-1]
    return PathAUCRolloutResult(
        score_pp=summarize_path_auc_curve(curve),
        final_union_coverage=float(final["coverage"]),
        path_m=float(final["path_m"]),
        executed_steps=int(executed_steps),
        curve=tuple(dict(point) for point in curve),
    )


def _validate_metric(coverage: float, cumulative_path: float) -> None:
    if not math.isfinite(coverage) or not 0.0 <= coverage <= 1.0 + 1.0e-6:
        raise ValueError("team union coverage must be finite within [0, 1]")
    if not math.isfinite(cumulative_path) or cumulative_path < 0.0:
        raise ValueError("cumulative team path must be finite and nonnegative")
