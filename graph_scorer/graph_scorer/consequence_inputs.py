"""Decision-time physical inputs shared by collection and deployment."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import torch

from graph_scorer.travel_cost import TRAVEL_COST_ASTAR_HISTORY_KEY


def _frontier_xy(frontier: Any) -> tuple[float, float]:
    centroid = (
        frontier.get("centroid", (0.0, 0.0, 0.0))
        if isinstance(frontier, dict)
        else getattr(frontier, "centroid", (0.0, 0.0, 0.0))
    )
    x = getattr(centroid, "x", None)
    y = getattr(centroid, "y", None)
    if x is not None and y is not None:
        return float(x), float(y)
    return float(centroid[0]), float(centroid[1])


def belief_astar_distance_matrix(
    env: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return server-belief A* distance and an exact-plan measurement mask."""

    from graph_scorer.grid_planner import (
        belief_free_planning_grid,
        fast_astar_on_grid,
    )

    distances = torch.full(
        (len(robot_names), int(num_frontiers)),
        float("nan"),
        dtype=torch.float32,
    )
    measured = torch.zeros_like(distances, dtype=torch.bool)
    grid = getattr(env, "server_global_map", None)
    visual_env = getattr(env, "visual_env", None)
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    server_positions = getattr(env, "_server_robot_positions", {}) or {}
    true_positions = getattr(env, "robot_positions_dict", {}) or {}
    resolution = float(getattr(visual_env, "map_resolution", 0.05) or 0.05)
    if grid is None or visual_env is None or not hasattr(visual_env, "world_to_grid"):
        return distances, measured
    grid = np.asarray(grid)
    planner_source = str(
        getattr(visual_env, "planner_map_source", "ground_truth")
    ).strip().lower()
    if planner_source == "belief_free":
        unknown_policy = str(
            getattr(visual_env, "planner_unknown_policy", "blocked")
        ).strip().lower()
        if unknown_policy != "blocked":
            raise ValueError(
                "belief_free consequence planning requires blocked unknown cells"
            )
        planning_grid = belief_free_planning_grid(
            grid,
            resolution=resolution,
            inflation_radius_m=float(
                getattr(visual_env, "planner_inflation_radius_m", 0.0)
            ),
        )
    else:
        planning_grid = grid
    for robot_idx, robot_name in enumerate(robot_names):
        position = server_positions.get(robot_name, true_positions.get(robot_name))
        if position is None:
            continue
        start_xy = (float(position[0]), float(position[1]))
        try:
            start = visual_env.world_to_grid(*start_xy)
        except Exception:
            continue
        for frontier_idx in range(min(int(num_frontiers), len(frontiers))):
            target_xy = _frontier_xy(frontiers[frontier_idx])
            euclidean = float(
                (
                    (start_xy[0] - target_xy[0]) ** 2
                    + (start_xy[1] - target_xy[1]) ** 2
                )
                ** 0.5
            )
            distances[robot_idx, frontier_idx] = euclidean
            try:
                goal = visual_env.world_to_grid(*target_xy)
                result = fast_astar_on_grid(
                    planning_grid, start, goal, resolution
                )
            except Exception:
                result = None
            if result is not None and np.isfinite(float(result.length_m)):
                distances[robot_idx, frontier_idx] = float(result.length_m)
                measured[robot_idx, frontier_idx] = True
    return distances, measured


def decision_comm_rule_matrices(
    env: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
    belief_astar_distance_m: torch.Tensor,
    *,
    execution_horizon_m: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return candidate distance-to-base and analytic risk from server belief."""

    shape = (len(robot_names), int(num_frontiers))
    if tuple(belief_astar_distance_m.shape) != shape:
        raise ValueError(
            "belief_astar_distance_m shape must match robot/frontier counts: "
            f"{tuple(belief_astar_distance_m.shape)} != {shape}"
        )
    distance_to_base = torch.full(shape, float("nan"), dtype=torch.float32)
    risk = torch.full(shape, float("nan"), dtype=torch.float32)
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    server_positions = getattr(env, "_server_robot_positions", {}) or {}
    true_positions = getattr(env, "robot_positions_dict", {}) or {}
    server_resources = getattr(env, "_server_resource_state", {}) or {}
    base_xy = tuple(
        float(value) for value in getattr(env, "_base_station_xy", (0.0, 0.0))
    )
    configured_range = getattr(env, "comm_max_range_m", None)
    for robot_idx, robot_name in enumerate(robot_names):
        position = server_positions.get(robot_name, true_positions.get(robot_name))
        if position is None:
            continue
        start = np.asarray(position, dtype=np.float32).reshape(-1)[:2]
        resource = server_resources.get(robot_name, {}) or {}
        current_risk = float(
            np.clip(1.0 - float(resource.get("comm_quality", 1.0)), 0.0, 1.0)
        )
        comm_range = configured_range
        if comm_range is None:
            engine = (getattr(env, "_resource_engines", {}) or {}).get(robot_name)
            model = getattr(engine, "comm_qos_model", None)
            comm_range = getattr(model, "max_range_meters", 25.3)
        comm_range = max(float(comm_range or 25.3), 1.0e-6)
        current_d2b = float(
            np.linalg.norm(start - np.asarray(base_xy[:2], dtype=np.float32))
        )
        current_distance_factor = float(np.clip(current_d2b / comm_range, 0.0, 1.0))
        inferred_obstacle = float(
            np.clip(2.0 * current_risk - current_distance_factor, 0.0, 1.0)
        )
        for frontier_idx in range(min(int(num_frontiers), len(frontiers))):
            target = np.asarray(_frontier_xy(frontiers[frontier_idx]), dtype=np.float32)
            astar_distance = float(
                belief_astar_distance_m[robot_idx, frontier_idx].item()
            )
            if execution_horizon_m is None or not np.isfinite(astar_distance):
                fraction = 1.0
            else:
                fraction = float(
                    np.clip(
                        float(execution_horizon_m) / max(astar_distance, 1.0e-6),
                        0.0,
                        1.0,
                    )
                )
            endpoint = start + fraction * (target - start)
            candidate_d2b = float(
                np.linalg.norm(endpoint - np.asarray(base_xy[:2], dtype=np.float32))
            )
            candidate_distance_factor = float(
                np.clip(candidate_d2b / comm_range, 0.0, 1.0)
            )
            distance_to_base[robot_idx, frontier_idx] = candidate_distance_factor
            risk[robot_idx, frontier_idx] = float(
                np.clip(
                    0.5 * candidate_distance_factor + 0.5 * inferred_obstacle,
                    0.0,
                    1.0,
                )
            )
    return distance_to_base, risk


def build_decision_consequence_inputs(
    env: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
    *,
    execution_horizon_m: float,
) -> Dict[str, torch.Tensor]:
    """Build all analytic inputs required by validated consequence heads."""

    horizon = float(execution_horizon_m)
    if not horizon > 0.0:
        raise ValueError("execution_horizon_m must be positive")
    distance, measured = belief_astar_distance_matrix(
        env, robot_names, int(num_frontiers)
    )
    analytic = torch.minimum(distance, torch.full_like(distance, horizon))
    analytic_mask = measured & torch.isfinite(analytic)
    analytic = torch.where(analytic_mask, analytic, torch.zeros_like(analytic))
    distance_to_base, comm_rule = decision_comm_rule_matrices(
        env,
        robot_names,
        int(num_frontiers),
        distance,
        execution_horizon_m=horizon,
    )
    return {
        "belief_astar_distance_m": distance,
        "belief_astar_distance_mask": measured,
        TRAVEL_COST_ASTAR_HISTORY_KEY: analytic,
        "travel_cost_astar_mask": analytic_mask,
        "distance_to_base_norm": distance_to_base,
        "comm_rule_risk": comm_rule,
    }
