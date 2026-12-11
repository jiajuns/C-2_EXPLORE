"""Named, shared environment profiles for collection and evaluation."""

from __future__ import annotations

import math
from typing import Any, Dict


REALISM_PROFILES = (
    "legacy",
    "guohua_v1",
    "guohua_v2_reachability",
    "guohua_v3_frontier_navmesh",
    "guohua_v3_team_belief",
)


def realism_environment_kwargs(profile: str) -> Dict[str, Any]:
    """Return a fresh kwargs dictionary for a named simulator profile."""

    normalized = str(profile).strip().lower()
    if normalized == "legacy":
        return {}
    if normalized in {
        "guohua_v1",
        "guohua_v2_reachability",
        "guohua_v3_frontier_navmesh",
        "guohua_v3_team_belief",
    }:
        kwargs = {
            "lidar_fov_rad": math.radians(216.0),
            "lidar_max_range_m": 8.0,
            "frontier_segment_length_m": 8.0,
            "orient_to_frontier": True,
            "nominal_angular_speed_radps": 1.0,
            "min_step_time_s": 0.1,
            "synchronize_multi_robot_time": True,
            "simulate_comm_delivery": True,
            "strict_map_delivery": True,
            "live_resource_belief": True,
        }
        if normalized in {
            "guohua_v2_reachability",
            "guohua_v3_frontier_navmesh",
            "guohua_v3_team_belief",
        }:
            kwargs.update(
                {
                    "planner_map_source": "belief_free",
                    "planner_unknown_policy": "blocked",
                    "planner_inflation_radius_m": 0.20,
                }
            )
        if normalized in {
            "guohua_v3_frontier_navmesh",
            "guohua_v3_team_belief",
        }:
            kwargs.update(
                {
                    # Archived map assets already encode the robot footprint.
                    # Reuse that radius-aware occupancy directly instead of
                    # shrinking free space a second time with a radius delta.
                    "two_layer_map": False,
                    "planner_inflation_radius_m": 0.0,
                    "frontier_segment_length_m": 3.0,
                    "frontier_fallback_min_cluster_size": 1,
                    "frontier_representative_mode": "medoid_standoff",
                    "frontier_standoff_distance_m": 0.30,
                    "frontier_min_spacing_m": 1.5,
                    "frontier_failure_cooldown_updates": 8,
                    "frontier_failure_cooldown_radius_m": 0.5,
                }
            )
        if normalized == "guohua_v3_team_belief":
            kwargs["team_belief_planning"] = True
        return kwargs
    raise ValueError(
        f"unknown realism profile {profile!r}; expected one of {REALISM_PROFILES}"
    )
