from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from simulation_habitat.rl_explore_adapter import LiteRLExploreEnv
from st_entrygraph_lite.env import EntryGraphLiteEnv
from st_entrygraph_lite.frontier import find_frontier_clusters
from st_entrygraph_lite.habitat_map import (
    NavmeshBuildSettings,
    build_two_layer_bundle_from_occupancy,
)
from st_entrygraph_lite.maps import MapMeta, PgmMap


def _map(grid: np.ndarray, resolution: float = 0.1) -> PgmMap:
    return PgmMap(
        grid=np.asarray(grid, dtype=np.int8),
        meta=MapMeta(
            resolution=float(resolution),
            origin_xy=(0.0, 0.0),
            occupied_thresh=0.65,
            free_thresh=0.196,
        ),
    )


def test_two_layer_bundle_creates_physical_gap_without_random_obstacles():
    grid = np.ones((15, 15), dtype=np.int8)
    grid[1:-1, 1:-1] = 0
    grid[1:-1, 7] = 1
    grid[7, 7] = 0
    perception = _map(grid)
    bundle = build_two_layer_bundle_from_occupancy(
        perception,
        perception_settings=NavmeshBuildSettings(agent_radius_m=0.05),
        navigation_settings=NavmeshBuildSettings(agent_radius_m=0.30),
        apply_navigation_height_constraints=False,
    )

    assert bundle.provenance["generation_method"] == (
        "footprint_clearance_from_occupancy"
    )
    assert bundle.provenance["hidden_blocked_cells"] > 0
    assert bundle.perception_map.grid[7, 7] == 0
    assert bundle.navigation_map.grid[7, 7] == 1
    assert np.all(
        (bundle.navigation_map.grid == 0) <= (bundle.perception_map.grid == 0)
    )


def test_perception_proposes_cross_door_target_but_navigation_rejects_execution():
    grid = np.ones((15, 15), dtype=np.int8)
    grid[1:-1, 1:-1] = 0
    grid[1:-1, 7] = 1
    grid[7, 7] = 0
    bundle = build_two_layer_bundle_from_occupancy(
        _map(grid),
        perception_settings=NavmeshBuildSettings(agent_radius_m=0.05),
        navigation_settings=NavmeshBuildSettings(agent_radius_m=0.30),
        apply_navigation_height_constraints=False,
    )
    env = EntryGraphLiteEnv(
        perception_gt_map=bundle.perception_map,
        navigation_gt_map=bundle.navigation_map,
        map_provenance=bundle.provenance,
        init_pose_xy_yaw=(0.35, 0.75, 0.0),
        lidar_num_beams=8,
        lidar_max_range_m=1.0,
        planner_downsample=1,
        target_snap_radius_m=0.0,
        planner_map_source="belief_free",
        planner_unknown_policy="blocked",
    )
    env._state.grid[...] = bundle.perception_map.grid

    assert env.belief_target_is_reachable((1.15, 0.75)) is True
    execution, _, _ = env._plan_to_reachable_goal((3, 7), (11, 7))

    assert execution is None
    assert env.planner_contract["frontier_navigation_prefiltered"] is False
    assert env.planner_contract["hidden_blocked_cells"] > 0


def test_medoid_standoff_and_nms_keep_spaced_free_representatives():
    grid = np.ones((30, 102), dtype=np.int16)
    grid[6:13, 6:96] = 0
    for x in range(6, 96):
        grid[13, x] = -1

    def grid_to_world(x: int, y: int) -> tuple[float, float]:
        return (float(x) * 0.1, float(y) * 0.1)

    clusters = find_frontier_clusters(
        grid,
        grid_to_world,
        min_cluster_size=5,
        max_cluster_size=30,
        representative_mode="medoid_standoff",
        standoff_distance_m=0.3,
        resolution_m=0.1,
        min_spacing_m=1.5,
    )

    assert len(clusters) == 3
    centroids = [np.asarray(cluster.centroid_xy) for cluster in clusters]
    assert all(
        float(np.linalg.norm(first - second)) >= 1.5
        for index, first in enumerate(centroids)
        for second in centroids[index + 1 :]
    )
    for x_m, y_m in (cluster.centroid_xy for cluster in clusters):
        gx, gy = int(round(x_m / 0.1)), int(round(y_m / 0.1))
        assert grid[gy, gx] == 0
        assert gy < 12


def test_hidden_execution_failure_registers_auditable_cooldown():
    adapter = object.__new__(LiteRLExploreEnv)
    adapter.frontier_failure_cooldown_updates = 8
    adapter.frontier_failure_cooldown_radius_m = 1.0
    adapter._frontier_failure_cooldowns = []
    adapter._frontier_failure_cooldown_events = 0
    adapter._step_count = 3
    info = {
        "planning_reachable": False,
        "planning_failure_reason": "no_reachable_belief_free_goal",
    }

    adapter._register_frontier_execution_failures(
        {"robot_1": info}, {"robot_1": (2.0, 3.0)}
    )
    cooled_cluster = SimpleNamespace(
        centroid=SimpleNamespace(x=2.2, y=3.1)
    )

    assert adapter._frontier_is_execution_cooled(cooled_cluster) is True
    assert (
        adapter._frontier_is_execution_cooled(
            cooled_cluster, robot_name="robot_1"
        )
        is True
    )
    assert (
        adapter._frontier_is_execution_cooled(
            cooled_cluster, robot_name="robot_2"
        )
        is False
    )
    assert adapter._frontier_failure_cooldown_events == 1
    assert info["frontier_cooldown_registered"] is True
    assert adapter._frontier_failure_cooldowns[0]["expires_step"] == 12
