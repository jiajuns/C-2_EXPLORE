from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from simulation_habitat.lite_visual_env import _resolve_default_reset_pose
from simulation_habitat.rl_explore_adapter import LiteRLExploreEnv
from st_entrygraph_lite.env import EntryGraphLiteEnv
from st_entrygraph_lite.maps import MapMeta, PgmMap


def _map(grid: np.ndarray, *, resolution: float = 1.0) -> PgmMap:
    return PgmMap(
        grid=np.asarray(grid, dtype=np.int8),
        meta=MapMeta(
            resolution=float(resolution),
            origin_xy=(0.0, 0.0),
            occupied_thresh=0.65,
            free_thresh=0.196,
        ),
    )


def _env(
    ground_truth: np.ndarray,
    *,
    planner_map_source: str,
    inflation_radius_m: float = 0.0,
) -> EntryGraphLiteEnv:
    return EntryGraphLiteEnv(
        gt_map=_map(ground_truth),
        init_pose_xy_yaw=(1.5, 4.5, 0.0),
        lidar_num_beams=8,
        lidar_max_range_m=1.0,
        target_snap_radius_m=0.0,
        planner_downsample=1,
        planner_map_source=planner_map_source,
        planner_unknown_policy=(
            "blocked" if planner_map_source == "belief_free" else "traversable"
        ),
        planner_inflation_radius_m=inflation_radius_m,
    )


def test_ground_truth_planner_crosses_unknown_but_belief_planner_rejects():
    ground_truth = np.zeros((9, 9), dtype=np.int8)
    legacy = _env(ground_truth, planner_map_source="ground_truth")
    belief = _env(ground_truth, planner_map_source="belief_free")
    for env in (legacy, belief):
        env._state.grid.fill(-1)
        env._state.grid[4, 1] = 0
        env._state.grid[4, 7] = 0

    legacy_plan, _, _ = legacy._plan_to_reachable_goal((1, 4), (7, 4))
    belief_plan, _, _ = belief._plan_to_reachable_goal((1, 4), (7, 4))

    assert legacy_plan is not None
    assert belief_plan is None


def test_false_free_belief_cannot_cross_physical_obstacle():
    ground_truth = np.zeros((9, 9), dtype=np.int8)
    ground_truth[:, 4] = 1
    env = _env(ground_truth, planner_map_source="belief_free")
    env._state.grid.fill(-1)
    env._state.grid[4, 1:8] = 0

    assert env.belief_target_is_reachable((7.5, 4.5)) is True
    # Pure belief planner plans solely from belief; physical referee stops before the wall.
    execution_plan, _, _ = env._plan_to_reachable_goal((1, 4), (7, 4))
    assert execution_plan is not None

    _, _, _, info = env.step_to_position((7.5, 4.5))
    assert info["execution_contact_event"] == "wall"
    assert info["execution_contact_xy"] == (4, 4)
    assert info["wall_collision_events"] == 1
    assert env._state.world_to_grid(env._pose[0], env._pose[1]) == (3, 4)
    assert env._state.grid[4, 4] == 1


def test_delivered_team_belief_can_unlock_planning_without_adding_gt_free_space():
    ground_truth = np.zeros((9, 9), dtype=np.int8)
    env = _env(ground_truth, planner_map_source="belief_free")
    env._state.grid.fill(-1)
    env._state.grid[4, 1] = 0
    env._state.grid[4, 7] = 0
    team_belief = np.full((9, 9), -1, dtype=np.int8)
    team_belief[4, 1:8] = 0

    assert env.belief_target_is_reachable((7.5, 4.5)) is False
    assert env.belief_target_is_reachable(
        (7.5, 4.5), planning_belief_grid=team_belief
    ) is True
    plan, _, _ = env._plan_to_reachable_goal(
        (1, 4), (7, 4), planning_belief_grid=team_belief
    )
    assert plan is not None

    ground_truth[:, 4] = 1
    blocked = _env(ground_truth, planner_map_source="belief_free")
    blocked._state.grid.fill(-1)
    blocked._state.grid[4, 1] = 0
    # Team belief planning does not read GT walls; physical execution stops at the wall.
    blocked_plan, _, _ = blocked._plan_to_reachable_goal(
        (1, 4), (7, 4), planning_belief_grid=team_belief
    )
    assert blocked_plan is not None
    _, _, _, info = blocked.step_to_position((7.5, 4.5), planning_belief_grid=team_belief)
    assert info["execution_contact_event"] == "wall"
    assert info["execution_contact_xy"] == (4, 4)
    assert blocked._state.world_to_grid(blocked._pose[0], blocked._pose[1]) == (3, 4)


def test_footprint_inflation_rejects_a_one_cell_corridor():
    ground_truth = np.zeros((9, 9), dtype=np.int8)
    ground_truth[3, :] = 1
    ground_truth[5, :] = 1
    no_inflation = _env(
        ground_truth,
        planner_map_source="belief_free",
        inflation_radius_m=0.0,
    )
    inflated = _env(
        ground_truth,
        planner_map_source="belief_free",
        inflation_radius_m=1.0,
    )
    for env in (no_inflation, inflated):
        env._state.grid[...] = ground_truth

    open_plan, _, _ = no_inflation._plan_to_reachable_goal((1, 4), (7, 4))
    blocked_plan, _, _ = inflated._plan_to_reachable_goal((1, 4), (7, 4))

    assert open_plan is not None
    assert blocked_plan is None


def test_belief_plan_cache_is_invalidated_by_state_restore():
    ground_truth = np.zeros((9, 9), dtype=np.int8)
    env = _env(ground_truth, planner_map_source="belief_free")
    env._state.grid.fill(-1)
    env._state.grid[4, 1:8] = 0
    first_plan, _, _ = env._plan_to_reachable_goal((1, 4), (7, 4))
    assert first_plan is not None

    snapshot = env.snapshot_state()
    snapshot["occupancy_grid"][4, 4] = -1
    env.restore_state(snapshot)
    second_plan, _, _ = env._plan_to_reachable_goal((1, 4), (7, 4))

    assert second_plan is None


def test_fork_keeps_belief_failure_state_isolated_and_reproducible():
    ground_truth = np.zeros((9, 9), dtype=np.int8)
    env = _env(ground_truth, planner_map_source="belief_free")
    env._state.grid.fill(-1)
    env._state.grid[4, 1:4] = 0
    env._state.grid[4, 5:8] = 0
    branch = env.fork()

    parent_plan, _, _ = env._plan_to_reachable_goal((1, 4), (7, 4))
    branch_plan, _, _ = branch._plan_to_reachable_goal((1, 4), (7, 4))
    assert parent_plan is None
    assert branch_plan is None

    branch._state.grid[4, 4] = 0
    branch._belief_plan_cache.clear()
    branch_opened_plan, _, _ = branch._plan_to_reachable_goal((1, 4), (7, 4))
    parent_still_blocked, _, _ = env._plan_to_reachable_goal((1, 4), (7, 4))
    assert branch_opened_plan is not None
    assert parent_still_blocked is None


def test_planner_contract_records_causal_reachability_settings():
    env = _env(
        np.zeros((9, 9), dtype=np.int8),
        planner_map_source="belief_free",
        inflation_radius_m=0.2,
    )

    assert env.planner_contract == {
        "map_source": "belief_free",
        "unknown_policy": "blocked",
        "inflation_radius_m": 0.2,
        "ground_truth_adds_free_space": False,
        "ground_truth_collision_constraint": False,
        "action_mask_source": "robot_local_belief",
        "action_mask_ground_truth_used": False,
    }


def test_failed_step_reports_empty_paths_and_frozen_planner_provenance():
    env = _env(np.zeros((9, 9), dtype=np.int8), planner_map_source="belief_free")
    env._state.grid.fill(-1)
    env._state.grid[4, 1] = 0
    env._state.grid[4, 7] = 0

    _, _, _, info = env._step_to_target_xy((7.5, 4.5))

    assert info["planning_reachable"] is False
    assert info["planning_failure_reason"] == "no_reachable_belief_free_goal"
    assert info["planned_path_grid"] == []
    assert info["executed_path_world_xy"] == []
    assert info["planner_contract"] == env.planner_contract


def test_action_masks_use_each_robots_visible_belief_reachability():
    adapter = object.__new__(LiteRLExploreEnv)
    adapter.robot_names = ["robot_1", "robot_2"]
    adapter.selected_frontiers = [
        SimpleNamespace(centroid=SimpleNamespace(x=1.0, y=0.0)),
        SimpleNamespace(centroid=SimpleNamespace(x=3.0, y=0.0)),
    ]
    adapter.visual_env = SimpleNamespace(
        planner_map_source="belief_free",
        _lite_envs=[
            SimpleNamespace(
                belief_target_is_reachable=lambda target: target[0] < 2.0
            ),
            SimpleNamespace(
                belief_target_is_reachable=lambda target: target[0] > 2.0
            ),
        ],
    )

    masks = adapter.get_action_masks()

    assert masks is not None
    np.testing.assert_array_equal(
        np.asarray(masks["robot_1"]), np.asarray([True, False])
    )
    np.testing.assert_array_equal(
        np.asarray(masks["robot_2"]), np.asarray([False, True])
    )


def test_action_masks_can_use_delivered_team_belief_for_every_robot():
    adapter = object.__new__(LiteRLExploreEnv)
    adapter.robot_names = ["robot_1", "robot_2"]
    adapter.selected_frontiers = [
        SimpleNamespace(centroid=SimpleNamespace(x=1.0, y=0.0)),
        SimpleNamespace(centroid=SimpleNamespace(x=3.0, y=0.0)),
    ]
    adapter.team_belief_planning = True
    adapter.server_global_map = np.zeros((3, 4), dtype=np.int8)
    calls = []

    def reachable(target, *, planning_belief_grid=None):
        calls.append((target, planning_belief_grid))
        return planning_belief_grid is adapter.server_global_map

    adapter.visual_env = SimpleNamespace(
        planner_map_source="belief_free",
        _lite_envs=[
            SimpleNamespace(belief_target_is_reachable=reachable),
            SimpleNamespace(belief_target_is_reachable=reachable),
        ],
    )

    masks = adapter.get_action_masks()

    assert masks is not None
    np.testing.assert_array_equal(np.asarray(masks["robot_1"]), [True, True])
    np.testing.assert_array_equal(np.asarray(masks["robot_2"]), [True, True])
    assert len(calls) == 4


def test_v2_reset_pose_honors_footprint_clearance_without_changing_legacy():
    ground_truth = np.zeros((9, 9), dtype=np.int8)
    ground_truth[[0, -1], :] = 1
    ground_truth[:, [0, -1]] = 1
    gt_map = _map(ground_truth)
    suggested = (1.5, 4.5, 0.25)

    legacy = _resolve_default_reset_pose(
        gt_map,
        suggested,
        np.random.default_rng(7),
        clearance_radius_m=0.0,
    )
    reachability = _resolve_default_reset_pose(
        gt_map,
        suggested,
        np.random.default_rng(7),
        clearance_radius_m=1.0,
    )

    assert legacy == suggested
    reachability_grid = gt_map.world_to_grid(reachability[0], reachability[1])
    assert 2 <= reachability_grid[0] <= 6
    assert 2 <= reachability_grid[1] <= 6
