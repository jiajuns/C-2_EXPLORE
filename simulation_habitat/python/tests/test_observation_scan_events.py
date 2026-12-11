"""True ray-cell provenance for evaluator-only observation redundancy."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from simulation_habitat import make_lite_rl_explore_env
from st_entrygraph_lite.env import EntryGraphLiteEnv
from st_entrygraph_lite.grid import (
    OccupancyGridState,
    update_from_lidar_rays,
    update_from_range_scan,
)
from st_entrygraph_lite.maps import MapMeta, PgmMap


_REPO = Path(__file__).resolve().parents[2]
_MAPS = sorted((_REPO / "data" / "maps").glob("*/map.yaml"))


def _map() -> PgmMap:
    grid = np.zeros((21, 21), dtype=np.int8)
    grid[[0, -1], :] = 1
    grid[:, [0, -1]] = 1
    return PgmMap(
        grid=grid,
        meta=MapMeta(
            resolution=1.0,
            origin_xy=(0.0, 0.0),
            occupied_thresh=0.65,
            free_thresh=0.196,
        ),
    )


def _env(*, record: bool) -> EntryGraphLiteEnv:
    return EntryGraphLiteEnv(
        gt_map=_map(),
        init_pose_xy_yaw=(5.5, 10.5, 0.0),
        lidar_num_beams=17,
        lidar_fov_rad=math.pi,
        lidar_max_range_m=6.0,
        planner_downsample=1,
        record_observation_events=record,
    )


def test_grid_ray_cells_deduplicate_repeated_beams_and_include_hit():
    state = OccupancyGridState(
        resolution=1.0,
        origin_xy=(0.0, 0.0),
        grid=np.full((5, 5), -1, dtype=np.int16),
    )
    ground_truth = np.zeros((5, 5), dtype=np.int8)
    ground_truth[2, 4] = 1
    ray = ((0, 2), (4, 2))

    observed = update_from_lidar_rays(
        state, ground_truth, [ray, ray, ray]
    )

    assert observed == {(2, col) for col in range(5)}
    assert state.grid[2].tolist() == [0, 0, 0, 0, 1]


def test_range_scan_cells_include_free_ray_and_occupied_hit_once():
    state = OccupancyGridState(
        resolution=1.0,
        origin_xy=(0.0, 0.0),
        grid=np.full((5, 5), -1, dtype=np.int16),
    )

    observed = update_from_range_scan(
        state,
        (0.5, 2.5, 0.0),
        np.asarray([0.0, 0.0], dtype=np.float32),
        np.asarray([4.0, 4.0], dtype=np.float32),
        np.asarray([True, True], dtype=bool),
        4.0,
    )

    assert observed == {(2, col) for col in range(5)}
    assert state.grid[2].tolist() == [0, 0, 0, 0, 1]


def test_habitat_range_scan_source_emits_the_same_cell_contract():
    beam_count = 5

    def scan_provider(_pose):
        return {
            "ranges_m": np.full(beam_count, 2.0, dtype=np.float32),
            "hit_mask": np.ones(beam_count, dtype=bool),
        }

    env = EntryGraphLiteEnv(
        gt_map=_map(),
        init_pose_xy_yaw=(5.5, 10.5, 0.0),
        lidar_num_beams=beam_count,
        lidar_fov_rad=math.pi / 2.0,
        lidar_max_range_m=4.0,
        scan_source="habitat_lidar",
        scan_provider=scan_provider,
        planner_downsample=1,
        record_observation_events=True,
    )

    env.reset()
    event = env.observation_scan_events[0]

    assert event["scan_source"] == "habitat_lidar"
    assert event["observed_cell_count"] > 0
    assert event["observed_cell_count"] == len(event["observed_cells_rc"])


def test_scan_event_retention_is_opt_in_and_does_not_change_physics():
    baseline = _env(record=False)
    recorded = _env(record=True)

    baseline_reset = baseline.reset()
    recorded_reset = recorded.reset()

    np.testing.assert_array_equal(
        baseline_reset["occupancy"], recorded_reset["occupancy"]
    )
    assert baseline.observation_scan_events == []
    reset_events = recorded.observation_scan_events
    assert len(reset_events) == 1
    assert reset_events[0]["scan_source"] == "grid"
    assert reset_events[0]["capture_time_s"] == 0.0
    assert reset_events[0]["observed_cell_count"] == len(
        reset_events[0]["observed_cells_rc"]
    )

    baseline_result = baseline.step_to_position((15.5, 10.5))
    recorded_result = recorded.step_to_position((15.5, 10.5))

    np.testing.assert_array_equal(
        baseline_result[0]["occupancy"], recorded_result[0]["occupancy"]
    )
    assert baseline_result[1] == recorded_result[1]
    assert baseline_result[2] == recorded_result[2]
    assert baseline_result[3]["attempt"] == recorded_result[3]["attempt"]


def test_each_physical_scan_returns_and_retains_the_same_deduplicated_cells():
    env = _env(record=True)
    env.reset()
    env.begin_observation_step()

    returned = env._scan_once(capture_time_s=2.5)

    assert env.observation_scan_events == [returned]
    assert returned["capture_time_s"] == 2.5
    assert returned["observed_cell_count"] == len(
        returned["observed_cells_rc"]
    )


def test_normal_action_records_intermediate_and_final_scans_with_real_times():
    env = _env(record=True)
    env.reset()

    _, _, _, info = env.step_to_position((15.5, 10.5))
    events = env.observation_scan_events

    assert len(events) > 1
    assert len(events) == len(info["intermediate_capture_times_s"]) + 1
    assert [event["capture_time_s"] for event in events[:-1]] == info[
        "intermediate_capture_times_s"
    ]
    assert events[-1]["capture_time_s"] == info["execution_end_time_s"]
    assert all(event["scan_source"] == "grid" for event in events)
    assert all(
        len(set(event["observed_cells_rc"]))
        == event["observed_cell_count"]
        for event in events
    )


def test_fast_scan_keeps_only_final_scan_and_clears_previous_macro_events():
    env = _env(record=True)
    env.reset()
    env.step_to_position((15.5, 10.5))
    assert len(env.observation_scan_events) > 1

    env._fast_scan = True
    _, _, _, info = env.step_to_position((5.5, 10.5))
    events = env.observation_scan_events

    assert len(info["intermediate_capture_times_s"]) > 0
    assert len(events) == 1
    assert events[0]["capture_time_s"] == info["execution_end_time_s"]


def test_counterfactual_branch_scan_events_do_not_leak_to_live_env():
    env = _env(record=True)
    env.reset()
    live_events = env.observation_scan_events

    branch = env.fork()
    branch.step_to_position((15.5, 10.5))

    assert branch.observation_scan_events == []
    assert env.observation_scan_events == live_events


def test_snapshot_restore_reinstates_live_scan_event_boundary():
    env = _env(record=True)
    env.reset()
    reset_events = env.observation_scan_events
    snapshot = env.snapshot_state()

    env.step_to_position((15.5, 10.5))
    assert env.observation_scan_events != reset_events

    env.restore_state(snapshot)
    assert env.observation_scan_events == reset_events


@pytest.mark.skipif(not _MAPS, reason="no bundled lite map available")
def test_rl_step_exposes_events_only_through_evaluator_contract():
    env = make_lite_rl_explore_env(
        num_agents=2,
        map_yaml=str(_MAPS[0]),
        seed=17,
        max_steps=4,
        lidar_num_beams=17,
        lidar_max_range_m=4.0,
    )
    try:
        env.set_observation_event_recording(True)
        env.reset()
        model_observations_before = {
            name: value.copy()
            for name, value in env.get_observations().items()
        }
        reset_events = env.get_last_observation_events()
        assert reset_events
        assert {event["step"] for event in reset_events} == {0}
        assert {event["robot_id"] for event in reset_events} == set(
            env.robot_names
        )

        # Reading evaluator provenance is detached and cannot alter any actor
        # observation tensor.
        reset_events[0]["observed_cells_rc"] = ()
        for name, value in model_observations_before.items():
            np.testing.assert_array_equal(env.get_observations()[name], value)

        frontiers = list(env.selected_frontiers)
        assert frontiers
        target_map = {
            name: (
                float(frontiers[index % len(frontiers)].centroid.x),
                float(frontiers[index % len(frontiers)].centroid.y),
            )
            for index, name in enumerate(env.robot_names)
        }
        env._fast_scan = True
        assert all(
            lite_env._fast_scan for lite_env in env.visual_env._lite_envs
        )
        _, _, _, info = env.step_targets(target_map)

        contract = info["observation_event_contract"]
        assert contract["enabled"] is True
        assert contract["model_input"] is False
        assert info["observation_events"] == env.get_last_observation_events()
        assert {event["step"] for event in info["observation_events"]} == {1}
        assert len(info["observation_events"]) == len(env.robot_names)
    finally:
        env.close()


@pytest.mark.skipif(not _MAPS, reason="no bundled lite map available")
def test_rl_recording_on_off_is_bit_exact_for_policy_state_and_execution():
    kwargs = {
        "num_agents": 2,
        "map_yaml": str(_MAPS[0]),
        "seed": 23,
        "max_steps": 4,
        "lidar_num_beams": 17,
        "lidar_max_range_m": 4.0,
    }
    baseline = make_lite_rl_explore_env(**kwargs)
    recorded = make_lite_rl_explore_env(**kwargs)
    try:
        recorded.set_observation_event_recording(True)
        baseline_obs = baseline.reset()
        recorded_obs = recorded.reset()
        assert baseline_obs.keys() == recorded_obs.keys()
        for name in baseline_obs:
            np.testing.assert_array_equal(baseline_obs[name], recorded_obs[name])

        baseline_frontiers = list(baseline.selected_frontiers)
        recorded_frontiers = list(recorded.selected_frontiers)
        assert [
            (item.id, item.centroid.x, item.centroid.y)
            for item in baseline_frontiers
        ] == [
            (item.id, item.centroid.x, item.centroid.y)
            for item in recorded_frontiers
        ]
        target_map = {
            name: (
                float(baseline_frontiers[index % len(baseline_frontiers)].centroid.x),
                float(baseline_frontiers[index % len(baseline_frontiers)].centroid.y),
            )
            for index, name in enumerate(baseline.robot_names)
        }

        baseline_step = baseline.step_targets(target_map)
        recorded_step = recorded.step_targets(target_map)

        assert baseline_step[1] == recorded_step[1]
        assert baseline_step[2] == recorded_step[2]
        for name in baseline_step[0]:
            np.testing.assert_array_equal(
                baseline_step[0][name], recorded_step[0][name]
            )
        np.testing.assert_array_equal(baseline.global_map, recorded.global_map)
        np.testing.assert_array_equal(
            baseline.server_global_map, recorded.server_global_map
        )
        assert baseline.path_length_meters == recorded.path_length_meters
        assert baseline.coverage_rate == recorded.coverage_rate
        assert baseline_step[3]["cluster_assignments"] == recorded_step[3][
            "cluster_assignments"
        ]
        assert baseline.get_last_observation_events() == []
        assert recorded.get_last_observation_events()
    finally:
        baseline.close()
        recorded.close()
