"""Limited-FOV frontier arrivals should face the belief-unknown side."""

from __future__ import annotations

import math

import numpy as np
import pytest

from st_entrygraph_lite.env import EntryGraphLiteEnv
from st_entrygraph_lite.maps import MapMeta, PgmMap


class _StubState:
    def __init__(self, grid: np.ndarray):
        self.grid = grid

    @staticmethod
    def grid_to_world(x: int, y: int) -> tuple[float, float]:
        return float(x), float(y)


def _yaw_for(grid: np.ndarray, goal: tuple[int, int]) -> float | None:
    env = object.__new__(EntryGraphLiteEnv)
    env._state = _StubState(grid)
    return EntryGraphLiteEnv._frontier_observation_yaw(env, goal)


def test_frontier_yaw_faces_unknown_to_the_east():
    grid = np.zeros((25, 25), dtype=np.int16)
    grid[:, 13:] = -1

    yaw = _yaw_for(grid, (12, 12))

    assert yaw == pytest.approx(0.0, abs=1.0e-6)


def test_frontier_yaw_faces_unknown_to_the_north():
    grid = np.zeros((25, 25), dtype=np.int16)
    grid[13:, :] = -1

    yaw = _yaw_for(grid, (12, 12))

    assert yaw == pytest.approx(math.pi / 2.0, abs=1.0e-6)


def test_non_frontier_target_has_no_automatic_yaw():
    grid = np.zeros((25, 25), dtype=np.int16)

    assert _yaw_for(grid, (12, 12)) is None


def _entry_env(
    *,
    yaw: float = 0.0,
    orient_to_frontier: bool = False,
    nominal_angular_speed_radps: float | None = None,
    min_step_time_s: float = 0.0,
) -> EntryGraphLiteEnv:
    ground_truth = PgmMap(
        grid=np.zeros((25, 25), dtype=np.int8),
        meta=MapMeta(
            resolution=1.0,
            origin_xy=(0.0, 0.0),
            occupied_thresh=0.65,
            free_thresh=0.196,
        ),
    )
    return EntryGraphLiteEnv(
        gt_map=ground_truth,
        init_pose_xy_yaw=(12.5, 12.5, yaw),
        lidar_num_beams=61,
        lidar_fov_rad=math.radians(216.0),
        lidar_max_range_m=4.0,
        orient_to_frontier=orient_to_frontier,
        nominal_angular_speed_radps=nominal_angular_speed_radps,
        min_step_time_s=min_step_time_s,
        planner_downsample=1,
    )


def test_zero_distance_action_advances_realism_control_period():
    env = _entry_env(min_step_time_s=0.1)
    env._state.grid.fill(0)

    _, _, _, info = env.step_to_position((12.5, 12.5))

    assert env.time_s == pytest.approx(0.1)
    assert info["execution_end_time_s"] - info["execution_start_time_s"] == pytest.approx(0.1)


def test_automatic_frontier_turn_is_timed_and_faces_post_motion_belief():
    env = _entry_env(
        yaw=math.pi,
        orient_to_frontier=True,
        nominal_angular_speed_radps=1.0,
        min_step_time_s=0.1,
    )
    env._state.grid.fill(0)
    env._state.grid[:, 13:] = -1

    _, _, _, info = env.step_to_position((12.5, 12.5))

    assert info["auto_frontier_yaw"] is True
    assert info["target_yaw"] == pytest.approx(0.0, abs=1.0e-6)
    assert env.pose[2] == pytest.approx(0.0, abs=1.0e-6)
    assert env.time_s == pytest.approx(math.pi, abs=1.0e-4)
