"""Synchronous parallel-action clock semantics for the realism profile."""

from __future__ import annotations

from simulation_habitat.lite_visual_env import MultiLiteVisualEnv


class _Clock:
    def __init__(self, time_s: float):
        self._time_s = float(time_s)

    @property
    def time_s(self) -> float:
        return float(self._time_s)


def test_parallel_step_start_times_are_aligned_when_enabled():
    env = object.__new__(MultiLiteVisualEnv)
    env._synchronize_multi_robot_time = True
    env._lite_envs = [_Clock(3.0), _Clock(8.0)]

    env._align_parallel_step_start_times()

    assert [robot.time_s for robot in env._lite_envs] == [8.0, 8.0]


def test_legacy_parallel_clocks_remain_independent_by_default():
    env = object.__new__(MultiLiteVisualEnv)
    env._synchronize_multi_robot_time = False
    env._lite_envs = [_Clock(3.0), _Clock(8.0)]

    env._align_parallel_step_start_times()

    assert [robot.time_s for robot in env._lite_envs] == [3.0, 8.0]
