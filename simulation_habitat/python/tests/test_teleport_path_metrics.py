"""Regression tests for fixed-A* teleport path accounting."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from simulation_habitat.rl_explore_adapter import LiteRLExploreEnv


class _TeleportVisualEnv:
    def __init__(self) -> None:
        self._last_teleport_step_infos = {}

    def teleport_positions(self, target_map):
        self._last_teleport_step_infos = {
            "robot_1": {
                "attempt": SimpleNamespace(path_length_m=1.25),
            },
            "robot_2": {
                "attempt": SimpleNamespace(path_length_m=2.75),
            },
        }
        return {"target_map": dict(target_map)}

    @staticmethod
    def observation_events_for_step(_step):
        return []


def _bind(function, instance):
    return MethodType(function, instance)


def test_teleport_targets_accumulates_real_astar_path_length():
    env = LiteRLExploreEnv.__new__(LiteRLExploreEnv)
    env.robot_names = ["robot_1", "robot_2"]
    env.visual_env = _TeleportVisualEnv()
    env._step_count = 0
    env.path_length_meters = 3.0
    env.path_length = 3.0
    env.robot_path_length_meters = {"robot_1": 1.0, "robot_2": 2.0}
    env._robot_moving_flags = {"robot_1": 0.0, "robot_2": 0.0}

    env._cluster_for_target_xy = _bind(lambda _self, _x, _y: None, env)
    env._apply_packet = _bind(lambda _self, _packet: None, env)
    env._update_short_term_memories_for_targets = _bind(
        lambda _self, _targets, _clusters: None,
        env,
    )
    env._update_action_state_for_targets = _bind(
        lambda _self, _targets, _clusters, _rewards: None,
        env,
    )

    def _build_info(_self, _clusters, _rewards, infos, _done, **_kwargs):
        return {
            "path_length_meters": float(_self.path_length_meters),
            "infos_by_robot": infos,
        }

    env._build_step_info = _bind(_build_info, env)
    env.get_observations = _bind(lambda _self: {"ok": np.asarray([1])}, env)

    _observations, _rewards, _done, info = env.teleport_targets(
        {"robot_1": (1.0, 2.0), "robot_2": (3.0, 4.0)}
    )

    assert env.path_length_meters == pytest.approx(7.0)
    assert env.path_length == pytest.approx(7.0)
    assert env.robot_path_length_meters == pytest.approx(
        {"robot_1": 2.25, "robot_2": 4.75}
    )
    assert env._robot_moving_flags == {
        "robot_1": 1.0,
        "robot_2": 1.0,
    }
    assert info["path_length_meters"] == pytest.approx(7.0)
    assert info["infos_by_robot"]["robot_1"]["mode"] == "teleport_astar"
