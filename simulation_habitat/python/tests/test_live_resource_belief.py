"""Live server resource belief behavior for LiteRLExploreEnv."""
from pathlib import Path

import numpy as np
import pytest

from simulation_habitat import make_lite_rl_explore_env

_REPO = Path(__file__).resolve().parents[2]
_MAPS = sorted((_REPO / "data" / "maps").glob("*/map.yaml"))

pytestmark = pytest.mark.skipif(not _MAPS, reason="no bundled lite map available")


def _map() -> str:
    return str(_MAPS[0])


def _targets(env):
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    if not frontiers:
        return {name: None for name in env.robot_names}
    return {
        name: (
            float(frontiers[idx % len(frontiers)].centroid.x),
            float(frontiers[idx % len(frontiers)].centroid.y),
        )
        for idx, name in enumerate(env.robot_names)
    }


def _resource_series(env, steps: int = 6):
    series = []
    for _ in range(steps):
        series.append({name: dict(env._server_resource_state[name]) for name in env.robot_names})
        env.step_targets(_targets(env))
    return series


def test_default_off_keeps_legacy_frozen_server_resource_belief():
    env = make_lite_rl_explore_env(num_agents=2, map_yaml=_map(), seed=7, max_steps=20)
    try:
        env.reset()
        assert env.live_resource_belief is False
        series = _resource_series(env)
        first = series[0]
        for snapshot in series[1:]:
            assert snapshot == first
    finally:
        env.close()


def test_live_belief_without_delivery_tracks_true_resources_immediately():
    env = make_lite_rl_explore_env(
        num_agents=2,
        map_yaml=_map(),
        seed=7,
        max_steps=20,
        live_resource_belief=True,
        simulate_comm_delivery=False,
    )
    try:
        env.reset()
        series = _resource_series(env, steps=8)
        robot = env.robot_names[0]
        battery = np.asarray([snapshot[robot]["battery_soc"] for snapshot in series], dtype=np.float32)
        cpu = np.asarray([snapshot[robot]["cpu_usage"] for snapshot in series], dtype=np.float32)
        comm = np.asarray([snapshot[robot]["comm_quality"] for snapshot in series], dtype=np.float32)

        assert np.all(np.diff(battery) <= 1e-5), battery.tolist()
        assert float(battery[0] - battery[-1]) > 0.0
        assert float(np.std(cpu)) > 0.0
        assert float(np.std(comm)) > 0.0

        true_pose = env.robot_positions_dict[robot]
        server_pose = env._server_robot_positions[robot]
        np.testing.assert_allclose(server_pose, true_pose, rtol=0.0, atol=1e-6)
    finally:
        env.close()


def test_live_belief_with_delivery_lags_true_pose_and_comm_quality():
    env = make_lite_rl_explore_env(
        num_agents=2,
        map_yaml=_map(),
        seed=7,
        max_steps=20,
        live_resource_belief=True,
        simulate_comm_delivery=True,
        comm_max_range_m=6.0,
    )
    try:
        env.reset()
        stale_seen = False
        comm_mismatch_seen = False
        for _ in range(8):
            env.step_targets(_targets(env))
            state = env.get_visualization_state()
            for idx, robot in enumerate(env.robot_names):
                stale_seen = stale_seen or bool(state["agents"][robot]["pose_stale"])
                qos = env.communication_qos[idx]
                true_quality = env._comm_quality_from_qos(idx, qos)
                belief_quality = float(env._server_resource_state[robot]["comm_quality"])
                comm_mismatch_seen = comm_mismatch_seen or abs(true_quality - belief_quality) > 1e-6

        assert stale_seen
        assert comm_mismatch_seen
    finally:
        env.close()
