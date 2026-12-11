"""Regression tests for counterfactual rollout state isolation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from simulation_habitat import make_lite_rl_explore_env
from simulation_habitat.lite_visual_env import (
    _coverage_rate_against_ground_truth,
)


_REPO = Path(__file__).resolve().parents[2]
_MAPS = sorted((_REPO / "data" / "maps").glob("*/map.yaml"))

pytestmark = pytest.mark.skipif(not _MAPS, reason="no bundled lite map available")


def _map() -> str:
    return str(_MAPS[0])


def _array_digest(value) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _frontier_signature(frontiers) -> tuple:
    return tuple(
        (
            int(frontier.id),
            round(float(frontier.centroid.x), 9),
            round(float(frontier.centroid.y), 9),
            int(frontier.size),
        )
        for frontier in frontiers
    )


def _state_signature(env) -> dict:
    visual = env.visual_env
    return {
        "coverage_rate": float(env.coverage_rate),
        "step_count": int(env._step_count),
        "time_seconds": float(env.time_seconds),
        "path_length_meters": float(env.path_length_meters),
        "global_map": _array_digest(env.global_map),
        "server_global_map": _array_digest(env.server_global_map),
        "server_maps": {
            name: _array_digest(grid)
            for name, grid in sorted(env._server_maps.items())
        },
        "robot_local_maps": {
            name: _array_digest(grid)
            for name, grid in sorted(env.robot_local_maps.items())
        },
        "robot_positions": {
            name: tuple(float(v) for v in env.robot_positions_dict[name])
            for name in env.robot_names
        },
        "server_positions": {
            name: tuple(float(v) for v in env._server_robot_positions[name])
            for name in env.robot_names
        },
        "frontiers": _frontier_signature(env.selected_frontiers),
        "env_rng": json.dumps(env._rng.bit_generator.state, sort_keys=True),
        "visual_rng": json.dumps(
            visual._rng.bit_generator.state, sort_keys=True
        ),
        "map_update_queue": tuple(
            (
                float(delivery_time),
                str(robot_name),
                _array_digest(payload),
                None if diff_mask is None else _array_digest(diff_mask),
            )
            for delivery_time, robot_name, payload, diff_mask in env._map_update_queue
        ),
        "robot_status_queue": repr(env._robot_status_queue),
        "server_resource_state": repr(env._server_resource_state),
        "power_status": tuple(
            tuple(sorted(vars(value).items())) for value in env.power_status
        ),
        "communication_qos": tuple(
            tuple(sorted(vars(value).items())) for value in env.communication_qos
        ),
        "lite_envs": tuple(
            (
                tuple(float(v) for v in lite.pose),
                float(lite.time_s),
                _array_digest(lite._state.grid),
                tuple(tuple(float(v) for v in p) for p in lite._trajectory_world_xy),
                tuple(tuple(float(v) for v in p) for p in lite._last_plan_world_xy),
                len(lite._last_frontiers),
                json.dumps(lite._rng.bit_generator.state, sort_keys=True),
            )
            for lite in visual._lite_envs
        ),
    }


def _targets(env):
    frontiers = list(env.selected_frontiers)
    assert frontiers, "bundled test map must expose at least one frontier"
    return {
        name: (
            float(frontiers[index % len(frontiers)].centroid.x),
            float(frontiers[index % len(frontiers)].centroid.y),
        )
        for index, name in enumerate(env.robot_names)
    }


def test_coverage_uses_observed_true_free_intersection():
    ground_truth = np.asarray(
        [
            [0, 0, 1],
            [0, 1, 1],
        ],
        dtype=np.int16,
    )
    observed = np.asarray(
        [
            [0, -1, 0],
            [0, 0, 0],
        ],
        dtype=np.int16,
    )

    # Four cells are labelled free by the belief map, but only two are true
    # free cells.  The old formula returned 4/3 > 1.
    assert _coverage_rate_against_ground_truth(observed, ground_truth) == pytest.approx(
        2.0 / 3.0
    )


@pytest.mark.parametrize("simulate_comm_delivery", [False, True])
def test_snapshot_restore_is_bit_exact_for_visual_rollout_state(
    simulate_comm_delivery,
):
    env = make_lite_rl_explore_env(
        num_agents=2,
        map_yaml=_map(),
        seed=7,
        max_steps=20,
        target_switch_replan_distance_m=1.0,
        simulate_comm_delivery=simulate_comm_delivery,
        comm_max_range_m=3.0 if simulate_comm_delivery else None,
        live_resource_belief=simulate_comm_delivery,
    )
    try:
        env.reset()
        before = _state_signature(env)
        snapshot = env.snapshot_state()

        env.step_targets(_targets(env))
        assert _state_signature(env) != before

        env.restore_state(snapshot)
        assert _state_signature(env) == before
    finally:
        env.close()


@pytest.mark.parametrize("simulate_comm_delivery", [False, True])
def test_fork_step_and_close_cannot_mutate_root_rollout(
    simulate_comm_delivery,
):
    env = make_lite_rl_explore_env(
        num_agents=2,
        map_yaml=_map(),
        seed=11,
        max_steps=20,
        target_switch_replan_distance_m=1.0,
        simulate_comm_delivery=simulate_comm_delivery,
        comm_max_range_m=3.0 if simulate_comm_delivery else None,
        live_resource_belief=simulate_comm_delivery,
    )
    branch = None
    try:
        env.reset()
        before = _state_signature(env)
        branch = env.fork()

        assert branch is not env
        assert branch.visual_env is not env.visual_env
        assert all(
            forked is not root
            for forked, root in zip(
                branch.visual_env._lite_envs,
                env.visual_env._lite_envs,
            )
        )

        branch.step_targets(_targets(branch))
        assert _state_signature(branch) != before
        assert _state_signature(env) == before

        branch.close()
        branch = None
        env.step_targets(_targets(env))
        assert _state_signature(env) != before
    finally:
        if branch is not None:
            branch.close()
        env.close()
