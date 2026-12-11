"""Frontier target lifecycle regressions for the Lite adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from simulation_habitat import make_lite_rl_explore_env


_REPO = Path(__file__).resolve().parents[2]
_MAPS = sorted((_REPO / "data" / "maps").glob("*/map.yaml"))

pytestmark = pytest.mark.skipif(not _MAPS, reason="no bundled lite map available")


def _make_env():
    return make_lite_rl_explore_env(
        num_agents=1,
        map_yaml=str(_MAPS[0]),
        max_steps=10,
        max_step_distance_m=0.2,
        seed=7,
    )


def _frontier_target(env) -> tuple[float, float]:
    frontiers = list(env.selected_frontiers)
    if not frontiers:
        pytest.skip("bundled map produced no initial frontier")
    robot_pos = np.asarray(env.robot_positions_dict[env.robot_names[0]][:2])
    frontier = max(
        frontiers,
        key=lambda item: float(
            np.linalg.norm(
                robot_pos
                - np.asarray([item.centroid.x, item.centroid.y], dtype=np.float32)
            )
        ),
    )
    return float(frontier.centroid.x), float(frontier.centroid.y)


def test_unmatched_stale_frontier_is_rejected_without_motion():
    env = _make_env()
    try:
        env.reset()
        robot_name = env.robot_names[0]
        stale_target = _frontier_target(env)

        # Model the next frontier generation no longer containing a coordinate
        # retained by a caller. The execution API must not treat it as an
        # arbitrary navigation target.
        env.selected_frontiers = []
        env.frontier_clusters.clusters = []
        before = np.asarray(env.robot_positions_dict[robot_name]).copy()

        _, _, _, info = env.step_targets({robot_name: stale_target})

        after = np.asarray(env.robot_positions_dict[robot_name])
        np.testing.assert_allclose(after, before, rtol=0.0, atol=0.0)
        robot_info = info["infos_by_robot"][robot_name]
        assert robot_info["reason"] == "stale_frontier"
        assert robot_info["stale_frontier"] is True
        assert robot_info["rejected_target"] == pytest.approx(stale_target)
        assert info["rejected_targets"][robot_name] == pytest.approx(stale_target)
        assert env.last_goal_positions[robot_name] is None
    finally:
        env.close()


def test_live_frontier_outside_model_top_k_is_not_rejected():
    env = _make_env()
    try:
        env.reset()
        robot_name = env.robot_names[0]
        target = _frontier_target(env)
        live_clusters = list(env.frontier_clusters.clusters)
        matched = env._cluster_for_target_xy(
            target[0],
            target[1],
            clusters=live_clusters,
        )
        assert matched is not None

        # Simulate top-k eviction while retaining the complete current
        # frontier generation. Execution must continue the live target.
        env.selected_frontiers = [
            cluster for cluster in live_clusters if cluster is not matched
        ][:1]
        before = np.asarray(env.robot_positions_dict[robot_name]).copy()

        _, _, _, info = env.step_targets({robot_name: target})

        after = np.asarray(env.robot_positions_dict[robot_name])
        assert float(np.linalg.norm(after[:2] - before[:2])) > 0.0
        assert info["rejected_targets"] == {}
        assert robot_name not in info.get("manual_override_robots", ())
    finally:
        env.close()


def test_none_target_clears_goal_and_records_missing_intent():
    env = _make_env()
    try:
        env.reset()
        robot_name = env.robot_names[0]
        target = _frontier_target(env)

        env.step_targets({robot_name: target})
        assert env.last_goal_positions[robot_name] is not None
        assert env.short_term_memories[robot_name].pending_target is not None

        env.step_targets({robot_name: None})

        memory = env.short_term_memories[robot_name]
        assert env.last_cluster_assignments[robot_name] == -1
        assert env.last_goal_positions[robot_name] is None
        assert memory.pending_target is None
        assert list(memory.target_present)[-1] is False
    finally:
        env.close()


def test_explicit_manual_override_still_allows_arbitrary_target():
    env = _make_env()
    try:
        env.reset()
        robot_name = env.robot_names[0]
        manual_target = _frontier_target(env)
        env.selected_frontiers = []
        before = np.asarray(env.robot_positions_dict[robot_name]).copy()

        _, _, _, info = env.step_targets(
            {robot_name: manual_target},
            allow_manual_override=True,
        )

        after = np.asarray(env.robot_positions_dict[robot_name])
        assert float(np.linalg.norm(after[:2] - before[:2])) > 0.0
        assert info["rejected_targets"] == {}
        assert robot_name in info["manual_override_robots"]
    finally:
        env.close()
