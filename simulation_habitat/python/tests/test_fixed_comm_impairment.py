"""Controlled communication impairment for paired robustness rollouts."""

from pathlib import Path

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
            float(frontiers[index % len(frontiers)].centroid.x),
            float(frontiers[index % len(frontiers)].centroid.y),
        )
        for index, name in enumerate(env.robot_names)
    }


def _env(*, latency_ms: float, packet_loss_percent: float):
    return make_lite_rl_explore_env(
        num_agents=2,
        map_yaml=_map(),
        seed=17,
        max_steps=10,
        simulate_comm_delivery=True,
        strict_map_delivery=True,
        live_resource_belief=True,
        comm_max_range_m=1.0e6,
        comm_fixed_latency_ms=latency_ms,
        comm_fixed_packet_loss_percent=packet_loss_percent,
    )


def test_fixed_impairment_reaches_qos_metrics_and_delivery_queues():
    env = _env(latency_ms=100.0, packet_loss_percent=10.0)
    try:
        env.reset()
        env.step_targets(_targets(env))
        state = env.get_visualization_state()

        assert state["comm_fixed_latency_ms"] == pytest.approx(100.0)
        assert state["comm_fixed_packet_loss_percent"] == pytest.approx(10.0)
        assert state["comm_packet_accounting"] == "binomial_exact"
        for qos in env.communication_qos:
            assert qos.latency_ms == pytest.approx(100.0)
            assert qos.packet_loss_percent == pytest.approx(10.0)
        for agent in state["agents"].values():
            assert agent["comm_latency_mean"] == pytest.approx(100.0)
            assert agent["comm_packet_loss_rate"] == pytest.approx(0.1)

        counters = state["comm_delivery_counters"]
        assert counters["map_packets_attempted"] > 0
        assert counters["status_packets_attempted"] > 0
        assert counters["map_updates_enqueued"] >= counters["map_updates_delivered"]
        assert counters["status_updates_enqueued"] >= counters["status_updates_delivered"]
    finally:
        env.close()


def test_one_hundred_percent_loss_drops_every_counted_packet():
    env = _env(latency_ms=300.0, packet_loss_percent=100.0)
    try:
        env.reset()
        env.step_targets(_targets(env))
        counters = env.get_visualization_state()["comm_delivery_counters"]

        assert counters["map_packets_attempted"] > 0
        assert counters["map_packets_dropped"] == counters["map_packets_attempted"]
        assert counters["status_packets_attempted"] > 0
        assert counters["status_packets_dropped"] == counters["status_packets_attempted"]
        assert counters["map_updates_enqueued"] == 0
        assert counters["status_updates_enqueued"] == 0
    finally:
        env.close()


def test_fixed_conditions_use_common_packet_random_numbers():
    nominal = _env(latency_ms=100.0, packet_loss_percent=0.0)
    degraded = _env(latency_ms=100.0, packet_loss_percent=30.0)
    try:
        nominal.reset()
        degraded.reset()
        assert nominal._rng.bit_generator.state == degraded._rng.bit_generator.state
        nominal_counts = nominal.get_visualization_state()[
            "comm_delivery_counters"
        ]
        degraded_counts = degraded.get_visualization_state()[
            "comm_delivery_counters"
        ]
        assert nominal_counts["map_packets_attempted"] == degraded_counts[
            "map_packets_attempted"
        ]
        assert nominal_counts["status_packets_attempted"] == degraded_counts[
            "status_packets_attempted"
        ]
    finally:
        nominal.close()
        degraded.close()


@pytest.mark.parametrize(
    ("latency_ms", "loss_percent", "message"),
    [
        (-1.0, 0.0, "comm_fixed_latency_ms"),
        (float("inf"), 0.0, "comm_fixed_latency_ms"),
        (8.0, -0.1, "comm_fixed_packet_loss_percent"),
        (8.0, 100.1, "comm_fixed_packet_loss_percent"),
    ],
)
def test_fixed_impairment_validation(latency_ms, loss_percent, message):
    with pytest.raises(ValueError, match=message):
        env = _env(
            latency_ms=latency_ms,
            packet_loss_percent=loss_percent,
        )
        env.close()
