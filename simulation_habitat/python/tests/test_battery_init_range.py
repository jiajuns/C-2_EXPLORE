"""Behavioral test for the battery_init_soc_range knob on LiteRLExploreEnv.

Default (None) keeps the historical constant-100% start; a (lo, hi) range makes
each robot draw an independent starting SoC in [lo, hi] so the battery channel
carries real cross-episode variance. Uses a bundled lite map (pure-2D, no Habitat).
"""
from pathlib import Path

import pytest

# simulation_habitat/data/maps/<scene>/map.yaml, relative to this file
_REPO = Path(__file__).resolve().parents[2]
_MAPS = sorted((_REPO / "data" / "maps").glob("*/map.yaml"))

pytestmark = pytest.mark.skipif(not _MAPS, reason="no bundled lite map available")

from simulation_habitat import make_lite_rl_explore_env


def _map() -> str:
    return str(_MAPS[0])


def test_default_start_is_full_soc():
    env = make_lite_rl_explore_env(num_agents=2, map_yaml=_map())
    try:
        env.reset()
        socs = [float(ps.soc_percent) for ps in env.power_status]
        assert all(abs(s - 100.0) < 1e-6 for s in socs), socs
    finally:
        env.close()


def test_soc_range_randomizes_within_bounds():
    env = make_lite_rl_explore_env(
        num_agents=2, map_yaml=_map(), battery_init_soc_range=(20.0, 80.0)
    )
    try:
        env.reset()
        socs = [float(ps.soc_percent) for ps in env.power_status]
        assert all(20.0 <= s <= 80.0 for s in socs), socs
        # two robots draw independently -> not the frozen constant
        assert socs[0] != socs[1], socs
    finally:
        env.close()


def test_invalid_range_rejected():
    with pytest.raises(ValueError):
        make_lite_rl_explore_env(
            num_agents=2, map_yaml=_map(), battery_init_soc_range=(80.0, 20.0)
        )
