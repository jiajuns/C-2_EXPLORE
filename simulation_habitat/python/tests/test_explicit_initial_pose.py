from pathlib import Path

import numpy as np
import pytest

from simulation_habitat import make_lite_rl_explore_env
from st_entrygraph_lite.maps import load_ros_map


_REPO = Path(__file__).resolve().parents[2]
_MAPS = sorted((_REPO / "data" / "maps").glob("*/map.yaml"))

pytestmark = pytest.mark.skipif(not _MAPS, reason="no bundled lite map available")


def test_explicit_initial_pose_anchors_first_robot_without_asset_rewrite():
    map_yaml = _MAPS[0]
    before = map_yaml.read_bytes()
    gt_map = load_ros_map(map_yaml)
    free_rows = np.argwhere(np.asarray(gt_map.grid) == 0)
    assert free_rows.size > 0
    gy, gx = (int(free_rows[0, 0]), int(free_rows[0, 1]))
    x, y = gt_map.grid_to_world(gx, gy)
    requested = (float(x), float(y), 0.25)

    env = make_lite_rl_explore_env(
        num_agents=2,
        map_yaml=str(map_yaml),
        initial_pose_xy_yaw=requested,
        seed=7,
    )
    try:
        env.reset()
        np.testing.assert_allclose(
            env.robot_positions_dict[env.robot_names[0]],
            np.asarray(requested, dtype=np.float32),
            rtol=0.0,
            atol=1.0e-6,
        )
    finally:
        env.close()

    assert map_yaml.read_bytes() == before
