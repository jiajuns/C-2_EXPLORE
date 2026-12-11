"""info_gain must reflect the SIZE of the unknown pocket behind a frontier.

Regression for the density-ratio bug: the old implementation divided the
unknown-neighbor count by cluster size, so a wall crack and a doorway into a
hall scored the same (measured within-row spearman vs real coverage gain
~ -0.05 on clean v5.1 labels).
"""
from __future__ import annotations

import numpy as np

from st_entrygraph_lite.env import EntryGraphLiteEnv
from st_entrygraph_lite.frontier import FrontierCluster2D


class _StubState:
    def __init__(self, grid: np.ndarray):
        self.grid = grid


def _gain(grid: np.ndarray, cells, cap_cells: int = 1000) -> float:
    env = object.__new__(EntryGraphLiteEnv)  # bypass heavy __init__
    env._state = _StubState(grid.astype(np.int16))
    cluster = FrontierCluster2D(
        cells=np.asarray(cells, dtype=np.int64),
        centroid_xy=(float(cells[0][0]), float(cells[0][1])),
    )
    return EntryGraphLiteEnv._estimate_frontier_info_gain(env, cluster, cap_cells=cap_cells)


def test_doorway_to_hall_beats_wall_crack():
    # 40x40 grid: left half free (0), right half unknown (-1) behind a wall (1),
    # except a doorway column opening into the big unknown hall.
    grid = np.full((40, 40), -1, dtype=np.int16)
    grid[:, :20] = 0
    grid[:, 20] = 1
    grid[18:22, 20] = 0  # doorway cells (free) adjacent to the hall
    doorway = [(20, y) for y in range(18, 22)]

    # Tiny pocket: a 2x2 unknown pocket carved inside the free half.
    pocket_grid = np.zeros((40, 40), dtype=np.int16)
    pocket_grid[5:7, 5:7] = -1
    crack = [(4, 5), (4, 6)]  # free cells adjacent to the tiny pocket

    hall_gain = _gain(grid, doorway)
    pocket_gain = _gain(pocket_grid, crack)
    assert hall_gain > 5 * pocket_gain, (hall_gain, pocket_gain)
    assert pocket_gain > 0.0


def test_gain_scales_with_pocket_size_not_cluster_size():
    # Same unknown pocket, different cluster sizes: gain must not shrink as the
    # cluster grows (the old ratio did exactly that).
    grid = np.zeros((30, 30), dtype=np.int16)
    grid[10:20, 15:25] = -1  # 100-cell pocket
    small_cluster = [(14, 12)]
    big_cluster = [(14, y) for y in range(10, 20)]
    g_small = _gain(grid, small_cluster)
    g_big = _gain(grid, big_cluster)
    assert abs(g_small - g_big) < 0.05, (g_small, g_big)
    assert 0.05 <= g_small <= 0.15  # ~100 cells / cap 1000


def test_cap_bounds_output():
    grid = np.full((200, 200), -1, dtype=np.int16)
    grid[:, :2] = 0
    cluster = [(2, y) for y in range(0, 200)]
    assert _gain(grid, cluster, cap_cells=500) == 1.0
