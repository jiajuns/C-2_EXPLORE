"""unknown_pocket_cells / count_known_cells: the local-gain label primitives.

target_local_unknown_to_known_gain counts, after a one-step rollout, how many
cells of THIS frontier's unknown pocket flipped to known -- so the pocket
extraction must return exact membership (not a capped estimate) and must not
leak disconnected unknown regions elsewhere on the map.
"""
from __future__ import annotations

import numpy as np

from st_entrygraph_lite.frontier import count_known_cells, unknown_pocket_cells


def _grid_with_two_pockets():
    # Free left half, wall column at x=20 with a doorway, unknown right half
    # (the pocket), plus a DISCONNECTED 3x3 unknown patch inside the free half.
    grid = np.full((40, 40), -1, dtype=np.int16)
    grid[:, :20] = 0
    grid[:, 20] = 1
    grid[18:22, 20] = 0
    grid[5:8, 5:8] = -1  # disconnected patch, must NOT join the doorway pocket
    return grid


def test_pocket_is_exact_connected_region_behind_frontier():
    grid = _grid_with_two_pockets()
    doorway = np.asarray([(20, y) for y in range(18, 22)], dtype=np.int64)
    pocket = unknown_pocket_cells(grid, doorway)
    expected = int((grid[:, 21:] == -1).sum())  # the whole right half
    assert pocket.shape[0] == expected
    # membership is (x, y): every returned cell must actually be unknown
    assert np.all(grid[pocket[:, 1], pocket[:, 0]] == -1)
    # the disconnected patch is excluded
    assert not ((pocket[:, 0] < 20)).any()


def test_pocket_empty_when_frontier_borders_no_unknown():
    grid = np.zeros((20, 20), dtype=np.int16)
    cells = np.asarray([(10, 10)], dtype=np.int64)
    assert unknown_pocket_cells(grid, cells).shape == (0, 2)


def test_pocket_ignores_diagonal_only_unknown_components():
    grid = np.zeros((5, 5), dtype=np.int16)
    grid[2, 3] = -1  # true frontier-adjacent unknown: 4-neighbor of seed
    grid[1, 1] = -1  # diagonal-only component, not opened by this frontier cell

    pocket = unknown_pocket_cells(grid, np.asarray([(2, 2)], dtype=np.int64))

    assert sorted(map(tuple, pocket.tolist())) == [(3, 2)]


def test_count_known_cells_tracks_unknown_to_known_flip():
    grid = _grid_with_two_pockets()
    doorway = np.asarray([(20, y) for y in range(18, 22)], dtype=np.int64)
    pocket = unknown_pocket_cells(grid, doorway)
    assert count_known_cells(grid, pocket) == 0
    # simulate the robot opening a 10x5 patch just behind the doorway
    after = grid.copy()
    after[16:26, 21:26] = 0
    opened = count_known_cells(after, pocket)
    assert opened == 10 * 5
    assert count_known_cells(after, np.zeros((0, 2))) == 0
