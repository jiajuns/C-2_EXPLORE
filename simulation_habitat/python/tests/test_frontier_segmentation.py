"""Deterministic, opt-in subdivision of long frontier components."""

from __future__ import annotations

import numpy as np

from st_entrygraph_lite.frontier import find_frontier_clusters


def _long_frontier_grid(length: int = 30) -> tuple[np.ndarray, set[tuple[int, int]]]:
    grid = np.ones((30, length + 12), dtype=np.int16)
    expected = {(x, 12) for x in range(6, length + 6)}
    for x, y in expected:
        grid[y, x] = 0
        grid[y + 1, x] = -1
    return grid, expected


def _identity_grid_to_world(x: int, y: int) -> tuple[float, float]:
    return float(x), float(y)


def test_default_keeps_one_centroid_per_connected_component():
    grid, expected = _long_frontier_grid()

    clusters = find_frontier_clusters(
        grid,
        _identity_grid_to_world,
        min_cluster_size=5,
    )

    assert len(clusters) == 1
    assert {tuple(cell) for cell in clusters[0].cells.tolist()} == expected


def test_long_component_is_split_without_losing_or_duplicating_cells():
    grid, expected = _long_frontier_grid()

    clusters = find_frontier_clusters(
        grid,
        _identity_grid_to_world,
        min_cluster_size=5,
        max_cluster_size=10,
    )

    assert len(clusters) == 3
    observed = [tuple(cell) for cluster in clusters for cell in cluster.cells.tolist()]
    assert set(observed) == expected
    assert len(observed) == len(set(observed))
    assert all(cluster.cells.shape[0] >= 5 for cluster in clusters)
    assert [cluster.centroid_xy[0] for cluster in clusters] == sorted(
        cluster.centroid_xy[0] for cluster in clusters
    )


def test_segmentation_is_deterministic():
    grid, _ = _long_frontier_grid(length=37)

    first = find_frontier_clusters(
        grid,
        _identity_grid_to_world,
        min_cluster_size=5,
        max_cluster_size=9,
    )
    second = find_frontier_clusters(
        grid,
        _identity_grid_to_world,
        min_cluster_size=5,
        max_cluster_size=9,
    )

    assert [cluster.centroid_xy for cluster in first] == [
        cluster.centroid_xy for cluster in second
    ]
    assert [cluster.cells.tolist() for cluster in first] == [
        cluster.cells.tolist() for cluster in second
    ]
