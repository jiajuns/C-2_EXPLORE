"""Small dependency-free frontier extractor for deployment adapters.

This mirrors the Lite extractor while keeping the installed ``graph_scorer``
runtime independent from the larger ``simulation_habitat`` package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np


@dataclass(frozen=True)
class FrontierCluster2D:
    cells: np.ndarray
    centroid_xy: Tuple[float, float]


def _is_valid_frontier_centroid(grid: np.ndarray, x: int, y: int) -> bool:
    height, width = grid.shape
    margin = 5
    if x < margin or x >= width - margin or y < margin or y >= height - margin:
        return False
    if grid[y, x] != 0:
        return False
    y0, y1 = max(y - 5, 0), min(y + 6, height)
    x0, x1 = max(x - 5, 0), min(x + 6, width)
    if not bool(np.any(grid[y0:y1, x0:x1] == -1)):
        return False
    y0, y1 = max(y - 3, 0), min(y + 4, height)
    x0, x1 = max(x - 3, 0), min(x + 4, width)
    return bool(np.any(grid[y0:y1, x0:x1] == 0))


def find_frontier_clusters(
    grid: np.ndarray,
    grid_to_world: Callable[[int, int], Tuple[float, float]],
    min_cluster_size: int = 20,
) -> List[FrontierCluster2D]:
    """Return connected free-cell components adjacent to unknown cells."""
    grid = np.asarray(grid)
    if grid.ndim != 2:
        raise ValueError(f"grid must be two-dimensional, got {grid.shape}")
    height, width = grid.shape
    frontier_mask = np.zeros((height, width), dtype=np.uint8)
    if height >= 3 and width >= 3:
        free = grid == 0
        unknown_neighbor = np.zeros_like(free)
        unknown_neighbor[1:, :] |= grid[:-1, :] == -1
        unknown_neighbor[:-1, :] |= grid[1:, :] == -1
        unknown_neighbor[:, 1:] |= grid[:, :-1] == -1
        unknown_neighbor[:, :-1] |= grid[:, 1:] == -1
        frontier_mask[1:-1, 1:-1] = (
            free[1:-1, 1:-1] & unknown_neighbor[1:-1, 1:-1]
        ).astype(np.uint8)

    visited = np.zeros((height, width), dtype=np.uint8)
    clusters: List[FrontierCluster2D] = []
    for y in range(height):
        for x in range(width):
            if frontier_mask[y, x] == 0 or visited[y, x] != 0:
                continue
            queue = [(x, y)]
            visited[y, x] = 1
            cells = []
            while queue:
                cell_x, cell_y = queue.pop()
                cells.append((cell_x, cell_y))
                for neighbor_y in range(cell_y - 1, cell_y + 2):
                    for neighbor_x in range(cell_x - 1, cell_x + 2):
                        if neighbor_x == cell_x and neighbor_y == cell_y:
                            continue
                        if not (
                            0 <= neighbor_x < width
                            and 0 <= neighbor_y < height
                        ):
                            continue
                        if (
                            frontier_mask[neighbor_y, neighbor_x] != 0
                            and visited[neighbor_y, neighbor_x] == 0
                        ):
                            visited[neighbor_y, neighbor_x] = 1
                            queue.append((neighbor_x, neighbor_y))

            if len(cells) < max(int(min_cluster_size), 1):
                continue
            cells_array = np.asarray(cells, dtype=np.int32)
            center_x = int(
                round(float(cells_array[:, 0].astype(np.float32).mean()))
            )
            center_y = int(
                round(float(cells_array[:, 1].astype(np.float32).mean()))
            )
            if not _is_valid_frontier_centroid(grid, center_x, center_y):
                squared_distance = (
                    (cells_array[:, 0] - center_x) ** 2
                    + (cells_array[:, 1] - center_y) ** 2
                )
                nearest = int(np.argmin(squared_distance))
                center_x = int(cells_array[nearest, 0])
                center_y = int(cells_array[nearest, 1])
            world_x, world_y = grid_to_world(center_x, center_y)
            clusters.append(
                FrontierCluster2D(
                    cells=cells_array,
                    centroid_xy=(float(world_x), float(world_y)),
                )
            )

    clusters.sort(key=lambda cluster: cluster.centroid_xy)
    return clusters
