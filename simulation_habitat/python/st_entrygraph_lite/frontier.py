from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

try:
    import numpy as np
except Exception as e:  # pragma: no cover
    raise RuntimeError("st_entrygraph_lite requires numpy") from e


@dataclass(frozen=True)
class FrontierCluster2D:
    cells: "np.ndarray"
    centroid_xy: Tuple[float, float]


def _is_frontier_cell(grid: "np.ndarray", x: int, y: int) -> bool:
    if grid[y, x] != 0:
        return False
    h, w = grid.shape
    for ny in (y - 1, y, y + 1):
        for nx in (x - 1, x, x + 1):
            if nx == x and ny == y:
                continue
            if 0 <= nx < w and 0 <= ny < h:
                if grid[ny, nx] == -1:
                    return True
    return False


def _is_valid_frontier_centroid(grid: "np.ndarray", cx: int, cy: int) -> bool:
    """Check if a frontier centroid is valid (on free space, near unknown and free)."""
    h, w = grid.shape
    margin = 5
    if cx < margin or cx >= w - margin or cy < margin or cy >= h - margin:
        return False
    # Centroid must be on free space
    if grid[cy, cx] != 0:
        return False
    # Must have unknown nearby (5x5)
    has_unknown = False
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and grid[ny, nx] == -1:
                has_unknown = True
                break
        if has_unknown:
            break
    if not has_unknown:
        return False
    # Must have free space nearby (3x3)
    has_free = False
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and grid[ny, nx] == 0:
                has_free = True
                break
        if has_free:
            break
    return has_free


def _component_distances(
    points: Set[Tuple[int, int]], seed: Tuple[int, int]
) -> Dict[Tuple[int, int], int]:
    """Return 8-neighbour graph distances inside one frontier component."""

    distances = {seed: 0}
    queue = deque([seed])
    while queue:
        x, y = queue.popleft()
        next_distance = distances[(x, y)] + 1
        for ny in (y - 1, y, y + 1):
            for nx in (x - 1, x, x + 1):
                neighbour = (nx, ny)
                if neighbour == (x, y):
                    continue
                if neighbour in points and neighbour not in distances:
                    distances[neighbour] = next_distance
                    queue.append(neighbour)
    return distances


def _split_frontier_component(
    points: List[Tuple[int, int]],
    *,
    min_cluster_size: int,
    target_cluster_size: Optional[int],
) -> List[List[Tuple[int, int]]]:
    """Split a long component into connected, deterministic graph-Voronoi parts.

    A single centroid for a many-metre frontier hides meaningful alternatives
    such as entering the left or right end of a doorway/hall boundary.  When a
    target size is configured, farthest-point seeds are selected by geodesic
    distance along the frontier and a multi-source BFS creates connected
    regions.  Tiny regions are merged into an adjacent region so the existing
    ``min_cluster_size`` stability contract is retained.

    ``target_cluster_size`` is intentionally an approximate size rather than a
    hard cap: branching frontiers can produce imbalanced Voronoi regions, and
    preserving connected candidates is more important than an exact cell cap.
    """

    if target_cluster_size is None:
        return [points]
    minimum = max(int(min_cluster_size), 1)
    target = max(int(target_cluster_size), minimum)
    point_count = len(points)
    requested_parts = int(np.ceil(point_count / float(target)))
    part_count = min(requested_parts, point_count // minimum)
    if part_count <= 1:
        return [points]

    point_set = set(points)
    # Stable row-major seed and stable tie breaking make scene/seed pairing
    # reproducible across Python versions and hash randomization.
    first_seed = min(point_set, key=lambda item: (item[1], item[0]))
    seeds = [first_seed]
    min_distances = _component_distances(point_set, first_seed)
    while len(seeds) < part_count:
        max_distance = max(min_distances.values())
        next_seed = min(
            (point for point, distance in min_distances.items() if distance == max_distance),
            key=lambda item: (item[1], item[0]),
        )
        seeds.append(next_seed)
        new_distances = _component_distances(point_set, next_seed)
        for point in point_set:
            min_distances[point] = min(min_distances[point], new_distances[point])

    owners: Dict[Tuple[int, int], int] = {}
    queue = deque()
    for owner, seed in enumerate(seeds):
        owners[seed] = owner
        queue.append(seed)
    while queue:
        x, y = queue.popleft()
        owner = owners[(x, y)]
        for ny in (y - 1, y, y + 1):
            for nx in (x - 1, x, x + 1):
                neighbour = (nx, ny)
                if neighbour == (x, y):
                    continue
                if neighbour in point_set and neighbour not in owners:
                    owners[neighbour] = owner
                    queue.append(neighbour)

    regions: Dict[int, List[Tuple[int, int]]] = {
        owner: [] for owner in range(part_count)
    }
    for point, owner in owners.items():
        regions[owner].append(point)

    # Merge any sub-minimum region across the strongest shared boundary.  A
    # graph-adjacent merge preserves connectivity of the resulting candidate.
    for owner in sorted(regions, key=lambda key: (len(regions[key]), key)):
        if not regions[owner] or len(regions[owner]) >= minimum:
            continue
        boundary_counts: Dict[int, int] = {}
        for x, y in regions[owner]:
            for ny in (y - 1, y, y + 1):
                for nx in (x - 1, x, x + 1):
                    neighbour_owner = owners.get((nx, ny))
                    if neighbour_owner is None or neighbour_owner == owner:
                        continue
                    boundary_counts[neighbour_owner] = (
                        boundary_counts.get(neighbour_owner, 0) + 1
                    )
        if not boundary_counts:
            continue
        merge_owner = min(
            boundary_counts,
            key=lambda key: (-boundary_counts[key], -len(regions[key]), key),
        )
        for point in regions[owner]:
            owners[point] = merge_owner
        regions[merge_owner].extend(regions[owner])
        regions[owner] = []

    return [
        sorted(region, key=lambda item: (item[1], item[0]))
        for region in regions.values()
        if region
    ]


def _cluster_from_cells(
    grid: "np.ndarray",
    cells: List[Tuple[int, int]],
    grid_to_world,
    *,
    representative_mode: str,
    standoff_cells: int,
) -> Optional[FrontierCluster2D]:
    pts_arr = np.asarray(cells, dtype=np.int32)
    if representative_mode == "centroid":
        gx = int(round(float(pts_arr[:, 0].astype(np.float32).mean())))
        gy = int(round(float(pts_arr[:, 1].astype(np.float32).mean())))
    else:
        # A medoid is always a real, observed-free frontier cell.  This avoids
        # arithmetic centroids landing behind corners or in unknown space.
        coordinates = pts_arr.astype(np.float32)
        distances = np.linalg.norm(
            coordinates[:, None, :] - coordinates[None, :, :], axis=2
        )
        distance_sums = distances.sum(axis=1)
        best_sum = float(distance_sums.min())
        candidates = np.flatnonzero(
            np.isclose(distance_sums, best_sum, rtol=0.0, atol=1.0e-6)
        )
        medoid_index = min(
            candidates.tolist(),
            key=lambda index: (
                int(pts_arr[index, 1]),
                int(pts_arr[index, 0]),
            ),
        )
        gx, gy = (int(pts_arr[medoid_index, 0]), int(pts_arr[medoid_index, 1]))

        if representative_mode == "medoid_standoff" and int(standoff_cells) > 0:
            unknown_vectors = []
            h, w = grid.shape
            for px, py in cells:
                for nx, ny in (
                    (px + 1, py),
                    (px - 1, py),
                    (px, py + 1),
                    (px, py - 1),
                ):
                    if 0 <= nx < w and 0 <= ny < h and grid[ny, nx] == -1:
                        unknown_vectors.append((float(nx - gx), float(ny - gy)))
            if unknown_vectors:
                unknown_direction = np.asarray(unknown_vectors).mean(axis=0)
                norm = float(np.linalg.norm(unknown_direction))
                if norm > 1.0e-6:
                    free_direction = -unknown_direction / norm
                    stand_gx, stand_gy = gx, gy
                    for distance in range(1, int(standoff_cells) + 1):
                        candidate_gx = int(round(gx + free_direction[0] * distance))
                        candidate_gy = int(round(gy + free_direction[1] * distance))
                        if not (
                            0 <= candidate_gx < w
                            and 0 <= candidate_gy < h
                            and grid[candidate_gy, candidate_gx] == 0
                        ):
                            break
                        stand_gx, stand_gy = candidate_gx, candidate_gy
                    gx, gy = stand_gx, stand_gy

    if representative_mode == "centroid" and not _is_valid_frontier_centroid(
        grid, gx, gy
    ):
        best, best_dist = None, float("inf")
        for px, py in cells:
            if grid[py, px] == 0:
                distance = (px - gx) ** 2 + (py - gy) ** 2
                if distance < best_dist:
                    best_dist = distance
                    best = (px, py)
        if best is None:
            return None
        gx, gy = best

    wx, wy = grid_to_world(gx, gy)
    return FrontierCluster2D(
        cells=pts_arr,
        centroid_xy=(float(wx), float(wy)),
    )


def find_frontier_clusters(
    grid: "np.ndarray",
    grid_to_world,
    min_cluster_size: int = 20,
    max_cluster_size: Optional[int] = None,
    representative_mode: str = "centroid",
    standoff_distance_m: float = 0.0,
    resolution_m: Optional[float] = None,
    min_spacing_m: float = 0.0,
) -> List[FrontierCluster2D]:
    normalized_mode = str(representative_mode).strip().lower()
    if normalized_mode not in {"centroid", "medoid", "medoid_standoff"}:
        raise ValueError(
            "representative_mode must be centroid, medoid, or medoid_standoff"
        )
    if float(standoff_distance_m) < 0.0 or float(min_spacing_m) < 0.0:
        raise ValueError("frontier standoff and spacing must be non-negative")
    if resolution_m is None:
        world_0 = grid_to_world(0, 0)
        world_1 = grid_to_world(1, 0)
        resolution = float(
            np.hypot(world_1[0] - world_0[0], world_1[1] - world_0[1])
        )
    else:
        resolution = float(resolution_m)
    if not np.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("resolution_m must be finite and positive")
    standoff_cells = int(round(float(standoff_distance_m) / resolution))
    h, w = grid.shape

    # Step 1: Find frontier cells (free cells adjacent to unknown)
    # v11: vectorised, bit-identical to the original interior double loop
    # (free interior cell with a 4-neighbour unknown cell).
    frontier_mask = np.zeros((h, w), dtype=np.uint8)
    if h >= 3 and w >= 3:
        unk = grid == -1
        inner = (grid[1:-1, 1:-1] == 0) & (
            unk[:-2, 1:-1] | unk[2:, 1:-1] | unk[1:-1, :-2] | unk[1:-1, 2:]
        )
        frontier_mask[1:-1, 1:-1] = inner.astype(np.uint8)

    # Step 2: BFS connected components
    visited = np.zeros((h, w), dtype=np.uint8)
    clusters: List[FrontierCluster2D] = []
    # v11: visit frontier cells in the same row-major order as the original
    # full-grid double loop (np.argwhere is row-major), skipping non-frontier cells.
    for y, x in np.argwhere(frontier_mask == 1).tolist():
            if visited[y, x] == 1:
                continue
            q: List[Tuple[int, int]] = [(x, y)]
            visited[y, x] = 1
            pts: List[Tuple[int, int]] = []
            while q:
                cx, cy = q.pop()
                pts.append((cx, cy))
                for ny in (cy - 1, cy, cy + 1):
                    for nx in (cx - 1, cx, cx + 1):
                        if nx == cx and ny == cy:
                            continue
                        if 0 <= nx < w and 0 <= ny < h:
                            if frontier_mask[ny, nx] == 1 and visited[ny, nx] == 0:
                                visited[ny, nx] = 1
                                q.append((nx, ny))

            if len(pts) < min_cluster_size:
                continue

            for segment in _split_frontier_component(
                pts,
                min_cluster_size=min_cluster_size,
                target_cluster_size=max_cluster_size,
            ):
                cluster = _cluster_from_cells(
                    grid,
                    segment,
                    grid_to_world,
                    representative_mode=normalized_mode,
                    standoff_cells=standoff_cells,
                )
                if cluster is not None:
                    clusters.append(cluster)

    if float(min_spacing_m) > 0.0 and len(clusters) > 1:
        # Small physical openings get first claim so NMS cannot erase a narrow
        # doorway merely because a larger wall frontier is nearby.
        priority = sorted(
            clusters,
            key=lambda cluster: (
                int(cluster.cells.shape[0]),
                float(cluster.centroid_xy[0]),
                float(cluster.centroid_xy[1]),
            ),
        )
        kept: List[FrontierCluster2D] = []
        for cluster in priority:
            if any(
                float(
                    np.hypot(
                        cluster.centroid_xy[0] - other.centroid_xy[0],
                        cluster.centroid_xy[1] - other.centroid_xy[1],
                    )
                )
                < float(min_spacing_m)
                for other in kept
            ):
                continue
            kept.append(cluster)
        clusters = kept

    clusters.sort(key=lambda c: (c.centroid_xy[0], c.centroid_xy[1]))
    return clusters



def unknown_pocket_cells(grid: "np.ndarray", seed_cells: "np.ndarray") -> "np.ndarray":
    """Cells of the contiguous unknown pocket behind a frontier cluster.

    ``seed_cells`` are the cluster's frontier cells as (x, y) grid indices.
    The pocket is the union of 4-connected components of ``grid == -1`` that
    touch the 4-neighborhood of any seed cell -- i.e. the unknown region this
    frontier opens into. Returns an (K, 2) int array of (x, y) cells (empty
    array when the frontier borders no unknown space).

    Uses one vectorized connected-component labeling pass instead of a BFS so
    arbitrarily large pockets stay cheap to extract exactly (the label side
    needs exact membership, unlike the capped info_gain input feature).
    """
    from scipy import ndimage

    unknown = grid == -1
    if not bool(unknown.any()):
        return np.zeros((0, 2), dtype=np.int32)
    labels_arr, num = ndimage.label(unknown)  # default structure = 4-connectivity
    h, w = grid.shape
    component_ids = set()
    for cell in np.asarray(seed_cells):
        x = int(cell[0])
        y = int(cell[1])
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h:
                lab = int(labels_arr[ny, nx])
                if lab > 0:
                    component_ids.add(lab)
    if not component_ids:
        return np.zeros((0, 2), dtype=np.int32)
    mask = np.isin(labels_arr, list(component_ids))
    ys, xs = np.nonzero(mask)
    return np.stack([xs, ys], axis=1).astype(np.int32)


def count_known_cells(grid: "np.ndarray", cells: "np.ndarray") -> int:
    """How many of the given (x, y) cells are known (!= -1) in ``grid``."""
    cells = np.asarray(cells)
    if cells.size == 0:
        return 0
    xs = cells[:, 0].astype(np.int64)
    ys = cells[:, 1].astype(np.int64)
    return int((grid[ys, xs] != -1).sum())
