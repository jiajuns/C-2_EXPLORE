"""Long-term memory: BFS-based topological graph on occupancy grid.

Provides region segmentation, adjacency tracking, and visited-region
management for the lite exploration environment.  Pure numpy + cv2.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Callable, Dict, List, Set, Tuple

import cv2
import numpy as np


class LongTermMemoryLite:
    """Free-space region segmentation using distance-transform seeds.

    Pipeline:
      1. BFS connected-component labeling on free cells (grid == 0)
      2. For large components: distance transform -> regional maxima as seeds
      3. Greedy NMS on seeds (minimum seed_dist_m apart)
      4. Region grow from seeds to partition the free space
      5. Filter regions smaller than min_region_area_m2

    Centroids are always in navigable free space.
    """

    def __init__(
        self,
        min_region_area_m2: float = 0.5,
        seed_dist_m: float = 2.5,
        min_peak_m: float = 0.2,
    ) -> None:
        self.regions: Dict[int, Dict[str, Any]] = {}
        self.visited_region_ids: Set[int] = set()
        self.min_region_area_m2 = float(min_region_area_m2)
        self.seed_dist_m = float(seed_dist_m)
        self.min_peak_m = float(min_peak_m)

    def update_from_occupancy(
        self,
        occupancy: np.ndarray,
        grid_to_world: Callable[[int, int], Tuple[float, float]],
        resolution: float,
    ) -> None:
        grid = np.asarray(occupancy, dtype=np.int16)
        h, w = grid.shape
        free_mask = (grid == 0).astype(np.uint8)

        if free_mask.sum() == 0:
            self.regions = {}
            self.visited_region_ids = set()
            return

        min_cells = max(1, int(self.min_region_area_m2 / max(resolution * resolution, 1e-6)))
        seed_gap = int(self.seed_dist_m / resolution)
        min_peak = int(self.min_peak_m / resolution)

        # BFS: connected components of free space
        component_labels = np.full((h, w), fill_value=-1, dtype=np.int32)
        components: List[List[Tuple[int, int]]] = []
        for gy in range(h):
            for gx in range(w):
                if not free_mask[gy, gx] or component_labels[gy, gx] != -1:
                    continue
                label = len(components)
                queue = deque([(gx, gy)])
                component_labels[gy, gx] = label
                cells: List[Tuple[int, int]] = []
                while queue:
                    cx, cy = queue.popleft()
                    cells.append((cx, cy))
                    for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                        if 0 <= nx < w and 0 <= ny < h and free_mask[ny, nx] and component_labels[ny, nx] == -1:
                            component_labels[ny, nx] = label
                            queue.append((nx, ny))
                components.append(cells)

        # Process each component
        all_seeded_labels = np.full((h, w), fill_value=-1, dtype=np.int32)
        next_region_id = 0

        for comp_cells in components:
            if len(comp_cells) < min_cells:
                continue

            # Small component: keep as one region
            if len(comp_cells) * resolution * resolution < 10.0:
                for gx, gy in comp_cells:
                    all_seeded_labels[gy, gx] = next_region_id
                next_region_id += 1
                continue

            # Large component: distance transform to find seeds
            comp_mask = np.zeros((h, w), dtype=np.uint8)
            for gx, gy in comp_cells:
                comp_mask[gy, gx] = 1

            dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)

            # Regional maxima (local peaks of distance)
            peak_r = max(1, int(0.4 / resolution))
            kernel = np.ones((2 * peak_r + 1, 2 * peak_r + 1), np.uint8)
            dilated = cv2.dilate(dist, kernel)
            seeds = (dist == dilated) & (dist > min_peak)
            seed_ys, seed_xs = np.where(seeds)

            if len(seed_ys) == 0:
                # No peaks: use centroid as single seed
                arr = np.asarray(comp_cells)
                sx, sy = int(round(arr[:, 0].mean())), int(round(arr[:, 1].mean()))
                seed_ys, seed_xs = np.array([sy]), np.array([sx])
            else:
                # Greedy NMS: sort by distance value, keep peaks >= seed_gap apart
                order = np.argsort(-dist[seed_ys, seed_xs])
                selected: List[Tuple[int, int]] = []
                for idx in order:
                    y, x = int(seed_ys[idx]), int(seed_xs[idx])
                    if all(abs(y - sy) + abs(x - sx) >= seed_gap for sy, sx in selected):
                        selected.append((y, x))

                if not selected:
                    arr = np.asarray(comp_cells)
                    sx, sy = int(round(arr[:, 0].mean())), int(round(arr[:, 1].mean()))
                    selected = [(sy, sx)]

                seed_ys = np.array([s[0] for s in selected])
                seed_xs = np.array([s[1] for s in selected])

            # Region grow from seeds
            n_seeds = len(seed_ys)
            seed_map = np.full((h, w), fill_value=-1, dtype=np.int32)
            for i in range(n_seeds):
                seed_map[seed_ys[i], seed_xs[i]] = next_region_id + i

            queue = deque()
            visited = np.zeros((h, w), dtype=bool)
            for i in range(n_seeds):
                visited[seed_ys[i], seed_xs[i]] = True
                queue.append((int(seed_xs[i]), int(seed_ys[i])))

            while queue:
                cx, cy = queue.popleft()
                my_label = seed_map[cy, cx]
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < w and 0 <= ny < h and comp_mask[ny, nx] and not visited[ny, nx]:
                        seed_map[ny, nx] = my_label
                        visited[ny, nx] = True
                        queue.append((nx, ny))

            next_region_id += n_seeds

            # Copy back to all_seeded_labels
            for rid_offset in range(n_seeds):
                ys, xs = np.where(seed_map == next_region_id - n_seeds + rid_offset)
                for y, x in zip(ys, xs):
                    all_seeded_labels[y, x] = next_region_id - n_seeds + rid_offset

        # Build adjacency and region data
        total_free = max(int(free_mask.sum()), 1)
        region_ids = set(int(v) for v in np.unique(all_seeded_labels) if v >= 0)
        neighbors: Dict[int, set[int]] = {rid: set() for rid in region_ids}

        for gy in range(h):
            for gx in range(w):
                src = int(all_seeded_labels[gy, gx])
                if src < 0:
                    continue
                for nx, ny in ((gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1),
                                (gx + 1, gy + 1), (gx - 1, gy + 1), (gx + 1, gy - 1), (gx - 1, gy - 1)):
                    if 0 <= nx < w and 0 <= ny < h:
                        dst = int(all_seeded_labels[ny, nx])
                        if dst >= 0 and dst != src:
                            neighbors[src].add(dst)
                            neighbors[dst].add(src)

        # Distance transform on free mask for robust centroid selection
        dist_free = cv2.distanceTransform(free_mask, cv2.DIST_L2, 5)

        regions: Dict[int, Dict[str, Any]] = {}
        for rid in region_ids:
            ys, xs = np.where(all_seeded_labels == rid)
            if len(ys) < min_cells:
                continue
            # Pick the cell with the highest distance to obstacles (most "interior" free cell)
            region_dists = dist_free[ys, xs]
            best_idx = int(np.argmax(region_dists))
            cx, cy = int(xs[best_idx]), int(ys[best_idx])
            wx, wy = grid_to_world(cx, cy)
            area = float(len(ys) * resolution * resolution)
            regions[rid] = {
                "world_pos": (float(wx), float(wy)),
                "area": area,
                "known_ratio": float(len(ys) / total_free),
                "free_ratio": 1.0,
                "neighbors": neighbors.get(rid, set()),
            }

        self.regions = regions
        self.visited_region_ids = set(regions.keys())

    def update_visited_regions(
        self,
        robot_positions_dict: Dict[str, np.ndarray],
        robot_names: List[str],
    ) -> None:
        """Mark regions as visited when any robot is close enough."""
        robot_positions = [
            np.asarray(robot_positions_dict[name][:2], dtype=np.float32)
            for name in robot_names
            if name in robot_positions_dict
        ]
        for rid, r_data in self.regions.items():
            if rid in self.visited_region_ids:
                continue
            radius = np.sqrt(max(r_data["area"], 0.0) / np.pi)
            threshold = max(radius, 1.0)
            c_pos = np.array(r_data["world_pos"], dtype=np.float32)
            for r_pos in robot_positions:
                if np.linalg.norm(r_pos - c_pos) < threshold:
                    self.visited_region_ids.add(rid)
                    break

    def get_memory(self) -> List[Dict[str, Any]]:
        """Return list of region node dicts for graph observation."""
        nodes = []
        for region_id in sorted(self.regions):
            region = self.regions[region_id]
            nodes.append(
                {
                    "region_id": region_id,
                    "pos": np.asarray(region["world_pos"], dtype=np.float32),
                    "known_ratio": float(region["known_ratio"]),
                    "free_ratio": float(region["free_ratio"]),
                    "neighbors": set(region.get("neighbors", set())),
                    "area": float(region.get("area", 0.0)),
                }
            )
        return nodes
