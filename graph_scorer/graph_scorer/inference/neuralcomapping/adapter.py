"""Build NeuralCoMapping tensors from delayed Lite server belief only."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import torch


GridXY = Tuple[int, int]
GridRC = Tuple[int, int]


@dataclass(frozen=True)
class NeuralCoMappingInputs:
    """One-scene model inputs plus the frontier column permutation."""

    inputs: torch.Tensor
    extras: torch.Tensor
    frontier_nonzero_to_index: torch.Tensor
    frontier_cells_rc: Tuple[GridRC, ...]
    unreachable_mask: torch.Tensor


def grid_distance_transform(occupancy: np.ndarray, start_xy: GridXY) -> np.ndarray:
    """Return 8-connected Dijkstra distances in cells from ``start_xy``.

    This matches ``st_entrygraph_lite.planner``: cardinal moves cost one,
    diagonal moves cost sqrt(2), and only occupancy value one is blocked.
    Unknown belief cells therefore remain traversable.
    """

    grid = np.asarray(occupancy)
    if grid.ndim != 2:
        raise ValueError("occupancy must be a two-dimensional grid")
    height, width = grid.shape
    start_x, start_y = int(start_xy[0]), int(start_xy[1])
    distances = np.full((height, width), np.inf, dtype=np.float64)
    if not (0 <= start_x < width and 0 <= start_y < height):
        return distances

    distances[start_y, start_x] = 0.0
    queue = [(0.0, start_x, start_y)]
    diagonal = math.sqrt(2.0)
    neighbors = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, diagonal),
        (-1, 1, diagonal),
        (1, -1, diagonal),
        (1, 1, diagonal),
    )
    while queue:
        distance, x, y = heapq.heappop(queue)
        if distance > float(distances[y, x]):
            continue
        for dx, dy, move_cost in neighbors:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if grid[ny, nx] == 1:
                continue
            candidate = distance + move_cost
            if candidate < float(distances[ny, nx]):
                distances[ny, nx] = candidate
                heapq.heappush(queue, (candidate, nx, ny))
    return distances


class NeuralCoMappingAdapter:
    """Stateful delayed-belief rasterizer for one rollout episode."""

    DISTANCE_NORMALIZER_M = 5.0
    UNREACHABLE_DISTANCE = 4.0

    def __init__(
        self,
        canvas_size: int | None = None,
        *,
        allow_canvas_size_ood: bool = False,
    ) -> None:
        self.canvas_size = None if canvas_size is None else int(canvas_size)
        if self.canvas_size is not None and self.canvas_size <= 0:
            raise ValueError("canvas_size must be positive when provided")
        self.allow_canvas_size_ood = bool(allow_canvas_size_ood)
        self.reset()

    def reset(self) -> None:
        self._position_history: set[GridRC] = set()
        self._goal_history: set[GridRC] = set()
        self._map_shape: Tuple[int, int] | None = None
        self.last_effective_canvas_size: int | None = None
        self.last_canvas_size_ood = False

    @staticmethod
    def _world_to_grid(env: Any, x: float, y: float) -> GridXY:
        visual_env = getattr(env, "visual_env", None)
        transform = getattr(visual_env, "world_to_grid", None)
        if not callable(transform):
            transform = getattr(env, "world_to_grid", None)
        if not callable(transform):
            raise AttributeError("env must provide its project world_to_grid transform")
        gx, gy = transform(float(x), float(y))
        return int(gx), int(gy)

    @staticmethod
    def _map_resolution(env: Any) -> float:
        visual_env = getattr(env, "visual_env", None)
        resolution = getattr(visual_env, "map_resolution", None)
        if resolution is None:
            resolution = getattr(env, "map_resolution", None)
        if resolution is None or not float(resolution) > 0.0:
            raise AttributeError("env must provide a positive project map_resolution")
        return float(resolution)

    @staticmethod
    def _centroid_xy(frontier: Any) -> Tuple[float, float]:
        centroid = frontier.get("centroid") if isinstance(frontier, Mapping) else frontier.centroid
        if isinstance(centroid, Mapping):
            return float(centroid["x"]), float(centroid["y"])
        if hasattr(centroid, "x") and hasattr(centroid, "y"):
            return float(centroid.x), float(centroid.y)
        return float(centroid[0]), float(centroid[1])

    @staticmethod
    def _frontier_points(frontier: Any) -> Sequence[Any]:
        if isinstance(frontier, Mapping):
            return frontier.get("frontier_points", ()) or ()
        return getattr(frontier, "frontier_points", ()) or ()

    @staticmethod
    def _point_xy(point: Any) -> Tuple[float, float]:
        if isinstance(point, Mapping):
            return float(point["x"]), float(point["y"])
        if hasattr(point, "x") and hasattr(point, "y"):
            return float(point.x), float(point.y)
        return float(point[0]), float(point[1])

    def _representative_cells(
        self,
        env: Any,
        occupancy: np.ndarray,
        frontiers: Sequence[Any],
    ) -> Tuple[GridRC, ...]:
        height, width = occupancy.shape
        used: set[GridRC] = set()
        representatives = []
        traversable_cells = np.argwhere(occupancy != 1)

        for frontier in frontiers:
            center_x, center_y = self._centroid_xy(frontier)
            raw_x, raw_y = self._world_to_grid(env, center_x, center_y)
            clamped_x = min(max(raw_x, 0), width - 1)
            clamped_y = min(max(raw_y, 0), height - 1)
            candidates: Dict[GridRC, Tuple[int, int, int]] = {
                (clamped_y, clamped_x): (0, 0, 0)
            }
            for point_index, point in enumerate(self._frontier_points(frontier), start=1):
                point_x, point_y = self._point_xy(point)
                gx, gy = self._world_to_grid(env, point_x, point_y)
                if 0 <= gx < width and 0 <= gy < height:
                    distance_sq = (gx - raw_x) ** 2 + (gy - raw_y) ** 2
                    candidates[(gy, gx)] = (distance_sq, 1, point_index)
            ordered_candidates = sorted(candidates, key=lambda cell: (candidates[cell], cell))
            representative = next(
                (
                    cell
                    for cell in ordered_candidates
                    if cell not in used and occupancy[cell] != 1
                ),
                None,
            )
            if representative is None and traversable_cells.size:
                available = np.asarray(
                    [cell for cell in traversable_cells.tolist() if tuple(cell) not in used],
                    dtype=np.int64,
                )
                if available.size:
                    delta_y = available[:, 0] - raw_y
                    delta_x = available[:, 1] - raw_x
                    order = np.lexsort((available[:, 1], available[:, 0], delta_x * delta_x + delta_y * delta_y))
                    representative = tuple(int(value) for value in available[int(order[0])])
            if representative is None:
                all_cells = (
                    (row, col)
                    for row in range(height)
                    for col in range(width)
                    if (row, col) not in used
                )
                representative = min(
                    all_cells,
                    key=lambda cell: ((cell[0] - raw_y) ** 2 + (cell[1] - raw_x) ** 2, cell),
                    default=None,
                )
            if representative is None:
                raise ValueError("map has fewer unique cells than selected frontiers")
            representatives.append(representative)
            used.add(representative)
        return tuple(representatives)

    def build(
        self,
        env: Any,
        robot_names: Sequence[str],
        num_frontiers: int,
    ) -> NeuralCoMappingInputs:
        occupancy = np.asarray(getattr(env, "server_global_map", None))
        if occupancy.ndim != 2:
            raise ValueError("env.server_global_map must be a two-dimensional belief grid")
        if occupancy.size == 0:
            raise ValueError("env.server_global_map must not be empty")
        height, width = occupancy.shape
        if self._map_shape is not None and self._map_shape != (height, width):
            raise ValueError("server map shape changed without an adapter reset")
        self._map_shape = (height, width)

        frontiers = list(getattr(env, "selected_frontiers", ()) or ())[: int(num_frontiers)]
        if len(frontiers) != int(num_frontiers):
            raise ValueError("num_frontiers exceeds env.selected_frontiers")
        representatives = self._representative_cells(env, occupancy, frontiers)

        robot_cells = []
        get_pose = getattr(env, "get_central_robot_pose", None)
        for name in robot_names:
            raw_pose = get_pose(name) if callable(get_pose) else env.robot_positions_dict[name]
            position = np.asarray(raw_pose, dtype=np.float64).reshape(-1)
            gx, gy = self._world_to_grid(env, float(position[0]), float(position[1]))
            gx = min(max(gx, 0), width - 1)
            gy = min(max(gy, 0), height - 1)
            robot_cells.append((gy, gx))

        minimum_size = max(height, width)
        map_size = minimum_size if self.canvas_size is None else self.canvas_size
        if map_size < minimum_size:
            if not self.allow_canvas_size_ood:
                raise ValueError(
                    f"server map shape {(height, width)} exceeds "
                    f"canvas_size={map_size}"
                )
            # NeuralCoMapping's actor is fully convolutional over the raster;
            # keep every map cell and round only to its required 8-cell grid.
            map_size = ((minimum_size + 7) // 8) * 8
            self.last_canvas_size_ood = True
        else:
            self.last_canvas_size_ood = False
        self.last_effective_canvas_size = int(map_size)
        row_offset = (map_size - height) // 2
        col_offset = (map_size - width) // 2
        channels = np.zeros((8 + len(robot_names), map_size, map_size), dtype=np.float32)
        channels[0].fill(1.0)
        map_slice = np.s_[row_offset : row_offset + height, col_offset : col_offset + width]
        channels[0][map_slice] = (occupancy == 1).astype(np.float32)
        channels[4][map_slice] = (occupancy != -1).astype(np.float32)
        channels[5][map_slice] = (occupancy != 1).astype(np.float32)

        padded_representatives = tuple(
            (row + row_offset, col + col_offset) for row, col in representatives
        )
        for row, col in padded_representatives:
            channels[1, row, col] = 1.0

        current_cells = set(robot_cells)
        trajectory_cells = self._position_history | current_cells
        for row, col in current_cells:
            channels[2, row + row_offset, col + col_offset] = 1.0
        for row, col in trajectory_cells:
            channels[3, row + row_offset, col + col_offset] = 1.0
        for row, col in self._position_history - current_cells:
            channels[6, row + row_offset, col + col_offset] = 1.0
        for row, col in self._goal_history:
            channels[7, row + row_offset, col + col_offset] = 1.0
        self._position_history.update(current_cells)

        resolution = self._map_resolution(env)
        normalized_distances = []
        for robot_index, (row, col) in enumerate(robot_cells):
            distance_cells = grid_distance_transform(occupancy, (col, row))
            distance_values = distance_cells * resolution / self.DISTANCE_NORMALIZER_M
            distance_values = np.where(
                np.isfinite(distance_values),
                np.minimum(distance_values, self.UNREACHABLE_DISTANCE),
                self.UNREACHABLE_DISTANCE,
            ).astype(np.float32)
            channels[8 + robot_index].fill(self.UNREACHABLE_DISTANCE)
            channels[8 + robot_index][map_slice] = distance_values
            normalized_distances.append(distance_values)

        ordered = sorted(
            enumerate(padded_representatives),
            key=lambda item: (item[1][0], item[1][1]),
        )
        nonzero_to_frontier = torch.tensor(
            [frontier_index for frontier_index, _ in ordered],
            dtype=torch.long,
        )
        unreachable = torch.zeros((len(robot_names), len(frontiers)), dtype=torch.bool)
        for robot_index, distance_values in enumerate(normalized_distances):
            for frontier_index, (row, col) in enumerate(representatives):
                unreachable[robot_index, frontier_index] = bool(distance_values[row, col] > 2.0)

        extras = torch.zeros((1, len(robot_names), 6), dtype=torch.float32)
        for robot_index, (row, col) in enumerate(robot_cells):
            extras[0, robot_index] = torch.tensor(
                [row + row_offset, col + col_offset, 0, map_size, 0, map_size],
                dtype=torch.float32,
            )
        return NeuralCoMappingInputs(
            inputs=torch.from_numpy(channels).unsqueeze(0),
            extras=extras,
            frontier_nonzero_to_index=nonzero_to_frontier,
            frontier_cells_rc=representatives,
            unreachable_mask=unreachable,
        )

    def record_goals(
        self,
        assignments: Mapping[Any, int],
        batch: NeuralCoMappingInputs,
    ) -> None:
        for frontier_index in assignments.values():
            index = int(frontier_index)
            if 0 <= index < len(batch.frontier_cells_rc):
                self._goal_history.add(batch.frontier_cells_rc[index])
