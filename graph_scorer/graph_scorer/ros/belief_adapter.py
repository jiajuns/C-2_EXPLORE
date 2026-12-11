"""ROS-belief adapter implementing the Lite Environment Contract.

This module is pure Python/numpy (plus torch for mask tensors): it imports
NOTHING from ROS. A middleware shell (``scripts/ros2_scorer_node.py``) feeds
in the merged occupancy grid (the *server belief*) and robot poses, and this
adapter exposes exactly the env surface that ``ScorerGraphBuilder``,
``build_lite_history_batch`` and ``HabitatScorerWrapper.assign`` consume
(README section "Lite Environment Contract" / "Real-Robot Deployment").

Contract surface implemented here:

- ``robot_names`` / ``selected_frontiers`` / ``robot_positions_dict``
- ``get_action_masks()`` / ``get_local_observation(name)``
- ``short_term_memories[name].get_memory()`` (real pose/target history) /
  ``long_term_memory.get_memory()`` (known topology with real visit stats)
- ``normalize_position_2d()`` / ``normalize_distance()`` / ``max_map_distance``
- ``step(actions)`` records goals; execution belongs to the real world.

Grid conventions: input is a ROS ``OccupancyGrid`` data array reshaped to
``[H, W]`` int8 (row 0 at ``origin_y``): -1 unknown, 0..occupied_threshold-1
free, >=occupied_threshold occupied. Internally converted to the lite
convention (-1 unknown / 0 free / 1 occupied) so the stock frontier
clustering from ``st_entrygraph_lite.frontier`` runs unchanged.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - torch is a hard dep of the scorer
    torch = None  # type: ignore[assignment]

from .frontier import find_frontier_clusters

DEFAULT_OCCUPIED_THRESHOLD = 50
DEFAULT_INFO_GAIN_CAP_CELLS = 1000
DEFAULT_VISITED_TILE_M = 4.0
DEFAULT_MOVING_EPS_M = 0.05
DEFAULT_HISTORY_CAPACITY = 64
DEFAULT_HISTORY_SPATIAL_THRESHOLD_M = 1.0
DEFAULT_MAX_FRONTIERS = 5
DEFAULT_TRAJECTORY_CAPACITY = 10000
DEFAULT_COOLDOWN_RADIUS_M = 1.0
DEFAULT_TARGET_MATCH_TOLERANCE_M = 1.5
MAX_FRONTIER_POINTS = 20


@dataclass(frozen=True)
class _Point:
    """Duck-types ``LitePoint`` (attributes ``x``/``y``/``z``)."""

    x: float
    y: float
    z: float = 0.0


@dataclass
class _FrontierCluster:
    """Duck-types ``LiteFrontierCluster`` for the graph feature builders."""

    id: int
    centroid: _Point
    size: int
    info_gain: float
    structure_coefficient: float = 0.5
    hazard_coefficient: float = 0.0
    objective_coefficient: float = 0.0
    associated_semantic_id: int = 0
    associated_semantic_name: str = ""
    associated_semantic_category: str = ""
    frontier_points: List[_Point] = field(default_factory=list)
    pocket_area_m2: Optional[float] = None
    # Full grid-cell membership is deployment metadata.  The model only reads
    # the fields above, while lifecycle checks use this exact current-map set
    # instead of comparing drifting centroids.
    grid_cells: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int32),
        repr=False,
    )


class _ShortTermMemory:
    """Per-robot pose/intent history matching ``ShortTermMemoryLite``.

    This is intentionally implemented locally so the ROS adapter remains a
    pure Python boundary and does not import the Habitat runtime package.
    """

    def __init__(self, capacity: int, spatial_threshold_m: float) -> None:
        self.capacity = max(int(capacity), 1)
        self.spatial_threshold = max(float(spatial_threshold_m), 0.0)
        self.steps: deque = deque(maxlen=self.capacity)
        self.targets: deque = deque(maxlen=self.capacity)
        self.target_xy: deque = deque(maxlen=self.capacity)
        self.target_changed: deque = deque(maxlen=self.capacity)
        self.target_relative_xy: deque = deque(maxlen=self.capacity)
        self.target_context: deque = deque(maxlen=self.capacity)
        self.target_present: deque = deque(maxlen=self.capacity)
        self.last_record_pos: Optional[np.ndarray] = None
        self.pending_target: Optional[np.ndarray] = None

    def update(
        self,
        current_pos: Sequence[float],
        target_feature: Optional[Sequence[float]],
    ) -> None:
        pos_xy = np.asarray(current_pos, dtype=np.float32).reshape(-1)[:2]
        target = (
            None
            if target_feature is None
            else np.asarray(target_feature, dtype=np.float32).reshape(-1)[:6]
        )
        if self.last_record_pos is None:
            self._add_record(pos_xy, target, target_changed=False)
            self.pending_target = None if target is None else target.copy()
            return

        moved = float(np.linalg.norm(pos_xy - self.last_record_pos)) > self.spatial_threshold
        changed = False
        record_target = self.pending_target
        if target is None:
            if self.pending_target is not None:
                changed = True
                record_target = None
        elif self.pending_target is None:
            changed = True
            record_target = target
        elif not np.allclose(target, self.pending_target, atol=1e-3):
            changed = True
            record_target = target

        if moved or changed:
            self._add_record(pos_xy, record_target, target_changed=changed)
        self.pending_target = None if target is None else target.copy()

    def _add_record(
        self,
        pos_xy: np.ndarray,
        target_feature: Optional[np.ndarray],
        *,
        target_changed: bool,
    ) -> None:
        pos_xy = np.asarray(pos_xy, dtype=np.float32).reshape(-1)[:2]
        present = target_feature is not None
        target = (
            np.zeros(6, dtype=np.float32)
            if target_feature is None
            else np.pad(
                np.asarray(target_feature, dtype=np.float32).reshape(-1)[:6],
                (0, max(0, 6 - np.asarray(target_feature).reshape(-1)[:6].size)),
            )[:6].astype(np.float32, copy=False)
        )
        self.steps.append(pos_xy.copy())
        self.targets.append(target.copy())
        self.target_xy.append(target[:2].copy())
        self.target_changed.append(bool(target_changed))
        self.target_relative_xy.append(target[:2] - pos_xy)
        self.target_context.append(target.copy())
        self.target_present.append(bool(present))
        self.last_record_pos = pos_xy.copy()

    def get_memory(self, use_richer_history: bool = False) -> tuple:
        if not use_richer_history:
            return (list(self.steps), list(self.targets))
        return (
            list(self.steps),
            list(self.targets),
            list(self.target_xy),
            list(self.target_changed),
            list(self.target_relative_xy),
            list(self.target_context),
            list(self.target_present),
        )


class _VisitedMemory:
    def __init__(self) -> None:
        self._nodes: List[Dict[str, Any]] = []

    def set_nodes(self, nodes: List[Dict[str, Any]]) -> None:
        self._nodes = list(nodes)

    def get_memory(self) -> List[Dict[str, Any]]:
        return list(self._nodes)


class RosBeliefAdapter:
    """Implements the lite env contract on top of ROS-side belief data."""

    def __init__(
        self,
        robot_names: Sequence[str],
        *,
        min_frontier_cluster_size: int = 5,
        occupied_threshold: int = DEFAULT_OCCUPIED_THRESHOLD,
        info_gain_cap_cells: int = DEFAULT_INFO_GAIN_CAP_CELLS,
        visited_tile_m: float = DEFAULT_VISITED_TILE_M,
        local_window_m: float = 8.0,
        max_steps: int = 128,
        max_frontiers: int = DEFAULT_MAX_FRONTIERS,
        history_capacity: int = DEFAULT_HISTORY_CAPACITY,
        history_spatial_threshold_m: float = DEFAULT_HISTORY_SPATIAL_THRESHOLD_M,
        trajectory_capacity: int = DEFAULT_TRAJECTORY_CAPACITY,
        monotonic_known_map: bool = True,
        cooldown_radius_m: float = DEFAULT_COOLDOWN_RADIUS_M,
        target_match_tolerance_m: float = DEFAULT_TARGET_MATCH_TOLERANCE_M,
    ) -> None:
        if not robot_names:
            raise ValueError("RosBeliefAdapter needs at least one robot name")
        if 0 < int(max_frontiers) < len(robot_names):
            raise ValueError(
                "max_frontiers must be disabled (<=0) or at least the robot "
                "count so every live commitment can remain representable"
            )
        self.robot_names: List[str] = [str(n) for n in robot_names]
        self.min_frontier_cluster_size = int(min_frontier_cluster_size)
        self.occupied_threshold = int(occupied_threshold)
        self.info_gain_cap_cells = int(info_gain_cap_cells)
        self.visited_tile_m = float(visited_tile_m)
        self.local_window_m = float(local_window_m)
        self.max_frontiers = int(max_frontiers)
        self.monotonic_known_map = bool(monotonic_known_map)
        self.cooldown_radius_m = max(float(cooldown_radius_m), 0.0)
        self.target_match_tolerance_m = max(
            float(target_match_tolerance_m),
            0.0,
        )

        # Contract attributes consumed via getattr() by the feature builders.
        self.selected_frontiers: List[_FrontierCluster] = []
        # Complete fresh/cooldown-filtered frontier set for lifecycle checks.
        # ``selected_frontiers`` is only the small model-facing top-k view and
        # must not define whether an already assigned target is still alive.
        self.current_frontiers: List[_FrontierCluster] = []
        self.robot_positions_dict: Dict[str, np.ndarray] = {}
        self.prev_robot_positions_dict: Dict[str, np.ndarray] = {}
        self.last_goal_positions: Dict[str, np.ndarray] = {}
        self.short_term_memories: Dict[str, _ShortTermMemory] = {
            name: _ShortTermMemory(
                capacity=history_capacity,
                spatial_threshold_m=history_spatial_threshold_m,
            )
            for name in self.robot_names
        }
        self.long_term_memory = _VisitedMemory()
        self.coverage_rate: float = 0.0
        self.time_seconds: float = 0.0
        self.path_length_meters: float = 0.0
        self.max_map_distance: float = 1.0
        self.max_visited_distance: float = 1.0
        self.max_frontier_cell_count: float = 200.0
        self._max_steps: int = int(max_steps)
        self._step_count: int = 0
        self._robot_moving_flags: Dict[str, float] = {}
        self._server_robot_positions: Dict[str, np.ndarray] = {}
        self._base_station_xy: Tuple[float, float] = (0.0, 0.0)
        self.comm_max_range_m: float = 25.3
        self._server_resource_state: Dict[str, Dict[str, float]] = {}

        # Real execution history.  Unlike the old adapter, observed free space
        # is not treated as if the robot physically traversed it.
        trajectory_len = max(int(trajectory_capacity), 2)
        self.robot_trajectories: Dict[str, deque] = {
            name: deque(maxlen=trajectory_len) for name in self.robot_names
        }
        self._goal_features: Dict[str, np.ndarray] = {}
        self._visit_stats: Dict[Tuple[int, int], Dict[str, float]] = {}
        self._robot_last_visit_tile: Dict[str, Tuple[int, int]] = {}

        # Frontier lifecycle state and diagnostics.
        self._frontier_generation: int = 0
        self._cooldown_targets: List[Dict[str, Any]] = []
        self._frontier_diagnostics: Dict[str, Any] = {
            "raw_clusters": 0,
            "valid_clusters": 0,
            "raw_cells": 0,
            "valid_cells": 0,
            "cooled_clusters": 0,
            "limited_clusters": 0,
        }
        self._known_to_unknown_last: int = 0
        self._known_to_unknown_total: int = 0
        self._map_geometry_resets: int = 0

        # Belief map state (lite convention grid).
        self.global_map: Optional[np.ndarray] = None
        self.server_global_map: Optional[np.ndarray] = None
        self._resolution: float = 0.05
        self._origin_xy: Tuple[float, float] = (0.0, 0.0)
        self._bounds_x: Tuple[float, float] = (0.0, 1.0)
        self._bounds_y: Tuple[float, float] = (0.0, 1.0)
        self._last_update_seconds: Optional[float] = None
        # Some graph/history utilities intentionally look through
        # ``env.visual_env``.  The ROS adapter itself supplies that tiny map
        # geometry surface.
        self.visual_env = self

    # ------------------------------------------------------------------
    # Belief ingestion
    # ------------------------------------------------------------------

    def update_belief(
        self,
        grid: np.ndarray,
        resolution: float,
        origin_xy: Tuple[float, float],
        robot_positions: Mapping[str, Sequence[float]],
        *,
        now_seconds: Optional[float] = None,
    ) -> None:
        """Ingest one server-belief snapshot.

        Args:
            grid: ``[H, W]`` int array in ROS OccupancyGrid convention
                (-1 unknown, 0..thr-1 free, >=thr occupied), row 0 at
                ``origin_y`` (standard ROS row-major layout).
            resolution: meters per cell.
            origin_xy: world coordinates of the grid cell (0, 0) corner.
            robot_positions: ``{robot_name: (x, y[, z])}`` in the map frame.
                Must cover every robot in ``robot_names``.
        """
        grid = np.asarray(grid)
        if grid.ndim != 2:
            raise ValueError(f"grid must be [H, W], got shape {grid.shape}")
        if not float(resolution) > 0.0:
            raise ValueError(f"resolution must be positive, got {resolution!r}")
        missing = [n for n in self.robot_names if n not in robot_positions]
        if missing:
            raise ValueError(f"missing robot positions for: {missing}")

        new_resolution = float(resolution)
        new_origin = (float(origin_xy[0]), float(origin_xy[1]))
        previous = self.server_global_map
        previous_resolution = float(self._resolution)
        previous_origin = self._origin_xy
        same_geometry = bool(
            previous is not None
            and previous.shape == grid.shape
            and np.isclose(self._resolution, new_resolution)
            and np.allclose(self._origin_xy, new_origin)
        )

        incoming = np.full(grid.shape, -1, dtype=np.int8)
        incoming_known = grid >= 0
        incoming[incoming_known & (grid < self.occupied_threshold)] = 0
        incoming[incoming_known & (grid >= self.occupied_threshold)] = 1

        self._known_to_unknown_last = 0
        if previous is not None and same_geometry:
            regressed = (previous >= 0) & (incoming < 0)
            self._known_to_unknown_last = int(np.count_nonzero(regressed))
            self._known_to_unknown_total += self._known_to_unknown_last
            if self.monotonic_known_map and self._known_to_unknown_last:
                incoming[regressed] = previous[regressed]
        elif previous is not None:
            # SLAM occupancy grids commonly expand and shift their origin.
            # Compare/fuse in world coordinates so old known cells do not
            # become artificial unknown borders merely because array geometry
            # changed.
            self._map_geometry_resets += 1
            reprojected = self._reproject_previous_known(
                previous,
                previous_resolution=previous_resolution,
                previous_origin=previous_origin,
                incoming=incoming,
                incoming_resolution=new_resolution,
                incoming_origin=new_origin,
                fuse=self.monotonic_known_map,
            )
            self._known_to_unknown_last = int(reprojected)
            self._known_to_unknown_total += self._known_to_unknown_last

        self._resolution = new_resolution
        self._origin_xy = new_origin
        h, w = grid.shape
        self._bounds_x = (self._origin_xy[0], self._origin_xy[0] + w * self._resolution)
        self._bounds_y = (self._origin_xy[1], self._origin_xy[1] + h * self._resolution)
        self.max_map_distance = float(
            max(np.hypot(w * self._resolution, h * self._resolution), 1e-6)
        )
        self.max_visited_distance = self.max_map_distance

        lite = incoming
        self.global_map = lite.copy()
        self.server_global_map = lite.copy()

        # Belief coverage: fraction of the belief grid that is known. This is
        # a proxy (the true coverable area is unknown on a real robot); it
        # only feeds the 1-dim global coverage feature.
        known = lite >= 0
        self.coverage_rate = float(
            np.clip(np.count_nonzero(known) / max(grid.size, 1), 0.0, 1.0)
        )

        if now_seconds is not None:
            self.time_seconds = float(now_seconds)
        elif self._last_update_seconds is not None:
            self.time_seconds += 1.0
        self._last_update_seconds = self.time_seconds
        self._step_count += 1

        # Robot bookkeeping: prev positions, moving flags, path integration.
        new_positions: Dict[str, np.ndarray] = {}
        for name in self.robot_names:
            p = np.asarray(robot_positions[name], dtype=np.float32).reshape(-1)
            if p.size < 2:
                raise ValueError(f"position for {name} needs at least (x, y)")
            pos = np.array([p[0], p[1], p[2] if p.size > 2 else 0.0], dtype=np.float32)
            prev = self.robot_positions_dict.get(name)
            if prev is not None:
                delta = float(np.linalg.norm(pos[:2] - prev[:2]))
                self.path_length_meters += delta
                self._robot_moving_flags[name] = 1.0 if delta > DEFAULT_MOVING_EPS_M else 0.0
                self.prev_robot_positions_dict[name] = prev
            else:
                self._robot_moving_flags[name] = 0.0
                self.prev_robot_positions_dict[name] = pos.copy()
            new_positions[name] = pos
        self.robot_positions_dict = new_positions
        self._server_robot_positions = {
            name: pos.copy() for name, pos in new_positions.items()
        }
        if self._step_count == 1:
            starts = np.stack([pos[:2] for pos in new_positions.values()], axis=0)
            self._base_station_xy = (
                float(starts[:, 0].mean()),
                float(starts[:, 1].mean()),
            )

        for name, pos in new_positions.items():
            self._record_trajectory_and_visit(name, pos)
            self.short_term_memories[name].update(
                pos,
                self._goal_features.get(name),
            )

        self._frontier_generation += 1
        self.selected_frontiers = self._extract_frontiers(lite)
        self.long_term_memory.set_nodes(self._build_visited_nodes(lite))

    @staticmethod
    def _reproject_previous_known(
        previous: np.ndarray,
        *,
        previous_resolution: float,
        previous_origin: Tuple[float, float],
        incoming: np.ndarray,
        incoming_resolution: float,
        incoming_origin: Tuple[float, float],
        fuse: bool,
    ) -> int:
        """Preserve overlapping known cells across map resize/re-anchoring.

        Unknown incoming cell centres are sampled in the previous grid's world
        frame.  This is exact for the common same-resolution integer-cell
        origin shift and conservative enough for resolution changes: only a
        previous known value can fill a currently unknown cell.
        """
        unknown_y, unknown_x = np.nonzero(incoming < 0)
        if unknown_x.size == 0:
            return 0

        world_x = (
            float(incoming_origin[0])
            + (unknown_x.astype(np.float64) + 0.5) * float(incoming_resolution)
        )
        world_y = (
            float(incoming_origin[1])
            + (unknown_y.astype(np.float64) + 0.5) * float(incoming_resolution)
        )
        previous_x = np.floor(
            (world_x - float(previous_origin[0])) / float(previous_resolution)
        ).astype(np.int64)
        previous_y = np.floor(
            (world_y - float(previous_origin[1])) / float(previous_resolution)
        ).astype(np.int64)
        previous_h, previous_w = previous.shape
        overlaps = (
            (previous_x >= 0)
            & (previous_x < previous_w)
            & (previous_y >= 0)
            & (previous_y < previous_h)
        )
        if not bool(overlaps.any()):
            return 0

        candidate_offsets = np.flatnonzero(overlaps)
        previous_values = previous[
            previous_y[candidate_offsets],
            previous_x[candidate_offsets],
        ]
        known_offsets = candidate_offsets[previous_values >= 0]
        count = int(known_offsets.size)
        if fuse and count:
            incoming[
                unknown_y[known_offsets],
                unknown_x[known_offsets],
            ] = previous[
                previous_y[known_offsets],
                previous_x[known_offsets],
            ]
        return count

    # ------------------------------------------------------------------
    # Frontier extraction (reuses stock lite clustering)
    # ------------------------------------------------------------------

    def _grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        return (
            self._origin_xy[0] + (float(gx) + 0.5) * self._resolution,
            self._origin_xy[1] + (float(gy) + 0.5) * self._resolution,
        )

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Public geometry hook used by deployment feature builders."""
        return self._grid_to_world(int(gx), int(gy))

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        return (
            int(np.floor((float(x) - self._origin_xy[0]) / self._resolution)),
            int(np.floor((float(y) - self._origin_xy[1]) / self._resolution)),
        )

    @property
    def map_bounds_xy(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return self._bounds_x, self._bounds_y

    @property
    def map_resolution(self) -> float:
        return float(self._resolution)

    @property
    def frontier_generation(self) -> int:
        return int(self._frontier_generation)

    def _record_trajectory_and_visit(self, robot_name: str, pos: np.ndarray) -> None:
        trajectory = self.robot_trajectories[robot_name]
        pos_xy = np.asarray(pos, dtype=np.float32).reshape(-1)[:2]
        if not trajectory or float(np.linalg.norm(pos_xy - trajectory[-1])) > DEFAULT_MOVING_EPS_M:
            trajectory.append(pos_xy.copy())

        tile_m = max(self.visited_tile_m, self._resolution)
        tile = (
            int(np.floor(float(pos_xy[0]) / tile_m)),
            int(np.floor(float(pos_xy[1]) / tile_m)),
        )
        stats = self._visit_stats.setdefault(
            tile,
            {"visit_count": 0.0, "last_visit_step": -1.0},
        )
        if self._robot_last_visit_tile.get(robot_name) != tile:
            stats["visit_count"] += 1.0
            self._robot_last_visit_tile[robot_name] = tile
        stats["last_visit_step"] = float(self._step_count)

    def _extract_frontiers(self, lite: np.ndarray) -> List[_FrontierCluster]:
        clusters2d = find_frontier_clusters(
            lite,
            self._grid_to_world,
            min_cluster_size=self.min_frontier_cluster_size,
        )
        out: List[_FrontierCluster] = []
        raw_cells = 0
        valid_cells_total = 0
        for c in clusters2d:
            cells = np.asarray(c.cells, dtype=np.int32).reshape(-1, 2)
            raw_cells += int(cells.shape[0])
            valid_mask = np.asarray(
                [self._is_frontier_cell(lite, int(px), int(py)) for px, py in cells],
                dtype=bool,
            )
            valid_cells = cells[valid_mask]
            valid_cells_total += int(valid_cells.shape[0])
            if int(valid_cells.shape[0]) < self.min_frontier_cluster_size:
                continue
            gain = self._pocket_info_gain(lite, valid_cells)
            pts = [
                _Point(*self._grid_to_world(int(px), int(py)))
                for px, py in valid_cells[:MAX_FRONTIER_POINTS]
            ]
            if bool(valid_mask.all()):
                centroid_xy = c.centroid_xy
            else:
                world = np.asarray(
                    [self._grid_to_world(int(px), int(py)) for px, py in valid_cells],
                    dtype=np.float32,
                )
                centroid_xy = (float(world[:, 0].mean()), float(world[:, 1].mean()))
            out.append(
                _FrontierCluster(
                    id=len(out),
                    centroid=_Point(float(centroid_xy[0]), float(centroid_xy[1])),
                    size=int(valid_cells.shape[0]),
                    info_gain=gain,
                    frontier_points=pts,
                    grid_cells=valid_cells.copy(),
                )
            )

        self._purge_cooldowns()
        before_cooldown = len(out)
        out = [cluster for cluster in out if not self._cluster_is_cooled(cluster)]
        cooled = before_cooldown - len(out)
        self.current_frontiers = list(out)
        before_limit = len(out)
        out = self._limit_frontiers(out)
        for idx, cluster in enumerate(out):
            cluster.id = idx
        self._frontier_diagnostics = {
            "raw_clusters": int(len(clusters2d)),
            "valid_clusters": int(before_cooldown),
            "raw_cells": int(raw_cells),
            "valid_cells": int(valid_cells_total),
            "cooled_clusters": int(cooled),
            "limited_clusters": int(max(before_limit - len(out), 0)),
        }
        return out

    @staticmethod
    def _is_frontier_cell(lite: np.ndarray, x: int, y: int) -> bool:
        h, w = lite.shape
        if not (0 <= x < w and 0 <= y < h) or int(lite[y, x]) != 0:
            return False
        return any(
            0 <= nx < w and 0 <= ny < h and int(lite[ny, nx]) == -1
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
        )

    def _limit_frontiers(
        self,
        clusters: Sequence[_FrontierCluster],
    ) -> List[_FrontierCluster]:
        clusters = list(clusters)
        if self.max_frontiers <= 0 or len(clusters) <= self.max_frontiers:
            return clusters

        robot_xy = [pos[:2] for pos in self.robot_positions_dict.values()]

        def utility(cluster: _FrontierCluster, pos: np.ndarray) -> float:
            centroid = np.array([cluster.centroid.x, cluster.centroid.y], dtype=np.float32)
            distance = float(np.linalg.norm(np.asarray(pos)[:2] - centroid))
            size_term = float(np.log1p(max(cluster.size, 0)) / np.log1p(200.0))
            return (
                2.0 * float(cluster.info_gain)
                + 0.25 * size_term
                - distance / max(self.max_map_distance, 1e-6)
            )

        chosen: List[_FrontierCluster] = []
        chosen_ids: set = set()
        # A model-facing top-k ranking may change solely because robots moved.
        # Reserve every still-live active target before ranking new choices so
        # commitment/lifecycle cannot mistake top-k eviction for disappearance.
        for name in self.robot_names:
            target = self.last_goal_positions.get(name)
            if target is None or len(chosen) >= self.max_frontiers:
                continue
            remaining = [c for c in clusters if id(c) not in chosen_ids]
            if not remaining:
                break
            best = min(
                remaining,
                key=lambda c: self._cluster_distance_to_xy(c, target),
            )
            if (
                self._cluster_distance_to_xy(best, target)
                <= self.target_match_tolerance_m
            ):
                chosen.append(best)
                chosen_ids.add(id(best))

        # Reserve one strong reachable candidate per robot before globally
        # filling the small deployment set.
        for pos in robot_xy:
            remaining = [c for c in clusters if id(c) not in chosen_ids]
            if not remaining or len(chosen) >= self.max_frontiers:
                break
            best = max(
                remaining,
                key=lambda c: (
                    utility(c, pos),
                    float(c.info_gain),
                    int(c.size),
                    -float(c.centroid.x),
                    -float(c.centroid.y),
                ),
            )
            chosen.append(best)
            chosen_ids.add(id(best))

        remaining = [c for c in clusters if id(c) not in chosen_ids]
        remaining.sort(
            key=lambda c: (
                -max((utility(c, pos) for pos in robot_xy), default=float(c.info_gain)),
                -float(c.info_gain),
                -int(c.size),
                float(c.centroid.x),
                float(c.centroid.y),
            )
        )
        chosen.extend(remaining[: max(self.max_frontiers - len(chosen), 0)])
        return chosen

    def _purge_cooldowns(self) -> None:
        self._cooldown_targets = [
            item
            for item in self._cooldown_targets
            if int(item["expires_step"]) > self._step_count
        ]

    def _cluster_is_cooled(self, cluster: _FrontierCluster) -> bool:
        return any(
            self._cluster_distance_to_xy(cluster, item["xy"])
            <= float(item["radius_m"])
            for item in self._cooldown_targets
        )

    def cooldown_target(
        self,
        target_xy: Sequence[float],
        *,
        updates: int = 30,
        radius_m: Optional[float] = None,
        reason: str = "stale",
    ) -> None:
        xy = np.asarray(target_xy, dtype=np.float32).reshape(-1)
        if xy.size < 2:
            raise ValueError("cooldown target needs at least (x, y)")
        radius = self.cooldown_radius_m if radius_m is None else max(float(radius_m), 0.0)
        expires = self._step_count + max(int(updates), 1)
        self._cooldown_targets.append(
            {
                "xy": xy[:2].copy(),
                "radius_m": radius,
                "expires_step": expires,
                "reason": str(reason),
            }
        )
        changed = False
        if self.current_frontiers:
            previous_count = len(self.current_frontiers)
            self.current_frontiers = [
                cluster
                for cluster in self.current_frontiers
                if not self._cluster_is_cooled(cluster)
            ]
            changed = changed or len(self.current_frontiers) != previous_count
        if self.selected_frontiers:
            previous_count = len(self.selected_frontiers)
            self.selected_frontiers = [
                cluster
                for cluster in self.selected_frontiers
                if not self._cluster_is_cooled(cluster)
            ]
            changed = changed or len(self.selected_frontiers) != previous_count
            for idx, cluster in enumerate(self.selected_frontiers):
                cluster.id = idx
        if changed:
            self._frontier_generation += 1

    def _cluster_distance_to_xy(
        self,
        cluster: _FrontierCluster,
        target_xy: Sequence[float],
    ) -> float:
        target = np.asarray(target_xy, dtype=np.float32).reshape(-1)[:2]
        cells = np.asarray(cluster.grid_cells, dtype=np.int32).reshape(-1, 2)
        if cells.size:
            world = np.asarray(
                [self._grid_to_world(int(px), int(py)) for px, py in cells],
                dtype=np.float32,
            )
            return float(np.linalg.norm(world - target.reshape(1, 2), axis=1).min())
        return float(
            np.linalg.norm(
                np.array(
                    [cluster.centroid.x, cluster.centroid.y],
                    dtype=np.float32,
                )
                - target
            )
        )

    def _match_frontier_in(
        self,
        target_xy: Sequence[float],
        clusters: Sequence[_FrontierCluster],
        *,
        tolerance_m: Optional[float] = None,
    ) -> Optional[int]:
        target = np.asarray(target_xy, dtype=np.float32).reshape(-1)
        if target.size < 2 or not clusters:
            return None
        best_idx = min(
            range(len(clusters)),
            key=lambda idx: self._cluster_distance_to_xy(clusters[idx], target[:2]),
        )
        best_distance = self._cluster_distance_to_xy(clusters[best_idx], target[:2])
        tolerance = (
            self.target_match_tolerance_m
            if tolerance_m is None
            else max(float(tolerance_m), 0.0)
        )
        return None if best_distance > tolerance else int(best_idx)

    def match_frontier(
        self,
        target_xy: Sequence[float],
        *,
        tolerance_m: Optional[float] = None,
    ) -> Optional[int]:
        """Return the matching index in the model-facing selected columns."""
        return self._match_frontier_in(
            target_xy,
            self.selected_frontiers,
            tolerance_m=tolerance_m,
        )

    def frontier_is_live(
        self,
        target_xy: Sequence[float],
        *,
        tolerance_m: Optional[float] = None,
    ) -> bool:
        """Check freshness against all current frontiers, not the top-k view."""
        return (
            self._match_frontier_in(
                target_xy,
                self.current_frontiers,
                tolerance_m=tolerance_m,
            )
            is not None
        )

    def _pocket_info_gain(self, lite: np.ndarray, cells: np.ndarray) -> float:
        """Unknown-pocket BFS behind the cluster, capped -> [0, 1].

        Mirrors ``st_entrygraph_lite/env.py::_estimate_frontier_info_gain``
        (absolute pocket size, NOT per-cell density -- density was measured
        to carry no ranking signal).
        """
        h, w = lite.shape
        seen: set = set()
        queue: deque = deque()
        for cell in np.asarray(cells):
            x, y = int(cell[0]), int(cell[1])
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if (nx, ny) in seen:
                    continue
                if 0 <= nx < w and 0 <= ny < h and lite[ny, nx] == -1:
                    seen.add((nx, ny))
                    queue.append((nx, ny))
        cap = max(self.info_gain_cap_cells, 1)
        while queue and len(seen) < cap:
            x, y = queue.popleft()
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if (nx, ny) in seen:
                    continue
                if 0 <= nx < w and 0 <= ny < h and lite[ny, nx] == -1:
                    seen.add((nx, ny))
                    queue.append((nx, ny))
        return float(min(len(seen) / float(cap), 1.0))

    # ------------------------------------------------------------------
    # Visited regions from the known belief (long-term memory equivalent)
    # ------------------------------------------------------------------

    def _build_visited_nodes(self, lite: np.ndarray) -> List[Dict[str, Any]]:
        """Coarse-tile the known area into visited-region nodes.

        Each tile with any known cells becomes one node carrying the fields
        ``build_visited_features`` reads (pos/area/known_ratio/free_ratio/
        area_type/last_visit_time/visit_count) plus ``region_id``/``neighbors``
        for the topology annotation pass in ``ScorerGraphBuilder``.
        """
        h, w = lite.shape
        tile_cells = max(int(round(self.visited_tile_m / self._resolution)), 1)
        nodes: List[Dict[str, Any]] = []
        tile_index: Dict[Tuple[int, int], int] = {}
        for ty in range(0, h, tile_cells):
            for tx in range(0, w, tile_cells):
                block = lite[ty : ty + tile_cells, tx : tx + tile_cells]
                total = block.size
                known = int(np.count_nonzero(block >= 0))
                if known == 0 or total == 0:
                    continue
                free = int(np.count_nonzero(block == 0))
                if free == 0:
                    continue
                cx = tx + block.shape[1] / 2.0
                cy = ty + block.shape[0] / 2.0
                wx, wy = self._grid_to_world(int(cx), int(cy))
                world_tile = (
                    int(np.floor(wx / max(self.visited_tile_m, self._resolution))),
                    int(np.floor(wy / max(self.visited_tile_m, self._resolution))),
                )
                visit = self._visit_stats.get(
                    world_tile,
                    {"last_visit_step": -1.0, "visit_count": 0.0},
                )
                region_id = len(nodes)
                tile_index[(tx // tile_cells, ty // tile_cells)] = region_id
                nodes.append(
                    {
                        "region_id": region_id,
                        "pos": np.array([wx, wy], dtype=np.float32),
                        "area": float(free) * self._resolution * self._resolution,
                        "known_ratio": float(known) / float(total),
                        "free_ratio": float(free) / float(total),
                        "area_type": 0.0,
                        "last_visit_step": float(visit["last_visit_step"]),
                        "last_visit_time": float(visit["last_visit_step"]),
                        "visit_count": float(visit["visit_count"]),
                        "neighbors": set(),
                        "_tile": (tx // tile_cells, ty // tile_cells),
                    }
                )
        for node in nodes:
            tx, ty = node["_tile"]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = tile_index.get((tx + dx, ty + dy))
                if nb is not None:
                    node["neighbors"].add(int(nb))
        for node in nodes:
            node.pop("_tile", None)
        return nodes

    # ------------------------------------------------------------------
    # Contract methods
    # ------------------------------------------------------------------

    def normalize_position_2d(self, x: float, y: float) -> Tuple[float, float]:
        (x_min, x_max) = self._bounds_x
        (y_min, y_max) = self._bounds_y
        span_x = max(x_max - x_min, 1e-6)
        span_y = max(y_max - y_min, 1e-6)
        return (
            float(np.clip((float(x) - x_min) / span_x, 0.0, 1.0)),
            float(np.clip((float(y) - y_min) / span_y, 0.0, 1.0)),
        )

    def normalize_distance(self, distance: float, max_distance: Optional[float] = None) -> float:
        denom = float(max_distance) if max_distance else self.max_map_distance
        return float(np.clip(float(distance) / max(denom, 1e-6), 0.0, 1.0))

    def get_action_masks(self) -> Optional[Dict[str, Any]]:
        if not self.selected_frontiers:
            return None
        m = len(self.selected_frontiers)
        if torch is None:  # pragma: no cover - torch is a hard dep in practice
            return {name: np.ones(m, dtype=bool) for name in self.robot_names}
        return {name: torch.ones(m, dtype=torch.bool) for name in self.robot_names}

    def action_mask_matrix(self) -> Optional[np.ndarray]:
        """Convenience ``[N, M]`` bool matrix for ``wrapper.assign``."""
        masks = self.get_action_masks()
        if masks is None:
            return None
        rows = []
        for name in self.robot_names:
            row = masks[name]
            rows.append(row.numpy() if hasattr(row, "numpy") else np.asarray(row))
        return np.stack(rows, axis=0).astype(bool)

    def get_local_observation(self, robot_name: str) -> np.ndarray:
        """16-dim local observation mirroring the lite env recipe."""
        robot_pos = self.robot_positions_dict.get(robot_name)
        if robot_pos is None:
            robot_pos = np.zeros(3, dtype=np.float32)
        pos_x, pos_y = self.normalize_position_2d(float(robot_pos[0]), float(robot_pos[1]))

        target_pos = self.last_goal_positions.get(robot_name)
        if target_pos is None:
            target_x, target_y, target_dist = 0.5, 0.5, 1.0
        else:
            target_x, target_y = self.normalize_position_2d(
                float(target_pos[0]), float(target_pos[1])
            )
            target_dist = self.normalize_distance(
                float(np.linalg.norm(robot_pos[:2] - np.asarray(target_pos)[:2]))
            )

        min_visited_dist = 1.0
        visited_nodes = self.long_term_memory.get_memory()
        if visited_nodes:
            robot_xy = robot_pos[:2]
            min_dist = min(
                float(np.linalg.norm(robot_xy - node["pos"][:2])) for node in visited_nodes
            )
            min_visited_dist = self.normalize_distance(min_dist, self.max_visited_distance)

        intent_alignment = 0.5
        prev_pos = self.prev_robot_positions_dict.get(robot_name, robot_pos)
        if target_pos is not None:
            move_vec = robot_pos[:2] - prev_pos[:2]
            target_vec = np.asarray(target_pos)[:2] - prev_pos[:2]
            move_norm = float(np.linalg.norm(move_vec))
            target_norm = float(np.linalg.norm(target_vec))
            if move_norm > 1e-6 and target_norm > 1e-6:
                alignment = float(np.dot(move_vec, target_vec) / (move_norm * target_norm))
                intent_alignment = float(np.clip((alignment + 1.0) * 0.5, 0.0, 1.0))

        time_ratio = float(np.clip(self._step_count / max(self._max_steps, 1), 0.0, 1.0))
        local_coverage_ratio = self._local_coverage_ratio(robot_name)
        is_moving = float(self._robot_moving_flags.get(robot_name, 0.0))

        return np.array(
            [
                pos_x,
                pos_y,
                target_x,
                target_y,
                target_dist,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                is_moving,
                min_visited_dist,
                intent_alignment,
                time_ratio,
                local_coverage_ratio,
            ],
            dtype=np.float32,
        )

    def _local_coverage_ratio(self, robot_name: str) -> float:
        if self.global_map is None:
            return 0.0
        pos = self.robot_positions_dict.get(robot_name)
        if pos is None:
            return 0.0
        h, w = self.global_map.shape
        gx = int((float(pos[0]) - self._origin_xy[0]) / self._resolution)
        gy = int((float(pos[1]) - self._origin_xy[1]) / self._resolution)
        r = max(int(self.local_window_m / self._resolution), 1)
        x0, x1 = max(gx - r, 0), min(gx + r + 1, w)
        y0, y1 = max(gy - r, 0), min(gy + r + 1, h)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        window = self.global_map[y0:y1, x0:x1]
        return float(np.count_nonzero(window >= 0) / max(window.size, 1))

    # ------------------------------------------------------------------
    # Assignment recording ("step" in the real world = publish goals)
    # ------------------------------------------------------------------

    def record_assignments(
        self,
        assignments: Mapping[Any, int],
        *,
        expected_generation: Optional[int] = None,
    ) -> Dict[str, Optional[Tuple[float, float]]]:
        """Record goal targets; returns ``{robot_name: (x, y) | None}``.

        Keys may be robot indices (matrix rows) or robot names. A frontier
        index outside the current list (e.g. a private KEEP/NOOP column from
        an [N, M+N] checkpoint) maps to ``None`` -> hold/no-op.
        """
        if (
            expected_generation is not None
            and int(expected_generation) != self._frontier_generation
        ):
            raise RuntimeError(
                "frontier generation changed between scoring and execution: "
                f"expected {expected_generation}, current {self._frontier_generation}"
            )
        m = len(self.selected_frontiers)
        out: Dict[str, Optional[Tuple[float, float]]] = {}
        for key, frontier_idx in assignments.items():
            name = self.robot_names[int(key)] if not isinstance(key, str) else key
            if name not in self.short_term_memories:
                raise KeyError(f"unknown robot in assignments: {name!r}")
            idx = int(frontier_idx)
            if 0 <= idx < m:
                c = self.selected_frontiers[idx].centroid
                target = (float(c.x), float(c.y))
                self.last_goal_positions[name] = np.array(
                    [target[0], target[1]], dtype=np.float32
                )
                cluster = self.selected_frontiers[idx]
                self._goal_features[name] = np.array(
                    [
                        target[0],
                        target[1],
                        float(cluster.info_gain),
                        float(cluster.structure_coefficient),
                        float(cluster.hazard_coefficient),
                        float(cluster.objective_coefficient),
                    ],
                    dtype=np.float32,
                )
                pos = self.robot_positions_dict.get(name)
                if pos is not None:
                    self.short_term_memories[name].update(
                        pos,
                        self._goal_features[name],
                    )
                out[name] = target
            else:
                out[name] = None
        return out

    def clear_goal(self, robot_name: str) -> None:
        if robot_name not in self.short_term_memories:
            raise KeyError(f"unknown robot: {robot_name!r}")
        self.last_goal_positions.pop(robot_name, None)
        self._goal_features.pop(robot_name, None)
        pos = self.robot_positions_dict.get(robot_name)
        if pos is not None:
            self.short_term_memories[robot_name].update(pos, None)

    def clear_all_goals(self) -> None:
        for robot_name in self.robot_names:
            self.clear_goal(robot_name)

    def step(
        self,
        actions: Mapping[Any, int],
        *,
        expected_generation: Optional[int] = None,
    ) -> Dict[str, Optional[Tuple[float, float]]]:
        """Contract-compat ``step``: execution happens in the real world.

        Records the chosen targets and returns them; the middleware shell is
        responsible for publishing navigation goals and for the world actually
        moving before the next ``update_belief``.
        """
        return self.record_assignments(
            actions,
            expected_generation=expected_generation,
        )

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------

    @property
    def frontier_xys(self) -> List[Tuple[float, float]]:
        return [(float(c.centroid.x), float(c.centroid.y)) for c in self.selected_frontiers]

    def get_visualization_state(self) -> Dict[str, Any]:
        """Return the schema consumed by ``build_path_data`` at deployment."""
        return {
            "global_map": None if self.global_map is None else self.global_map.copy(),
            "map_bounds_xy": self.map_bounds_xy,
            "robot_names": list(self.robot_names),
            "robot_positions": {
                name: pos[:2].copy()
                for name, pos in self.robot_positions_dict.items()
            },
            "robot_trajectories": {
                name: [point.copy() for point in trajectory]
                for name, trajectory in self.robot_trajectories.items()
            },
            "selected_frontiers": list(self.selected_frontiers),
            "visited_nodes": self.long_term_memory.get_memory(),
            "path_length_meters": float(self.path_length_meters),
        }

    def summary(self) -> Dict[str, Any]:
        raw_cells = int(self._frontier_diagnostics.get("raw_cells", 0))
        valid_cells = int(self._frontier_diagnostics.get("valid_cells", 0))
        return {
            "robots": len(self.robot_names),
            "frontiers": len(self.selected_frontiers),
            "current_frontiers": len(self.current_frontiers),
            "frontier_generation": int(self._frontier_generation),
            "frontier_valid_cell_ratio": (
                1.0 if raw_cells == 0 else round(valid_cells / raw_cells, 6)
            ),
            "frontier_diagnostics": dict(self._frontier_diagnostics),
            "active_cooldowns": len(self._cooldown_targets),
            "known_to_unknown_last": int(self._known_to_unknown_last),
            "known_to_unknown_total": int(self._known_to_unknown_total),
            "map_geometry_resets": int(self._map_geometry_resets),
            "visited_nodes": len(self.long_term_memory.get_memory()),
            "coverage_rate": round(self.coverage_rate, 4),
            "max_map_distance": round(self.max_map_distance, 2),
            "trajectory_points": {
                name: len(points) for name, points in self.robot_trajectories.items()
            },
            "step": self._step_count,
        }
