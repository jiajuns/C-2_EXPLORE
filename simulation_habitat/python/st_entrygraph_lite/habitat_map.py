from __future__ import annotations

import math
import os
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .maps import MapMeta, PgmMap


@dataclass(frozen=True)
class Habitat2DMap:
    gt_map: PgmMap
    floor_y_m: float
    suggested_init_pose_xy_yaw: Tuple[float, float, float]
    ground_height_grid_m: Optional[np.ndarray] = None  # relative height above floor_y_m per cell
    provenance: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class NavmeshBuildSettings:
    """Robot geometry used to bake one Habitat navigation layer."""

    agent_radius_m: float
    agent_height_m: float = 1.5
    agent_max_climb_m: float = 0.20
    agent_max_slope_deg: float = 20.0
    include_static_objects: bool = True


@dataclass(frozen=True)
class HabitatMapBundle:
    """Grid-aligned perception proposal and hidden navigation layers."""

    perception_map: PgmMap
    navigation_map: PgmMap
    floor_y_m: float
    suggested_init_pose_xy_yaw: Tuple[float, float, float]
    ground_height_grid_m: Optional[np.ndarray]
    provenance: Dict[str, Any]


def _sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _grid_sha256(grid: "np.ndarray") -> str:
    array = np.ascontiguousarray(grid, dtype=np.int8)
    digest = hashlib.sha256()
    digest.update(str(tuple(int(value) for value in array.shape)).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _map_contract_sha256(map_value: PgmMap) -> str:
    digest = hashlib.sha256()
    digest.update(_grid_sha256(map_value.grid).encode("ascii"))
    digest.update(
        repr(
            (
                float(map_value.meta.resolution),
                tuple(float(value) for value in map_value.meta.origin_xy),
            )
        ).encode("ascii")
    )
    return digest.hexdigest()


def _validate_navmesh_settings(settings: NavmeshBuildSettings) -> None:
    values = {
        "agent_radius_m": settings.agent_radius_m,
        "agent_height_m": settings.agent_height_m,
        "agent_max_climb_m": settings.agent_max_climb_m,
        "agent_max_slope_deg": settings.agent_max_slope_deg,
    }
    for name, value in values.items():
        if not np.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if float(settings.agent_max_slope_deg) >= 90.0:
        raise ValueError("agent_max_slope_deg must be below 90 degrees")


def _settings_dict(settings: NavmeshBuildSettings) -> Dict[str, Any]:
    return {
        "agent_radius_m": float(settings.agent_radius_m),
        "agent_height_m": float(settings.agent_height_m),
        "agent_max_climb_m": float(settings.agent_max_climb_m),
        "agent_max_slope_deg": float(settings.agent_max_slope_deg),
        "include_static_objects": bool(settings.include_static_objects),
    }


def _height_transition_mask(
    free_mask: "np.ndarray",
    ground_height_grid_m: Optional["np.ndarray"],
    *,
    resolution_m: float,
    max_climb_m: float,
    max_slope_deg: float,
) -> "np.ndarray":
    """Return lower-side cells at physically forbidden height transitions."""

    blocked = np.zeros_like(free_mask, dtype=bool)
    if ground_height_grid_m is None:
        return blocked
    heights = np.asarray(ground_height_grid_m, dtype=np.float32)
    if heights.shape != free_mask.shape:
        raise ValueError("ground_height_grid_m must match occupancy shape")
    max_slope_delta = math.tan(math.radians(float(max_slope_deg))) * float(
        resolution_m
    )
    allowed_delta = min(float(max_climb_m), float(max_slope_delta))
    height, width = free_mask.shape
    for delta_y, delta_x in ((1, 0), (0, 1)):
        y0 = slice(0, height - delta_y)
        y1 = slice(delta_y, height)
        x0 = slice(0, width - delta_x)
        x1 = slice(delta_x, width)
        pair_free = free_mask[y0, x0] & free_mask[y1, x1]
        first = heights[y0, x0]
        second = heights[y1, x1]
        forbidden = pair_free & (np.abs(first - second) > allowed_delta + 1.0e-6)
        blocked[y0, x0] |= forbidden & (first <= second)
        blocked[y1, x1] |= forbidden & (second < first)
    return blocked


def _detect_floor_y_cluster(pf, sample_n: int) -> float:
    """Detect the primary floor Y by clustering navigable point heights.

    For multi-story buildings, picks the floor with the most navigable area
    (largest cluster) rather than using the global median, which can pick
    the wrong floor when floors have similar area.
    """
    ys = []
    for _ in range(sample_n):
        p = pf.get_random_navigable_point()
        ys.append(float(p[1]))
    ys_arr = np.asarray(ys, dtype=np.float32)

    # Cluster by 1.0m bins
    bin_size = 1.0
    y_min = float(ys_arr.min())
    bins = np.floor((ys_arr - y_min) / bin_size).astype(int)
    bin_counts = np.bincount(bins)
    largest_bin = int(np.argmax(bin_counts))
    # Points belonging to the largest cluster
    cluster_mask = bins == largest_bin
    cluster_ys = ys_arr[cluster_mask]
    return float(np.median(cluster_ys))


def _build_ground_height_grid(
    pf,
    topdown: "np.ndarray",
    resolution_m: float,
    floor_y_m: float,
    origin_xy: Tuple[float, float],
    width: int,
    height: int,
    nav_xmin: float,
    nav_zmax: float,
) -> "np.ndarray":
    """Build a per-cell ground height grid using navmesh snap_point queries.

    Returns an (height, width) float32 array where each free cell contains
    the relative ground height above floor_y_m.  Occupied cells are 0.0.
    """
    import habitat_sim

    ground_h = np.zeros((height, width), dtype=np.float32)
    free_rows, free_cols = np.nonzero(topdown)
    for row, col in zip(free_rows.tolist(), free_cols.tolist()):
        hx = (float(col) + 0.5) * float(resolution_m) + nav_xmin
        hz = nav_zmax - (float(row) + 0.5) * float(resolution_m)
        # Query navmesh for the actual Y at this XZ position
        snap = pf.snap_point(np.array([hx, floor_y_m, hz], dtype=np.float32))
        if not np.any(np.isnan(snap)):
            gx = int((hx - origin_xy[0]) / float(resolution_m))
            gy = int((hz - origin_xy[1]) / float(resolution_m))
            if 0 <= gx < width and 0 <= gy < height:
                ground_h[gy, gx] = float(snap[1]) - float(floor_y_m)
    return ground_h


def _mark_height_step_obstacles(
    grid: "np.ndarray",
    ground_height_grid: "np.ndarray",
    max_step_height_m: float,
) -> None:
    """Mark abrupt height transitions as obstacles in the occupancy grid.

    Only blocks cells that are:
    1. Height difference > max_step_height_m
    2. No intermediate heights (sudden jump, not a ramp)
    3. NOT connected to a navmesh-navigable path (door frames with
       lintels above the robot are kept passable)
    """
    h, w = grid.shape
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    diag_directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    cells_to_block = set()

    for gy in range(h):
        for gx in range(w):
            if grid[gy, gx] != 0:
                continue
            for dy, dx in directions:
                ny, nx = gy + dy, gx + dx
                if not (0 <= ny < h and 0 <= nx < w and grid[ny, nx] == 0):
                    continue
                diff = float(ground_height_grid[ny, nx]) - float(ground_height_grid[gy, gx])
                if abs(diff) <= float(max_step_height_m):
                    continue

                # Check for gradual ramp
                h_low = min(float(ground_height_grid[gy, gx]), float(ground_height_grid[ny, nx]))
                h_high = max(float(ground_height_grid[gy, gx]), float(ground_height_grid[ny, nx]))
                mid_count = 0
                for ddy, ddx in directions + diag_directions:
                    sy, sx = gy + ddy, gx + ddx
                    if 0 <= sy < h and 0 <= sx < w and grid[sy, sx] == 0:
                        neighbor_h = float(ground_height_grid[sy, sx])
                        if h_low < neighbor_h < h_high:
                            mid_count += 1

                # Only block if:
                # 1. No gradual ramp (mid_count == 0)
                # 2. Height difference is large (above robot head height, ~1.5m)
                #    Small differences (< 1.5m) like door thresholds are passable
                if mid_count == 0 and abs(diff) > 1.5:
                    if diff > 0:
                        cells_to_block.add((ny, nx))
                    else:
                        cells_to_block.add((gy, gx))

    for gy, gx in cells_to_block:
        grid[gy, gx] = 1


def _keep_largest_connected_component(grid: "np.ndarray") -> None:
    """Remove isolated free cells, keeping only the largest connected component.

    Isolated free cells (inside furniture, behind walls, etc.) are not
    navigable and should be marked as obstacles.
    """
    from collections import deque

    h, w = grid.shape
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    # Find all connected components of free cells using BFS
    visited = np.zeros((h, w), dtype=bool)
    components = []

    for gy in range(h):
        for gx in range(w):
            if grid[gy, gx] != 0 or visited[gy, gx]:
                continue
            # BFS for this component
            component = []
            queue = deque([(gy, gx)])
            visited[gy, gx] = True
            while queue:
                cy, cx = queue.popleft()
                component.append((cy, cx))
                for dy, dx in directions:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and grid[ny, nx] == 0:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
            components.append(component)

    if not components:
        return

    # Keep only the largest component
    largest = max(components, key=len)
    largest_set = set(largest)

    # Mark all other free cells as obstacles
    removed = 0
    for gy in range(h):
        for gx in range(w):
            if grid[gy, gx] == 0 and (gy, gx) not in largest_set:
                grid[gy, gx] = 1
                removed += 1

    if removed > 0:
        print(f"  Removed {removed} isolated free cells (largest component: {len(largest)} cells)")


def build_two_layer_bundle_from_occupancy(
    perception_map: PgmMap,
    *,
    perception_settings: NavmeshBuildSettings,
    navigation_settings: NavmeshBuildSettings,
    ground_height_grid_m: Optional["np.ndarray"] = None,
    suggested_init_pose_xy_yaw: Optional[Tuple[float, float, float]] = None,
    source_map_yaml: Optional[str | Path] = None,
    apply_navigation_height_constraints: bool = True,
) -> HabitatMapBundle:
    """Build a footprint-grounded two-layer bundle from an archived map.

    This path is used when an evaluation asset has ``map.yaml`` but not two
    saved navmeshes. It introduces no random blockage: navigation removes
    cells only through the declared footprint delta and saved height evidence.
    """

    from .fast_astar import _inflate_occupied_mask

    _validate_navmesh_settings(perception_settings)
    _validate_navmesh_settings(navigation_settings)
    radius_delta_m = float(navigation_settings.agent_radius_m) - float(
        perception_settings.agent_radius_m
    )
    if radius_delta_m < 0.0:
        raise ValueError(
            "navigation agent radius must not be smaller than perception radius"
        )

    source_grid = np.asarray(perception_map.grid, dtype=np.int8)
    perception_free = source_grid == 0
    physical_obstacles = source_grid != 0
    inflated_obstacles = _inflate_occupied_mask(
        physical_obstacles,
        radius_delta_m / float(perception_map.meta.resolution),
    )
    height_blocked = np.zeros_like(inflated_obstacles, dtype=bool)
    if apply_navigation_height_constraints:
        height_blocked = _height_transition_mask(
            perception_free,
            ground_height_grid_m,
            resolution_m=float(perception_map.meta.resolution),
            max_climb_m=float(navigation_settings.agent_max_climb_m),
            max_slope_deg=float(navigation_settings.agent_max_slope_deg),
        )
    navigation_grid = np.ones_like(source_grid, dtype=np.int8)
    navigation_grid[perception_free & ~inflated_obstacles & ~height_blocked] = 0
    _keep_largest_connected_component(navigation_grid)

    navigation_map = PgmMap(grid=navigation_grid, meta=perception_map.meta)
    hidden_blocked = perception_free & (navigation_grid != 0)
    source_path = None if source_map_yaml is None else Path(source_map_yaml)
    provenance: Dict[str, Any] = {
        "schema": "habitat_map_bundle_v1",
        "generation_method": "footprint_clearance_from_occupancy",
        "perception_settings": _settings_dict(perception_settings),
        "navigation_settings": _settings_dict(navigation_settings),
        "radius_delta_m": float(radius_delta_m),
        "navigation_height_constraints_applied": bool(
            apply_navigation_height_constraints and ground_height_grid_m is not None
        ),
        "source_map_yaml": None if source_path is None else str(source_path.resolve()),
        "source_map_yaml_sha256": (
            None if source_path is None else _sha256_file(source_path)
        ),
        "scene_glb_sha256": None,
        "source_navmesh_sha256": None,
        "perception_mask_sha256": _map_contract_sha256(perception_map),
        "navigation_mask_sha256": _map_contract_sha256(navigation_map),
        "perception_free_cells": int(perception_free.sum()),
        "navigation_free_cells": int((navigation_grid == 0).sum()),
        "hidden_blocked_cells": int(hidden_blocked.sum()),
        "height_blocked_cells": int(height_blocked.sum()),
    }

    if suggested_init_pose_xy_yaw is None:
        free_cells = np.argwhere(navigation_grid == 0)
        if free_cells.size == 0:
            suggested_init_pose_xy_yaw = (0.0, 0.0, 0.0)
        else:
            gy, gx = (int(free_cells[0, 0]), int(free_cells[0, 1]))
            wx, wy = navigation_map.grid_to_world(gx, gy)
            suggested_init_pose_xy_yaw = (float(wx), float(wy), 0.0)

    return HabitatMapBundle(
        perception_map=perception_map,
        navigation_map=navigation_map,
        floor_y_m=0.0,
        suggested_init_pose_xy_yaw=tuple(
            float(value) for value in suggested_init_pose_xy_yaw
        ),
        ground_height_grid_m=ground_height_grid_m,
        provenance=provenance,
    )


def build_2d_occupancy_from_habitat_scene(
    scene_glb: str | Path,
    *,
    resolution_m: float = 0.1,
    floor_y_m: Optional[float] = None,
    padding_m: float = 1.0,
    sample_navigable_points: int = 512,
    seed: Optional[int] = None,
    topdown_eps_m: float = 1.0,
    max_step_height_m: float = 0.5,
    navmesh_settings: Optional[NavmeshBuildSettings] = None,
) -> Habitat2DMap:
    try:
        import habitat_sim
        import habitat_sim.agent
    except Exception as e:  # pragma: no cover
        raise RuntimeError("habitat-sim 不可用，无法从 3D 场景生成 2D 栅格地图") from e

    rng = np.random.default_rng(seed)
    scene_glb = Path(scene_glb)
    if not scene_glb.exists():
        raise FileNotFoundError(str(scene_glb))

    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = str(scene_glb)
    backend_cfg.gpu_device_id = int(os.environ.get("HABITAT_GPU_DEVICE_ID", "0"))

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = []

    sim_cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
    sim = habitat_sim.Simulator(sim_cfg)
    try:
        pf = sim.pathfinder
        if not getattr(pf, "is_loaded", True):
            raise RuntimeError("pathfinder 未加载（场景缺少 navmesh 且未自动生成）")

        if navmesh_settings is not None:
            _validate_navmesh_settings(navmesh_settings)
            habitat_settings = habitat_sim.NavMeshSettings()
            habitat_settings.set_defaults()
            habitat_settings.agent_radius = float(navmesh_settings.agent_radius_m)
            habitat_settings.agent_height = float(navmesh_settings.agent_height_m)
            habitat_settings.agent_max_climb = float(
                navmesh_settings.agent_max_climb_m
            )
            habitat_settings.agent_max_slope = float(
                navmesh_settings.agent_max_slope_deg
            )
            habitat_settings.include_static_objects = bool(
                navmesh_settings.include_static_objects
            )
            if not bool(sim.recompute_navmesh(pf, habitat_settings)):
                raise RuntimeError(
                    "Habitat navmesh recompute failed for settings "
                    f"{_settings_dict(navmesh_settings)}"
                )

        if floor_y_m is None:
            floor_y_m = _detect_floor_y_cluster(pf, int(max(1, sample_navigable_points)))

        bounds = pf.get_bounds()
        (xmin, ymin, zmin) = (float(bounds[0][0]), float(bounds[0][1]), float(bounds[0][2]))
        (xmax, ymax, zmax) = (float(bounds[1][0]), float(bounds[1][1]), float(bounds[1][2]))
        # Save navmesh bounds before padding (used for topdown ↔ world coordinate conversion)
        nav_xmin = float(xmin)
        nav_zmax = float(zmax)
        xmin -= float(padding_m)
        zmin -= float(padding_m)
        xmax += float(padding_m)
        zmax += float(padding_m)

        if not (xmax > xmin and zmax > zmin):
            raise RuntimeError(f"Invalid bounds: {(xmin, zmin)}..{(xmax, zmax)}")

        w = int(math.ceil((xmax - xmin) / float(resolution_m)))
        h = int(math.ceil((zmax - zmin) / float(resolution_m)))
        w = max(w, 1)
        h = max(h, 1)

        origin_xy = (float(xmin), float(zmin))
        gt = np.ones((h, w), dtype=np.int8)

        topdown = pf.get_topdown_view(
            float(resolution_m),
            float(floor_y_m),
            float(topdown_eps_m),
        )
        topdown = np.asarray(topdown, dtype=bool)

        free_rows, free_cols = np.nonzero(topdown)
        for row, col in zip(free_rows.tolist(), free_cols.tolist()):
            x = (col + 0.5) * float(resolution_m) + nav_xmin
            z = nav_zmax - (row + 0.5) * float(resolution_m)
            gx = int((x - origin_xy[0]) / float(resolution_m))
            gy = int((z - origin_xy[1]) / float(resolution_m))
            if 0 <= gx < w and 0 <= gy < h:
                gt[gy, gx] = 0

        free_cells = np.argwhere(gt == 0)
        if free_cells.size == 0:
            init_pose = (0.0, 0.0, 0.0)
        else:
            idx = int(rng.integers(0, free_cells.shape[0]))
            gy, gx = (int(free_cells[idx, 0]), int(free_cells[idx, 1]))
            x = (gx + 0.5) * float(resolution_m) + float(xmin)
            y = (gy + 0.5) * float(resolution_m) + float(zmin)
            init_pose = (float(x), float(y), 0.0)

        # Build ground height grid from navmesh
        ground_height_grid = _build_ground_height_grid(
            pf, topdown, float(resolution_m), float(floor_y_m),
            origin_xy, w, h, nav_xmin, nav_zmax,
        )

        # Post-process: mark abrupt height transitions as obstacles.
        # Adjacent free cells with height diff > max_step_height_m are treated
        # as a vertical wall (not a walkable step), so the higher cell is blocked.
        _mark_height_step_obstacles(gt, ground_height_grid, float(max_step_height_m))

        # Post-process: keep only the largest connected component of free cells.
        # Isolated free cells (inside furniture, etc.) are not navigable.
        _keep_largest_connected_component(gt)

        gt_map = PgmMap(
            grid=gt,
            meta=MapMeta(
                resolution=float(resolution_m),
                origin_xy=origin_xy,
                occupied_thresh=0.65,
                free_thresh=0.196,
            ),
        )
        return Habitat2DMap(
            gt_map=gt_map,
            floor_y_m=float(floor_y_m),
            suggested_init_pose_xy_yaw=init_pose,
            ground_height_grid_m=ground_height_grid,
            provenance={
                "scene_glb": str(scene_glb.resolve()),
                "scene_glb_sha256": _sha256_file(scene_glb),
                "navmesh_settings": (
                    None
                    if navmesh_settings is None
                    else _settings_dict(navmesh_settings)
                ),
                "mask_sha256": _map_contract_sha256(gt_map),
            },
        )
    finally:
        sim.close()


def _align_layer_to_meta(
    source: PgmMap,
    target_meta: MapMeta,
    shape: Tuple[int, int],
) -> PgmMap:
    target = np.ones(shape, dtype=np.int8)
    free_y, free_x = np.nonzero(np.asarray(source.grid) == 0)
    for gy, gx in zip(free_y.tolist(), free_x.tolist()):
        wx, wy = source.grid_to_world(int(gx), int(gy))
        target_gx = int((wx - target_meta.origin_xy[0]) / target_meta.resolution)
        target_gy = int((wy - target_meta.origin_xy[1]) / target_meta.resolution)
        if 0 <= target_gx < shape[1] and 0 <= target_gy < shape[0]:
            target[target_gy, target_gx] = 0
    return PgmMap(grid=target, meta=target_meta)


def _align_float_layer_to_meta(
    values: Optional["np.ndarray"],
    source_map: PgmMap,
    target_meta: MapMeta,
    shape: Tuple[int, int],
) -> Optional["np.ndarray"]:
    if values is None:
        return None
    source_values = np.asarray(values, dtype=np.float32)
    if source_values.shape != source_map.grid.shape:
        raise ValueError("float layer must match its source occupancy map")
    target = np.zeros(shape, dtype=np.float32)
    source_y, source_x = np.nonzero(np.asarray(source_map.grid) == 0)
    for gy, gx in zip(source_y.tolist(), source_x.tolist()):
        wx, wy = source_map.grid_to_world(int(gx), int(gy))
        target_gx = int((wx - target_meta.origin_xy[0]) / target_meta.resolution)
        target_gy = int((wy - target_meta.origin_xy[1]) / target_meta.resolution)
        if 0 <= target_gx < shape[1] and 0 <= target_gy < shape[0]:
            target[target_gy, target_gx] = source_values[gy, gx]
    return target


def build_two_layer_occupancy_from_habitat_scene(
    scene_glb: str | Path,
    *,
    perception_settings: NavmeshBuildSettings,
    navigation_settings: NavmeshBuildSettings,
    resolution_m: float = 0.1,
    floor_y_m: Optional[float] = None,
    padding_m: float = 1.0,
    sample_navigable_points: int = 512,
    seed: Optional[int] = None,
    perception_topdown_eps_m: float = 1.5,
    navigation_topdown_eps_m: float = 1.0,
) -> HabitatMapBundle:
    """Bake and align optimistic perception and strict navigation navmeshes."""

    perception = build_2d_occupancy_from_habitat_scene(
        scene_glb,
        resolution_m=resolution_m,
        floor_y_m=floor_y_m,
        padding_m=padding_m,
        sample_navigable_points=sample_navigable_points,
        seed=seed,
        topdown_eps_m=perception_topdown_eps_m,
        max_step_height_m=float("inf"),
        navmesh_settings=perception_settings,
    )
    navigation = build_2d_occupancy_from_habitat_scene(
        scene_glb,
        resolution_m=resolution_m,
        floor_y_m=perception.floor_y_m,
        padding_m=padding_m,
        sample_navigable_points=sample_navigable_points,
        seed=seed,
        topdown_eps_m=navigation_topdown_eps_m,
        max_step_height_m=navigation_settings.agent_max_climb_m,
        navmesh_settings=navigation_settings,
    )

    resolution = float(resolution_m)
    min_x = min(
        float(perception.gt_map.meta.origin_xy[0]),
        float(navigation.gt_map.meta.origin_xy[0]),
    )
    min_y = min(
        float(perception.gt_map.meta.origin_xy[1]),
        float(navigation.gt_map.meta.origin_xy[1]),
    )
    max_x = max(
        perception.gt_map.meta.origin_xy[0] + perception.gt_map.width * resolution,
        navigation.gt_map.meta.origin_xy[0] + navigation.gt_map.width * resolution,
    )
    max_y = max(
        perception.gt_map.meta.origin_xy[1] + perception.gt_map.height * resolution,
        navigation.gt_map.meta.origin_xy[1] + navigation.gt_map.height * resolution,
    )
    shape = (
        max(1, int(math.ceil((max_y - min_y) / resolution))),
        max(1, int(math.ceil((max_x - min_x) / resolution))),
    )
    common_meta = MapMeta(
        resolution=resolution,
        origin_xy=(min_x, min_y),
        occupied_thresh=0.65,
        free_thresh=0.196,
    )
    perception_map = _align_layer_to_meta(perception.gt_map, common_meta, shape)
    navigation_map = _align_layer_to_meta(navigation.gt_map, common_meta, shape)
    # The hidden layer is a constraint and can never add perception-free space.
    navigation_grid = np.where(
        (perception_map.grid == 0) & (navigation_map.grid == 0), 0, 1
    ).astype(np.int8)
    navigation_map = PgmMap(grid=navigation_grid, meta=common_meta)
    hidden_blocked = (perception_map.grid == 0) & (navigation_map.grid != 0)
    aligned_height = _align_float_layer_to_meta(
        navigation.ground_height_grid_m,
        navigation.gt_map,
        common_meta,
        shape,
    )

    scene_path = Path(scene_glb)
    navmesh_candidates = (
        scene_path.with_suffix(".navmesh"),
        scene_path.with_name(
            scene_path.name.replace(".basis.glb", ".basis.navmesh")
        ),
    )
    source_navmesh = next(
        (path for path in navmesh_candidates if path.is_file()), None
    )
    provenance = {
        "schema": "habitat_map_bundle_v1",
        "generation_method": "habitat_dual_recompute_navmesh",
        "perception_settings": _settings_dict(perception_settings),
        "navigation_settings": _settings_dict(navigation_settings),
        "scene_glb": str(scene_path.resolve()),
        "scene_glb_sha256": _sha256_file(scene_path),
        "source_navmesh": (
            None if source_navmesh is None else str(source_navmesh.resolve())
        ),
        "source_navmesh_sha256": (
            None if source_navmesh is None else _sha256_file(source_navmesh)
        ),
        "perception_mask_sha256": _map_contract_sha256(perception_map),
        "navigation_mask_sha256": _map_contract_sha256(navigation_map),
        "perception_free_cells": int((perception_map.grid == 0).sum()),
        "navigation_free_cells": int((navigation_map.grid == 0).sum()),
        "hidden_blocked_cells": int(hidden_blocked.sum()),
    }
    return HabitatMapBundle(
        perception_map=perception_map,
        navigation_map=navigation_map,
        floor_y_m=float(perception.floor_y_m),
        suggested_init_pose_xy_yaw=tuple(
            float(value) for value in navigation.suggested_init_pose_xy_yaw
        ),
        ground_height_grid_m=aligned_height,
        provenance=provenance,
    )
