from __future__ import annotations

import copy
import inspect
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

from .camera_depth_projection import (
    DEFAULT_CAMERA_DEPTH_MAX_RANGE_M,
    DEFAULT_CAMERA_DEPTH_MIN_RANGE_M,
    DEFAULT_CAMERA_HFOV_DEG,
    DEFAULT_LIDAR_MAX_RANGE_M,
    limit_depth_image_range,
    raycast_camera_aligned_depth_image,
)
from .datasets import ensure_habitat_test_scenes, find_any_scene_glb
from .g0_protocol import (
    build_execution_horizon_provenance,
    build_visual_frame_provenance,
)


@dataclass(frozen=True)
class MapToHabitat:
    tx_m: float = 0.0
    tz_m: float = 0.0
    yaw_rad: float = 0.0
    ground_y_m: float = 0.0


def _resolve_map_to_habitat(
    map_yaml: str | Path | None,
    explicit: Optional[MapToHabitat],
    *,
    require_sibling_alignment: bool = False,
) -> MapToHabitat:
    """Resolve a sibling Habitat alignment without overriding an explicit one.

    Archived map bundles keep ``habitat_alignment.yaml`` next to ``map.yaml``.
    An explicitly supplied transform remains authoritative, including an
    intentional all-zero transform.  Auto-discovered alignment files are
    validated strictly because a wrong floor height can silently render RGB-D
    from another storey while leaving the 2-D Lite pose apparently valid.
    """

    if explicit is not None:
        return explicit
    if map_yaml is None:
        if require_sibling_alignment:
            raise ValueError(
                "a sibling habitat_alignment.yaml requires an explicit map_yaml"
            )
        return MapToHabitat()

    map_path = Path(map_yaml).expanduser().resolve()
    alignment_path = map_path.with_name("habitat_alignment.yaml")
    if not alignment_path.is_file():
        if require_sibling_alignment:
            raise FileNotFoundError(
                f"map bundle lacks sibling habitat_alignment.yaml: {alignment_path}"
            )
        return MapToHabitat()

    payload = yaml.safe_load(alignment_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"alignment YAML must contain a mapping: {alignment_path}")
    declared_map = payload.get("map_yaml")
    if not isinstance(declared_map, str) or not declared_map.strip():
        raise ValueError(
            f"alignment YAML requires a non-empty map_yaml: {alignment_path}"
        )
    declared_path = Path(declared_map.strip()).expanduser()
    if not declared_path.is_absolute():
        declared_path = alignment_path.parent / declared_path
    if declared_path.resolve() != map_path:
        raise ValueError(
            "alignment YAML map does not match requested map: "
            f"{declared_path.resolve()} != {map_path}"
        )

    transform = payload.get("map_to_habitat")
    if not isinstance(transform, Mapping):
        raise ValueError(
            f"alignment YAML requires map_to_habitat: {alignment_path}"
        )
    required = ("tx_m", "tz_m", "yaw_rad", "ground_y_m")
    missing = [name for name in required if name not in transform]
    if missing:
        raise ValueError(
            f"alignment YAML map_to_habitat missing {missing}: {alignment_path}"
        )
    values = {name: float(transform[name]) for name in required}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError(
            f"alignment YAML map_to_habitat must be finite: {alignment_path}"
        )
    return MapToHabitat(**values)


LITE_BIRD_HFOV_DEG = 75.0
LITE_BIRD_HEIGHT_SCALE = 1.15
DEFAULT_CAMERA_SENSOR_HEIGHT_M = 1.25
DEFAULT_DEPTH_SOURCE = "camera"

# Cell cap for the pocket-based frontier info_gain. Mirrors the ``cap_cells``
# default of st_entrygraph_lite/env.py ``_estimate_frontier_info_gain`` (the
# per-robot path) so the server-side value shares the same normalization
# semantics: min(pocket_cell_count / cap, 1.0).
POCKET_INFO_GAIN_CAP_CELLS = 1000

# Environment-variable escape hatch for enabling pocket frontier features on
# collection commands that cannot plumb constructor kwargs. Unset/empty keeps
# the default-off (bit-exact legacy) behavior.
POCKET_FRONTIER_FEATURES_ENV_VAR = "LITE_POCKET_FRONTIER_FEATURES"


def _pocket_frontier_features_env_enabled() -> bool:
    value = os.environ.get(POCKET_FRONTIER_FEATURES_ENV_VAR, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _yaw_to_quat_wxyz_yup(yaw_rad: float):
    half = 0.5 * float(yaw_rad)
    w = float(math.cos(half))
    y = float(math.sin(half))
    try:
        import quaternion  # noqa: F401

        return np.quaternion(w, 0.0, y, 0.0)
    except Exception:
        return None


def _normalize_occupancy_grid(grid: np.ndarray) -> np.ndarray:
    arr = np.asarray(grid, dtype=np.int16).copy()
    arr[arr > 0] = 1
    return arr


def _coverage_rate_against_ground_truth(
    observed_grid: np.ndarray,
    ground_truth_grid: np.ndarray,
) -> float:
    """Return observed true-free area divided by reference free area.

    Counting every cell that the belief map labels free can exceed 100% when
    ray discretization marks a reference obstacle as free.  Evaluation must
    count only cells that are both observed-free and ground-truth-free.
    """
    observed = np.asarray(observed_grid)
    ground_truth = np.asarray(ground_truth_grid)
    if observed.shape != ground_truth.shape:
        raise ValueError(
            "coverage grids must have identical shapes: "
            f"{observed.shape} != {ground_truth.shape}"
        )
    reference_free = ground_truth == 0
    denominator = int(reference_free.sum())
    if denominator <= 0:
        return 0.0
    numerator = int(((observed == 0) & reference_free).sum())
    return float(numerator / denominator)


def _resolve_scene_glb_path(data_path: str | Path, scene_glb: Optional[str | Path]) -> Path:
    if scene_glb is not None:
        return Path(scene_glb)
    data_path = Path(data_path)
    test_scenes_dir = ensure_habitat_test_scenes(data_path)
    return find_any_scene_glb(test_scenes_dir)


def _prepare_gt_map(
    map_yaml: str | Path | None,
    data_path: str | Path,
    scene_glb: Optional[str | Path],
    map_to_habitat: MapToHabitat,
    auto_map_resolution_m: float,
    auto_map_padding_m: float,
    auto_map_floor_y_m: Optional[float],
    export_auto_map_dir: Optional[str | Path],
    seed: Optional[int],
    initial_pose_xy_yaw: Optional[Tuple[float, float, float]] = None,
    require_scene: bool = True,
    two_layer_map: bool = False,
    perception_navmesh_agent_radius_m: float = 0.05,
    navigation_navmesh_agent_radius_m: float = 0.30,
    navmesh_agent_height_m: float = 1.5,
    navigation_navmesh_max_climb_m: float = 0.20,
    navigation_navmesh_max_slope_deg: float = 20.0,
    perception_topdown_eps_m: float = 1.5,
    navigation_topdown_eps_m: float = 1.0,
    apply_navigation_height_constraints: bool = True,
) -> Tuple[
    Optional[Path],
    Any,
    Any,
    Tuple[float, float, float],
    MapToHabitat,
    Optional[np.ndarray],
    Dict[str, Any],
]:
    from st_entrygraph_lite.habitat_map import (
        NavmeshBuildSettings,
        build_2d_occupancy_from_habitat_scene,
        build_two_layer_bundle_from_occupancy,
        build_two_layer_occupancy_from_habitat_scene,
    )
    from st_entrygraph_lite.maps import load_ground_height_grid, load_ros_map, save_ground_height_grid, save_ros_map

    scene_glb_path = _resolve_scene_glb_path(data_path, scene_glb) if (map_yaml is None or require_scene) else None

    if map_yaml is None:
        if scene_glb_path is None:
            raise ValueError("scene_glb_path is required when map_yaml is None")
        if two_layer_map:
            perception_settings = NavmeshBuildSettings(
                agent_radius_m=float(perception_navmesh_agent_radius_m),
                agent_height_m=float(navmesh_agent_height_m),
                agent_max_climb_m=max(float(navigation_navmesh_max_climb_m), 0.50),
                agent_max_slope_deg=max(
                    float(navigation_navmesh_max_slope_deg), 45.0
                ),
            )
            navigation_settings = NavmeshBuildSettings(
                agent_radius_m=float(navigation_navmesh_agent_radius_m),
                agent_height_m=float(navmesh_agent_height_m),
                agent_max_climb_m=float(navigation_navmesh_max_climb_m),
                agent_max_slope_deg=float(navigation_navmesh_max_slope_deg),
            )
            bundle = build_two_layer_occupancy_from_habitat_scene(
                scene_glb_path,
                perception_settings=perception_settings,
                navigation_settings=navigation_settings,
                resolution_m=float(auto_map_resolution_m),
                padding_m=float(auto_map_padding_m),
                floor_y_m=auto_map_floor_y_m,
                seed=seed,
                perception_topdown_eps_m=float(perception_topdown_eps_m),
                navigation_topdown_eps_m=float(navigation_topdown_eps_m),
            )
            perception_map = bundle.perception_map
            navigation_map = bundle.navigation_map
            suggested_pose = bundle.suggested_init_pose_xy_yaw
            ground_height_grid = bundle.ground_height_grid_m
            floor_y = float(bundle.floor_y_m)
            provenance = dict(bundle.provenance)
        else:
            built = build_2d_occupancy_from_habitat_scene(
                scene_glb_path,
                resolution_m=float(auto_map_resolution_m),
                padding_m=float(auto_map_padding_m),
                floor_y_m=auto_map_floor_y_m,
                seed=seed,
            )
            perception_map = built.gt_map
            navigation_map = built.gt_map
            suggested_pose = built.suggested_init_pose_xy_yaw
            ground_height_grid = built.ground_height_grid_m
            floor_y = float(built.floor_y_m)
            provenance = dict(built.provenance or {})
        if export_auto_map_dir is not None:
            save_ros_map(navigation_map, export_auto_map_dir)
            if two_layer_map:
                save_ros_map(
                    perception_map,
                    export_auto_map_dir,
                    image_name="perception_map.pgm",
                    yaml_name="perception_map.yaml",
                )
            if ground_height_grid is not None:
                save_ground_height_grid(ground_height_grid, export_auto_map_dir)
        init_pose = (
            tuple(float(value) for value in initial_pose_xy_yaw)
            if initial_pose_xy_yaw is not None
            else suggested_pose
        )
        if map_to_habitat.ground_y_m == 0.0:
            map_to_habitat = MapToHabitat(
                tx_m=map_to_habitat.tx_m,
                tz_m=map_to_habitat.tz_m,
                yaw_rad=map_to_habitat.yaw_rad,
                ground_y_m=floor_y,
            )
        return (
            scene_glb_path,
            perception_map,
            navigation_map,
            init_pose,
            map_to_habitat,
            ground_height_grid,
            provenance,
        )

    source_map = load_ros_map(map_yaml)
    ground_height_grid = load_ground_height_grid(map_yaml)
    init_pose = (
        tuple(float(value) for value in initial_pose_xy_yaw)
        if initial_pose_xy_yaw is not None
        else (0.0, 0.0, 0.0)
    )
    if two_layer_map:
        bundle = build_two_layer_bundle_from_occupancy(
            source_map,
            perception_settings=NavmeshBuildSettings(
                agent_radius_m=float(perception_navmesh_agent_radius_m),
                agent_height_m=float(navmesh_agent_height_m),
                agent_max_climb_m=max(float(navigation_navmesh_max_climb_m), 0.50),
                agent_max_slope_deg=max(
                    float(navigation_navmesh_max_slope_deg), 45.0
                ),
            ),
            navigation_settings=NavmeshBuildSettings(
                agent_radius_m=float(navigation_navmesh_agent_radius_m),
                agent_height_m=float(navmesh_agent_height_m),
                agent_max_climb_m=float(navigation_navmesh_max_climb_m),
                agent_max_slope_deg=float(navigation_navmesh_max_slope_deg),
            ),
            ground_height_grid_m=ground_height_grid,
            suggested_init_pose_xy_yaw=init_pose,
            source_map_yaml=map_yaml,
            apply_navigation_height_constraints=bool(
                apply_navigation_height_constraints
            ),
        )
        return (
            scene_glb_path,
            bundle.perception_map,
            bundle.navigation_map,
            init_pose,
            map_to_habitat,
            ground_height_grid,
            dict(bundle.provenance),
        )
    return (
        scene_glb_path,
        source_map,
        source_map,
        init_pose,
        map_to_habitat,
        ground_height_grid,
        {},
    )


def _is_pose_on_free_cell(gt_map: Any, pose_xy_yaw: Tuple[float, float, float]) -> bool:
    x_m = float(pose_xy_yaw[0])
    y_m = float(pose_xy_yaw[1])
    gx, gy = gt_map.world_to_grid(x_m, y_m)
    if gx < 0 or gy < 0 or gx >= int(gt_map.width) or gy >= int(gt_map.height):
        return False
    return int(gt_map.grid[gy, gx]) == 0


def _get_largest_component_mask(grid: "np.ndarray") -> "np.ndarray":
    """Return a boolean mask where True = cell belongs to the largest connected component of free cells."""
    from collections import deque
    h, w = grid.shape
    visited = np.zeros((h, w), dtype=bool)
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    best_mask = None
    best_size = 0

    for gy in range(h):
        for gx in range(w):
            if grid[gy, gx] != 0 or visited[gy, gx]:
                continue
            # BFS
            component_mask = np.zeros((h, w), dtype=bool)
            queue = deque([(gy, gx)])
            visited[gy, gx] = True
            component_mask[gy, gx] = True
            size = 0
            while queue:
                cy, cx = queue.popleft()
                size += 1
                for dy, dx in directions:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and grid[ny, nx] == 0:
                        visited[ny, nx] = True
                        component_mask[ny, nx] = True
                        queue.append((ny, nx))
            if size > best_size:
                best_size = size
                best_mask = component_mask

    return best_mask if best_mask is not None else np.zeros((h, w), dtype=bool)


# Cache for largest component masks
_largest_component_cache: Dict[int, "np.ndarray"] = {}
_clearance_component_cache: Dict[Tuple[int, float], "np.ndarray"] = {}


def _get_largest_component_mask_cached(grid: "np.ndarray") -> "np.ndarray":
    """Get largest component mask with caching based on grid data pointer."""
    grid_id = id(grid)
    if grid_id not in _largest_component_cache:
        _largest_component_cache.clear()
        _largest_component_cache[grid_id] = _get_largest_component_mask(grid)
    return _largest_component_cache[grid_id]


def _clearance_free_mask(
    gt_map: Any,
    clearance_radius_m: float,
    *,
    largest_component_only: bool,
) -> "np.ndarray":
    """Return physical free cells whose footprint clears occupied cells."""

    radius_m = float(max(clearance_radius_m, 0.0))
    grid = np.asarray(gt_map.grid)
    if radius_m <= 0.0:
        if largest_component_only:
            return _get_largest_component_mask_cached(grid)
        return grid == 0
    key = (id(grid), radius_m)
    component = _clearance_component_cache.get(key)
    if component is None:
        from st_entrygraph_lite.fast_astar import belief_free_planning_grid

        planning_grid = belief_free_planning_grid(
            grid,
            resolution=float(gt_map.meta.resolution),
            inflation_radius_m=radius_m,
            ground_truth_grid=grid,
        )
        component = _get_largest_component_mask(planning_grid)
        _clearance_component_cache.clear()
        _clearance_component_cache[key] = component
    if largest_component_only:
        return component
    # The current profile always samples from the largest physical component;
    # retain the full-mask branch for helper completeness.
    from st_entrygraph_lite.fast_astar import belief_free_planning_grid

    return belief_free_planning_grid(
        grid,
        resolution=float(gt_map.meta.resolution),
        inflation_radius_m=radius_m,
        ground_truth_grid=grid,
    ) == 0


def _sample_free_pose_from_gt_map(
    gt_map: Any,
    rng: np.random.Generator,
    *,
    existing_poses: Optional[Sequence[Tuple[float, float, float]]] = None,
    min_distance_m: Optional[float] = None,
    largest_component_only: bool = True,
    clearance_radius_m: float = 0.0,
) -> Tuple[float, float, float]:
    # Only sample from the largest connected component of free cells
    free_cells = np.argwhere(
        _clearance_free_mask(
            gt_map,
            clearance_radius_m,
            largest_component_only=largest_component_only,
        )
    )
    if free_cells.size == 0:
        return (0.0, 0.0, 0.0)

    existing = list(existing_poses or [])
    resolution = float(gt_map.meta.resolution)
    if min_distance_m is None:
        min_distance_m = float(max(resolution * 4.0, 0.5))

    if existing:
        order = rng.permutation(free_cells.shape[0])
        for raw_idx in order.tolist():
            gy, gx = (int(free_cells[raw_idx, 0]), int(free_cells[raw_idx, 1]))
            x_m, y_m = gt_map.grid_to_world(gx, gy)
            if all(
                math.hypot(float(x_m) - float(px), float(y_m) - float(py)) >= min_distance_m
                for px, py, _ in existing
            ):
                yaw = float(rng.uniform(-math.pi, math.pi))
                return (float(x_m), float(y_m), yaw)

    idx = int(rng.integers(0, free_cells.shape[0]))
    gy, gx = (int(free_cells[idx, 0]), int(free_cells[idx, 1]))
    x_m, y_m = gt_map.grid_to_world(gx, gy)
    yaw = float(rng.uniform(-math.pi, math.pi))
    return (float(x_m), float(y_m), yaw)


def _resolve_default_reset_pose(
    gt_map: Any,
    suggested_pose_xy_yaw: Tuple[float, float, float],
    rng: np.random.Generator,
    *,
    existing_poses: Optional[Sequence[Tuple[float, float, float]]] = None,
    min_distance_m: Optional[float] = None,
    clearance_radius_m: float = 0.0,
) -> Tuple[float, float, float]:
    # Check if suggested pose is on a free cell in the largest component
    if _is_pose_on_free_cell(gt_map, suggested_pose_xy_yaw):
        x_m = float(suggested_pose_xy_yaw[0])
        y_m = float(suggested_pose_xy_yaw[1])
        gx, gy = gt_map.world_to_grid(x_m, y_m)
        component_mask = _clearance_free_mask(
            gt_map,
            clearance_radius_m,
            largest_component_only=True,
        )
        if component_mask[gy, gx]:
            return (
                float(suggested_pose_xy_yaw[0]),
                float(suggested_pose_xy_yaw[1]),
                float(suggested_pose_xy_yaw[2]),
            )
    # Suggested pose not in largest component, sample a new one
    return _sample_free_pose_from_gt_map(
        gt_map,
        rng,
        existing_poses=existing_poses,
        min_distance_m=min_distance_m,
        clearance_radius_m=clearance_radius_m,
    )


def _sample_pose_near_center_from_gt_map(
    gt_map: Any,
    rng: np.random.Generator,
    *,
    center_xy: Tuple[float, float],
    radius_m: float,
    existing_poses: Optional[Sequence[Tuple[float, float, float]]] = None,
    min_distance_m: float = 0.5,
    largest_component_only: bool = True,
    clearance_radius_m: float = 0.0,
) -> Optional[Tuple[float, float, float]]:
    # Only sample from the largest connected component
    free_cells = np.argwhere(
        _clearance_free_mask(
            gt_map,
            clearance_radius_m,
            largest_component_only=largest_component_only,
        )
    )
    if free_cells.size == 0:
        return None

    cx = float(center_xy[0])
    cy = float(center_xy[1])
    radius_m = float(max(radius_m, 0.0))
    existing = list(existing_poses or [])

    candidates: List[Tuple[float, float]] = []
    for gy, gx in free_cells:
        x_m, y_m = gt_map.grid_to_world(int(gx), int(gy))
        if math.hypot(float(x_m) - cx, float(y_m) - cy) <= radius_m:
            candidates.append((float(x_m), float(y_m)))

    if not candidates:
        return None

    order = rng.permutation(len(candidates))
    for raw_idx in order.tolist():
        x_m, y_m = candidates[raw_idx]
        if all(
            math.hypot(float(x_m) - float(px), float(y_m) - float(py)) >= float(min_distance_m)
            for px, py, _ in existing
        ):
            yaw = float(rng.uniform(-math.pi, math.pi))
            return (float(x_m), float(y_m), yaw)

    return None


def _compute_bird_view_resolution(gt_map: Any, *, width: int, height: int) -> Tuple[int, int]:
    map_width = max(int(gt_map.width), 1)
    map_height = max(int(gt_map.height), 1)
    map_aspect = float(map_width) / float(map_height)
    base_width = max(int(width), 1)
    base_height = max(int(height), 1)
    base_aspect = float(base_width) / float(base_height)

    if map_aspect >= base_aspect:
        bird_width = base_width
        bird_height = max(int(round(float(base_width) / max(map_aspect, 1e-6))), 1)
    else:
        bird_height = base_height
        bird_width = max(int(round(float(base_height) * map_aspect)), 1)
    return bird_width, bird_height


def _make_rgb_sensor_spec(habitat_sim, hsim, *, width: int, height: int, position: Sequence[float], orientation: Sequence[float]):
    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = hsim.SensorType.COLOR
    rgb.resolution = [int(height), int(width)]
    rgb.position = list(position)
    rgb.orientation = list(orientation)
    try:
        rgb.hfov = float(DEFAULT_CAMERA_HFOV_DEG)
    except Exception:
        pass
    return rgb


def _make_depth_sensor_spec(
    habitat_sim,
    hsim,
    *,
    width: int,
    height: int,
    position: Sequence[float],
    orientation: Sequence[float],
    max_depth_m: float = DEFAULT_CAMERA_DEPTH_MAX_RANGE_M,
):
    depth = habitat_sim.CameraSensorSpec()
    depth.uuid = "depth"
    depth.sensor_type = hsim.SensorType.DEPTH
    depth.resolution = [int(height), int(width)]
    depth.position = list(position)
    depth.orientation = list(orientation)
    try:
        depth.hfov = float(DEFAULT_CAMERA_HFOV_DEG)
    except Exception:
        pass
    try:
        depth.near = float(DEFAULT_CAMERA_DEPTH_MIN_RANGE_M)
    except Exception:
        pass
    try:
        depth.far = float(max_depth_m)
    except Exception:
        pass
    return depth


def _make_lite_primary_sensor_specs(
    habitat_sim,
    hsim,
    width: int,
    height: int,
    *,
    agent_id: Optional[int] = None,
    camera_depth_max_range_m: float = DEFAULT_CAMERA_DEPTH_MAX_RANGE_M,
    include_gt_semantic_diagnostic: bool = False,
):
    # Lite uses the 2D navigation convention yaw=0 -> +X in map/world coordinates.
    # Habitat camera forward is -Z in the agent local frame, so rotate RGB/Depth
    # by -90 deg around Y to align the camera forward with Lite +X.
    sensor_orientation = [0.0, -math.pi / 2.0, 0.0]
    sensor_position = [0.0, DEFAULT_CAMERA_SENSOR_HEIGHT_M, 0.0]

    rgb = _make_rgb_sensor_spec(
        habitat_sim,
        hsim,
        width=width,
        height=height,
        position=sensor_position,
        orientation=sensor_orientation,
    )
    depth = _make_depth_sensor_spec(
        habitat_sim,
        hsim,
        width=width,
        height=height,
        position=sensor_position,
        orientation=sensor_orientation,
        max_depth_m=camera_depth_max_range_m,
    )

    # habitat-sim keeps one simulator-wide sensor registry keyed only by UUID.
    # Reusing ``rgb``/``depth`` for several agents makes every subtree resolve
    # to the last registered camera, so all robots receive the same frozen
    # image.  Namespace UUIDs in shared simulators and normalize them back to
    # the public rgb/depth contract when observations are extracted.
    namespace = None if agent_id is None else f"agent_{int(agent_id)}"
    if namespace is not None:
        rgb.uuid = f"{namespace}_rgb"
        depth.uuid = f"{namespace}_depth"

    specs = [rgb, depth]
    if include_gt_semantic_diagnostic:
        semantic = habitat_sim.CameraSensorSpec()
        semantic.uuid = "gt_semantic_diagnostic"
        semantic.sensor_type = hsim.SensorType.SEMANTIC
        semantic.resolution = [int(height), int(width)]
        semantic.position = list(sensor_position)
        semantic.orientation = list(sensor_orientation)
        if namespace is not None:
            semantic.uuid = f"{namespace}_gt_semantic_diagnostic"
        try:
            semantic.hfov = float(DEFAULT_CAMERA_HFOV_DEG)
        except Exception:
            pass
        specs.append(semantic)
    return specs


def _make_lite_bird_sensor_specs(habitat_sim, hsim, width: int, height: int):
    bird_rgb = habitat_sim.CameraSensorSpec()
    bird_rgb.uuid = "bird_rgb"
    bird_rgb.sensor_type = hsim.SensorType.COLOR
    bird_rgb.resolution = [int(height), int(width)]
    bird_rgb.position = [0.0, 0.0, 0.0]
    bird_rgb.orientation = [-math.pi / 2.0, 0.0, 0.0]
    try:
        bird_rgb.hfov = float(LITE_BIRD_HFOV_DEG)
    except Exception:
        pass
    return [bird_rgb]


def _make_lite_sensor_specs(
    habitat_sim,
    hsim,
    width: int,
    height: int,
    bird_view_meta: Optional[Mapping[str, Any]] = None,
    *,
    camera_depth_max_range_m: float = DEFAULT_CAMERA_DEPTH_MAX_RANGE_M,
):
    del bird_view_meta
    return _make_lite_primary_sensor_specs(
        habitat_sim,
        hsim,
        width=width,
        height=height,
        camera_depth_max_range_m=camera_depth_max_range_m,
    ) + _make_lite_bird_sensor_specs(
        habitat_sim,
        hsim,
        width=width,
        height=height,
    )


def _make_ros_sensor_specs(
    habitat_sim,
    hsim,
    width: int,
    height: int,
    *,
    camera_depth_max_range_m: float = DEFAULT_CAMERA_DEPTH_MAX_RANGE_M,
):
    # Keep ROS+Habitat on its own fixed sensor spec so Lite-only visual fixes do
    # not silently change the ROS chain. This intentionally matches the
    # previously stable ROS behavior before the Lite visual debugging changes.
    sensor_orientation = [0.0, 0.0, 0.0]
    sensor_position = [0.0, DEFAULT_CAMERA_SENSOR_HEIGHT_M, 0.0]

    rgb = _make_rgb_sensor_spec(
        habitat_sim,
        hsim,
        width=width,
        height=height,
        position=sensor_position,
        orientation=sensor_orientation,
    )
    depth = _make_depth_sensor_spec(
        habitat_sim,
        hsim,
        width=width,
        height=height,
        position=sensor_position,
        orientation=sensor_orientation,
        max_depth_m=camera_depth_max_range_m,
    )
    return [rgb, depth]


def _pitch_down_quat_wxyz():
    half = -0.25 * math.pi
    w = float(math.cos(half))
    x = float(math.sin(half))
    try:
        import quaternion  # noqa: F401

        return np.quaternion(w, x, 0.0, 0.0)
    except Exception:
        return None


def _map_xy_to_habitat_xz(map_to_habitat: MapToHabitat, x_m: float, y_m: float) -> Tuple[float, float]:
    c = math.cos(float(map_to_habitat.yaw_rad))
    s = math.sin(float(map_to_habitat.yaw_rad))
    hx = float(map_to_habitat.tx_m) + c * float(x_m) - s * float(y_m)
    hz = float(map_to_habitat.tz_m) + s * float(x_m) + c * float(y_m)
    return hx, hz


def _map_points_to_robot_lidar_frame(
    points_xyz_map: np.ndarray,
    pose_xy_yaw: Tuple[float, float, float],
    *,
    sensor_height_m: float,
) -> np.ndarray:
    pts = np.asarray(points_xyz_map, dtype=np.float32).reshape((-1, 3))
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    x_m, y_m, yaw_rad = (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2]))
    dx = pts[:, 0] - x_m
    dy = pts[:, 1] - y_m
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    out = np.empty((pts.shape[0], 3), dtype=np.float32)
    out[:, 0] = c * dx + s * dy
    out[:, 1] = -s * dx + c * dy
    out[:, 2] = pts[:, 2] - float(sensor_height_m)
    return out


def _build_lidar_observation_payload(
    raw_scan: Mapping[str, Any],
    pose_xy_yaw: Tuple[float, float, float],
    *,
    sensor_height_m: float,
) -> Dict[str, Any]:
    points_xyz_map = np.asarray(
        raw_scan.get("points_xyz_map", np.zeros((0, 3), dtype=np.float32)),
        dtype=np.float32,
    ).reshape((-1, 3))
    return {
        "lidar_points_xyz_map": points_xyz_map.astype(np.float32, copy=True),
        "lidar_points_xyz_robot": _map_points_to_robot_lidar_frame(
            points_xyz_map,
            pose_xy_yaw,
            sensor_height_m=float(sensor_height_m),
        ),
    }


def _coerce_raw_lidar_scan_payload(raw_scan: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    return {
        "hit_mask": np.asarray(raw_scan.get("hit_mask", np.zeros((0,), dtype=bool)), dtype=bool).reshape(-1),
        "ranges_m": np.asarray(raw_scan.get("ranges_m", np.zeros((0,), dtype=np.float32)), dtype=np.float32).reshape(-1),
        "endpoints_xyz_map": np.asarray(
            raw_scan.get("endpoints_xyz_map", np.zeros((0, 3), dtype=np.float32)),
            dtype=np.float32,
        ).reshape((-1, 3)),
        "points_xyz_map": np.asarray(
            raw_scan.get("points_xyz_map", np.zeros((0, 3), dtype=np.float32)),
            dtype=np.float32,
        ).reshape((-1, 3)),
    }


def _lite_visual_pose_xy_yaw(
    gt_map: Any,
    pose_xy_yaw: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    x_m, y_m, yaw_m = (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2]))
    oy = float(gt_map.meta.origin_xy[1])
    max_y = oy + float(gt_map.height) * float(gt_map.meta.resolution)
    mirrored_y = oy + max_y - y_m
    # Position needs a vertical mirror to match the Lite map convention, but
    # the heading itself should stay in the original Lite/world convention.
    return x_m, float(mirrored_y), float(yaw_m)


def _compute_bird_view_meta(
    gt_map: Any,
    map_to_habitat: MapToHabitat,
    *,
    width: int,
    height: int,
    height_scale: float = LITE_BIRD_HEIGHT_SCALE,
    ground_height_grid: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    ox = float(gt_map.meta.origin_xy[0])
    oy = float(gt_map.meta.origin_xy[1])
    max_x = ox + float(gt_map.width) * float(gt_map.meta.resolution)
    max_y = oy + float(gt_map.height) * float(gt_map.meta.resolution)

    corners = [
        _map_xy_to_habitat_xz(map_to_habitat, ox, oy),
        _map_xy_to_habitat_xz(map_to_habitat, max_x, oy),
        _map_xy_to_habitat_xz(map_to_habitat, ox, max_y),
        _map_xy_to_habitat_xz(map_to_habitat, max_x, max_y),
    ]
    xs = [float(x) for x, _ in corners]
    zs = [float(z) for _, z in corners]
    min_hx = min(xs)
    max_hx = max(xs)
    min_hz = min(zs)
    max_hz = max(zs)
    span_x = max(max_hx - min_hx, 1.0)
    span_z = max(max_hz - min_hz, 1.0)

    hfov_deg = float(LITE_BIRD_HFOV_DEG)
    hfov_rad = math.radians(hfov_deg)
    aspect = max(float(width) / max(float(height), 1.0), 1e-6)
    vfov_rad = 2.0 * math.atan(math.tan(hfov_rad / 2.0) / aspect)
    height_x = 0.5 * span_x / max(math.tan(hfov_rad / 2.0), 1e-6)
    height_z = 0.5 * span_z / max(math.tan(vfov_rad / 2.0), 1e-6)
    camera_height_m = float(height_scale) * max(height_x, height_z)
    center_hx = 0.5 * (min_hx + max_hx)
    center_hz = 0.5 * (min_hz + max_hz)
    half_view_x = float(camera_height_m) * math.tan(hfov_rad / 2.0)
    half_view_z = float(camera_height_m) * math.tan(vfov_rad / 2.0)
    view_min_hx = float(center_hx - half_view_x)
    view_max_hx = float(center_hx + half_view_x)
    view_min_hz = float(center_hz - half_view_z)
    view_max_hz = float(center_hz + half_view_z)

    return {
        "camera_center_hx": float(center_hx),
        "camera_center_hz": float(center_hz),
        "camera_height_m": float(camera_height_m),
        "hfov_deg": float(hfov_deg),
        "image_width": int(width),
        "image_height": int(height),
        # The rendered bird image covers the padded view bounds, not the raw map
        # bounds. Use these view bounds for all pixel overlays so robot markers
        # align with the actual Habitat bird-eye render.
        "habitat_bounds_xz": ((view_min_hx, view_max_hx), (view_min_hz, view_max_hz)),
        "map_habitat_bounds_xz": ((float(min_hx), float(max_hx)), (float(min_hz), float(max_hz))),
        "view_habitat_bounds_xz": ((view_min_hx, view_max_hx), (view_min_hz, view_max_hz)),
        "map_to_habitat": {
            "tx_m": float(map_to_habitat.tx_m),
            "tz_m": float(map_to_habitat.tz_m),
            "yaw_rad": float(map_to_habitat.yaw_rad),
        },
    }


def _build_habitat_sim(
    scene_glb_path: Path,
    width: int,
    height: int,
    gpu_device_id: int,
    num_agents: int,
    *,
    enable_physics: bool = False,
    scene_dataset_config_file: Optional[str | Path] = None,
    sensor_specs_builder=None,
):
    try:
        import habitat_sim
        import habitat_sim.agent
        from habitat_sim import bindings as hsim
    except Exception as e:
        raise RuntimeError(
            "habitat-sim 不可用。请先安装 requirements-habitat.txt（会从源码编译 habitat-sim）"
        ) from e

    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = str(scene_glb_path)
    if scene_dataset_config_file is not None:
        backend_cfg.scene_dataset_config_file = str(scene_dataset_config_file)
    backend_cfg.gpu_device_id = int(os.environ.get("HABITAT_GPU_DEVICE_ID", str(gpu_device_id)))
    backend_cfg.enable_physics = bool(enable_physics)

    agent_cfgs = []
    if sensor_specs_builder is None:
        sensor_specs_builder = _make_lite_sensor_specs
    builder_params = inspect.signature(sensor_specs_builder).parameters
    accepts_agent_id = "agent_id" in builder_params
    for agent_id in range(int(num_agents)):
        agent_cfg = habitat_sim.agent.AgentConfiguration()
        builder_kwargs = {"width": width, "height": height}
        if accepts_agent_id:
            builder_kwargs["agent_id"] = agent_id
        agent_cfg.sensor_specifications = sensor_specs_builder(habitat_sim, hsim, **builder_kwargs)
        agent_cfg.action_space = {
            "stay": habitat_sim.agent.ActionSpec("move_forward", habitat_sim.agent.ActuationSpec(amount=0.0))
        }
        agent_cfgs.append(agent_cfg)

    sim_cfg = habitat_sim.Configuration(backend_cfg, agent_cfgs)
    try:
        sim = habitat_sim.Simulator(sim_cfg)
    except Exception as e:
        msg = str(e)
        if "unable to find CUDA device" in msg or "WindowlessContext" in msg or "WindowlessEglApplication" in msg:
            backend_cfg.gpu_device_id = -1
            sim_cfg = habitat_sim.Configuration(backend_cfg, agent_cfgs)
            sim = habitat_sim.Simulator(sim_cfg)
        else:
            raise

    agents = [sim.initialize_agent(i) for i in range(int(num_agents))]
    return sim, agents


def _snapshot_habitat_agent_states(agents: Sequence[Any]) -> List[Any]:
    """Capture body and explicit sensor state for every Habitat agent."""
    return [copy.deepcopy(agent.get_state()) for agent in agents]


def _restore_habitat_agent_states(
    agents: Sequence[Any],
    states: Sequence[Any],
) -> None:
    """Restore an exact Habitat state without re-inferring sensor transforms."""
    if len(agents) != len(states):
        raise ValueError(
            "Habitat agent-state count mismatch: "
            f"{len(states)} != {len(agents)}"
        )
    errors: List[Tuple[int, Exception]] = []
    for index, (agent, state) in enumerate(zip(agents, states)):
        try:
            agent.set_state(copy.deepcopy(state), infer_sensor_states=False)
        except Exception as exc:
            errors.append((index, exc))
    if errors:
        failed = ", ".join(str(index) for index, _ in errors)
        raise RuntimeError(
            "Habitat runtime could not explicitly restore body and sensor "
            f"states for agent indices: {failed}"
        ) from errors[0][1]


def _copy_sensor_observation(
    observation: Mapping[str, Any],
    *,
    include_gt_semantic_diagnostic: bool,
) -> Dict[str, Any]:
    """Detach one rendered frame from Habitat's reusable sensor buffers.

    Habitat may reuse the same NumPy backing storage on the next ``step``.
    Keeping a shallow ``dict`` therefore turns a sequence of distinct
    waypoint renders into several references to the final frame.  Copy array
    payloads at the delivery boundary so visual history remains immutable.
    """

    copied: Dict[str, Any] = {}
    for key, value in observation.items():
        if (
            str(key) == "gt_semantic_diagnostic"
            and not include_gt_semantic_diagnostic
        ):
            continue
        copied[key] = (
            value.copy() if isinstance(value, np.ndarray) else copy.deepcopy(value)
        )
    return copied


def _without_gt_semantic_diagnostic(observation: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy a normal observation while excluding diagnostic-only Habitat GT."""
    return _copy_sensor_observation(
        observation, include_gt_semantic_diagnostic=False
    )


def _visual_calibration_from_pose(
    pose_xy_yaw: Sequence[float],
    *,
    width: int,
    height: int,
    hfov_deg: float = DEFAULT_CAMERA_HFOV_DEG,
    camera_height_m: float = DEFAULT_CAMERA_SENSOR_HEIGHT_M,
) -> Dict[str, Any]:
    """Return explicit pinhole/world calibration for a delivered RGB-D frame."""

    pose = np.asarray(pose_xy_yaw, dtype=np.float64).reshape(-1)
    if pose.size < 3 or not np.isfinite(pose[:3]).all():
        raise ValueError("visual frame pose must contain finite x/y/yaw")
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise ValueError("visual frame dimensions must be positive")
    half_fov = math.radians(float(hfov_deg)) * 0.5
    focal = 0.5 * float(width) / max(math.tan(half_fov), 1.0e-8)
    intrinsics = np.asarray(
        [
            [focal, 0.0, 0.5 * (width - 1)],
            [0.0, focal, 0.5 * (height - 1)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    yaw = float(pose[2])
    # asym-branch fix (2026-12-03): the Habitat agent is placed at a vertically
    # mirrored map y (_lite_visual_pose_xy_yaw) with an unmirrored heading, so
    # the image-right axis is map (sin yaw, -cos yaw), not (-sin yaw, cos yaw).
    # Measured on HM3D 00440: depth points 0.3-2.0 m above ground land on
    # occupied map cells 96.6% with this column vs 64.3% (chance) with the old
    # one, i.e. every legacy RGB-D projection was left-right mirrored.
    camera_to_world = np.asarray(
        [
            [math.sin(yaw), 0.0, math.cos(yaw), float(pose[0])],
            [-math.cos(yaw), 0.0, math.sin(yaw), float(pose[1])],
            [0.0, -1.0, 0.0, float(camera_height_m)],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return {
        "intrinsics": intrinsics,
        "camera_to_world": camera_to_world,
        "robot_pose": tuple(float(value) for value in pose[:3]),
        "server_pose": tuple(float(value) for value in pose[:3]),
        "semantic_source": "none",
        "camera_hfov_deg": float(hfov_deg),
        "camera_image_size": (width, height),
    }


def _project_habitat_lidar_depth_for_agent(
    *,
    sim,
    agent,
    lidar_max_range_m: float,
    invalid_value: float = float("nan"),
    sensor_uuid: str = "rgb",
) -> np.ndarray:
    requested = str(sensor_uuid)
    sensor_key = requested
    if sensor_key not in agent._sensors:
        matches = [
            str(key)
            for key in agent._sensors
            if str(key).endswith(f"_{requested}")
        ]
        if len(matches) != 1:
            raise KeyError(
                f"agent has no unique {requested!r} sensor: {sorted(agent._sensors)}"
            )
        sensor_key = matches[0]
    camera_sensor = agent._sensors[sensor_key]
    return raycast_camera_aligned_depth_image(
        sim,
        camera_sensor=camera_sensor,
        max_range_m=float(lidar_max_range_m),
        invalid_value=float(invalid_value),
    )


def _normalize_agent_sensor_observation(
    observation: Mapping[str, Any],
) -> Dict[str, Any]:
    """Map namespaced Habitat UUIDs back to the public sensor names."""

    normalized: Dict[str, Any] = {}
    public_names = (
        "gt_semantic_diagnostic",
        "bird_rgb",
        "depth",
        "rgb",
    )
    for raw_key, value in observation.items():
        key = str(raw_key)
        public_key = next(
            (
                name
                for name in public_names
                if key == name or key.endswith(f"_{name}")
            ),
            key,
        )
        if public_key in normalized and public_key != key:
            raise ValueError(
                f"multiple Habitat sensors normalize to {public_key!r}"
            )
        normalized[public_key] = value
    return normalized


def _extract_agent_sensor_observation(obs_vis: Any, agent_id: int, robot_id: Optional[str] = None) -> Dict[str, Any]:
    if isinstance(obs_vis, dict):
        if robot_id is not None and robot_id in obs_vis and isinstance(obs_vis[robot_id], dict):
            return _normalize_agent_sensor_observation(obs_vis[robot_id])
        if agent_id in obs_vis and isinstance(obs_vis[agent_id], dict):
            return _normalize_agent_sensor_observation(obs_vis[agent_id])
        if str(agent_id) in obs_vis and isinstance(obs_vis[str(agent_id)], dict):
            return _normalize_agent_sensor_observation(obs_vis[str(agent_id)])
        agent_key = f"agent_{agent_id}"
        if agent_key in obs_vis and isinstance(obs_vis[agent_key], dict):
            return _normalize_agent_sensor_observation(obs_vis[agent_key])
        if "rgb" in obs_vis or "depth" in obs_vis:
            return _normalize_agent_sensor_observation(obs_vis)
    return {}


class LiteVisualEnv:
    def __init__(
        self,
        map_yaml: str | Path | None = None,
        data_path: str | Path = "data",
        scene_glb: Optional[str | Path] = None,
        scene_dataset_config_file: Optional[str | Path] = None,
        gt_semantic_diagnostic: bool = False,
        width: int = 320,
        height: int = 240,
        map_to_habitat: Optional[MapToHabitat] = None,
        require_sibling_alignment: bool = False,
        auto_map_resolution_m: float = 0.1,
        auto_map_padding_m: float = 1.0,
        auto_map_floor_y_m: Optional[float] = None,
        export_auto_map_dir: Optional[str | Path] = None,
        initial_pose_xy_yaw: Optional[Tuple[float, float, float]] = None,
        gpu_device_id: int = 0,
        seed: Optional[int] = None,
        render_mode: str = "embedded",
        vision_client: Optional[Any] = None,
        robot_id: str = "robot_1",
        scan_source: str = "grid",
        depth_source: str = DEFAULT_DEPTH_SOURCE,
        camera_depth_max_range_m: float = DEFAULT_CAMERA_DEPTH_MAX_RANGE_M,
        lidar_num_beams: int = 360,
        lidar_num_elevation_beams: int = 24,
        lidar_min_elevation_deg: float = -12.0,
        lidar_max_elevation_deg: float = 55.0,
        lidar_fov_rad: float = 2.0 * np.pi,
        lidar_max_range_m: float = DEFAULT_LIDAR_MAX_RANGE_M,
        lidar_sensor_height_m: float = 0.15,
        robot_height_m: float = 0.2,
        provide_lidar_observation: bool = False,
        frontier_fallback_min_cluster_size: Optional[int] = None,
        frontier_segment_length_m: Optional[float] = None,
        frontier_representative_mode: str = "centroid",
        frontier_standoff_distance_m: float = 0.0,
        frontier_min_spacing_m: float = 0.0,
        orient_to_frontier: bool = False,
        nominal_angular_speed_radps: Optional[float] = None,
        min_step_time_s: float = 0.0,
        planner_map_source: str = "ground_truth",
        planner_unknown_policy: str = "traversable",
        planner_inflation_radius_m: float = 0.0,
        two_layer_map: bool = False,
        perception_navmesh_agent_radius_m: float = 0.05,
        navigation_navmesh_agent_radius_m: float = 0.30,
        navmesh_agent_height_m: float = 1.5,
        navigation_navmesh_max_climb_m: float = 0.20,
        navigation_navmesh_max_slope_deg: float = 20.0,
        perception_topdown_eps_m: float = 1.5,
        navigation_topdown_eps_m: float = 1.0,
        apply_navigation_height_constraints: bool = True,
    ):
        from st_entrygraph_lite.env import EntryGraphLiteEnv

        self._rng = np.random.default_rng(seed)
        self._map_yaml = str(map_yaml) if map_yaml is not None else None
        self._map_to_habitat = _resolve_map_to_habitat(
            map_yaml,
            map_to_habitat,
            require_sibling_alignment=bool(require_sibling_alignment),
        )
        self._render_mode = str(render_mode)
        self._gt_semantic_diagnostic = bool(gt_semantic_diagnostic)
        self._semantic_asset_bundle = None
        self._latest_gt_semantic_diagnostic: Optional[Dict[str, Any]] = None
        self._vision_client = vision_client
        self._robot_id = str(robot_id)
        self._scan_source = str(scan_source)
        self._depth_source = str(depth_source)
        self._camera_depth_max_range_m = float(camera_depth_max_range_m)
        self._lidar_num_beams = int(lidar_num_beams)
        self._lidar_num_elevation_beams = int(lidar_num_elevation_beams)
        self._lidar_min_elevation_deg = float(lidar_min_elevation_deg)
        self._lidar_max_elevation_deg = float(lidar_max_elevation_deg)
        self._lidar_fov_rad = float(lidar_fov_rad)
        self._lidar_max_range_m = float(lidar_max_range_m)
        self._lidar_sensor_height_m = float(lidar_sensor_height_m)
        self._robot_height_m = float(robot_height_m)
        self._provide_lidar_observation = bool(provide_lidar_observation)
        self._use_habitat_lidar_observation = bool(self._provide_lidar_observation)
        self._latest_lidar_observation: Optional[Dict[str, Any]] = None
        self._bird_view_mask: Optional[np.ndarray] = None  # lazily computed
        if self._scan_source != "grid":
            raise ValueError(f"unsupported scan_source={self._scan_source!r}")
        if self._depth_source not in {"camera", "lidar_projected"}:
            raise ValueError(f"unsupported depth_source={self._depth_source!r}")

        (
            scene_glb_path,
            perception_map,
            navigation_map,
            init_pose,
            self._map_to_habitat,
            ground_height_grid,
            map_provenance,
        ) = _prepare_gt_map(
            map_yaml=map_yaml,
            data_path=data_path,
            scene_glb=scene_glb,
            map_to_habitat=self._map_to_habitat,
            auto_map_resolution_m=auto_map_resolution_m,
            auto_map_padding_m=auto_map_padding_m,
            auto_map_floor_y_m=auto_map_floor_y_m,
            export_auto_map_dir=export_auto_map_dir,
            seed=seed,
            initial_pose_xy_yaw=initial_pose_xy_yaw,
            require_scene=self._render_mode == "embedded",
            two_layer_map=bool(two_layer_map),
            perception_navmesh_agent_radius_m=float(
                perception_navmesh_agent_radius_m
            ),
            navigation_navmesh_agent_radius_m=float(
                navigation_navmesh_agent_radius_m
            ),
            navmesh_agent_height_m=float(navmesh_agent_height_m),
            navigation_navmesh_max_climb_m=float(
                navigation_navmesh_max_climb_m
            ),
            navigation_navmesh_max_slope_deg=float(
                navigation_navmesh_max_slope_deg
            ),
            perception_topdown_eps_m=float(perception_topdown_eps_m),
            navigation_topdown_eps_m=float(navigation_topdown_eps_m),
            apply_navigation_height_constraints=bool(
                apply_navigation_height_constraints
            ),
        )
        self._perception_gt_map = perception_map
        self._navigation_gt_map = navigation_map
        self._gt_map = navigation_map
        self._map_provenance = dict(map_provenance)
        self._ground_height_grid = ground_height_grid
        self._bird_view_size = _compute_bird_view_resolution(navigation_map, width=int(width), height=int(height))
        self._bird_view_meta = _compute_bird_view_meta(
            navigation_map,
            self._map_to_habitat,
            width=int(self._bird_view_size[0]),
            height=int(self._bird_view_size[1]),
            height_scale=1.0,
            ground_height_grid=ground_height_grid,
        )
        self._bird_view_meta["is_global"] = bool(self._render_mode in {"embedded", "ipc"})
        self._bird_agent_id: Optional[int] = None
        validated_init_pose = _resolve_default_reset_pose(
            navigation_map,
            init_pose,
            self._rng,
            clearance_radius_m=(
                float(planner_inflation_radius_m)
                if str(planner_map_source).strip().lower() == "belief_free"
                else 0.0
            ),
        )
        self._suggested_reset_pose: Optional[Tuple[float, float, float]] = validated_init_pose
        entry_map_kwargs: Dict[str, Any]
        if two_layer_map:
            entry_map_kwargs = {
                "perception_gt_map": perception_map,
                "navigation_gt_map": navigation_map,
                "map_provenance": map_provenance,
            }
        else:
            entry_map_kwargs = {"gt_map": navigation_map}
        self._lite = EntryGraphLiteEnv(
            **entry_map_kwargs,
            init_pose_xy_yaw=validated_init_pose,
            lidar_num_beams=self._lidar_num_beams,
            lidar_fov_rad=self._lidar_fov_rad,
            lidar_max_range_m=self._lidar_max_range_m,
            frontier_fallback_min_cluster_size=frontier_fallback_min_cluster_size,
            frontier_segment_length_m=frontier_segment_length_m,
            frontier_representative_mode=frontier_representative_mode,
            frontier_standoff_distance_m=float(frontier_standoff_distance_m),
            frontier_min_spacing_m=float(frontier_min_spacing_m),
            orient_to_frontier=bool(orient_to_frontier),
            nominal_angular_speed_radps=nominal_angular_speed_radps,
            min_step_time_s=float(min_step_time_s),
            planner_map_source=planner_map_source,
            planner_unknown_policy=planner_unknown_policy,
            planner_inflation_radius_m=float(planner_inflation_radius_m),
            scan_source="grid",
            scan_provider=None,
            seed=seed,
            ground_height_grid=ground_height_grid,
        )
        if self._render_mode == "embedded":
            if scene_glb_path is None:
                raise ValueError("scene_glb_path is required for embedded rendering")
            resolved_scene_dataset_config = scene_dataset_config_file
            if self._gt_semantic_diagnostic:
                from .habitat_semantics import resolve_semantic_asset_bundle

                self._semantic_asset_bundle = resolve_semantic_asset_bundle(
                    scene_glb_path,
                    scene_dataset_config=scene_dataset_config_file,
                )
                resolved_scene_dataset_config = (
                    self._semantic_asset_bundle.scene_dataset_config
                )
            self._bird_agent_id = 1
            self._sim, agents = _build_habitat_sim(
                scene_glb_path=scene_glb_path,
                width=width,
                height=height,
                gpu_device_id=gpu_device_id,
                num_agents=2,
                enable_physics=self._use_habitat_lidar_observation or self._depth_source == "lidar_projected",
                scene_dataset_config_file=resolved_scene_dataset_config,
                sensor_specs_builder=lambda habitat_sim, hsim, width, height, agent_id=None: (
                    _make_lite_bird_sensor_specs(
                        habitat_sim,
                        hsim,
                        width=int(self._bird_view_size[0]),
                        height=int(self._bird_view_size[1]),
                    )
                    if int(agent_id or 0) == int(self._bird_agent_id)
                    else _make_lite_primary_sensor_specs(
                        habitat_sim,
                        hsim,
                        width=width,
                        height=height,
                        agent_id=agent_id,
                        camera_depth_max_range_m=self._camera_depth_max_range_m,
                        include_gt_semantic_diagnostic=self._gt_semantic_diagnostic,
                    )
                ),
            )
            self._agent = agents[0]
            self._sync_bird_agent_state()
        elif self._render_mode in {"none", "ipc"}:
            self._sim = None
            self._agent = None
            if self._render_mode == "ipc" and self._vision_client is None:
                raise ValueError("vision_client is required when render_mode='ipc'")
            if self._use_habitat_lidar_observation and self._vision_client is None:
                raise ValueError("vision_client is required when Habitat lidar observations are enabled without embedded sim")
        else:
            raise ValueError(f"unsupported render_mode={self._render_mode!r}")

    def close(self) -> None:
        if self._sim is not None:
            self._sim.close()
        close_client = getattr(self._vision_client, "close", None)
        if callable(close_client):
            close_client()

    def reset(self, pose_xy_yaw: Optional[Tuple[float, float, float]] = None) -> Dict[str, Any]:
        if pose_xy_yaw is None and self._suggested_reset_pose is not None:
            pose_xy_yaw = self._suggested_reset_pose
        obs_lite = self._lite.reset(pose_xy_yaw=pose_xy_yaw)
        obs_vis = self._render_visual(obs_lite["pose"])
        self._maybe_refresh_lidar_observation(obs_lite["pose"])
        return self._attach_lidar_observation(
            self._merge_obs(
                obs_lite,
                obs_vis,
                include_gt_semantic_diagnostic=self._gt_semantic_diagnostic,
                camera_height_m=(
                    DEFAULT_CAMERA_SENSOR_HEIGHT_M
                    + self._get_ground_height_offset(obs_lite["pose"])
                ),
            )
        )

    def step_frontier(self, frontier_index: int) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        obs_lite, reward, done, info = self._lite.step_to_frontier(frontier_index)
        obs_vis = self._render_visual(obs_lite["pose"])
        self._maybe_refresh_lidar_observation(obs_lite["pose"])
        obs = self._attach_lidar_observation(
            self._merge_obs(
                obs_lite,
                obs_vis,
                include_gt_semantic_diagnostic=self._gt_semantic_diagnostic,
                camera_height_m=(
                    DEFAULT_CAMERA_SENSOR_HEIGHT_M
                    + self._get_ground_height_offset(obs_lite["pose"])
                ),
            )
        )
        return obs, float(reward), bool(done), info

    def step_random_frontier(self) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        obs = self._lite._make_obs()  # type: ignore[attr-defined]
        frontiers = obs.get("frontiers", [])
        if not frontiers:
            obs_vis = self._render_visual(obs["pose"])
            self._maybe_refresh_lidar_observation(obs["pose"])
            return self._attach_lidar_observation(
                self._merge_obs(
                    obs,
                    obs_vis,
                    include_gt_semantic_diagnostic=self._gt_semantic_diagnostic,
                    camera_height_m=(
                        DEFAULT_CAMERA_SENSOR_HEIGHT_M
                        + self._get_ground_height_offset(obs["pose"])
                    ),
                )
            ), 0.0, False, {"reason": "no_frontiers", "attempt": None}
        idx = int(self._rng.integers(0, len(frontiers)))
        return self.step_frontier(idx)

    def _hide_second_floor_objects(self) -> list:
        """Hide objects above the first floor ceiling. Returns list of (obj, original_visible) for restoration."""
        if self._sim is None or self._ground_height_grid is None:
            return []

        max_reachable_h = float(np.max(self._ground_height_grid))
        if max_reachable_h < 0.5:
            return []  # no significant height variation

        first_floor_ceiling = float(self._map_to_habitat.ground_y_m) + 2.0
        hidden = []

        try:
            obj_ids = self._sim.get_object_ids()
            for obj_id in obj_ids:
                obj = self._sim.get_object(obj_id)
                pos = obj.translation
                if float(pos[1]) > first_floor_ceiling:
                    hidden.append((obj_id, obj.visible))
                    obj.visible = False
        except Exception:
            pass

        return hidden

    def _restore_second_floor_objects(self, hidden: list) -> None:
        """Restore visibility of hidden second-floor objects."""
        if self._sim is None:
            return
        for obj_id, was_visible in hidden:
            try:
                obj = self._sim.get_object(obj_id)
                obj.visible = was_visible
            except Exception:
                pass

    def _render_visual(self, pose_xy_yaw: Tuple[float, float, float]) -> Dict[str, Any]:
        if self._render_mode == "none":
            return {}
        if self._render_mode == "ipc":
            observations = self._vision_client.render({self._robot_id: pose_xy_yaw})
            out = _extract_agent_sensor_observation(observations, 0, robot_id=self._robot_id)
            raw_bird_obs = observations.get("__bird_view__", {}) if isinstance(observations, Mapping) else {}
            if isinstance(raw_bird_obs, Mapping) and "bird_rgb" in raw_bird_obs:
                out["bird_rgb"] = raw_bird_obs["bird_rgb"]
            return out
        self._sync_habitat_pose(pose_xy_yaw)
        actions = {0: "stay"}
        if self._bird_agent_id is not None:
            actions[int(self._bird_agent_id)] = "stay"

        # Hide second-floor objects before rendering bird view
        hidden_objs = self._hide_second_floor_objects()
        try:
            sensor_obs = self._sim.step(actions)
        finally:
            self._restore_second_floor_objects(hidden_objs)

        out = _extract_agent_sensor_observation(sensor_obs, 0)
        if self._bird_agent_id is not None:
            bird_obs = _extract_agent_sensor_observation(sensor_obs, int(self._bird_agent_id))
            if "bird_rgb" in bird_obs:
                out["bird_rgb"] = bird_obs["bird_rgb"]
        if self._depth_source == "lidar_projected":
            out["depth"] = _project_habitat_lidar_depth_for_agent(
                sim=self._sim,
                agent=self._agent,
                lidar_max_range_m=self._lidar_max_range_m,
            )
        elif isinstance(out.get("depth"), np.ndarray):
            out["depth"] = limit_depth_image_range(
                out["depth"],
                max_depth_m=self._camera_depth_max_range_m,
                invalid_value=float("nan"),
            )
        return out

    def _make_habitat_lidar_spec(self):
        from .habitat_lidar import HabitatLidarSpec

        return HabitatLidarSpec(
            num_azimuth_beams=self._lidar_num_beams,
            num_elevation_beams=self._lidar_num_elevation_beams,
            min_azimuth_rad=-0.5 * self._lidar_fov_rad,
            max_azimuth_rad=0.5 * self._lidar_fov_rad,
            min_elevation_deg=self._lidar_min_elevation_deg,
            max_elevation_deg=self._lidar_max_elevation_deg,
            max_range_m=self._lidar_max_range_m,
            sensor_height_m=self._lidar_sensor_height_m,
        )

    def _collect_raw_habitat_lidar_scan(self, pose_xy_yaw: Tuple[float, float, float]) -> Dict[str, np.ndarray]:
        if self._sim is not None:
            from .habitat_lidar import simulate_lidar_scan

            scan = simulate_lidar_scan(
                self._sim,
                pose_xy_yaw=pose_xy_yaw,
                map_to_habitat=self._map_to_habitat,
                spec=self._make_habitat_lidar_spec(),
            )
            return _coerce_raw_lidar_scan_payload(
                {
                    "hit_mask": scan.hit_mask,
                    "ranges_m": scan.ranges_m,
                    "endpoints_xyz_map": scan.endpoints_xyz_map,
                    "points_xyz_map": scan.points_xyz_map,
                }
            )

        if self._vision_client is not None:
            scans = self._vision_client.scan_lidar({self._robot_id: pose_xy_yaw}, spec=self._make_habitat_lidar_spec())
            scan = scans.get(self._robot_id)
            if not isinstance(scan, Mapping):
                raise RuntimeError(f"missing lidar scan for {self._robot_id}")
            return _coerce_raw_lidar_scan_payload(scan)

        raise RuntimeError("habitat lidar scan requires embedded sim or vision client")

    def _store_lidar_observation(self, raw_scan: Mapping[str, Any], pose_xy_yaw: Tuple[float, float, float]) -> None:
        self._latest_lidar_observation = _build_lidar_observation_payload(
            raw_scan,
            pose_xy_yaw,
            sensor_height_m=self._lidar_sensor_height_m,
        )

    def _maybe_refresh_lidar_observation(self, pose_xy_yaw: Tuple[float, float, float]) -> None:
        if not self._provide_lidar_observation:
            return
        raw_scan = self._collect_raw_habitat_lidar_scan(pose_xy_yaw)
        self._store_lidar_observation(raw_scan, pose_xy_yaw)

    def _get_ground_height_offset(self, pose_xy_yaw: Tuple[float, float, float]) -> float:
        """Return the relative ground height above floor_y_m at the robot's current cell."""
        if self._ground_height_grid is None:
            return 0.0
        x_m = float(pose_xy_yaw[0])
        y_m = float(pose_xy_yaw[1])
        gx, gy = self._gt_map.world_to_grid(x_m, y_m)
        if 0 <= gx < self._gt_map.width and 0 <= gy < self._gt_map.height:
            return float(self._ground_height_grid[gy, gx])
        return 0.0

    def _compute_bird_view_mask(self) -> Optional[np.ndarray]:
        """Compute a mask for the bird view: True = reachable, False = unreachable.

        Uses BFS from flat cells to find all reachable cells, then builds a
        mask that hides unreachable areas in the bird view.
        """
        if self._ground_height_grid is None:
            return None

        from collections import deque

        hgt = self._ground_height_grid
        gt = self._gt_map

        # BFS from flat cells
        low_cells = [(gy, gx) for gy in range(gt.height) for gx in range(gt.width)
                     if gt.grid[gy, gx] == 0 and abs(hgt[gy, gx]) < 0.05]
        if not low_cells:
            return None

        visited = set()
        queue = deque([low_cells[0]])
        visited.add(low_cells[0])
        while queue:
            cy, cx = queue.popleft()
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < gt.height and 0 <= nx < gt.width and (ny, nx) not in visited:
                    if gt.grid[ny, nx] == 0:
                        visited.add((ny, nx))
                        queue.append((ny, nx))

        # Build mask: True where reachable
        mask = np.zeros((gt.height, gt.width), dtype=bool)
        for gy, gx in visited:
            mask[gy, gx] = True

        return mask

    def _apply_bird_view_mask(self, bird_rgb: np.ndarray) -> np.ndarray:
        """Return bird view as-is (no filtering)."""
        return bird_rgb

    def _sync_habitat_pose(self, pose_xy_yaw: Tuple[float, float, float]) -> None:
        if self._agent is None:
            return
        x_m, y_m, yaw_m = _lite_visual_pose_xy_yaw(self._gt_map, pose_xy_yaw)
        hx, hz = _map_xy_to_habitat_xz(self._map_to_habitat, x_m, y_m)
        hyaw = float(self._map_to_habitat.yaw_rad + yaw_m)
        q = _yaw_to_quat_wxyz_yup(hyaw)
        ground_offset = self._get_ground_height_offset(pose_xy_yaw)

        state = self._agent.get_state()
        state.position = np.array(
            [hx, float(self._map_to_habitat.ground_y_m) + ground_offset, hz],
            dtype=np.float32,
        )
        if q is not None:
            state.rotation = q
        # ``get_state()`` carries the previous explicit sensor poses.  Habitat
        # otherwise preserves those poses when the body is teleported, which
        # makes path-intermediate RGB-D frames visually frozen even though the
        # robot pose/provenance changes.  Re-infer every mounted sensor from
        # the updated body transform.
        self._agent.set_state(state, infer_sensor_states=True)
        self._sync_bird_agent_state()

    def _sync_bird_agent_state(self) -> None:
        if self._sim is None or self._bird_agent_id is None:
            return
        bird_agent = self._sim.get_agent(int(self._bird_agent_id))
        state = bird_agent.get_state()
        state.position = np.array(
            [
                float(self._bird_view_meta["camera_center_hx"]),
                float(self._map_to_habitat.ground_y_m) + float(self._bird_view_meta["camera_height_m"]),
                float(self._bird_view_meta["camera_center_hz"]),
            ],
            dtype=np.float32,
        )
        q = _yaw_to_quat_wxyz_yup(float(self._map_to_habitat.yaw_rad))
        if q is not None:
            state.rotation = q
        bird_agent.set_state(state, infer_sensor_states=True)

    @staticmethod
    def _merge_obs(
        obs_lite: Dict[str, Any],
        obs_vis: Dict[str, Any],
        *,
        include_gt_semantic_diagnostic: bool = False,
        camera_height_m: float = DEFAULT_CAMERA_SENSOR_HEIGHT_M,
    ) -> Dict[str, Any]:
        out = dict(obs_lite)
        if "occupancy" in out:
            out["occupancy"] = _normalize_occupancy_grid(out["occupancy"])
        if "rgb" in obs_vis:
            out["rgb"] = obs_vis["rgb"]
        if "depth" in obs_vis:
            out["depth"] = obs_vis["depth"]
        # This sensor exists only when the constructor's explicit
        # gt_semantic_diagnostic flag is enabled.  Preserve it for the G4
        # oracle collector; normal/deployment observations never create it.
        if include_gt_semantic_diagnostic and "gt_semantic_diagnostic" in obs_vis:
            out["gt_semantic_diagnostic"] = np.asarray(
                obs_vis["gt_semantic_diagnostic"]
            ).copy()
        if "bird_rgb" in obs_vis:
            out["bird_rgb"] = obs_vis["bird_rgb"]
        if "rgb" in out or "depth" in out:
            decision_time_s = float(out.get("time_s", 0.0))
            provenance = build_visual_frame_provenance(
                capture_time_s=decision_time_s,
                server_arrival_time_s=decision_time_s,
                decision_time_s=decision_time_s,
                frame_id=f"decision:{decision_time_s:.9f}",
            )
            image = out.get("depth", out.get("rgb"))
            image_array = np.asarray(image)
            if image_array.ndim < 2:
                raise ValueError("visual observation must expose image dimensions")
            provenance.update(
                _visual_calibration_from_pose(
                    out.get("pose", (0.0, 0.0, 0.0)),
                    width=int(image_array.shape[1]),
                    height=int(image_array.shape[0]),
                    camera_height_m=float(camera_height_m),
                )
            )
            out["visual_provenance"] = provenance
        return out

    def _attach_lidar_observation(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        if not self._use_habitat_lidar_observation or not self._latest_lidar_observation:
            return obs
        for key, value in self._latest_lidar_observation.items():
            if isinstance(value, np.ndarray):
                obs[key] = np.asarray(value, dtype=np.float32).copy()
            else:
                obs[key] = value
        return obs


class MultiLiteVisualEnv:
    def __init__(
        self,
        num_agents: int = 3,
        map_yaml: str | Path | None = None,
        data_path: str | Path = "data",
        scene_glb: Optional[str | Path] = None,
        scene_dataset_config_file: Optional[str | Path] = None,
        gt_semantic_diagnostic: bool = False,
        privileged_semantic_labels: bool = False,
        width: int = 320,
        height: int = 240,
        map_to_habitat: Optional[MapToHabitat] = None,
        require_sibling_alignment: bool = False,
        auto_map_resolution_m: float = 0.1,
        auto_map_padding_m: float = 1.0,
        auto_map_floor_y_m: Optional[float] = None,
        export_auto_map_dir: Optional[str | Path] = None,
        initial_pose_xy_yaw: Optional[Tuple[float, float, float]] = None,
        gpu_device_id: int = 0,
        seed: Optional[int] = None,
        render_mode: str = "embedded",
        vision_client: Optional[Any] = None,
        scan_source: str = "grid",
        depth_source: str = DEFAULT_DEPTH_SOURCE,
        camera_depth_max_range_m: float = DEFAULT_CAMERA_DEPTH_MAX_RANGE_M,
        lidar_num_beams: int = 360,
        lidar_num_elevation_beams: int = 24,
        lidar_min_elevation_deg: float = -12.0,
        lidar_max_elevation_deg: float = 55.0,
        lidar_fov_rad: float = 2.0 * np.pi,
        lidar_max_range_m: float = DEFAULT_LIDAR_MAX_RANGE_M,
        lidar_sensor_height_m: float = 0.15,
        robot_height_m: float = 0.2,
        provide_lidar_observation: bool = False,
        frontier_fallback_min_cluster_size: Optional[int] = None,
        frontier_segment_length_m: Optional[float] = None,
        frontier_representative_mode: str = "centroid",
        frontier_standoff_distance_m: float = 0.0,
        frontier_min_spacing_m: float = 0.0,
        orient_to_frontier: bool = False,
        nominal_angular_speed_radps: Optional[float] = None,
        min_step_time_s: float = 0.0,
        synchronize_multi_robot_time: bool = False,
        enable_intermediate_rgb: bool = False,
        cluster_radius_m: float = 2.0,
        cluster_min_spacing_m: float = 0.75,
        cluster_expand_step_m: float = 1.0,
        cluster_max_radius_m: float = 8.0,
        nominal_speed_mps: float = 0.5,
        step_time_noise: float = 0.0,
        target_snap_radius_m: float = 0.5,
        max_step_distance_m: Optional[float] = 5.0,
        planner_downsample: int = 2,
        planner_map_source: str = "ground_truth",
        planner_unknown_policy: str = "traversable",
        planner_inflation_radius_m: float = 0.0,
        two_layer_map: bool = False,
        perception_navmesh_agent_radius_m: float = 0.05,
        navigation_navmesh_agent_radius_m: float = 0.30,
        navmesh_agent_height_m: float = 1.5,
        navigation_navmesh_max_climb_m: float = 0.20,
        navigation_navmesh_max_slope_deg: float = 20.0,
        perception_topdown_eps_m: float = 1.5,
        navigation_topdown_eps_m: float = 1.0,
        apply_navigation_height_constraints: bool = True,
        pocket_frontier_features: bool = False,
    ):
        from st_entrygraph_lite.env import EntryGraphLiteEnv

        if int(num_agents) < 1 or int(num_agents) > 10:
            raise ValueError("num_agents must be within [1, 10]")

        self._num_agents = int(num_agents)
        self._robot_ids = [f"robot_{i + 1}" for i in range(self._num_agents)]
        self._rng = np.random.default_rng(seed)
        self._map_yaml = str(map_yaml) if map_yaml is not None else None
        self._map_to_habitat = _resolve_map_to_habitat(
            map_yaml,
            map_to_habitat,
            require_sibling_alignment=bool(require_sibling_alignment),
        )
        self._render_mode = str(render_mode)
        self._gt_semantic_diagnostic = bool(gt_semantic_diagnostic)
        self._privileged_semantic_labels = bool(privileged_semantic_labels)
        self._semantic_asset_bundle = None
        self._latest_gt_semantic_diagnostic: Optional[Dict[str, Any]] = None
        self._vision_client = vision_client
        self._enable_intermediate_rgb = bool(enable_intermediate_rgb)
        self._scan_source = str(scan_source)
        self._depth_source = str(depth_source)
        self._camera_depth_max_range_m = float(camera_depth_max_range_m)
        self._lidar_num_beams = int(lidar_num_beams)
        self._lidar_num_elevation_beams = int(lidar_num_elevation_beams)
        self._lidar_min_elevation_deg = float(lidar_min_elevation_deg)
        self._lidar_max_elevation_deg = float(lidar_max_elevation_deg)
        self._lidar_fov_rad = float(lidar_fov_rad)
        self._lidar_max_range_m = float(lidar_max_range_m)
        self._lidar_sensor_height_m = float(lidar_sensor_height_m)
        self._robot_height_m = float(robot_height_m)
        self._provide_lidar_observation = bool(provide_lidar_observation)
        self._use_habitat_lidar_observation = bool(self._provide_lidar_observation)
        self._frontier_segment_length_m = (
            None
            if frontier_segment_length_m is None
            else float(frontier_segment_length_m)
        )
        self._frontier_fallback_min_cluster_size = (
            None
            if frontier_fallback_min_cluster_size is None
            else int(frontier_fallback_min_cluster_size)
        )
        self._frontier_representative_mode = str(
            frontier_representative_mode
        ).strip().lower()
        self._frontier_standoff_distance_m = float(frontier_standoff_distance_m)
        self._frontier_min_spacing_m = float(frontier_min_spacing_m)
        self._orient_to_frontier = bool(orient_to_frontier)
        self._nominal_angular_speed_radps = (
            None
            if nominal_angular_speed_radps is None
            else float(nominal_angular_speed_radps)
        )
        self._min_step_time_s = float(min_step_time_s)
        self._planner_map_source = str(planner_map_source).strip().lower()
        self._planner_unknown_policy = str(planner_unknown_policy).strip().lower()
        self._planner_inflation_radius_m = float(planner_inflation_radius_m)
        self._two_layer_map = bool(two_layer_map)
        # Legacy rollouts accumulated one independent clock per robot and only
        # exposed their maximum.  In a synchronous multi-robot control loop,
        # every joint action starts at the same decision time and the joint
        # duration is the slowest action.  Keep this opt-in for old result
        # reproducibility; realism profiles enable it explicitly.
        self._synchronize_multi_robot_time = bool(synchronize_multi_robot_time)
        self._cluster_radius_m = float(max(cluster_radius_m, 0.1))
        self._cluster_min_spacing_m = float(max(cluster_min_spacing_m, 0.1))
        self._cluster_expand_step_m = float(max(cluster_expand_step_m, 0.1))
        self._cluster_max_radius_m = float(max(cluster_max_radius_m, self._cluster_radius_m))
        # Default-off decision-time pocket features (input-feature fix): when
        # True, server frontier payloads replace the legacy unknown-neighbor
        # density info_gain (corr ~+0.05 with the true decision-time pocket
        # area, a dead feature) with the BFS-pocket value used by the label
        # side, and additionally expose an uncapped ``pocket_area_m2`` field.
        # When False everything stays byte-identical to the legacy payloads.
        # The LITE_POCKET_FRONTIER_FEATURES env var (1/true/yes/on) enables the
        # flag for launch commands that cannot plumb constructor kwargs.
        self._pocket_frontier_features = bool(pocket_frontier_features) or _pocket_frontier_features_env_enabled()
        self._suggested_reset_poses: List[Tuple[float, float, float]] = []
        self._last_packet: Optional[Dict[str, Any]] = None
        self._latest_lidar_observations: Dict[str, Dict[str, Any]] = {}
        if self._scan_source != "grid":
            raise ValueError(f"unsupported scan_source={self._scan_source!r}")
        if self._depth_source not in {"camera", "lidar_projected"}:
            raise ValueError(f"unsupported depth_source={self._depth_source!r}")

        (
            scene_glb_path,
            perception_map,
            navigation_map,
            init_pose,
            self._map_to_habitat,
            ground_height_grid,
            map_provenance,
        ) = _prepare_gt_map(
            map_yaml=map_yaml,
            data_path=data_path,
            scene_glb=scene_glb,
            map_to_habitat=self._map_to_habitat,
            auto_map_resolution_m=auto_map_resolution_m,
            auto_map_padding_m=auto_map_padding_m,
            auto_map_floor_y_m=auto_map_floor_y_m,
            export_auto_map_dir=export_auto_map_dir,
            seed=seed,
            initial_pose_xy_yaw=initial_pose_xy_yaw,
            require_scene=self._render_mode == "embedded",
            two_layer_map=self._two_layer_map,
            perception_navmesh_agent_radius_m=float(
                perception_navmesh_agent_radius_m
            ),
            navigation_navmesh_agent_radius_m=float(
                navigation_navmesh_agent_radius_m
            ),
            navmesh_agent_height_m=float(navmesh_agent_height_m),
            navigation_navmesh_max_climb_m=float(
                navigation_navmesh_max_climb_m
            ),
            navigation_navmesh_max_slope_deg=float(
                navigation_navmesh_max_slope_deg
            ),
            perception_topdown_eps_m=float(perception_topdown_eps_m),
            navigation_topdown_eps_m=float(navigation_topdown_eps_m),
            apply_navigation_height_constraints=bool(
                apply_navigation_height_constraints
            ),
        )
        self._perception_gt_map = perception_map
        self._navigation_gt_map = navigation_map
        self._gt_map = navigation_map
        self._map_provenance = dict(map_provenance)
        self._ground_height_grid = ground_height_grid
        self._bird_view_size = _compute_bird_view_resolution(navigation_map, width=int(width), height=int(height))
        self._bird_view_meta = _compute_bird_view_meta(
            navigation_map,
            self._map_to_habitat,
            width=int(self._bird_view_size[0]),
            height=int(self._bird_view_size[1]),
            height_scale=1.0,
            ground_height_grid=ground_height_grid,
        )
        self._bird_view_meta["is_global"] = bool(self._render_mode in {"embedded", "ipc"})
        self._bird_agent_id: Optional[int] = None
        first_pose = _resolve_default_reset_pose(
            navigation_map,
            init_pose,
            self._rng,
            clearance_radius_m=(
                self._planner_inflation_radius_m
                if self._planner_map_source == "belief_free"
                else 0.0
            ),
        )
        self._suggested_reset_poses.append(first_pose)
        center_xy = (float(first_pose[0]), float(first_pose[1]))
        for _ in range(1, self._num_agents):
            sampled_pose = self._sample_cluster_pose(center_xy=center_xy, existing_poses=self._suggested_reset_poses)
            self._suggested_reset_poses.append(sampled_pose)

        entry_map_kwargs: Dict[str, Any]
        if self._two_layer_map:
            entry_map_kwargs = {
                "perception_gt_map": perception_map,
                "navigation_gt_map": navigation_map,
                "map_provenance": map_provenance,
            }
        else:
            entry_map_kwargs = {"gt_map": navigation_map}
        self._lite_envs: List[EntryGraphLiteEnv] = [
            EntryGraphLiteEnv(
                **entry_map_kwargs,
                init_pose_xy_yaw=self._suggested_reset_poses[i],
                lidar_num_beams=self._lidar_num_beams,
                lidar_fov_rad=self._lidar_fov_rad,
                lidar_max_range_m=self._lidar_max_range_m,
                frontier_fallback_min_cluster_size=self._frontier_fallback_min_cluster_size,
                frontier_segment_length_m=self._frontier_segment_length_m,
                frontier_representative_mode=self._frontier_representative_mode,
                frontier_standoff_distance_m=self._frontier_standoff_distance_m,
                frontier_min_spacing_m=self._frontier_min_spacing_m,
                orient_to_frontier=self._orient_to_frontier,
                nominal_angular_speed_radps=self._nominal_angular_speed_radps,
                min_step_time_s=self._min_step_time_s,
                nominal_speed_mps=float(nominal_speed_mps),
                step_time_noise=float(step_time_noise),
                scan_source="grid",
                scan_provider=None,
                seed=seed,
                target_snap_radius_m=float(target_snap_radius_m),
                max_step_distance_m=max_step_distance_m,
                planner_downsample=int(planner_downsample),
                planner_map_source=self._planner_map_source,
                planner_unknown_policy=self._planner_unknown_policy,
                planner_inflation_radius_m=self._planner_inflation_radius_m,
                ground_height_grid=ground_height_grid,
            )
            for i in range(self._num_agents)
        ]
        self._global_min_frontier_cluster_size = int(self._lite_envs[0]._min_frontier_cluster_size)
        self._global_fallback_min_frontier_cluster_size = int(
            self._lite_envs[0]._frontier_fallback_min_cluster_size
        )
        self._global_frontier_segment_size_cells = self._lite_envs[
            0
        ]._frontier_segment_size_cells
        self._global_frontier_representative_mode = self._lite_envs[
            0
        ]._frontier_representative_mode
        self._global_frontier_standoff_distance_m = self._lite_envs[
            0
        ]._frontier_standoff_distance_m
        self._global_frontier_min_spacing_m = self._lite_envs[
            0
        ]._frontier_min_spacing_m

        if self._render_mode == "embedded":
            if scene_glb_path is None:
                raise ValueError("scene_glb_path is required for embedded rendering")
            resolved_scene_dataset_config = scene_dataset_config_file
            if self._gt_semantic_diagnostic or self._privileged_semantic_labels:
                from .habitat_semantics import resolve_semantic_asset_bundle

                self._semantic_asset_bundle = resolve_semantic_asset_bundle(
                    scene_glb_path,
                    scene_dataset_config=scene_dataset_config_file,
                )
                resolved_scene_dataset_config = (
                    self._semantic_asset_bundle.scene_dataset_config
                )
            self._bird_agent_id = self._num_agents
            self._sim, self._agents = _build_habitat_sim(
                scene_glb_path=scene_glb_path,
                width=width,
                height=height,
                gpu_device_id=gpu_device_id,
                num_agents=self._num_agents + 1,
                enable_physics=self._use_habitat_lidar_observation or self._depth_source == "lidar_projected",
                scene_dataset_config_file=resolved_scene_dataset_config,
                sensor_specs_builder=lambda habitat_sim, hsim, width, height, agent_id=None: (
                    _make_lite_bird_sensor_specs(
                        habitat_sim,
                        hsim,
                        width=int(self._bird_view_size[0]),
                        height=int(self._bird_view_size[1]),
                    )
                    if int(agent_id or 0) == int(self._bird_agent_id)
                    else _make_lite_primary_sensor_specs(
                        habitat_sim,
                        hsim,
                        width=width,
                        height=height,
                        agent_id=agent_id,
                        camera_depth_max_range_m=self._camera_depth_max_range_m,
                        include_gt_semantic_diagnostic=self._gt_semantic_diagnostic,
                    )
                ),
            )
            self._sync_bird_agent_state()
        elif self._render_mode in {"none", "ipc"}:
            self._sim = None
            self._agents = []
            if self._render_mode == "ipc" and self._vision_client is None:
                raise ValueError("vision_client is required when render_mode='ipc'")
            if self._use_habitat_lidar_observation and self._vision_client is None:
                raise ValueError("vision_client is required when Habitat lidar observations are enabled without embedded sim")
        else:
            raise ValueError(f"unsupported render_mode={self._render_mode!r}")

    def build_privileged_semantic_grid(
        self,
        *,
        habitat_category_to_ontology: Mapping[str, int],
        ontology_names: Sequence[str],
        ontology_artifact_sha256: str,
    ) -> Dict[str, Any]:
        """Build a static GT-semantic grid for teacher labels only.

        The method is fail-closed and is unavailable unless the environment
        was explicitly created with ``privileged_semantic_labels=True``.  It
        never adds semantic observations to a robot observation packet.
        """

        if not self._privileged_semantic_labels:
            raise RuntimeError(
                "privileged semantic labels were not explicitly enabled"
            )
        if self._render_mode == "ipc":
            return self._vision_client.build_privileged_semantic_grid(
                habitat_category_to_ontology=habitat_category_to_ontology,
                ontology_names=ontology_names,
                ontology_artifact_sha256=ontology_artifact_sha256,
            )
        if self._render_mode != "embedded" or self._sim is None:
            raise RuntimeError(
                "privileged semantic labels require embedded or IPC Habitat"
            )
        if self._semantic_asset_bundle is None:
            raise RuntimeError("privileged semantic asset bundle is missing")
        build_components = getattr(self._sim, "build_semantic_CC_objects", None)
        if not callable(build_components):
            raise RuntimeError(
                "Habitat runtime lacks connected-component semantic OBB support"
            )
        semantic_components = build_components()
        if not semantic_components:
            raise RuntimeError("privileged semantic component table is empty")
        from .privileged_semantic_grid import (
            extract_privileged_semantic_object_footprints,
            rasterize_privileged_semantic_grid,
        )

        object_table = extract_privileged_semantic_object_footprints(
            semantic_components,
            semantic_asset_bundle=self._semantic_asset_bundle,
            map_to_habitat=self._map_to_habitat,
            map_shape=self.map_shape,
            map_origin_xy=self.map_origin_xy,
            map_resolution_m=self.map_resolution,
        )
        return rasterize_privileged_semantic_grid(
            object_table,
            habitat_category_to_ontology=habitat_category_to_ontology,
            ontology_names=ontology_names,
            ontology_artifact_sha256=ontology_artifact_sha256,
            map_shape=self.map_shape,
            map_origin_xy=self.map_origin_xy,
            map_resolution_m=self.map_resolution,
            ground_height_grid=self._ground_height_grid,
        )

    @property
    def num_agents(self) -> int:
        return int(self._num_agents)

    @property
    def robot_ids(self) -> List[str]:
        return list(self._robot_ids)

    @property
    def suggested_reset_poses(self) -> Dict[str, Tuple[float, float, float]]:
        return {robot_id: self._suggested_reset_poses[i] for i, robot_id in enumerate(self._robot_ids)}

    @property
    def last_packet(self) -> Optional[Dict[str, Any]]:
        return self._last_packet

    @property
    def map_resolution(self) -> float:
        return float(self._gt_map.meta.resolution)

    @property
    def planner_map_source(self) -> str:
        return str(self._planner_map_source)

    @property
    def planner_unknown_policy(self) -> str:
        return str(self._planner_unknown_policy)

    @property
    def planner_inflation_radius_m(self) -> float:
        return float(self._planner_inflation_radius_m)

    @property
    def planner_contract(self) -> Dict[str, Any]:
        if not self._lite_envs:
            return {
                "map_source": self.planner_map_source,
                "unknown_policy": self.planner_unknown_policy,
                "inflation_radius_m": self.planner_inflation_radius_m,
            }
        return dict(self._lite_envs[0].planner_contract)

    @property
    def map_origin_xy(self) -> Tuple[float, float]:
        return (float(self._gt_map.meta.origin_xy[0]), float(self._gt_map.meta.origin_xy[1]))

    @property
    def map_shape(self) -> Tuple[int, int]:
        return (int(self._gt_map.height), int(self._gt_map.width))

    @property
    def ground_truth_grid(self) -> np.ndarray:
        return np.asarray(self._gt_map.grid, dtype=np.int16).copy()

    @property
    def map_bounds_xy(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        ox, oy = self.map_origin_xy
        max_x = ox + self._gt_map.width * self.map_resolution
        max_y = oy + self._gt_map.height * self.map_resolution
        return (ox, max_x), (oy, max_y)

    def snapshot_state(self) -> Dict[str, Any]:
        """Capture all mutable multi-robot rollout state.

        Renderer handles and the ground-truth map are deliberately excluded as
        immutable inputs.  Embedded Habitat body and sensor states are not
        reconstructible from Lite poses, so they are captured explicitly.
        """
        return {
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
            "suggested_reset_poses": copy.deepcopy(self._suggested_reset_poses),
            "last_packet": copy.deepcopy(self._last_packet),
            "latest_lidar_observations": copy.deepcopy(self._latest_lidar_observations),
            "lite_env_states": [env.snapshot_state() for env in self._lite_envs],
            "habitat_agent_states": _snapshot_habitat_agent_states(self._agents),
        }

    def restore_state(self, snapshot: Mapping[str, Any]) -> None:
        """Restore a multi-robot snapshot without leaving renderer state stale."""
        lite_states = list(snapshot["lite_env_states"])
        if len(lite_states) != len(self._lite_envs):
            raise ValueError(
                "visual-env snapshot robot count mismatch: "
                f"{len(lite_states)} != {len(self._lite_envs)}"
            )
        self._rng.bit_generator.state = copy.deepcopy(snapshot["rng_state"])
        self._suggested_reset_poses = copy.deepcopy(snapshot["suggested_reset_poses"])
        self._last_packet = copy.deepcopy(snapshot["last_packet"])
        self._latest_lidar_observations = copy.deepcopy(
            snapshot["latest_lidar_observations"]
        )
        for env, env_state in zip(self._lite_envs, lite_states):
            env.restore_state(env_state)
        habitat_states = snapshot.get("habitat_agent_states")
        if self._agents:
            if habitat_states is None:
                raise ValueError(
                    "embedded visual-env snapshot is missing Habitat agent states"
                )
            _restore_habitat_agent_states(self._agents, list(habitat_states))
        elif habitat_states not in (None, []):
            # Embedded-mode snapshots carry Habitat agent states, but a
            # renderer-free env has no renderer to desynchronize: branch envs
            # restore only the Lite planning state (poses/occupancy live in
            # the lite envs restored above), matching fork() semantics.
            pass

    def execution_horizon_provenance(
        self,
        repeat_count: int,
        *,
        declared_execution_horizon_m: Optional[float] = None,
        scan_spacing_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Return the authoritative branch horizon from the environment cap."""
        budgets = [env._max_step_distance_m for env in self._lite_envs]
        if not budgets or any(value is None for value in budgets):
            raise ValueError(
                "execution horizon is undefined without a finite per-repeat motion cap"
            )
        first_budget = float(budgets[0])
        if not all(
            math.isclose(
                float(value), first_budget, rel_tol=1.0e-9, abs_tol=1.0e-9
            )
            for value in budgets[1:]
        ):
            raise ValueError("robots have inconsistent per-repeat motion budgets")
        if declared_execution_horizon_m is None:
            declared_execution_horizon_m = first_budget * int(repeat_count)
        return build_execution_horizon_provenance(
            per_repeat_motion_budget_m=first_budget,
            repeat_count=repeat_count,
            declared_execution_horizon_m=declared_execution_horizon_m,
            scan_spacing_m=scan_spacing_m,
        )

    def fork(self) -> "MultiLiteVisualEnv":
        """Create a renderer-free branch with independent mutable state.

        Counterfactual planning never needs RGB rendering.  Static map and
        geometry inputs are shared, while every lite robot state and RNG is
        copied.  Closing or stepping the branch therefore cannot affect the
        live visual environment.
        """
        branch = copy.copy(self)
        branch._rng = np.random.default_rng()
        branch._suggested_reset_poses = copy.deepcopy(self._suggested_reset_poses)
        branch._last_packet = copy.deepcopy(self._last_packet)
        branch._latest_lidar_observations = copy.deepcopy(
            self._latest_lidar_observations
        )
        branch._lite_envs = [env.fork() for env in self._lite_envs]
        branch._render_mode = "none"
        branch._sim = None
        branch._agents = []
        branch._vision_client = None
        branch._bird_agent_id = None
        branch._provide_lidar_observation = False
        branch._use_habitat_lidar_observation = False
        return branch

    def close(self) -> None:
        if self._sim is not None:
            self._sim.close()
        close_client = getattr(self._vision_client, "close", None)
        if callable(close_client):
            close_client()

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        return self._gt_map.world_to_grid(float(x), float(y))

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        return self._gt_map.grid_to_world(int(gx), int(gy))

    def observation_events_for_step(self, step: int) -> List[Dict[str, Any]]:
        """Return scan events annotated for evaluator-only macro-step use.

        The payload is intentionally kept out of ``_build_packet`` so neither
        actor observations nor scorer graph inputs can consume ground-truth ray
        provenance.  Callers receive detached copies in row/column cell order.
        """

        macro_step = int(step)
        if isinstance(step, bool) or macro_step != step or macro_step < 0:
            raise ValueError("observation event step must be nonnegative integer")
        events: List[Dict[str, Any]] = []
        for robot_id, env in zip(self._robot_ids, self._lite_envs):
            for raw_event in env.observation_scan_events:
                event = dict(raw_event)
                event["robot_id"] = str(robot_id)
                event["step"] = macro_step
                events.append(event)
        events.sort(
            key=lambda event: (
                float(event["capture_time_s"]),
                str(event["robot_id"]),
            )
        )
        return events

    @property
    def observation_event_recording_enabled(self) -> bool:
        return bool(
            self._lite_envs
            and all(
                getattr(env, "_record_observation_events", False)
                for env in self._lite_envs
            )
        )

    def set_observation_event_recording(self, enabled: bool) -> None:
        """Opt in to evaluator-only retention for every Lite robot."""

        for env in self._lite_envs:
            env.set_observation_event_recording(bool(enabled))

    def _begin_observation_step_all(self) -> None:
        for env in self._lite_envs:
            begin_step = getattr(env, "begin_observation_step", None)
            if callable(begin_step):
                begin_step()

    def reset_all(
        self,
        poses_xy_yaw: Optional[Mapping[str, Tuple[float, float, float]] | Sequence[Tuple[float, float, float]]] = None,
    ) -> Dict[str, Any]:
        pose_list = self._resolve_pose_list(poses_xy_yaw)
        obs_lite_all: List[Dict[str, Any]] = []
        for i, env in enumerate(self._lite_envs):
            obs_lite = env.reset(pose_xy_yaw=pose_list[i])
            obs_lite_all.append(obs_lite)
            self._sync_agent_pose(i, obs_lite["pose"])
        obs_vis_all = self._render_all(obs_lite_all)
        self._maybe_refresh_lidar_observations(obs_lite_all)
        packet = self._build_packet(obs_lite_all, obs_vis_all, active_robot=None)
        self._last_packet = packet
        return packet

    def _align_parallel_step_start_times(self) -> None:
        if not self._synchronize_multi_robot_time or not self._lite_envs:
            return
        joint_start_time_s = max(float(env.time_s) for env in self._lite_envs)
        for env in self._lite_envs:
            env._time_s = joint_start_time_s

    def step_all(
        self,
        actions_by_robot: Mapping[str, int] | Sequence[int],
    ) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, bool], Dict[str, Dict[str, Any]]]:
        action_map = self._resolve_action_map(actions_by_robot)
        self._align_parallel_step_start_times()
        self._begin_observation_step_all()
        obs_lite_all: List[Dict[str, Any]] = []
        rewards: Dict[str, float] = {}
        dones: Dict[str, bool] = {}
        infos: Dict[str, Dict[str, Any]] = {}

        for i, robot_id in enumerate(self._robot_ids):
            obs_lite, reward, done, info = self._lite_envs[i].step_to_frontier(int(action_map[robot_id]))
            obs_lite_all.append(obs_lite)
            rewards[robot_id] = float(reward)
            dones[robot_id] = bool(done)
            infos[robot_id] = info
            self._sync_agent_pose(i, obs_lite["pose"])

        # Render RGB-D at intermediate waypoints along A* paths (if enabled)
        intermediate_vis = self._render_intermediate_observations(infos) if self._enable_intermediate_rgb else {}

        obs_vis_all = self._render_all(obs_lite_all)
        self._maybe_refresh_lidar_observations(obs_lite_all)
        packet = self._build_packet(obs_lite_all, obs_vis_all, active_robot=None)
        if intermediate_vis:
            packet["intermediate_observations"] = intermediate_vis
        self._last_packet = packet
        return packet, rewards, dones, infos

    @property
    def base_step_distance_m(self) -> Optional[float]:
        if not self._lite_envs:
            return None
        return self._lite_envs[0]._max_step_distance_m

    def step_positions(
        self,
        targets_by_robot: Mapping[str, Optional[Tuple[float, ...]]] | Sequence[Optional[Tuple[float, ...]]],
        *,
        step_budgets_by_robot: Optional[Mapping[str, Optional[float]]] = None,
        planning_belief_grid: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, bool], Dict[str, Dict[str, Any]]]:
        target_map = self._resolve_target_map(targets_by_robot)
        self._align_parallel_step_start_times()
        self._begin_observation_step_all()
        obs_lite_all: List[Dict[str, Any]] = []
        rewards: Dict[str, float] = {}
        dones: Dict[str, bool] = {}
        infos: Dict[str, Dict[str, Any]] = {}

        for i, robot_id in enumerate(self._robot_ids):
            target_pose = target_map[robot_id]
            step_budget_m = None if step_budgets_by_robot is None else step_budgets_by_robot.get(robot_id)
            if target_pose is None:
                obs_lite = self._lite_envs[i]._make_obs()  # type: ignore[attr-defined]
                reward = 0.0
                done = False
                info = {"reason": "no_target"}
            else:
                obs_lite, reward, done, info = self._lite_envs[i].step_to_position(
                    target_pose,
                    step_budget_m=step_budget_m,
                    planning_belief_grid=planning_belief_grid,
                )
                self._sync_agent_pose(i, obs_lite["pose"])
            obs_lite_all.append(obs_lite)
            rewards[robot_id] = float(reward)
            dones[robot_id] = bool(done)
            infos[robot_id] = info

        # Render RGB-D at intermediate waypoints along A* paths (if enabled)
        intermediate_vis = self._render_intermediate_observations(infos) if self._enable_intermediate_rgb else {}

        obs_vis_all = self._render_all(obs_lite_all)
        self._maybe_refresh_lidar_observations(obs_lite_all)
        packet = self._build_packet(obs_lite_all, obs_vis_all, active_robot=None)
        if intermediate_vis:
            packet["intermediate_observations"] = intermediate_vis
        self._last_packet = packet
        return packet, rewards, dones, infos

    def teleport_positions(
        self,
        targets_by_robot: Mapping[str, Optional[Tuple[float, ...]]] | Sequence[Optional[Tuple[float, ...]]],
    ) -> Dict[str, Any]:
        target_map = self._resolve_target_map(targets_by_robot)
        self._begin_observation_step_all()
        obs_lite_all: List[Dict[str, Any]] = []
        self._last_teleport_step_infos: Dict[str, Dict[str, Any]] = {}

        for i, robot_id in enumerate(self._robot_ids):
            target_pose = target_map[robot_id]
            if target_pose is None:
                obs_lite = self._lite_envs[i]._make_obs()  # type: ignore[attr-defined]
            else:
                obs_lite, _reward, _done, info = self._lite_envs[i].step_to_position(target_pose)
                self._last_teleport_step_infos[robot_id] = info
                self._sync_agent_pose(i, obs_lite["pose"])
            obs_lite_all.append(obs_lite)

        # ``fixed_astar_distance`` collection enters through this method.
        # Preserve the same path-intermediate RGB-D contract as step_all and
        # step_agent; otherwise enabling intermediate capture silently has no
        # effect precisely for the rollout mode required by Travel labels.
        intermediate_vis = (
            self._render_intermediate_observations(
                self._last_teleport_step_infos
            )
            if self._enable_intermediate_rgb
            else {}
        )
        obs_vis_all = self._render_all(obs_lite_all)
        self._maybe_refresh_lidar_observations(obs_lite_all)
        packet = self._build_packet(obs_lite_all, obs_vis_all, active_robot=None)
        if intermediate_vis:
            packet["intermediate_observations"] = intermediate_vis
        self._last_packet = packet
        return packet

    def step_agent(
        self,
        robot_id: str,
        frontier_index: int,
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        robot_idx = self._robot_index(robot_id)
        self._begin_observation_step_all()
        obs_lite_all: List[Dict[str, Any]] = []
        rewards: Dict[str, float] = {rid: 0.0 for rid in self._robot_ids}
        dones: Dict[str, bool] = {rid: False for rid in self._robot_ids}
        infos: Dict[str, Dict[str, Any]] = {rid: {} for rid in self._robot_ids}

        for i, rid in enumerate(self._robot_ids):
            if i == robot_idx:
                obs_lite, reward, done, info = self._lite_envs[i].step_to_frontier(int(frontier_index))
                rewards[rid] = float(reward)
                dones[rid] = bool(done)
                infos[rid] = info
                self._sync_agent_pose(i, obs_lite["pose"])
            else:
                obs_lite = self._lite_envs[i]._make_obs()  # type: ignore[attr-defined]
            obs_lite_all.append(obs_lite)

        # Render RGB-D at intermediate waypoints along A* paths (if enabled)
        intermediate_vis = self._render_intermediate_observations(infos) if self._enable_intermediate_rgb else {}

        obs_vis_all = self._render_all(obs_lite_all)
        self._maybe_refresh_lidar_observations(obs_lite_all)
        packet = self._build_packet(obs_lite_all, obs_vis_all, active_robot=robot_id)
        if intermediate_vis:
            packet["intermediate_observations"] = intermediate_vis
        self._last_packet = packet

        info = dict(infos[robot_id])
        info["robot_id"] = robot_id
        info["rewards_by_robot"] = rewards
        info["dones_by_robot"] = dones
        info["infos_by_robot"] = infos
        return packet, rewards[robot_id], dones[robot_id], info

    def step_agent_position(
        self,
        robot_id: str,
        target_xy: Optional[Tuple[float, ...]],
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        robot_idx = self._robot_index(robot_id)
        self._begin_observation_step_all()
        obs_lite_all: List[Dict[str, Any]] = []
        rewards: Dict[str, float] = {rid: 0.0 for rid in self._robot_ids}
        dones: Dict[str, bool] = {rid: False for rid in self._robot_ids}
        infos: Dict[str, Dict[str, Any]] = {rid: {} for rid in self._robot_ids}

        for i, rid in enumerate(self._robot_ids):
            if i == robot_idx:
                if target_xy is None:
                    obs_lite = self._lite_envs[i]._make_obs()  # type: ignore[attr-defined]
                    reward = 0.0
                    done = False
                    info = {"reason": "no_target", "robot_id": robot_id}
                else:
                    obs_lite, reward, done, info = self._lite_envs[i].step_to_position(target_xy)
                    self._sync_agent_pose(i, obs_lite["pose"])
                rewards[rid] = float(reward)
                dones[rid] = bool(done)
                infos[rid] = info
            else:
                obs_lite = self._lite_envs[i]._make_obs()  # type: ignore[attr-defined]
            obs_lite_all.append(obs_lite)

        # Render RGB-D at intermediate waypoints along A* paths (if enabled)
        intermediate_vis = self._render_intermediate_observations(infos) if self._enable_intermediate_rgb else {}

        obs_vis_all = self._render_all(obs_lite_all)
        self._maybe_refresh_lidar_observations(obs_lite_all)
        packet = self._build_packet(obs_lite_all, obs_vis_all, active_robot=robot_id)
        if intermediate_vis:
            packet["intermediate_observations"] = intermediate_vis
        self._last_packet = packet

        info = dict(infos[robot_id])
        info["robot_id"] = robot_id
        info["rewards_by_robot"] = rewards
        info["dones_by_robot"] = dones
        info["infos_by_robot"] = infos
        return packet, rewards[robot_id], dones[robot_id], info

    def step_frontiers(
        self, frontier_indices: Sequence[int]
    ) -> Tuple[Dict[str, Any], List[float], List[bool], List[Dict[str, Any]]]:
        packet, rewards_map, dones_map, infos_map = self.step_all(frontier_indices)
        rewards = [rewards_map[robot_id] for robot_id in self._robot_ids]
        dones = [dones_map[robot_id] for robot_id in self._robot_ids]
        infos = [infos_map[robot_id] for robot_id in self._robot_ids]
        return packet, rewards, dones, infos

    def _step_stay(self) -> Dict[int, Dict[str, Any]]:
        if self._sim is None:
            return {}
        actions = {i: "stay" for i in range(self._num_agents)}
        if self._bird_agent_id is not None:
            actions[int(self._bird_agent_id)] = "stay"
        obs_vis = self._sim.step(actions)
        if isinstance(obs_vis, dict):
            if obs_vis and isinstance(next(iter(obs_vis.values())), dict):
                return {int(k): v for k, v in obs_vis.items()}
            if "rgb" in obs_vis or "depth" in obs_vis:
                return {0: obs_vis}
        return {}

    def _render_all(self, obs_lite_all: Sequence[Dict[str, Any]]) -> Dict[Any, Dict[str, Any]]:
        if self._render_mode == "none":
            return {}
        if self._render_mode == "ipc":
            poses_by_robot = {
                robot_id: tuple(float(v) for v in obs_lite_all[i]["pose"])
                for i, robot_id in enumerate(self._robot_ids)
            }
            observations = self._vision_client.render(poses_by_robot)
            return self._attach_ipc_gt_semantic_diagnostic(
                observations, poses_by_robot
            )
        obs_vis = self._step_stay()
        if self._depth_source != "lidar_projected":
            for i, robot_id in enumerate(self._robot_ids):
                agent_obs = _extract_agent_sensor_observation(obs_vis, i, robot_id=robot_id)
                if not isinstance(agent_obs, dict):
                    continue
                depth = agent_obs.get("depth")
                if isinstance(depth, np.ndarray):
                    agent_obs["depth"] = limit_depth_image_range(
                        depth,
                        max_depth_m=self._camera_depth_max_range_m,
                        invalid_value=float("nan"),
                    )
            return obs_vis

        for i, robot_id in enumerate(self._robot_ids):
            agent_obs = _extract_agent_sensor_observation(obs_vis, i, robot_id=robot_id)
            if not isinstance(agent_obs, dict):
                continue
            agent_obs["depth"] = _project_habitat_lidar_depth_for_agent(
                sim=self._sim,
                agent=self._agents[i],
                lidar_max_range_m=self._lidar_max_range_m,
            )
        return obs_vis

    def _attach_ipc_gt_semantic_diagnostic(
        self,
        observations: Dict[Any, Dict[str, Any]],
        poses_by_robot: Mapping[str, Tuple[float, float, float]],
    ) -> Dict[Any, Dict[str, Any]]:
        """Attach the isolated GT channel only for an explicit G4 IPC env."""

        if not self._gt_semantic_diagnostic:
            return observations
        diagnostic = self._vision_client.render_gt_semantic_diagnostic(
            poses_by_robot
        )
        if (
            diagnostic.get("availability") is not True
            or str(diagnostic.get("provenance", ""))
            != "habitat_gt_diagnostic"
            or not isinstance(diagnostic.get("observations"), Mapping)
            or not isinstance(diagnostic.get("instance_to_category"), Mapping)
        ):
            raise RuntimeError(
                "Habitat vision sidecar returned an incomplete G4 diagnostic contract"
            )
        semantic_observations = diagnostic["observations"]
        for robot_id in poses_by_robot:
            frame = semantic_observations.get(robot_id)
            agent_observation = observations.get(robot_id)
            if frame is None or not isinstance(agent_observation, dict):
                raise RuntimeError(
                    f"G4 diagnostic is missing aligned robot frame {robot_id!r}"
                )
            agent_observation["gt_semantic_diagnostic"] = np.asarray(frame).copy()
        self._latest_gt_semantic_diagnostic = {
            key: copy.deepcopy(value)
            for key, value in diagnostic.items()
            if key != "observations"
        }
        return observations

    def _render_intermediate_observations(
        self, infos: Mapping[str, Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Render causal RGB-D history from waypoints on the executed paths."""
        if self._render_mode == "none":
            return {}

        poses_by_robot: Dict[str, List[Tuple[float, float, float]]] = {}
        provenance_by_robot: Dict[str, List[Dict[str, Any]]] = {}
        for robot_id in self._robot_ids:
            robot_info = infos.get(robot_id, {})
            poses = list(robot_info.get("intermediate_poses", []))
            if not poses:
                continue
            capture_times = list(
                robot_info.get("intermediate_capture_times_s", [])
            )
            if len(capture_times) != len(poses):
                raise ValueError(
                    f"{robot_id} intermediate pose/time provenance mismatch: "
                    f"{len(poses)} != {len(capture_times)}"
                )
            # ``EntryGraphLiteEnv._apply_plan`` deliberately scans path[0]
            # so the occupancy update keeps its legacy behavior.  That first
            # scan is the action-start pose at exactly execution_start_time_s,
            # however, and the decision frame immediately before the action
            # already contains the same camera evidence.  Do not encode that
            # duplicate as a new visual-history frame.  This filter is kept at
            # the rendering boundary so it cannot change Lite scans, coverage,
            # teacher labels, or executed trajectories.
            execution_start_time = robot_info.get("execution_start_time_s")
            if execution_start_time is not None:
                start_time_s = float(execution_start_time)
                capture_epsilon_s = 1.0e-9
                kept = [
                    (pose, float(capture_time))
                    for pose, capture_time in zip(poses, capture_times)
                    if float(capture_time)
                    > start_time_s + capture_epsilon_s
                ]
                poses = [pose for pose, _ in kept]
                capture_times = [capture_time for _, capture_time in kept]
                if not poses:
                    continue
            decision_time_s = float(robot_info["execution_end_time_s"])
            poses_by_robot[robot_id] = poses
            provenance_by_robot[robot_id] = [
                build_visual_frame_provenance(
                    capture_time_s=float(capture_time_s),
                    # Rendering completes synchronously before this decision
                    # packet is exposed.  Logical arrival is conservatively
                    # recorded at that decision boundary.
                    server_arrival_time_s=decision_time_s,
                    decision_time_s=decision_time_s,
                    frame_id=f"{robot_id}:{frame_index}",
                )
                for frame_index, capture_time_s in enumerate(capture_times)
            ]

        if not poses_by_robot:
            return {}

        result: Dict[str, List[Dict[str, Any]]] = {}

        if self._render_mode == "ipc" and self._vision_client is not None:
            for robot_id, poses in poses_by_robot.items():
                obs_list: List[Dict[str, Any]] = []
                for frame_index, pose in enumerate(poses):
                    try:
                        vis = self._vision_client.render({robot_id: pose})
                        vis = self._attach_ipc_gt_semantic_diagnostic(
                            vis, {robot_id: pose}
                        )
                        agent_obs = vis.get(robot_id, {})
                        if not isinstance(agent_obs, Mapping):
                            raise TypeError("IPC observation is not a mapping")
                        if not isinstance(agent_obs.get("rgb"), np.ndarray):
                            raise ValueError("IPC observation lacks an RGB frame")
                        if not isinstance(agent_obs.get("depth"), np.ndarray):
                            raise ValueError("IPC observation lacks a depth frame")
                        frame = _copy_sensor_observation(
                            agent_obs,
                            include_gt_semantic_diagnostic=bool(
                                getattr(self, "_gt_semantic_diagnostic", False)
                            ),
                        )
                        frame["pose"] = pose
                        provenance = provenance_by_robot[robot_id][frame_index]
                        image_array = np.asarray(frame["depth"])
                        provenance.update(
                            _visual_calibration_from_pose(
                                pose,
                                width=int(image_array.shape[1]),
                                height=int(image_array.shape[0]),
                                camera_height_m=(
                                    DEFAULT_CAMERA_SENSOR_HEIGHT_M
                                    + self._get_ground_height_offset(pose)
                                ),
                            )
                        )
                        frame["visual_provenance"] = provenance
                        obs_list.append(frame)
                    except Exception as exc:
                        raise RuntimeError(
                            "failed to render required IPC intermediate RGB-D "
                            f"frame for {robot_id} at index {frame_index}"
                        ) from exc
                if obs_list:
                    result[robot_id] = obs_list
        else:
            habitat_states = _snapshot_habitat_agent_states(self._agents)
            try:
                for i, robot_id in enumerate(self._robot_ids):
                    poses = poses_by_robot.get(robot_id)
                    if not poses:
                        continue
                    obs_list = []
                    for frame_index, pose in enumerate(poses):
                        self._sync_agent_pose(i, pose)
                        try:
                            sensor_obs = self._sim.step(
                                {
                                    idx: "stay"
                                    for idx in range(self._num_agents + 1)
                                }
                            )
                            agent_obs = _extract_agent_sensor_observation(
                                sensor_obs, i, robot_id=robot_id
                            )
                            if not isinstance(agent_obs, Mapping):
                                raise TypeError(
                                    "embedded observation is not a mapping"
                                )
                            if not isinstance(agent_obs.get("rgb"), np.ndarray):
                                raise ValueError(
                                    "embedded observation lacks an RGB frame"
                                )
                            if not isinstance(agent_obs.get("depth"), np.ndarray):
                                raise ValueError(
                                    "embedded observation lacks a depth frame"
                                )
                            frame = _copy_sensor_observation(
                                agent_obs,
                                include_gt_semantic_diagnostic=bool(
                                    getattr(
                                        self,
                                        "_gt_semantic_diagnostic",
                                        False,
                                    )
                                ),
                            )
                            frame["pose"] = pose
                            provenance = provenance_by_robot[robot_id][frame_index]
                            image_array = np.asarray(frame["depth"])
                            provenance.update(
                                _visual_calibration_from_pose(
                                    pose,
                                    width=int(image_array.shape[1]),
                                    height=int(image_array.shape[0]),
                                    camera_height_m=(
                                        DEFAULT_CAMERA_SENSOR_HEIGHT_M
                                        + self._get_ground_height_offset(pose)
                                    ),
                                )
                            )
                            frame["visual_provenance"] = provenance
                            obs_list.append(frame)
                        except Exception as exc:
                            raise RuntimeError(
                                "failed to render required embedded intermediate "
                                f"RGB-D frame for {robot_id} at index {frame_index}"
                            ) from exc
                    if obs_list:
                        result[robot_id] = obs_list
            finally:
                _restore_habitat_agent_states(self._agents, habitat_states)

        return result

    def _make_habitat_lidar_spec(self):
        from .habitat_lidar import HabitatLidarSpec

        return HabitatLidarSpec(
            num_azimuth_beams=self._lidar_num_beams,
            num_elevation_beams=self._lidar_num_elevation_beams,
            min_azimuth_rad=-0.5 * self._lidar_fov_rad,
            max_azimuth_rad=0.5 * self._lidar_fov_rad,
            min_elevation_deg=self._lidar_min_elevation_deg,
            max_elevation_deg=self._lidar_max_elevation_deg,
            max_range_m=self._lidar_max_range_m,
            sensor_height_m=self._lidar_sensor_height_m,
        )

    def _collect_raw_habitat_lidar_scan(
        self,
        robot_id: str,
        pose_xy_yaw: Tuple[float, float, float],
    ) -> Dict[str, np.ndarray]:
        if self._sim is not None:
            from .habitat_lidar import simulate_lidar_scan

            scan = simulate_lidar_scan(
                self._sim,
                pose_xy_yaw=pose_xy_yaw,
                map_to_habitat=self._map_to_habitat,
                spec=self._make_habitat_lidar_spec(),
            )
            return _coerce_raw_lidar_scan_payload(
                {
                    "hit_mask": scan.hit_mask,
                    "ranges_m": scan.ranges_m,
                    "endpoints_xyz_map": scan.endpoints_xyz_map,
                    "points_xyz_map": scan.points_xyz_map,
                }
            )

        if self._vision_client is not None:
            scans = self._vision_client.scan_lidar({robot_id: pose_xy_yaw}, spec=self._make_habitat_lidar_spec())
            scan = scans.get(robot_id)
            if not isinstance(scan, Mapping):
                raise RuntimeError(f"missing lidar scan for {robot_id}")
            return _coerce_raw_lidar_scan_payload(scan)

        raise RuntimeError("habitat lidar scan requires embedded sim or vision client")

    def _collect_raw_habitat_lidar_scans(
        self,
        poses_by_robot: Mapping[str, Tuple[float, float, float]],
    ) -> Dict[str, Dict[str, np.ndarray]]:
        if not poses_by_robot:
            return {}
        if self._vision_client is not None and self._sim is None:
            scans = self._vision_client.scan_lidar(poses_by_robot, spec=self._make_habitat_lidar_spec())
            raw_scans: Dict[str, Dict[str, np.ndarray]] = {}
            for robot_id in poses_by_robot:
                scan = scans.get(robot_id)
                if not isinstance(scan, Mapping):
                    raise RuntimeError(f"missing lidar scan for {robot_id}")
                raw_scans[robot_id] = _coerce_raw_lidar_scan_payload(scan)
            return raw_scans
        return {
            robot_id: self._collect_raw_habitat_lidar_scan(robot_id, pose_xy_yaw)
            for robot_id, pose_xy_yaw in poses_by_robot.items()
        }

    def _store_lidar_observation(
        self,
        robot_id: str,
        raw_scan: Mapping[str, Any],
        pose_xy_yaw: Tuple[float, float, float],
    ) -> None:
        self._latest_lidar_observations[robot_id] = _build_lidar_observation_payload(
            raw_scan,
            pose_xy_yaw,
            sensor_height_m=self._lidar_sensor_height_m,
        )

    def _maybe_refresh_lidar_observations(self, obs_lite_all: Sequence[Mapping[str, Any]]) -> None:
        if not self._provide_lidar_observation:
            return
        poses_by_robot = {
            robot_id: tuple(float(v) for v in np.asarray(obs_lite_all[i]["pose"], dtype=np.float32).reshape(-1)[:3])
            for i, robot_id in enumerate(self._robot_ids)
        }
        raw_scans = self._collect_raw_habitat_lidar_scans(poses_by_robot)
        for robot_id, pose_xy_yaw in poses_by_robot.items():
            self._store_lidar_observation(robot_id, raw_scans[robot_id], pose_xy_yaw)

    def _get_ground_height_offset(self, pose_xy_yaw: Tuple[float, float, float]) -> float:
        """Return the relative ground height above floor_y_m at the given cell."""
        if self._ground_height_grid is None:
            return 0.0
        x_m = float(pose_xy_yaw[0])
        y_m = float(pose_xy_yaw[1])
        gx, gy = self._gt_map.world_to_grid(x_m, y_m)
        if 0 <= gx < self._gt_map.width and 0 <= gy < self._gt_map.height:
            return float(self._ground_height_grid[gy, gx])
        return 0.0

    def _compute_bird_view_mask(self) -> Optional[np.ndarray]:
        """Compute a mask for the bird view: True = reachable, False = unreachable."""
        if self._ground_height_grid is None:
            return None

        from collections import deque

        hgt = self._ground_height_grid
        gt = self._gt_map

        low_cells = [(gy, gx) for gy in range(gt.height) for gx in range(gt.width)
                     if gt.grid[gy, gx] == 0 and abs(hgt[gy, gx]) < 0.05]
        if not low_cells:
            return None

        visited = set()
        queue = deque([low_cells[0]])
        visited.add(low_cells[0])
        while queue:
            cy, cx = queue.popleft()
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < gt.height and 0 <= nx < gt.width and (ny, nx) not in visited:
                    if gt.grid[ny, nx] == 0:
                        visited.add((ny, nx))
                        queue.append((ny, nx))

        mask = np.zeros((gt.height, gt.width), dtype=bool)
        for gy, gx in visited:
            mask[gy, gx] = True
        return mask

    def _apply_bird_view_mask(self, bird_rgb: np.ndarray) -> np.ndarray:
        """Return bird view as-is (no filtering)."""
        return bird_rgb

    def _sync_agent_pose(self, agent_id: int, pose_xy_yaw: Tuple[float, float, float]) -> None:
        if not self._agents:
            return
        x_m, y_m, yaw_m = _lite_visual_pose_xy_yaw(self._gt_map, pose_xy_yaw)
        hx, hz = _map_xy_to_habitat_xz(self._map_to_habitat, x_m, y_m)
        hyaw = float(self._map_to_habitat.yaw_rad + yaw_m)
        q = _yaw_to_quat_wxyz_yup(hyaw)
        ground_offset = self._get_ground_height_offset(pose_xy_yaw)

        state = self._agents[agent_id].get_state()
        state.position = np.array(
            [hx, float(self._map_to_habitat.ground_y_m) + ground_offset, hz],
            dtype=np.float32,
        )
        if q is not None:
            state.rotation = q
        # Re-infer mounted sensors after changing the body pose.  Keeping the
        # sensor states copied by ``get_state`` would render every
        # intermediate waypoint from the previous camera transform.
        self._agents[agent_id].set_state(state, infer_sensor_states=True)
        self._sync_bird_agent_state()

    def _sync_bird_agent_state(self) -> None:
        if not self._agents or self._bird_agent_id is None:
            return
        state = self._agents[int(self._bird_agent_id)].get_state()
        state.position = np.array(
            [
                float(self._bird_view_meta["camera_center_hx"]),
                float(self._map_to_habitat.ground_y_m) + float(self._bird_view_meta["camera_height_m"]),
                float(self._bird_view_meta["camera_center_hz"]),
            ],
            dtype=np.float32,
        )
        q = _yaw_to_quat_wxyz_yup(float(self._map_to_habitat.yaw_rad))
        if q is not None:
            state.rotation = q
        self._agents[int(self._bird_agent_id)].set_state(
            state, infer_sensor_states=True
        )

    @staticmethod
    def _combine_occupancy(occ_list: List[np.ndarray]) -> np.ndarray:
        if not occ_list:
            return np.zeros((1, 1), dtype=np.int16)
        occ = _normalize_occupancy_grid(occ_list[0])
        for other in occ_list[1:]:
            other_norm = _normalize_occupancy_grid(other)
            occ = np.where(other_norm == 1, 1, occ)
            occ = np.where((occ == -1) & (other_norm == 0), 0, occ)
        return occ

    def _estimate_frontier_info_gain(self, cluster: Any, occupancy: np.ndarray) -> float:
        grid = _normalize_occupancy_grid(occupancy)
        h, w = grid.shape
        unknown_neighbors = set()
        for cell in cluster.cells:
            x = int(cell[0])
            y = int(cell[1])
            for ny in (y - 1, y, y + 1):
                for nx in (x - 1, x, x + 1):
                    if nx == x and ny == y:
                        continue
                    if 0 <= nx < w and 0 <= ny < h and grid[ny, nx] == -1:
                        unknown_neighbors.add((nx, ny))
        denom = max(int(cluster.cells.shape[0]) * 8, 1)
        return float(min(len(unknown_neighbors) / denom, 1.0))

    def _pocket_cell_count(self, cluster: Any, occupancy: np.ndarray) -> int:
        """Exact decision-time unknown-pocket size (in cells) behind a cluster.

        Reuses ``st_entrygraph_lite.frontier.unknown_pocket_cells`` -- the same
        extraction the one-step label side uses -- on the occupancy grid the
        cluster was detected on, so input feature and label share semantics.
        """
        from st_entrygraph_lite.frontier import unknown_pocket_cells

        grid = _normalize_occupancy_grid(occupancy)
        cells = unknown_pocket_cells(grid, np.asarray(cluster.cells))
        return int(cells.shape[0])

    def _frontier_cluster_to_dict(self, frontier_id: int, cluster: Any, occupancy: np.ndarray) -> Dict[str, Any]:
        points = []
        for cell in cluster.cells:
            wx, wy = self.grid_to_world(int(cell[0]), int(cell[1]))
            points.append((float(wx), float(wy), 0.0))
        pocket_cell_count: Optional[int] = None
        if getattr(self, "_pocket_frontier_features", False):
            pocket_cell_count = self._pocket_cell_count(cluster, occupancy)
            # Same normalization semantics as st_entrygraph_lite/env.py
            # _estimate_frontier_info_gain: pocket cells / cap_cells, capped at 1.0.
            info_gain = float(min(pocket_cell_count / float(POCKET_INFO_GAIN_CAP_CELLS), 1.0))
        else:
            info_gain = self._estimate_frontier_info_gain(cluster, occupancy)
        payload = {
            "id": int(frontier_id),
            "centroid": (float(cluster.centroid_xy[0]), float(cluster.centroid_xy[1]), 0.0),
            "size": int(cluster.cells.shape[0]),
            "info_gain": info_gain,
            "structure_coefficient": 0.5,
            "hazard_coefficient": 0.0,
            "objective_coefficient": 0.0,
            "associated_semantic_id": 0,
            "associated_semantic_name": "",
            "associated_semantic_category": "",
            "frontier_points": points,
        }
        if pocket_cell_count is not None:
            # Uncapped decision-time pocket area: the one-step labels reach
            # ~1248 m2, so capping at POCKET_INFO_GAIN_CAP_CELLS cells would
            # saturate the signal. Only present when the flag is enabled so
            # legacy payloads stay byte-identical.
            resolution = float(self.map_resolution)
            payload["pocket_area_m2"] = float(pocket_cell_count) * resolution * resolution
        return payload

    def _build_global_frontier_clusters(self, occupancy: np.ndarray) -> List[Dict[str, Any]]:
        from st_entrygraph_lite.frontier import find_frontier_clusters

        grid = _normalize_occupancy_grid(occupancy)
        frontier_clusters = find_frontier_clusters(
            grid.astype(np.int16),
            grid_to_world=self.grid_to_world,
            min_cluster_size=self._global_min_frontier_cluster_size,
            max_cluster_size=self._global_frontier_segment_size_cells,
            representative_mode=self._global_frontier_representative_mode,
            standoff_distance_m=self._global_frontier_standoff_distance_m,
            resolution_m=self.map_resolution,
            min_spacing_m=self._global_frontier_min_spacing_m,
        )
        if not frontier_clusters:
            # Keep the same narrow-opening fallback as each robot-local map.
            # Without this server-side mirror, a 3--4 cell doorway can vanish
            # only after map fusion and terminate the team rollout early.
            frontier_clusters = find_frontier_clusters(
                grid.astype(np.int16),
                grid_to_world=self.grid_to_world,
                min_cluster_size=self._global_fallback_min_frontier_cluster_size,
                max_cluster_size=self._global_frontier_segment_size_cells,
                representative_mode=self._global_frontier_representative_mode,
                standoff_distance_m=self._global_frontier_standoff_distance_m,
                resolution_m=self.map_resolution,
                min_spacing_m=self._global_frontier_min_spacing_m,
            )
        return [self._frontier_cluster_to_dict(i, cluster, grid) for i, cluster in enumerate(frontier_clusters)]

    def _build_packet(
        self,
        obs_lite_all: List[Dict[str, Any]],
        obs_vis_all: Dict[int, Dict[str, Any]],
        active_robot: Optional[str],
    ) -> Dict[str, Any]:
        agents: Dict[str, Dict[str, Any]] = {}
        agent_list: List[Dict[str, Any]] = []
        occ_list: List[np.ndarray] = []
        time_values: List[float] = []

        for i, robot_id in enumerate(self._robot_ids):
            merged = LiteVisualEnv._merge_obs(
                obs_lite_all[i],
                _extract_agent_sensor_observation(obs_vis_all, i, robot_id=robot_id),
                include_gt_semantic_diagnostic=bool(
                    self._gt_semantic_diagnostic
                ),
                camera_height_m=(
                    DEFAULT_CAMERA_SENSOR_HEIGHT_M
                    + self._get_ground_height_offset(obs_lite_all[i]["pose"])
                ),
            )
            self._attach_lidar_observation(merged, robot_id)
            merged["robot_id"] = robot_id
            agents[robot_id] = merged
            agent_list.append(merged)
            occ_list.append(merged["occupancy"])
            time_values.append(float(merged.get("time_s", 0.0)))

        global_occ = self._combine_occupancy(occ_list)
        global_frontier_clusters = self._build_global_frontier_clusters(global_occ)
        ground_truth = np.asarray(self._gt_map.grid)
        reference_free = ground_truth == 0
        belief_free_cells = int((global_occ == 0).sum())
        free_cells = int(((global_occ == 0) & reference_free).sum())
        total_free_cells = int(reference_free.sum())
        coverage_rate = _coverage_rate_against_ground_truth(global_occ, ground_truth)
        bird_obs: Dict[str, Any] = {}
        if self._bird_agent_id is not None:
            bird_obs = _extract_agent_sensor_observation(obs_vis_all, int(self._bird_agent_id))
        elif isinstance(obs_vis_all, Mapping):
            raw_bird_obs = obs_vis_all.get("__bird_view__", {})
            if isinstance(raw_bird_obs, Mapping):
                bird_obs = dict(raw_bird_obs)

        # Apply bird view mask to filter out unreachable areas
        if "bird_rgb" in bird_obs:
            bird_obs["bird_rgb"] = self._apply_bird_view_mask(bird_obs["bird_rgb"])

        packet = {
            "robot_ids": list(self._robot_ids),
            "agents": agents,
            "agent_list": agent_list,
            "poses": {robot_id: agents[robot_id]["pose"] for robot_id in self._robot_ids},
            "active_robot": active_robot,
            "current_robot": agents.get(active_robot) if active_robot is not None else None,
            "joint_observation": agents,
            "bird_view": {
                "rgb": bird_obs.get("bird_rgb"),
                "meta": dict(self._bird_view_meta),
            },
            "global": {
                "occupancy": global_occ,
                "frontiers": [tuple(frontier["centroid"][:2]) for frontier in global_frontier_clusters],
                "frontier_clusters": global_frontier_clusters,
                "time_s": float(max(time_values) if time_values else 0.0),
                "coverage_rate": coverage_rate,
                "free_cells": free_cells,
                "belief_free_cells": belief_free_cells,
                "total_free_cells": total_free_cells,
            },
        }
        return packet

    def _attach_lidar_observation(self, obs: Dict[str, Any], robot_id: str) -> Dict[str, Any]:
        if not self._use_habitat_lidar_observation:
            return obs
        lidar_obs = self._latest_lidar_observations.get(robot_id)
        if not lidar_obs:
            return obs
        for key, value in lidar_obs.items():
            if isinstance(value, np.ndarray):
                obs[key] = np.asarray(value, dtype=np.float32).copy()
            else:
                obs[key] = value
        return obs

    def _resolve_pose_list(
        self,
        poses_xy_yaw: Optional[Mapping[str, Tuple[float, float, float]] | Sequence[Tuple[float, float, float]]],
    ) -> List[Tuple[float, float, float]]:
        if poses_xy_yaw is None:
            first_pose = _resolve_default_reset_pose(
                self._gt_map,
                self._suggested_reset_poses[0],
                self._rng,
                clearance_radius_m=(
                    self._planner_inflation_radius_m
                    if self._planner_map_source == "belief_free"
                    else 0.0
                ),
            )
            suggested: List[Tuple[float, float, float]] = [first_pose]
            center_xy = (float(first_pose[0]), float(first_pose[1]))
            for _ in range(1, self._num_agents):
                suggested.append(self._sample_cluster_pose(center_xy=center_xy, existing_poses=suggested))
            self._suggested_reset_poses = suggested
            return list(self._suggested_reset_poses)
        if isinstance(poses_xy_yaw, Mapping):
            return [
                tuple(poses_xy_yaw.get(robot_id, self._suggested_reset_poses[i])) for i, robot_id in enumerate(self._robot_ids)
            ]
        pose_list = list(poses_xy_yaw)
        resolved: List[Tuple[float, float, float]] = []
        for i in range(self._num_agents):
            if i < len(pose_list):
                resolved.append(tuple(pose_list[i]))
            else:
                resolved.append(self._suggested_reset_poses[i])
        return resolved

    def _resolve_action_map(self, actions_by_robot: Mapping[str, int] | Sequence[int]) -> Dict[str, int]:
        if isinstance(actions_by_robot, Mapping):
            return {robot_id: int(actions_by_robot.get(robot_id, 0)) for robot_id in self._robot_ids}
        action_list = list(actions_by_robot)
        return {
            robot_id: int(action_list[i]) if i < len(action_list) else 0 for i, robot_id in enumerate(self._robot_ids)
        }

    def _resolve_target_map(
        self,
        targets_by_robot: Mapping[str, Optional[Tuple[float, ...]]] | Sequence[Optional[Tuple[float, ...]]],
    ) -> Dict[str, Optional[Tuple[float, ...]]]:
        if isinstance(targets_by_robot, Mapping):
            return {
                robot_id: self._normalize_target_spec(targets_by_robot.get(robot_id))
                for robot_id in self._robot_ids
            }

        target_list = list(targets_by_robot)
        resolved: Dict[str, Optional[Tuple[float, ...]]] = {}
        for i, robot_id in enumerate(self._robot_ids):
            target = target_list[i] if i < len(target_list) else None
            if target is None:
                resolved[robot_id] = None
            else:
                resolved[robot_id] = self._normalize_target_spec(target)
        return resolved

    @staticmethod
    def _normalize_target_spec(target: Any) -> Optional[Tuple[float, ...]]:
        if target is None:
            return None
        arr = np.asarray(target, dtype=np.float32).reshape(-1)
        if arr.size < 2:
            return None
        if arr.size >= 3:
            return (float(arr[0]), float(arr[1]), float(arr[2]))
        return (float(arr[0]), float(arr[1]))

    def _robot_index(self, robot_id: str) -> int:
        try:
            return self._robot_ids.index(robot_id)
        except ValueError as e:
            raise KeyError(f"unknown robot_id={robot_id!r}") from e

    def _sample_free_pose(
        self,
        existing_poses: Optional[Sequence[Tuple[float, float, float]]] = None,
        min_distance_m: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        return _sample_free_pose_from_gt_map(
            self._gt_map,
            self._rng,
            existing_poses=existing_poses,
            min_distance_m=min_distance_m,
            clearance_radius_m=(
                self._planner_inflation_radius_m
                if self._planner_map_source == "belief_free"
                else 0.0
            ),
        )

    def _sample_cluster_pose(
        self,
        *,
        center_xy: Tuple[float, float],
        existing_poses: Sequence[Tuple[float, float, float]],
    ) -> Tuple[float, float, float]:
        # Sample poses close to the center, expanding radius until found
        # Never fall back to free sampling - keep all robots clustered
        radius = float(self._cluster_radius_m)
        max_radius = float(self._cluster_max_radius_m)
        while radius <= max_radius + 1e-6:
            sampled = _sample_pose_near_center_from_gt_map(
                self._gt_map,
                self._rng,
                center_xy=center_xy,
                radius_m=radius,
                existing_poses=existing_poses,
                min_distance_m=self._cluster_min_spacing_m,
                clearance_radius_m=(
                    self._planner_inflation_radius_m
                    if self._planner_map_source == "belief_free"
                    else 0.0
                ),
            )
            if sampled is not None:
                return sampled
            radius += float(self._cluster_expand_step_m)

        # If still not found, just sample the nearest free cell to center
        # (guaranteed to be in largest component due to _sample_free_pose_from_gt_map)
        return self._sample_free_pose(
            existing_poses=existing_poses,
            min_distance_m=self._cluster_min_spacing_m,
        )


class MultiLiteCoreEnv(MultiLiteVisualEnv):
    def __init__(self, *args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["render_mode"] = "none"
        super().__init__(*args, **kwargs)
