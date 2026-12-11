from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from st_entrygraph_lite.habitat_map import _detect_floor_y_cluster, _build_ground_height_grid, _mark_height_step_obstacles
from st_entrygraph_lite.maps import MapMeta, PgmMap

from .lite_visual_env import MapToHabitat, _resolve_scene_glb_path


@dataclass(frozen=True)
class HabitatLidarSpec:
    num_azimuth_beams: int = 256
    # Habitat can afford a denser vertical scan than the resource-capped
    # Gazebo Livox macro, which helps 3D spatial reasoning from point clouds.
    num_elevation_beams: int = 24
    min_azimuth_rad: float = -math.pi
    max_azimuth_rad: float = math.pi
    min_elevation_deg: float = -12.0
    max_elevation_deg: float = 55.0
    max_range_m: float = 20.0
    min_range_m: float = 0.05
    sensor_height_m: float = 0.15
    buffer_distance_m: float = 0.02


@dataclass(frozen=True)
class HabitatLidarScan:
    origin_xyz_habitat: np.ndarray
    hit_mask: np.ndarray
    ranges_m: np.ndarray
    endpoints_xyz_habitat: np.ndarray
    endpoints_xyz_map: np.ndarray
    points_xyz_habitat: np.ndarray
    points_xyz_map: np.ndarray


@dataclass(frozen=True)
class HabitatLidarMapResult:
    gt_map: PgmMap
    floor_y_m: float
    point_cloud_xyz_map: np.ndarray
    point_cloud_xyz_habitat: np.ndarray
    height_grid_m: np.ndarray
    scan_pose_count: int
    ground_height_grid_m: Optional[np.ndarray] = None  # relative ground height per cell from navmesh


def habitat_to_map_xy(
    hx: float,
    hz: float,
    *,
    map_to_habitat: MapToHabitat,
) -> Tuple[float, float]:
    dx = float(hx) - float(map_to_habitat.tx_m)
    dz = float(hz) - float(map_to_habitat.tz_m)
    c = math.cos(float(map_to_habitat.yaw_rad))
    s = math.sin(float(map_to_habitat.yaw_rad))
    return float(c * dx + s * dz), float(-s * dx + c * dz)


def map_to_habitat_xy(
    map_x: float,
    map_y: float,
    *,
    map_to_habitat: MapToHabitat,
) -> Tuple[float, float]:
    c = math.cos(float(map_to_habitat.yaw_rad))
    s = math.sin(float(map_to_habitat.yaw_rad))
    hx = float(map_to_habitat.tx_m) + c * float(map_x) - s * float(map_y)
    hz = float(map_to_habitat.tz_m) + s * float(map_x) + c * float(map_y)
    return hx, hz


def habitat_points_to_map_xyz(points_xyz_habitat: np.ndarray, *, map_to_habitat: MapToHabitat) -> np.ndarray:
    pts = np.asarray(points_xyz_habitat, dtype=np.float32)
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    c = math.cos(float(map_to_habitat.yaw_rad))
    s = math.sin(float(map_to_habitat.yaw_rad))
    dx = pts[:, 0] - float(map_to_habitat.tx_m)
    dz = pts[:, 2] - float(map_to_habitat.tz_m)
    out = np.empty((pts.shape[0], 3), dtype=np.float32)
    out[:, 0] = c * dx + s * dz
    out[:, 1] = -s * dx + c * dz
    out[:, 2] = pts[:, 1] - float(map_to_habitat.ground_y_m)
    return out


def _make_lidar_directions(spec: HabitatLidarSpec) -> np.ndarray:
    azimuths = np.linspace(
        float(spec.min_azimuth_rad),
        float(spec.max_azimuth_rad),
        num=max(int(spec.num_azimuth_beams), 1),
        endpoint=False,
        dtype=np.float32,
    )
    if int(spec.num_elevation_beams) <= 1:
        elevations = np.array(
            [math.radians(0.5 * (float(spec.min_elevation_deg) + float(spec.max_elevation_deg)))],
            dtype=np.float32,
        )
    else:
        elevations = np.linspace(
            math.radians(float(spec.min_elevation_deg)),
            math.radians(float(spec.max_elevation_deg)),
            num=int(spec.num_elevation_beams),
            dtype=np.float32,
        )

    directions: List[Tuple[float, float, float]] = []
    for elevation in elevations.tolist():
        cos_e = math.cos(float(elevation))
        sin_e = math.sin(float(elevation))
        for azimuth in azimuths.tolist():
            directions.append(
                (
                    float(cos_e * math.cos(float(azimuth))),
                    float(sin_e),
                    float(cos_e * math.sin(float(azimuth))),
                )
            )
    return np.asarray(directions, dtype=np.float32)


def _rotate_yup(vectors_xyz: np.ndarray, yaw_rad: float) -> np.ndarray:
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    out = np.asarray(vectors_xyz, dtype=np.float32).copy()
    out_x = c * out[:, 0] - s * out[:, 2]
    out_z = s * out[:, 0] + c * out[:, 2]
    out[:, 0] = out_x
    out[:, 2] = out_z
    return out


def _build_lidar_sim(scene_glb_path: Path, gpu_device_id: int):
    try:
        import habitat_sim
        import habitat_sim.agent
    except Exception as e:  # pragma: no cover
        raise RuntimeError("habitat-sim is unavailable for lidar simulation") from e

    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = str(scene_glb_path)
    backend_cfg.gpu_device_id = int(os.environ.get("HABITAT_GPU_DEVICE_ID", str(gpu_device_id)))
    backend_cfg.enable_physics = True

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = []

    sim_cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
    try:
        sim = habitat_sim.Simulator(sim_cfg)
    except Exception as e:
        msg = str(e)
        if "unable to find CUDA device" in msg or "WindowlessContext" in msg or "WindowlessEglApplication" in msg:
            backend_cfg.gpu_device_id = -1
            sim_cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
            sim = habitat_sim.Simulator(sim_cfg)
        else:
            raise
    return sim


def simulate_lidar_scan(
    sim,
    *,
    pose_xy_yaw: Tuple[float, float, float],
    map_to_habitat: MapToHabitat,
    spec: HabitatLidarSpec,
) -> HabitatLidarScan:
    try:
        import habitat_sim
        import magnum as mn
    except Exception as e:  # pragma: no cover
        raise RuntimeError("habitat-sim with magnum is required for lidar simulation") from e

    pose_x, pose_y, pose_yaw = (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2]))
    hx, hz = map_to_habitat_xy(pose_x, pose_y, map_to_habitat=map_to_habitat)
    yaw_h = float(map_to_habitat.yaw_rad + pose_yaw)

    origin = np.array(
        [
            float(hx),
            float(map_to_habitat.ground_y_m) + float(spec.sensor_height_m),
            float(hz),
        ],
        dtype=np.float32,
    )
    directions = _rotate_yup(_make_lidar_directions(spec), yaw_h)
    max_range = float(spec.max_range_m)
    min_range = float(spec.min_range_m)

    hit_mask = np.zeros((directions.shape[0],), dtype=bool)
    ranges_m = np.full((directions.shape[0],), fill_value=max_range, dtype=np.float32)
    endpoints = np.empty((directions.shape[0], 3), dtype=np.float32)

    for idx, direction in enumerate(directions):
        ray = habitat_sim.geo.Ray(
            mn.Vector3(float(origin[0]), float(origin[1]), float(origin[2])),
            mn.Vector3(float(direction[0]), float(direction[1]), float(direction[2])),
        )
        result = sim.cast_ray(ray, max_distance=max_range, buffer_distance=float(spec.buffer_distance_m))
        if result.has_hits():
            hit = result.hits[0]
            distance = float(hit.ray_distance)
            if distance >= min_range:
                hit_mask[idx] = True
                ranges_m[idx] = distance
                endpoints[idx, 0] = float(hit.point.x)
                endpoints[idx, 1] = float(hit.point.y)
                endpoints[idx, 2] = float(hit.point.z)
                continue
        endpoints[idx, :] = origin + max_range * direction

    endpoints_xyz_map = habitat_points_to_map_xyz(endpoints, map_to_habitat=map_to_habitat)
    points_xyz_habitat = endpoints[hit_mask]
    return HabitatLidarScan(
        origin_xyz_habitat=origin,
        hit_mask=hit_mask,
        ranges_m=ranges_m,
        endpoints_xyz_habitat=endpoints,
        endpoints_xyz_map=endpoints_xyz_map,
        points_xyz_habitat=points_xyz_habitat,
        points_xyz_map=habitat_points_to_map_xyz(points_xyz_habitat, map_to_habitat=map_to_habitat),
    )


def _scene_bounds_in_map_xy(bounds, *, map_to_habitat: MapToHabitat, padding_m: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    xmin_h = float(bounds[0][0])
    zmin_h = float(bounds[0][2])
    xmax_h = float(bounds[1][0])
    zmax_h = float(bounds[1][2])
    corners = [
        habitat_to_map_xy(xmin_h, zmin_h, map_to_habitat=map_to_habitat),
        habitat_to_map_xy(xmin_h, zmax_h, map_to_habitat=map_to_habitat),
        habitat_to_map_xy(xmax_h, zmin_h, map_to_habitat=map_to_habitat),
        habitat_to_map_xy(xmax_h, zmax_h, map_to_habitat=map_to_habitat),
    ]
    xs = [pt[0] for pt in corners]
    ys = [pt[1] for pt in corners]
    return (
        float(min(xs) - float(padding_m)),
        float(max(xs) + float(padding_m)),
    ), (
        float(min(ys) - float(padding_m)),
        float(max(ys) + float(padding_m)),
    )


def build_lidar_map_from_scene(
    scene_glb: str | Path,
    *,
    resolution_m: float = 0.1,
    floor_y_m: Optional[float] = None,
    padding_m: float = 1.0,
    sample_navigable_points: int = 512,
    topdown_eps_m: float = 1.0,
    scan_stride_m: float = 1.0,
    map_to_habitat: MapToHabitat = MapToHabitat(),
    lidar_spec: HabitatLidarSpec = HabitatLidarSpec(),
    obstacle_min_height_m: float = 0.05,
    obstacle_max_height_m: float = 2.5,
    max_step_height_m: float = 0.5,
    gpu_device_id: int = 0,
    seed: Optional[int] = None,
) -> HabitatLidarMapResult:
    scene_glb_path = Path(scene_glb)
    if not scene_glb_path.exists():
        raise FileNotFoundError(str(scene_glb_path))

    rng = np.random.default_rng(seed)
    sim = _build_lidar_sim(scene_glb_path, gpu_device_id=gpu_device_id)
    try:
        pf = sim.pathfinder
        if not getattr(pf, "is_loaded", True):
            raise RuntimeError("pathfinder 未加载，无法进行 Habitat lidar 建图")

        if floor_y_m is None:
            floor_y_m = _detect_floor_y_cluster(pf, int(max(1, sample_navigable_points)))

        bounds = pf.get_bounds()
        (xmin_map, xmax_map), (ymin_map, ymax_map) = _scene_bounds_in_map_xy(
            bounds,
            map_to_habitat=map_to_habitat,
            padding_m=float(padding_m),
        )
        width = max(int(math.ceil((xmax_map - xmin_map) / float(resolution_m))), 1)
        height = max(int(math.ceil((ymax_map - ymin_map) / float(resolution_m))), 1)

        grid = np.ones((height, width), dtype=np.int8)
        height_grid_m = np.zeros((height, width), dtype=np.float32)
        # Track which cells are navigable according to navmesh (not to be overridden by lidar)
        navmesh_free = np.zeros((height, width), dtype=bool)
        origin_xy = (float(xmin_map), float(ymin_map))

        topdown = np.asarray(
            pf.get_topdown_view(float(resolution_m), float(floor_y_m), float(topdown_eps_m)),
            dtype=bool,
        )
        nav_xmin = float(bounds[0][0])
        nav_zmax = float(bounds[1][2])
        free_rows, free_cols = np.nonzero(topdown)
        for row, col in zip(free_rows.tolist(), free_cols.tolist()):
            hx = (float(col) + 0.5) * float(resolution_m) + nav_xmin
            hz = nav_zmax - (float(row) + 0.5) * float(resolution_m)
            map_x, map_y = habitat_to_map_xy(hx, hz, map_to_habitat=map_to_habitat)
            gx = int((map_x - origin_xy[0]) / float(resolution_m))
            gy = int((map_y - origin_xy[1]) / float(resolution_m))
            if 0 <= gx < width and 0 <= gy < height:
                grid[gy, gx] = 0
                navmesh_free[gy, gx] = True

        stride_cells = max(int(round(float(scan_stride_m) / float(resolution_m))), 1)
        scan_positions_map: List[Tuple[float, float, float]] = []
        for row in range(0, int(topdown.shape[0]), stride_cells):
            cols = np.nonzero(topdown[row])[0]
            if cols.size == 0:
                continue
            for col in cols[::stride_cells]:
                hx = (float(col) + 0.5) * float(resolution_m) + nav_xmin
                hz = nav_zmax - (float(row) + 0.5) * float(resolution_m)
                map_x, map_y = habitat_to_map_xy(hx, hz, map_to_habitat=map_to_habitat)
                scan_positions_map.append((float(map_x), float(map_y), 0.0))

        if not scan_positions_map:
            raise RuntimeError("未找到可用于 Habitat lidar 建图的扫描位置")

        rng.shuffle(scan_positions_map)
        point_cloud_habitat_parts: List[np.ndarray] = []
        point_cloud_map_parts: List[np.ndarray] = []

        for pose_xy_yaw in scan_positions_map:
            scan = simulate_lidar_scan(sim, pose_xy_yaw=pose_xy_yaw, map_to_habitat=map_to_habitat, spec=lidar_spec)
            if scan.points_xyz_habitat.size == 0:
                continue
            point_cloud_habitat_parts.append(scan.points_xyz_habitat)
            point_cloud_map_parts.append(scan.points_xyz_map)

            rel_heights = scan.points_xyz_map[:, 2]
            valid = (rel_heights >= float(obstacle_min_height_m)) & (rel_heights <= float(obstacle_max_height_m))
            for point in scan.points_xyz_map[valid]:
                gx = int((float(point[0]) - origin_xy[0]) / float(resolution_m))
                gy = int((float(point[1]) - origin_xy[1]) / float(resolution_m))
                if 0 <= gx < width and 0 <= gy < height:
                    # Only mark as obstacle if the cell is NOT navigable in the navmesh.
                    # Navmesh-navigable cells (including steps/ramps) stay free.
                    if not navmesh_free[gy, gx]:
                        grid[gy, gx] = 1
                    height_grid_m[gy, gx] = max(float(height_grid_m[gy, gx]), float(point[2]))

        points_habitat = (
            np.concatenate(point_cloud_habitat_parts, axis=0).astype(np.float32, copy=False)
            if point_cloud_habitat_parts
            else np.zeros((0, 3), dtype=np.float32)
        )
        points_map = (
            np.concatenate(point_cloud_map_parts, axis=0).astype(np.float32, copy=False)
            if point_cloud_map_parts
            else np.zeros((0, 3), dtype=np.float32)
        )

        # Build ground height grid from navmesh (in map coordinates)
        ground_height_grid = np.zeros((height, width), dtype=np.float32)
        for row, col in zip(free_rows.tolist(), free_cols.tolist()):
            hx = (float(col) + 0.5) * float(resolution_m) + nav_xmin
            hz = nav_zmax - (float(row) + 0.5) * float(resolution_m)
            snap = pf.snap_point(np.array([hx, float(floor_y_m), hz], dtype=np.float32))
            if not np.any(np.isnan(snap)):
                map_x, map_y = habitat_to_map_xy(hx, hz, map_to_habitat=map_to_habitat)
                gx = int((map_x - origin_xy[0]) / float(resolution_m))
                gy = int((map_y - origin_xy[1]) / float(resolution_m))
                if 0 <= gx < width and 0 <= gy < height:
                    ground_height_grid[gy, gx] = float(snap[1]) - float(floor_y_m)

        # Mark abrupt height transitions as obstacles
        _mark_height_step_obstacles(grid, ground_height_grid, float(max_step_height_m))

        gt_map = PgmMap(
            grid=grid,
            meta=MapMeta(
                resolution=float(resolution_m),
                origin_xy=origin_xy,
                occupied_thresh=0.65,
                free_thresh=0.196,
            ),
        )
        return HabitatLidarMapResult(
            gt_map=gt_map,
            floor_y_m=float(floor_y_m),
            point_cloud_xyz_map=points_map,
            point_cloud_xyz_habitat=points_habitat,
            height_grid_m=height_grid_m,
            scan_pose_count=len(scan_positions_map),
            ground_height_grid_m=ground_height_grid,
        )
    finally:
        sim.close()


def write_point_cloud_ply(path: str | Path, points_xyz: np.ndarray) -> Path:
    path = Path(path)
    pts = np.asarray(points_xyz, dtype=np.float32).reshape((-1, 3))
    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            f"element vertex {pts.shape[0]}",
            "property float x",
            "property float y",
            "property float z",
            "end_header",
        ]
    )
    with path.open("w", encoding="utf-8") as f:
        f.write(header)
        f.write("\n")
        for point in pts.tolist():
            f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n")
    return path


def resolve_scene_glb_with_profile(
    *,
    data_path: str | Path = "data",
    scene_glb: Optional[str | Path] = None,
) -> Path:
    return _resolve_scene_glb_path(data_path, scene_glb)
