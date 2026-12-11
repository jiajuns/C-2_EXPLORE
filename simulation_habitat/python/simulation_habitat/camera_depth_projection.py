from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_CAMERA_HFOV_DEG = 90.0
DEFAULT_CAMERA_DEPTH_MIN_RANGE_M = 0.01
DEFAULT_CAMERA_DEPTH_MAX_RANGE_M = 5.0
DEFAULT_LIDAR_MAX_RANGE_M = 15.0


@dataclass(frozen=True)
class CameraProjectionSpec:
    width: int
    height: int
    hfov_deg: float = DEFAULT_CAMERA_HFOV_DEG
    min_depth_m: float = DEFAULT_CAMERA_DEPTH_MIN_RANGE_M
    max_depth_m: float = DEFAULT_CAMERA_DEPTH_MAX_RANGE_M


def limit_depth_image_range(
    depth_image: np.ndarray,
    *,
    min_depth_m: float = DEFAULT_CAMERA_DEPTH_MIN_RANGE_M,
    max_depth_m: float = DEFAULT_CAMERA_DEPTH_MAX_RANGE_M,
    invalid_value: float = float("nan"),
) -> np.ndarray:
    depth = np.asarray(depth_image, dtype=np.float32)
    out = depth.astype(np.float32, copy=True)
    valid = np.isfinite(out)
    valid &= out >= float(min_depth_m)
    valid &= out <= float(max_depth_m)
    if np.isfinite(invalid_value):
        out[~valid] = np.float32(invalid_value)
    else:
        out[~valid] = np.nan
    return out


def _camera_projection_spec_from_sensor(camera_sensor: Any) -> CameraProjectionSpec:
    spec = camera_sensor.specification()
    resolution = getattr(spec, "resolution", None)
    if resolution is None or len(resolution) < 2:
        raise ValueError("camera sensor specification is missing resolution")
    return CameraProjectionSpec(
        width=int(resolution[1]),
        height=int(resolution[0]),
        hfov_deg=float(getattr(spec, "hfov", DEFAULT_CAMERA_HFOV_DEG)),
        min_depth_m=float(getattr(spec, "near", DEFAULT_CAMERA_DEPTH_MIN_RANGE_M)),
        max_depth_m=float(getattr(spec, "far", DEFAULT_CAMERA_DEPTH_MAX_RANGE_M)),
    )


def project_points_to_camera_depth_image(
    points_xyz_world: np.ndarray,
    *,
    camera_sensor: Any,
    projection_spec: CameraProjectionSpec | None = None,
    invalid_value: float = float("nan"),
) -> np.ndarray:
    spec = projection_spec or _camera_projection_spec_from_sensor(camera_sensor)
    width = max(int(spec.width), 1)
    height = max(int(spec.height), 1)

    out = np.full((height, width), fill_value=np.inf, dtype=np.float32)
    pts = np.asarray(points_xyz_world, dtype=np.float32).reshape((-1, 3))
    if pts.size == 0:
        out.fill(np.float32(invalid_value))
        return out

    world_from_camera = np.asarray(camera_sensor.node.absolute_transformation(), dtype=np.float64)
    camera_from_world = np.linalg.inv(world_from_camera)

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    pts_h = np.concatenate([pts.astype(np.float64, copy=False), ones], axis=1)
    pts_cam = (camera_from_world @ pts_h.T).T

    x_cam = pts_cam[:, 0]
    y_cam = pts_cam[:, 1]
    depth_m = -pts_cam[:, 2]

    valid = np.isfinite(depth_m)
    valid &= depth_m >= float(spec.min_depth_m)
    valid &= depth_m <= float(spec.max_depth_m)
    if not np.any(valid):
        out.fill(np.float32(invalid_value))
        return out

    fx = float(width) / (2.0 * np.tan(np.deg2rad(float(spec.hfov_deg)) / 2.0))
    fy = fx
    cx = float(width - 1) * 0.5
    cy = float(height - 1) * 0.5

    depth_valid = depth_m[valid]
    u = fx * (x_cam[valid] / depth_valid) + cx
    v = cy - fy * (y_cam[valid] / depth_valid)

    u_px = np.rint(u).astype(np.int32, copy=False)
    v_px = np.rint(v).astype(np.int32, copy=False)
    in_bounds = (u_px >= 0) & (u_px < width) & (v_px >= 0) & (v_px < height)
    if not np.any(in_bounds):
        out.fill(np.float32(invalid_value))
        return out

    np.minimum.at(out, (v_px[in_bounds], u_px[in_bounds]), depth_valid[in_bounds].astype(np.float32, copy=False))
    if np.isfinite(invalid_value):
        out[~np.isfinite(out)] = np.float32(invalid_value)
    else:
        out[~np.isfinite(out)] = np.nan
    return out


def raycast_camera_aligned_depth_image(
    sim,
    *,
    camera_sensor: Any,
    max_range_m: float,
    invalid_value: float = float("nan"),
    num_azimuth_beams: int | None = None,
    num_elevation_beams: int | None = None,
    buffer_distance_m: float = 0.02,
) -> np.ndarray:
    try:
        import habitat_sim
        import magnum as mn
    except Exception as e:  # pragma: no cover
        raise RuntimeError("habitat-sim with magnum is required for camera-aligned lidar raycasting") from e

    proj = _camera_projection_spec_from_sensor(camera_sensor)
    width = max(int(proj.width), 1)
    height = max(int(proj.height), 1)
    sample_width = max(int(num_azimuth_beams or max(width, 256)), 1)
    sample_height = max(int(num_elevation_beams or max(min(height // 6, 64), 32)), 1)

    hfov_rad = np.deg2rad(float(proj.hfov_deg))
    fx = float(width) / (2.0 * np.tan(hfov_rad / 2.0))
    fy = fx
    cx = float(width - 1) * 0.5
    cy = float(height - 1) * 0.5

    u_samples = np.linspace(0.0, float(width - 1), num=sample_width, dtype=np.float64)
    v_samples = np.linspace(0.0, float(height - 1), num=sample_height, dtype=np.float64)
    uu, vv = np.meshgrid(u_samples, v_samples)
    dirs_cam = np.stack(
        [
            (uu - cx) / fx,
            -(vv - cy) / fy,
            -np.ones_like(uu, dtype=np.float64),
        ],
        axis=-1,
    ).reshape((-1, 3))
    dirs_cam /= np.linalg.norm(dirs_cam, axis=1, keepdims=True)

    world_from_camera = np.asarray(camera_sensor.node.absolute_transformation(), dtype=np.float64)
    rotation = world_from_camera[:3, :3]
    origin = world_from_camera[:3, 3]
    dirs_world = (rotation @ dirs_cam.T).T

    out = np.full((height, width), fill_value=np.inf, dtype=np.float32)
    pixel_u = np.rint(uu.reshape(-1)).astype(np.int32, copy=False)
    pixel_v = np.rint(vv.reshape(-1)).astype(np.int32, copy=False)

    depths = np.full((dirs_world.shape[0],), fill_value=np.inf, dtype=np.float32)
    max_range = float(max_range_m)
    for idx, direction in enumerate(dirs_world):
        ray = habitat_sim.geo.Ray(
            mn.Vector3(float(origin[0]), float(origin[1]), float(origin[2])),
            mn.Vector3(float(direction[0]), float(direction[1]), float(direction[2])),
        )
        result = sim.cast_ray(ray, max_distance=max_range, buffer_distance=float(buffer_distance_m))
        if result.has_hits():
            hit = result.hits[0]
            distance = float(hit.ray_distance)
            if 0.0 < distance <= max_range:
                depths[idx] = np.float32(distance)

    valid = np.isfinite(depths)
    if np.any(valid):
        np.minimum.at(out, (pixel_v[valid], pixel_u[valid]), depths[valid])

    if np.isfinite(invalid_value):
        out[~np.isfinite(out)] = np.float32(invalid_value)
    else:
        out[~np.isfinite(out)] = np.nan
    return out
