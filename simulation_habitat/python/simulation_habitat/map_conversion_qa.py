from __future__ import annotations

import hashlib
import math
from collections import deque
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from st_entrygraph_lite.maps import load_ros_map


MAP_BUNDLE_QA_SCHEMA = "hm3d_map_bundle_qa.v1"
REQUIRED_MAP_BUNDLE_FILES = (
    "map.pgm",
    "map.yaml",
    "ground_height_grid.npy",
    "habitat_alignment.yaml",
    "sim_config.yaml",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_from(raw_path: object, *, base_dir: Path) -> Optional[Path]:
    if raw_path is None or not str(raw_path).strip():
        return None
    path = Path(str(raw_path))
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _free_space_components(free_mask: np.ndarray) -> tuple[int, int]:
    """Return the number and largest size of 4-connected free components."""

    if free_mask.ndim != 2:
        raise ValueError(f"free-space mask must be 2-D, got shape={free_mask.shape}")
    height, width = free_mask.shape
    visited = np.zeros((height, width), dtype=bool)
    component_count = 0
    largest_cells = 0
    for start_y, start_x in np.argwhere(free_mask):
        sy, sx = int(start_y), int(start_x)
        if visited[sy, sx]:
            continue
        component_count += 1
        component_cells = 0
        queue = deque([(sy, sx)])
        visited[sy, sx] = True
        while queue:
            cy, cx = queue.popleft()
            component_cells += 1
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if (
                    0 <= ny < height
                    and 0 <= nx < width
                    and bool(free_mask[ny, nx])
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    queue.append((ny, nx))
        largest_cells = max(largest_cells, component_cells)
    return int(component_count), int(largest_cells)


def _finite_float(mapping: dict[str, Any], key: str) -> Optional[float]:
    try:
        value = float(mapping[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def audit_map_bundle(
    output_dir: str | Path,
    *,
    expected_resolution_m: float = 0.1,
    expected_scene_glb: str | Path | None = None,
    require_identity_alignment: bool = True,
) -> dict[str, Any]:
    """Recompute the E0 map-bundle QA contract from artifacts on disk.

    The generated occupancy grid already uses Habitat X/Z as map X/Y.  Bundles
    made by this converter therefore use an identity planar transform; checking
    it here catches alignment files copied from unrelated scenes.
    """

    out_dir = Path(output_dir).resolve()
    expected_scene = Path(expected_scene_glb).resolve() if expected_scene_glb is not None else None
    errors: list[str] = []
    checks: dict[str, bool] = {
        "required_artifacts": False,
        "resolution": False,
        "free_space_nonempty": False,
        "free_space_4_connected": False,
        "ground_grid_shape": False,
        "ground_grid_finite": False,
        "alignment_mapping": False,
        "alignment_map_yaml": False,
        "alignment_scene_glb": False,
        "alignment_identity": False,
        "alignment_ground_height": False,
        "alignment_initial_pose": False,
        "initial_pose_on_free_cell": False,
        "sim_config_mapping": False,
    }
    metrics: dict[str, Any] = {
        "expected_resolution_m": float(expected_resolution_m),
        "expected_scene_glb": str(expected_scene) if expected_scene is not None else None,
    }

    artifacts: dict[str, Any] = {}
    missing = []
    for name in REQUIRED_MAP_BUNDLE_FILES:
        path = out_dir / name
        if not path.is_file():
            missing.append(name)
            continue
        artifacts[name] = {
            "path": str(path),
            "size_bytes": int(path.stat().st_size),
            "sha256": _sha256_file(path),
        }
    checks["required_artifacts"] = not missing
    if missing:
        errors.append("missing required artifacts: " + ", ".join(missing))

    loaded_map = None
    map_yaml = out_dir / "map.yaml"
    if map_yaml.is_file():
        try:
            loaded_map = load_ros_map(map_yaml)
            resolution = float(loaded_map.meta.resolution)
            metrics["map_shape"] = [int(loaded_map.height), int(loaded_map.width)]
            metrics["resolution_m"] = resolution
            checks["resolution"] = math.isclose(
                resolution,
                float(expected_resolution_m),
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            if not checks["resolution"]:
                errors.append(
                    f"map resolution {resolution:.12g} != expected {float(expected_resolution_m):.12g}"
                )

            free_mask = loaded_map.grid == 0
            free_cells = int(free_mask.sum())
            component_count, largest_cells = _free_space_components(free_mask)
            metrics.update(
                {
                    "free_cells": free_cells,
                    "free_area_m2": float(free_cells * resolution * resolution),
                    "free_component_count_4": component_count,
                    "largest_free_component_cells_4": largest_cells,
                    "largest_free_component_fraction_4": (
                        float(largest_cells / free_cells) if free_cells else 0.0
                    ),
                }
            )
            checks["free_space_nonempty"] = free_cells > 0
            checks["free_space_4_connected"] = free_cells > 0 and component_count == 1
            if not checks["free_space_nonempty"]:
                errors.append("map has no free cells")
            elif not checks["free_space_4_connected"]:
                errors.append(f"free space has {component_count} 4-connected components")
        except Exception as exc:
            errors.append(f"failed to load/audit map: {type(exc).__name__}: {exc}")

    ground_path = out_dir / "ground_height_grid.npy"
    if ground_path.is_file():
        try:
            ground_grid = np.load(str(ground_path), allow_pickle=False)
            metrics["ground_grid_shape"] = [int(v) for v in ground_grid.shape]
            metrics["ground_grid_dtype"] = str(ground_grid.dtype)
            finite_count = int(np.isfinite(ground_grid).sum())
            metrics["ground_grid_finite_count"] = finite_count
            metrics["ground_grid_value_count"] = int(ground_grid.size)
            checks["ground_grid_shape"] = (
                loaded_map is not None and tuple(ground_grid.shape) == tuple(loaded_map.grid.shape)
            )
            checks["ground_grid_finite"] = ground_grid.size > 0 and finite_count == int(ground_grid.size)
            if not checks["ground_grid_shape"]:
                errors.append("ground-height grid shape does not match occupancy grid")
            if not checks["ground_grid_finite"]:
                errors.append("ground-height grid contains non-finite values")
        except Exception as exc:
            errors.append(f"failed to load/audit ground-height grid: {type(exc).__name__}: {exc}")

    pose_payload: dict[str, Any] = {}
    pose_path = out_dir / "suggested_init_pose.yaml"
    if pose_path.is_file():
        try:
            raw_pose = yaml.safe_load(pose_path.read_text(encoding="utf-8")) or {}
            if not isinstance(raw_pose, dict):
                raise ValueError("suggested init pose is not a mapping")
            pose_payload = raw_pose
            pose_x = _finite_float(pose_payload, "x")
            pose_y = _finite_float(pose_payload, "y")
            pose_yaw = _finite_float(pose_payload, "yaw")
            pose_floor = _finite_float(pose_payload, "floor_y_m")
            metrics["suggested_init_pose"] = {
                "x": pose_x,
                "y": pose_y,
                "yaw": pose_yaw,
                "floor_y_m": pose_floor,
            }
            if loaded_map is not None and pose_x is not None and pose_y is not None:
                gx, gy = loaded_map.world_to_grid(pose_x, pose_y)
                metrics["suggested_init_grid"] = [int(gx), int(gy)]
                checks["initial_pose_on_free_cell"] = (
                    0 <= gx < loaded_map.width
                    and 0 <= gy < loaded_map.height
                    and int(loaded_map.grid[gy, gx]) == 0
                )
                if not checks["initial_pose_on_free_cell"]:
                    errors.append("suggested initial pose is not on a free map cell")
        except Exception as exc:
            errors.append(f"failed to load/audit suggested initial pose: {type(exc).__name__}: {exc}")
    else:
        errors.append("missing suggested_init_pose.yaml required for alignment QA")

    alignment_path = out_dir / "habitat_alignment.yaml"
    if alignment_path.is_file():
        try:
            alignment = yaml.safe_load(alignment_path.read_text(encoding="utf-8")) or {}
            if not isinstance(alignment, dict):
                raise ValueError("alignment payload is not a mapping")
            transform = alignment.get("map_to_habitat")
            checks["alignment_mapping"] = isinstance(transform, dict)
            if not isinstance(transform, dict):
                transform = {}
                errors.append("map_to_habitat is not a mapping")
            values = {key: _finite_float(transform, key) for key in ("tx_m", "tz_m", "yaw_rad", "ground_y_m")}
            metrics["map_to_habitat"] = values
            if any(value is None for value in values.values()):
                checks["alignment_mapping"] = False
                errors.append("map_to_habitat requires finite tx_m/tz_m/yaw_rad/ground_y_m")

            resolved_map_yaml = _resolve_from(alignment.get("map_yaml"), base_dir=out_dir)
            resolved_scene = _resolve_from(alignment.get("scene_glb"), base_dir=out_dir)
            metrics["alignment_map_yaml"] = str(resolved_map_yaml) if resolved_map_yaml else None
            metrics["alignment_scene_glb"] = str(resolved_scene) if resolved_scene else None
            checks["alignment_map_yaml"] = resolved_map_yaml == map_yaml.resolve()
            checks["alignment_scene_glb"] = (
                resolved_scene is not None
                and resolved_scene.is_file()
                and (expected_scene is None or resolved_scene == expected_scene)
            )
            if not checks["alignment_map_yaml"]:
                errors.append("alignment map_yaml does not resolve to bundle map.yaml")
            if not checks["alignment_scene_glb"]:
                errors.append("alignment scene_glb is missing or does not match the requested scene")

            transform_finite = all(value is not None for value in values.values())
            checks["alignment_identity"] = bool(
                transform_finite
                and (
                    not require_identity_alignment
                    or (
                        math.isclose(float(values["tx_m"]), 0.0, abs_tol=1e-9)
                        and math.isclose(float(values["tz_m"]), 0.0, abs_tol=1e-9)
                        and math.isclose(float(values["yaw_rad"]), 0.0, abs_tol=1e-9)
                    )
                )
            )
            if not checks["alignment_identity"]:
                errors.append("generated map requires an identity Habitat X/Z planar alignment")

            pose_floor = _finite_float(pose_payload, "floor_y_m") if pose_payload else None
            checks["alignment_ground_height"] = bool(
                pose_floor is not None
                and values["ground_y_m"] is not None
                and math.isclose(float(values["ground_y_m"]), pose_floor, rel_tol=0.0, abs_tol=1e-6)
            )
            if not checks["alignment_ground_height"]:
                errors.append("alignment ground_y_m does not match suggested_init_pose floor_y_m")

            pose_x = _finite_float(pose_payload, "x") if pose_payload else None
            pose_y = _finite_float(pose_payload, "y") if pose_payload else None
            rl_positions = alignment.get("rl_initial_positions")
            first_rl = rl_positions[0] if isinstance(rl_positions, list) and rl_positions else None
            rl_positions_valid = isinstance(rl_positions, list) and bool(rl_positions)
            free_rl_count = 0
            if rl_positions_valid and loaded_map is not None:
                for position in rl_positions:
                    if not isinstance(position, (list, tuple)) or len(position) < 2:
                        rl_positions_valid = False
                        continue
                    try:
                        robot_x, robot_y = float(position[0]), float(position[1])
                    except (TypeError, ValueError):
                        rl_positions_valid = False
                        continue
                    if not (math.isfinite(robot_x) and math.isfinite(robot_y)):
                        rl_positions_valid = False
                        continue
                    robot_gx, robot_gy = loaded_map.world_to_grid(robot_x, robot_y)
                    on_free = (
                        0 <= robot_gx < loaded_map.width
                        and 0 <= robot_gy < loaded_map.height
                        and int(loaded_map.grid[robot_gy, robot_gx]) == 0
                    )
                    free_rl_count += int(on_free)
                    rl_positions_valid = rl_positions_valid and on_free
            metrics["alignment_rl_initial_position_count"] = len(rl_positions) if isinstance(rl_positions, list) else 0
            metrics["alignment_rl_initial_positions_on_free_count"] = free_rl_count
            checks["alignment_initial_pose"] = bool(
                pose_x is not None
                and pose_y is not None
                and rl_positions_valid
                and isinstance(first_rl, (list, tuple))
                and len(first_rl) >= 2
                and math.isclose(float(first_rl[0]), pose_x, rel_tol=0.0, abs_tol=1e-6)
                and math.isclose(float(first_rl[1]), pose_y, rel_tol=0.0, abs_tol=1e-6)
            )
            if not checks["alignment_initial_pose"]:
                errors.append("alignment RL poses must be free and start at the suggested initial pose")
        except Exception as exc:
            errors.append(f"failed to load/audit alignment: {type(exc).__name__}: {exc}")

    sim_config_path = out_dir / "sim_config.yaml"
    if sim_config_path.is_file():
        try:
            sim_config = yaml.safe_load(sim_config_path.read_text(encoding="utf-8")) or {}
            checks["sim_config_mapping"] = bool(
                isinstance(sim_config, dict)
                and isinstance(sim_config.get("battery"), dict)
                and isinstance(sim_config.get("communication"), dict)
            )
            if not checks["sim_config_mapping"]:
                errors.append("sim_config.yaml must contain battery and communication mappings")
        except Exception as exc:
            errors.append(f"failed to load/audit sim config: {type(exc).__name__}: {exc}")

    return {
        "schema_version": MAP_BUNDLE_QA_SCHEMA,
        "passed": not errors and all(checks.values()),
        "output_dir": str(out_dir),
        "checks": checks,
        "metrics": metrics,
        "artifacts": artifacts,
        "errors": errors,
    }
