"""Leakage-safe floorplan pretraining for the geometry completion branch.

The runtime model receives a causal partial occupancy map.  This module turns
complete ROS map-server floorplans into the same ``[N,M,7,80,80]`` protocol:
two robot starts, three frontier candidates, pooled known-free/occupied/
unknown fields and a pair-specific path tube.  Complete-map occupancy is used
only after the input panel has been built, as a hidden-bin label.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy import ndimage

from graph_scorer.spatial_d4 import apply_spatial_d4
from graph_scorer.training.spatial_completion_losses import (
    binary_auprc,
    binary_pairwise_rank_loss,
    expected_calibration_error,
)


FLOORPLAN_PRETRAINING_SCHEMA = "floorplan_geometry_pretraining.v1"


class PanelSynthesisError(ValueError):
    """Expected inability to form a valid causal panel from one floorplan.

    Callers may exclude this specific map/draw while preserving the failure in
    provenance.  Configuration errors, missing dependencies and model/runtime
    failures deliberately use other exception types and must fail fast.
    """


@dataclass(frozen=True)
class FloorplanRecord:
    """One complete floor map and its ROS occupancy interpretation."""

    map_yaml: Path
    image_path: Path
    scene_id: str
    resolution_m: float
    occupied: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class FloorplanPanel:
    """One causal two-robot/three-frontier completion example."""

    geometry_patch: torch.Tensor
    unknown_mask: torch.Tensor
    hidden_occupied_count: torch.Tensor
    hidden_cell_count: torch.Tensor
    hidden_occupancy_target: torch.Tensor
    hidden_occupancy_binary_target: torch.Tensor
    hidden_supervision_mask: torch.Tensor
    anchors_grid: torch.Tensor
    robot_grids: torch.Tensor
    scan_poses_grid: torch.Tensor
    partial_hard_map: torch.Tensor
    input_known_native: torch.Tensor
    input_unknown_native: torch.Tensor

    def to(self, device: torch.device) -> "FloorplanPanel":
        values = {
            name: getattr(self, name).to(device=device)
            for name in self.__dataclass_fields__
        }
        return FloorplanPanel(**values)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pgm_token(data: bytes, offset: int) -> Tuple[bytes, int]:
    size = len(data)
    while offset < size:
        if data[offset] == ord("#"):
            newline = data.find(b"\n", offset)
            if newline < 0:
                raise ValueError("unterminated PGM comment")
            offset = newline + 1
        elif chr(data[offset]).isspace():
            offset += 1
        else:
            break
    start = offset
    while offset < size and not chr(data[offset]).isspace() and data[offset] != ord("#"):
        offset += 1
    if offset == start:
        raise ValueError("truncated PGM header")
    return data[start:offset], offset


def load_pgm(path: Path) -> np.ndarray:
    """Read an 8-bit binary PGM without adding Pillow as a dependency."""

    data = path.read_bytes()
    magic, offset = _pgm_token(data, 0)
    width_raw, offset = _pgm_token(data, offset)
    height_raw, offset = _pgm_token(data, offset)
    max_raw, offset = _pgm_token(data, offset)
    if magic != b"P5":
        raise ValueError(f"{path} is not a binary P5 PGM")
    width, height, maximum = int(width_raw), int(height_raw), int(max_raw)
    if width <= 0 or height <= 0 or maximum != 255:
        raise ValueError(f"{path} has an unsupported PGM header")
    if offset >= len(data) or not chr(data[offset]).isspace():
        raise ValueError(f"{path} has no raster separator")
    if data[offset : offset + 2] == b"\r\n":
        offset += 2
    else:
        offset += 1
    expected = width * height
    payload = data[offset : offset + expected]
    if len(payload) != expected:
        raise ValueError(f"{path} has a truncated PGM raster")
    return np.frombuffer(payload, dtype=np.uint8).reshape(height, width).copy()


def load_floorplan(map_yaml: Path) -> FloorplanRecord:
    path = map_yaml.expanduser().resolve()
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} must contain a YAML mapping")
    image_value = payload.get("image", "map.pgm")
    image_path = (path.parent / str(image_value)).resolve()
    resolution = float(payload.get("resolution", 0.0))
    occupied_threshold = float(payload.get("occupied_thresh", 0.65))
    free_threshold = float(payload.get("free_thresh", 0.196))
    negate = int(payload.get("negate", 0))
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError(f"{path} has an invalid resolution")
    if not 0.0 <= free_threshold < occupied_threshold <= 1.0:
        raise ValueError(f"{path} has invalid occupancy thresholds")
    if negate not in (0, 1):
        raise ValueError(f"{path} negate must be zero or one")
    pixels = load_pgm(image_path)
    probability = (
        pixels.astype(np.float32) / 255.0
        if negate
        else (255.0 - pixels.astype(np.float32)) / 255.0
    )
    occupied = probability > occupied_threshold
    free = probability < free_threshold
    valid = occupied | free
    if int(free.sum()) < 32 or int(occupied.sum()) < 32:
        raise ValueError(f"{path} has insufficient free/occupied support")
    return FloorplanRecord(
        map_yaml=path,
        image_path=image_path,
        scene_id=path.parent.name,
        resolution_m=resolution,
        occupied=occupied,
        valid=valid,
    )


def discover_floorplans(roots: Sequence[Path]) -> List[Path]:
    discovered: Dict[str, Path] = {}
    for raw_root in roots:
        root = raw_root.expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in root.rglob("map.yaml"):
            resolved = path.resolve()
            discovered[str(resolved)] = resolved
    if not discovered:
        raise ValueError("no map.yaml files were found")
    return [discovered[key] for key in sorted(discovered)]


_HM3D_SCENE_RE = re.compile(r"hm3d_\d{5}_([A-Za-z0-9]+)_auto")
_MP3D_SCENE_RE = re.compile(
    r"mp3d_([A-Za-z0-9]+?)(?:_floor\d+)?_auto"
)


def canonical_floorplan_group_id(value: object) -> str:
    """Normalize aliases to a building-level, cross-machine group ID."""

    text = str(value)
    hm3d = _HM3D_SCENE_RE.search(text)
    if hm3d is not None:
        return f"hm3d:{hm3d.group(1)}"
    mp3d = _MP3D_SCENE_RE.search(text)
    if mp3d is not None:
        return f"mp3d:{mp3d.group(1)}"
    if re.fullmatch(r"(?:hm3d|mp3d):[A-Za-z0-9]+", text):
        return text
    raise ValueError(f"cannot canonicalize floorplan scene reference {text!r}")


def is_legacy_mixed_mp3d(path: Path) -> bool:
    """Identify the four old non-floor MP3D maps mixed into the HM3D root."""

    name = path.parent.name
    return name.startswith("mp3d_") and "_floor" not in name


def deduplicate_floorplans(
    paths: Sequence[Path],
) -> Tuple[List[Path], Dict[str, List[str]]]:
    """Remove byte-identical YAML+PGM floors without changing group splits."""

    by_content: Dict[str, List[Path]] = {}
    for path in sorted(paths):
        yaml_payload = path.read_bytes()
        parsed = yaml.safe_load(yaml_payload)
        if not isinstance(parsed, Mapping):
            raise ValueError(f"{path} must contain a YAML mapping")
        image_path = path.parent / str(parsed.get("image", "map.pgm"))
        digest = hashlib.sha256()
        digest.update(yaml_payload)
        digest.update(b"\0")
        digest.update(image_path.read_bytes())
        by_content.setdefault(digest.hexdigest(), []).append(path)
    canonical = []
    aliases: Dict[str, List[str]] = {}
    for content_hash, members in sorted(by_content.items()):
        groups = {canonical_floorplan_group_id(member.parent.name) for member in members}
        if len(groups) != 1:
            raise RuntimeError(
                "byte-identical floorplans cross building groups: "
                f"{sorted(str(member) for member in members)}"
            )
        selected = sorted(members)[0]
        canonical.append(selected)
        if len(members) > 1:
            aliases[content_hash] = [str(member) for member in sorted(members)]
    return sorted(canonical), aliases


def read_excluded_scene_ids(path: Optional[Path]) -> Tuple[str, ...]:
    if path is None:
        return ()
    scene_ids = set()
    for raw_line in path.expanduser().read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        scene_ids.add(canonical_floorplan_group_id(line))
    return tuple(sorted(scene_ids))


def split_floorplans(
    paths: Sequence[Path],
    *,
    excluded_scene_ids: Iterable[str] = (),
    validation_fraction: float = 0.1,
    seed: int = 1,
    namespace: str = "floorplan_completion_v1_split_seed{seed}",
) -> Tuple[List[Path], List[Path], List[Path]]:
    fraction = float(validation_fraction)
    if not 0.0 < fraction < 1.0:
        raise ValueError("validation_fraction must be in (0,1)")
    namespace_template = str(namespace).strip()
    split_namespace = (
        namespace_template.format(seed=int(seed))
        if "{seed}" in namespace_template
        else f"{namespace_template}|split_seed={int(seed)}"
    )
    if not split_namespace:
        raise ValueError("split namespace must be non-empty")
    excluded_groups = {
        canonical_floorplan_group_id(value) for value in excluded_scene_ids
    }
    grouped: Dict[str, List[Path]] = {}
    for path in sorted(paths):
        grouped.setdefault(canonical_floorplan_group_id(path.parent.name), []).append(path)
    excluded_group_paths = {
        group for group in grouped if group in excluded_groups
    }
    eligible_groups = sorted(set(grouped) - excluded_group_paths)
    if len(eligible_groups) < 2:
        raise ValueError("at least two eligible floorplan groups are required")
    validation_groups = set()
    for dataset in sorted({group.split(":", 1)[0] for group in eligible_groups}):
        stratum = [group for group in eligible_groups if group.startswith(dataset + ":")]
        ordered = sorted(
            stratum,
            key=lambda group: hashlib.sha256(
                f"{split_namespace}|{group}".encode("utf-8")
            ).digest(),
        )
        count = min(
            len(ordered) - 1,
            max(1, int(math.ceil(len(ordered) * fraction))),
        )
        validation_groups.update(ordered[:count])
    training_groups = set(eligible_groups) - validation_groups
    training = sorted(path for group in training_groups for path in grouped[group])
    validation = sorted(path for group in validation_groups for path in grouped[group])
    excluded = sorted(path for group in excluded_group_paths for path in grouped[group])
    if (
        {canonical_floorplan_group_id(path.parent.name) for path in training}
        & {canonical_floorplan_group_id(path.parent.name) for path in validation}
    ):
        raise RuntimeError("a building group crossed the floorplan split")
    return training, validation, excluded


def stable_draw_seed(seed: int, scene_id: str, draw_index: int, epoch: int = 0) -> int:
    value = f"{int(seed)}|{scene_id}|{int(draw_index)}|{int(epoch)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little")


_NEIGHBORS_8 = tuple(
    (dy, dx)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if not (dy == 0 and dx == 0)
)


def _ensure_production_simulation_package() -> None:
    try:
        import st_entrygraph_lite  # noqa: F401
        return
    except ModuleNotFoundError:
        simulation_python = (
            Path(__file__).resolve().parents[3]
            / "simulation_habitat"
            / "python"
        )
        if not simulation_python.is_dir():
            raise RuntimeError(
                "the production st_entrygraph_lite package is unavailable"
            )
        sys.path.insert(0, str(simulation_python))


def _lidar_update(
    hard_map: np.ndarray,
    *,
    occupied: np.ndarray,
    valid: np.ndarray,
    pose_yx_yaw: Tuple[int, int, float],
    num_beams: int,
    maximum_range_m: float,
    resolution_m: float,
    fov_rad: float = 2.0 * math.pi,
) -> None:
    """Apply the Lite runtime's free-ray/first-hit occupancy contract."""

    _ensure_production_simulation_package()
    from st_entrygraph_lite.grid import (
        OccupancyGridState,
        make_lidar_rays,
        update_from_lidar_rays,
    )

    y, x, yaw = pose_yx_yaw
    resolution = float(resolution_m)
    state = OccupancyGridState(
        resolution=resolution,
        origin_xy=(0.0, 0.0),
        grid=hard_map,
    )
    pose = (
        (float(x) + 0.5) * resolution,
        (float(y) + 0.5) * resolution,
        float(yaw),
    )
    angles = np.linspace(
        -float(fov_rad) / 2.0,
        float(fov_rad) / 2.0,
        int(num_beams),
    ).astype(np.float32)
    rays = make_lidar_rays(state, pose, angles, float(maximum_range_m))
    # Ambiguous/invalid cells are physical blockers.  The archived floorplans
    # are binary, but this keeps the behavior fail-closed for future maps.
    ground_truth = np.where(valid & ~occupied, 0, 1).astype(np.int8)
    update_from_lidar_rays(state, ground_truth, rays)


def _production_frontier_representatives(
    hard_map: np.ndarray,
    *,
    resolution_m: float,
    minimum_cluster_size: int = 5,
    segment_length_m: float = 3.0,
    standoff_distance_m: float = 0.30,
    minimum_spacing_m: float = 1.5,
) -> np.ndarray:
    """Call the exact Lite frontier extractor used by the v3 realism profile."""

    _ensure_production_simulation_package()
    from st_entrygraph_lite.frontier import find_frontier_clusters

    resolution = float(resolution_m)

    def grid_to_world(gx: int, gy: int) -> Tuple[float, float]:
        return (gx + 0.5) * resolution, (gy + 0.5) * resolution

    target_cluster_size = max(
        int(minimum_cluster_size),
        int(round(float(segment_length_m) / resolution)),
    )
    arguments = {
        "grid_to_world": grid_to_world,
        "max_cluster_size": target_cluster_size,
        "representative_mode": "medoid_standoff",
        "standoff_distance_m": float(standoff_distance_m),
        "resolution_m": resolution,
        "min_spacing_m": float(minimum_spacing_m),
    }
    clusters = find_frontier_clusters(
        hard_map,
        min_cluster_size=int(minimum_cluster_size),
        **arguments,
    )
    if not clusters:
        # This is the production profile's explicitly configured fallback.
        clusters = find_frontier_clusters(
            hard_map,
            min_cluster_size=1,
            **arguments,
        )
    points = []
    for cluster in clusters:
        world_x, world_y = cluster.centroid_xy
        grid_x = int(round(float(world_x) / resolution - 0.5))
        grid_y = int(round(float(world_y) / resolution - 0.5))
        if hard_map[grid_y, grid_x] != 0:
            raise RuntimeError("production frontier representative is not known free")
        points.append((grid_y, grid_x))
    return np.asarray(points, dtype=np.int64).reshape(-1, 2)


def _path_coordinates(
    traversable: np.ndarray,
    start_yx: Tuple[int, int],
    goal_yx: Tuple[int, int],
    *,
    resolution_m: float,
) -> np.ndarray:
    from graph_scorer.grid_planner import fast_astar_on_grid

    planning_grid = np.where(traversable, 0, 1).astype(np.int8)
    plan = fast_astar_on_grid(
        planning_grid,
        (int(start_yx[1]), int(start_yx[0])),
        (int(goal_yx[1]), int(goal_yx[0])),
        float(resolution_m),
    )
    if plan is None or not plan.path:
        raise ValueError("partial-map frontier is unreachable")
    path_xy = np.asarray(plan.path, dtype=np.int64).reshape(-1, 2)
    return path_xy[:, [1, 0]]


def _production_path_horizon(
    route_yx: np.ndarray,
    *,
    resolution_m: float,
    execution_horizon_m: float,
    scan_spacing_m: float,
) -> Tuple[np.ndarray, np.ndarray]:
    from graph_scorer.consequence_features import _path_samples_at_spacing

    route_xy = np.asarray(route_yx, dtype=np.int64)[:, [1, 0]]
    samples_xy, prefix_xy, _, _ = _path_samples_at_spacing(
        route_xy,
        float(resolution_m),
        float(execution_horizon_m),
        float(scan_spacing_m),
    )
    if samples_xy.size == 0 or prefix_xy.size == 0:
        raise ValueError("execution horizon produced an empty path prefix")
    return samples_xy[:, [1, 0]], prefix_xy[:, [1, 0]]


def _diverse_points(points_yx: np.ndarray, count: int, rng: random.Random) -> np.ndarray:
    if len(points_yx) < count:
        raise ValueError("insufficient points")
    first = rng.randrange(len(points_yx))
    selected = [points_yx[first]]
    minimum_distance = np.full(len(points_yx), np.inf, dtype=np.float64)
    for _ in range(1, count):
        delta = points_yx.astype(np.float64) - selected[-1].astype(np.float64)
        minimum_distance = np.minimum(minimum_distance, np.square(delta).sum(axis=1))
        selected_mask = np.zeros(len(points_yx), dtype=bool)
        for value in selected:
            selected_mask |= np.all(points_yx == value, axis=1)
        minimum_distance[selected_mask] = -1.0
        selected.append(points_yx[int(np.argmax(minimum_distance))])
    return np.stack(selected, axis=0)


def _crop_pool(
    value: np.ndarray,
    origin_xy: Tuple[int, int],
    patch_size: int,
    pooling_scale: int,
    *,
    mode: str,
) -> np.ndarray:
    span = patch_size * pooling_scale
    crop = np.zeros((span, span), dtype=np.float32)
    x0, y0 = origin_xy
    height, width = value.shape
    source_x0, source_y0 = max(x0, 0), max(y0, 0)
    source_x1, source_y1 = min(x0 + span, width), min(y0 + span, height)
    if source_x1 > source_x0 and source_y1 > source_y0:
        destination_x0, destination_y0 = source_x0 - x0, source_y0 - y0
        crop[
            destination_y0 : destination_y0 + source_y1 - source_y0,
            destination_x0 : destination_x0 + source_x1 - source_x0,
        ] = value[source_y0:source_y1, source_x0:source_x1]
    blocks = crop.reshape(patch_size, pooling_scale, patch_size, pooling_scale)
    if mode == "mean":
        return blocks.mean(axis=(1, 3))
    if mode == "sum":
        return blocks.sum(axis=(1, 3))
    if mode == "max":
        return blocks.max(axis=(1, 3))
    raise ValueError(f"unknown pooling mode {mode}")


def make_floorplan_panel(
    record: FloorplanRecord,
    *,
    seed: int,
    patch_size: int = 80,
    patch_resolution_m: float = 0.5,
    num_robots: int = 2,
    num_frontiers: int = 3,
    lidar_num_beams: int = 360,
    lidar_fov_rad: float = math.radians(216.0),
    lidar_max_range_m: float = 8.0,
    minimum_exploration_steps: int = 0,
    maximum_exploration_steps: int = 4,
    exploration_motion_cap_m: float = 5.0,
    execution_horizon_m: float = 25.0,
    path_scan_spacing_m: float = 1.0,
    footprint_radius_m: float = 0.2,
    frontier_minimum_cluster_size: int = 5,
    frontier_segment_length_m: float = 3.0,
    frontier_standoff_distance_m: float = 0.30,
    frontier_minimum_spacing_m: float = 1.5,
    maximum_attempts: int = 24,
    d4_transform: int = 0,
) -> FloorplanPanel:
    """Synthesize a raycast-causal panel while keeping truth label-only.

    Ground truth is consumed by two narrowly scoped physical operations only:
    selecting collision-free initial poses and simulating lidar ray hits.  All
    exploration targets, frontier candidates and pair paths read the partial
    hard map that existed at that step.
    """

    ratio = float(patch_resolution_m) / float(record.resolution_m)
    pooling_scale = int(round(ratio))
    if pooling_scale <= 0 or not math.isclose(ratio, pooling_scale, abs_tol=1.0e-6):
        raise ValueError("patch resolution must be an integer multiple of map resolution")
    if patch_size <= 0 or num_robots <= 0 or num_frontiers <= 0:
        raise ValueError("panel dimensions must be positive")
    if lidar_num_beams < 8:
        raise ValueError("lidar_num_beams must be at least eight")
    if not math.isfinite(lidar_fov_rad) or not 0.0 < lidar_fov_rad <= 2.0 * math.pi:
        raise ValueError("lidar_fov_rad must be in (0,2pi]")
    if not math.isfinite(lidar_max_range_m) or lidar_max_range_m <= 0.0:
        raise ValueError("lidar_max_range_m must be finite and positive")
    if minimum_exploration_steps < 0 or maximum_exploration_steps < minimum_exploration_steps:
        raise ValueError("invalid exploration-step range")
    for name, value in (
        ("exploration_motion_cap_m", exploration_motion_cap_m),
        ("execution_horizon_m", execution_horizon_m),
        ("path_scan_spacing_m", path_scan_spacing_m),
        ("frontier_segment_length_m", frontier_segment_length_m),
        ("frontier_minimum_spacing_m", frontier_minimum_spacing_m),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if frontier_minimum_cluster_size <= 0 or frontier_standoff_distance_m < 0.0:
        raise ValueError("invalid frontier profile")
    free = record.valid & ~record.occupied
    clearance_cells = max(1, int(math.ceil(footprint_radius_m / record.resolution_m)))
    footprint = ndimage.generate_binary_structure(2, 2)
    clear_free = ndimage.binary_erosion(free, structure=footprint, iterations=clearance_cells)
    labels, component_count = ndimage.label(
        clear_free, structure=np.ones((3, 3), dtype=np.uint8)
    )
    components = []
    for index in range(1, component_count + 1):
        points = np.argwhere(labels == index)
        if len(points) >= max(32, num_frontiers * 4):
            components.append(points)
    if not components:
        raise PanelSynthesisError(
            f"{record.scene_id} has no usable free-space component"
        )

    rng = random.Random(int(seed))
    known_free = known_occupied = frontier_points = robot_points = None
    hard_map: Optional[np.ndarray] = None
    anchors_xy: Optional[np.ndarray] = None
    scan_history: Optional[List[Tuple[int, int, float]]] = None
    path_masks: Optional[List[List[np.ndarray]]] = None
    for _ in range(int(maximum_attempts)):
        component = max(components, key=len)
        selected_robots = _diverse_points(component, num_robots, rng)
        candidate_hard_map = np.full(record.occupied.shape, -1, dtype=np.int8)
        robot_yx = selected_robots.astype(np.int64).copy()
        candidate_scan_history: List[Tuple[int, int, float]] = []
        for robot in robot_yx:
            yaw = rng.uniform(-math.pi, math.pi)
            pose = (int(robot[0]), int(robot[1]), yaw)
            _lidar_update(
                candidate_hard_map,
                occupied=record.occupied,
                valid=record.valid,
                pose_yx_yaw=pose,
                num_beams=lidar_num_beams,
                maximum_range_m=lidar_max_range_m,
                resolution_m=record.resolution_m,
                fov_rad=lidar_fov_rad,
            )
            candidate_scan_history.append(pose)

        exploration_steps = rng.randint(minimum_exploration_steps, maximum_exploration_steps)
        failed = False
        for step_index in range(exploration_steps):
            candidates = _production_frontier_representatives(
                candidate_hard_map,
                resolution_m=record.resolution_m,
                minimum_cluster_size=frontier_minimum_cluster_size,
                segment_length_m=frontier_segment_length_m,
                standoff_distance_m=frontier_standoff_distance_m,
                minimum_spacing_m=frontier_minimum_spacing_m,
            )
            if len(candidates) < num_robots:
                failed = True
                break
            selected = _diverse_points(candidates, num_robots, rng)
            for robot_index, frontier in enumerate(selected):
                start = (int(robot_yx[robot_index, 0]), int(robot_yx[robot_index, 1]))
                try:
                    target_yx = (int(frontier[0]), int(frontier[1]))
                    route = _path_coordinates(
                        candidate_hard_map == 0,
                        start,
                        target_yx,
                        resolution_m=record.resolution_m,
                    )
                    scan_samples, _prefix = _production_path_horizon(
                        route,
                        resolution_m=record.resolution_m,
                        execution_horizon_m=exploration_motion_cap_m,
                        scan_spacing_m=exploration_motion_cap_m,
                    )
                except ValueError:
                    failed = True
                    break
                previous_y, previous_x = start
                for sample in scan_samples:
                    y, x = (int(value) for value in sample)
                    yaw = math.atan2(y - int(previous_y), x - int(previous_x))
                    pose = (y, x, yaw)
                    _lidar_update(
                        candidate_hard_map,
                        occupied=record.occupied,
                        valid=record.valid,
                        pose_yx_yaw=pose,
                        num_beams=lidar_num_beams,
                        maximum_range_m=lidar_max_range_m,
                        resolution_m=record.resolution_m,
                        fov_rad=lidar_fov_rad,
                    )
                    candidate_scan_history.append(pose)
                    previous_y, previous_x = y, x
                robot_yx[robot_index] = scan_samples[-1]
            if failed:
                break
        if failed:
            continue

        candidates = _production_frontier_representatives(
            candidate_hard_map,
            resolution_m=record.resolution_m,
            minimum_cluster_size=frontier_minimum_cluster_size,
            segment_length_m=frontier_segment_length_m,
            standoff_distance_m=frontier_standoff_distance_m,
            minimum_spacing_m=frontier_minimum_spacing_m,
        )
        if len(candidates) < num_frontiers:
            continue
        selected_frontiers = _diverse_points(candidates, num_frontiers, rng)
        selected_paths = []
        selected_anchors_xy = np.full(
            (num_robots, num_frontiers, 2), -1, dtype=np.int64
        )
        try:
            for robot_index, robot in enumerate(robot_yx):
                robot_paths = []
                start = (int(robot[0]), int(robot[1]))
                for frontier_index, frontier in enumerate(selected_frontiers):
                    target_yx = (int(frontier[0]), int(frontier[1]))
                    route = _path_coordinates(
                        candidate_hard_map == 0,
                        start,
                        target_yx,
                        resolution_m=record.resolution_m,
                    )
                    samples, prefix = _production_path_horizon(
                        route,
                        resolution_m=record.resolution_m,
                        execution_horizon_m=execution_horizon_m,
                        scan_spacing_m=path_scan_spacing_m,
                    )
                    path_mask = np.zeros_like(candidate_hard_map, dtype=bool)
                    path_mask[prefix[:, 0], prefix[:, 1]] = True
                    robot_paths.append(path_mask)
                    anchor_y, anchor_x = (int(value) for value in samples[-1])
                    selected_anchors_xy[robot_index, frontier_index] = (
                        anchor_x,
                        anchor_y,
                    )
                selected_paths.append(robot_paths)
        except ValueError:
            continue
        known_free = candidate_hard_map == 0
        known_occupied = candidate_hard_map > 0
        frontier_points = selected_frontiers
        robot_points = robot_yx
        path_masks = selected_paths
        anchors_xy = selected_anchors_xy
        hard_map = candidate_hard_map
        scan_history = candidate_scan_history
        break
    if (
        known_free is None
        or known_occupied is None
        or frontier_points is None
        or robot_points is None
        or path_masks is None
        or hard_map is None
        or scan_history is None
        or anchors_xy is None
    ):
        raise PanelSynthesisError(
            f"could not synthesize a frontier panel for {record.scene_id}"
        )

    input_known = known_free | known_occupied
    # The student only knows the causal hard map.  Masking this channel with
    # the complete floorplan validity footprint would reveal where the source
    # PGM contains unsupported/unknown pixels.  Keep those pixels unknown in
    # the input, while restricting hidden supervision to valid GT cells.
    input_unknown = hard_map < 0
    hidden_valid = input_unknown & record.valid
    hidden_occupied = hidden_valid & record.occupied
    geometry_rows = []
    occupied_rows = []
    hidden_rows = []
    for robot_index in range(num_robots):
        geometry_candidates = []
        occupied_candidates = []
        hidden_candidates = []
        for frontier_index in range(num_frontiers):
            anchor_x, anchor_y = (
                int(value) for value in anchors_xy[robot_index, frontier_index]
            )
            half_span = (patch_size // 2) * pooling_scale
            bin_half = pooling_scale // 2
            origin = (anchor_x - half_span - bin_half, anchor_y - half_span - bin_half)
            known_free_patch = _crop_pool(known_free, origin, patch_size, pooling_scale, mode="mean")
            known_occupied_patch = _crop_pool(known_occupied, origin, patch_size, pooling_scale, mode="mean")
            unknown_patch = _crop_pool(input_unknown, origin, patch_size, pooling_scale, mode="mean")
            path_patch = _crop_pool(
                path_masks[robot_index][frontier_index],
                origin,
                patch_size,
                pooling_scale,
                mode="max",
            )
            geometry_candidates.append(
                np.stack(
                    (
                        known_free_patch,
                        known_occupied_patch,
                        unknown_patch,
                        np.zeros_like(unknown_patch),
                        np.zeros_like(unknown_patch),
                        np.zeros_like(unknown_patch),
                        path_patch,
                    ),
                    axis=0,
                )
            )
            occupied_candidates.append(
                _crop_pool(hidden_occupied, origin, patch_size, pooling_scale, mode="sum")
            )
            hidden_candidates.append(
                _crop_pool(hidden_valid, origin, patch_size, pooling_scale, mode="sum")
            )
        geometry_rows.append(np.stack(geometry_candidates, axis=0))
        occupied_rows.append(np.stack(occupied_candidates, axis=0))
        hidden_rows.append(np.stack(hidden_candidates, axis=0))

    geometry_tensor = torch.from_numpy(np.stack(geometry_rows, axis=0)).to(torch.float32)
    occupied_tensor = torch.from_numpy(np.stack(occupied_rows, axis=0)).to(torch.float32)
    hidden_tensor = torch.from_numpy(np.stack(hidden_rows, axis=0)).to(torch.float32)
    target = torch.where(
        hidden_tensor > 0.0,
        occupied_tensor / hidden_tensor.clamp_min(1.0),
        torch.zeros_like(hidden_tensor),
    )
    supervision = hidden_tensor > 0.0
    transform = int(d4_transform)
    if transform < 0 or transform > 7:
        raise ValueError("d4_transform must be in [0,7]")
    if transform:
        geometry_tensor = apply_spatial_d4(geometry_tensor, transform)
        occupied_tensor = apply_spatial_d4(occupied_tensor, transform)
        hidden_tensor = apply_spatial_d4(hidden_tensor, transform)
        target = apply_spatial_d4(target, transform)
        supervision = apply_spatial_d4(supervision, transform)
    return FloorplanPanel(
        geometry_patch=geometry_tensor,
        unknown_mask=geometry_tensor[:, :, 2:3],
        hidden_occupied_count=occupied_tensor,
        hidden_cell_count=hidden_tensor,
        hidden_occupancy_target=target,
        hidden_occupancy_binary_target=target >= 0.5,
        hidden_supervision_mask=supervision,
        anchors_grid=torch.from_numpy(anchors_xy.copy()),
        robot_grids=torch.from_numpy(np.stack((robot_points[:, 1], robot_points[:, 0]), axis=-1).copy()),
        scan_poses_grid=torch.tensor(scan_history, dtype=torch.float64),
        partial_hard_map=torch.from_numpy(hard_map.copy()),
        input_known_native=torch.from_numpy(input_known.copy()),
        input_unknown_native=torch.from_numpy(input_unknown.copy()),
    )


def completion_occupancy_loss(
    outputs: Mapping[str, torch.Tensor],
    panel: FloorplanPanel,
    *,
    brier_weight: float = 8.0,
    stratified_brier_weight: float = 0.0,
    one_brier_guard_weight: float = 0.0,
    rank_weight: float = 1.0,
    rank_max_per_class: int = 128,
) -> Dict[str, torch.Tensor]:
    deployed_logits = torch.as_tensor(outputs["occupancy_logits"])
    target_shape = tuple(panel.hidden_occupancy_target.shape)
    if (
        deployed_logits.dim() == len(target_shape) + 1
        and int(deployed_logits.shape[-3]) == 1
    ):
        deployed_logits = deployed_logits.squeeze(-3)
    proper_logits = torch.as_tensor(
        outputs.get("occupancy_proper_training_logits", deployed_logits),
        device=deployed_logits.device,
        dtype=deployed_logits.dtype,
    )
    ranking_logits = torch.as_tensor(
        outputs.get("occupancy_ranking_training_logits", deployed_logits),
        device=deployed_logits.device,
        dtype=deployed_logits.dtype,
    )
    if proper_logits.dim() == len(target_shape) + 1 and int(proper_logits.shape[-3]) == 1:
        proper_logits = proper_logits.squeeze(-3)
    if ranking_logits.dim() == len(target_shape) + 1 and int(ranking_logits.shape[-3]) == 1:
        ranking_logits = ranking_logits.squeeze(-3)
    target = panel.hidden_occupancy_target.to(device=deployed_logits.device, dtype=deployed_logits.dtype)
    binary_target = panel.hidden_occupancy_binary_target.to(device=deployed_logits.device)
    mask = panel.hidden_supervision_mask.to(device=deployed_logits.device)
    if tuple(deployed_logits.shape) != tuple(target.shape) or not bool(mask.any()):
        raise ValueError("completion output and non-empty floorplan supervision must align")
    denominator = mask.to(deployed_logits.dtype).sum().clamp_min(1.0)
    bce = (
        F.binary_cross_entropy_with_logits(proper_logits, target, reduction="none")
        * mask.to(deployed_logits.dtype)
    ).sum() / denominator
    probability = torch.sigmoid(proper_logits)
    brier = (
        (probability - target).square() * mask.to(probability.dtype)
    ).sum() / denominator
    stratified_brier_terms = []
    for stratum_mask in (
        mask & (target == 0.0),
        mask & (target > 0.0) & (target < 1.0),
        mask & (target == 1.0),
    ):
        if bool(stratum_mask.any()):
            stratified_brier_terms.append(
                (probability[stratum_mask] - target[stratum_mask]).square().mean()
            )
    stratified_brier = (
        torch.stack(stratified_brier_terms).mean()
        if stratified_brier_terms
        else proper_logits.sum() * 0.0
    )
    one_mask = mask & (target == 1.0)
    one_brier_guard = (
        (probability[one_mask] - target[one_mask]).square().mean()
        if bool(one_mask.any())
        else proper_logits.sum() * 0.0
    )
    rank = binary_pairwise_rank_loss(
        ranking_logits,
        binary_target,
        mask,
        max_per_class=int(rank_max_per_class),
    )
    loss = (
        bce
        + float(brier_weight) * brier
        + float(stratified_brier_weight) * stratified_brier
        + float(one_brier_guard_weight) * one_brier_guard
        + float(rank_weight) * rank
    )
    return {
        "loss": loss,
        "occupancy_bin_bce": bce,
        "occupancy_brier": brier,
        "occupancy_stratified_brier": stratified_brier,
        "occupancy_one_brier_guard": one_brier_guard,
        "occupancy_binary_rank": rank,
        "occupancy_probability": torch.sigmoid(deployed_logits),
    }


def occupancy_metrics(
    probabilities: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    binary_targets: Sequence[torch.Tensor],
    masks: Sequence[torch.Tensor],
) -> Dict[str, float]:
    if not probabilities:
        raise ValueError("at least one evaluated panel is required")
    probability = torch.cat([value.detach().cpu().reshape(-1) for value in probabilities])
    target = torch.cat([value.detach().cpu().reshape(-1) for value in targets]).to(probability.dtype)
    binary = torch.cat([value.detach().cpu().reshape(-1) for value in binary_targets]).to(torch.bool)
    mask = torch.cat([value.detach().cpu().reshape(-1) for value in masks]).to(torch.bool)
    if not bool(mask.any()):
        raise ValueError("evaluation contains no supervised bins")
    selected_probability = probability[mask]
    selected_target = target[mask]
    strata = {
        "zero": selected_target == 0.0,
        "fractional": (selected_target > 0.0) & (selected_target < 1.0),
        "one": selected_target == 1.0,
    }
    result = {
        "brier": float((selected_probability - selected_target).square().mean().item()),
        "auprc": float(binary_auprc(probability, binary, mask).item()),
        "ece": float(expected_calibration_error(probability, target, mask).item()),
        "supervised_bins": int(mask.sum().item()),
        "positive_bins": int((binary & mask).sum().item()),
    }
    for name, stratum in strata.items():
        result[f"{name}_bins"] = int(stratum.sum().item())
        result[f"{name}_fraction"] = float(stratum.to(torch.float32).mean().item())
        result[f"{name}_brier"] = (
            float((selected_probability[stratum] - selected_target[stratum]).square().mean().item())
            if bool(stratum.any())
            else 0.0
        )
    return result


__all__ = [
    "FLOORPLAN_PRETRAINING_SCHEMA",
    "PanelSynthesisError",
    "FloorplanPanel",
    "FloorplanRecord",
    "completion_occupancy_loss",
    "discover_floorplans",
    "load_floorplan",
    "load_pgm",
    "make_floorplan_panel",
    "occupancy_metrics",
    "read_excluded_scene_ids",
    "sha256_file",
    "split_floorplans",
    "stable_draw_seed",
]
