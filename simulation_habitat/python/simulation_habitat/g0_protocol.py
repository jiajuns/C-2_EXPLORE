"""Pure, JSON-serializable audits for the deadline-scope G0 protocol gate.

The helpers in this module deliberately do not import Habitat.  Collection,
IPC and offline audit code can therefore share exactly the same definitions
for motion horizon, causal visual provenance and the camera--lidar observation
gap.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np


EXECUTION_HORIZON_SCHEMA = "g0.execution_horizon.v1"
VISUAL_FRAME_PROVENANCE_SCHEMA = "g0.visual_frame_provenance.v1"
CAMERA_LIDAR_GAP_SCHEMA = "g0.camera_lidar_gap.v1"
CAMERA_VISIBLE_UNION_SCHEMA = "g0.camera_visible_depth_union.v1"
SEMANTIC_SOURCES = frozenset(
    {"none", "segformer", "habitat_gt_g4_oracle"}
)


EXECUTION_HORIZON_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "schema",
        "per_repeat_motion_budget_m",
        "repeat_count",
        "actual_execution_horizon_m",
        "declared_execution_horizon_m",
        "declared_matches_actual",
    ],
    "properties": {
        "schema": {"const": EXECUTION_HORIZON_SCHEMA},
        "per_repeat_motion_budget_m": {"type": "number", "exclusiveMinimum": 0},
        "repeat_count": {"type": "integer", "minimum": 1},
        "actual_execution_horizon_m": {"type": "number", "exclusiveMinimum": 0},
        "declared_execution_horizon_m": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0,
        },
        "scan_spacing_m": {"type": ["number", "null"], "exclusiveMinimum": 0},
        "declared_matches_actual": {"type": ["boolean", "null"]},
    },
}


VISUAL_FRAME_PROVENANCE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "schema",
        "capture_time_s",
        "server_arrival_time_s",
        "decision_time_s",
        "source",
        "branch_phase",
        "candidate_triggered",
        "contains_branch_after",
        "contains_hidden_truth",
    ],
    "properties": {
        "schema": {"const": VISUAL_FRAME_PROVENANCE_SCHEMA},
        "capture_time_s": {"type": "number"},
        "server_arrival_time_s": {"type": "number"},
        "decision_time_s": {"type": "number"},
        "source": {"const": "natural_motion_history"},
        "branch_phase": {"const": "pre_decision"},
        "candidate_triggered": {"const": False},
        "contains_branch_after": {"const": False},
        "contains_hidden_truth": {"const": False},
    },
}


CAMERA_LIDAR_GAP_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "schema",
        "scene",
        "decision_step",
        "map_resolution_m",
        "valid_floor_cell_count",
        "camera_visible_cell_count",
        "lidar_explored_cell_count",
        "camera_only_cell_count",
        "camera_only_area_m2",
        "camera_only_fraction_of_camera_visible",
        "camera_only_fraction_of_valid_floor",
        "evidence_only",
    ],
    "properties": {
        "schema": {"const": CAMERA_LIDAR_GAP_SCHEMA},
        "scene": {"type": "string", "minLength": 1},
        "decision_step": {"type": "integer", "minimum": 0},
        "map_resolution_m": {"type": "number", "exclusiveMinimum": 0},
        "camera_only_area_m2": {"type": "number", "minimum": 0},
        "camera_only_fraction_of_camera_visible": {
            "type": ["number", "null"],
            "minimum": 0,
            "maximum": 1,
        },
        "camera_only_fraction_of_valid_floor": {
            "type": ["number", "null"],
            "minimum": 0,
            "maximum": 1,
        },
        "evidence_only": {"const": True},
    },
}


def _finite_positive(name: str, value: Any) -> float:
    resolved = float(value)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and > 0")
    return resolved


def _finite_time(name: str, value: Any) -> float:
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    return resolved


def _json_ready(value: Any) -> Any:
    """Convert protocol/provenance values to deterministic JSON primitives."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        _json_ready(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_execution_horizon_provenance(
    *,
    per_repeat_motion_budget_m: float,
    repeat_count: int,
    declared_execution_horizon_m: Optional[float] = None,
    scan_spacing_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Build authoritative motion-horizon provenance from environment limits.

    ``scan_spacing_m`` is intentionally a separate field.  A 1 m path sampling
    interval is not a 1 m simulator motion budget and must never be multiplied
    by the repeat count to declare the branch execution horizon.
    """

    per_repeat = _finite_positive(
        "per_repeat_motion_budget_m", per_repeat_motion_budget_m
    )
    repeats = int(repeat_count)
    if repeats < 1:
        raise ValueError("repeat_count must be >= 1")
    actual = float(per_repeat * repeats)
    declared = (
        None
        if declared_execution_horizon_m is None
        else _finite_positive(
            "declared_execution_horizon_m", declared_execution_horizon_m
        )
    )
    spacing = (
        None
        if scan_spacing_m is None
        else _finite_positive("scan_spacing_m", scan_spacing_m)
    )
    matches = (
        None
        if declared is None
        else bool(math.isclose(declared, actual, rel_tol=1.0e-9, abs_tol=1.0e-9))
    )
    return {
        "schema": EXECUTION_HORIZON_SCHEMA,
        "source": "environment_motion_cap",
        "per_repeat_motion_budget_m": per_repeat,
        "repeat_count": repeats,
        "actual_execution_horizon_m": actual,
        "declared_execution_horizon_m": declared,
        "scan_spacing_m": spacing,
        "declared_matches_actual": matches,
    }


def validate_execution_horizon_provenance(
    record: Mapping[str, Any],
    *,
    require_declared_match: bool = True,
) -> Dict[str, Any]:
    """Validate a horizon record and fail closed on the historical 5 m/25 m drift."""

    if record.get("schema") != EXECUTION_HORIZON_SCHEMA:
        raise ValueError("unsupported execution-horizon schema")
    rebuilt = build_execution_horizon_provenance(
        per_repeat_motion_budget_m=record.get("per_repeat_motion_budget_m"),
        repeat_count=int(record.get("repeat_count", 0)),
        declared_execution_horizon_m=record.get("declared_execution_horizon_m"),
        scan_spacing_m=record.get("scan_spacing_m"),
    )
    stored_actual = _finite_positive(
        "actual_execution_horizon_m", record.get("actual_execution_horizon_m")
    )
    if not math.isclose(
        stored_actual,
        rebuilt["actual_execution_horizon_m"],
        rel_tol=1.0e-9,
        abs_tol=1.0e-9,
    ):
        raise ValueError("actual_execution_horizon_m is not reproducible")
    if record.get("declared_matches_actual") is not rebuilt["declared_matches_actual"]:
        raise ValueError("declared_matches_actual is inconsistent")
    if require_declared_match and rebuilt["declared_matches_actual"] is not True:
        raise ValueError(
            "declared execution horizon does not match the environment motion budget"
        )
    return rebuilt


def build_visual_frame_provenance(
    *,
    capture_time_s: float,
    server_arrival_time_s: float,
    decision_time_s: float,
    frame_id: Optional[str] = None,
    source: str = "natural_motion_history",
    branch_phase: str = "pre_decision",
    candidate_triggered: bool = False,
    contains_branch_after: bool = False,
    contains_hidden_truth: bool = False,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "schema": VISUAL_FRAME_PROVENANCE_SCHEMA,
        "capture_time_s": _finite_time("capture_time_s", capture_time_s),
        "server_arrival_time_s": _finite_time(
            "server_arrival_time_s", server_arrival_time_s
        ),
        "decision_time_s": _finite_time("decision_time_s", decision_time_s),
        "source": str(source),
        "branch_phase": str(branch_phase),
        "candidate_triggered": bool(candidate_triggered),
        "contains_branch_after": bool(contains_branch_after),
        "contains_hidden_truth": bool(contains_hidden_truth),
    }
    if frame_id is not None:
        record["frame_id"] = str(frame_id)
    return validate_visual_frame_provenance(record)


def validate_visual_frame_provenance(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Reject post-decision, candidate-triggered, branch-after or hidden inputs."""

    if record.get("schema") != VISUAL_FRAME_PROVENANCE_SCHEMA:
        raise ValueError("unsupported visual-frame provenance schema")
    capture = _finite_time("capture_time_s", record.get("capture_time_s"))
    arrival = _finite_time(
        "server_arrival_time_s", record.get("server_arrival_time_s")
    )
    decision = _finite_time("decision_time_s", record.get("decision_time_s"))
    if capture > arrival + 1.0e-9:
        raise ValueError("visual frame arrives before it was captured")
    if arrival > decision + 1.0e-9:
        raise ValueError("visual frame was not available at decision time")
    if str(record.get("source")) != "natural_motion_history":
        raise ValueError("student visual input must come from natural motion history")
    if str(record.get("branch_phase")) != "pre_decision":
        raise ValueError("student visual input must be pre-decision")
    if bool(record.get("candidate_triggered", False)):
        raise ValueError("candidate-triggered/free-view rendering is forbidden")
    if bool(record.get("contains_branch_after", False)):
        raise ValueError("branch-after visual input is forbidden")
    if bool(record.get("contains_hidden_truth", False)):
        raise ValueError("hidden ground truth is forbidden in student input")
    return dict(record)


def validate_replayable_visual_frame_provenance(
    record: Mapping[str, Any],
) -> Dict[str, Any]:
    """Validate the complete camera/provenance subgate for an RGB-D frame.

    The base validator intentionally remains usable before calibration is
    attached.  Any frame entering a world-belief replay or camera--lidar audit
    must pass this stricter validator so timing-only provenance cannot be
    mistaken for a reproducible camera record.
    """

    normalized = validate_visual_frame_provenance(record)
    required = {
        "frame_id",
        "robot_id",
        "intrinsics",
        "camera_to_world",
        "camera_image_size",
        "robot_pose",
        "server_pose",
        "semantic_source",
    }
    missing = sorted(required - set(record))
    if missing:
        raise ValueError(
            "replayable calibration/provenance missing fields: "
            + ", ".join(missing)
        )
    for name in ("frame_id", "robot_id"):
        value = str(record.get(name, "")).strip()
        if not value:
            raise ValueError(f"replayable visual provenance {name} is empty")
        normalized[name] = value

    intrinsics = np.asarray(record["intrinsics"], dtype=np.float64)
    camera_to_world = np.asarray(record["camera_to_world"], dtype=np.float64)
    if intrinsics.shape != (3, 3) or camera_to_world.shape != (4, 4):
        raise ValueError("intrinsics/camera_to_world must be [3,3]/[4,4]")
    if not np.isfinite(intrinsics).all() or not np.isfinite(camera_to_world).all():
        raise ValueError("intrinsics/camera_to_world must be finite")
    _finite_positive("intrinsics.fx", intrinsics[0, 0])
    _finite_positive("intrinsics.fy", intrinsics[1, 1])

    image_size = tuple(int(value) for value in record["camera_image_size"])
    if len(image_size) != 2 or min(image_size) <= 0:
        raise ValueError("camera_image_size must contain positive width/height")
    for name in ("robot_pose", "server_pose"):
        pose = np.asarray(record[name], dtype=np.float64).reshape(-1)
        if pose.size < 3 or not np.isfinite(pose[:3]).all():
            raise ValueError(f"{name} must contain finite x/y/yaw")

    semantic_source = str(record["semantic_source"])
    if semantic_source not in SEMANTIC_SOURCES:
        raise ValueError(f"unsupported semantic_source {semantic_source!r}")
    if semantic_source != "none":
        for name in ("ontology_sha256", "mapping_sha256"):
            digest = str(record.get(name, "")).lower()
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(f"{name} is required for semantic provenance")
        if semantic_source == "segformer":
            digest = str(record.get("encoder_checkpoint_sha256", "")).lower()
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(
                    "encoder_checkpoint_sha256 is required for SegFormer provenance"
                )
    normalized["semantic_source"] = semantic_source
    return normalized


def validate_causal_visual_history(
    records: Iterable[Mapping[str, Any]],
) -> None:
    for record in records:
        validate_visual_frame_provenance(record)


def camera_lidar_observation_gap(
    camera_visible_mask: Any,
    lidar_explored_mask: Any,
    *,
    map_resolution_m: float,
    valid_floor_mask: Optional[Any] = None,
) -> Dict[str, Any]:
    """Measure camera-visible cells absent from the hard 2-D explored map."""

    camera = np.asarray(camera_visible_mask, dtype=bool)
    lidar = np.asarray(lidar_explored_mask, dtype=bool)
    if camera.ndim != 2 or lidar.shape != camera.shape:
        raise ValueError("camera/lidar masks must be same-shape 2-D arrays")
    if valid_floor_mask is None:
        valid = np.ones_like(camera, dtype=bool)
    else:
        valid = np.asarray(valid_floor_mask, dtype=bool)
        if valid.shape != camera.shape:
            raise ValueError("valid_floor_mask must match camera mask shape")
    resolution = _finite_positive("map_resolution_m", map_resolution_m)
    camera_valid = camera & valid
    lidar_valid = lidar & valid
    camera_only = camera_valid & ~lidar_valid
    valid_count = int(valid.sum())
    camera_count = int(camera_valid.sum())
    lidar_count = int(lidar_valid.sum())
    gap_count = int(camera_only.sum())
    return {
        "map_resolution_m": resolution,
        "valid_floor_cell_count": valid_count,
        "camera_visible_cell_count": camera_count,
        "lidar_explored_cell_count": lidar_count,
        "camera_only_cell_count": gap_count,
        "camera_only_area_m2": float(gap_count * resolution * resolution),
        "camera_only_fraction_of_camera_visible": (
            None if camera_count == 0 else float(gap_count / camera_count)
        ),
        "camera_only_fraction_of_valid_floor": (
            None if valid_count == 0 else float(gap_count / valid_count)
        ),
    }


def camera_visible_mask_from_depth(
    depth: Any,
    intrinsics: Any,
    camera_to_world: Any,
    *,
    map_shape: tuple[int, int],
    map_origin_xy: tuple[float, float],
    map_resolution_m: float,
    pixel_stride: int = 4,
) -> np.ndarray:
    """Rasterize causal camera depth rays into the 2-D audit grid."""

    depth_array = np.asarray(depth, dtype=np.float64)
    if depth_array.ndim == 3 and depth_array.shape[-1] == 1:
        depth_array = depth_array[..., 0]
    intrinsics_array = np.asarray(intrinsics, dtype=np.float64)
    extrinsics_array = np.asarray(camera_to_world, dtype=np.float64)
    if depth_array.ndim != 2:
        raise ValueError("depth must be a 2-D array")
    if intrinsics_array.shape != (3, 3) or extrinsics_array.shape != (4, 4):
        raise ValueError("intrinsics/camera_to_world must be [3,3]/[4,4]")
    if not np.isfinite(intrinsics_array).all() or not np.isfinite(extrinsics_array).all():
        raise ValueError("intrinsics/camera_to_world must be finite")
    height, width = (int(map_shape[0]), int(map_shape[1]))
    if height <= 0 or width <= 0:
        raise ValueError("map_shape must be positive")
    resolution = _finite_positive("map_resolution_m", map_resolution_m)
    stride = int(pixel_stride)
    if stride <= 0:
        raise ValueError("pixel_stride must be positive")
    focal_x = _finite_positive("intrinsics.fx", intrinsics_array[0, 0])
    focal_y = _finite_positive("intrinsics.fy", intrinsics_array[1, 1])
    origin_x, origin_y = (float(value) for value in map_origin_xy)
    if not math.isfinite(origin_x) or not math.isfinite(origin_y):
        raise ValueError("map_origin_xy must be finite")
    camera_grid = np.floor(
        (
            extrinsics_array[:2, 3]
            - np.asarray([origin_x, origin_y], dtype=np.float64)
        )
        / resolution
    ).astype(np.int64)
    visible = np.zeros((height, width), dtype=bool)
    rows = np.arange(0, depth_array.shape[0], stride, dtype=np.int64)
    columns = np.arange(0, depth_array.shape[1], stride, dtype=np.int64)
    vv, uu = np.meshgrid(rows, columns, indexing="ij")
    sampled_depth = depth_array[vv, uu]
    valid = np.isfinite(sampled_depth) & (sampled_depth > 0.0)
    if not valid.any():
        return visible
    z = sampled_depth[valid]
    x = (uu[valid] - intrinsics_array[0, 2]) * z / focal_x
    y = (vv[valid] - intrinsics_array[1, 2]) * z / focal_y
    points = np.stack((x, y, z, np.ones_like(z)), axis=0)
    world = extrinsics_array @ points
    endpoint_x = np.floor((world[0] - origin_x) / resolution).astype(np.int64)
    endpoint_y = np.floor((world[1] - origin_y) / resolution).astype(np.int64)
    start_x, start_y = int(camera_grid[0]), int(camera_grid[1])
    for end_x, end_y in zip(endpoint_x.tolist(), endpoint_y.tolist()):
        steps = max(abs(end_x - start_x), abs(end_y - start_y)) + 1
        if steps <= 0:
            continue
        ray_x = np.rint(np.linspace(start_x, end_x, steps)).astype(np.int64)
        ray_y = np.rint(np.linspace(start_y, end_y, steps)).astype(np.int64)
        inside = (
            (ray_x >= 0) & (ray_x < width) &
            (ray_y >= 0) & (ray_y < height)
        )
        visible[ray_y[inside], ray_x[inside]] = True
    return visible


def camera_visible_union_from_frames(
    frames: Iterable[Mapping[str, Any]],
    *,
    map_shape: Tuple[int, int],
    map_origin_xy: Tuple[float, float],
    map_resolution_m: float,
    snapshot_decision_time_s: float,
    pixel_stride: int = 4,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Project causal RGB-D frames and return their decision-snapshot union.

    Every frame must carry a unique ``frame_id`` plus replayable intrinsics and
    ``camera_to_world`` calibration inside ``visual_provenance`` (or the
    collector-facing alias ``provenance``).  A malformed frame invalidates the
    whole audit record; silently dropping it would bias the measured camera
    coverage downward.
    """

    height, width = (int(map_shape[0]), int(map_shape[1]))
    if height <= 0 or width <= 0:
        raise ValueError("map_shape must be positive")
    resolution = _finite_positive("map_resolution_m", map_resolution_m)
    snapshot_time = _finite_time(
        "snapshot_decision_time_s", snapshot_decision_time_s
    )
    stride = int(pixel_stride)
    if stride <= 0:
        raise ValueError("pixel_stride must be positive")
    origin = tuple(float(value) for value in map_origin_xy)
    if len(origin) != 2 or not all(math.isfinite(value) for value in origin):
        raise ValueError("map_origin_xy must contain two finite values")

    frame_list = list(frames)
    if not frame_list:
        raise ValueError("camera-visible union requires at least one RGB-D frame")

    union = np.zeros((height, width), dtype=bool)
    seen_frame_ids = set()
    replay_provenance = []
    for frame_index, frame in enumerate(frame_list):
        if not isinstance(frame, Mapping):
            raise ValueError(f"camera frame {frame_index} must be a mapping")
        if "depth" not in frame:
            raise ValueError(f"camera frame {frame_index} is missing depth")
        raw_provenance = frame.get(
            "visual_provenance", frame.get("provenance")
        )
        if not isinstance(raw_provenance, Mapping):
            raise ValueError(
                f"camera frame {frame_index} is missing visual provenance"
            )
        provenance = validate_replayable_visual_frame_provenance(raw_provenance)
        frame_id = str(provenance.get("frame_id", "")).strip()
        if not frame_id:
            raise ValueError("every camera frame requires a non-empty frame_id")
        if frame_id in seen_frame_ids:
            raise ValueError(f"duplicate camera frame_id {frame_id!r}")
        seen_frame_ids.add(frame_id)
        if float(provenance["server_arrival_time_s"]) > snapshot_time + 1.0e-9:
            raise ValueError("camera frame arrived after the snapshot decision time")
        if float(provenance["decision_time_s"]) > snapshot_time + 1.0e-9:
            raise ValueError("camera frame provenance refers to a future decision")

        if "intrinsics" not in provenance or "camera_to_world" not in provenance:
            raise ValueError("camera frame provenance lacks replayable calibration")
        depth = np.asarray(frame["depth"])
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2:
            raise ValueError("camera depth must have shape [H,W] or [H,W,1]")
        image_size = provenance.get("camera_image_size")
        if image_size is None or tuple(int(value) for value in image_size) != (
            int(depth.shape[1]),
            int(depth.shape[0]),
        ):
            raise ValueError("camera image-size provenance does not match depth")

        frame_mask = camera_visible_mask_from_depth(
            depth,
            provenance["intrinsics"],
            provenance["camera_to_world"],
            map_shape=(height, width),
            map_origin_xy=origin,
            map_resolution_m=resolution,
            pixel_stride=stride,
        )
        union |= frame_mask
        replay_provenance.append(
            _json_ready(
                {
                    "schema": provenance["schema"],
                    "frame_id": frame_id,
                    "robot_id": str(provenance.get("robot_id", "")),
                    "capture_time_s": provenance["capture_time_s"],
                    "server_arrival_time_s": provenance[
                        "server_arrival_time_s"
                    ],
                    "decision_time_s": provenance["decision_time_s"],
                    "source": provenance["source"],
                    "branch_phase": provenance["branch_phase"],
                    "candidate_triggered": provenance["candidate_triggered"],
                    "contains_branch_after": provenance[
                        "contains_branch_after"
                    ],
                    "contains_hidden_truth": provenance[
                        "contains_hidden_truth"
                    ],
                    "intrinsics": provenance["intrinsics"],
                    "camera_to_world": provenance["camera_to_world"],
                    "camera_image_size": provenance["camera_image_size"],
                    "robot_pose": provenance["robot_pose"],
                    "server_pose": provenance["server_pose"],
                    "semantic_source": provenance["semantic_source"],
                    **(
                        {
                            name: provenance[name]
                            for name in (
                                "ontology_sha256",
                                "mapping_sha256",
                                "encoder_checkpoint_sha256",
                            )
                            if name in provenance
                        }
                    ),
                }
            )
        )

    if not bool(union.any()):
        raise ValueError(
            "camera frames produced no valid projected cells; depth/calibration audit fails closed"
        )

    projection_protocol = {
        "schema": CAMERA_VISIBLE_UNION_SCHEMA,
        "projection": "pinhole_depth_raycast_2d",
        "union": "logical_or",
        "pixel_stride": stride,
        "map_shape": [height, width],
        "map_origin_xy": [origin[0], origin[1]],
        "map_resolution_m": resolution,
        "snapshot_decision_time_s": snapshot_time,
        "frame_count": len(replay_provenance),
        "frame_ids": [item["frame_id"] for item in replay_provenance],
        "frame_provenance": replay_provenance,
    }
    projection_protocol["protocol_sha256"] = _canonical_sha256(
        projection_protocol
    )
    return union, projection_protocol


def build_camera_lidar_gap_from_frames(
    *,
    scene: str,
    decision_step: int,
    frames: Iterable[Mapping[str, Any]],
    lidar_observed_mask: Any,
    map_resolution_m: float,
    map_origin_xy: Tuple[float, float],
    snapshot_decision_time_s: float,
    valid_floor_mask: Optional[Any] = None,
    pixel_stride: int = 4,
    lidar_observed_source: str = "server_global_map_non_unknown",
) -> Dict[str, Any]:
    """Build a replayable scene-by-decision-step camera--lidar audit row."""

    lidar = np.asarray(lidar_observed_mask, dtype=bool)
    if lidar.ndim != 2:
        raise ValueError("lidar_observed_mask must be a 2-D array")
    source = str(lidar_observed_source).strip()
    if not source:
        raise ValueError("lidar_observed_source must be non-empty")
    camera_union, projection_protocol = camera_visible_union_from_frames(
        frames,
        map_shape=(int(lidar.shape[0]), int(lidar.shape[1])),
        map_origin_xy=map_origin_xy,
        map_resolution_m=map_resolution_m,
        snapshot_decision_time_s=snapshot_decision_time_s,
        pixel_stride=pixel_stride,
    )
    record = build_camera_lidar_gap_record(
        scene=scene,
        decision_step=decision_step,
        camera_visible_mask=camera_union,
        lidar_explored_mask=lidar,
        map_resolution_m=map_resolution_m,
        valid_floor_mask=valid_floor_mask,
    )
    record.update(
        {
            "camera_projection": projection_protocol,
            "lidar_observed_source": source,
            "valid_floor_mask_source": (
                "audit_grid_extent"
                if valid_floor_mask is None
                else "caller_provided_diagnostic_mask"
            ),
            "student_input": False,
        }
    )
    return validate_camera_lidar_gap_record(record)


def build_camera_lidar_gap_record(
    *,
    scene: str,
    decision_step: int,
    camera_visible_mask: Any,
    lidar_explored_mask: Any,
    map_resolution_m: float,
    valid_floor_mask: Optional[Any] = None,
) -> Dict[str, Any]:
    scene_name = str(scene).strip()
    if not scene_name:
        raise ValueError("scene must be non-empty")
    step = int(decision_step)
    if step < 0:
        raise ValueError("decision_step must be >= 0")
    record = {
        "schema": CAMERA_LIDAR_GAP_SCHEMA,
        "scene": scene_name,
        "decision_step": step,
        "evidence_only": True,
    }
    record.update(
        camera_lidar_observation_gap(
            camera_visible_mask,
            lidar_explored_mask,
            map_resolution_m=map_resolution_m,
            valid_floor_mask=valid_floor_mask,
        )
    )
    return validate_camera_lidar_gap_record(record)


def validate_camera_lidar_gap_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    if record.get("schema") != CAMERA_LIDAR_GAP_SCHEMA:
        raise ValueError("unsupported camera-lidar gap schema")
    if not str(record.get("scene", "")).strip():
        raise ValueError("scene must be non-empty")
    if int(record.get("decision_step", -1)) < 0:
        raise ValueError("decision_step must be >= 0")
    if record.get("evidence_only") is not True:
        raise ValueError("camera-lidar gap must remain evidence-only")
    resolution = _finite_positive("map_resolution_m", record.get("map_resolution_m"))
    counts = {}
    for key in (
        "valid_floor_cell_count",
        "camera_visible_cell_count",
        "lidar_explored_cell_count",
        "camera_only_cell_count",
    ):
        value = int(record.get(key, -1))
        if value < 0:
            raise ValueError(f"{key} must be >= 0")
        counts[key] = value
    if counts["camera_only_cell_count"] > counts["camera_visible_cell_count"]:
        raise ValueError("camera-only count exceeds camera-visible count")
    if counts["camera_visible_cell_count"] > counts["valid_floor_cell_count"]:
        raise ValueError("camera-visible count exceeds valid-floor count")
    if counts["lidar_explored_cell_count"] > counts["valid_floor_cell_count"]:
        raise ValueError("lidar-explored count exceeds valid-floor count")
    expected_area = counts["camera_only_cell_count"] * resolution * resolution
    if not math.isclose(
        float(record.get("camera_only_area_m2", -1.0)),
        expected_area,
        rel_tol=1.0e-9,
        abs_tol=1.0e-9,
    ):
        raise ValueError("camera_only_area_m2 is not reproducible")
    expected_fractions = {
        "camera_only_fraction_of_camera_visible": (
            None
            if counts["camera_visible_cell_count"] == 0
            else counts["camera_only_cell_count"]
            / counts["camera_visible_cell_count"]
        ),
        "camera_only_fraction_of_valid_floor": (
            None
            if counts["valid_floor_cell_count"] == 0
            else counts["camera_only_cell_count"]
            / counts["valid_floor_cell_count"]
        ),
    }
    for key, expected in expected_fractions.items():
        value = record.get(key)
        if expected is None:
            if value is not None:
                raise ValueError(f"{key} must be null for an empty denominator")
            continue
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"{key} must be finite")
        if not math.isclose(
            float(value), expected, rel_tol=1.0e-9, abs_tol=1.0e-9
        ):
            raise ValueError(f"{key} is not reproducible")
    projection = record.get("camera_projection")
    if projection is not None:
        if not isinstance(projection, Mapping):
            raise ValueError("camera_projection must be a mapping")
        if projection.get("schema") != CAMERA_VISIBLE_UNION_SCHEMA:
            raise ValueError("unsupported camera-visible projection schema")
        if projection.get("projection") != "pinhole_depth_raycast_2d":
            raise ValueError("unsupported camera projection protocol")
        if projection.get("union") != "logical_or":
            raise ValueError("camera masks must use snapshot logical-or union")
        stride = int(projection.get("pixel_stride", 0))
        if stride <= 0:
            raise ValueError("camera projection pixel_stride must be positive")
        map_shape = tuple(int(value) for value in projection.get("map_shape", ()))
        if len(map_shape) != 2 or min(map_shape) <= 0:
            raise ValueError("camera projection map_shape is invalid")
        origin = tuple(
            float(value) for value in projection.get("map_origin_xy", ())
        )
        if len(origin) != 2 or not all(math.isfinite(value) for value in origin):
            raise ValueError("camera projection map_origin_xy is invalid")
        if not math.isclose(
            _finite_positive(
                "camera_projection.map_resolution_m",
                projection.get("map_resolution_m"),
            ),
            resolution,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ):
            raise ValueError("camera projection resolution differs from gap record")
        snapshot_time = _finite_time(
            "camera_projection.snapshot_decision_time_s",
            projection.get("snapshot_decision_time_s"),
        )
        frame_count = int(projection.get("frame_count", 0))
        frame_ids = [str(value) for value in projection.get("frame_ids", ())]
        provenance = list(projection.get("frame_provenance", ()))
        if frame_count <= 0 or frame_count != len(frame_ids) or frame_count != len(provenance):
            raise ValueError("camera projection frame count is inconsistent")
        if any(not value for value in frame_ids) or len(frame_ids) != len(set(frame_ids)):
            raise ValueError("camera projection frame IDs must be non-empty and unique")
        for expected_id, item in zip(frame_ids, provenance):
            if not isinstance(item, Mapping):
                raise ValueError("camera frame provenance must be a mapping")
            validated = validate_replayable_visual_frame_provenance(item)
            if str(validated.get("frame_id")) != expected_id:
                raise ValueError("camera projection frame/provenance IDs differ")
            if float(validated["server_arrival_time_s"]) > snapshot_time + 1.0e-9:
                raise ValueError("camera projection contains a late frame")
            if "intrinsics" not in item or "camera_to_world" not in item:
                raise ValueError("camera projection provenance lacks calibration")
        stored_hash = str(projection.get("protocol_sha256", ""))
        unhashed = dict(projection)
        unhashed.pop("protocol_sha256", None)
        if len(stored_hash) != 64 or stored_hash != _canonical_sha256(unhashed):
            raise ValueError("camera projection protocol hash is not reproducible")
        if not str(record.get("lidar_observed_source", "")).strip():
            raise ValueError("runtime gap record lacks lidar_observed_source")
        if record.get("valid_floor_mask_source") not in {
            "audit_grid_extent",
            "caller_provided_diagnostic_mask",
        }:
            raise ValueError("runtime gap record lacks valid-floor mask provenance")
        if record.get("student_input") is not False:
            raise ValueError("camera-lidar gap must remain diagnostic-only")
    return dict(record)


__all__ = [
    "CAMERA_LIDAR_GAP_JSON_SCHEMA",
    "CAMERA_LIDAR_GAP_SCHEMA",
    "CAMERA_VISIBLE_UNION_SCHEMA",
    "EXECUTION_HORIZON_JSON_SCHEMA",
    "EXECUTION_HORIZON_SCHEMA",
    "VISUAL_FRAME_PROVENANCE_JSON_SCHEMA",
    "VISUAL_FRAME_PROVENANCE_SCHEMA",
    "build_camera_lidar_gap_record",
    "build_camera_lidar_gap_from_frames",
    "build_execution_horizon_provenance",
    "build_visual_frame_provenance",
    "camera_lidar_observation_gap",
    "camera_visible_mask_from_depth",
    "camera_visible_union_from_frames",
    "validate_camera_lidar_gap_record",
    "validate_causal_visual_history",
    "validate_execution_horizon_provenance",
    "validate_replayable_visual_frame_provenance",
    "validate_visual_frame_provenance",
]
