"""Pure geometry and aggregation helpers for frontier-facing semantics.

The functions in this module deliberately do not depend on Habitat or a
particular segmentation model.  The extraction script supplies rendered
depth, the camera transform, and per-class probabilities.  Keeping the
binding logic here makes the causal contract testable without a GPU:
semantic evidence must be visible from the decision pose and is associated
with a candidate through metric 3-D geometry, never through future poses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


SEMANTIC_GROUP_LABELS: dict[str, tuple[str, ...]] = {
    "wall": ("wall",),
    "floor": ("floor",),
    "ceiling": ("ceiling",),
    "door": ("door",),
    "window": ("windowpane", "window"),
    "seating": ("chair", "armchair", "seat", "sofa"),
    "table": ("table", "desk", "coffee table"),
    "storage": ("cabinet", "wardrobe", "shelf", "chest of drawers"),
    "bed": ("bed", "pillow"),
    "kitchen": (
        "refrigerator",
        "stove",
        "oven",
        "microwave",
        "counter",
        "kitchen island",
        "dishwasher",
    ),
    "bathroom": ("toilet", "sink", "bathtub", "shower"),
    "soft_obstacle": ("curtain", "screen", "blanket", "rug"),
    "movable_obstacle": (
        "chair",
        "armchair",
        "seat",
        "sofa",
        "table",
        "desk",
        "coffee table",
        "cabinet",
        "wardrobe",
        "shelf",
        "bed",
        "refrigerator",
        "stove",
        "toilet",
        "bathtub",
    ),
}

SEMANTIC_ROOM_GROUPS: dict[str, dict[str, float]] = {
    # Furniture shared by many rooms is deliberately down-weighted.  For
    # example, a wardrobe/cabinet alone must not make the exact same strong
    # bedroom and kitchen prediction.
    "bedroom": {"bed": 1.0, "storage": 0.15},
    "living": {"seating": 0.85, "table": 0.20},
    "kitchen": {"kitchen": 1.0, "storage": 0.15},
    "bathroom": {"bathroom": 1.0},
    "passage": {"door": 1.0},
}


def camera_intrinsics(
    width: int,
    height: int,
    hfov_deg: float,
) -> tuple[float, float, float, float]:
    """Return ``fx, fy, cx, cy`` using Habitat's square-pixel convention."""

    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    hfov = np.deg2rad(float(hfov_deg))
    if not 0.0 < hfov < np.pi:
        raise ValueError("hfov_deg must be between 0 and 180")
    fx = float(width) / (2.0 * np.tan(hfov / 2.0))
    fy = fx
    cx = float(width - 1) * 0.5
    cy = float(height - 1) * 0.5
    return fx, fy, cx, cy


def unproject_depth_to_world(
    depth_m: np.ndarray,
    world_from_camera: np.ndarray,
    *,
    hfov_deg: float,
    min_depth_m: float = 0.05,
    max_depth_m: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject a Habitat z-depth image to world coordinates.

    Habitat cameras look down camera ``-Z``.  The returned point array has
    shape ``[H, W, 3]`` and invalid pixels are filled with NaN.
    """

    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"depth_m must be [H,W], got {depth.shape}")
    transform = np.asarray(world_from_camera, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(
            f"world_from_camera must be [4,4], got {transform.shape}"
        )

    height, width = depth.shape
    fx, fy, cx, cy = camera_intrinsics(width, height, hfov_deg)
    uu, vv = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    valid = np.isfinite(depth)
    valid &= depth >= float(min_depth_m)
    valid &= depth <= float(max_depth_m)

    d = depth.astype(np.float64, copy=False)
    camera_points = np.stack(
        [
            (uu - cx) * d / fx,
            (cy - vv) * d / fy,
            -d,
            np.ones_like(d),
        ],
        axis=-1,
    )
    world = camera_points @ transform.T
    points = world[..., :3].astype(np.float32)
    points[~valid] = np.nan
    return points, valid


def candidate_region_masks(
    points_world: np.ndarray,
    valid_depth_mask: np.ndarray,
    robot_xy: Sequence[float],
    frontier_xy: Sequence[float],
    *,
    floor_y_m: float,
    corridor_half_width_m: float = 0.8,
    frontier_half_width_m: float = 1.25,
    frontier_depth_margin_m: float = 1.0,
    context_half_width_m: float = 2.0,
    context_beyond_frontier_m: float = 1.5,
    max_context_range_m: float = 12.0,
) -> dict[str, np.ndarray]:
    """Bind visible 3-D surface points to a candidate path and boundary.

    The frontier mask covers visible surfaces close to the metric frontier
    plane.  The corridor mask covers the approach from the current robot pose.
    Context is wider but remains in front of the robot and no farther than a
    small margin beyond the frontier.  No unseen point is synthesized.
    """

    points = np.asarray(points_world, dtype=np.float32)
    valid = np.asarray(valid_depth_mask, dtype=bool)
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"points_world must be [H,W,3], got {points.shape}")
    if valid.shape != points.shape[:2]:
        raise ValueError("valid_depth_mask shape does not match points_world")

    robot = np.asarray(robot_xy, dtype=np.float32).reshape(-1)[:2]
    frontier = np.asarray(frontier_xy, dtype=np.float32).reshape(-1)[:2]
    if robot.size != 2 or frontier.size != 2:
        raise ValueError("robot_xy and frontier_xy must contain two values")
    delta = frontier - robot
    distance = float(np.linalg.norm(delta))
    if not np.isfinite(distance) or distance <= 1e-5:
        empty = np.zeros(valid.shape, dtype=bool)
        return {"corridor": empty, "frontier": empty, "context": empty}

    direction = delta / distance
    perpendicular = np.array([-direction[1], direction[0]], dtype=np.float32)
    point_xy = points[..., (0, 2)]
    rel = point_xy - robot
    along = rel[..., 0] * direction[0] + rel[..., 1] * direction[1]
    lateral = np.abs(
        rel[..., 0] * perpendicular[0] + rel[..., 1] * perpendicular[1]
    )
    height = points[..., 1] - float(floor_y_m)
    vertical = (height >= -0.20) & (height <= 2.80)
    finite = valid & np.isfinite(along) & np.isfinite(lateral) & vertical

    corridor = finite.copy()
    corridor &= along >= 0.15
    corridor &= along <= min(distance + 0.5, float(max_context_range_m))
    corridor &= lateral <= float(corridor_half_width_m)

    frontier_mask = finite.copy()
    frontier_mask &= np.abs(along - distance) <= float(frontier_depth_margin_m)
    frontier_mask &= lateral <= float(frontier_half_width_m)

    context = finite.copy()
    context &= along >= 0.15
    context &= along <= min(
        distance + float(context_beyond_frontier_m),
        float(max_context_range_m),
    )
    context &= lateral <= float(context_half_width_m)
    return {
        "corridor": corridor,
        "frontier": frontier_mask,
        "context": context,
    }


def semantic_group_indices(
    id2label: Mapping[int | str, str] | Sequence[str],
) -> dict[str, np.ndarray]:
    """Map interpretable semantic groups to segmentation class indices."""

    if isinstance(id2label, Mapping):
        ordered = [
            str(id2label.get(i, id2label.get(str(i), f"class_{i}")))
            for i in range(len(id2label))
        ]
    else:
        ordered = [str(value) for value in id2label]
    normalized = [value.strip().lower() for value in ordered]

    out: dict[str, np.ndarray] = {}
    for group, names in SEMANTIC_GROUP_LABELS.items():
        wanted = {name.strip().lower() for name in names}
        indices = [i for i, label in enumerate(normalized) if label in wanted]
        out[group] = np.asarray(indices, dtype=np.int64)
    return out


def aggregate_semantic_features(
    class_probabilities: np.ndarray,
    region_masks: Mapping[str, np.ndarray],
    id2label: Mapping[int | str, str] | Sequence[str],
    *,
    valid_depth_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Aggregate soft class probabilities in metric candidate regions."""

    probs = np.asarray(class_probabilities, dtype=np.float32)
    if probs.ndim != 3:
        raise ValueError(
            f"class_probabilities must be [C,H,W], got {probs.shape}"
        )
    _, height, width = probs.shape
    if valid_depth_mask is None:
        valid_depth = np.ones((height, width), dtype=bool)
    else:
        valid_depth = np.asarray(valid_depth_mask, dtype=bool)
        if valid_depth.shape != (height, width):
            raise ValueError("valid_depth_mask shape does not match probabilities")

    groups = semantic_group_indices(id2label)
    eps = np.float32(1e-8)
    entropy_per_pixel = -np.sum(
        probs * np.log(np.clip(probs, eps, 1.0)), axis=0
    ) / max(float(np.log(max(probs.shape[0], 2))), 1e-8)
    confidence_per_pixel = probs.max(axis=0)

    features: dict[str, float] = {}
    for region_name in ("corridor", "frontier", "context"):
        mask = np.asarray(
            region_masks.get(
                region_name, np.zeros((height, width), dtype=bool)
            ),
            dtype=bool,
        )
        if mask.shape != (height, width):
            raise ValueError(f"{region_name} mask has shape {mask.shape}")
        mask &= valid_depth
        count = int(mask.sum())
        prefix = f"sem_{region_name}_"
        features[prefix + "observed"] = float(count > 0)
        features[prefix + "pixel_count"] = float(count)
        features[prefix + "image_fraction"] = float(count / max(height * width, 1))
        if count == 0:
            features[prefix + "confidence"] = 0.0
            features[prefix + "entropy"] = 0.0
            for group in groups:
                features[prefix + group + "_prob"] = 0.0
            for room in SEMANTIC_ROOM_GROUPS:
                features[prefix + "room_" + room + "_score"] = 0.0
            continue

        mean_class_probs = probs[:, mask].mean(axis=1)
        group_values: dict[str, float] = {}
        for group, indices in groups.items():
            value = (
                float(mean_class_probs[indices].sum())
                if indices.size
                else 0.0
            )
            group_values[group] = value
            features[prefix + group + "_prob"] = value
        features[prefix + "confidence"] = float(confidence_per_pixel[mask].mean())
        features[prefix + "entropy"] = float(entropy_per_pixel[mask].mean())
        for room, weights in SEMANTIC_ROOM_GROUPS.items():
            score = sum(
                float(weight) * group_values.get(member, 0.0)
                for member, weight in weights.items()
            )
            # This remains an interpretable soft object-context score, not a
            # hard room label supplied by the segmentation model.
            features[prefix + "room_" + room + "_score"] = float(
                np.clip(score, 0.0, 1.0)
            )
    return features


def view_geometry_features(
    depth_m: np.ndarray,
    *,
    frontier_distance_m: float,
    hfov_deg: float,
    min_depth_m: float = 0.05,
    max_depth_m: float = 20.0,
) -> dict[str, float]:
    """Compute a same-view geometric control for the semantic observation."""

    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"depth_m must be [H,W], got {depth.shape}")
    height, width = depth.shape
    valid = np.isfinite(depth)
    valid &= depth >= float(min_depth_m)
    valid &= depth <= float(max_depth_m)

    v0, v1 = int(round(0.20 * height)), int(round(0.90 * height))
    u0, u1 = int(round(0.20 * width)), int(round(0.80 * width))
    central = depth[v0:v1, u0:u1]
    central_valid = valid[v0:v1, u0:u1]
    values = central[central_valid]
    out: dict[str, float] = {
        "geom_view_valid_depth_ratio": float(valid.mean()),
        "geom_view_central_valid_ratio": float(central_valid.mean()),
    }
    for quantile in (10, 25, 50, 75, 90):
        out[f"geom_view_depth_p{quantile}_m"] = (
            float(np.percentile(values, quantile)) if values.size else 0.0
        )
    out["geom_view_depth_mean_m"] = float(values.mean()) if values.size else 0.0

    for threshold in (1.0, 2.0, 4.0, 8.0):
        out[f"geom_view_open_beyond_{int(threshold)}m"] = (
            float(np.mean(values >= threshold)) if values.size else 0.0
        )

    target_distance = max(float(frontier_distance_m), 0.0)
    clear_threshold = max(target_distance - 0.25, float(min_depth_m))
    center_u0, center_u1 = int(round(0.40 * width)), int(round(0.60 * width))
    center_v0, center_v1 = int(round(0.25 * height)), int(round(0.80 * height))
    sight = depth[center_v0:center_v1, center_u0:center_u1]
    sight_valid = valid[center_v0:center_v1, center_u0:center_u1]
    out["geom_view_target_clear_fraction"] = (
        float(np.mean(sight[sight_valid] >= clear_threshold))
        if np.any(sight_valid)
        else 0.0
    )
    sight_median = float(np.median(sight[sight_valid])) if np.any(sight_valid) else 0.0
    out["geom_view_target_depth_margin_m"] = sight_median - target_distance

    band_v0, band_v1 = int(round(0.35 * height)), int(round(0.70 * height))
    band = depth[band_v0:band_v1]
    band_valid = valid[band_v0:band_v1]
    col_depth = np.zeros(width, dtype=np.float32)
    col_valid = band_valid.sum(axis=0) > 0
    for col in np.flatnonzero(col_valid):
        col_depth[col] = float(np.median(band[:, col][band_valid[:, col]]))
    reference = min(max(target_distance, 0.5), 4.0)
    open_columns = col_valid & (col_depth >= max(reference - 0.25, min_depth_m))
    longest = _longest_true_run(open_columns)
    angular_width = 2.0 * np.tan(np.deg2rad(float(hfov_deg)) / 2.0)
    out["geom_view_opening_width_m"] = float(
        reference * angular_width * longest / max(width, 1)
    )
    out["geom_view_opening_column_fraction"] = float(longest / max(width, 1))
    return out


def _longest_true_run(values: np.ndarray) -> int:
    longest = 0
    current = 0
    for value in np.asarray(values, dtype=bool).tolist():
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def flatten_existing_geometry_features(
    sample: Mapping[str, Any],
    robot_index: int,
    frontier_index: int,
    robot_xy: Sequence[float],
    frontier_xy: Sequence[float],
) -> dict[str, float]:
    """Extract decision-time geometry already stored in a teacher sample."""

    graph = sample["graph_data"]
    frontier_value = graph["frontier"].x
    if hasattr(frontier_value, "detach"):
        frontier_value = frontier_value.detach().cpu()
    frontier_x = np.asarray(frontier_value, dtype=np.float32)
    f = frontier_x[int(frontier_index)]
    names = (
        "x_norm",
        "y_norm",
        "info_gain",
        "structure",
        "hazard",
        "objective",
        "age_norm",
        "info_gain_delta",
        "stability",
        "cluster_size_norm",
        "local_density_norm",
        "nearest_frontier_distance_norm",
        "nearest_region_degree_norm",
        "nearest_region_is_bottleneck",
        "global_frontier_count_norm",
        "gain_rank_norm",
        "size_rank_norm",
        "nearby_frontier_count_norm",
        "nearest_region_is_dead_end",
        "pocket_norm",
    )
    out = {
        f"geom_frontier_{name}": float(f[index])
        for index, name in enumerate(names[: len(f)])
    }

    robot = np.asarray(robot_xy, dtype=np.float32).reshape(-1)[:2]
    frontier = np.asarray(frontier_xy, dtype=np.float32).reshape(-1)[:2]
    out["geom_robot_frontier_distance_m"] = float(np.linalg.norm(frontier - robot))
    out["geom_global_unknown_ratio"] = float(
        np.clip(1.0 - float((sample.get("meta") or {}).get("coverage_rate", 0.0)), 0.0, 1.0)
    )

    path_data = sample.get("path_data") or {}
    path_scalar = path_data.get("path_scalar_features")
    if path_scalar is not None:
        if hasattr(path_scalar, "detach"):
            path_scalar = path_scalar.detach().cpu()
        values = np.asarray(path_scalar, dtype=np.float32)[
            int(robot_index), int(frontier_index)
        ]
        path_names = (
            "exists",
            "hop_count_norm",
            "topology_distance_norm",
            "euclidean_distance_norm",
            "robot_anchor_valid",
            "frontier_anchor_valid",
        )
        for name, value in zip(path_names, values.tolist()):
            out[f"geom_path_{name}"] = float(value)

    target_pocket = sample.get("target_local_pocket_area_m2")
    if target_pocket is not None:
        if hasattr(target_pocket, "detach"):
            target_pocket = target_pocket.detach().cpu()
        value = np.asarray(target_pocket, dtype=np.float32)[
            int(robot_index), int(frontier_index)
        ]
        out["geom_pocket_area_m2"] = float(value)
    return out
