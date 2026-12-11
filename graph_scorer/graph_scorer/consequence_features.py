"""Decision-time physical evidence for consequence prediction heads.

The features in this module are deliberately computed from the server belief
map.  They do not use branch after-state labels or the hidden ground-truth map.
Legacy collectors and models do not call these functions, so the new evidence
path is default-off.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence
import math

import numpy as np
import torch


FRONTIER_GAIN_GEOMETRY_DIM = 8
COMM_PATH_GEOMETRY_DIM = 8
GAIN_PATH_VISIBILITY_DIM = 14
GAIN_VISIBILITY_AREA_LOG_NORM_M2 = 2000.0
# ``frontier_gain_geometry[..., 0]`` uses the same log-area normalization as
# the optional 20th frontier feature.  Keep the decoder-side constant next to
# the producer so an invalid patch anchor can be bounded without consulting a
# label/after-state tensor.
GAIN_POCKET_AREA_LOG_NORM_M2 = 2000.0
GAIN_PATH_PATCH_SIZE = 80
GAIN_PATH_PATCH_RESOLUTION_M = 0.5
GAIN_PATH_PATCH_ENCODING_MAX = 255
GAIN_DISCOVERY_LABEL_SOURCE = "branch_real_global_map_unknown_to_known"

# Candidate-centred allocentric raster.  Every channel is available at
# decision time; branch after-state maps are reserved for a separate label
# tensor and never enter this feature builder.
GAIN_PATH_PATCH_CHANNELS = (
    "known_free_fraction",
    "known_occupied_fraction",
    "unknown_fraction",
    "target_unknown_pocket_fraction",
    "visible_upper_pocket_fraction",
    "truncated_belief_astar_path",
    "robot_start",
    "future_scan_positions",
    "frontier_target",
    "other_robot_positions",
)
GAIN_PATH_PATCH_DIM = len(GAIN_PATH_PATCH_CHANNELS)
# The default physical-area channel is the decision-time unknown pocket.  The
# model/collector may opt into another declared channel, but every serialized
# producer/consumer must echo the exact index and name when the upper contract
# is enabled.
GAIN_PATH_PATCH_ELIGIBLE_CHANNEL_NAME = "target_unknown_pocket_fraction"
GAIN_PATH_PATCH_ELIGIBLE_CHANNEL = GAIN_PATH_PATCH_CHANNELS.index(
    GAIN_PATH_PATCH_ELIGIBLE_CHANNEL_NAME
)


def _coerce_gain_patch_channel(value: Any, *, source: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{source} eligible_channel must be an integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{source} eligible_channel must be an integer"
        ) from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"{source} eligible_channel must be an integer")
    channel = int(numeric)
    if channel < 0 or channel >= len(GAIN_PATH_PATCH_CHANNELS):
        raise ValueError(f"{source} eligible_channel is out of range")
    return channel


def resolve_gain_patch_eligible_channel(
    provenance: Mapping[str, Any],
    *,
    require_explicit: bool = False,
    source: str = "Gain patch provenance",
) -> int:
    """Resolve and validate the physical-area channel in a Gain contract.

    Legacy patch-only samples predate the explicit channel fields and are
    allowed to fall back to the canonical channel.  A physical-upper sample
    should set ``require_explicit=True`` so a stale/default channel can never
    be silently paired with a model using a different channel.
    """

    if not isinstance(provenance, Mapping):
        raise ValueError(f"{source} must be a mapping")
    channels = provenance.get("channels", list(GAIN_PATH_PATCH_CHANNELS))
    if list(channels) != list(GAIN_PATH_PATCH_CHANNELS):
        raise ValueError(f"{source} channel schema drifted")
    raw_channel = provenance.get("eligible_channel")
    raw_name = provenance.get("eligible_channel_name")
    if raw_channel is None:
        if require_explicit:
            raise ValueError(f"{source} is missing eligible_channel")
        channel = GAIN_PATH_PATCH_ELIGIBLE_CHANNEL
    else:
        channel = _coerce_gain_patch_channel(raw_channel, source=source)
    expected_name = GAIN_PATH_PATCH_CHANNELS[channel]
    if raw_name is None:
        if require_explicit:
            raise ValueError(f"{source} is missing eligible_channel_name")
    elif str(raw_name) != expected_name:
        raise ValueError(
            f"{source} eligible_channel_name={raw_name!r} disagrees with "
            f"eligible_channel={channel} ({expected_name!r})"
        )
    return channel

# Stable column contract for the independent robot-frontier visibility
# sidecar.  Keeping names beside the implementation makes audits and model
# checkpoint contracts independent of comments in collection scripts.
GAIN_PATH_VISIBILITY_COLUMNS = (
    "visible_upper_area_log_norm",
    "visible_upper_pocket_fraction",
    "endpoint_visible_area_log_norm",
    "endpoint_visible_pocket_fraction",
    "first_scan_visible_area_log_norm",
    "motion_added_pocket_fraction",
    "execution_horizon_used_fraction",
    "remaining_plan_fraction",
    "endpoint_to_frontier_sensor_fraction",
    "minimum_pocket_distance_sensor_fraction",
    "mean_pocket_distance_sensor_fraction",
    "truncated_path_unknown_fraction",
    "frontier_reached",
    "valid",
)


def _frontier_xy(frontier: Any) -> tuple[float, float]:
    centroid = (
        frontier.get("centroid", (0.0, 0.0, 0.0))
        if isinstance(frontier, dict)
        else getattr(frontier, "centroid", (0.0, 0.0, 0.0))
    )
    x = getattr(centroid, "x", None)
    y = getattr(centroid, "y", None)
    if x is not None and y is not None:
        return float(x), float(y)
    return float(centroid[0]), float(centroid[1])


def _map_resolution(env: Any) -> float:
    visual_env = getattr(env, "visual_env", None)
    return max(float(getattr(visual_env, "map_resolution", 0.2) or 0.2), 1.0e-6)


def _decision_planning_grid(
    env: Any,
    grid: np.ndarray,
    resolution: float,
) -> np.ndarray:
    """Apply the active decision-time belief-planning semantics."""

    visual_env = getattr(env, "visual_env", None)
    planner_source = str(
        getattr(visual_env, "planner_map_source", "ground_truth")
    ).strip().lower()
    if planner_source != "belief_free":
        return np.asarray(grid)
    unknown_policy = str(
        getattr(visual_env, "planner_unknown_policy", "blocked")
    ).strip().lower()
    if unknown_policy != "blocked":
        raise ValueError(
            "belief_free consequence features require blocked unknown cells"
        )
    from graph_scorer.grid_planner import belief_free_planning_grid

    return belief_free_planning_grid(
        grid,
        resolution=resolution,
        inflation_radius_m=float(
            getattr(visual_env, "planner_inflation_radius_m", 0.0)
        ),
    )


def _world_to_grid(env: Any, xy: tuple[float, float]) -> tuple[int, int] | None:
    visual_env = getattr(env, "visual_env", None)
    if visual_env is None or not hasattr(visual_env, "world_to_grid"):
        return None
    try:
        gx, gy = visual_env.world_to_grid(float(xy[0]), float(xy[1]))
    except Exception:
        return None
    return int(gx), int(gy)


def _pocket_geometry(cells: np.ndarray, target_grid: tuple[int, int], resolution: float) -> np.ndarray:
    cells = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
    if cells.size == 0:
        return np.zeros(FRONTIER_GAIN_GEOMETRY_DIM, dtype=np.float32)

    x_min, y_min = cells.min(axis=0)
    x_max, y_max = cells.max(axis=0)
    local = np.zeros((int(y_max - y_min + 3), int(x_max - x_min + 3)), dtype=bool)
    local[cells[:, 1] - y_min + 1, cells[:, 0] - x_min + 1] = True
    perimeter_edges = int(
        np.count_nonzero(local[1:, :] != local[:-1, :])
        + np.count_nonzero(local[:, 1:] != local[:, :-1])
    )

    area_m2 = float(cells.shape[0]) * resolution * resolution
    perimeter_m = float(perimeter_edges) * resolution
    compactness = float(
        np.clip(4.0 * np.pi * area_m2 / max(perimeter_m * perimeter_m, 1.0e-8), 0.0, 1.0)
    )
    centered = cells.astype(np.float64) - cells.astype(np.float64).mean(axis=0, keepdims=True)
    if cells.shape[0] >= 2:
        eigenvalues = np.linalg.eigvalsh(centered.T @ centered / float(cells.shape[0]))
        elongation = float(1.0 - np.clip(eigenvalues[0] / max(eigenvalues[-1], 1.0e-8), 0.0, 1.0))
    else:
        elongation = 0.0

    target = np.asarray(target_grid, dtype=np.float64).reshape(1, 2)
    radii_m = np.linalg.norm(cells.astype(np.float64) - target, axis=1) * resolution
    max_distance_m = 80.0
    boundary_ratio = float(np.clip(perimeter_edges / max(4.0 * cells.shape[0], 1.0), 0.0, 1.0))
    return np.asarray(
        [
            np.clip(
                np.log1p(area_m2) / np.log1p(GAIN_POCKET_AREA_LOG_NORM_M2),
                0.0,
                1.0,
            ),
            np.clip(np.log1p(perimeter_m) / np.log1p(1000.0), 0.0, 1.0),
            compactness,
            elongation,
            np.clip(
                np.log1p(float(radii_m.mean())) / np.log1p(max_distance_m),
                0.0,
                1.0,
            ),
            np.clip(
                np.log1p(float(radii_m.max())) / np.log1p(max_distance_m),
                0.0,
                1.0,
            ),
            boundary_ratio,
            1.0,
        ],
        dtype=np.float32,
    )


def frontier_gain_geometry_features(env: Any, num_frontiers: int) -> torch.Tensor:
    """Return ``[M, 8]`` pocket-shape evidence from the server belief map.

    Columns are normalized area, perimeter, compactness, elongation, mean and
    maximum frontier-relative radius, boundary/area ratio, and a validity bit.
    """

    output = np.zeros((int(num_frontiers), FRONTIER_GAIN_GEOMETRY_DIM), dtype=np.float32)
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    resolution = _map_resolution(env)
    for frontier_idx, frontier in enumerate(frontiers[: int(num_frontiers)]):
        target_xy = _frontier_xy(frontier)
        target_grid = _world_to_grid(env, target_xy)
        if target_grid is None or not hasattr(env, "frontier_pocket_cells"):
            continue
        try:
            cells = env.frontier_pocket_cells(target_xy)
        except Exception:
            continue
        if cells is None:
            continue
        output[frontier_idx] = _pocket_geometry(cells, target_grid, resolution)
    return torch.from_numpy(output)


def gain_pocket_area_upper_from_geometry(
    frontier_gain_geometry: torch.Tensor,
) -> torch.Tensor:
    """Decode the decision-time full-pocket physical upper bound.

    ``frontier_gain_geometry[..., 0]`` is the bounded
    ``log1p(pocket_area_m2) / log1p(2000)`` feature produced by
    :func:`frontier_gain_geometry_features`.  This decoder is deliberately
    label-free and is used only when a candidate has no executable A* anchor;
    it must never read ``target_local_pocket_area_m2`` or a branch map.
    """

    geometry = torch.as_tensor(frontier_gain_geometry)
    if geometry.dim() < 1 or int(geometry.shape[-1]) < 1:
        raise ValueError(
            "frontier_gain_geometry must end in at least one feature column"
        )
    if not geometry.is_floating_point():
        geometry = geometry.to(dtype=torch.float32)
    if not bool(torch.isfinite(geometry).all()):
        raise ValueError("frontier_gain_geometry must be finite")
    area_feature = geometry[..., 0]
    # The producer contract is [0,1].  Refusing drift here is preferable to
    # silently turning a malformed geometry column into a huge upper bound.
    if bool(((area_feature < 0.0) | (area_feature > 1.0)).any()):
        raise ValueError(
            "frontier_gain_geometry area column must lie in [0,1]"
        )
    return torch.expm1(
        area_feature * math.log1p(GAIN_POCKET_AREA_LOG_NORM_M2)
    ).clamp_min(0.0)


def gain_patch_input_valid_from_anchors(
    anchors_grid: torch.Tensor,
) -> torch.Tensor:
    """Return the explicit validity bit for each Gain patch pair.

    ``(-1,-1)`` is the collector's no-A* sentinel.  Anchor coordinates are
    integer native-grid cells; accepting floating coordinates would make the
    validity bit disagree with the crop/label alignment contract.
    """

    anchors = torch.as_tensor(anchors_grid)
    if anchors.dim() < 1 or int(anchors.shape[-1]) != 2:
        raise ValueError("gain patch anchors must end in [2]")
    if (
        anchors.dtype == torch.bool
        or anchors.is_floating_point()
        or anchors.is_complex()
    ):
        raise ValueError("gain patch anchors must use an integer dtype")
    return (anchors >= 0).all(dim=-1)


def gain_patch_eligible_area_m2(
    patch_features: torch.Tensor,
    *,
    patch_resolution_m: float,
    pooling_scale: int,
    eligible_channel: int = GAIN_PATH_PATCH_ELIGIBLE_CHANNEL,
) -> torch.Tensor:
    """Decode a Gain patch's candidate-local eligible area in square metres."""

    patch = torch.as_tensor(patch_features)
    if patch.dim() != 5:
        raise ValueError("gain patch must have shape [N,M,C,H,W]")
    channel = _coerce_gain_patch_channel(
        eligible_channel, source="Gain patch eligible area"
    )
    if channel >= int(patch.shape[-3]):
        raise ValueError("gain patch eligible channel is out of range")
    scale = int(pooling_scale)
    resolution = float(patch_resolution_m)
    if scale <= 0 or not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("gain patch resolution/pooling must be positive")
    value = patch.to(dtype=torch.float32)
    if patch.dtype == torch.uint8:
        value = value / float(GAIN_PATH_PATCH_ENCODING_MAX)
    elif not patch.is_floating_point():
        raise TypeError("gain patch must be uint8 or floating point")
    if not bool(torch.isfinite(value).all()) or bool(
        ((value < 0.0) | (value > 1.0)).any()
    ):
        raise ValueError("floating gain patch values must lie in [0,1]")
    capacity = float(scale**2)
    eligible_fraction = torch.round(value[..., channel, :, :] * capacity) / capacity
    return eligible_fraction.sum(dim=(-2, -1)) * (resolution**2)


def gain_patch_physical_upper_bound(
    patch_features: torch.Tensor,
    anchors_grid: torch.Tensor,
    frontier_gain_geometry: torch.Tensor | None,
    *,
    patch_resolution_m: float,
    pooling_scale: int,
    eligible_channel: int = GAIN_PATH_PATCH_ELIGIBLE_CHANNEL,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve the physical upper bound and validity bit for Gain pairs.

    Valid anchors use the patch's eligible area.  Invalid anchors use the
    complete decision-time pocket area reconstructed from
    ``frontier_gain_geometry``.  If an invalid anchor is encountered without
    geometry, this function fails closed instead of silently returning an
    impossible zero upper bound.
    """

    patch = torch.as_tensor(patch_features)
    anchors = torch.as_tensor(anchors_grid)
    if patch.dim() != 5:
        raise ValueError("gain patch must have shape [N,M,C,H,W]")
    pair_shape = tuple(int(v) for v in patch.shape[:2])
    if tuple(anchors.shape) != (*pair_shape, 2):
        raise ValueError(
            "gain patch anchors must align with patch pairs: "
            f"{tuple(anchors.shape)} != {(*pair_shape, 2)}"
        )
    valid = gain_patch_input_valid_from_anchors(anchors).to(device=patch.device)
    eligible = gain_patch_eligible_area_m2(
        patch,
        patch_resolution_m=patch_resolution_m,
        pooling_scale=pooling_scale,
        eligible_channel=eligible_channel,
    ).to(device=patch.device)
    if bool((~valid).any()):
        if frontier_gain_geometry is None:
            raise ValueError(
                "invalid Gain patch anchor requires frontier_gain_geometry "
                "for the physical-upper fallback"
            )
        geometry = torch.as_tensor(
            frontier_gain_geometry,
            device=patch.device,
            dtype=torch.float32,
        )
        if geometry.dim() == 2:
            if int(geometry.shape[0]) != pair_shape[1]:
                raise ValueError(
                    "frontier_gain_geometry frontier width does not match patch"
                )
            geometry = geometry.unsqueeze(0).expand(pair_shape[0], -1, -1)
        if tuple(geometry.shape[:2]) != pair_shape:
            raise ValueError(
                "frontier_gain_geometry must align with Gain patch pairs"
            )
        # Column 7 is the producer's explicit pocket-geometry validity bit.
        # An all-zero geometry row means "no decision-time pocket evidence",
        # not a trustworthy zero-area upper bound.  Refuse the fallback in
        # that case so a positive measured scalar cannot be silently trained
        # against an impossible capacity of zero.
        if int(geometry.shape[-1]) <= 7:
            raise ValueError(
                "invalid Gain patch anchor requires the full frontier_gain_geometry "
                "validity column"
            )
        geometry_valid = geometry[..., 7]
        if bool(
            (
                (~torch.isfinite(geometry_valid))
                | (geometry_valid < 0.0)
                | (geometry_valid > 1.0)
            ).any()
        ):
            raise ValueError(
                "frontier_gain_geometry validity column must lie in [0,1]"
            )
        invalid_geometry = (~valid) & (geometry_valid < 0.5)
        if bool(invalid_geometry.any()):
            raise ValueError(
                "invalid Gain patch anchor has no valid decision-time pocket geometry"
            )
        # The producer clips log-area at 2000 m^2.  A saturated feature is
        # therefore a lower bound, not a reconstructable physical upper; using
        # it here could cap a valid target below the true pocket capacity.
        saturated_geometry = (~valid) & (geometry[..., 0] >= 1.0)
        if bool(saturated_geometry.any()):
            raise ValueError(
                "invalid Gain patch anchor has saturated pocket geometry; "
                "an exact physical upper bound is unavailable"
            )
        pocket_upper = gain_pocket_area_upper_from_geometry(geometry)
        upper = torch.where(valid, eligible, pocket_upper)
    else:
        upper = eligible
    return upper.to(dtype=torch.float32), valid


def _sensor_range_m(env: Any) -> float:
    visual_env = getattr(env, "visual_env", None)
    candidates = (
        getattr(visual_env, "_lidar_max_range_m", None),
        getattr(visual_env, "lidar_max_range_m", None),
        getattr(env, "lidar_max_range_m", None),
    )
    for value in candidates:
        if value is not None and np.isfinite(float(value)) and float(value) > 0.0:
            return float(value)
    # EntryGraphLiteEnv's default.  A collection records the resolved value in
    # metadata, so a missing deployment sensor setting is still auditable.
    return 12.0


def gain_path_visibility_provenance(
    env: Any,
    *,
    execution_horizon_m: float,
    scan_spacing_m: float,
) -> dict[str, Any]:
    """Return the resolved causal-input contract stored with each sample."""

    visual_env = getattr(env, "visual_env", None)
    provenance = {
        "input_timing": "decision_time_server_belief",
        "planner": "belief_astar_truncated",
        "execution_horizon_m": float(execution_horizon_m),
        "scan_spacing_m": float(scan_spacing_m),
        "sensor_range_m": float(_sensor_range_m(env)),
        "num_beams": int(
            getattr(visual_env, "_lidar_num_beams", 360) or 360
        ),
        "known_obstacle_occlusion": True,
        "unknown_cells_transparent_upper_bound": True,
        "branch_after_state_used": False,
        "hidden_ground_truth_used": False,
    }
    if (
        str(getattr(visual_env, "planner_map_source", "ground_truth")).strip().lower()
        == "belief_free"
    ):
        provenance.update(
            {
                "planner": "belief_free_astar_truncated",
                "planner_map_source": "server_global_belief",
                "planner_unknown_policy": str(
                    getattr(visual_env, "planner_unknown_policy", "blocked")
                ),
                "planner_inflation_radius_m": float(
                    getattr(visual_env, "planner_inflation_radius_m", 0.0)
                ),
                "unknown_cells_transparent_upper_bound": False,
            }
        )
    return provenance


def _gain_patch_pool_scale(
    native_resolution_m: float,
    requested_patch_resolution_m: float,
) -> tuple[int, float]:
    """Resolve an integer native-grid pooling factor for physical area sums."""

    native = max(float(native_resolution_m), 1.0e-6)
    requested = max(float(requested_patch_resolution_m), native)
    scale = max(int(round(requested / native)), 1)
    if scale * scale > 255:
        raise ValueError(
            "gain patch pooling bin exceeds uint8 discovery-count capacity"
        )
    return scale, float(scale * native)


def gain_path_patch_provenance(
    env: Any,
    *,
    execution_horizon_m: float,
    scan_spacing_m: float,
    patch_size: int = GAIN_PATH_PATCH_SIZE,
    patch_resolution_m: float = GAIN_PATH_PATCH_RESOLUTION_M,
    eligible_channel: int = GAIN_PATH_PATCH_ELIGIBLE_CHANNEL,
) -> dict[str, Any]:
    """Return the causal contract for the PONI/OccAnt-style Gain raster."""

    native_resolution = _map_resolution(env)
    pooling_scale, resolved_resolution = _gain_patch_pool_scale(
        native_resolution,
        patch_resolution_m,
    )
    channel = _coerce_gain_patch_channel(
        eligible_channel, source="Gain patch provenance"
    )
    visual_env = getattr(env, "visual_env", None)
    provenance = {
        "input_timing": "decision_time_server_belief",
        "planner": "belief_astar_truncated",
        "anchor": "truncated_path_endpoint",
        "alignment": "allocentric_axis_aligned",
        "execution_horizon_m": float(execution_horizon_m),
        "scan_spacing_m": float(scan_spacing_m),
        "sensor_range_m": float(_sensor_range_m(env)),
        "num_beams": int(
            getattr(getattr(env, "visual_env", None), "_lidar_num_beams", 360)
            or 360
        ),
        "patch_size": int(patch_size),
        "native_resolution_m": float(native_resolution),
        "pooling_scale": int(pooling_scale),
        "patch_resolution_m": float(resolved_resolution),
        "extent_m": float(int(patch_size) * resolved_resolution),
        "channels": list(GAIN_PATH_PATCH_CHANNELS),
        # Persist the exact physical-area channel used for the upper-bound
        # sidecar.  A model may deliberately choose a different channel, so
        # consumers must compare this value with their resolved head config.
        "eligible_channel": channel,
        "eligible_channel_name": GAIN_PATH_PATCH_CHANNELS[channel],
        "encoding": "uint8_fraction_0_255",
        "known_obstacle_occlusion": True,
        "unknown_cells_transparent_upper_bound": True,
        "branch_after_state_used": False,
        "hidden_ground_truth_used": False,
    }
    if (
        str(getattr(visual_env, "planner_map_source", "ground_truth")).strip().lower()
        == "belief_free"
    ):
        provenance.update(
            {
                "planner": "belief_free_astar_truncated",
                "planner_map_source": "server_global_belief",
                "planner_unknown_policy": str(
                    getattr(visual_env, "planner_unknown_policy", "blocked")
                ),
                "planner_inflation_radius_m": float(
                    getattr(visual_env, "planner_inflation_radius_m", 0.0)
                ),
                "unknown_cells_transparent_upper_bound": False,
            }
        )
    return provenance


def _path_samples_at_spacing(
    path: Sequence[Sequence[int]],
    resolution: float,
    execution_horizon_m: float,
    scan_spacing_m: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return future scan cells and the complete truncated A* prefix.

    The decision-state scan at distance zero is excluded whenever the robot
    can move.  Samples therefore represent scans caused by executing the
    candidate rather than already-observed evidence.
    """

    points = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    if points.size == 0:
        empty = np.zeros((0, 2), dtype=np.int64)
        return empty, empty, 0.0, 0.0
    if points.shape[0] == 1:
        cell = np.rint(points).astype(np.int64)
        return cell, cell, 0.0, 0.0

    segment_m = np.linalg.norm(points[1:] - points[:-1], axis=1) * resolution
    cumulative_m = np.concatenate(([0.0], np.cumsum(segment_m)))
    total_m = float(cumulative_m[-1])
    traversed_m = min(max(float(execution_horizon_m), 0.0), total_m)
    prefix_end = int(np.searchsorted(cumulative_m, traversed_m, side="right"))
    prefix = points[: max(prefix_end, 1)]
    if cumulative_m[min(prefix_end, points.shape[0] - 1)] > traversed_m + 1.0e-6:
        prefix = points[: max(prefix_end, 1)]
    elif prefix_end < points.shape[0]:
        prefix = points[: prefix_end + 1]

    spacing = max(float(scan_spacing_m), resolution)
    if traversed_m <= 1.0e-8:
        requested = np.asarray([0.0], dtype=np.float64)
    else:
        requested = np.arange(spacing, traversed_m + 1.0e-8, spacing)
        if requested.size == 0 or requested[-1] < traversed_m - 1.0e-6:
            requested = np.append(requested, traversed_m)
    indices = np.searchsorted(cumulative_m, requested, side="left")
    indices = np.clip(indices, 0, points.shape[0] - 1)
    samples = np.rint(points[indices]).astype(np.int64)
    if samples.shape[0] > 1:
        keep = np.ones(samples.shape[0], dtype=bool)
        keep[1:] = np.any(samples[1:] != samples[:-1], axis=1)
        samples = samples[keep]
    return samples, np.rint(prefix).astype(np.int64), traversed_m, total_m


def _visible_pocket_ids_from_scan(
    grid: np.ndarray,
    scan_cell: np.ndarray,
    pocket_bitmap: np.ndarray,
    sensor_range_m: float,
    resolution: float,
    *,
    num_beams: int,
) -> np.ndarray:
    """Known-map ray upper bound for pocket cells visible from one scan.

    Unknown cells are deliberately transparent: only decision-time known
    obstacles stop a ray.  The result is thus an optimistic upper bound, never
    hidden-map truth.  A learned residual later corrects hidden obstacles and
    execution mismatch.
    """

    height, width = grid.shape
    sx, sy = int(scan_cell[0]), int(scan_cell[1])
    if not (0 <= sx < width and 0 <= sy < height):
        return np.zeros((0,), dtype=np.int64)
    max_cells = max(int(np.ceil(float(sensor_range_m) / resolution)), 1)
    angles = np.linspace(-np.pi, np.pi, max(int(num_beams), 8), endpoint=False)
    radii = np.arange(max_cells + 1, dtype=np.float64)
    xs = np.rint(sx + np.cos(angles)[:, None] * radii[None, :]).astype(np.int64)
    ys = np.rint(sy + np.sin(angles)[:, None] * radii[None, :]).astype(np.int64)
    in_bounds = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    safe_x = np.clip(xs, 0, width - 1)
    safe_y = np.clip(ys, 0, height - 1)
    blockers = ~in_bounds | (grid[safe_y, safe_x] > 0)
    # An occupied cell and every cell behind it are not visible.
    clear = np.cumsum(blockers, axis=1) == 0
    pocket = in_bounds & clear & pocket_bitmap[safe_y, safe_x]
    if not bool(pocket.any()):
        return np.zeros((0,), dtype=np.int64)
    return np.unique(safe_y[pocket] * width + safe_x[pocket])


def _log_area_norm(area_m2: float) -> float:
    return float(
        np.clip(
            np.log1p(max(float(area_m2), 0.0))
            / np.log1p(GAIN_VISIBILITY_AREA_LOG_NORM_M2),
            0.0,
            1.0,
        )
    )


def gain_path_visibility_features(
    env: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
    *,
    execution_horizon_m: float,
    scan_spacing_m: float = 1.0,
    sensor_range_m: float | None = None,
    num_beams: int | None = None,
) -> torch.Tensor:
    """Return ``[N, M, 14]`` path-conditioned Gain evidence.

    Every value is computed from the decision-time server belief: a truncated
    belief-A* path, the frontier's connected unknown pocket, known obstacle
    occlusion, and the configured lidar horizon.  No branch after-state or
    ground-truth map is read.
    """

    horizon = float(execution_horizon_m)
    if not np.isfinite(horizon) or horizon <= 0.0:
        raise ValueError("execution_horizon_m must be positive and finite")
    output = np.zeros(
        (len(robot_names), int(num_frontiers), GAIN_PATH_VISIBILITY_DIM),
        dtype=np.float32,
    )
    grid_value = getattr(env, "server_global_map", None)
    visual_env = getattr(env, "visual_env", None)
    if (
        grid_value is None
        or visual_env is None
        or not hasattr(visual_env, "world_to_grid")
        or not hasattr(env, "frontier_pocket_cells")
    ):
        return torch.from_numpy(output)
    grid = np.asarray(grid_value)
    if grid.ndim != 2:
        return torch.from_numpy(output)

    from graph_scorer.grid_planner import fast_astar_on_grid

    resolution = _map_resolution(env)
    planning_grid = _decision_planning_grid(env, grid, resolution)
    resolved_range = max(
        float(_sensor_range_m(env) if sensor_range_m is None else sensor_range_m),
        resolution,
    )
    resolved_beams = int(
        num_beams
        if num_beams is not None
        else getattr(visual_env, "_lidar_num_beams", 360) or 360
    )
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    server_positions = getattr(env, "_server_robot_positions", {}) or {}
    true_positions = getattr(env, "robot_positions_dict", {}) or {}
    height, width = grid.shape

    pockets: list[np.ndarray | None] = []
    pocket_bitmaps: list[np.ndarray | None] = []
    target_grids: list[tuple[int, int] | None] = []
    for frontier in frontiers[: int(num_frontiers)]:
        target_xy = _frontier_xy(frontier)
        target_grid = _world_to_grid(env, target_xy)
        try:
            cells_value = env.frontier_pocket_cells(target_xy)
        except Exception:
            cells_value = None
        if target_grid is None or cells_value is None:
            pockets.append(None)
            pocket_bitmaps.append(None)
            target_grids.append(target_grid)
            continue
        cells = np.asarray(cells_value, dtype=np.int64).reshape(-1, 2)
        in_bounds = (
            (cells[:, 0] >= 0)
            & (cells[:, 0] < width)
            & (cells[:, 1] >= 0)
            & (cells[:, 1] < height)
        )
        cells = cells[in_bounds]
        if cells.size == 0:
            pockets.append(None)
            pocket_bitmaps.append(None)
            target_grids.append(target_grid)
            continue
        bitmap = np.zeros((height, width), dtype=bool)
        bitmap[cells[:, 1], cells[:, 0]] = True
        pockets.append(cells)
        pocket_bitmaps.append(bitmap)
        target_grids.append(target_grid)

    for robot_idx, robot_name in enumerate(robot_names):
        position = server_positions.get(robot_name, true_positions.get(robot_name))
        if position is None:
            continue
        try:
            start = visual_env.world_to_grid(float(position[0]), float(position[1]))
        except Exception:
            continue
        for frontier_idx in range(min(int(num_frontiers), len(frontiers))):
            cells = pockets[frontier_idx]
            bitmap = pocket_bitmaps[frontier_idx]
            target = target_grids[frontier_idx]
            if cells is None or bitmap is None or target is None:
                continue
            try:
                plan = fast_astar_on_grid(
                    planning_grid, start, target, resolution
                )
            except Exception:
                plan = None
            if plan is None or not getattr(plan, "path", None):
                continue
            samples, prefix, traversed_m, total_m = _path_samples_at_spacing(
                plan.path,
                resolution,
                horizon,
                scan_spacing_m,
            )
            if samples.size == 0:
                continue

            visible_by_scan = [
                _visible_pocket_ids_from_scan(
                    grid,
                    scan,
                    bitmap,
                    resolved_range,
                    resolution,
                    num_beams=resolved_beams,
                )
                for scan in samples
            ]
            nonempty = [value for value in visible_by_scan if value.size]
            union_ids = (
                np.unique(np.concatenate(nonempty))
                if nonempty
                else np.zeros((0,), dtype=np.int64)
            )
            first_ids = visible_by_scan[0]
            endpoint_ids = visible_by_scan[-1]
            pocket_count = max(int(cells.shape[0]), 1)
            cell_area_m2 = resolution * resolution
            union_area_m2 = float(union_ids.size) * cell_area_m2
            endpoint_area_m2 = float(endpoint_ids.size) * cell_area_m2
            first_area_m2 = float(first_ids.size) * cell_area_m2

            samples_float = samples.astype(np.float64)
            delta = cells.astype(np.float64)[:, None, :] - samples_float[None, :, :]
            nearest_m = np.linalg.norm(delta, axis=-1).min(axis=1) * resolution
            endpoint_distance_m = float(
                np.linalg.norm(samples_float[-1] - np.asarray(target, dtype=np.float64))
                * resolution
            )
            prefix_valid = (
                (prefix[:, 0] >= 0)
                & (prefix[:, 0] < width)
                & (prefix[:, 1] >= 0)
                & (prefix[:, 1] < height)
            )
            prefix_values = grid[prefix[prefix_valid, 1], prefix[prefix_valid, 0]]
            path_unknown_fraction = (
                float((prefix_values < 0).mean()) if prefix_values.size else 0.0
            )
            reached = float(total_m <= horizon + resolution)
            output[robot_idx, frontier_idx] = np.asarray(
                [
                    _log_area_norm(union_area_m2),
                    float(union_ids.size) / pocket_count,
                    _log_area_norm(endpoint_area_m2),
                    float(endpoint_ids.size) / pocket_count,
                    _log_area_norm(first_area_m2),
                    float(max(union_ids.size - endpoint_ids.size, 0)) / pocket_count,
                    np.clip(traversed_m / horizon, 0.0, 1.0),
                    np.clip((total_m - traversed_m) / max(total_m, resolution), 0.0, 1.0),
                    np.clip(endpoint_distance_m / resolved_range, 0.0, 1.0),
                    np.clip(float(nearest_m.min()) / resolved_range, 0.0, 1.0),
                    np.clip(float(nearest_m.mean()) / resolved_range, 0.0, 1.0),
                    np.clip(path_unknown_fraction, 0.0, 1.0),
                    reached,
                    1.0,
                ],
                dtype=np.float32,
            )
    return torch.from_numpy(output)


def _gain_patch_origin(
    anchor_grid: Sequence[int],
    patch_size: int,
    pooling_scale: int,
) -> tuple[int, int]:
    anchor_x, anchor_y = int(anchor_grid[0]), int(anchor_grid[1])
    half_span = (int(patch_size) // 2) * int(pooling_scale)
    bin_half = int(pooling_scale) // 2
    return anchor_x - half_span - bin_half, anchor_y - half_span - bin_half


def _crop_pool_mask(
    mask: np.ndarray,
    *,
    origin_xy: tuple[int, int],
    patch_size: int,
    pooling_scale: int,
    preserve_marker: bool = False,
) -> np.ndarray:
    """Crop/pad a global mask and pool it into a fixed physical raster."""

    patch_size = int(patch_size)
    pooling_scale = int(pooling_scale)
    native_span = patch_size * pooling_scale
    crop = np.zeros((native_span, native_span), dtype=np.float32)
    x0, y0 = int(origin_xy[0]), int(origin_xy[1])
    x1, y1 = x0 + native_span, y0 + native_span
    src_x0, src_y0 = max(x0, 0), max(y0, 0)
    src_x1, src_y1 = min(x1, int(mask.shape[1])), min(y1, int(mask.shape[0]))
    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0, dst_y0 = src_x0 - x0, src_y0 - y0
        crop[
            dst_y0 : dst_y0 + (src_y1 - src_y0),
            dst_x0 : dst_x0 + (src_x1 - src_x0),
        ] = np.asarray(mask[src_y0:src_y1, src_x0:src_x1], dtype=np.float32)
    blocks = crop.reshape(
        patch_size,
        pooling_scale,
        patch_size,
        pooling_scale,
    )
    if preserve_marker:
        return blocks.max(axis=(1, 3))
    return blocks.mean(axis=(1, 3))


def _point_bitmap(
    shape: tuple[int, int],
    points: Sequence[Sequence[int]] | np.ndarray,
) -> np.ndarray:
    bitmap = np.zeros(shape, dtype=bool)
    values = np.asarray(points, dtype=np.int64).reshape(-1, 2)
    if values.size == 0:
        return bitmap
    keep = (
        (values[:, 0] >= 0)
        & (values[:, 0] < shape[1])
        & (values[:, 1] >= 0)
        & (values[:, 1] < shape[0])
    )
    values = values[keep]
    if values.size:
        bitmap[values[:, 1], values[:, 0]] = True
    return bitmap


def gain_path_patch_features(
    env: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
    *,
    execution_horizon_m: float,
    scan_spacing_m: float = 1.0,
    patch_size: int = GAIN_PATH_PATCH_SIZE,
    patch_resolution_m: float = GAIN_PATH_PATCH_RESOLUTION_M,
    sensor_range_m: float | None = None,
    num_beams: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a causal local occupancy raster for every robot-frontier pair.

    The returned feature tensor is uint8 ``[N,M,C,H,W]`` with fraction
    channels encoded on ``[0,255]``.  The second tensor stores the native-grid
    anchor ``[N,M,2]`` used only to align branch-derived label rasters.  No
    branch state or hidden ground-truth map is accessed here.
    """

    horizon = float(execution_horizon_m)
    if not np.isfinite(horizon) or horizon <= 0.0:
        raise ValueError("execution_horizon_m must be positive and finite")
    patch_size = int(patch_size)
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    output = np.zeros(
        (
            len(robot_names),
            int(num_frontiers),
            GAIN_PATH_PATCH_DIM,
            patch_size,
            patch_size,
        ),
        dtype=np.uint8,
    )
    anchors = np.full(
        (len(robot_names), int(num_frontiers), 2),
        -1,
        dtype=np.int64,
    )
    grid_value = getattr(env, "server_global_map", None)
    visual_env = getattr(env, "visual_env", None)
    if (
        grid_value is None
        or visual_env is None
        or not hasattr(visual_env, "world_to_grid")
        or not hasattr(env, "frontier_pocket_cells")
    ):
        return torch.from_numpy(output), torch.from_numpy(anchors)
    grid = np.asarray(grid_value)
    if grid.ndim != 2:
        return torch.from_numpy(output), torch.from_numpy(anchors)

    from graph_scorer.grid_planner import fast_astar_on_grid

    resolution = _map_resolution(env)
    planning_grid = _decision_planning_grid(env, grid, resolution)
    pooling_scale, _ = _gain_patch_pool_scale(resolution, patch_resolution_m)
    resolved_range = max(
        float(_sensor_range_m(env) if sensor_range_m is None else sensor_range_m),
        resolution,
    )
    resolved_beams = int(
        num_beams
        if num_beams is not None
        else getattr(visual_env, "_lidar_num_beams", 360) or 360
    )
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    server_positions = getattr(env, "_server_robot_positions", {}) or {}
    true_positions = getattr(env, "robot_positions_dict", {}) or {}
    height, width = grid.shape

    frontier_data: list[
        tuple[tuple[int, int] | None, np.ndarray | None, np.ndarray | None]
    ] = []
    for frontier in frontiers[: int(num_frontiers)]:
        target_xy = _frontier_xy(frontier)
        target_grid = _world_to_grid(env, target_xy)
        try:
            cells_value = env.frontier_pocket_cells(target_xy)
        except Exception:
            cells_value = None
        if target_grid is None or cells_value is None:
            frontier_data.append((target_grid, None, None))
            continue
        cells = np.asarray(cells_value, dtype=np.int64).reshape(-1, 2)
        in_bounds = (
            (cells[:, 0] >= 0)
            & (cells[:, 0] < width)
            & (cells[:, 1] >= 0)
            & (cells[:, 1] < height)
        )
        cells = np.unique(cells[in_bounds], axis=0)
        if cells.size == 0:
            frontier_data.append((target_grid, None, None))
            continue
        bitmap = _point_bitmap((height, width), cells)
        frontier_data.append((target_grid, cells, bitmap))

    known_free = grid == 0
    known_occupied = grid > 0
    unknown = grid < 0
    all_robot_grids: dict[str, tuple[int, int]] = {}
    for name in robot_names:
        position = server_positions.get(name, true_positions.get(name))
        if position is not None:
            converted = _world_to_grid(
                env,
                (float(position[0]), float(position[1])),
            )
            if converted is not None:
                all_robot_grids[str(name)] = converted

    for robot_idx, robot_name in enumerate(robot_names):
        start = all_robot_grids.get(str(robot_name))
        if start is None:
            continue
        other_points = [
            value for name, value in all_robot_grids.items() if name != str(robot_name)
        ]
        other_bitmap = _point_bitmap((height, width), other_points)
        for frontier_idx in range(min(int(num_frontiers), len(frontiers))):
            target, cells, pocket_bitmap = frontier_data[frontier_idx]
            if target is None or cells is None or pocket_bitmap is None:
                continue
            try:
                plan = fast_astar_on_grid(
                    planning_grid, start, target, resolution
                )
            except Exception:
                plan = None
            if plan is None or not getattr(plan, "path", None):
                continue
            samples, prefix, _, _ = _path_samples_at_spacing(
                plan.path,
                resolution,
                horizon,
                scan_spacing_m,
            )
            if samples.size == 0 or prefix.size == 0:
                continue
            anchor = np.asarray(samples[-1], dtype=np.int64)
            anchors[robot_idx, frontier_idx] = anchor
            origin = _gain_patch_origin(anchor, patch_size, pooling_scale)

            visible_ids = [
                _visible_pocket_ids_from_scan(
                    grid,
                    scan,
                    pocket_bitmap,
                    resolved_range,
                    resolution,
                    num_beams=resolved_beams,
                )
                for scan in samples
            ]
            visible_ids = [value for value in visible_ids if value.size]
            visible_bitmap = np.zeros((height, width), dtype=bool)
            if visible_ids:
                union_ids = np.unique(np.concatenate(visible_ids))
                visible_bitmap[
                    union_ids // width,
                    union_ids % width,
                ] = True

            channel_masks = (
                (known_free, False),
                (known_occupied, False),
                (unknown, False),
                (pocket_bitmap & unknown, False),
                (visible_bitmap & unknown, False),
                (_point_bitmap((height, width), prefix), True),
                (_point_bitmap((height, width), [start]), True),
                (_point_bitmap((height, width), samples), True),
                (_point_bitmap((height, width), [target]), True),
                (other_bitmap, True),
            )
            for channel, (mask, preserve_marker) in enumerate(channel_masks):
                pooled = _crop_pool_mask(
                    mask,
                    origin_xy=origin,
                    patch_size=patch_size,
                    pooling_scale=pooling_scale,
                    preserve_marker=preserve_marker,
                )
                output[robot_idx, frontier_idx, channel] = np.rint(
                    np.clip(pooled, 0.0, 1.0)
                    * GAIN_PATH_PATCH_ENCODING_MAX
                ).astype(np.uint8)
    return torch.from_numpy(output), torch.from_numpy(anchors)


def gain_discovery_patch_counts(
    before_grid: np.ndarray,
    after_grid: np.ndarray,
    pocket_cells: np.ndarray,
    anchor_grid: Sequence[int],
    *,
    native_resolution_m: float,
    patch_size: int = GAIN_PATH_PATCH_SIZE,
    patch_resolution_m: float = GAIN_PATH_PATCH_RESOLUTION_M,
    decision_hidden_grid: np.ndarray | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Rasterize the branch label without changing the causal input contract.

    Each uint8 pixel stores the exact number of native decision-pocket cells
    that were hidden at the frozen decision boundary, unknown before branch
    execution and known afterwards.  ``decision_hidden_grid`` is the frozen
    server belief; branch replays may never expand supervision to cells that
    were already observed there.  Multiplying the tensor sum by
    ``native_resolution_m**2`` therefore recovers the captured physical
    coverage gain in square metres.  The two counts are captured and total
    opened cells, allowing a data gate to reject cropped labels.
    """

    before = np.asarray(before_grid)
    after = np.asarray(after_grid)
    if before.ndim != 2 or after.shape != before.shape:
        raise ValueError("before_grid and after_grid must have the same 2-D shape")
    decision_hidden = None
    if decision_hidden_grid is not None:
        decision_hidden = np.asarray(decision_hidden_grid)
        if decision_hidden.ndim != 2 or decision_hidden.shape != before.shape:
            raise ValueError(
                "decision_hidden_grid must align with branch before/after grids"
            )
    patch_size = int(patch_size)
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    anchor = np.asarray(anchor_grid, dtype=np.int64).reshape(-1)
    if anchor.shape != (2,) or bool((anchor < 0).any()):
        # The caller must skip dense supervision for a no-path candidate and
        # use the scalar physical-upper fallback instead.  Cropping (-1,-1)
        # would silently map the label to the top-left corner.
        raise ValueError(
            "gain discovery patch requires a valid non-negative anchor"
        )
    pooling_scale, _ = _gain_patch_pool_scale(
        native_resolution_m,
        patch_resolution_m,
    )
    cells = np.asarray(pocket_cells, dtype=np.int64).reshape(-1, 2)
    if cells.size == 0:
        empty = torch.zeros((patch_size, patch_size), dtype=torch.uint8)
        return empty, 0, 0
    cells = np.unique(cells, axis=0)
    in_bounds = (
        (cells[:, 0] >= 0)
        & (cells[:, 0] < before.shape[1])
        & (cells[:, 1] >= 0)
        & (cells[:, 1] < before.shape[0])
    )
    cells = cells[in_bounds]
    opened_mask = (before[cells[:, 1], cells[:, 0]] < 0) & (
        after[cells[:, 1], cells[:, 0]] >= 0
    )
    if decision_hidden is not None:
        opened_mask &= decision_hidden[cells[:, 1], cells[:, 0]] < 0
    opened = cells[opened_mask]
    total_opened = int(opened.shape[0])
    counts = np.zeros((patch_size, patch_size), dtype=np.int64)
    if total_opened:
        x0, y0 = _gain_patch_origin(anchor_grid, patch_size, pooling_scale)
        local_x = opened[:, 0] - x0
        local_y = opened[:, 1] - y0
        inside = (
            (local_x >= 0)
            & (local_x < patch_size * pooling_scale)
            & (local_y >= 0)
            & (local_y < patch_size * pooling_scale)
        )
        bins_x = local_x[inside] // pooling_scale
        bins_y = local_y[inside] // pooling_scale
        np.add.at(counts, (bins_y, bins_x), 1)
    max_capacity = pooling_scale * pooling_scale
    if int(counts.max(initial=0)) > max_capacity:
        raise ValueError("gain discovery patch contains more cells than a bin can hold")
    captured = int(counts.sum())
    return torch.from_numpy(counts.astype(np.uint8)), captured, total_opened


def _grid_line(start: tuple[int, int], end: tuple[int, int]) -> np.ndarray:
    steps = max(abs(int(end[0]) - int(start[0])), abs(int(end[1]) - int(start[1]))) + 1
    if steps <= 1:
        return np.asarray([[int(start[0]), int(start[1])]], dtype=np.int64)
    x = np.rint(np.linspace(start[0], end[0], steps)).astype(np.int64)
    y = np.rint(np.linspace(start[1], end[1], steps)).astype(np.int64)
    cells = np.stack((x, y), axis=1)
    keep = np.ones(cells.shape[0], dtype=bool)
    keep[1:] = np.any(cells[1:] != cells[:-1], axis=1)
    return cells[keep]


def _longest_true_run(values: np.ndarray) -> int:
    best = current = 0
    for value in np.asarray(values, dtype=bool).tolist():
        current = current + 1 if value else 0
        best = max(best, current)
    return int(best)


def _radio_geometry(
    env: Any,
    endpoint_xy: np.ndarray,
    base_xy: np.ndarray,
    comm_range_m: float,
) -> np.ndarray:
    grid = getattr(env, "server_global_map", None)
    start_grid = _world_to_grid(env, (float(base_xy[0]), float(base_xy[1])))
    end_grid = _world_to_grid(env, (float(endpoint_xy[0]), float(endpoint_xy[1])))
    if grid is None or start_grid is None or end_grid is None:
        return np.zeros(COMM_PATH_GEOMETRY_DIM, dtype=np.float32)
    grid = np.asarray(grid)
    if grid.ndim != 2:
        return np.zeros(COMM_PATH_GEOMETRY_DIM, dtype=np.float32)
    cells = _grid_line(start_grid, end_grid)
    in_bounds = (
        (cells[:, 0] >= 0)
        & (cells[:, 0] < grid.shape[1])
        & (cells[:, 1] >= 0)
        & (cells[:, 1] < grid.shape[0])
    )
    cells = cells[in_bounds]
    if cells.size == 0:
        return np.zeros(COMM_PATH_GEOMETRY_DIM, dtype=np.float32)
    values = grid[cells[:, 1], cells[:, 0]]
    free = values == 0
    occupied = values > 0
    unknown = values < 0
    nonfree = ~free

    corridor_cells = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            shifted = cells + np.asarray([dx, dy], dtype=np.int64)
            valid = (
                (shifted[:, 0] >= 0)
                & (shifted[:, 0] < grid.shape[1])
                & (shifted[:, 1] >= 0)
                & (shifted[:, 1] < grid.shape[0])
            )
            corridor_cells.append(shifted[valid])
    corridor = np.concatenate(corridor_cells, axis=0)
    corridor_values = grid[corridor[:, 1], corridor[:, 0]]
    distance_m = float(np.linalg.norm(endpoint_xy[:2] - base_xy[:2]))
    count = float(values.size)
    return np.asarray(
        [
            np.clip(distance_m / max(float(comm_range_m), 1.0e-6), 0.0, 1.0),
            float(free.sum()) / count,
            float(occupied.sum()) / count,
            float(unknown.sum()) / count,
            float(_longest_true_run(nonfree)) / count,
            float(not bool(occupied.any())),
            float((corridor_values > 0).mean()),
            1.0,
        ],
        dtype=np.float32,
    )


def comm_path_geometry_features(
    env: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
    belief_astar_distance_m: torch.Tensor,
    *,
    execution_horizon_m: float | None,
) -> torch.Tensor:
    """Return ``[N, M, 8]`` PropEM-inspired candidate radio evidence.

    The endpoint projection matches the analytic communication rule.  Radio
    features include distance, free/occupied/unknown ray fractions, longest
    non-free run, known line-of-sight, a 3-cell corridor obstacle fraction,
    and a validity bit.
    """

    output = np.zeros(
        (len(robot_names), int(num_frontiers), COMM_PATH_GEOMETRY_DIM),
        dtype=np.float32,
    )
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    server_positions = getattr(env, "_server_robot_positions", {}) or {}
    true_positions = getattr(env, "robot_positions_dict", {}) or {}
    base_xy = np.asarray(getattr(env, "_base_station_xy", (0.0, 0.0)), dtype=np.float64)[:2]
    configured_range = getattr(env, "comm_max_range_m", None)
    for robot_idx, robot_name in enumerate(robot_names):
        position = server_positions.get(robot_name, true_positions.get(robot_name))
        if position is None:
            continue
        start = np.asarray(position, dtype=np.float64).reshape(-1)[:2]
        comm_range = configured_range
        if comm_range is None:
            engine = (getattr(env, "_resource_engines", {}) or {}).get(robot_name)
            model = getattr(engine, "comm_qos_model", None)
            comm_range = getattr(model, "max_range_meters", 25.3)
        comm_range = max(float(comm_range or 25.3), 1.0e-6)
        for frontier_idx, frontier in enumerate(frontiers[: int(num_frontiers)]):
            target = np.asarray(_frontier_xy(frontier), dtype=np.float64)
            astar_distance = float(belief_astar_distance_m[robot_idx, frontier_idx].item())
            if execution_horizon_m is None or not np.isfinite(astar_distance):
                fraction = 1.0
            else:
                fraction = float(
                    np.clip(float(execution_horizon_m) / max(astar_distance, 1.0e-6), 0.0, 1.0)
                )
            endpoint = start + fraction * (target - start)
            output[robot_idx, frontier_idx] = _radio_geometry(
                env, endpoint, base_xy, comm_range
            )
    return torch.from_numpy(output)


# Camera-coverage saturation of the candidate's KNOWN-FREE neighbourhood.
# Validated 2026-07-31 (v45 C-B = -0.0129, scene-bootstrap CI [-0.0231, -0.0016],
# reproduced by the v45b channel probe).  The v45b variant test showed the
# unknown-pocket masks carry NO increment over the existing visibility sidecar
# (their information is already in the pocket-visibility columns); the signal
# unique to the camera is how much of the already-mapped free space around the
# candidate its RGB-D evidence has covered.  Evidence source is the CAUSAL
# server-arrived frame belief (`visual_world_belief`), never ground truth.
CAMERA_SEEN_COVERAGE_SCHEMA = "camera_seen_coverage.v1"
CAMERA_SEEN_COVERAGE_COLUMNS = (
    "known_free_area_log_norm",
    "camera_seen_known_free_area_log_norm",
    "camera_seen_known_free_fraction",
    "camera_seen_fraction_times_area_log_norm",
)
CAMERA_SEEN_COVERAGE_DIM = len(CAMERA_SEEN_COVERAGE_COLUMNS)
CAMERA_SEEN_KNOWN_FREE_CHANNEL = GAIN_PATH_PATCH_CHANNELS.index(
    "known_free_fraction"
)


def camera_seen_from_crops(
    known_free_patch: torch.Tensor,
    availability_patch: torch.Tensor,
    patch_valid_mask: torch.Tensor,
    *,
    cell_area_m2: float,
) -> torch.Tensor:
    """Pure math of the camera-seen coverage columns.

    ``known_free_patch``: [N, M, H, W] float in [0, 1] (channel
    ``known_free_fraction`` of ``gain_path_patch`` after uint8 decoding).
    ``availability_patch``: [N, M, H, W]; cells with value > 0 carry camera
    evidence (``semantic_availability`` from ``lazy_crop_pair_patches``).
    ``patch_valid_mask``: [N, M] or [N, M, 1] bool/float; invalid rows zero.
    """

    known_free = known_free_patch.to(torch.float32)
    seen_mask = (availability_patch.to(torch.float32) > 0).to(torch.float32)
    valid = patch_valid_mask
    if valid.dim() == 3:
        valid = valid[..., 0]
    valid = valid.to(torch.float32)
    mass_m2 = known_free.sum(dim=(-2, -1)) * float(cell_area_m2)
    seen_m2 = (known_free * seen_mask).sum(dim=(-2, -1)) * float(cell_area_m2)
    fraction = torch.where(
        mass_m2 > 0, seen_m2 / mass_m2.clamp_min(1.0e-9), torch.zeros_like(mass_m2)
    )
    norm = float(np.log1p(GAIN_VISIBILITY_AREA_LOG_NORM_M2))
    mass_log = torch.log1p(mass_m2.clamp_min(0.0)) / norm
    seen_log = torch.log1p(seen_m2.clamp_min(0.0)) / norm
    features = torch.stack(
        [mass_log, seen_log, fraction, fraction * mass_log], dim=-1
    )
    return (features * valid.unsqueeze(-1)).to(torch.float32)


def camera_seen_coverage_features(sample: Any) -> torch.Tensor:
    """Build the [N, M, 4] camera-seen coverage sidecar from one sample dict.

    Requires ``visual_world_belief``, ``gain_path_patch`` and
    ``gain_path_patch_anchor_grid``; all three are captured pre-decision from
    the delayed server belief, so this sidecar is a legal student input.
    """

    from .visual_world_belief import lazy_crop_pair_patches

    belief = sample.get("visual_world_belief")
    if belief is None:
        raise ValueError(
            "camera_seen_coverage requires sample['visual_world_belief']"
        )
    gain_patch = sample.get("gain_path_patch")
    anchors = sample.get("gain_path_patch_anchor_grid")
    if gain_patch is None or anchors is None:
        raise ValueError(
            "camera_seen_coverage requires gain_path_patch plus "
            "gain_path_patch_anchor_grid"
        )
    anchors = torch.as_tensor(anchors, dtype=torch.long)
    crop = lazy_crop_pair_patches(
        belief,
        anchors,
        patch_size=GAIN_PATH_PATCH_SIZE,
        patch_resolution_m=GAIN_PATH_PATCH_RESOLUTION_M,
        include_visual=True,
        include_semantic=True,
    )
    availability = torch.as_tensor(crop["semantic_availability"]).to(torch.float32)
    while availability.dim() > 4:
        availability = availability[:, :, 0]
    gain_patch = torch.as_tensor(gain_patch)
    known_free = gain_patch[:, :, CAMERA_SEEN_KNOWN_FREE_CHANNEL].to(torch.float32)
    if known_free.numel() and float(known_free.max()) > 1.5:
        known_free = known_free / float(GAIN_PATH_PATCH_ENCODING_MAX)
    if availability.shape[-2:] != known_free.shape[-2:]:
        raise ValueError(
            "camera availability window does not match gain_path_patch: "
            f"{tuple(availability.shape[-2:])} vs {tuple(known_free.shape[-2:])}"
        )
    cell_area = float(GAIN_PATH_PATCH_RESOLUTION_M * GAIN_PATH_PATCH_RESOLUTION_M)
    return camera_seen_from_crops(
        known_free,
        availability,
        torch.as_tensor(crop["patch_valid_mask"]),
        cell_area_m2=cell_area,
    )
