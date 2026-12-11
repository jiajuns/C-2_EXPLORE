"""Explicit pair-aware auxiliary feature extraction for prediction heads."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import torch
from torch_geometric.data import HeteroData

logger = logging.getLogger(__name__)
_warned_unnormalizable_locked_xy = False


def _parse_map_bounds(bounds: Any) -> Optional[tuple[float, float, float, float]]:
    """Accept ((x_min,x_max),(y_min,y_max)) or flat (x_min,x_max,y_min,y_max)."""
    try:
        if bounds is None:
            return None
        flat = list(bounds)
        if len(flat) == 2:
            (x_min, x_max), (y_min, y_max) = flat
        elif len(flat) == 4:
            x_min, x_max, y_min, y_max = flat
        else:
            return None
        return float(x_min), float(x_max), float(y_min), float(y_max)
    except Exception:
        return None


AUX_RESOURCE_SLICE = slice(16, 21)
AUX_EDGE_DIM = 7
PATH_PAIR_FEATURE_DIM = 6
PATH_TOPOLOGY_FEATURE_DIM = 6
SWITCH_FEATURE_DIM = 3
GAIN_TEAM_CONTEXT_DIM = 8
# World attention needs more than the legacy locked-target summary.  Append
# five explicit teammate resource means and four collaboration summaries:
# mean/min communication quality and mean/max predicted coverage overlap.
WORLD_TEAM_CONTEXT_DIM = GAIN_TEAM_CONTEXT_DIM + 5 + 4
DISTANCE_TO_BASE_DIM = 1
AUX_PAIR_FEATURE_DIM = AUX_EDGE_DIM + (AUX_RESOURCE_SLICE.stop - AUX_RESOURCE_SLICE.start) + SWITCH_FEATURE_DIM + DISTANCE_TO_BASE_DIM
# The memory ablation removes the three switch/history columns rather than
# retaining dead, permanently-zero parameters.  Current robot resources,
# robot-frontier edge evidence and the snapshot-level distance-to-base value
# remain legal decision-time inputs.
AUX_PAIR_FEATURE_DIM_MEMORYLESS = (
    AUX_EDGE_DIM
    + (AUX_RESOURCE_SLICE.stop - AUX_RESOURCE_SLICE.start)
    + DISTANCE_TO_BASE_DIM
)
AUX_PAIR_FEATURE_DIM_WITH_PATH = AUX_PAIR_FEATURE_DIM + PATH_PAIR_FEATURE_DIM + PATH_TOPOLOGY_FEATURE_DIM
# Optional camera-coverage saturation block (consequence_features.
# CAMERA_SEEN_COVERAGE_COLUMNS).  Default-off: it is appended only when the
# scorer explicitly passes the per-candidate payload, so legacy checkpoints
# and configs are bit-exact without it.
CAMERA_SEEN_PAIR_FEATURE_DIM = 4
AUX_PAIR_FEATURE_DIM_WITH_PATH_AND_CAMERA = (
    AUX_PAIR_FEATURE_DIM_WITH_PATH + CAMERA_SEEN_PAIR_FEATURE_DIM
)
COMM_BANDWIDTH_INDEX = 18
COMM_PACKET_LOSS_FACTOR_INDEX = 19
DISTANCE_NORM_INDEX = 2
VISITED_LAST_VISIT_INDEX = 5
VISITED_DEGREE_INDEX = 10
VISITED_DEAD_END_INDEX = 11
VISITED_BOTTLENECK_INDEX = 12
VISITED_NEARBY_FRONTIER_INDEX = 13


def camera_seen_pair_features(
    camera_data: Optional[Any],
    num_robots: int,
    num_frontiers: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return the [N, M, 4] camera-coverage block, or a zero-width tensor.

    ``camera_data`` is the pre-decision ``camera_seen_coverage`` sidecar
    (consequence_features.camera_seen_coverage_features).  Absent payload
    yields width 0 so the legacy layouts stay bit-exact.
    """

    if camera_data is None:
        return torch.zeros(num_robots, num_frontiers, 0, device=device, dtype=dtype)
    value = torch.as_tensor(camera_data, device=device, dtype=dtype)
    if (
        value.dim() != 3
        or int(value.size(0)) != num_robots
        or int(value.size(1)) != num_frontiers
        or int(value.size(2)) != CAMERA_SEEN_PAIR_FEATURE_DIM
    ):
        raise ValueError(
            "camera_seen_coverage must be [N, M, "
            f"{CAMERA_SEEN_PAIR_FEATURE_DIM}] with (N, M)="
            f"({num_robots}, {num_frontiers}), got {tuple(value.shape)}"
        )
    if not bool(torch.isfinite(value).all()):
        raise ValueError("camera_seen_coverage must be finite")
    return value


def build_aux_pair_features(
    graph_data: HeteroData,
    path_data: Optional[dict[str, Any]] = None,
    history_data: Optional[dict[str, Any]] = None,
    camera_data: Optional[Any] = None,
    public_keep_identity: Optional[Any] = None,
) -> torch.Tensor:
    """Build pair-aware auxiliary features for prediction heads.

    Base layout:
    - first 7 dims: robot->frontier edge attrs
    - next 5 dims: robot resource scalars [battery, compute, comm_bandwidth_norm,
      comm_packet_loss_factor, cargo]
    - next 3 dims: switch semantics [same_as_locked_target, locked_target_valid,
      steps_since_last_switch_norm]

    Optional path layout (when candidate ``path_scalar_features`` are present):
    - next 6 dims: candidate path scalars [path_exists, hop_count_norm,
      topo_dist_norm, euclidean_dist_norm, robot_anchor_valid, frontier_anchor_valid]

    Optional camera layout (when ``camera_data`` is passed):
    - final 4 dims: camera-coverage saturation of the candidate's known-free
      neighbourhood (consequence_features.CAMERA_SEEN_COVERAGE_COLUMNS)
    """
    robot_x = graph_data["robot"].x
    frontier_x = graph_data["frontier"].x
    edge_index = graph_data["robot", "to", "frontier"].edge_index
    edge_attr = graph_data["robot", "to", "frontier"].edge_attr

    num_robots = int(robot_x.size(0))
    num_frontiers = int(frontier_x.size(0))
    device = robot_x.device
    dtype = robot_x.dtype

    edge_dim = int(edge_attr.size(-1)) if edge_attr.numel() else AUX_EDGE_DIM
    resource_dim = AUX_RESOURCE_SLICE.stop - AUX_RESOURCE_SLICE.start
    if os.environ.get("V13_DEBIAS_LOCKED_SHORTCUT", "0") == "1":
        # Inference-time confounder debiasing: offline 5-step rollout snapshots
        # exhibit a strong horizon-mismatch correlation between same_as_locked_target
        # and near-cleared frontiers. Keeping the 3-D indicator during training absorbs
        # that sampling bias; zeroing it in shared aux pair features at 1-step online
        # inference yields unbiased spatial scores paired with explicit decoder hysteresis.
        switch_features = torch.zeros(
            num_robots,
            num_frontiers,
            SWITCH_FEATURE_DIM,
            device=device,
            dtype=dtype,
        )
    else:
        switch_features = switch_semantic_features(
            graph_data,
            history_data,
            num_robots,
            num_frontiers,
            device=device,
            dtype=dtype,
            public_keep_identity=public_keep_identity,
        )
    path_scalar = candidate_path_scalar_features(path_data, num_robots, num_frontiers, device=device, dtype=dtype)
    path_topology = candidate_path_topology_features(graph_data, path_data, num_robots, num_frontiers, device=device, dtype=dtype)
    camera_features = camera_seen_pair_features(camera_data, num_robots, num_frontiers, device=device, dtype=dtype)
    switch_dim = int(switch_features.size(-1)) if switch_features.numel() else 0
    path_scalar_dim = int(path_scalar.size(-1)) if path_scalar.numel() else 0
    path_topology_dim = int(path_topology.size(-1)) if path_topology.numel() else 0
    camera_dim = int(camera_features.size(-1))
    d2b_dim = DISTANCE_TO_BASE_DIM
    features = torch.zeros(num_robots, num_frontiers, edge_dim + resource_dim + switch_dim + d2b_dim + path_scalar_dim + path_topology_dim + camera_dim, device=device, dtype=dtype)

    if edge_index.numel() > 0:
        features[edge_index[0], edge_index[1], :edge_dim] = edge_attr.to(device=device, dtype=dtype)

    robot_resources = robot_x[:, AUX_RESOURCE_SLICE].to(device=device, dtype=dtype)
    if num_frontiers > 0:
        resource_start = edge_dim
        resource_end = resource_start + resource_dim
        features[:, :, resource_start:resource_end] = robot_resources.unsqueeze(1).expand(-1, num_frontiers, -1)
        cursor = resource_end
        if switch_dim > 0:
            features[:, :, cursor:cursor + switch_dim] = switch_features
            cursor += switch_dim
        if d2b_dim > 0 and isinstance(history_data, dict) and history_data.get("distance_to_base_norm") is not None:
            d2b = history_data["distance_to_base_norm"].to(device=device, dtype=dtype)
            features[:, :, cursor:cursor + d2b_dim] = d2b.unsqueeze(-1) if d2b.dim() == 2 else d2b
            cursor += d2b_dim
        elif d2b_dim > 0:
            cursor += d2b_dim  # leave zeros
        if path_scalar_dim > 0:
            features[:, :, cursor:cursor + path_scalar_dim] = path_scalar
            cursor += path_scalar_dim
        if path_topology_dim > 0:
            features[:, :, cursor:cursor + path_topology_dim] = path_topology
            cursor += path_topology_dim
        if camera_dim > 0:
            features[:, :, cursor:cursor + camera_dim] = camera_features

    return features


def switch_semantic_features(
    graph_data: HeteroData,
    history_data: Optional[dict[str, Any]],
    num_robots: int,
    num_frontiers: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    public_keep_identity: Optional[Any] = None,
) -> torch.Tensor:
    fitted = torch.zeros(num_robots, num_frontiers, SWITCH_FEATURE_DIM, device=device, dtype=dtype)
    if public_keep_identity is not None:
        # Explicit v2 is a decision-layer identity input.  It deliberately
        # bypasses all floating-point geometry matching and does not depend on
        # edge_index being complete.  This branch is opt-in; callers that do
        # not pass an identity retain the legacy bit-exact path below.
        from graph_scorer.switch_public_identity import validate_public_keep_identity

        identity = validate_public_keep_identity(
            public_keep_identity,
            expected_shape=(num_robots, num_frontiers),
        )
        fitted[..., 0] = identity.public_same_mask.to(device=device, dtype=dtype)
        fitted[..., 1] = identity.locked_target_present.to(
            device=device, dtype=dtype
        ).unsqueeze(1)
        if not isinstance(history_data, dict):
            return fitted
        target_changed = history_data.get("history_target_changed")
        history_mask = history_data.get("history_mask")
        if target_changed is None or history_mask is None:
            return fitted
        target_changed = torch.as_tensor(
            target_changed, device=device, dtype=torch.bool
        )
        history_mask = torch.as_tensor(history_mask, device=device, dtype=torch.bool)
        if target_changed.dim() != 2 or history_mask.dim() != 2:
            raise ValueError(
                "explicit identity history_target_changed/history_mask must be [N,T]"
            )
        for robot_idx in range(num_robots):
            valid_steps = torch.where(history_mask[robot_idx])[0]
            if valid_steps.numel() == 0:
                continue
            switched = torch.where(target_changed[robot_idx, valid_steps])[0]
            if switched.numel():
                last_switch = int(switched[-1].item())
                since = int(valid_steps.numel() - 1 - last_switch)
            else:
                since = int(valid_steps.numel() - 1)
            fitted[robot_idx, :, 2] = float(min(max(since, 0), 20)) / 20.0
        return fitted
    if not isinstance(history_data, dict) or num_frontiers <= 0:
        return fitted
    target_xy = history_data.get("history_target_xy")
    target_present = history_data.get("history_target_present")
    target_changed = history_data.get("history_target_changed")
    history_mask = history_data.get("history_mask")
    if target_xy is None or target_present is None or history_mask is None:
        return fitted

    target_xy = torch.as_tensor(target_xy, device=device, dtype=dtype)
    target_present = torch.as_tensor(target_present, device=device).to(dtype=torch.bool)
    history_mask = torch.as_tensor(history_mask, device=device).to(dtype=torch.bool)
    target_changed = None if target_changed is None else torch.as_tensor(target_changed, device=device).to(dtype=torch.bool)

    edge_index = graph_data["robot", "to", "frontier"].edge_index
    frontier_x = graph_data["frontier"].x.to(device=device, dtype=dtype) if num_frontiers > 0 else None
    if frontier_x is None or frontier_x.numel() == 0:
        return fitted

    locked_xy = torch.zeros(num_robots, 2, device=device, dtype=dtype)
    locked_valid = torch.zeros(num_robots, device=device, dtype=dtype)
    # 1.0 when locked_xy is expressed in the same [0,1] map frame as the graph
    # frontier centroids (so a distance match is meaningful).
    locked_comparable = torch.zeros(num_robots, device=device, dtype=dtype)
    match_tol = torch.full((num_robots,), 0.03, device=device, dtype=dtype)
    map_span_xy = torch.ones(num_robots, 2, device=device, dtype=dtype)
    compare_in_world_meters = torch.zeros(num_robots, device=device, dtype=torch.bool)
    steps_since_switch = torch.zeros(num_robots, device=device, dtype=dtype)
    frontier_xy = frontier_x[:, :2]

    bounds = _parse_map_bounds(history_data.get("map_bounds_xy"))

    for robot_idx in range(num_robots):
        valid_steps = torch.where(history_mask[robot_idx])[0]
        if valid_steps.numel() == 0:
            continue
        last_idx = int(valid_steps[-1].item())
        present = bool(target_present[robot_idx, last_idx].item())
        if present:
            raw = target_xy[robot_idx, last_idx, :2]
            locked_valid[robot_idx] = 1.0
            if bounds is not None:
                # history_target_xy is stored in RAW WORLD METERS; normalize to
                # the graph's [0,1] frame and express the system-wide 1.5 m
                # tolerance in that frame (mirrors post_process_switch_labels).
                x_min, x_max, y_min, y_max = bounds
                locked_xy[robot_idx, 0] = (raw[0] - x_min) / max(x_max - x_min, 1e-6)
                locked_xy[robot_idx, 1] = (raw[1] - y_min) / max(y_max - y_min, 1e-6)
                map_span_xy[robot_idx] = torch.tensor(
                    [max(x_max - x_min, 1e-6), max(y_max - y_min, 1e-6)],
                    device=device,
                    dtype=dtype,
                )
                match_tol[robot_idx] = 1.5
                compare_in_world_meters[robot_idx] = True
                locked_comparable[robot_idx] = 1.0
            elif bool((raw.abs() <= 1.5).all().item()):
                # graph-era datasets already store normalized coords
                locked_xy[robot_idx] = raw
                locked_comparable[robot_idx] = 1.0
            else:
                global _warned_unnormalizable_locked_xy
                if not _warned_unnormalizable_locked_xy:
                    _warned_unnormalizable_locked_xy = True
                    logger.warning(
                        "switch pair features: history_target_xy is in world meters but no "
                        "map_bounds_xy was provided; same_as_locked_target is disabled "
                        "(re-collect with the bounds-aware history builder or pass map_bounds_xy)."
                    )
        if target_changed is not None:
            switched_positions = torch.where(target_changed[robot_idx, valid_steps])[0]
            if switched_positions.numel() > 0:
                last_switch_pos = int(switched_positions[-1].item())
                since = int(valid_steps.numel() - 1 - last_switch_pos)
            else:
                since = int(valid_steps.numel() - 1)
        else:
            since = 0
        steps_since_switch[robot_idx] = float(min(max(since, 0), 20)) / 20.0

    if edge_index.numel() == 0:
        return fitted
    robot_ids = edge_index[0].to(device=device, dtype=torch.long)
    frontier_ids = edge_index[1].to(device=device, dtype=torch.long)
    deltas = frontier_xy[frontier_ids] - locked_xy[robot_ids]
    # Normalized x/y axes have different scales on rectangular maps.  A
    # single tolerance divided by max(map_width, map_height) makes matching
    # spuriously strict on the short axis.  Convert each axis back to metres
    # before measuring distance whenever map bounds are available.
    world_rows = compare_in_world_meters[robot_ids]
    deltas = torch.where(
        world_rows.unsqueeze(-1),
        deltas * map_span_xy[robot_ids],
        deltas,
    )
    same_mask = (
        (deltas.square().sum(dim=-1).sqrt() <= match_tol[robot_ids]).to(dtype=dtype)
        * locked_valid[robot_ids]
        * locked_comparable[robot_ids]
    )
    fitted[robot_ids, frontier_ids, 0] = same_mask
    fitted[robot_ids, frontier_ids, 1] = locked_valid[robot_ids]
    fitted[robot_ids, frontier_ids, 2] = steps_since_switch[robot_ids]
    return fitted


def gain_team_context_features(
    graph_data: HeteroData,
    history_data: Optional[dict[str, Any]],
    num_robots: int,
    num_frontiers: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Summarize teammates' locked motion for every candidate pair.

    Gain labels execute the candidate robot while every teammate continues
    toward its locked target.  The legacy Gain raster contains the candidate
    path and only point markers for the other robots, so it cannot directly
    distinguish a teammate that will scan the same frontier from one moving
    elsewhere.  This causal, decision-time side input closes that mismatch.

    Layout: valid-lock fraction, same-candidate fraction, nearest locked-target
    distance, signed nearest-target x/y offset, nearest teammate-to-candidate
    distance, nearest teammate remaining distance, and mean locked-target
    distance.  Distances use the map diagonal and lie in ``[0, 1]``; signed
    offsets lie in ``[-1, 1]``.  All values are zero when no teammate has a
    comparable locked target.
    """

    fitted = torch.zeros(
        num_robots,
        num_frontiers,
        GAIN_TEAM_CONTEXT_DIM,
        device=device,
        dtype=dtype,
    )
    if (
        not isinstance(history_data, dict)
        or num_robots <= 1
        or num_frontiers <= 0
    ):
        return fitted
    target_xy = history_data.get("history_target_xy")
    target_present = history_data.get("history_target_present")
    history_mask = history_data.get("history_mask")
    if target_xy is None or target_present is None or history_mask is None:
        return fitted

    robot_x = graph_data["robot"].x.to(device=device, dtype=dtype)
    frontier_x = graph_data["frontier"].x.to(device=device, dtype=dtype)
    if robot_x.size(-1) < 2 or frontier_x.size(-1) < 2:
        return fitted
    robot_xy = robot_x[:num_robots, :2].clamp(0.0, 1.0)
    frontier_xy = frontier_x[:num_frontiers, :2].clamp(0.0, 1.0)

    target_xy = torch.as_tensor(target_xy, device=device, dtype=dtype)
    target_present = torch.as_tensor(
        target_present, device=device, dtype=torch.bool
    )
    history_mask = torch.as_tensor(history_mask, device=device, dtype=torch.bool)
    locked_xy = torch.zeros(num_robots, 2, device=device, dtype=dtype)
    locked_valid = torch.zeros(num_robots, device=device, dtype=torch.bool)

    bounds = _parse_map_bounds(history_data.get("map_bounds_xy"))
    if bounds is None:
        span = torch.ones(2, device=device, dtype=dtype)
        diagonal = torch.sqrt(torch.tensor(2.0, device=device, dtype=dtype))
    else:
        x_min, x_max, y_min, y_max = bounds
        span = torch.tensor(
            [max(x_max - x_min, 1.0e-6), max(y_max - y_min, 1.0e-6)],
            device=device,
            dtype=dtype,
        )
        diagonal = torch.linalg.vector_norm(span).clamp_min(1.0e-6)

    for robot_idx in range(num_robots):
        valid_steps = torch.where(history_mask[robot_idx])[0]
        if valid_steps.numel() == 0:
            continue
        last_idx = int(valid_steps[-1].item())
        if not bool(target_present[robot_idx, last_idx].item()):
            continue
        raw = target_xy[robot_idx, last_idx, :2]
        if bounds is not None:
            x_min, _, y_min, _ = bounds
            locked_xy[robot_idx, 0] = (raw[0] - x_min) / span[0]
            locked_xy[robot_idx, 1] = (raw[1] - y_min) / span[1]
            locked_valid[robot_idx] = True
        elif bool(torch.isfinite(raw).all()) and bool((raw.abs() <= 1.5).all()):
            locked_xy[robot_idx] = raw
            locked_valid[robot_idx] = True

    if not bool(locked_valid.any()):
        return fitted

    for candidate_robot in range(num_robots):
        teammate_indices = torch.tensor(
            [index for index in range(num_robots) if index != candidate_robot],
            device=device,
            dtype=torch.long,
        )
        valid_teammates = teammate_indices[locked_valid[teammate_indices]]
        fitted[candidate_robot, :, 0] = float(valid_teammates.numel()) / float(
            max(num_robots - 1, 1)
        )
        if valid_teammates.numel() == 0:
            continue

        teammate_targets = locked_xy[valid_teammates]
        # [M, K, 2], expressed in metres when bounds are available.
        target_delta = (
            teammate_targets.unsqueeze(0) - frontier_xy.unsqueeze(1)
        ) * span
        target_distance = torch.linalg.vector_norm(target_delta, dim=-1)
        nearest_distance, nearest_index = target_distance.min(dim=1)
        nearest_delta = target_delta[
            torch.arange(num_frontiers, device=device), nearest_index
        ]
        teammate_positions = robot_xy[valid_teammates]
        candidate_distance = torch.linalg.vector_norm(
            (teammate_positions.unsqueeze(0) - frontier_xy.unsqueeze(1)) * span,
            dim=-1,
        ).min(dim=1).values
        remaining_distance = torch.linalg.vector_norm(
            (teammate_targets - teammate_positions) * span,
            dim=-1,
        ).min()

        # The collector and switch labels use a 1.5 m locked-target match.
        match_tolerance = 1.5 if bounds is not None else 0.03
        fitted[candidate_robot, :, 1] = (
            target_distance <= match_tolerance
        ).to(dtype=dtype).mean(dim=1)
        fitted[candidate_robot, :, 2] = (nearest_distance / diagonal).clamp(0.0, 1.0)
        fitted[candidate_robot, :, 3:5] = (
            nearest_delta / span.clamp_min(1.0e-6)
        ).clamp(-1.0, 1.0)
        fitted[candidate_robot, :, 5] = (candidate_distance / diagonal).clamp(
            0.0, 1.0
        )
        fitted[candidate_robot, :, 6] = (remaining_distance / diagonal).clamp(
            0.0, 1.0
        )
        fitted[candidate_robot, :, 7] = (
            target_distance.mean(dim=1) / diagonal
        ).clamp(0.0, 1.0)
    return fitted


def world_team_context_features(
    graph_data: HeteroData,
    history_data: Optional[dict[str, Any]],
    num_robots: int,
    num_frontiers: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the explicit teammate context used by world attention.

    Layout (17 values):

    - 0:8: the candidate-dependent locked-motion summary from
      :func:`gain_team_context_features`;
    - 8:13: mean teammate battery, compute, communication bandwidth,
      packet-delivery factor and cargo;
    - 13:17: mean/min robot--robot communication quality and mean/max
      predicted coverage overlap.

    The last nine values are decision-time graph facts.  They are repeated for
    every frontier of the candidate robot, while the first eight remain
    frontier-conditioned through teammate locked targets.
    """

    locked_motion = gain_team_context_features(
        graph_data,
        history_data,
        num_robots,
        num_frontiers,
        device=device,
        dtype=dtype,
    )
    fitted = torch.zeros(
        num_robots,
        num_frontiers,
        WORLD_TEAM_CONTEXT_DIM,
        device=device,
        dtype=dtype,
    )
    fitted[..., :GAIN_TEAM_CONTEXT_DIM] = locked_motion
    if num_robots <= 1 or num_frontiers <= 0:
        return fitted

    robot_x = graph_data["robot"].x.to(device=device, dtype=dtype)
    if int(robot_x.size(0)) < num_robots or int(robot_x.size(-1)) < int(
        AUX_RESOURCE_SLICE.stop
    ):
        raise ValueError(
            "world team context requires all robot resource features"
        )
    resources = robot_x[:num_robots, AUX_RESOURCE_SLICE]
    for candidate_robot in range(num_robots):
        teammate_mask = torch.ones(
            num_robots, device=device, dtype=torch.bool
        )
        teammate_mask[candidate_robot] = False
        teammate_resources = resources[teammate_mask]
        fitted[candidate_robot, :, 8:13] = teammate_resources.mean(
            dim=0
        ).unsqueeze(0)

    edge_type = ("robot", "collaborate", "robot")
    if edge_type not in graph_data.edge_types:
        return fitted
    edge_index = graph_data[edge_type].edge_index.to(device=device)
    edge_attr = graph_data[edge_type].edge_attr.to(
        device=device, dtype=dtype
    )
    if edge_index.numel() == 0 or int(edge_attr.size(-1)) <= 9:
        return fitted
    for candidate_robot in range(num_robots):
        outgoing = edge_index[0] == candidate_robot
        if not bool(outgoing.any()):
            continue
        communication = edge_attr[outgoing, 8].clamp(0.0, 1.0)
        overlap = edge_attr[outgoing, 9].clamp(0.0, 1.0)
        collaboration = torch.stack(
            (
                communication.mean(),
                communication.min(),
                overlap.mean(),
                overlap.max(),
            )
        )
        fitted[candidate_robot, :, 13:17] = collaboration.unsqueeze(0)
    return fitted


def candidate_path_scalar_features(
    path_data: Optional[dict[str, Any]],
    num_robots: int,
    num_frontiers: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if not isinstance(path_data, dict) or path_data.get("path_scalar_features") is None:
        return torch.zeros(num_robots, num_frontiers, 0, device=device, dtype=dtype)
    scalar = path_data["path_scalar_features"]
    if not isinstance(scalar, torch.Tensor):
        scalar = torch.as_tensor(scalar)
    scalar = scalar.to(device=device, dtype=dtype)
    if scalar.dim() != 3:
        return torch.zeros(num_robots, num_frontiers, 0, device=device, dtype=dtype)
    fitted = torch.zeros(num_robots, num_frontiers, PATH_PAIR_FEATURE_DIM, device=device, dtype=dtype)
    n = min(num_robots, scalar.size(0))
    m = min(num_frontiers, scalar.size(1))
    d = min(PATH_PAIR_FEATURE_DIM, scalar.size(2))
    fitted[:n, :m, :d] = scalar[:n, :m, :d]
    return fitted


def candidate_path_topology_features(
    graph_data: HeteroData,
    path_data: Optional[dict[str, Any]],
    num_robots: int,
    num_frontiers: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if not isinstance(path_data, dict):
        return torch.zeros(num_robots, num_frontiers, 0, device=device, dtype=dtype)
    path_nodes = path_data.get("path_nodes")
    path_mask = path_data.get("path_node_mask")
    if path_nodes is None or path_mask is None:
        return torch.zeros(num_robots, num_frontiers, 0, device=device, dtype=dtype)
    if not isinstance(path_nodes, torch.Tensor):
        path_nodes = torch.as_tensor(path_nodes)
    if not isinstance(path_mask, torch.Tensor):
        path_mask = torch.as_tensor(path_mask)
    path_nodes = path_nodes.to(device=device, dtype=torch.long)
    path_mask = path_mask.to(device=device, dtype=torch.bool)
    if path_nodes.dim() != 3 or path_mask.shape != path_nodes.shape:
        return torch.zeros(num_robots, num_frontiers, 0, device=device, dtype=dtype)

    fitted = torch.zeros(num_robots, num_frontiers, PATH_TOPOLOGY_FEATURE_DIM, device=device, dtype=dtype)
    # ``path_nodes``/``path_node_mask`` define a fixed six-column topology
    # field even at the beginning of an episode, when the visited graph is
    # legitimately empty and every anchor/mask is invalid.  Returning a
    # zero-width tensor in that state makes the same formal dataset alternate
    # between 22-D and 28-D pair features.  The scalar block already carries
    # path/anchor availability, so an all-zero topology value is the explicit
    # representation of "no topology observed yet", not legacy dimension
    # padding.
    visited_x = graph_data["visited"].x if "visited" in graph_data.node_types else None
    if visited_x is None or visited_x.numel() == 0:
        return fitted
    visited_x = visited_x.to(device=device, dtype=dtype)
    n = min(num_robots, path_nodes.size(0))
    m = min(num_frontiers, path_nodes.size(1))
    node_ids = path_nodes[:n, :m]
    node_mask = path_mask[:n, :m]
    if not node_mask.any():
        return fitted

    clamped_ids = node_ids.clamp(min=0, max=max(int(visited_x.size(0)) - 1, 0))
    node_feat = visited_x[clamped_ids]
    mask_f = node_mask.unsqueeze(-1).to(dtype=dtype)
    counts = mask_f.sum(dim=2).clamp_min(1.0)

    degree = node_feat[..., VISITED_DEGREE_INDEX]
    dead_end = node_feat[..., VISITED_DEAD_END_INDEX]
    bottleneck = node_feat[..., VISITED_BOTTLENECK_INDEX]
    nearby_frontier = node_feat[..., VISITED_NEARBY_FRONTIER_INDEX]
    recency = node_feat[..., VISITED_LAST_VISIT_INDEX]

    mean_degree = (degree.unsqueeze(-1) * mask_f).sum(dim=2) / counts
    min_degree = torch.where(node_mask, degree, torch.ones_like(degree)).amin(dim=2, keepdim=True)
    mean_nearby_frontier = (nearby_frontier.unsqueeze(-1) * mask_f).sum(dim=2) / counts
    mean_recency = (recency.unsqueeze(-1) * mask_f).sum(dim=2) / counts
    any_dead_end = ((dead_end > 0.5) & node_mask).any(dim=2, keepdim=True).to(dtype=dtype)
    any_bottleneck = ((bottleneck > 0.5) & node_mask).any(dim=2, keepdim=True).to(dtype=dtype)

    topo = torch.cat([
        mean_degree,
        min_degree,
        mean_nearby_frontier,
        mean_recency,
        any_dead_end,
        any_bottleneck,
    ], dim=-1)
    fitted[:n, :m] = topo
    return fitted


def analytic_comm_quality_from_graph(graph_data: HeteroData) -> torch.Tensor:
    """Reconstruct the analytic communication quality baseline from graph features."""
    robot_x = graph_data["robot"].x
    frontier_x = graph_data["frontier"].x
    edge_index = graph_data["robot", "to", "frontier"].edge_index
    edge_attr = graph_data["robot", "to", "frontier"].edge_attr

    num_robots = int(robot_x.size(0))
    num_frontiers = int(frontier_x.size(0))
    quality = torch.zeros(num_robots, num_frontiers, device=robot_x.device, dtype=robot_x.dtype)

    if (
        robot_x.size(-1) <= COMM_PACKET_LOSS_FACTOR_INDEX
        or edge_attr.size(-1) <= DISTANCE_NORM_INDEX
        or edge_index.numel() == 0
    ):
        return quality

    bandwidth_norm = robot_x[:, COMM_BANDWIDTH_INDEX]
    packet_loss_factor = robot_x[:, COMM_PACKET_LOSS_FACTOR_INDEX]
    base_quality = bandwidth_norm * packet_loss_factor
    dist_norm = edge_attr[:, DISTANCE_NORM_INDEX]
    values = torch.clamp(base_quality[edge_index[0]] * (1.0 - 0.7 * dist_norm), 0.0, 1.0)
    quality[edge_index[0], edge_index[1]] = values.to(dtype=quality.dtype)
    return quality


def analytic_comm_risk_from_graph(graph_data: HeteroData) -> torch.Tensor:
    """Decision-time analytic communication-risk baseline in ``[0, 1]``.

    The rule intentionally consumes only server-belief graph inputs: the
    delivered robot QoS features and the robot-frontier distance.  It must not
    read branch after-state labels.  A learned communication head can therefore
    be evaluated as a residual correction to this reproducible non-learning
    baseline instead of relearning the rule from scratch.
    """

    return torch.clamp(1.0 - analytic_comm_quality_from_graph(graph_data), 0.0, 1.0)
