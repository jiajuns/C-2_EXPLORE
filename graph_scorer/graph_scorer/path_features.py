"""Path evidence extraction helpers for offline teacher samples.

The path payload is intentionally scalar-first and backwards compatible:
- global/path summary scalars come first
- visited-region adjacency is represented as a topology proxy
- per-robot segment features are present but sparse/placeholder-first
- validation is optional for legacy samples that do not include path_data
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
import torch


PATH_DATA_VERSION = 2
LEGACY_PATH_DATA_VERSIONS = {1}
SEGMENT_FEATURE_DIM = 4
PLACEHOLDER_SEGMENT_COUNT = 1
PATH_SCALAR_FEATURE_DIM = 6
MAX_CANDIDATE_PATH_NODES = 16
MAX_CANDIDATE_PATH_SEGMENTS = 15


def build_path_data(source: Any) -> Dict[str, Any]:
    """Build a compact, schema-stable path_data payload.

    ``source`` may be a raw visualization-state dict or an env object with
    ``get_visualization_state()``.
    """
    snapshot = _snapshot_from_source(source)
    robot_names = _extract_robot_names(snapshot)
    visited_nodes = _extract_visited_nodes(snapshot)
    visited_region_ids = [int(node["region_id"]) for node in visited_nodes if bool(node.get("visited", True))]
    region_lookup = {rid: idx for idx, rid in enumerate(visited_region_ids)}
    adjacency = _build_visited_region_adjacency(visited_nodes, region_lookup)
    visited_positions = _visited_positions(visited_nodes, visited_region_ids)

    robot_paths = []
    for robot_name in robot_names:
        robot_paths.append(_build_robot_path(snapshot, robot_name, visited_region_ids))
    candidate_paths = _build_candidate_path_contract(
        snapshot,
        robot_names,
        visited_region_ids,
        visited_positions,
        adjacency,
    )

    path_length_meters = float(snapshot.get("path_length_meters", 0.0) or 0.0)
    path_length_norm = float(np.clip(path_length_meters / (path_length_meters + 1.0), 0.0, 1.0)) if path_length_meters > 0.0 else 0.0

    return {
        "version": PATH_DATA_VERSION,
        "robot_names": robot_names,
        "path_length_meters": path_length_meters,
        "path_length_norm": path_length_norm,
        "visited_region_ids": visited_region_ids,
        "visited_region_adjacency": adjacency,
        "robot_paths": robot_paths,
        **candidate_paths,
    }


def validate_path_data(path_data: Dict[str, Any], source: str = "<sample>") -> None:
    """Validate the optional path_data payload.

    The validator is intentionally forgiving of legacy values (lists/ndarrays)
    but strict about shape compatibility so downstream code can rely on the
    schema.
    """
    if not isinstance(path_data, dict):
        raise TypeError(f"Sample {source} path_data must be a dict")

    version = int(path_data.get("version", -1))
    if version != PATH_DATA_VERSION and version not in LEGACY_PATH_DATA_VERSIONS:
        raise ValueError(f"Sample {source} path_data version {version} is not supported")

    robot_names = path_data.get("robot_names", [])
    if not isinstance(robot_names, list):
        raise TypeError(f"Sample {source} path_data.robot_names must be a list")

    visited_region_ids = path_data.get("visited_region_ids", [])
    if not isinstance(visited_region_ids, list):
        raise TypeError(f"Sample {source} path_data.visited_region_ids must be a list")

    adjacency = _as_bool_tensor(path_data.get("visited_region_adjacency"), source, "visited_region_adjacency")
    if adjacency.dim() != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"Sample {source} path_data.visited_region_adjacency must be square, got {tuple(adjacency.shape)}")
    if adjacency.shape[0] != len(visited_region_ids):
        raise ValueError(
            f"Sample {source} path_data.visited_region_adjacency shape {tuple(adjacency.shape)} "
            f"does not match visited_region_ids length {len(visited_region_ids)}"
        )

    robot_paths = path_data.get("robot_paths", [])
    if not isinstance(robot_paths, list):
        raise TypeError(f"Sample {source} path_data.robot_paths must be a list")
    if len(robot_paths) != len(robot_names):
        raise ValueError(
            f"Sample {source} path_data.robot_paths length {len(robot_paths)} != robot_names length {len(robot_names)}"
        )

    for idx, robot_path in enumerate(robot_paths):
        if not isinstance(robot_path, dict):
            raise TypeError(f"Sample {source} path_data.robot_paths[{idx}] must be a dict")

        expected_robot_name = str(robot_names[idx])
        if "robot_name" not in robot_path:
            raise KeyError(f"Sample {source} path_data.robot_paths[{idx}] missing robot_name")
        if str(robot_path["robot_name"]) != expected_robot_name:
            raise ValueError(
                f"Sample {source} path_data.robot_paths[{idx}].robot_name {robot_path['robot_name']!r} "
                f"does not match robot_names[{idx}] {expected_robot_name!r}"
            )
        if "trajectory_xy" not in robot_path:
            raise KeyError(f"Sample {source} path_data.robot_paths[{idx}] missing trajectory_xy")
        if "segment_features" not in robot_path:
            raise KeyError(f"Sample {source} path_data.robot_paths[{idx}] missing segment_features")
        if "segment_mask" not in robot_path:
            raise KeyError(f"Sample {source} path_data.robot_paths[{idx}] missing segment_mask")

        trajectory_xy = _as_float_tensor(robot_path["trajectory_xy"], source, f"robot_paths[{idx}].trajectory_xy")
        if trajectory_xy.dim() != 2 or trajectory_xy.shape[-1] != 2:
            raise ValueError(
                f"Sample {source} path_data.robot_paths[{idx}].trajectory_xy must be [T, 2], got {tuple(trajectory_xy.shape)}"
            )

        segment_features = _as_float_tensor(robot_path["segment_features"], source, f"robot_paths[{idx}].segment_features")
        if segment_features.dim() != 2 or segment_features.shape[-1] != SEGMENT_FEATURE_DIM:
            raise ValueError(
                f"Sample {source} path_data.robot_paths[{idx}].segment_features must be [S, {SEGMENT_FEATURE_DIM}], got {tuple(segment_features.shape)}"
            )

        segment_mask = _as_bool_tensor(robot_path["segment_mask"], source, f"robot_paths[{idx}].segment_mask")
        if segment_mask.dim() != 1:
            raise ValueError(
                f"Sample {source} path_data.robot_paths[{idx}].segment_mask must be [S], got {tuple(segment_mask.shape)}"
            )
        if segment_mask.shape[0] != segment_features.shape[0]:
            raise ValueError(
                f"Sample {source} path_data.robot_paths[{idx}].segment_mask length {segment_mask.shape[0]} "
                f"!= segment_features rows {segment_features.shape[0]}"
            )

    if "path_scalar_features" in path_data:
        _validate_candidate_path_contract(path_data, len(robot_names), source)


def _snapshot_from_source(source: Any) -> Dict[str, Any]:
    if isinstance(source, dict):
        return source
    if hasattr(source, "get_visualization_state"):
        return source.get_visualization_state()
    raise TypeError("build_path_data expects a visualization-state dict or env with get_visualization_state()")


def _extract_robot_names(snapshot: Dict[str, Any]) -> list[str]:
    robot_names = snapshot.get("robot_names")
    if isinstance(robot_names, list) and robot_names:
        return [str(name) for name in robot_names]
    trajectories = snapshot.get("robot_trajectories", {})
    if isinstance(trajectories, dict):
        return [str(name) for name in trajectories.keys()]
    return []


def _extract_visited_nodes(snapshot: Dict[str, Any]) -> list[Dict[str, Any]]:
    visited_nodes = snapshot.get("visited_nodes", [])
    if not isinstance(visited_nodes, list):
        return []
    result: list[Dict[str, Any]] = []
    for node in visited_nodes:
        if isinstance(node, dict) and "region_id" in node:
            result.append(node)
    return result


def _build_visited_region_adjacency(visited_nodes: Sequence[Dict[str, Any]], region_lookup: Dict[int, int]) -> torch.Tensor:
    n = len(region_lookup)
    adjacency = torch.zeros((n, n), dtype=torch.bool)
    if n == 0:
        return adjacency

    for node in visited_nodes:
        if not bool(node.get("visited", True)):
            continue
        src_region_id = int(node["region_id"])
        src_idx = region_lookup.get(src_region_id)
        if src_idx is None:
            continue
        for neighbor in node.get("neighbors", set()):
            try:
                neighbor_id = int(neighbor)
            except Exception:
                continue
            dst_idx = region_lookup.get(neighbor_id)
            if dst_idx is None or dst_idx == src_idx:
                continue
            adjacency[src_idx, dst_idx] = True
            adjacency[dst_idx, src_idx] = True
    return adjacency


def _visited_positions(visited_nodes: Sequence[Dict[str, Any]], visited_region_ids: Sequence[int]) -> np.ndarray:
    positions_by_id: Dict[int, np.ndarray] = {}
    for node in visited_nodes:
        if not bool(node.get("visited", True)):
            continue
        try:
            region_id = int(node["region_id"])
        except Exception:
            continue
        pos = node.get("pos", node.get("world_pos", (0.0, 0.0)))
        arr = np.asarray(pos, dtype=np.float32).reshape(-1)
        if arr.size >= 2:
            positions_by_id[region_id] = arr[:2]
    if not visited_region_ids:
        return np.zeros((0, 2), dtype=np.float32)
    return np.stack([positions_by_id.get(int(rid), np.zeros(2, dtype=np.float32)) for rid in visited_region_ids], axis=0)


def _build_candidate_path_contract(
    snapshot: Dict[str, Any],
    robot_names: Sequence[str],
    visited_region_ids: Sequence[int],
    visited_positions: np.ndarray,
    adjacency: torch.Tensor,
) -> Dict[str, Any]:
    frontiers = _extract_frontier_xy(snapshot)
    num_robots = len(robot_names)
    num_frontiers = int(frontiers.shape[0])

    robot_anchor = torch.full((num_robots,), -1, dtype=torch.long)
    frontier_anchor = torch.full((num_frontiers,), -1, dtype=torch.long)
    path_nodes = torch.full((num_robots, num_frontiers, MAX_CANDIDATE_PATH_NODES), -1, dtype=torch.long)
    path_node_mask = torch.zeros((num_robots, num_frontiers, MAX_CANDIDATE_PATH_NODES), dtype=torch.bool)
    path_edges = torch.full((num_robots, num_frontiers, MAX_CANDIDATE_PATH_SEGMENTS, 2), -1, dtype=torch.long)
    path_edge_mask = torch.zeros((num_robots, num_frontiers, MAX_CANDIDATE_PATH_SEGMENTS), dtype=torch.bool)
    path_scalar_features = torch.zeros((num_robots, num_frontiers, PATH_SCALAR_FEATURE_DIM), dtype=torch.float32)
    path_segment_features = torch.zeros((num_robots, num_frontiers, MAX_CANDIDATE_PATH_SEGMENTS, SEGMENT_FEATURE_DIM), dtype=torch.float32)
    path_segment_mask = torch.zeros((num_robots, num_frontiers, MAX_CANDIDATE_PATH_SEGMENTS), dtype=torch.bool)

    if num_robots == 0 or num_frontiers == 0:
        return {
            "frontier_xy": torch.as_tensor(frontiers, dtype=torch.float32),
            "robot_anchor": robot_anchor,
            "frontier_anchor": frontier_anchor,
            "path_nodes": path_nodes,
            "path_node_mask": path_node_mask,
            "path_edges": path_edges,
            "path_edge_mask": path_edge_mask,
            "path_scalar_features": path_scalar_features,
            "path_segment_features": path_segment_features,
            "path_segment_mask": path_segment_mask,
        }

    robot_positions = _extract_robot_positions(snapshot, robot_names)
    max_distance = _max_pair_distance(robot_positions, frontiers, visited_positions)
    adjacency_np = adjacency.detach().cpu().numpy().astype(bool) if isinstance(adjacency, torch.Tensor) else np.asarray(adjacency, dtype=bool)

    for robot_idx, robot_xy in enumerate(robot_positions):
        robot_anchor_idx = _nearest_region_index(robot_xy, visited_positions)
        robot_anchor[robot_idx] = robot_anchor_idx

    for frontier_idx, frontier_xy in enumerate(frontiers):
        frontier_anchor_idx = _nearest_region_index(frontier_xy, visited_positions)
        frontier_anchor[frontier_idx] = frontier_anchor_idx

    for robot_idx, robot_xy in enumerate(robot_positions):
        for frontier_idx, frontier_xy in enumerate(frontiers):
            r_anchor = int(robot_anchor[robot_idx].item())
            f_anchor = int(frontier_anchor[frontier_idx].item())
            anchor_valid = r_anchor >= 0 and f_anchor >= 0
            node_path = _shortest_region_path(adjacency_np, r_anchor, f_anchor) if anchor_valid else []
            path_exists = bool(node_path)

            if path_exists:
                kept_nodes = node_path[:MAX_CANDIDATE_PATH_NODES]
                path_nodes[robot_idx, frontier_idx, : len(kept_nodes)] = torch.as_tensor(kept_nodes, dtype=torch.long)
                path_node_mask[robot_idx, frontier_idx, : len(kept_nodes)] = True

                edge_pairs = list(zip(node_path[:-1], node_path[1:]))[:MAX_CANDIDATE_PATH_SEGMENTS]
                if edge_pairs:
                    path_edges[robot_idx, frontier_idx, : len(edge_pairs)] = torch.as_tensor(edge_pairs, dtype=torch.long)
                    path_edge_mask[robot_idx, frontier_idx, : len(edge_pairs)] = True

            euclidean = float(np.linalg.norm(robot_xy - frontier_xy))
            topo_distance = _path_world_length(node_path, visited_positions) if path_exists else 0.0
            hop_count = max(len(node_path) - 1, 0)
            path_scalar_features[robot_idx, frontier_idx] = torch.tensor(
                [
                    1.0 if path_exists else 0.0,
                    float(np.clip(hop_count / max(MAX_CANDIDATE_PATH_SEGMENTS, 1), 0.0, 1.0)),
                    float(np.clip(topo_distance / max_distance, 0.0, 1.0)) if path_exists else 0.0,
                    float(np.clip(euclidean / max_distance, 0.0, 1.0)),
                    1.0 if r_anchor >= 0 else 0.0,
                    1.0 if f_anchor >= 0 else 0.0,
                ],
                dtype=torch.float32,
            )

            segments = _candidate_segment_features(node_path, visited_positions, max_distance)
            if segments.numel() > 0:
                count = min(int(segments.shape[0]), MAX_CANDIDATE_PATH_SEGMENTS)
                path_segment_features[robot_idx, frontier_idx, :count] = segments[:count]
                path_segment_mask[robot_idx, frontier_idx, :count] = True

    return {
        "frontier_xy": torch.as_tensor(frontiers, dtype=torch.float32),
        "robot_anchor": robot_anchor,
        "frontier_anchor": frontier_anchor,
        "path_nodes": path_nodes,
        "path_node_mask": path_node_mask,
        "path_edges": path_edges,
        "path_edge_mask": path_edge_mask,
        "path_scalar_features": path_scalar_features,
        "path_segment_features": path_segment_features,
        "path_segment_mask": path_segment_mask,
    }


def _extract_robot_positions(snapshot: Dict[str, Any], robot_names: Sequence[str]) -> np.ndarray:
    positions = snapshot.get("robot_positions", {}) or {}
    result = []
    for robot_name in robot_names:
        value = positions.get(robot_name, np.zeros(2, dtype=np.float32)) if isinstance(positions, dict) else np.zeros(2, dtype=np.float32)
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
        if arr.size < 2:
            arr = np.pad(arr, (0, 2 - arr.size))
        result.append(arr[:2])
    if not result:
        return np.zeros((0, 2), dtype=np.float32)
    return np.stack(result, axis=0)


def _extract_frontier_xy(snapshot: Dict[str, Any]) -> np.ndarray:
    frontiers = snapshot.get("selected_frontiers", [])
    if not isinstance(frontiers, list):
        return np.zeros((0, 2), dtype=np.float32)
    positions = []
    for frontier in frontiers:
        centroid = frontier.get("centroid") if isinstance(frontier, dict) else getattr(frontier, "centroid", None)
        xy = _centroid_xy(centroid)
        if xy is not None:
            positions.append(xy)
    if not positions:
        return np.zeros((0, 2), dtype=np.float32)
    return np.stack(positions, axis=0).astype(np.float32)


def _centroid_xy(centroid: Any) -> Optional[np.ndarray]:
    if centroid is None:
        return None
    if isinstance(centroid, dict):
        if "x" in centroid and "y" in centroid:
            return np.array([float(centroid["x"]), float(centroid["y"])], dtype=np.float32)
        if "xy" in centroid:
            arr = np.asarray(centroid["xy"], dtype=np.float32).reshape(-1)
            return arr[:2] if arr.size >= 2 else None
    if isinstance(centroid, (list, tuple, np.ndarray)):
        arr = np.asarray(centroid, dtype=np.float32).reshape(-1)
        return arr[:2] if arr.size >= 2 else None
    if hasattr(centroid, "x") and hasattr(centroid, "y"):
        return np.array([float(centroid.x), float(centroid.y)], dtype=np.float32)
    return None


def _nearest_region_index(xy: np.ndarray, visited_positions: np.ndarray) -> int:
    if visited_positions.size == 0:
        return -1
    distances = np.linalg.norm(visited_positions - np.asarray(xy, dtype=np.float32).reshape(1, 2), axis=1)
    return int(np.argmin(distances))


def _shortest_region_path(adjacency: np.ndarray, start: int, goal: int) -> list[int]:
    if start < 0 or goal < 0 or adjacency.ndim != 2 or adjacency.shape[0] == 0:
        return []
    if start >= adjacency.shape[0] or goal >= adjacency.shape[0]:
        return []
    if start == goal:
        return [int(start)]

    queue: deque[int] = deque([int(start)])
    parent = {int(start): -1}
    while queue:
        current = queue.popleft()
        for nxt in np.flatnonzero(adjacency[current]):
            nxt = int(nxt)
            if nxt in parent:
                continue
            parent[nxt] = current
            if nxt == goal:
                path = [goal]
                while parent[path[-1]] != -1:
                    path.append(parent[path[-1]])
                return list(reversed(path))
            queue.append(nxt)
    return []


def _path_world_length(node_path: Sequence[int], visited_positions: np.ndarray) -> float:
    if len(node_path) < 2:
        return 0.0
    length = 0.0
    for src, dst in zip(node_path[:-1], node_path[1:]):
        if src >= visited_positions.shape[0] or dst >= visited_positions.shape[0]:
            continue
        length += float(np.linalg.norm(visited_positions[src] - visited_positions[dst]))
    return length


def _candidate_segment_features(node_path: Sequence[int], visited_positions: np.ndarray, max_distance: float) -> torch.Tensor:
    if len(node_path) < 2:
        return torch.zeros((0, SEGMENT_FEATURE_DIM), dtype=torch.float32)
    total = max(_path_world_length(node_path, visited_positions), 1e-6)
    rows = []
    cumulative = 0.0
    for idx, (src, dst) in enumerate(zip(node_path[:-1], node_path[1:])):
        if src >= visited_positions.shape[0] or dst >= visited_positions.shape[0]:
            edge_len = 0.0
        else:
            edge_len = float(np.linalg.norm(visited_positions[src] - visited_positions[dst]))
        cumulative += edge_len
        rows.append(
            [
                float(np.clip(edge_len / max_distance, 0.0, 1.0)),
                float(np.clip(cumulative / total, 0.0, 1.0)),
                float(np.clip(idx / max(len(node_path) - 2, 1), 0.0, 1.0)),
                1.0,
            ]
        )
    return torch.tensor(rows, dtype=torch.float32)


def _max_pair_distance(robot_positions: np.ndarray, frontier_positions: np.ndarray, visited_positions: np.ndarray) -> float:
    points = [arr for arr in (robot_positions, frontier_positions, visited_positions) if arr.size > 0]
    if not points:
        return 1.0
    all_points = np.concatenate(points, axis=0)
    if all_points.shape[0] < 2:
        return 1.0
    span = np.linalg.norm(all_points.max(axis=0) - all_points.min(axis=0))
    return float(max(span, 1.0))


def _validate_candidate_path_contract(path_data: Dict[str, Any], num_robots: int, source: str) -> None:
    scalar = _as_float_tensor(path_data["path_scalar_features"], source, "path_scalar_features")
    if scalar.dim() != 3 or scalar.shape[0] != num_robots or scalar.shape[-1] != PATH_SCALAR_FEATURE_DIM:
        raise ValueError(
            f"Sample {source} path_data.path_scalar_features must be [N, M, {PATH_SCALAR_FEATURE_DIM}], got {tuple(scalar.shape)}"
        )
    num_frontiers = int(scalar.shape[1])

    frontier_anchor = _as_long_tensor(path_data.get("frontier_anchor"), source, "frontier_anchor")
    if frontier_anchor.dim() != 1 or frontier_anchor.shape[0] != num_frontiers:
        raise ValueError(f"Sample {source} path_data.frontier_anchor must be [M], got {tuple(frontier_anchor.shape)}")

    robot_anchor = _as_long_tensor(path_data.get("robot_anchor"), source, "robot_anchor")
    if robot_anchor.dim() != 1 or robot_anchor.shape[0] != num_robots:
        raise ValueError(f"Sample {source} path_data.robot_anchor must be [N], got {tuple(robot_anchor.shape)}")

    path_nodes = _as_long_tensor(path_data.get("path_nodes"), source, "path_nodes")
    path_node_mask = _as_bool_tensor(path_data.get("path_node_mask"), source, "path_node_mask")
    if path_nodes.dim() != 3 or tuple(path_nodes.shape[:2]) != (num_robots, num_frontiers):
        raise ValueError(f"Sample {source} path_data.path_nodes must be [N, M, K], got {tuple(path_nodes.shape)}")
    if tuple(path_node_mask.shape) != tuple(path_nodes.shape):
        raise ValueError(
            f"Sample {source} path_data.path_node_mask shape {tuple(path_node_mask.shape)} != path_nodes shape {tuple(path_nodes.shape)}"
        )

    seg = _as_float_tensor(path_data.get("path_segment_features"), source, "path_segment_features")
    seg_mask = _as_bool_tensor(path_data.get("path_segment_mask"), source, "path_segment_mask")
    if seg.dim() != 4 or tuple(seg.shape[:2]) != (num_robots, num_frontiers) or seg.shape[-1] != SEGMENT_FEATURE_DIM:
        raise ValueError(
            f"Sample {source} path_data.path_segment_features must be [N, M, S, {SEGMENT_FEATURE_DIM}], got {tuple(seg.shape)}"
        )
    if tuple(seg_mask.shape) != tuple(seg.shape[:3]):
        raise ValueError(
            f"Sample {source} path_data.path_segment_mask shape {tuple(seg_mask.shape)} != path_segment_features prefix {tuple(seg.shape[:3])}"
        )


def _build_robot_path(snapshot: Dict[str, Any], robot_name: str, visited_region_ids: Sequence[int]) -> Dict[str, Any]:
    trajectories = snapshot.get("robot_trajectories", {})
    raw_traj = trajectories.get(robot_name, []) if isinstance(trajectories, dict) else []
    trajectory_xy = _as_xy_array(raw_traj)
    path_length_meters = float(_polyline_length(trajectory_xy))
    path_length_norm = float(np.clip(path_length_meters / (path_length_meters + 1.0), 0.0, 1.0)) if path_length_meters > 0.0 else 0.0
    visited_region_count = float(len(visited_region_ids))
    region_count_norm = float(np.clip(visited_region_count / (visited_region_count + 1.0), 0.0, 1.0)) if visited_region_ids else 0.0
    point_count_norm = float(np.clip(float(len(trajectory_xy)) / 32.0, 0.0, 1.0))

    # Placeholder-first: keep a single segment row present even when no segment
    # decomposition exists yet. The mask stays false until a real segmenter is
    # added later.
    segment_features = torch.tensor(
        [[path_length_norm, region_count_norm, point_count_norm, 0.0]],
        dtype=torch.float32,
    )
    segment_mask = torch.zeros((PLACEHOLDER_SEGMENT_COUNT,), dtype=torch.bool)

    return {
        "robot_name": str(robot_name),
        "trajectory_xy": trajectory_xy,
        "path_length_meters": path_length_meters,
        "path_length_norm": path_length_norm,
        "segment_features": segment_features,
        "segment_mask": segment_mask,
    }


def _as_xy_array(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] % 2 != 0:
            raise ValueError(f"trajectory values must have an even number of scalars, got shape {arr.shape}")
        arr = arr.reshape(-1, 2)
    if arr.shape[-1] > 2:
        arr = arr[..., :2]
    if arr.ndim != 2 or arr.shape[-1] != 2:
        raise ValueError(f"trajectory values must be convertible to [T, 2], got shape {arr.shape}")
    return np.asarray(arr, dtype=np.float32)


def _polyline_length(points: np.ndarray) -> float:
    if points.shape[0] < 2:
        return 0.0
    diffs = points[1:] - points[:-1]
    return float(np.linalg.norm(diffs, axis=1).sum())


def _as_float_tensor(value: Any, source: str, field: str) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.numel() == 0:
        return tensor.to(dtype=torch.float32)
    if not torch.isfinite(tensor.to(dtype=torch.float32)).all():
        raise ValueError(f"Sample {source} {field} contains non-finite values")
    return tensor.to(dtype=torch.float32)


def _as_bool_tensor(value: Any, source: str, field: str) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.numel() == 0:
        return tensor.to(dtype=torch.bool)
    return tensor.to(dtype=torch.bool)


def _as_long_tensor(value: Any, source: str, field: str) -> torch.Tensor:
    if value is None:
        raise KeyError(f"Sample {source} path_data missing {field}")
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    return tensor.to(dtype=torch.long)
