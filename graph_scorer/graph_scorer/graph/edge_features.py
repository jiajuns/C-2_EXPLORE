"""Edge feature construction for the collaborative scorer graph.

Builds edge index and edge attributes for all 9 edge types:

1. ('robot', 'collaborate', 'robot')      — 12-dim
2. ('robot', 'to', 'frontier')             — 7-dim
3. ('frontier', 'from', 'robot')           — 7-dim (reverse of #2)
4. ('frontier', 'near', 'frontier')        — 3-dim
5. ('robot', 'near', 'visited')            — 1-dim
6. ('visited', 'from', 'robot')            — 1-dim (reverse of #5)
7. ('visited', 'connect', 'visited')       — 1-dim
8. ('frontier', 'near', 'visited')         — 1-dim
9. ('visited', 'from', 'frontier')         — 1-dim (reverse of #8)

All distances are normalized by env.max_map_distance.
All coordinates are normalized to [0, 1] via env.normalize_position_2d().
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np


# ===========================================================================
# 1. Robot-Robot edges — ('robot', 'collaborate', 'robot') — 12-dim
# ===========================================================================

def build_robot_robot_edges(
    env,
    robot_names: list,
    robot_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """('robot', 'collaborate', 'robot') — 12-dim edge attr.

    For each pair (i, j):
    [distance, relative_dx, relative_dy, heading_diff,
     same_target, target_dist, target_gain_diff,
     battery_diff, comm_quality, overlap_ratio,
     base_dist_diff, frontier_density_diff]

    Returns: edge_index [2, E], edge_attr [E, 12]
    Bidirectional: both (i,j) and (j,i).
    """
    edge_index: List[List[int]] = []
    edge_attr: List[List[float]] = []

    max_dist = float(getattr(env, 'max_map_distance', 56.57))
    robot_positions = _get_robot_positions(env, robot_names)
    robot_targets = _get_robot_targets(env, robot_names)
    robot_batteries = _get_robot_batteries(env, robot_count)
    robot_comm = _get_robot_comm_quality(env, robot_count)

    for i in range(robot_count):
        for j in range(i + 1, robot_count):
            pos_i = robot_positions[i]
            pos_j = robot_positions[j]

            # Spatial features
            diff = pos_j[:2] - pos_i[:2]
            distance = float(np.linalg.norm(diff))
            distance_norm = float(np.clip(distance / max(max_dist, 1e-6), 0.0, 1.0))
            relative_dx = float(np.clip(diff[0] / max(max_dist, 1e-6), -1.0, 1.0))
            relative_dy = float(np.clip(diff[1] / max(max_dist, 1e-6), -1.0, 1.0))

            # Heading difference
            heading_diff = _compute_heading_diff(env, robot_names[i], robot_names[j])

            # Task features
            target_i = robot_targets[i]
            target_j = robot_targets[j]
            same_target = 1.0 if (target_i is not None and target_j is not None
                                   and np.allclose(target_i[:2], target_j[:2], atol=0.5)) else 0.0

            if target_i is not None and target_j is not None:
                target_dist = float(np.linalg.norm(target_i[:2] - target_j[:2]))
                target_dist_norm = float(np.clip(target_dist / max(max_dist, 1e-6), 0.0, 1.0))
                # gain_diff: difference in info_gain if available
                gain_i = float(target_i[2]) if len(target_i) > 2 else 0.0
                gain_j = float(target_j[2]) if len(target_j) > 2 else 0.0
                target_gain_diff = float(np.clip(gain_i - gain_j, -1.0, 1.0))
            else:
                target_dist_norm = 1.0
                target_gain_diff = 0.0

            # Status features
            battery_diff = float(np.clip(robot_batteries[i] - robot_batteries[j], -1.0, 1.0))
            comm_quality = float(min(robot_comm[i], robot_comm[j]))

            # Overlap ratio: fraction of frontier space that both robots could reach
            overlap_ratio = _estimate_overlap_ratio(env, pos_i, pos_j, max_dist)

            # Collaboration features
            base_dist_diff = _compute_base_dist_diff(env, robot_names, i, j, max_dist)
            frontier_density_diff = _compute_frontier_density_diff(env, pos_i, pos_j, max_dist)

            features = [
                distance_norm, relative_dx, relative_dy, heading_diff,
                same_target, target_dist_norm, target_gain_diff,
                battery_diff, comm_quality, overlap_ratio,
                base_dist_diff, frontier_density_diff,
            ]

            # Bidirectional edges
            edge_index.append([i, j])
            edge_attr.append(features)
            edge_index.append([j, i])
            # For reverse edge, flip relative direction
            features_rev = features.copy()
            features_rev[1] = -relative_dx
            features_rev[2] = -relative_dy
            features_rev[6] = -target_gain_diff
            features_rev[7] = -battery_diff
            # index 9 (overlap_ratio) is symmetric - do not overwrite it
            features_rev[10] = -base_dist_diff
            features_rev[11] = -frontier_density_diff
            edge_attr.append(features_rev)

    return _to_edge_arrays(edge_index, edge_attr, 12)


# ===========================================================================
# 2. Robot-Frontier edges — ('robot', 'to', 'frontier') — 7-dim
# ===========================================================================

def build_robot_frontier_edges(
    env,
    robot_names: list,
    frontier_poses: list,
    robot_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """('robot', 'to', 'frontier') — 7-dim edge attr.

    [centroid_x, centroid_y, astar_dist, info_gain, structure, hazard, objective]
    Use euclidean distance as A* approximation in lite.

    Returns: edge_index [2, E], edge_attr [E, 7]
    """
    edge_index: List[List[int]] = []
    edge_attr: List[List[float]] = []

    if not frontier_poses:
        return _empty_edge_arrays(7)

    max_dist = float(getattr(env, 'max_map_distance', 56.57))
    robot_positions = _get_robot_positions(env, robot_names)

    for robot_idx in range(robot_count):
        r_pos = robot_positions[robot_idx]
        for f_idx, cluster in enumerate(frontier_poses):
            cx, cy = _get_cluster_centroid(cluster)
            x_norm, y_norm = env.normalize_position_2d(cx, cy)

            # Euclidean distance as A* approximation
            dist = float(np.linalg.norm(r_pos[:2] - np.array([cx, cy])))
            dist_norm = float(np.clip(dist / max(max_dist, 1e-6), 0.0, 1.0))

            info_gain = float(getattr(cluster, 'info_gain', 0.0))
            structure = float(getattr(cluster, 'structure_coefficient', 0.5))
            hazard = float(getattr(cluster, 'hazard_coefficient', 0.0))
            objective = float(getattr(cluster, 'objective_coefficient', 0.0))

            edge_index.append([robot_idx, f_idx])
            edge_attr.append([x_norm, y_norm, dist_norm, info_gain, structure, hazard, objective])

    return _to_edge_arrays(edge_index, edge_attr, 7)


# ===========================================================================
# 3. Frontier-Robot edges — ('frontier', 'from', 'robot') — reverse of #2
# ===========================================================================

def build_frontier_robot_edges(
    rf_edge_index: np.ndarray,
    rf_edge_attr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """('frontier', 'from', 'robot') — reverse of robot-frontier.

    Same edge attr, reversed edge_index.
    """
    if rf_edge_index.shape[1] == 0:
        return _empty_edge_arrays(7)

    reversed_index = np.vstack((rf_edge_index[1], rf_edge_index[0]))
    return reversed_index, rf_edge_attr.copy()


# ===========================================================================
# 4. Frontier-Frontier edges — ('frontier', 'near', 'frontier') — 3-dim
# ===========================================================================

def build_frontier_frontier_edges(
    frontier_poses: list,
    threshold: float = 8.0,
    max_map_distance: float = 56.57,
) -> Tuple[np.ndarray, np.ndarray]:
    """('frontier', 'near', 'frontier') — 3-dim edge attr.

    [dist, info_gain_diff, direction_similarity]
    Only connect frontiers within threshold distance.
    Bidirectional.

    Returns: edge_index [2, E], edge_attr [E, 3]
    """
    edge_index: List[List[int]] = []
    edge_attr: List[List[float]] = []

    num_frontiers = len(frontier_poses)
    if num_frontiers < 2:
        return _empty_edge_arrays(3)

    positions = np.array([_get_cluster_centroid(c) for c in frontier_poses], dtype=np.float32)
    gains = np.array([float(getattr(c, 'info_gain', 0.0)) for c in frontier_poses], dtype=np.float32)

    # Compute direction vectors relative to centroid of all frontiers
    center = positions.mean(axis=0)
    dir_vectors = positions - center
    norms = np.linalg.norm(dir_vectors, axis=1, keepdims=True)
    norms = np.where(norms > 1e-6, norms, 1.0)
    dir_normalized = dir_vectors / norms

    threshold_sq = threshold * threshold
    max_dist = max(max_map_distance, 1e-6)

    for i in range(num_frontiers):
        for j in range(i + 1, num_frontiers):
            diff = positions[i] - positions[j]
            dist_sq = float(diff[0] * diff[0] + diff[1] * diff[1])
            if dist_sq > threshold_sq:
                continue

            dist = float(np.sqrt(dist_sq))
            dist_norm = float(np.clip(dist / max_dist, 0.0, 1.0))

            gain_diff_ij = float(np.clip(gains[i] - gains[j], -1.0, 1.0))
            direction_similarity = float(np.dot(dir_normalized[i], dir_normalized[j]))

            # i -> j
            edge_index.append([i, j])
            edge_attr.append([dist_norm, gain_diff_ij, direction_similarity])

            # j -> i
            edge_index.append([j, i])
            edge_attr.append([dist_norm, -gain_diff_ij, direction_similarity])

    return _to_edge_arrays(edge_index, edge_attr, 3)


# ===========================================================================
# 5. Robot-Visited edges — ('robot', 'near', 'visited') — 1-dim
# ===========================================================================

def build_robot_visited_edges(
    env,
    robot_names: list,
    visited_centroids: list,
    robot_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """('robot', 'near', 'visited') — 1-dim edge attr.

    Prefer the visited region that contains the robot's current grid cell.
    Fallback to nearest visited centroid when region ownership is unavailable.
    Returns: edge_index [2, E], edge_attr [E, 1]
    """
    edge_index: List[List[int]] = []
    edge_attr: List[List[float]] = []

    if not visited_centroids:
        return _empty_edge_arrays(1)

    max_dist = float(getattr(env, 'max_map_distance', 56.57))
    robot_positions = _get_robot_positions(env, robot_names)
    visited_positions = np.array(
        [node["pos"][:2] if isinstance(node, dict) else node[:2] for node in visited_centroids],
        dtype=np.float32,
    )
    region_lookup = _build_region_lookup(env, visited_centroids)

    for r_idx in range(robot_count):
        r_pos = robot_positions[r_idx][:2]
        owner_idx = _resolve_region_owner_index(env, region_lookup, r_pos)
        if owner_idx is None:
            distances = np.linalg.norm(visited_positions - r_pos, axis=1)
            owner_idx = int(np.argmin(distances))
            dist = float(distances[owner_idx])
        else:
            dist = float(np.linalg.norm(visited_positions[owner_idx] - r_pos))
        dist_norm = float(np.clip(dist / max(max_dist, 1e-6), 0.0, 1.0))

        edge_index.append([r_idx, owner_idx])
        edge_attr.append([dist_norm])

    return _to_edge_arrays(edge_index, edge_attr, 1)


# ===========================================================================
# 6. Visited-Robot edges — ('visited', 'from', 'robot') — reverse of #5
# ===========================================================================

def build_visited_robot_edges(
    rv_edge_index: np.ndarray,
    rv_edge_attr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """('visited', 'from', 'robot') — reverse."""
    if rv_edge_index.shape[1] == 0:
        return _empty_edge_arrays(1)

    reversed_index = np.vstack((rv_edge_index[1], rv_edge_index[0]))
    return reversed_index, rv_edge_attr.copy()


# ===========================================================================
# 7. Visited-Visited edges — ('visited', 'connect', 'visited') — 1-dim
# ===========================================================================

def build_visited_visited_edges(
    visited_centroids: list,
    max_map_distance: float = 56.57,
) -> Tuple[np.ndarray, np.ndarray]:
    """('visited', 'connect', 'visited') — 1-dim edge attr.

    [dist] between topologically adjacent visited regions.
    Uses neighbor information from LongTermMemoryLite if available,
    otherwise connects nearest neighbors by distance.

    Returns: edge_index [2, E], edge_attr [E, 1]
    """
    edge_index: List[List[int]] = []
    edge_attr: List[List[float]] = []

    num_visited = len(visited_centroids)
    if num_visited < 2:
        return _empty_edge_arrays(1)

    positions = np.array(
        [node["pos"][:2] if isinstance(node, dict) else node[:2] for node in visited_centroids],
        dtype=np.float32,
    )

    max_dist = max(max_map_distance, 1e-6)
    edge_set = set()

    # Try to use neighbor information
    has_neighbors = any(
        isinstance(node, dict) and 'neighbors' in node and node['neighbors']
        for node in visited_centroids
    )

    if has_neighbors:
        region_id_to_idx = {}
        for idx, node in enumerate(visited_centroids):
            if isinstance(node, dict):
                rid = node.get('region_id', idx)
                region_id_to_idx[rid] = idx

        for node in visited_centroids:
            if not isinstance(node, dict):
                continue
            src_region_id = node.get('region_id')
            if src_region_id not in region_id_to_idx:
                continue
            src_idx = region_id_to_idx[src_region_id]

            for neighbor_id in node.get('neighbors', set()):
                if neighbor_id not in region_id_to_idx:
                    continue
                dst_idx = region_id_to_idx[neighbor_id]

                edge_key = (min(src_idx, dst_idx), max(src_idx, dst_idx))
                if edge_key in edge_set:
                    continue
                edge_set.add(edge_key)

                dist = float(np.linalg.norm(positions[src_idx] - positions[dst_idx]))
                dist_norm = float(np.clip(dist / max_dist, 0.0, 1.0))

                # Bidirectional
                edge_index.append([src_idx, dst_idx])
                edge_attr.append([dist_norm])
                edge_index.append([dst_idx, src_idx])
                edge_attr.append([dist_norm])
    else:
        # Fallback: connect each visited region to its nearest neighbor
        for i in range(num_visited):
            distances = np.linalg.norm(positions - positions[i], axis=1)
            distances[i] = float('inf')  # exclude self
            nearest_idx = int(np.argmin(distances))
            if nearest_idx == i:
                continue

            edge_key = (min(i, nearest_idx), max(i, nearest_idx))
            if edge_key in edge_set:
                continue
            edge_set.add(edge_key)

            dist_norm = float(np.clip(distances[nearest_idx] / max_dist, 0.0, 1.0))

            edge_index.append([i, nearest_idx])
            edge_attr.append([dist_norm])
            edge_index.append([nearest_idx, i])
            edge_attr.append([dist_norm])

    return _to_edge_arrays(edge_index, edge_attr, 1)


# ===========================================================================
# 8. Frontier-Visited edges — ('frontier', 'near', 'visited') — 1-dim
# ===========================================================================

def build_frontier_visited_edges(
    frontier_poses: list,
    visited_centroids: list,
    env=None,
    max_map_distance: float = 56.57,
) -> Tuple[np.ndarray, np.ndarray]:
    """('frontier', 'near', 'visited') — 1-dim edge attr.

    Prefer the visited region that contains the frontier's known-side anchor.
    Fallback to nearest visited centroid.
    Returns: edge_index [2, E], edge_attr [E, 1]
    """
    edge_index: List[List[int]] = []
    edge_attr: List[List[float]] = []

    if not frontier_poses or not visited_centroids:
        return _empty_edge_arrays(1)

    visited_positions = np.array(
        [node["pos"][:2] if isinstance(node, dict) else node[:2] for node in visited_centroids],
        dtype=np.float32,
    )
    region_lookup = _build_region_lookup(env, visited_centroids)

    max_dist = max(max_map_distance, 1e-6)

    for f_idx, cluster in enumerate(frontier_poses):
        cx, cy = _get_cluster_centroid(cluster)
        f_pos = np.array([cx, cy], dtype=np.float32)
        owner_idx = _resolve_region_owner_index(env, region_lookup, f_pos)
        if owner_idx is None:
            distances = np.linalg.norm(visited_positions - f_pos, axis=1)
            owner_idx = int(np.argmin(distances))
            dist = float(distances[owner_idx])
        else:
            dist = float(np.linalg.norm(visited_positions[owner_idx] - f_pos))
        dist_norm = float(np.clip(dist / max_dist, 0.0, 1.0))

        edge_index.append([f_idx, owner_idx])
        edge_attr.append([dist_norm])

    return _to_edge_arrays(edge_index, edge_attr, 1)


# ===========================================================================
# 9. Visited-Frontier edges — ('visited', 'from', 'frontier') — reverse of #8
# ===========================================================================

def build_visited_frontier_edges(
    fv_edge_index: np.ndarray,
    fv_edge_attr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """('visited', 'from', 'frontier') — reverse."""
    if fv_edge_index.shape[1] == 0:
        return _empty_edge_arrays(1)

    reversed_index = np.vstack((fv_edge_index[1], fv_edge_index[0]))
    return reversed_index, fv_edge_attr.copy()


# ===========================================================================
# Internal helpers
# ===========================================================================

def _get_robot_positions(env, robot_names: list) -> List[np.ndarray]:
    """Get robot positions as list of numpy arrays.

    Under strict delivery / live resource belief, strictly uses delivered central
    poses and fails closed if missing (never falls back to real-time oracle pose).
    """
    get_pose = getattr(env, 'get_central_robot_pose', None)
    strict = bool(getattr(env, 'strict_map_delivery', False) or getattr(env, 'live_resource_belief', False))
    server_positions = getattr(env, '_server_robot_positions', None)
    true_positions = getattr(env, 'robot_positions_dict', {})
    positions = []
    for name in robot_names:
        if callable(get_pose):
            pos = get_pose(name)
        elif server_positions is not None and name in server_positions:
            pos = server_positions[name]
        elif strict:
            raise RuntimeError(f"strict delivery enabled but delivered pose missing for {name!r}")
        else:
            pos = true_positions.get(name, np.zeros(3, dtype=np.float32))
        positions.append(np.asarray(pos, dtype=np.float32))
    return positions


def _build_region_lookup(env, visited_centroids: list) -> Optional[dict]:
    if env is None or not visited_centroids:
        return None
    if not hasattr(env, "visual_env") or not hasattr(env.visual_env, "world_to_grid"):
        return None

    lookup = {}
    for idx, node in enumerate(visited_centroids):
        if not isinstance(node, dict):
            continue
        cell_ids = np.asarray(node.get("cell_ids", ()), dtype=np.int64)
        if cell_ids.size == 0:
            continue
        for cell_id in cell_ids.tolist():
            lookup[int(cell_id)] = idx
    return lookup if lookup else None


def _resolve_region_owner_index(env, region_lookup: Optional[dict], world_pos: np.ndarray) -> Optional[int]:
    if env is None or region_lookup is None:
        return None
    if not hasattr(env, "visual_env") or not hasattr(env.visual_env, "world_to_grid"):
        return None
    try:
        gx, gy = env.visual_env.world_to_grid(float(world_pos[0]), float(world_pos[1]))
    except Exception:
        return None
    width = int(getattr(env.server_global_map, "shape", (0, 0))[1]) if getattr(env, "server_global_map", None) is not None else 0
    if width <= 0:
        grid = getattr(env, "global_map", None)
        if grid is not None:
            width = int(grid.shape[1])
    if width <= 0:
        return None
    cell_id = int(gy) * width + int(gx)
    return region_lookup.get(cell_id)


def _get_robot_targets(env, robot_names: list) -> List[Optional[np.ndarray]]:
    """Get robot targets (last_goal_positions). Returns None for each robot without target."""
    targets = []
    goal_dict = getattr(env, 'last_goal_positions', {})
    for name in robot_names:
        target = goal_dict.get(name)
        if target is not None:
            targets.append(np.asarray(target, dtype=np.float32))
        else:
            targets.append(None)
    return targets


def _get_robot_batteries(env, robot_count: int) -> List[float]:
    """Get normalized battery levels for all robots."""
    batteries = []
    for i in range(robot_count):
        power_status = _safe_list_get(getattr(env, 'power_status', None), i)
        if power_status is not None:
            soc = getattr(power_status, 'soc_percent', 100.0)
            batteries.append(float(np.clip(soc / 100.0, 0.0, 1.0)))
        else:
            batteries.append(1.0)
    return batteries


def _get_robot_comm_quality(env, robot_count: int) -> List[float]:
    """Get normalized communication quality for all robots."""
    qualities = []
    for i in range(robot_count):
        comm_qos = _safe_list_get(getattr(env, 'communication_qos', None), i)
        if comm_qos is not None:
            bandwidth = getattr(comm_qos, 'bandwidth_mbps', 100.0)
            qualities.append(float(np.clip(bandwidth / 100.0, 0.0, 1.0)))
        else:
            qualities.append(1.0)
    return qualities


def _compute_heading_diff(env, robot_name_i: str, robot_name_j: str) -> float:
    """Compute heading difference between two robots in [0, 1].

    Strictly uses delivered central current & previous poses (get_central_robot_pose
    and get_central_prev_robot_pose) so real-time undelivered trajectories cannot leak.
    """
    get_curr = getattr(env, 'get_central_robot_pose', None)
    get_prev = getattr(env, 'get_central_prev_robot_pose', None)
    strict = bool(getattr(env, 'strict_map_delivery', False) or getattr(env, 'live_resource_belief', False))
    server_curr = getattr(env, '_server_robot_positions', None)
    server_prev = getattr(env, '_server_prev_robot_positions', None)
    true_curr = getattr(env, 'robot_positions_dict', {})
    true_prev = getattr(env, 'prev_robot_positions_dict', {})

    def heading(name):
        if callable(get_curr) and callable(get_prev):
            curr = get_curr(name)
            prev = get_prev(name)
        elif strict:
            if server_curr is None or name not in server_curr or server_prev is None or name not in server_prev:
                raise RuntimeError(f"strict delivery enabled but delivered curr/prev pose missing for {name!r}")
            curr = server_curr[name]
            prev = server_prev[name]
        else:
            curr = server_curr.get(name) if (server_curr is not None and name in server_curr) else true_curr.get(name)
            prev = server_prev.get(name) if (server_prev is not None and name in server_prev) else true_prev.get(name)
        if prev is None or curr is None:
            return None
        diff = np.asarray(curr, dtype=np.float32)[:2] - np.asarray(prev, dtype=np.float32)[:2]
        norm = float(np.linalg.norm(diff))
        if norm < 1e-6:
            return None
        return diff / norm

    h_i = heading(robot_name_i)
    h_j = heading(robot_name_j)

    if h_i is None or h_j is None:
        return 0.5  # unknown -> neutral

    cos_sim = float(np.clip(np.dot(h_i, h_j), -1.0, 1.0))
    return float(np.clip((cos_sim + 1.0) * 0.5, 0.0, 1.0))


def _estimate_overlap_ratio(env, pos_i: np.ndarray, pos_j: np.ndarray, max_dist: float) -> float:
    """Estimate overlap ratio of exploration ranges.

    Simple heuristic: overlap decreases with distance.
    """
    dist = float(np.linalg.norm(pos_i[:2] - pos_j[:2]))
    # Assume each robot covers a radius of ~max_dist/4
    coverage_radius = max_dist / 4.0
    overlap = max(0.0, 2.0 * coverage_radius - dist) / (2.0 * coverage_radius)
    return float(np.clip(overlap, 0.0, 1.0))


def _compute_base_dist_diff(env, robot_names: list, i: int, j: int, max_dist: float) -> float:
    """Compute difference in base distance for two robots using delivered central poses."""
    pos_i, pos_j = _get_robot_positions(env, [robot_names[i], robot_names[j]])

    dist_i = float(np.linalg.norm(pos_i[:2]))
    dist_j = float(np.linalg.norm(pos_j[:2]))
    diff = dist_i - dist_j

    return float(np.clip(diff / max(max_dist, 1e-6), -1.0, 1.0))


def _compute_frontier_density_diff(env, pos_i: np.ndarray, pos_j: np.ndarray, max_dist: float) -> float:
    """Compute difference in local frontier density around two robots.

    Counts frontiers within a radius of each robot.
    """
    selected_frontiers = getattr(env, 'selected_frontiers', [])
    if not selected_frontiers:
        return 0.0

    radius = max_dist / 4.0
    radius_sq = radius * radius

    count_i = 0
    count_j = 0
    for cluster in selected_frontiers:
        cx, cy = _get_cluster_centroid(cluster)
        dx_i = pos_i[0] - cx
        dy_i = pos_i[1] - cy
        dx_j = pos_j[0] - cx
        dy_j = pos_j[1] - cy
        if dx_i * dx_i + dy_i * dy_i < radius_sq:
            count_i += 1
        if dx_j * dx_j + dy_j * dy_j < radius_sq:
            count_j += 1

    max_count = max(count_i, count_j, 1)
    return float(np.clip((count_i - count_j) / max_count, -1.0, 1.0))


def _get_cluster_centroid(cluster) -> Tuple[float, float]:
    """Extract (x, y) from cluster centroid, handling both dataclass and dict."""
    centroid = getattr(cluster, 'centroid', None)
    if centroid is not None:
        return float(getattr(centroid, 'x', 0.0)), float(getattr(centroid, 'y', 0.0))
    pos = cluster.get('centroid', cluster.get('pos', (0.0, 0.0)))
    return float(pos[0]), float(pos[1])


def _safe_list_get(source_list, idx: int):
    """Safely get item from list by index."""
    if source_list is None:
        return None
    if idx < 0 or idx >= len(source_list):
        return None
    return source_list[idx]


def _to_edge_arrays(
    edge_index: List[List[int]],
    edge_attr: List[List[float]],
    attr_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert edge lists to numpy arrays."""
    if not edge_index:
        return _empty_edge_arrays(attr_dim)
    return (
        np.asarray(edge_index, dtype=np.int64).T,
        np.asarray(edge_attr, dtype=np.float32),
    )


def _empty_edge_arrays(attr_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return empty edge arrays with correct shape."""
    return (
        np.empty((2, 0), dtype=np.int64),
        np.zeros((0, attr_dim), dtype=np.float32),
    )
