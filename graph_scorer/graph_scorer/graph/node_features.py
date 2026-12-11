"""Node feature construction for the collaborative scorer graph.

Builds feature arrays for 3 node types:
- Robot: 23-dim (position, target, lock, recovery, movement, memory, resources, trends)
- Frontier: 15-dim (position, info_gain, structure, hazard, objective, age, delta, stability,
  cluster_size, local_density, nearest_neighbor_distance, nearest_region_degree,
  nearest_region_is_bottleneck, global_frontier_count)
- Visited: 14-dim (position, known/free ratio, area_type, visit_time, count, comm)

All positions are normalized to [0, 1] via env.normalize_position_2d().
All distances are normalized by env.max_map_distance.
Only current server-observable topology state is used — no future leakage.
"""

import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Robot node features — 23 dims
# ---------------------------------------------------------------------------

def build_robot_features(env, robot_name: str, robot_idx: int, robot_count: int) -> np.ndarray:
    """Build 23-dim robot feature vector.

    Reads from env (LiteRLExploreEnv):
    - position: env.robot_positions_dict[robot_name]
    - target: env.last_goal_positions (if available)
    - local_obs: env.get_local_observation(robot_name) -> 16 dims
    - resources: use defaults (1.0) in lite, or env attributes if available

    Output 23 dims:
    [pos_x, pos_y, target_x, target_y, target_dist,
     lock_x, lock_y,
     recovery_onehot(4),
     is_moving, min_visited_dist, intent_alignment, time_ratio, local_coverage,
     battery, compute, comm_bandwidth_norm, comm_packet_loss_factor, cargo,
     battery_trend, compute_trend]
    """
    features: List[float] = []

    # ---- Part 1: local observation (first 16 dims) ----
    local_obs = _get_local_obs(env, robot_name)
    # local_obs is 16-dim: [pos_x, pos_y, target_x, target_y, target_dist,
    #   lock_x, lock_y, recovery(4), is_moving, min_visited_dist,
    #   intent_alignment, time_ratio, local_coverage]
    features.extend(local_obs[:16].tolist())

    # ---- Part 2: resources (5 dims) — prefer server belief ----
    battery, compute, comm_bandwidth_norm, comm_packet_loss_factor, cargo = _get_resources(env, robot_idx, robot_name=robot_name)
    features.extend([battery, compute, comm_bandwidth_norm, comm_packet_loss_factor, cargo])

    # ---- Part 3: trends (2 dims) — prefer server belief ----
    battery_trend, compute_trend = _get_resource_trends(env, robot_idx, robot_name=robot_name)
    features.extend([battery_trend, compute_trend])

    arr = np.array(features, dtype=np.float32)
    assert arr.shape[0] == 23, f"Robot feature dim mismatch: expected 23, got {arr.shape[0]}"
    return arr


def _get_local_obs(env, robot_name: str) -> np.ndarray:
    """Get 16-dim local observation from env, constructing fallback if needed."""
    try:
        obs = env.get_local_observation(robot_name)
        if obs is not None and len(obs) >= 16:
            return np.asarray(obs[:16], dtype=np.float32)
    except Exception:
        pass

    # Fallback: construct from env attributes
    features: List[float] = []

    # pos (2) — strictly use delivered central pose (fail-closed under strict delivery)
    get_pose = getattr(env, 'get_central_robot_pose', None)
    strict = bool(getattr(env, 'strict_map_delivery', False) or getattr(env, 'live_resource_belief', False))
    server_positions = getattr(env, '_server_robot_positions', None)
    if callable(get_pose):
        robot_pos = get_pose(robot_name)
    elif server_positions is not None and robot_name in server_positions:
        robot_pos = server_positions[robot_name]
    elif strict:
        raise RuntimeError(f"strict delivery enabled but delivered pose missing for {robot_name!r}")
    else:
        robot_pos = env.robot_positions_dict.get(robot_name)
    if robot_pos is not None:
        x_norm, y_norm = env.normalize_position_2d(float(robot_pos[0]), float(robot_pos[1]))
        features.extend([x_norm, y_norm])
    else:
        features.extend([0.5, 0.5])

    # target (3): target_x, target_y, target_dist — distance uses server pose
    target_pos = getattr(env, 'last_goal_positions', {}).get(robot_name)
    if target_pos is not None:
        tx, ty = env.normalize_position_2d(float(target_pos[0]), float(target_pos[1]))
        dist = env.normalize_distance(float(np.linalg.norm(robot_pos[:2] - target_pos[:2]))) if robot_pos is not None else 1.0
        features.extend([tx, ty, dist])
    else:
        features.extend([0.5, 0.5, 1.0])

    # lock_x, lock_y (2)
    features.extend([0.0, 0.0])

    # recovery onehot (4): NORMAL, STUCK, RECOVERING, DEAD
    features.extend([1.0, 0.0, 0.0, 0.0])

    # is_moving (1) — prefer server belief
    server_res = getattr(env, '_server_resource_state', None)
    if server_res is not None and robot_name in server_res:
        features.append(float(server_res[robot_name].get("moving", 0.0)))
    else:
        moving_flags = getattr(env, '_robot_moving_flags', {})
        features.append(float(moving_flags.get(robot_name, 0.0)))

    # min_visited_dist (1) — use server position for distance
    min_visited_dist = 1.0
    try:
        visited_nodes = env.long_term_memory.get_memory()
        if visited_nodes and robot_pos is not None:
            min_dist = min(float(np.linalg.norm(robot_pos[:2] - node["pos"][:2])) for node in visited_nodes)
            min_visited_dist = env.normalize_distance(min_dist, getattr(env, 'max_visited_distance', env.max_map_distance))
    except Exception:
        pass
    features.append(min_visited_dist)

    # intent_alignment (1)
    features.append(0.5)

    # time_ratio (1)
    step_count = getattr(env, '_step_count', 0)
    max_steps = max(getattr(env, '_max_steps', 128), 1)
    features.append(float(np.clip(step_count / max_steps, 0.0, 1.0)))

    # local_coverage (1)
    features.append(0.0)

    arr = np.array(features, dtype=np.float32)
    assert arr.shape[0] == 16, f"Fallback local_obs dim mismatch: expected 16, got {arr.shape[0]}"
    return arr


def _get_resources(env, robot_idx: int, robot_name: str = None) -> tuple:
    """Get communication-aligned resource features for robot at index.

    Returns ``(battery, compute, comm_bandwidth_norm, comm_packet_loss_factor, cargo)``.
    Prefers server belief from ``_server_resource_state`` when available, then falls back to
    explicit communication_qos. ``comm_packet_loss_factor`` is normalized to
    ``1 - packet_loss_percent / 100`` so the graph can reconstruct the teacher comm rule.
    """
    server_res = getattr(env, '_server_resource_state', None)
    comm_qos = _safe_list_get(getattr(env, 'communication_qos', None), robot_idx)
    if server_res is not None and robot_name is not None and robot_name in server_res:
        sr = server_res[robot_name]
        battery = float(np.clip(float(sr.get("battery_soc", 100.0)) / 100.0, 0.0, 1.0))
        compute = float(np.clip(1.0 - float(sr.get("cpu_usage", 0.0)) / 500.0, 0.0, 1.0))
        if bool(getattr(env, 'live_resource_belief', False)) and "comm_quality" in sr:
            # Live belief: the severity-based comm_quality stands in for the
            # link-goodness channel. Raw bandwidth hard-zeroes beyond
            # comm_max_range_m, starving this input exactly in the degraded
            # regimes the scorer must rank; belief quality stays continuous.
            packet_loss_pct = float(
                sr.get(
                    "packet_loss_percent",
                    sr.get(
                        "comm_packet_loss_percent",
                        getattr(comm_qos, 'packet_loss_percent', 0.0) if comm_qos is not None else 0.0,
                    ),
                )
            )
            comm_bandwidth_norm = float(np.clip(float(sr.get("comm_quality", 1.0)), 0.0, 1.0))
            comm_packet_loss_factor = float(np.clip(1.0 - (packet_loss_pct / 100.0), 0.0, 1.0))
            cargo_or_conf = (
                float(env.get_central_pose_confidence(robot_name))
                if (os.environ.get("V13_NODE_POSE_CONF_FEAT", "0") == "1" and hasattr(env, "get_central_pose_confidence"))
                else 1.0
            )
            return battery, compute, comm_bandwidth_norm, comm_packet_loss_factor, cargo_or_conf
        bandwidth = float(
            sr.get(
                "bandwidth_mbps",
                sr.get(
                    "comm_bandwidth_mbps",
                    getattr(comm_qos, 'bandwidth_mbps', 100.0) if comm_qos is not None else 100.0,
                ),
            )
        )
        packet_loss_pct = float(
            sr.get(
                "packet_loss_percent",
                sr.get(
                    "comm_packet_loss_percent",
                    getattr(comm_qos, 'packet_loss_percent', 0.0) if comm_qos is not None else 0.0,
                ),
            )
        )
        comm_bandwidth_norm = float(np.clip(bandwidth / 100.0, 0.0, 1.0))
        comm_packet_loss_factor = float(np.clip(1.0 - (packet_loss_pct / 100.0), 0.0, 1.0))
        cargo_or_conf = (
            float(env.get_central_pose_confidence(robot_name))
            if (os.environ.get("V13_NODE_POSE_CONF_FEAT", "0") == "1" and hasattr(env, "get_central_pose_confidence"))
            else 1.0
        )
        return battery, compute, comm_bandwidth_norm, comm_packet_loss_factor, cargo_or_conf

    # Fallback: true resource state
    battery = 1.0
    power_status = _safe_list_get(getattr(env, 'power_status', None), robot_idx)
    if power_status is not None:
        soc = getattr(power_status, 'soc_percent', 100.0)
        battery = float(np.clip(soc / 100.0, 0.0, 1.0))

    compute = 1.0
    comp_status = _safe_list_get(getattr(env, 'computation_status', None), robot_idx)
    if comp_status is not None:
        cpu = getattr(comp_status, 'cpu_usage_percent', 0.0)
        compute = float(np.clip(1.0 - cpu / 500.0, 0.0, 1.0))

    comm_bandwidth_norm = 1.0
    comm_packet_loss_factor = 1.0
    if comm_qos is not None:
        bandwidth = getattr(comm_qos, 'bandwidth_mbps', 100.0)
        packet_loss_pct = getattr(comm_qos, 'packet_loss_percent', 0.0)
        comm_bandwidth_norm = float(np.clip(bandwidth / 100.0, 0.0, 1.0))
        comm_packet_loss_factor = float(np.clip(1.0 - (packet_loss_pct / 100.0), 0.0, 1.0))

    return battery, compute, comm_bandwidth_norm, comm_packet_loss_factor, 1.0


def _get_resource_trends(env, robot_idx: int, robot_name: str = None) -> tuple:
    """Get (battery_trend, compute_trend) — change rate per step.

    Tries server resource history first, then true resource state.
    Returns values in [-1, 1] representing trend direction and magnitude.
    """
    battery_trend = 0.0
    compute_trend = 0.0

    # Try server resource history if available
    server_res_history = getattr(env, '_server_resource_state_prev', None)
    server_res = getattr(env, '_server_resource_state', None)
    if server_res_history is not None and server_res is not None and robot_name is not None:
        if robot_name in server_res_history and robot_name in server_res:
            prev = server_res_history[robot_name]
            curr = server_res[robot_name]
            battery_trend = float(np.clip((float(curr.get("battery_soc", 100.0)) - float(prev.get("battery_soc", 100.0))) / 100.0, -1.0, 1.0))
            compute_trend = float(np.clip((float(curr.get("cpu_usage", 0.0)) - float(prev.get("cpu_usage", 0.0))) / 500.0, -1.0, 1.0))
            return battery_trend, compute_trend

    # Fallback: true resource state
    prev_power = _safe_list_get(getattr(env, '_prev_power_status', None), robot_idx)
    curr_power = _safe_list_get(getattr(env, 'power_status', None), robot_idx)
    if prev_power is not None and curr_power is not None:
        prev_soc = getattr(prev_power, 'soc_percent', 100.0)
        curr_soc = getattr(curr_power, 'soc_percent', 100.0)
        battery_trend = float(np.clip((curr_soc - prev_soc) / 100.0, -1.0, 1.0))

    prev_comp = _safe_list_get(getattr(env, '_prev_computation_status', None), robot_idx)
    curr_comp = _safe_list_get(getattr(env, 'computation_status', None), robot_idx)
    if prev_comp is not None and curr_comp is not None:
        prev_cpu = getattr(prev_comp, 'cpu_usage_percent', 0.0)
        curr_cpu = getattr(curr_comp, 'cpu_usage_percent', 0.0)
        compute_trend = float(np.clip((curr_cpu - prev_cpu) / 500.0, -1.0, 1.0))

    return battery_trend, compute_trend


# ---------------------------------------------------------------------------
# Frontier node features — 19 dims (20 with decision-time pocket area)
# ---------------------------------------------------------------------------

# Log-normalization scale for the optional pocket_area_m2 dim. Labels max out
# around ~1248 m2; 2000 m2 leaves headroom without flattening the range.
POCKET_AREA_LOG_NORM_M2 = 2000.0


def _get_pocket_area_m2(cluster) -> Optional[float]:
    """pocket_area_m2 from an attribute- or dict-style cluster, else None."""
    value = getattr(cluster, 'pocket_area_m2', None)
    if value is None and hasattr(cluster, 'get'):
        value = cluster.get('pocket_area_m2', None)
    if value is None:
        return None
    return float(value)


def _pocket_dim_enabled(env, frontier_cluster) -> bool:
    """Decide once per env/build whether the 20th pocket dim is emitted.

    Probes the FIRST cluster of ``env.selected_frontiers`` (the exact list the
    graph builder iterates) so every cluster in a graph gets the same dim
    count and the per-node tensors stack. Falls back to the passed cluster
    when the env exposes no frontier list (e.g. direct unit-test calls).
    """
    frontiers = list(getattr(env, 'selected_frontiers', []) or [])
    probe = frontiers[0] if frontiers else frontier_cluster
    return _get_pocket_area_m2(probe) is not None


def _frontier_extra_feature(env) -> Optional[str]:
    value = getattr(env, "_graph_frontier_extra_feature", None)
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized not in {"size_ratio"}:
        raise ValueError(
            f"unsupported graph frontier extra feature: {value!r}"
        )
    return normalized


def _cluster_size(cluster) -> float:
    value = getattr(cluster, "size", None)
    if value is None and hasattr(cluster, "get"):
        value = cluster.get("size", 0.0)
    return max(float(value or 0.0), 0.0)


def _frontier_size_ratio(frontier_cluster, env) -> float:
    """Exact decision-time cell-count utility used by live costutil."""

    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    sizes = [_cluster_size(cluster) for cluster in frontiers]
    maximum = max(sizes, default=0.0)
    if maximum <= 0.0:
        return 1.0 if frontiers else 0.0
    return float(np.clip(_cluster_size(frontier_cluster) / maximum, 0.0, 1.0))


def build_frontier_features(frontier_cluster: dict, env) -> np.ndarray:
    """Build 19-dim frontier feature from current topology state only.

    Base fields:
    - centroid, info_gain, structure, hazard, objective, age_steps,
      raw_info_gain_delta, stability

    Added topology-context fields derived only from current server-observable state:
    - cluster_size_norm
    - local_frontier_density_norm
    - nearest_frontier_distance_norm
    - nearest_region_degree_norm
    - nearest_region_is_bottleneck
    - global_frontier_count_norm
    - frontier_gain_rank_norm
    - frontier_size_rank_norm
    - nearest_region_nearby_frontier_count_norm
    - nearest_region_is_dead_end

    Optional 20th dim is selected explicitly by the runtime contract.  The
    ``size_ratio`` contract appends the exact causal cell-count utility used
    by live costutil, ``frontier.size / max(frontier.size)``.  Otherwise, when
    the sim exposes a
    non-None ``pocket_area_m2`` on the clusters (visual env constructed with
    ``pocket_frontier_features=True``), a 20th dim
    ``log1p(pocket_area_m2) / log1p(POCKET_AREA_LOG_NORM_M2)`` clipped to
    [0, 1] is appended; otherwise exactly the legacy 19 dims are emitted so
    models trained on old features see unchanged graphs. The dim count is
    decided once per env/build via the first cluster of
    ``env.selected_frontiers`` (see ``_pocket_dim_enabled``); within an
    enabled env, clusters missing the attribute are 0.0-filled so the tensor
    stays rectangular. With the sim flag on, training configs must set
    ``model.raw_frontier: 20``.
    """
    cx, cy = _get_centroid(frontier_cluster)
    x_norm, y_norm = env.normalize_position_2d(cx, cy)

    info_gain = float(getattr(frontier_cluster, 'info_gain', 0.0))
    structure = float(getattr(frontier_cluster, 'structure_coefficient', 0.5))
    hazard = float(getattr(frontier_cluster, 'hazard_coefficient', 0.0))
    objective = float(getattr(frontier_cluster, 'objective_coefficient', 0.0))
    max_steps = max(getattr(env, '_max_steps', 128), 1)
    age_steps = float(getattr(frontier_cluster, 'age_steps', 0.0))
    age_norm = float(np.clip(age_steps / max_steps, 0.0, 1.0))
    raw_info_gain_delta = float(getattr(frontier_cluster, 'raw_info_gain_delta', 0.0))
    raw_info_gain_delta = float(np.clip(raw_info_gain_delta, -1.0, 1.0))
    stability = float(np.clip(float(getattr(frontier_cluster, 'stability', 1.0)), 0.0, 1.0))

    max_frontier_cells = max(float(getattr(env, 'max_frontier_cell_count', 200.0)), 1.0)
    cluster_size = float(getattr(frontier_cluster, 'size', 0.0))
    cluster_size_norm = float(np.clip(cluster_size / max_frontier_cells, 0.0, 1.0))

    frontier_positions = _current_frontier_positions(env)
    local_frontier_density_norm = _local_frontier_density(cx, cy, frontier_positions, env)
    nearest_frontier_distance_norm = _nearest_frontier_distance(cx, cy, frontier_positions, env)
    nearest_region_degree_norm, nearest_region_is_bottleneck, nearest_region_nearby_frontier_count_norm, nearest_region_is_dead_end = _nearest_region_topology(cx, cy, env)
    global_frontier_count_norm = _global_frontier_count(env)
    frontier_gain_rank_norm, frontier_size_rank_norm = _frontier_relative_ranks(frontier_cluster, env)

    values = [
        x_norm,
        y_norm,
        info_gain,
        structure,
        hazard,
        objective,
        age_norm,
        raw_info_gain_delta,
        stability,
        cluster_size_norm,
        local_frontier_density_norm,
        nearest_frontier_distance_norm,
        nearest_region_degree_norm,
        nearest_region_is_bottleneck,
        global_frontier_count_norm,
        frontier_gain_rank_norm,
        frontier_size_rank_norm,
        nearest_region_nearby_frontier_count_norm,
        nearest_region_is_dead_end,
    ]

    extra_feature = _frontier_extra_feature(env)
    if extra_feature is not None and _pocket_dim_enabled(env, frontier_cluster):
        raise ValueError(
            "frontier size-ratio and pocket-area features cannot both occupy "
            "the optional 20th column"
        )
    if extra_feature == "size_ratio":
        values.append(_frontier_size_ratio(frontier_cluster, env))
    elif _pocket_dim_enabled(env, frontier_cluster):
        pocket_area_m2 = _get_pocket_area_m2(frontier_cluster)
        if pocket_area_m2 is None:
            # Mixed-None inside an enabled env: 0.0-fill so dims stay uniform.
            pocket_norm = 0.0
        else:
            pocket_norm = float(
                np.clip(
                    np.log1p(max(pocket_area_m2, 0.0)) / np.log1p(POCKET_AREA_LOG_NORM_M2),
                    0.0,
                    1.0,
                )
            )
        values.append(pocket_norm)

    return np.array(values, dtype=np.float32)


def _get_centroid(cluster) -> tuple:
    """Extract (x, y) from cluster centroid."""
    centroid = getattr(cluster, 'centroid', None)
    if centroid is not None:
        return float(getattr(centroid, 'x', 0.0)), float(getattr(centroid, 'y', 0.0))
    # dict-style
    pos = cluster.get('centroid', cluster.get('pos', (0.0, 0.0)))
    return float(pos[0]), float(pos[1])


def _current_frontier_positions(env) -> np.ndarray:
    frontiers = list(getattr(env, 'selected_frontiers', []) or [])
    if not frontiers:
        return np.zeros((0, 2), dtype=np.float32)
    rows = []
    for frontier in frontiers:
        fx, fy = _get_centroid(frontier)
        rows.append([fx, fy])
    return np.asarray(rows, dtype=np.float32)


def _local_frontier_density(x: float, y: float, frontier_positions: np.ndarray, env) -> float:
    if frontier_positions.size == 0:
        return 0.0
    max_dist = float(max(getattr(env, 'max_map_distance', 1.0), 1e-6))
    radius = max(max_dist / 6.0, 2.0)
    pos = np.array([x, y], dtype=np.float32)
    distances = np.linalg.norm(frontier_positions - pos, axis=1)
    count = int(np.count_nonzero(distances <= radius))
    return float(np.clip(count / 20.0, 0.0, 1.0))


def _nearest_frontier_distance(x: float, y: float, frontier_positions: np.ndarray, env) -> float:
    if frontier_positions.shape[0] <= 1:
        return 1.0
    max_dist = float(max(getattr(env, 'max_map_distance', 1.0), 1e-6))
    pos = np.array([x, y], dtype=np.float32)
    distances = np.linalg.norm(frontier_positions - pos, axis=1)
    distances = distances[distances > 1e-6]
    if distances.size == 0:
        return 1.0
    return float(np.clip(float(distances.min()) / max_dist, 0.0, 1.0))


def _nearest_region_topology(x: float, y: float, env) -> tuple[float, float, float, float]:
    visited_nodes = list(getattr(getattr(env, 'long_term_memory', None), 'get_memory', lambda: [])() or [])
    if not visited_nodes:
        return 0.0, 0.0, 0.0, 0.0
    pos = np.array([x, y], dtype=np.float32)
    best_node = None
    best_dist = float('inf')
    for node in visited_nodes:
        node_pos = np.asarray(node.get('pos', np.zeros(2, dtype=np.float32))[:2], dtype=np.float32)
        dist = float(np.linalg.norm(node_pos - pos))
        if dist < best_dist:
            best_dist = dist
            best_node = node
    if best_node is None:
        return 0.0, 0.0, 0.0, 0.0
    degree = float(best_node.get('degree', len(best_node.get('neighbors', []))))
    degree_norm = float(np.clip(degree / 8.0, 0.0, 1.0))
    bottleneck = float(np.clip(float(best_node.get('is_bottleneck', 0.0)), 0.0, 1.0))
    nearby_frontier_count = float(best_node.get('nearby_frontier_count', 0.0))
    nearby_frontier_count_norm = float(np.clip(nearby_frontier_count / 10.0, 0.0, 1.0))
    is_dead_end = float(np.clip(float(best_node.get('is_dead_end', 0.0)), 0.0, 1.0))
    return degree_norm, bottleneck, nearby_frontier_count_norm, is_dead_end


def _global_frontier_count(env) -> float:
    count = float(len(list(getattr(env, 'selected_frontiers', []) or [])))
    return float(np.clip(count / 100.0, 0.0, 1.0))


def _frontier_relative_ranks(frontier_cluster: dict, env) -> tuple[float, float]:
    frontiers = list(getattr(env, 'selected_frontiers', []) or [])
    if not frontiers:
        return 0.0, 0.0
    info_gains = [float(getattr(cluster, 'info_gain', 0.0)) for cluster in frontiers]
    sizes = [float(getattr(cluster, 'size', 0.0)) for cluster in frontiers]
    info_gain = float(getattr(frontier_cluster, 'info_gain', 0.0))
    size = float(getattr(frontier_cluster, 'size', 0.0))
    gain_rank = sum(1 for value in info_gains if value < info_gain)
    size_rank = sum(1 for value in sizes if value < size)
    denom = max(len(frontiers) - 1, 1)
    return float(gain_rank / denom), float(size_rank / denom)


# ---------------------------------------------------------------------------
# Visited node features — 14 dims
# ---------------------------------------------------------------------------

def build_visited_features(visited_centroid: dict, env) -> np.ndarray:
    """Build 14-dim visited feature.

    visited_centroid comes from LongTermMemoryLite centroids.
    Fields: pos, known_ratio, free_ratio, area, region_id, neighbors,
            area_type (optional), last_visit_time (optional),
            visit_count (optional), avg_comm_quality (optional),
            degree (optional), is_dead_end (optional),
            is_bottleneck (optional), nearby_frontier_count (optional)

    Output 14 dims:
    [x_norm, y_norm, known_ratio, free_ratio, area_type,
     last_visit_time, visit_count, avg_comm_quality,
     avg_packet_loss_rate, avg_comm_latency_ms,
     degree, is_dead_end, is_bottleneck, nearby_frontier_count]
    """
    pos = visited_centroid.get('pos', np.zeros(2, dtype=np.float32))
    x_norm, y_norm = env.normalize_position_2d(float(pos[0]), float(pos[1]))

    known_ratio = float(visited_centroid.get('known_ratio', 0.0))
    free_ratio = float(visited_centroid.get('free_ratio', 0.0))

    # area_type: derived from free_ratio (0=unknown, 1=free, 2=mixed)
    area_type = float(visited_centroid.get('area_type', 0.0))
    if area_type == 0.0:
        # Infer from free_ratio
        if free_ratio > 0.8:
            area_type = 1.0
        elif free_ratio > 0.2:
            area_type = 0.5
        else:
            area_type = 0.0

    # last_visit_time: recency relative to the current env step
    last_visit_time = float(
        visited_centroid.get(
            'last_visit_step',
            visited_centroid.get('last_visit_time', -1.0),
        )
    )
    max_steps = max(getattr(env, '_max_steps', 128), 1)
    current_step = float(getattr(env, '_step_count', 0))
    if last_visit_time < 0.0:
        last_visit_time = 1.0
    else:
        steps_since = max(current_step - last_visit_time, 0.0)
        last_visit_time = float(np.clip(steps_since / max_steps, 0.0, 1.0))

    # visit_count: normalized
    visit_count = float(visited_centroid.get('visit_count', 0.0))
    visit_count = float(np.clip(visit_count / 10.0, 0.0, 1.0))  # normalize by assumed max 10

    # avg_comm_quality
    avg_comm_quality = float(
        visited_centroid.get(
            'avg_comm_quality',
            np.clip(
                float(visited_centroid.get('avg_comm_bandwidth_mbps', 100.0)) / 100.0,
                0.0,
                1.0,
            ),
        )
    )
    avg_packet_loss_rate = float(visited_centroid.get('avg_packet_loss_rate', 0.0))
    avg_packet_loss_rate = float(np.clip(avg_packet_loss_rate, 0.0, 1.0))
    avg_comm_latency_ms = float(visited_centroid.get('avg_comm_latency_ms', 5.0))
    avg_comm_latency_ms = float(np.clip(avg_comm_latency_ms / 500.0, 0.0, 1.0))

    neighbors = visited_centroid.get('neighbors', set())
    degree = float(visited_centroid.get('degree', len(neighbors) if neighbors is not None else 0))
    degree = float(np.clip(degree / 8.0, 0.0, 1.0))

    is_dead_end = float(visited_centroid.get('is_dead_end', 1.0 if len(neighbors) == 1 else 0.0))
    is_bottleneck = float(visited_centroid.get('is_bottleneck', 0.0))

    nearby_frontier_count = float(visited_centroid.get('nearby_frontier_count', 0.0))
    nearby_frontier_count = float(np.clip(nearby_frontier_count / 10.0, 0.0, 1.0))

    return np.array(
        [x_norm, y_norm, known_ratio, free_ratio, area_type,
         last_visit_time, visit_count, avg_comm_quality,
         avg_packet_loss_rate, avg_comm_latency_ms,
         degree, is_dead_end, is_bottleneck, nearby_frontier_count],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_list_get(source_list, idx: int):
    """Safely get item from list by index, returning None if out of range."""
    if source_list is None:
        return None
    if idx < 0 or idx >= len(source_list):
        return None
    return source_list[idx]
