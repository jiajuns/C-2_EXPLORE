from __future__ import annotations

import copy
import logging
import math
from collections import deque
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .g0_protocol import build_camera_lidar_gap_from_frames
from .lite_visual_env import (
    MultiLiteCoreEnv,
    MultiLiteVisualEnv,
    _coverage_rate_against_ground_truth,
)

import sys as _sys
import os as _os
_lite_pkg = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
if _lite_pkg not in _sys.path:
    _sys.path.insert(0, _lite_pkg)

from st_entrygraph_lite.memory import LongTermMemoryLite
from st_entrygraph_lite.battery import PowerStatus
from st_entrygraph_lite.communication import CommunicationQoS
from st_entrygraph_lite.computation import ComputationStatus

from resource_sim.core.engine import ResourceEngine
from resource_sim.core.types import QoSState
from resource_sim.lite.lite_resource_adapter import build_resource_input_for_robot

try:
    import torch
    from torch_geometric.data import HeteroData
except Exception:  # pragma: no cover - optional dependency
    torch = None
    HeteroData = None

try:  # pragma: no cover - optional dependency
    from rl_explore.config.dimension_config import DIM_CONFIG
except Exception:  # pragma: no cover - fallback when rl_explore is not importable
    @dataclass(frozen=True)
    class _FallbackDimConfig:
        RAW_LOCAL_OBS: int = 16
        RAW_ROBOT_NODE: int = 18
        RAW_FRONTIER: int = 6
        RAW_VISITED: int = 4
        RAW_HISTORY_STEP: int = 2
        RAW_HISTORY_TARGET: int = 6
        MAX_MAP_DISTANCE: float = 56.57
        MAX_ROBOTS: int = 10

    DIM_CONFIG = _FallbackDimConfig()


@dataclass(frozen=True)
class LitePoint:
    x: float
    y: float
    z: float = 0.0


@dataclass
class LiteFrontierCluster:
    id: int
    centroid: LitePoint
    size: int
    info_gain: float
    structure_coefficient: float = 0.5
    hazard_coefficient: float = 0.0
    objective_coefficient: float = 0.0
    associated_semantic_id: int = 0
    associated_semantic_name: str = ""
    associated_semantic_category: str = ""
    frontier_points: List[LitePoint] = field(default_factory=list)
    # Decision-time unknown-pocket area behind this frontier in square meters
    # (uncapped). Only populated when the visual env is constructed with
    # pocket_frontier_features=True; None keeps legacy behavior/consumers
    # unchanged.
    pocket_area_m2: Optional[float] = None


@dataclass
class LiteFrontierArray:
    clusters: List[LiteFrontierCluster] = field(default_factory=list)


class _PythonLogger:
    def __init__(self, name: str):
        self._logger = logging.getLogger(name)
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    def debug(self, msg: str) -> None:
        self._logger.debug(msg)

    def info(self, msg: str) -> None:
        self._logger.info(msg)

    def warning(self, msg: str) -> None:
        self._logger.warning(msg)

    def warn(self, msg: str) -> None:
        self._logger.warning(msg)

    def error(self, msg: str) -> None:
        self._logger.error(msg)


class ShortTermMemoryLite:
    def __init__(self, capacity: int = 8, spatial_threshold: float = 1.0):
        self.capacity = int(capacity)
        self.spatial_threshold = float(spatial_threshold)
        self.steps: Deque[np.ndarray] = deque(maxlen=self.capacity)
        self.targets: Deque[np.ndarray] = deque(maxlen=self.capacity)
        self.target_xy: Deque[np.ndarray] = deque(maxlen=self.capacity)
        self.target_changed: Deque[bool] = deque(maxlen=self.capacity)
        self.target_relative_xy: Deque[np.ndarray] = deque(maxlen=self.capacity)
        self.target_context: Deque[np.ndarray] = deque(maxlen=self.capacity)
        self.target_present: Deque[bool] = deque(maxlen=self.capacity)
        self.last_record_pos: Optional[np.ndarray] = None
        self.pending_target: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.steps.clear()
        self.targets.clear()
        self.target_xy.clear()
        self.target_changed.clear()
        self.target_relative_xy.clear()
        self.target_context.clear()
        self.target_present.clear()
        self.last_record_pos = None
        self.pending_target = None

    def update(self, current_pos: np.ndarray, target_feature: Optional[np.ndarray]) -> None:
        pos_xy = np.asarray(current_pos[:2], dtype=np.float32)
        target = None if target_feature is None else np.asarray(target_feature[:6], dtype=np.float32)

        if self.last_record_pos is None:
            self._add_record(pos_xy, target, target_changed=False)
            self.pending_target = target
            return

        moved = float(np.linalg.norm(pos_xy - self.last_record_pos)) > self.spatial_threshold
        target_changed = False
        record_target: Optional[np.ndarray] = self.pending_target

        if target is None:
            if self.pending_target is not None:
                target_changed = True
                record_target = None
        else:
            if self.pending_target is None:
                target_changed = True
                record_target = target
            else:
                target_changed = not np.allclose(target, self.pending_target, atol=1e-3)
                if target_changed:
                    record_target = target

        if moved or target_changed:
            self._add_record(pos_xy, record_target, target_changed=target_changed)

        self.pending_target = target

    def _add_record(self, pos_xy: np.ndarray, target_feature: Optional[np.ndarray], *, target_changed: bool) -> None:
        pos_xy = np.asarray(pos_xy[:2], dtype=np.float32)
        self.steps.append(pos_xy)
        self.target_present.append(target_feature is not None)
        if target_feature is None:
            target_feature = np.zeros(6, dtype=np.float32)
        else:
            target_feature = np.asarray(target_feature[:6], dtype=np.float32)
        self.targets.append(target_feature)

        target_xy = np.asarray(target_feature[:2], dtype=np.float32)
        self.target_xy.append(target_xy)
        self.target_changed.append(bool(target_changed))
        self.target_relative_xy.append(target_xy - pos_xy)
        self.target_context.append(np.asarray(target_feature[:6], dtype=np.float32))
        self.last_record_pos = pos_xy

    def get_memory(self, use_richer_history: bool = False) -> Tuple[List[np.ndarray], ...]:
        if not use_richer_history:
            return list(self.steps), list(self.targets)
        return (
            list(self.steps),
            list(self.targets),
            list(self.target_xy),
            list(self.target_changed),
            list(self.target_relative_xy),
            list(self.target_context),
            list(self.target_present),
        )

    def snapshot_state(self) -> Dict[str, Any]:
        return {
            "capacity": int(self.capacity),
            "spatial_threshold": float(self.spatial_threshold),
            "steps": [np.asarray(v, dtype=np.float32).copy() for v in self.steps],
            "targets": [np.asarray(v, dtype=np.float32).copy() for v in self.targets],
            "target_xy": [np.asarray(v, dtype=np.float32).copy() for v in self.target_xy],
            "target_changed": [bool(v) for v in self.target_changed],
            "target_relative_xy": [np.asarray(v, dtype=np.float32).copy() for v in self.target_relative_xy],
            "target_context": [np.asarray(v, dtype=np.float32).copy() for v in self.target_context],
            "target_present": [bool(v) for v in self.target_present],
            "last_record_pos": None if self.last_record_pos is None else np.asarray(self.last_record_pos, dtype=np.float32).copy(),
            "pending_target": None if self.pending_target is None else np.asarray(self.pending_target, dtype=np.float32).copy(),
        }

    def restore_state(self, snapshot: Dict[str, Any]) -> None:
        self.capacity = int(snapshot.get("capacity", self.capacity))
        self.spatial_threshold = float(snapshot.get("spatial_threshold", self.spatial_threshold))
        self.steps = deque((np.asarray(v, dtype=np.float32).copy() for v in snapshot.get("steps", [])), maxlen=self.capacity)
        self.targets = deque((np.asarray(v, dtype=np.float32).copy() for v in snapshot.get("targets", [])), maxlen=self.capacity)
        self.target_xy = deque((np.asarray(v, dtype=np.float32).copy() for v in snapshot.get("target_xy", [])), maxlen=self.capacity)
        self.target_changed = deque((bool(v) for v in snapshot.get("target_changed", [])), maxlen=self.capacity)
        self.target_relative_xy = deque((np.asarray(v, dtype=np.float32).copy() for v in snapshot.get("target_relative_xy", [])), maxlen=self.capacity)
        self.target_context = deque((np.asarray(v, dtype=np.float32).copy() for v in snapshot.get("target_context", [])), maxlen=self.capacity)
        self.target_present = deque((bool(v) for v in snapshot.get("target_present", [])), maxlen=self.capacity)
        last_record_pos = snapshot.get("last_record_pos")
        pending_target = snapshot.get("pending_target")
        self.last_record_pos = None if last_record_pos is None else np.asarray(last_record_pos, dtype=np.float32).copy()
        self.pending_target = None if pending_target is None else np.asarray(pending_target, dtype=np.float32).copy()




class LiteGraphObservationBuilder:
    def __init__(self, env: "LiteRLExploreEnv"):
        self.env = env
        self.max_map_distance = float(max(getattr(DIM_CONFIG, "MAX_MAP_DISTANCE", 56.57), 1e-6))
        self.max_time_seconds = float(max(env._max_steps, 1))
        self.frontier_distance_threshold = 8.0
        self.history_match_threshold = 1.5

    def _get_delayed_frontier_union(self, env: "LiteRLExploreEnv") -> List[LiteFrontierCluster]:
        """Union of per-robot delayed frontiers (what each robot can actually see)."""
        # Fine-tuning wrappers may provide the exact policy/action-column order.
        # Runtime actions index ``selected_frontiers``; silently building actor
        # logits in a different delayed-union order executes the wrong target.
        # The override is opt-in, so the legacy adapter remains unchanged.
        policy_frontiers = getattr(env, "get_policy_frontiers", None)
        if callable(policy_frontiers):
            return list(policy_frontiers())
        seen_ids: set[int] = set()
        union: List[LiteFrontierCluster] = []
        for robot_name in env.robot_names:
            for cluster in env._delayed_frontiers.get(robot_name, []):
                cid = int(cluster.id)
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    union.append(cluster)
        return union

    def build_graph_observation(self, status_sub_node: "LiteRLExploreEnv"):
        if HeteroData is None or torch is None:  # pragma: no cover - depends on optional deps
            raise RuntimeError("torch and torch_geometric are required to build rl_explore graph observations")

        data = HeteroData()
        # Use delayed frontiers: union of what each robot can see (filtered by latency/disconnect)
        frontier_clusters = self._get_delayed_frontier_union(status_sub_node)
        robot_names = list(status_sub_node.robot_names)

        robot_x = np.vstack([self._robot_node_feature(status_sub_node, name) for name in robot_names]).astype(np.float32)
        frontier_x = np.vstack(
            [self._frontier_node_feature(status_sub_node, cluster) for cluster in frontier_clusters]
        ).astype(np.float32) if frontier_clusters else np.zeros((0, 6), dtype=np.float32)

        history_step_x, history_step_raw, history_step_map = self._history_step_features(status_sub_node)
        history_target_x, history_target_raw, history_target_map, history_target_present = self._history_target_features(
            status_sub_node,
            include_target_present=True,
        )
        visited_x, visited_raw, region_id_to_idx = self._visited_features(status_sub_node)

        data["robot"].x = torch.tensor(robot_x, dtype=torch.float32)
        data["frontier"].x = torch.tensor(frontier_x, dtype=torch.float32)
        data["history_step"].x = torch.tensor(history_step_x, dtype=torch.float32)
        data["history_target"].x = torch.tensor(history_target_x, dtype=torch.float32)
        data["history_target"].target_present = torch.tensor(history_target_present, dtype=torch.bool)
        data["visited"].x = torch.tensor(visited_x, dtype=torch.float32)

        rf_index, rf_attr = self._robot_frontier_edges(status_sub_node, frontier_clusters)
        data["robot", "to", "frontier"].edge_index = torch.tensor(rf_index, dtype=torch.long)
        data["robot", "to", "frontier"].edge_attr = torch.tensor(rf_attr, dtype=torch.float32)
        fr_index = np.vstack((rf_index[1], rf_index[0])) if rf_index.shape[1] > 0 else np.empty((2, 0), dtype=np.int64)
        data["frontier", "from", "robot"].edge_index = torch.tensor(fr_index, dtype=torch.long)
        data["frontier", "from", "robot"].edge_attr = torch.tensor(rf_attr, dtype=torch.float32)

        ff_index, ff_attr = self._frontier_frontier_edges(frontier_clusters)
        data["frontier", "near", "frontier"].edge_index = torch.tensor(ff_index, dtype=torch.long)
        data["frontier", "near", "frontier"].edge_attr = torch.tensor(ff_attr, dtype=torch.float32)

        rhs_index, rhs_attr = self._robot_history_step_edges(status_sub_node, history_step_raw, history_step_map)
        data["robot", "to", "history_step"].edge_index = torch.tensor(rhs_index, dtype=torch.long)
        data["robot", "to", "history_step"].edge_attr = torch.tensor(rhs_attr, dtype=torch.float32)
        hsr_index = np.vstack((rhs_index[1], rhs_index[0])) if rhs_index.shape[1] > 0 else np.empty((2, 0), dtype=np.int64)
        data["history_step", "from", "robot"].edge_index = torch.tensor(hsr_index, dtype=torch.long)
        data["history_step", "from", "robot"].edge_attr = torch.tensor(rhs_attr, dtype=torch.float32)

        hshs_index, hshs_attr = self._history_step_chain_edges(history_step_raw, history_step_map)
        data["history_step", "next", "history_step"].edge_index = torch.tensor(hshs_index, dtype=torch.long)
        data["history_step", "next", "history_step"].edge_attr = torch.tensor(hshs_attr, dtype=torch.float32)

        hsht_index, hsht_attr = self._history_step_target_edges(
            history_step_raw, history_target_raw, history_step_map, history_target_map
        )
        data["history_step", "intent", "history_target"].edge_index = torch.tensor(hsht_index, dtype=torch.long)
        data["history_step", "intent", "history_target"].edge_attr = torch.tensor(hsht_attr, dtype=torch.float32)

        htf_index, htf_attr = self._history_target_frontier_edges(
            history_target_raw, frontier_clusters, target_present=history_target_present
        )
        data["history_target", "match", "frontier"].edge_index = torch.tensor(htf_index, dtype=torch.long)
        data["history_target", "match", "frontier"].edge_attr = torch.tensor(htf_attr, dtype=torch.float32)

        htht_index, htht_attr = self._history_target_chain_edges(history_target_raw, history_target_map)
        data["history_target", "next", "history_target"].edge_index = torch.tensor(htht_index, dtype=torch.long)
        data["history_target", "next", "history_target"].edge_attr = torch.tensor(htht_attr, dtype=torch.float32)

        rv_index, rv_attr = self._robot_visited_edges(status_sub_node, visited_raw)
        data["robot", "near", "visited"].edge_index = torch.tensor(rv_index, dtype=torch.long)
        data["robot", "near", "visited"].edge_attr = torch.tensor(rv_attr, dtype=torch.float32)
        vr_index = np.vstack((rv_index[1], rv_index[0])) if rv_index.shape[1] > 0 else np.empty((2, 0), dtype=np.int64)
        data["visited", "from", "robot"].edge_index = torch.tensor(vr_index, dtype=torch.long)
        data["visited", "from", "robot"].edge_attr = torch.tensor(rv_attr, dtype=torch.float32)

        fv_index, fv_attr = self._frontier_visited_edges(frontier_clusters, visited_raw)
        data["frontier", "near", "visited"].edge_index = torch.tensor(fv_index, dtype=torch.long)
        data["frontier", "near", "visited"].edge_attr = torch.tensor(fv_attr, dtype=torch.float32)
        vf_index = np.vstack((fv_index[1], fv_index[0])) if fv_index.shape[1] > 0 else np.empty((2, 0), dtype=np.int64)
        data["visited", "from", "frontier"].edge_index = torch.tensor(vf_index, dtype=torch.long)
        data["visited", "from", "frontier"].edge_attr = torch.tensor(fv_attr, dtype=torch.float32)

        vv_index, vv_attr = self._visited_visited_edges(status_sub_node, region_id_to_idx)
        data["visited", "connect", "visited"].edge_index = torch.tensor(vv_index, dtype=torch.long)
        data["visited", "connect", "visited"].edge_attr = torch.tensor(vv_attr, dtype=torch.float32)

        data.global_attr = torch.tensor(self._global_features(status_sub_node), dtype=torch.float32)
        data.num_robot_nodes = len(robot_names)
        data.num_frontier_nodes = len(frontier_clusters)
        return data

    def _global_features(self, env: "LiteRLExploreEnv") -> np.ndarray:
        num_frontiers = float(len(env.frontier_clusters.clusters))
        time_norm = np.clip(env.time_seconds / max(self.max_time_seconds, 1.0), 0.0, 1.0)
        path_norm = np.clip(env.path_length_meters / max(self.max_map_distance * env._max_steps, 1.0), 0.0, 1.0)
        num_frontiers_norm = np.clip(num_frontiers / 100.0, 0.0, 1.0)
        has_frontier = 1.0 if num_frontiers > 0 else 0.0
        return np.array(
            [float(env.coverage_rate), time_norm, path_norm, num_frontiers_norm, has_frontier, 1.0 - has_frontier],
            dtype=np.float32,
        )

    def _robot_node_feature(self, env: "LiteRLExploreEnv", robot_name: str) -> np.ndarray:
        local_obs = env.get_local_observation(robot_name)
        robot_idx = env.robot_names.index(robot_name) if robot_name in env.robot_names else 0
        if getattr(env, "live_resource_belief", False):
            server_state = env._server_resource_state.get(robot_name, {})
            battery = float(server_state.get("battery_soc", 100.0)) / 100.0
            compute = 1.0 - float(server_state.get("cpu_usage", 0.0)) / 500.0
            comm_quality = float(server_state.get("comm_quality", 1.0))
        else:
            battery = float(getattr(env.power_status[robot_idx], "soc_percent", 100.0)) / 100.0
            compute = 1.0 - float(getattr(env.computation_status[robot_idx], "cpu_usage_percent", 0.0)) / 500.0
            comm_quality = float(getattr(env.communication_qos[robot_idx], "bandwidth_mbps", 100.0)) / 100.0
        resources = np.array(
            [np.clip(battery, 0.0, 1.0), np.clip(compute, 0.0, 1.0), np.clip(comm_quality, 0.0, 1.0), 1.0],
            dtype=np.float32,
        )
        return np.concatenate([local_obs[:14], resources], axis=0).astype(np.float32)

    def _frontier_node_feature(self, env: "LiteRLExploreEnv", cluster: LiteFrontierCluster) -> np.ndarray:
        x_norm, y_norm = env.normalize_position_2d(cluster.centroid.x, cluster.centroid.y)
        return np.array(
            [
                x_norm,
                y_norm,
                float(cluster.info_gain),
                float(cluster.structure_coefficient),
                float(cluster.hazard_coefficient),
                float(cluster.objective_coefficient),
            ],
            dtype=np.float32,
        )

    def _history_step_features(
        self, env: "LiteRLExploreEnv"
    ) -> Tuple[np.ndarray, List[np.ndarray], List[List[int]]]:
        features: List[np.ndarray] = []
        raw_positions: List[np.ndarray] = []
        history_map: List[List[int]] = [[] for _ in env.robot_names]
        for robot_idx, robot_name in enumerate(env.robot_names):
            steps, _ = env.short_term_memories[robot_name].get_memory()
            for step in steps:
                step_xy = np.asarray(step[:2], dtype=np.float32)
                raw_positions.append(step_xy)
                x_norm, y_norm = env.normalize_position_2d(float(step_xy[0]), float(step_xy[1]))
                features.append(np.array([x_norm, y_norm], dtype=np.float32))
                history_map[robot_idx].append(len(features) - 1)
        if not features:
            return np.zeros((0, 2), dtype=np.float32), [], history_map
        return np.vstack(features).astype(np.float32), raw_positions, history_map

    def _history_target_features(
        self, env: "LiteRLExploreEnv", *, include_target_present: bool = False
    ) -> Tuple[np.ndarray, List[np.ndarray], List[List[Tuple[int, int]]], List[bool]] | Tuple[np.ndarray, List[np.ndarray], List[List[Tuple[int, int]]]]:
        features: List[np.ndarray] = []
        raw_targets: List[np.ndarray] = []
        target_map: List[List[Tuple[int, int]]] = [[] for _ in env.robot_names]
        target_present_flags: List[bool] = []
        for robot_idx, robot_name in enumerate(env.robot_names):
            rich_memory = env.short_term_memories[robot_name].get_memory(use_richer_history=True)
            if isinstance(rich_memory, tuple) and len(rich_memory) >= 7:
                _, targets, _, _, _, _, target_present = rich_memory[:7]
            else:
                _, targets = env.short_term_memories[robot_name].get_memory()
                target_present = [True for _ in targets]
            for step_local_idx, (target, present) in enumerate(zip(targets, target_present)):
                arr = np.asarray(target[:6], dtype=np.float32)
                if not bool(present):
                    arr = np.zeros(6, dtype=np.float32)
                raw_targets.append(arr.copy())
                target_present_flags.append(bool(present))
                if bool(present):
                    x_norm, y_norm = env.normalize_position_2d(float(arr[0]), float(arr[1]))
                    features.append(
                        np.array(
                            [x_norm, y_norm, float(arr[2]), float(arr[3]), float(arr[4]), float(arr[5])],
                            dtype=np.float32,
                        )
                    )
                else:
                    features.append(np.zeros(6, dtype=np.float32))
                target_map[robot_idx].append((step_local_idx, len(features) - 1))
        if not features:
            result = (np.zeros((0, 6), dtype=np.float32), [], target_map)
            return (*result, []) if include_target_present else result
        result = (np.vstack(features).astype(np.float32), raw_targets, target_map)
        return (*result, target_present_flags) if include_target_present else result

    def _visited_features(
        self, env: "LiteRLExploreEnv"
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[int, int]]:
        nodes = env.long_term_memory.get_memory()
        region_id_to_idx: Dict[int, int] = {}
        features: List[np.ndarray] = []
        for idx, node in enumerate(nodes):
            region_id = int(node["region_id"])
            region_id_to_idx[region_id] = idx
            x_norm, y_norm = env.normalize_position_2d(float(node["pos"][0]), float(node["pos"][1]))
            features.append(
                np.array(
                    [x_norm, y_norm, float(node["known_ratio"]), float(node["free_ratio"])],
                    dtype=np.float32,
                )
            )
        if not features:
            return np.zeros((0, 4), dtype=np.float32), nodes, region_id_to_idx
        return np.vstack(features).astype(np.float32), nodes, region_id_to_idx

    def _robot_frontier_edges(
        self, env: "LiteRLExploreEnv", frontier_clusters: Sequence[LiteFrontierCluster]
    ) -> Tuple[np.ndarray, np.ndarray]:
        edge_index: List[List[int]] = []
        edge_attr: List[List[float]] = []
        # Build lookup: robot_name -> set of frontier ids visible to that robot
        visible_ids_per_robot: Dict[str, set[int]] = {
            name: {int(c.id) for c in env._delayed_frontiers.get(name, [])}
            for name in env.robot_names
        }
        for frontier_idx, cluster in enumerate(frontier_clusters):
            x_norm, y_norm = env.normalize_position_2d(cluster.centroid.x, cluster.centroid.y)
            cid = int(cluster.id)
            for robot_idx, robot_name in enumerate(env.robot_names):
                # Only connect if this frontier is visible to this robot
                if cid not in visible_ids_per_robot.get(robot_name, set()):
                    continue
                robot_pos = env.get_central_robot_pose(robot_name) if hasattr(env, "get_central_robot_pose") else env.robot_positions_dict.get(robot_name, np.zeros(3, dtype=np.float32))
                dist = float(np.linalg.norm(robot_pos[:2] - np.array([cluster.centroid.x, cluster.centroid.y])))
                dist_norm = np.clip(dist / self.max_map_distance, 0.0, 1.0)
                edge_index.append([robot_idx, frontier_idx])
                edge_attr.append(
                    [
                        x_norm,
                        y_norm,
                        dist_norm,
                        float(cluster.info_gain),
                        float(cluster.structure_coefficient),
                        float(cluster.hazard_coefficient),
                        float(cluster.objective_coefficient),
                    ]
                )
        return self._as_edge_arrays(edge_index, edge_attr, 7)

    def _frontier_frontier_edges(self, frontier_clusters: Sequence[LiteFrontierCluster]) -> Tuple[np.ndarray, np.ndarray]:
        edge_index: List[List[int]] = []
        edge_attr: List[List[float]] = []
        if len(frontier_clusters) < 2:
            return self._empty_edge_arrays(3)
        positions = np.array([[c.centroid.x, c.centroid.y] for c in frontier_clusters], dtype=np.float32)
        gains = np.array([c.info_gain for c in frontier_clusters], dtype=np.float32)
        center = positions.mean(axis=0)
        direction = positions - center
        norms = np.linalg.norm(direction, axis=1, keepdims=True)
        norms = np.where(norms > 1e-6, norms, 1.0)
        direction = direction / norms
        threshold_sq = self.frontier_distance_threshold * self.frontier_distance_threshold
        for i in range(len(frontier_clusters)):
            for j in range(i + 1, len(frontier_clusters)):
                diff = positions[i] - positions[j]
                dist_sq = float(diff[0] * diff[0] + diff[1] * diff[1])
                if dist_sq > threshold_sq:
                    continue
                dist_norm = np.clip(math.sqrt(dist_sq) / self.max_map_distance, 0.0, 1.0)
                gain_diff = float(gains[i] - gains[j])
                direction_similarity = float(np.dot(direction[i], direction[j]))
                edge_index.append([i, j])
                edge_attr.append([dist_norm, gain_diff, direction_similarity])
                edge_index.append([j, i])
                edge_attr.append([dist_norm, -gain_diff, direction_similarity])
        return self._as_edge_arrays(edge_index, edge_attr, 3)

    def _robot_history_step_edges(
        self,
        env: "LiteRLExploreEnv",
        history_step_raw: List[np.ndarray],
        history_step_map: List[List[int]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        edge_index: List[List[int]] = []
        edge_attr: List[List[float]] = []
        for robot_idx, step_indices in enumerate(history_step_map):
            if not step_indices:
                continue
            latest_step_idx = step_indices[-1]
            if hasattr(env, "get_central_robot_pose"):
                robot_pos = env.get_central_robot_pose(env.robot_names[robot_idx])[:2]
            elif getattr(env, "strict_map_delivery", False) or getattr(env, "live_resource_belief", False):
                raise RuntimeError("strict delivery enabled but env lacks get_central_robot_pose")
            else:
                robot_pos = env.robot_positions_dict[env.robot_names[robot_idx]][:2]
            hist_pos = history_step_raw[latest_step_idx]
            dist_norm = np.clip(float(np.linalg.norm(robot_pos - hist_pos)) / self.max_map_distance, 0.0, 1.0)
            edge_index.append([robot_idx, latest_step_idx])
            edge_attr.append([dist_norm])
        return self._as_edge_arrays(edge_index, edge_attr, 1)

    def _history_step_chain_edges(
        self,
        history_step_raw: List[np.ndarray],
        history_step_map: List[List[int]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        edge_index: List[List[int]] = []
        edge_attr: List[List[float]] = []
        for step_indices in history_step_map:
            for k in range(len(step_indices) - 1):
                curr_idx = step_indices[k + 1]
                prev_idx = step_indices[k]
                dist_norm = np.clip(
                    float(np.linalg.norm(history_step_raw[curr_idx] - history_step_raw[prev_idx])) / self.max_map_distance,
                    0.0,
                    1.0,
                )
                edge_index.append([curr_idx, prev_idx])
                edge_attr.append([dist_norm])
        return self._as_edge_arrays(edge_index, edge_attr, 1)

    def _history_step_target_edges(
        self,
        history_step_raw: List[np.ndarray],
        history_target_raw: List[np.ndarray],
        history_step_map: List[List[int]],
        history_target_map: List[List[Tuple[int, int]]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        edge_index: List[List[int]] = []
        edge_attr: List[List[float]] = []
        for robot_idx, target_entries in enumerate(history_target_map):
            step_indices = history_step_map[robot_idx]
            for local_step_idx, global_target_idx in target_entries:
                if local_step_idx >= len(step_indices):
                    continue
                global_step_idx = step_indices[local_step_idx]
                step_pos = history_step_raw[global_step_idx]
                target_pos = history_target_raw[global_target_idx][:2]
                dist_norm = np.clip(float(np.linalg.norm(step_pos - target_pos)) / self.max_map_distance, 0.0, 1.0)
                edge_index.append([global_step_idx, global_target_idx])
                edge_attr.append([dist_norm])
        return self._as_edge_arrays(edge_index, edge_attr, 1)

    def _history_target_frontier_edges(
        self,
        history_target_raw: List[np.ndarray],
        frontier_clusters: Sequence[LiteFrontierCluster],
        target_present: Optional[Sequence[bool]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        edge_index: List[List[int]] = []
        edge_attr: List[List[float]] = []
        if not history_target_raw or not frontier_clusters:
            return self._empty_edge_arrays(2)
        frontier_positions = np.array([[c.centroid.x, c.centroid.y] for c in frontier_clusters], dtype=np.float32)
        frontier_gains = np.array([c.info_gain for c in frontier_clusters], dtype=np.float32)
        threshold_sq = self.history_match_threshold * self.history_match_threshold
        present_flags = list(target_present) if target_present is not None else [True for _ in history_target_raw]
        for target_idx, target in enumerate(history_target_raw):
            if target_idx < len(present_flags) and not bool(present_flags[target_idx]):
                continue
            target_pos = target[:2]
            diffs = frontier_positions - target_pos
            dists_sq = np.sum(diffs * diffs, axis=1)
            matches = np.where(dists_sq <= threshold_sq)[0]
            if matches.size == 0:
                matches = np.array([int(np.argmin(dists_sq))], dtype=np.int64)
            for frontier_idx in matches.tolist():
                dist_norm = np.clip(float(math.sqrt(float(dists_sq[frontier_idx]))) / self.max_map_distance, 0.0, 1.0)
                gain_diff = float(target[2] - frontier_gains[frontier_idx])
                edge_index.append([target_idx, frontier_idx])
                edge_attr.append([dist_norm, gain_diff])
        return self._as_edge_arrays(edge_index, edge_attr, 2)

    def _history_target_chain_edges(
        self,
        history_target_raw: List[np.ndarray],
        history_target_map: List[List[Tuple[int, int]]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        edge_index: List[List[int]] = []
        edge_attr: List[List[float]] = []
        for target_entries in history_target_map:
            for k in range(len(target_entries) - 1):
                _, curr_idx = target_entries[k + 1]
                _, prev_idx = target_entries[k]
                curr_pos = history_target_raw[curr_idx][:2]
                prev_pos = history_target_raw[prev_idx][:2]
                dist_norm = np.clip(float(np.linalg.norm(curr_pos - prev_pos)) / self.max_map_distance, 0.0, 1.0)
                edge_index.append([curr_idx, prev_idx])
                edge_attr.append([dist_norm])
        return self._as_edge_arrays(edge_index, edge_attr, 1)

    def _robot_visited_edges(
        self,
        env: "LiteRLExploreEnv",
        visited_nodes: List[Dict[str, Any]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        edge_index: List[List[int]] = []
        edge_attr: List[List[float]] = []
        if not visited_nodes:
            return self._empty_edge_arrays(1)
        visited_positions = np.array([node["pos"][:2] for node in visited_nodes], dtype=np.float32)
        for robot_idx, robot_name in enumerate(env.robot_names):
            if hasattr(env, "get_central_robot_pose"):
                robot_pos = env.get_central_robot_pose(robot_name)[:2]
            elif getattr(env, "strict_map_delivery", False) or getattr(env, "live_resource_belief", False):
                raise RuntimeError("strict delivery enabled but env lacks get_central_robot_pose")
            else:
                robot_pos = env.robot_positions_dict[robot_name][:2]
            nearest_idx = int(np.argmin(np.linalg.norm(visited_positions - robot_pos, axis=1)))
            dist_norm = np.clip(
                float(np.linalg.norm(robot_pos - visited_positions[nearest_idx])) / self.max_map_distance,
                0.0,
                1.0,
            )
            edge_index.append([robot_idx, nearest_idx])
            edge_attr.append([dist_norm])
        return self._as_edge_arrays(edge_index, edge_attr, 1)

    def _frontier_visited_edges(
        self,
        frontier_clusters: Sequence[LiteFrontierCluster],
        visited_nodes: List[Dict[str, Any]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        edge_index: List[List[int]] = []
        edge_attr: List[List[float]] = []
        if not frontier_clusters or not visited_nodes:
            return self._empty_edge_arrays(1)
        visited_positions = np.array([node["pos"][:2] for node in visited_nodes], dtype=np.float32)
        for frontier_idx, cluster in enumerate(frontier_clusters):
            frontier_pos = np.array([cluster.centroid.x, cluster.centroid.y], dtype=np.float32)
            nearest_idx = int(np.argmin(np.linalg.norm(visited_positions - frontier_pos, axis=1)))
            dist_norm = np.clip(
                float(np.linalg.norm(frontier_pos - visited_positions[nearest_idx])) / self.max_map_distance,
                0.0,
                1.0,
            )
            edge_index.append([frontier_idx, nearest_idx])
            edge_attr.append([dist_norm])
        return self._as_edge_arrays(edge_index, edge_attr, 1)

    def _visited_visited_edges(
        self,
        env: "LiteRLExploreEnv",
        region_id_to_idx: Dict[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        edge_index: List[List[int]] = []
        edge_attr: List[List[float]] = []
        for node in env.long_term_memory.get_memory():
            src_region_id = int(node["region_id"])
            src_idx = region_id_to_idx.get(src_region_id)
            if src_idx is None:
                continue
            src_pos = np.asarray(node["pos"][:2], dtype=np.float32)
            for neighbor_id in node.get("neighbors", set()):
                dst_idx = region_id_to_idx.get(int(neighbor_id))
                if dst_idx is None or dst_idx == src_idx:
                    continue
                dst_pos = np.asarray(env.long_term_memory.regions[int(neighbor_id)]["world_pos"], dtype=np.float32)
                dist_norm = np.clip(float(np.linalg.norm(src_pos - dst_pos)) / self.max_map_distance, 0.0, 1.0)
                edge_index.append([src_idx, dst_idx])
                edge_attr.append([dist_norm])
        return self._as_edge_arrays(edge_index, edge_attr, 1)

    @staticmethod
    def _empty_edge_arrays(attr_dim: int) -> Tuple[np.ndarray, np.ndarray]:
        return np.empty((2, 0), dtype=np.int64), np.zeros((0, attr_dim), dtype=np.float32)

    @staticmethod
    def _as_edge_arrays(
        edge_index: List[List[int]],
        edge_attr: List[List[float]],
        attr_dim: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not edge_index:
            return LiteGraphObservationBuilder._empty_edge_arrays(attr_dim)
        return np.asarray(edge_index, dtype=np.int64).T, np.asarray(edge_attr, dtype=np.float32)


def _goal_positions_equal(
    prev_goal: Optional[np.ndarray],
    target: Optional[Tuple[float, ...]],
    *,
    tolerance_m: float,
) -> bool:
    if prev_goal is None or target is None:
        return False
    px, py = float(prev_goal[0]), float(prev_goal[1])
    tx, ty = float(target[0]), float(target[1])
    return math.hypot(px - tx, py - ty) <= float(max(tolerance_m, 0.0))


def _compute_effective_step_budget_m(
    base_step_budget_m: Optional[float],
    *,
    target_changed: bool,
    replan_cost_m: Optional[float],
) -> Optional[float]:
    if base_step_budget_m is None:
        return None
    base = float(base_step_budget_m)
    if not target_changed or replan_cost_m is None:
        return base
    return float(max(0.0, min(base, base - float(replan_cost_m))))


def _comm_quality_from_agent_metrics(
    agent: Mapping[str, Any],
    *,
    base_latency_ms: float = 8.0,
    max_latency_ms: float = 400.0,
    max_packet_loss_rate: float = 0.45,
) -> float:
    """Communication quality using the collector label severity convention."""
    latency = float(agent.get("comm_latency_mean", 0.0) or 0.0)
    if not np.isfinite(latency):
        return 0.0
    latency_norm = (latency - float(base_latency_ms)) / max(
        float(max_latency_ms) - float(base_latency_ms), 1.0e-6
    )
    packet_loss = agent.get("comm_packet_loss_rate", None)
    if packet_loss is None:
        packet_loss = float(agent.get("comm_packet_loss", 0.0) or 0.0) / 100.0
    packet_loss = float(np.clip(float(packet_loss), 0.0, 1.0))
    loss_norm = packet_loss / max(float(max_packet_loss_rate), 1.0e-6)
    blackout = float(np.clip(float(agent.get("comm_blackout_ratio", 0.0) or 0.0), 0.0, 1.0))
    risk = float(np.clip(max(latency_norm, loss_norm, blackout), 0.0, 1.0))
    return float(np.clip(1.0 - risk, 0.0, 1.0))


class LiteRLExploreEnv:
    def __init__(
        self,
        visual_env: MultiLiteVisualEnv,
        max_steps: int = 128,
        max_frontiers: int = 50,
        per_robot_frontiers: int = 20,
        history_capacity: int = 8,
        history_spatial_threshold: float = 1.0,
        coverage_stop_threshold: float = 0.98,
        simulate_comm_delivery: bool = False,
        comm_max_range_m: Optional[float] = None,
        comm_fixed_latency_ms: Optional[float] = None,
        comm_fixed_packet_loss_percent: Optional[float] = None,
        live_resource_belief: bool = False,
        strict_map_delivery: bool = False,
        team_belief_planning: bool = False,
        target_switch_replan_distance_m: Optional[float] = None,
        target_match_tolerance_m: float = 1.5,
        frontier_failure_cooldown_updates: int = 0,
        frontier_failure_cooldown_radius_m: float = 1.0,
        battery_init_soc_range: Optional[Tuple[float, float]] = None,
        rng_seed: Optional[int] = None,
    ):
        self.visual_env = visual_env
        self.agent_num = int(visual_env.num_agents)
        self.robot_count = int(visual_env.num_agents)
        self.robot_names = list(visual_env.robot_ids)
        self._max_steps = int(max_steps)
        self.max_frontiers = int(max_frontiers)
        self.per_robot_frontiers = int(per_robot_frontiers)
        self.coverage_stop_threshold = float(coverage_stop_threshold)
        self.simulate_comm_delivery = bool(simulate_comm_delivery)
        self.comm_max_range_m = None if comm_max_range_m is None else float(comm_max_range_m)
        self.comm_fixed_latency_ms = (
            None
            if comm_fixed_latency_ms is None
            else float(comm_fixed_latency_ms)
        )
        self.comm_fixed_packet_loss_percent = (
            None
            if comm_fixed_packet_loss_percent is None
            else float(comm_fixed_packet_loss_percent)
        )
        if self.comm_fixed_latency_ms is not None and (
            not math.isfinite(self.comm_fixed_latency_ms)
            or self.comm_fixed_latency_ms < 0.0
        ):
            raise ValueError("comm_fixed_latency_ms must be finite and nonnegative")
        if self.comm_fixed_packet_loss_percent is not None and (
            not math.isfinite(self.comm_fixed_packet_loss_percent)
            or not 0.0 <= self.comm_fixed_packet_loss_percent <= 100.0
        ):
            raise ValueError(
                "comm_fixed_packet_loss_percent must be finite and within [0, 100]"
            )
        self._fixed_comm_impairment_enabled = bool(
            self.comm_fixed_latency_ms is not None
            or self.comm_fixed_packet_loss_percent is not None
        )
        self.live_resource_belief = bool(live_resource_belief)
        # strict_map_delivery=True routes map content through the latency queue
        # for real: _server_maps updates on DELIVERY instead of on enqueue.
        # Default False keeps the legacy (latency-bypassing) behavior bit-exact.
        self.strict_map_delivery = bool(strict_map_delivery)
        # Centralized multi-robot planning may use the team map that has
        # actually arrived at the server. Execution still applies each
        # robot's physical navigation/collision constraint.
        self.team_belief_planning = bool(team_belief_planning)
        self.target_switch_replan_distance_m = (
            None if target_switch_replan_distance_m is None else float(target_switch_replan_distance_m)
        )
        self.target_match_tolerance_m = float(max(target_match_tolerance_m, 0.0))
        self.frontier_failure_cooldown_updates = max(
            int(frontier_failure_cooldown_updates), 0
        )
        self.frontier_failure_cooldown_radius_m = max(
            float(frontier_failure_cooldown_radius_m), 0.0
        )
        self._frontier_failure_cooldowns: List[Dict[str, Any]] = []
        self._frontier_failure_cooldown_events = 0
        # Optional per-episode starting-SoC randomization (percent). Default None
        # keeps the historical constant-100% start; a (lo, hi) range makes the
        # battery channel carry real cross-episode variance.
        if battery_init_soc_range is None:
            self.battery_init_soc_range: Optional[Tuple[float, float]] = None
        else:
            lo, hi = float(battery_init_soc_range[0]), float(battery_init_soc_range[1])
            if not (0.0 <= lo <= hi <= 100.0):
                raise ValueError(
                    f"battery_init_soc_range must satisfy 0<=lo<=hi<=100, got {battery_init_soc_range}"
                )
            self.battery_init_soc_range = (lo, hi)
        self.logger = _PythonLogger("LiteRLExploreEnv")

        (x_bounds, y_bounds) = visual_env.map_bounds_xy
        self.x_min = float(x_bounds[0])
        self.x_max = float(x_bounds[1])
        self.y_min = float(y_bounds[0])
        self.y_max = float(y_bounds[1])
        self.max_map_distance = float(max(math.hypot(self.x_max - self.x_min, self.y_max - self.y_min), 1e-6))
        self.max_visited_distance = float(max(self.max_map_distance, 1.0))

        self.robot_positions_dict: Dict[str, np.ndarray] = {name: np.zeros(3, dtype=np.float32) for name in self.robot_names}
        self.prev_robot_positions_dict: Dict[str, np.ndarray] = {name: np.zeros(3, dtype=np.float32) for name in self.robot_names}
        self._resource_engines: Dict[str, ResourceEngine] = {
            name: ResourceEngine.default() for name in self.robot_names
        }
        # Apply sim_config.yaml to resource engines if available
        sim_config_path = self._find_sim_config(visual_env)
        if sim_config_path is not None:
            try:
                import yaml
                with open(sim_config_path, "r", encoding="utf-8") as f:
                    sim_config = yaml.safe_load(f) or {}
                battery_cfg = sim_config.get("battery", {})
                for engine in self._resource_engines.values():
                    if "battery_capacity_wh" in battery_cfg:
                        engine.battery_model.capacity_wh = float(battery_cfg["battery_capacity_wh"])
                    if "base_consumption_rate" in battery_cfg:
                        engine.battery_model.idle_w = float(battery_cfg["base_consumption_rate"])
                    if "motion_consumption_rate" in battery_cfg:
                        engine.battery_model.a0 = float(battery_cfg["motion_consumption_rate"]) * 0.1
                    if "low_battery_threshold" in battery_cfg:
                        engine.battery_model.low_threshold = float(battery_cfg["low_battery_threshold"]) / 100.0
                self.logger.info(f"Applied sim_config from {sim_config_path}")
            except Exception as e:
                self.logger.warning(f"Failed to load sim_config: {e}")
        if self.comm_max_range_m is not None:
            # Comm-degradation knob: shrink the QoS model's usable radio range so
            # latency/packet-loss/disconnect kick in closer to the base station.
            for engine in self._resource_engines.values():
                engine.comm_qos_model.max_range_meters = self.comm_max_range_m
        self.power_status: List[Any] = [PowerStatus() for _ in self.robot_names]
        self.computation_status: List[Any] = [ComputationStatus() for _ in self.robot_names]
        self.communication_qos: List[Any] = [CommunicationQoS() for _ in self.robot_names]
        self.comm_qos = self.communication_qos
        self._prev_power_status: Optional[List[Any]] = None
        self._prev_computation_status: Optional[List[Any]] = None
        self.robot_local_maps: Dict[str, np.ndarray] = {}
        self.global_map: Optional[np.ndarray] = None
        self.ground_truth_map: Optional[np.ndarray] = None

        # Server-side state: what the server has received via communication
        self.server_global_map: Optional[np.ndarray] = None
        self._server_robot_positions: Dict[str, np.ndarray] = {name: np.zeros(3, dtype=np.float32) for name in self.robot_names}
        self._server_prev_robot_positions: Dict[str, np.ndarray] = {name: np.zeros(3, dtype=np.float32) for name in self.robot_names}
        self._server_resource_state: Dict[str, Dict[str, float]] = {name: {"battery_soc": 100.0, "cpu_usage": 0.0, "comm_quality": 1.0, "moving": 0.0} for name in self.robot_names}
        self._server_maps: Dict[str, np.ndarray] = {}
        self._server_camera_seen: Dict[str, np.ndarray] = {}
        self._server_robot_disabled: Dict[str, bool] = {name: False for name in self.robot_names}
        self._server_ttt_memory: Any = None
        self._server_contact_applied_ids: set = set()
        self._server_max_contact_seq: Dict[str, int] = {name: 0 for name in self.robot_names}
        self._status_seq_counter: Dict[str, int] = {name: 0 for name in self.robot_names}
        self._server_status_seq: Dict[str, int] = {name: 0 for name in self.robot_names}
        self._map_seq_counter: Dict[str, int] = {name: 0 for name in self.robot_names}
        self._server_map_seq: Dict[str, int] = {name: 0 for name in self.robot_names}
        self._server_map_cell_seq: Dict[str, np.ndarray] = {}
        self._server_last_delivery_time_s: Dict[str, float] = {name: 0.0 for name in self.robot_names}
        self._server_online_bev: Dict[str, Dict[str, np.ndarray]] = {}
        self._robot_online_bev_snapshot_fn: Any = None
        self._contact_relay_queue: List[Tuple[Any, ...]] = []
        self._lookahead_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, float]] = {}
        # strict mode: last map content already enqueued per robot (diff base)
        self._sent_maps: Dict[str, np.ndarray] = {}
        # strict mode: per-robot timestamp of the last delivery attempt, for an
        # honest loss window (legacy used _last_update_time, already refreshed
        # earlier in the step -> window ~0 -> loss always evaluated as 1 msg).
        self._last_map_attempt_time: Dict[str, float] = {}
        # Delivery queues: (delivery_time_s, robot_name, payload, diff_mask_or_None, seq)
        self._map_update_queue: List[Tuple[Any, ...]] = []
        self._robot_status_queue: List[Tuple[float, Dict[str, Any]]] = []
        self._status_queue_max = 200
        self._delivered_frontiers: List[LiteFrontierCluster] = []
        self._comm_substep_metrics: Dict[str, Dict[str, Any]] = {name: {} for name in self.robot_names}
        self._comm_delivery_counters = self._empty_comm_delivery_counters()
        self.frontier_clusters = LiteFrontierArray()
        self.selected_frontiers: List[LiteFrontierCluster] = []
        self.coverage_rate = 0.0
        self.prev_coverage_rate = 0.0
        self.time_seconds = 0.0
        self.exploration_time = 0.0
        self.path_length_meters = 0.0
        self.path_length = 0.0
        self.robot_path_length_meters: Dict[str, float] = {name: 0.0 for name in self.robot_names}
        self.last_goal_positions: Dict[str, Optional[np.ndarray]] = {name: None for name in self.robot_names}
        self.last_cluster_assignments: Dict[str, int] = {name: -1 for name in self.robot_names}
        self.short_term_memories = {
            name: ShortTermMemoryLite(capacity=history_capacity, spatial_threshold=history_spatial_threshold)
            for name in self.robot_names
        }
        self.long_term_memory = LongTermMemoryLite()
        self._selected_frontiers_locked = False
        self._step_count = 0
        self._frontier_failure_cooldowns = []
        self._frontier_failure_cooldown_events = 0
        self._obs_dict: Dict[str, np.ndarray] = {}
        self._last_packet: Optional[Dict[str, Any]] = None
        # Evaluator-only scan provenance.  This is never inserted into
        # ``get_observations`` or the graph builder's model-facing features.
        self._latest_observation_events: List[Dict[str, Any]] = []
        self._robot_moving_flags: Dict[str, float] = {name: 0.0 for name in self.robot_names}
        # Communication delay buffer: stores (timestamp_ms, global_snapshot) for delayed info delivery
        self._comm_delay_buffer: List[Tuple[float, Dict[str, Any]]] = []
        self._comm_delay_buffer_max = 200  # max entries
        # Per-robot delayed frontier lists (filtered by latency/disconnect)
        self._delayed_frontiers: Dict[str, List[LiteFrontierCluster]] = {name: [] for name in self.robot_names}
        # Per-robot last received global state (stays valid even when disconnected)
        self._last_received_state: Dict[str, Optional[Dict[str, Any]]] = {name: None for name in self.robot_names}
        self._base_station_xy: Tuple[float, float] = (0.0, 0.0)
        # Seeded RNG makes battery-init draws and comm loss rolls reproducible,
        # so a fresh branch env built with the same kwargs replays the exact
        # stochastic history of the main env (label/input coherence).
        self._rng = np.random.default_rng(rng_seed)
        self.observation_manager = self
        self.graph_builder = LiteGraphObservationBuilder(self)
        self._lightweight_branch: bool = False

    @staticmethod
    def _find_sim_config(visual_env: MultiLiteVisualEnv) -> Optional[str]:
        """Find sim_config.yaml next to the map YAML file."""
        map_yaml = getattr(visual_env, "_map_yaml", None)
        if map_yaml is not None:
            config_path = Path(map_yaml).parent / "sim_config.yaml"
            if config_path.exists():
                return str(config_path)
        return None

    def get_logger(self) -> _PythonLogger:
        return self.logger

    def spin_once(self, timeout_sec: float = 0.0) -> None:
        _ = timeout_sec

    def close(self) -> None:
        self.visual_env.close()

    @property
    def _fast_scan(self) -> bool:
        """Whether every underlying Lite robot skips intermediate scans."""

        lite_envs = getattr(self.visual_env, "_lite_envs", ())
        return bool(
            lite_envs
            and all(getattr(env, "_fast_scan", False) for env in lite_envs)
        )

    @_fast_scan.setter
    def _fast_scan(self, enabled: bool) -> None:
        # MPC teacher code historically sets this flag on the adapter while
        # EntryGraphLiteEnv is the component that consumes it.  Propagate the
        # flag so branch fast-scan truly means final-destination scan only.
        for env in getattr(self.visual_env, "_lite_envs", ()):
            env._fast_scan = bool(enabled)

    def normalize_position_2d(self, x: float, y: float) -> Tuple[float, float]:
        x_norm = (float(x) - self.x_min) / max(self.x_max - self.x_min, 1e-6)
        y_norm = (float(y) - self.y_min) / max(self.y_max - self.y_min, 1e-6)
        return float(np.clip(x_norm, 0.0, 1.0)), float(np.clip(y_norm, 0.0, 1.0))

    def normalize_distance(self, distance_m: float, max_distance_m: Optional[float] = None) -> float:
        denom = self.max_map_distance if max_distance_m is None else max(float(max_distance_m), 1e-6)
        return float(np.clip(float(distance_m) / denom, 0.0, 1.0))

    def reset(
        self,
        world_name: Optional[str] = None,
        poses_xy_yaw: Optional[Mapping[str, Tuple[float, float, float]] | Sequence[Tuple[float, float, float]]] = None,
    ) -> Dict[str, np.ndarray]:
        _ = world_name
        packet = self.visual_env.reset_all(poses_xy_yaw=poses_xy_yaw)
        self._step_count = 0
        self._latest_observation_events = (
            self.visual_env.observation_events_for_step(0)
        )
        self._frontier_failure_cooldowns = []
        self._frontier_failure_cooldown_events = 0
        self.path_length_meters = 0.0
        self.path_length = 0.0
        self.robot_path_length_meters = {name: 0.0 for name in self.robot_names}
        self.prev_coverage_rate = 0.0
        for memory in self.short_term_memories.values():
            memory.reset()
        for engine in self._resource_engines.values():
            engine.reset()
        # Sync power_status from engines after reset
        for i, name in enumerate(self.robot_names):
            engine = self._resource_engines[name]
            self.power_status[i] = PowerStatus(
                soc_percent=float(engine.battery_model._soc * 100.0),
                power_consumption_rate=0.0,
                low_battery_warning=False,
            )
        self._prev_power_status = None
        self._prev_computation_status = None
        self._last_update_time = 0.0
        self._comm_delay_buffer.clear()
        self._delayed_frontiers = {name: [] for name in self.robot_names}
        self._last_received_state = {name: None for name in self.robot_names}
        self.last_goal_positions = {name: None for name in self.robot_names}
        self.last_cluster_assignments = {name: -1 for name in self.robot_names}
        self._robot_moving_flags = {name: 0.0 for name in self.robot_names}
        self._map_update_queue.clear()
        self._robot_status_queue.clear()
        self._comm_delivery_counters = self._empty_comm_delivery_counters()
        self._delivered_frontiers.clear()
        self._server_camera_seen = {}
        self._server_robot_disabled = {name: False for name in self.robot_names}
        self._server_ttt_memory = None
        self._server_contact_applied_ids = set()
        self._server_max_contact_seq = {name: 0 for name in self.robot_names}
        self._status_seq_counter = {name: 0 for name in self.robot_names}
        self._server_status_seq = {name: 0 for name in self.robot_names}
        self._map_seq_counter = {name: 0 for name in self.robot_names}
        self._server_map_seq = {name: 0 for name in self.robot_names}
        self._server_map_cell_seq = {}
        self._server_last_delivery_time_s = {name: 0.0 for name in self.robot_names}
        self._server_online_bev = {}
        self._contact_relay_queue = []
        self._lookahead_cache = {}
        self._sent_maps = {}
        self._last_map_attempt_time = {}
        self._apply_packet(packet)
        # Reset engines after initial _apply_packet (which steps them). Optionally
        # randomize each robot's starting SoC (percent) via the env rng so the
        # battery channel carries real cross-episode variance; default None keeps
        # the historical constant-100% start.
        for engine in self._resource_engines.values():
            if self.battery_init_soc_range is not None:
                lo, hi = self.battery_init_soc_range
                engine.reset(soc=float(self._rng.uniform(lo, hi)) / 100.0)
            else:
                engine.reset()
        for i, name in enumerate(self.robot_names):
            engine = self._resource_engines[name]
            self.power_status[i] = PowerStatus(
                soc_percent=float(engine.battery_model._soc * 100.0),
                power_consumption_rate=0.0,
                low_battery_warning=False,
            )
        # Initialize server map from first packet (assume first map arrives reliably)
        self.server_global_map = self.global_map.copy() if self.global_map is not None else None
        for name in self.robot_names:
            self._server_robot_positions[name] = self.robot_positions_dict[name].copy()
            self._server_prev_robot_positions[name] = self.robot_positions_dict[name].copy()
            self._server_resource_state[name] = {
                "battery_soc": float(getattr(self.power_status[self.robot_names.index(name)], "soc_percent", 100.0)),
                "cpu_usage": float(getattr(self.computation_status[self.robot_names.index(name)], "cpu_usage_percent", 0.0)),
                "comm_quality": 1.0,
                "moving": 0.0,
            }
            if self.live_resource_belief:
                self._server_resource_state[name].update({
                    "bandwidth_mbps": 100.0,
                    "packet_loss_percent": 0.0,
                    "comm_latency_ms": 0.0,
                    "comm_latency_mean": 0.0,
                    "comm_packet_loss_rate": 0.0,
                    "comm_blackout_ratio": 0.0,
                })
            local = self.robot_local_maps.get(name)
            if local is not None:
                self._server_maps[name] = local.copy()
                if self.strict_map_delivery:
                    self._sent_maps[name] = local.copy()
        self._server_resource_state_prev = {name: dict(vals) for name, vals in self._server_resource_state.items()}
        self._sync_server_blind_spot_init(force=True)
        if self.robot_names:
            positions = [self.robot_positions_dict[name][:2] for name in self.robot_names]
            center = np.mean(np.asarray(positions, dtype=np.float32), axis=0)
            self._base_station_xy = (float(center[0]), float(center[1]))
        else:
            self._base_station_xy = (0.0, 0.0)
        return self.get_observations()

    def step(self, actions: Mapping[str, Any]) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, Dict[str, Any]]:
        selected_clusters = self._resolve_action_clusters(actions)
        target_map = {
            robot_name: None
            if cluster is None
            else (float(cluster.centroid.x), float(cluster.centroid.y))
            for robot_name, cluster in selected_clusters.items()
        }
        return self._step_with_targets(target_map, selected_clusters=selected_clusters)

    def step_with_target_overrides(
        self,
        actions: Mapping[str, Any],
        target_overrides: Mapping[str, Any],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, Dict[str, Any]]:
        selected_clusters = self._resolve_action_clusters(actions)
        target_map = {
            robot_name: None
            if cluster is None
            else (float(cluster.centroid.x), float(cluster.centroid.y))
            for robot_name, cluster in selected_clusters.items()
        }
        manual_override_robots = set()
        for robot_name, target in target_overrides.items():
            if robot_name not in target_map or target is None:
                continue
            target_spec = np.asarray(target, dtype=np.float32).reshape(-1)
            if target_spec.size < 2:
                continue
            if target_spec.size >= 3:
                target_map[robot_name] = (float(target_spec[0]), float(target_spec[1]), float(target_spec[2]))
            else:
                target_map[robot_name] = (float(target_spec[0]), float(target_spec[1]))
            selected_clusters[robot_name] = self._cluster_for_target_xy(float(target_spec[0]), float(target_spec[1]))
            manual_override_robots.add(str(robot_name))
        return self._step_with_targets(
            target_map,
            selected_clusters=selected_clusters,
            manual_override_robots=manual_override_robots,
        )

    def step_agent(self, robot_id: str, frontier_index: int) -> Dict[str, Any]:
        cluster = self._cluster_from_selected_index(frontier_index)
        target_xy = None if cluster is None else (float(cluster.centroid.x), float(cluster.centroid.y))
        packet, reward, done_flag, info = self.visual_env.step_agent_position(robot_id, target_xy)
        self._register_frontier_execution_failures(
            {robot_id: info}, {robot_id: target_xy}
        )
        self._step_count += 1
        self._latest_observation_events = (
            self.visual_env.observation_events_for_step(self._step_count)
        )
        rewards = dict(info.get("rewards_by_robot", {name: 0.0 for name in self.robot_names}))
        infos = dict(info.get("infos_by_robot", {name: {} for name in self.robot_names}))
        self._update_path_metrics(infos)
        selected_clusters = {name: None for name in self.robot_names}
        selected_clusters[robot_id] = cluster
        self._apply_packet(packet)
        self._update_short_term_memories(selected_clusters)
        self._update_action_state(selected_clusters, rewards)
        done = bool(done_flag) or self._compute_done()
        return self._build_ctde_packet(robot_id, frontier_index, rewards, infos, done, packet)

    def step_targets(
        self,
        target_map: Mapping[str, Any],
        *,
        allow_manual_override: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, Dict[str, Any]]:
        """Step toward targets that still belong to the current frontier set.

        Coordinate targets are rejected by default when they cannot be matched
        to the complete current frontier generation.  The model-facing
        ``selected_frontiers`` may be top-k truncated, so it is deliberately
        not used as the liveness oracle.  This prevents a caller-held, expired
        frontier coordinate from bypassing the lifecycle while allowing a
        still-live committed target to continue after top-k ranking changes.
        Interactive/manual callers that intentionally need arbitrary
        coordinates must opt in explicitly with ``allow_manual_override=True``.
        """
        resolved_target_map: Dict[str, Optional[Tuple[float, float]]] = {}
        selected_clusters: Dict[str, Optional[LiteFrontierCluster]] = {}
        manual_override_robots = set()
        rejected_targets: Dict[str, Tuple[float, ...]] = {}
        for robot_name in self.robot_names:
            target = target_map.get(robot_name)
            if target is None:
                resolved_target_map[robot_name] = None
                selected_clusters[robot_name] = None
                continue
            target_spec = np.asarray(target, dtype=np.float32).reshape(-1)
            if target_spec.size < 2:
                resolved_target_map[robot_name] = None
                selected_clusters[robot_name] = None
                continue
            if target_spec.size >= 3:
                resolved_target_map[robot_name] = (
                    float(target_spec[0]),
                    float(target_spec[1]),
                    float(target_spec[2]),
                )
            else:
                resolved_target_map[robot_name] = (float(target_spec[0]), float(target_spec[1]))
            cluster = self._cluster_for_target_xy(
                float(target_spec[0]),
                float(target_spec[1]),
                clusters=getattr(self.frontier_clusters, "clusters", ()),
            )
            selected_clusters[robot_name] = cluster
            if cluster is None and not allow_manual_override:
                rejected_targets[robot_name] = tuple(float(v) for v in target_spec.tolist())
                resolved_target_map[robot_name] = None
                continue
            if allow_manual_override:
                manual_override_robots.add(robot_name)
        return self._step_with_targets(
            resolved_target_map,
            selected_clusters=selected_clusters,
            manual_override_robots=manual_override_robots,
            rejected_targets=rejected_targets,
        )

    def teleport_targets(
        self,
        target_map: Mapping[str, Any],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, Dict[str, Any]]:
        resolved_target_map: Dict[str, Optional[Tuple[float, ...]]] = {}
        selected_clusters: Dict[str, Optional[LiteFrontierCluster]] = {}
        manual_override_robots = set()
        for robot_name in self.robot_names:
            target = target_map.get(robot_name)
            if target is None:
                resolved_target_map[robot_name] = None
                selected_clusters[robot_name] = None
                continue
            target_spec = np.asarray(target, dtype=np.float32).reshape(-1)
            if target_spec.size < 2:
                resolved_target_map[robot_name] = None
                selected_clusters[robot_name] = None
                continue
            if target_spec.size >= 3:
                resolved_target_map[robot_name] = (
                    float(target_spec[0]),
                    float(target_spec[1]),
                    float(target_spec[2]),
                )
            else:
                resolved_target_map[robot_name] = (float(target_spec[0]), float(target_spec[1]))
            selected_clusters[robot_name] = self._cluster_for_target_xy(float(target_spec[0]), float(target_spec[1]))
            manual_override_robots.add(robot_name)

        packet = self.visual_env.teleport_positions(resolved_target_map)
        self._step_count += 1
        self._latest_observation_events = (
            self.visual_env.observation_events_for_step(self._step_count)
        )
        self._apply_packet(packet)
        self._update_short_term_memories_for_targets(resolved_target_map, selected_clusters)
        zero_rewards = {name: 0.0 for name in self.robot_names}
        self._update_action_state_for_targets(resolved_target_map, selected_clusters, zero_rewards)
        self._robot_moving_flags = {
            name: (1.0 if name in manual_override_robots else 0.0)
            for name in self.robot_names
        }
        step_infos = getattr(self.visual_env, "_last_teleport_step_infos", {})
        per_robot_info: Dict[str, Dict[str, Any]] = {}
        for name in self.robot_names:
            if name in step_infos:
                per_robot_info[name] = dict(step_infos[name])
                per_robot_info[name]["mode"] = "teleport_astar"
            else:
                per_robot_info[name] = {"mode": "teleport"}
        # ``teleport_positions`` is the fixed-A* collector path.  It still
        # executes a real planned trajectory and exposes the corresponding
        # ``StepAttempt`` in ``_last_teleport_step_infos``.  Account for that
        # trajectory exactly as ``step_targets`` does; otherwise robot poses
        # and coverage advance while the cumulative path remains frozen at
        # zero, silently reducing coverage-over-path AUC to final coverage.
        self._update_path_metrics(per_robot_info)
        info = self._build_step_info(
            selected_clusters,
            zero_rewards,
            per_robot_info,
            False,
            manual_override_robots=sorted(manual_override_robots),
        )
        info["manual_override_mode"] = "teleport"
        return self.get_observations(), zero_rewards, False, info

    def _use_delivered_central_state(self) -> bool:
        return bool(
            getattr(self, "strict_map_delivery", False)
            or getattr(self, "simulate_comm_delivery", False)
            or getattr(self, "live_resource_belief", False)
        )

    def _sync_server_blind_spot_init(self, *, force: bool = False) -> None:
        visual_env = getattr(self, "visual_env", None)
        lite_envs = list(getattr(visual_env, "_lite_envs", ()) or ()) if visual_env is not None else []
        if not lite_envs:
            return
        if not hasattr(self, "_server_camera_seen"):
            self._server_camera_seen = {}
        if not hasattr(self, "_server_robot_disabled"):
            self._server_robot_disabled = {name: False for name in self.robot_names}
        if not hasattr(self, "_server_ttt_memory"):
            self._server_ttt_memory = None
        if not hasattr(self, "_server_contact_applied_ids"):
            self._server_contact_applied_ids = set()
        if not hasattr(self, "_server_max_contact_seq"):
            self._server_max_contact_seq = {name: 0 for name in self.robot_names}
        if force:
            self._server_camera_seen = {}
            self._server_ttt_memory = None
            self._server_contact_applied_ids = set()
            self._server_max_contact_seq = {name: 0 for name in self.robot_names}
        bs0 = getattr(lite_envs[0], "_blind_spots", None)
        if bs0 is not None and self._server_ttt_memory is None:
            src_mem = getattr(bs0.static, "ttt_memory", None)
            if src_mem is not None:
                self._server_ttt_memory = src_mem.clone() if hasattr(src_mem, "clone") else src_mem
        for robot_name, le in zip(self.robot_names, lite_envs):
            bs = getattr(le, "_blind_spots", None)
            if bs is None:
                continue
            if bs.camera_seen is not None and (force or robot_name not in self._server_camera_seen):
                self._server_camera_seen[robot_name] = bs.camera_seen.copy()
            if force or robot_name not in self._server_robot_disabled:
                self._server_robot_disabled[robot_name] = bool(bs.disabled)

    def get_central_pose_confidence(self, robot_name: str) -> float:
        """Return causal staleness confidence exp(-eta * dt_stale) in (0, 1] for ``robot_name``."""
        if not self._use_delivered_central_state():
            return 1.0
        last_t = float(getattr(self, "_server_last_delivery_time_s", {}).get(robot_name, 0.0))
        dt_stale = max(0.0, float(getattr(self, "time_seconds", 0.0)) - last_t)
        eta = float(_os.environ.get("V13_LOOKAHEAD_DECAY", "0.25"))
        return float(math.exp(-eta * dt_stale))

    def get_central_predicted_robot_pose(self, robot_name: str) -> Tuple[np.ndarray, float]:
        """Causal kinematic lookahead from last delivered pose along delivered server_global_map.

        Strictly reads ONLY server-known state (last delivered pose, elapsed staleness time,
        server-assigned last_goal_positions, delivered server_global_map, delivered brake mask).
        Never accesses true robot pose or ground-truth occupancy.
        """
        server_poses = getattr(self, "_server_robot_positions", None)
        if self._use_delivered_central_state():
            if not (isinstance(server_poses, Mapping) and robot_name in server_poses):
                raise RuntimeError(
                    f"strict delivery enabled but delivered pose missing for {robot_name!r}"
                )
        else:
            base = self.robot_positions_dict.get(robot_name, np.zeros(3, dtype=np.float32))
            return base, 1.0

        base_pose = server_poses[robot_name]
        conf = self.get_central_pose_confidence(robot_name)
        last_t = float(getattr(self, "_server_last_delivery_time_s", {}).get(robot_name, 0.0))
        dt_stale = max(0.0, float(getattr(self, "time_seconds", 0.0)) - last_t)
        if dt_stale <= 0.05 or bool(getattr(self, "_server_robot_disabled", {}).get(robot_name, False)):
            return base_pose, conf

        goal = self.last_goal_positions.get(robot_name)
        srv_map = self.server_global_map
        if goal is None or srv_map is None:
            return base_pose, conf

        cache = getattr(self, "_lookahead_cache", None)
        if cache is None:
            cache = {}
            self._lookahead_cache = cache
        cache_key = (
            robot_name,
            round(float(self.time_seconds), 4),
            int(getattr(self, "_server_status_seq", {}).get(robot_name, 0)),
            int(sum(getattr(self, "_server_map_seq", {}).values())),
            round(float(goal[0]), 3),
            round(float(goal[1]), 3),
        )
        if cache_key in cache:
            return cache[cache_key]

        visual_env = getattr(self, "visual_env", None)
        lite_envs = list(getattr(visual_env, "_lite_envs", ()) or ()) if visual_env is not None else []
        speed = float(getattr(lite_envs[0], "_nominal_speed_mps", 1.0)) if lite_envs else 1.0
        max_m = float(_os.environ.get("V13_LOOKAHEAD_MAX_M", "4.0"))
        dt_cap = min(max(0.0, dt_stale), 3.0)
        beta = float(_os.environ.get("V13_LOOKAHEAD_DAMPING_BETA", "0.35"))
        if beta > 1e-6:
            # Exponentially damped lookahead integral: ds = (v_nom / beta) * (1 - exp(-beta * min(dt, 3.0)))
            dist_raw = (speed / beta) * (1.0 - math.exp(-beta * dt_cap))
        else:
            dist_raw = speed * dt_cap * 0.85
        dist_cap = min(max(0.0, dist_raw), max_m)
        if dist_cap <= 1e-3:
            res_val = (base_pose, conf)
            cache[cache_key] = res_val
            return res_val

        try:
            gx0, gy0 = visual_env.world_to_grid(float(base_pose[0]), float(base_pose[1]))
            gx1, gy1 = visual_env.world_to_grid(float(goal[0]), float(goal[1]))
            res_m = max(float(getattr(visual_env, "map_resolution", 0.1)), 1e-4)
        except Exception:
            return base_pose, conf

        h, w = srv_map.shape
        if not (0 <= gx0 < w and 0 <= gy0 < h):
            return base_pose, conf

        # Build strictly delivered free-space grid (unknown=-1 & occ>0 are blocked; delivered brakes blocked).
        plan_grid = np.where(srv_map == 0, 0, 1).astype(np.int8)
        srv_mem = getattr(self, "_server_ttt_memory", None)
        deliv_seen = self.get_delivered_camera_seen()
        if srv_mem is not None and deliv_seen is not None:
            bmap = getattr(srv_mem, "_brake_map", None)
            if bmap is not None and bmap.shape == plan_grid.shape and deliv_seen.shape == plan_grid.shape:
                plan_grid = np.where(bmap & deliv_seen, 1, plan_grid).astype(np.int8)
        plan_grid[gy0, gx0] = 0

        from st_entrygraph_lite.fast_astar import fast_astar_on_grid
        from st_entrygraph_lite.grid import bresenham

        path_cells: List[Tuple[int, int]] = []
        if 0 <= gx1 < w and 0 <= gy1 < h and int(plan_grid[gy1, gx1]) == 0:
            plan = fast_astar_on_grid(plan_grid, (gx0, gy0), (gx1, gy1), res_m, downsample=2)
            if plan is not None and len(plan.path) >= 2:
                path_cells = [(int(p[0]), int(p[1])) for p in plan.path]
        if not path_cells:
            # Causal straight-line fallback through strictly known free cells toward goal
            ray = bresenham(gx0, gy0, gx1, gy1)
            path_cells = [(gx0, gy0)]
            for cx, cy in ray[1:]:
                if not (0 <= cx < w and 0 <= cy < h) or int(plan_grid[cy, cx]) != 0:
                    break
                path_cells.append((cx, cy))

        if len(path_cells) < 2:
            res_val = (base_pose, conf)
            cache[cache_key] = res_val
            return res_val

        traveled = 0.0
        cur_x, cur_y = path_cells[0]
        prev_x, prev_y = cur_x, cur_y
        for i in range(1, len(path_cells)):
            nx, ny = path_cells[i]
            seg = bresenham(cur_x, cur_y, nx, ny)
            stopped = False
            for cx, cy in seg[1:]:
                if not (0 <= cx < w and 0 <= cy < h) or int(plan_grid[cy, cx]) != 0:
                    stopped = True
                    break
                step_m = math.hypot(float(cx - cur_x), float(cy - cur_y)) * res_m
                if traveled + step_m > dist_cap:
                    stopped = True
                    break
                prev_x, prev_y = cur_x, cur_y
                cur_x, cur_y = cx, cy
                traveled += step_m
            if stopped:
                break

        wx, wy = visual_env.grid_to_world(cur_x, cur_y)
        if (cur_x, cur_y) != (prev_x, prev_y):
            pwx, pwy = visual_env.grid_to_world(prev_x, prev_y)
            yaw = float(math.atan2(float(wy) - float(pwy), float(wx) - float(pwx)))
        else:
            yaw = float(base_pose[2])
        pred = np.array([float(wx), float(wy), yaw], dtype=np.float32)
        if len(cache) > 512:
            cache.clear()
        cache[cache_key] = (pred, conf)
        return pred, conf

    def get_central_robot_pose(self, robot_name: str) -> np.ndarray:
        """Return central coordinator's delivered (or causally lookahead-predicted) pose.

        Under strict delivery / live resource belief, fails closed if the delivered pose
        is missing (never silently falls back to real-time robot_positions_dict).
        """
        server_poses = getattr(self, "_server_robot_positions", None)
        if self._use_delivered_central_state():
            if not (isinstance(server_poses, Mapping) and robot_name in server_poses):
                raise RuntimeError(
                    f"strict delivery enabled but delivered pose missing for {robot_name!r}"
                )
            if _os.environ.get("V13_CAUSAL_LOOKAHEAD", "0") == "1":
                return self.get_central_predicted_robot_pose(robot_name)[0]
            return server_poses[robot_name]
        return self.robot_positions_dict.get(robot_name, np.zeros(3, dtype=np.float32))

    def get_central_prev_robot_pose(self, robot_name: str) -> np.ndarray:
        """Return central coordinator's previous delivered pose (fail-closed under strict delivery)."""
        prev_server = getattr(self, "_server_prev_robot_positions", None)
        if self._use_delivered_central_state():
            if not (isinstance(prev_server, Mapping) and robot_name in prev_server):
                raise RuntimeError(
                    f"strict delivery enabled but previous delivered pose missing for {robot_name!r}"
                )
            return prev_server[robot_name]
        return self.prev_robot_positions_dict.get(robot_name, self.get_central_robot_pose(robot_name))

    @staticmethod
    def _pack_online_bev_snapshot(snap: Mapping[str, Any]) -> Dict[str, Any]:
        """Compact a dense BEV snapshot into a sparse float16 bounding-box packet for in-flight queuing."""
        if snap.get("_sparse_bbox"):
            return {
                k: (np.asarray(v).copy() if isinstance(v, np.ndarray) else v)
                for k, v in snap.items()
            }
        cam = snap.get("camera_seen")
        pix = snap.get("pix_count")
        ig = snap.get("inv_depth_glass")
        idrp = snap.get("inv_depth_drop")
        if cam is None and pix is None:
            return {k: np.asarray(v).copy() for k, v in snap.items()}
        ref = np.asarray(cam if cam is not None else pix)
        h, w = int(ref.shape[-2]), int(ref.shape[-1])
        active = np.zeros((h, w), dtype=bool)
        if cam is not None:
            active |= np.asarray(cam, dtype=bool)
        if pix is not None:
            active |= np.asarray(pix) > 0.0
        if ig is not None:
            active |= np.asarray(ig) > 0.0
        if idrp is not None:
            active |= np.asarray(idrp) > 0.0
        ys, xs = np.nonzero(active)
        sem = snap.get("sem_sum")
        n_cls = int(np.asarray(sem).shape[0]) if sem is not None and np.asarray(sem).ndim == 3 else 0
        if ys.size == 0:
            packed: Dict[str, Any] = {"_sparse_bbox": True, "shape": (h, w), "n_cls": n_cls, "bbox": (0, 0, 0, 0)}
            for k, v in snap.items():
                arr = np.asarray(v)
                if arr.ndim == 3:
                    packed[k] = np.zeros((arr.shape[0], 0, 0), dtype=np.float32)
                elif arr.ndim == 2:
                    packed[k] = np.zeros((0, 0), dtype=bool if arr.dtype == bool else np.float32)
            return packed
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        packed = {"_sparse_bbox": True, "shape": (h, w), "n_cls": n_cls, "bbox": (y0, y1, x0, x1)}
        for k, v in snap.items():
            arr = np.asarray(v)
            if arr.ndim == 3:
                packed[k] = arr[:, y0:y1, x0:x1].astype(np.float32, copy=True)
            elif arr.ndim == 2:
                if arr.dtype == bool or k == "camera_seen":
                    packed[k] = arr[y0:y1, x0:x1].astype(bool, copy=True)
                else:
                    packed[k] = arr[y0:y1, x0:x1].astype(np.float32, copy=True)
            else:
                packed[k] = arr.copy()
        return packed

    @staticmethod
    def _unpack_online_bev_snapshot(snap: Mapping[str, Any]) -> Dict[str, np.ndarray]:
        """Reconstruct full-grid (H, W) arrays on packet delivery from a sparse bbox or dense snapshot."""
        if not snap.get("_sparse_bbox"):
            return {k: np.asarray(v).copy() for k, v in snap.items()}
        h, w = int(snap["shape"][0]), int(snap["shape"][1])
        y0, y1, x0, x1 = (int(v) for v in snap["bbox"])
        out: Dict[str, np.ndarray] = {}
        for k, v in snap.items():
            if k in ("_sparse_bbox", "shape", "n_cls", "bbox"):
                continue
            arr = np.asarray(v)
            if arr.ndim == 3:
                full = np.zeros((arr.shape[0], h, w), dtype=np.float32)
                if y1 > y0 and x1 > x0:
                    full[:, y0:y1, x0:x1] = arr.astype(np.float32)
                out[k] = full
            elif arr.ndim == 2:
                if arr.dtype == bool or k == "camera_seen":
                    full_b = np.zeros((h, w), dtype=bool)
                    if y1 > y0 and x1 > x0:
                        full_b[y0:y1, x0:x1] = arr.astype(bool)
                    out[k] = full_b
                else:
                    full_f = np.zeros((h, w), dtype=np.float32)
                    if y1 > y0 and x1 > x0:
                        full_f[y0:y1, x0:x1] = arr.astype(np.float32)
                    out[k] = full_f
        return out

    def get_delivered_online_bev(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Return strictly delivered per-robot online RGB-D BEV snapshots (never live accumulators)."""
        return dict(getattr(self, "_server_online_bev", {}) or {})

    def get_delivered_camera_seen(self) -> Optional[np.ndarray]:
        """Return team union of camera_seen strictly from delivered snapshots."""
        self._sync_server_blind_spot_init(force=False)
        visual_env = getattr(self, "visual_env", None)
        lite_envs = list(getattr(visual_env, "_lite_envs", ()) or ()) if visual_env is not None else []
        if not lite_envs:
            return None
        if not self._use_delivered_central_state():
            union = None
            for le in lite_envs:
                bs = getattr(le, "_blind_spots", None)
                if bs is not None and bs.camera_seen is not None:
                    union = bs.camera_seen.copy() if union is None else (union | bs.camera_seen)
            return union
        union = None
        for robot_name in self.robot_names:
            mask = self._server_camera_seen.get(robot_name)
            if mask is not None:
                union = mask.copy() if union is None else (union | mask)
        return union

    def get_server_ttt_avoid_tiers(self, robot_name: str) -> List[np.ndarray]:
        """Return SPCR avoidance masks for ``robot_name`` built strictly from delivered state."""
        self._sync_server_blind_spot_init(force=False)
        visual_env = getattr(self, "visual_env", None)
        lite_envs = list(getattr(visual_env, "_lite_envs", ()) or ()) if visual_env is not None else []
        if not lite_envs:
            return []
        bs0 = getattr(lite_envs[0], "_blind_spots", None)
        if bs0 is None:
            return []
        st = bs0.static
        tm = self._server_ttt_memory
        seen = self._server_camera_seen.get(robot_name)
        if st.correction not in ("ttt_memory", "gdnv2_memory", "gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only") or tm is None or seen is None:
            return []
        if st.correction in ("gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only"):
            return [seen & tm.mark_map, seen & tm.mark_fatal, seen & tm.mark_drop_only]
        return [seen & tm.mark_map]

    def get_observations(self) -> Dict[str, np.ndarray]:
        self._obs_dict = {name: self.get_local_observation(name) for name in self.robot_names}
        return {name: obs.copy() for name, obs in self._obs_dict.items()}

    def get_local_observation(self, robot_name: str) -> np.ndarray:
        robot_pos = self.get_central_robot_pose(robot_name)
        if robot_pos is None:
            robot_pos = np.zeros(3, dtype=np.float32)
        pos_x, pos_y = self.normalize_position_2d(float(robot_pos[0]), float(robot_pos[1]))

        target_pos = self.last_goal_positions.get(robot_name)
        if target_pos is None:
            target_x, target_y, target_dist = 0.5, 0.5, 1.0
        else:
            target_x, target_y = self.normalize_position_2d(float(target_pos[0]), float(target_pos[1]))
            target_dist = self.normalize_distance(float(np.linalg.norm(robot_pos[:2] - target_pos[:2])))

        min_visited_dist = 1.0
        visited_nodes = self.long_term_memory.get_memory()
        if visited_nodes:
            robot_xy = robot_pos[:2]
            min_dist = min(float(np.linalg.norm(robot_xy - node["pos"][:2])) for node in visited_nodes)
            min_visited_dist = self.normalize_distance(min_dist, self.max_visited_distance)

        intent_alignment = 0.5
        prev_pos = self.get_central_prev_robot_pose(robot_name)
        if target_pos is not None:
            move_vec = robot_pos[:2] - prev_pos[:2]
            target_vec = target_pos[:2] - prev_pos[:2]
            move_norm = float(np.linalg.norm(move_vec))
            target_norm = float(np.linalg.norm(target_vec))
            if move_norm > 1e-6 and target_norm > 1e-6:
                alignment = float(np.dot(move_vec, target_vec) / (move_norm * target_norm))
                intent_alignment = float(np.clip((alignment + 1.0) * 0.5, 0.0, 1.0))

        time_ratio = float(np.clip(self._step_count / max(self._max_steps, 1), 0.0, 1.0))
        local_coverage_ratio = self._local_coverage_ratio(robot_name)
        if self.live_resource_belief:
            is_moving = float(self._server_resource_state.get(robot_name, {}).get("moving", 0.0))
        else:
            is_moving = float(self._robot_moving_flags.get(robot_name, 0.0))

        obs = np.array(
            [
                pos_x,
                pos_y,
                target_x,
                target_y,
                target_dist,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                is_moving,
                min_visited_dist,
                intent_alignment,
                time_ratio,
                local_coverage_ratio,
            ],
            dtype=np.float32,
        )
        return obs

    def build_graph_observation(self):
        return self.graph_builder.build_graph_observation(self)

    def get_action_masks(self) -> Optional[Dict[str, Any]]:
        if not self.selected_frontiers:
            return None
        use_belief_reachability = bool(
            getattr(self.visual_env, "planner_map_source", "ground_truth")
            == "belief_free"
        )
        masks: Dict[str, np.ndarray] = {}
        for robot_index, robot_name in enumerate(self.robot_names):
            if not use_belief_reachability:
                masks[robot_name] = np.ones(
                    len(self.selected_frontiers), dtype=bool
                )
                continue
            lite_envs = list(getattr(self.visual_env, "_lite_envs", ()) or ())
            if robot_index >= len(lite_envs):
                masks[robot_name] = np.zeros(
                    len(self.selected_frontiers), dtype=bool
                )
                continue
            lite_env = lite_envs[robot_index]
            use_delivered = (
                self._use_delivered_central_state()
                and isinstance(getattr(self, "_server_maps", None), Mapping)
            )
            if use_delivered:
                self._sync_server_blind_spot_init(force=False)
                planning_belief_grid = (
                    self.server_global_map
                    if getattr(self, "team_belief_planning", False)
                    and self.server_global_map is not None
                    else self._server_maps.get(robot_name)
                )
                delivered_pose = self.get_central_robot_pose(robot_name)
                start_pose_xy = (float(delivered_pose[0]), float(delivered_pose[1]))
                delivered_disabled = bool(
                    getattr(self, "_server_robot_disabled", {}).get(robot_name, False)
                )
                delivered_tiers = self.get_server_ttt_avoid_tiers(robot_name)

                def target_is_reachable(frontier):
                    target_xy = (
                        float(frontier.centroid.x),
                        float(frontier.centroid.y),
                    )
                    if planning_belief_grid is None:
                        return False
                    return bool(
                        lite_env.belief_target_is_reachable(
                            target_xy,
                            planning_belief_grid=planning_belief_grid,
                            start_pose_xy=start_pose_xy,
                            disabled=delivered_disabled,
                            avoid_tiers=delivered_tiers,
                        )
                    )
            else:
                planning_belief_grid = (
                    self.server_global_map
                    if getattr(self, "team_belief_planning", False)
                    and self.server_global_map is not None
                    else None
                )

                def target_is_reachable(frontier):
                    target_xy = (
                        float(frontier.centroid.x),
                        float(frontier.centroid.y),
                    )
                    if planning_belief_grid is None:
                        return bool(lite_env.belief_target_is_reachable(target_xy))
                    return bool(
                        lite_env.belief_target_is_reachable(
                            target_xy,
                            planning_belief_grid=planning_belief_grid,
                        )
                    )
            masks[robot_name] = np.asarray(
                [
                    target_is_reachable(frontier)
                    and not self._frontier_is_execution_cooled(
                        frontier, robot_name=robot_name
                    )
                    for frontier in self.selected_frontiers
                ],
                dtype=bool,
            )
        if torch is None:
            return masks
        return {
            name: torch.as_tensor(mask, dtype=torch.bool)
            for name, mask in masks.items()
        }

    @staticmethod
    def _camera_lidar_gap_frames(
        packet: Mapping[str, Any],
        robot_names: Sequence[str],
    ) -> List[Dict[str, Any]]:
        """Return RGB-D frames with stable team-unique provenance IDs."""

        packet_agents = packet.get("agents", {})
        packet_intermediate = packet.get("intermediate_observations", {})
        if not isinstance(packet_agents, Mapping):
            raise ValueError("visual packet agents must be a mapping")
        if not isinstance(packet_intermediate, Mapping):
            raise ValueError("visual packet intermediate observations must be a mapping")

        frames: List[Dict[str, Any]] = []
        for robot_name in robot_names:
            robot_id = str(robot_name)
            agent = packet_agents.get(robot_name, {})
            if not isinstance(agent, Mapping):
                raise ValueError(f"visual packet agent {robot_id!r} must be a mapping")
            intermediate = packet_intermediate.get(robot_name, ())
            if intermediate is None:
                intermediate = ()
            if not isinstance(intermediate, (list, tuple)):
                raise ValueError(
                    f"intermediate observations for {robot_id!r} must be a sequence"
                )
            candidates = list(intermediate)
            if "depth" in agent or "visual_provenance" in agent:
                candidates.append(agent)
            for frame_index, candidate in enumerate(candidates):
                if not isinstance(candidate, Mapping):
                    raise ValueError(
                        f"visual frame {robot_id}:{frame_index} must be a mapping"
                    )
                provenance_value = candidate.get("visual_provenance")
                if not isinstance(provenance_value, Mapping):
                    raise ValueError(
                        f"visual frame {robot_id}:{frame_index} lacks provenance"
                    )
                provenance = copy.deepcopy(dict(provenance_value))
                raw_frame_id = str(provenance.get("frame_id", "")).strip()
                if not raw_frame_id:
                    raise ValueError(
                        f"visual frame {robot_id}:{frame_index} lacks frame_id"
                    )
                prefix = f"{robot_id}:"
                provenance["frame_id"] = (
                    raw_frame_id
                    if raw_frame_id.startswith(prefix)
                    else f"{prefix}{raw_frame_id}"
                )
                provenance["robot_id"] = robot_id
                frame = copy.deepcopy(dict(candidate))
                frame["visual_provenance"] = provenance
                frames.append(frame)
        return frames

    def get_camera_lidar_gap_record(self) -> Optional[Dict[str, Any]]:
        """Return the validated evidence-only G0 audit row for this snapshot.

        Renderer-free/default-off runs have no camera frames and return
        ``None``.  Once any visual frame is present, missing hard-map,
        calibration, timing or scene provenance raises instead of silently
        emitting an incomplete record.
        """

        packet = self._last_packet
        if not isinstance(packet, Mapping):
            return None
        frames = self._camera_lidar_gap_frames(packet, self.robot_names)
        if not frames:
            return None
        server_positions = getattr(self, "_server_robot_positions", None)
        if not isinstance(server_positions, Mapping):
            raise ValueError(
                "camera-lidar gap requires decision-time server pose provenance"
            )
        for frame in frames:
            provenance = frame["visual_provenance"]
            robot_id = str(provenance["robot_id"])
            if robot_id not in server_positions:
                raise ValueError(
                    f"camera-lidar gap lacks server pose for {robot_id!r}"
                )
            server_pose = np.asarray(server_positions[robot_id], dtype=np.float64).reshape(-1)
            if server_pose.size < 3 or not np.isfinite(server_pose[:3]).all():
                raise ValueError(
                    f"camera-lidar gap server pose for {robot_id!r} is invalid"
                )
            provenance["server_pose"] = tuple(
                float(value) for value in server_pose[:3]
            )
        if str(getattr(self.visual_env, "_depth_source", "camera")) != "camera":
            raise ValueError(
                "camera-lidar gap requires camera depth, not lidar-projected depth"
            )
        if self.server_global_map is None:
            raise ValueError(
                "camera-lidar gap requires the decision-time server global map"
            )
        lidar_observed_mask = np.asarray(self.server_global_map) != -1
        if lidar_observed_mask.ndim != 2:
            raise ValueError("server global map must be a 2-D occupancy grid")
        scene = str(getattr(self.visual_env, "_map_yaml", "") or "").strip()
        if not scene:
            raise ValueError(
                "camera-lidar gap requires stable visual_env._map_yaml scene provenance"
            )
        return build_camera_lidar_gap_from_frames(
            scene=scene,
            decision_step=int(self._step_count),
            frames=frames,
            lidar_observed_mask=lidar_observed_mask,
            map_resolution_m=float(self.visual_env.map_resolution),
            map_origin_xy=tuple(float(v) for v in self.visual_env.map_origin_xy),
            snapshot_decision_time_s=float(self.time_seconds),
            # The denominator is the declared audit-grid extent, not hidden
            # ground-truth occupancy; the record is diagnostic-only and never
            # mutates this hard map.
            valid_floor_mask=None,
            lidar_observed_source="server_global_map_non_unknown",
        )

    def _camera_lidar_gap_visualization_fields(self) -> Dict[str, Any]:
        """Expose an evidence-only gap without breaking policy snapshots.

        The strict audit accessor above must continue to fail closed for bad
        calibration.  A valid RGB-D packet can nevertheless project to zero
        cells when the fixed camera pose lies wholly outside the declared map
        extent.  That makes this diagnostic unavailable, but it must not make
        ``get_visualization_state`` unusable because the gap is explicitly not
        a student/model input.
        """

        try:
            record = self.get_camera_lidar_gap_record()
        except ValueError as exc:
            expected = (
                "camera frames produced no valid projected cells; "
                "depth/calibration audit fails closed"
            )
            if str(exc) != expected:
                raise
            return {
                "camera_lidar_gap": None,
                "camera_lidar_gap_unavailable": {
                    "schema": "g0.camera_lidar_gap_unavailable.v1",
                    "reason": "no_valid_projected_cells",
                    "detail": expected,
                    "student_input": False,
                },
            }
        return {
            "camera_lidar_gap": record,
            "camera_lidar_gap_unavailable": None,
        }

    def get_last_observation_events(self) -> List[Dict[str, Any]]:
        """Return evaluator-only scan events for the current macro step.

        This accessor is intentionally separate from model observations and
        returns a deep copy so metric code cannot mutate live simulator state.
        """

        return [dict(event) for event in self._latest_observation_events]

    def set_observation_event_recording(self, enabled: bool) -> None:
        """Opt in to evaluator-only scan retention before ``reset``."""

        self.visual_env.set_observation_event_recording(bool(enabled))
        self._latest_observation_events = []

    def get_visualization_state(self) -> Dict[str, Any]:
        packet = self._last_packet or {}
        packet_agents = packet.get("agents", {}) if isinstance(packet, Mapping) else {}
        packet_intermediate = (
            packet.get("intermediate_observations", {})
            if isinstance(packet, Mapping)
            else {}
        )

        agents: Dict[str, Dict[str, Any]] = {}
        for i, robot_name in enumerate(self.robot_names):
            agent_obs = packet_agents.get(robot_name, {}) if isinstance(packet_agents, Mapping) else {}
            rgb = agent_obs.get("rgb")
            depth = agent_obs.get("depth")
            gt_semantic_diagnostic = agent_obs.get("gt_semantic_diagnostic")
            bird_rgb = agent_obs.get("bird_rgb")
            lidar_points_xyz_map = agent_obs.get("lidar_points_xyz_map")
            lidar_points_xyz_robot = agent_obs.get("lidar_points_xyz_robot")
            server_pose = tuple(float(v) for v in self._server_robot_positions.get(robot_name, np.zeros(3, dtype=np.float32))[:3])
            true_pose = tuple(float(v) for v in self.robot_positions_dict.get(robot_name, np.zeros(3, dtype=np.float32))[:3])
            pose_stale = float(np.linalg.norm(
                np.array(server_pose[:2]) - np.array(true_pose[:2])
            )) > 0.1 if len(server_pose) >= 2 and len(true_pose) >= 2 else False
            visual_provenance = agent_obs.get("visual_provenance")
            if isinstance(visual_provenance, Mapping):
                visual_provenance = copy.deepcopy(dict(visual_provenance))
                visual_provenance["server_pose"] = server_pose
                visual_provenance.setdefault("robot_pose", true_pose)
                visual_provenance.setdefault("robot_id", str(robot_name))
            else:
                visual_provenance = None
            intermediate_frames = (
                packet_intermediate.get(robot_name, [])
                if isinstance(packet_intermediate, Mapping)
                else []
            )
            agents[robot_name] = {
                "pose": server_pose,
                "true_pose": true_pose,
                "pose_stale": bool(pose_stale),
                "rgb": None if not isinstance(rgb, np.ndarray) else np.asarray(rgb).copy(),
                "depth": None if not isinstance(depth, np.ndarray) else np.asarray(depth).copy(),
                "gt_semantic_diagnostic": (
                    None
                    if not isinstance(gt_semantic_diagnostic, np.ndarray)
                    else np.asarray(gt_semantic_diagnostic).copy()
                ),
                "visual_provenance": visual_provenance,
                "intermediate_visual_frames": copy.deepcopy(
                    list(intermediate_frames)
                ),
                "bird_rgb": None if not isinstance(bird_rgb, np.ndarray) else np.asarray(bird_rgb).copy(),
                "lidar_points_xyz_map": None if not isinstance(lidar_points_xyz_map, np.ndarray) else np.asarray(lidar_points_xyz_map, dtype=np.float32).copy(),
                "lidar_points_xyz_robot": None if not isinstance(lidar_points_xyz_robot, np.ndarray) else np.asarray(lidar_points_xyz_robot, dtype=np.float32).copy(),
                "battery_soc": float(getattr(self.power_status[i], "soc_percent", 100.0)) if i < len(self.power_status) else None,
                "battery_warning": bool(getattr(self.power_status[i], "low_battery_warning", False)) if i < len(self.power_status) else False,
                "comm_latency_ms": float(getattr(self.communication_qos[i], "latency_ms", 5.0)) if i < len(self.communication_qos) else None,
                "comm_packet_loss": float(getattr(self.communication_qos[i], "packet_loss_percent", 0.0)) if i < len(self.communication_qos) else None,
                "comm_bandwidth_mbps": float(getattr(self.communication_qos[i], "bandwidth_mbps", 100.0)) if i < len(self.communication_qos) else None,
                "comm_status": int(getattr(self.communication_qos[i], "connection_status", 2)) if i < len(self.communication_qos) else None,
                "cpu_usage_percent": float(getattr(self.computation_status[i], "cpu_usage_percent", 0.0)) if i < len(self.computation_status) else None,
                "task_load_percent": float(getattr(self.computation_status[i], "task_load_percent", 0.0)) if i < len(self.computation_status) else None,
                "current_tasks": int(getattr(self.computation_status[i], "current_tasks", 0)) if i < len(self.computation_status) else None,
                "max_tasks": int(getattr(self.computation_status[i], "max_tasks", 0)) if i < len(self.computation_status) else None,
            }
            # Attach sub-step comm metrics
            agents[robot_name].update(self._comm_substep_metrics.get(robot_name, {}))

        # True vs server differences for communication effect display
        true_frontier_count = len(self._last_packet.get("global", {}).get("frontier_clusters", [])) if self._last_packet else 0
        ground_truth = np.asarray(self.visual_env._gt_map.grid)
        true_map = (
            np.asarray(self.global_map)
            if self.global_map is not None
            else np.full_like(ground_truth, fill_value=-1)
        )
        true_coverage = _coverage_rate_against_ground_truth(
            true_map, ground_truth
        )

        return {
            "step_count": int(self._step_count),
            "coverage_rate": float(self.coverage_rate),
            "true_coverage_rate": float(true_coverage),
            "server_frontier_count": len(self.frontier_clusters.clusters),
            "true_frontier_count": int(true_frontier_count),
            "map_update_queue_size": len(self._map_update_queue),
            "status_update_queue_size": len(self._robot_status_queue),
            "comm_fixed_latency_ms": self.comm_fixed_latency_ms,
            "comm_fixed_packet_loss_percent": (
                self.comm_fixed_packet_loss_percent
            ),
            "comm_packet_accounting": (
                "binomial_exact"
                if self._fixed_comm_impairment_enabled
                else "legacy_window_outcome_only"
            ),
            "comm_delivery_counters": dict(self._comm_delivery_counters),
            "time_seconds": float(self.time_seconds),
            "path_length_meters": float(self.path_length_meters),
            "robot_names": list(self.robot_names),
            "robot_positions": {
                robot_name: np.asarray(self._server_robot_positions.get(robot_name, np.zeros(3, dtype=np.float32)), dtype=np.float32).copy()
                for robot_name in self.robot_names
            },
            "robot_path_length_meters": {
                robot_name: float(self.robot_path_length_meters.get(robot_name, 0.0))
                for robot_name in self.robot_names
            },
            "robot_local_maps": {
                robot_name: np.asarray(grid, dtype=np.int16).copy()
                for robot_name, grid in self.robot_local_maps.items()
            },
            "global_map": None if self.server_global_map is None else np.asarray(self.server_global_map, dtype=np.int16).copy(),
            "ground_truth_map": np.asarray(self.visual_env.ground_truth_grid, dtype=np.int16).copy(),
            "selected_frontiers": [self._frontier_to_dict(cluster) for cluster in self.selected_frontiers],
            "global_frontiers": [self._frontier_to_dict(cluster) for cluster in self.frontier_clusters.clusters],
            "visited_nodes": [
                {
                    "region_id": node["region_id"],
                    "pos": node["pos"],
                    "area": float(node["area"]),
                    "neighbors": node["neighbors"],
                    "visited": node["region_id"] in self.long_term_memory.visited_region_ids,
                }
                for node in self.long_term_memory.get_memory()
            ],
            "last_goal_positions": {
                robot_name: None if goal is None else np.asarray(goal, dtype=np.float32).copy()
                for robot_name, goal in self.last_goal_positions.items()
            },
            "robot_last_plans": {
                robot_name: np.asarray(packet_agents.get(robot_name, {}).get("last_plan_world_xy", []), dtype=np.float32).copy()
                for robot_name in self.robot_names
            },
            "robot_trajectories": {
                robot_name: np.asarray(packet_agents.get(robot_name, {}).get("trajectory_world_xy", []), dtype=np.float32).copy()
                for robot_name in self.robot_names
            },
            "active_robot": packet.get("active_robot") if isinstance(packet, Mapping) else None,
            "bird_view_rgb": None
            if not isinstance(packet.get("bird_view"), Mapping) or not isinstance(packet.get("bird_view", {}).get("rgb"), np.ndarray)
            else np.asarray(packet.get("bird_view", {}).get("rgb")).copy(),
            "bird_view_meta": {}
            if not isinstance(packet.get("bird_view"), Mapping) or not isinstance(packet.get("bird_view", {}).get("meta"), Mapping)
            else dict(packet.get("bird_view", {}).get("meta", {})),
            "map_resolution": float(self.visual_env.map_resolution),
            "map_origin_xy": tuple(float(v) for v in self.visual_env.map_origin_xy),
            "map_bounds_xy": tuple(
                tuple(float(v) for v in axis_bounds) for axis_bounds in self.visual_env.map_bounds_xy
            ),
            **self._camera_lidar_gap_visualization_fields(),
            "agents": agents,
        }

    def get_planner_snapshot(self) -> Dict[str, Any]:
        """Lightweight state dict for MPC tree search (avoids RGB/depth copy)."""
        packet = self._last_packet or {}
        packet_agents = packet.get("agents", {}) if isinstance(packet, Mapping) else {}
        return {
            "coverage_rate": float(self.coverage_rate),
            "robot_positions": {
                robot_name: np.asarray(self._server_robot_positions.get(robot_name, np.zeros(3, dtype=np.float32)), dtype=np.float32).copy()
                for robot_name in self.robot_names
            },
            "selected_frontiers": list(getattr(self.visual_env, "selected_frontiers", []) or []),
            "robot_trajectories": {
                robot_name: np.asarray(packet_agents.get(robot_name, {}).get("trajectory_world_xy", []), dtype=np.float32).copy()
                for robot_name in self.robot_names
            },
        }

    def snapshot_state(self) -> Dict[str, Any]:
        snapshot = {
            "_env_state": copy.deepcopy(
                {
                    key: value
                    for key, value in self.__dict__.items()
                    if key not in {"visual_env", "graph_builder", "observation_manager", "logger", "_server_ttt_memory"}
                }
            ),
            "_server_ttt_memory_state": (
                self._server_ttt_memory.snapshot_state()
                if getattr(self, "_server_ttt_memory", None) is not None
                and hasattr(self._server_ttt_memory, "snapshot_state")
                else None
            ),
            "_short_term_memory_state": {
                name: memory.snapshot_state()
                for name, memory in self.short_term_memories.items()
            },
            "_visual_env_state": self.visual_env.snapshot_state(),
        }
        return snapshot

    def restore_state(self, snapshot: Dict[str, Any]) -> None:
        restored_state = copy.deepcopy(snapshot["_env_state"])
        self.__dict__.update(restored_state)
        srv_mem_snap = snapshot.get("_server_ttt_memory_state")
        if (
            srv_mem_snap is not None
            and getattr(self, "_server_ttt_memory", None) is not None
            and hasattr(self._server_ttt_memory, "restore_state")
        ):
            self._server_ttt_memory.restore_state(srv_mem_snap)
        visual_snapshot = snapshot.get("_visual_env_state")
        if visual_snapshot is not None:
            self.visual_env.restore_state(visual_snapshot)
        for name, memory_snapshot in snapshot.get("_short_term_memory_state", {}).items():
            if name in self.short_term_memories:
                self.short_term_memories[name].restore_state(memory_snapshot)
        self.graph_builder.env = self
        self.observation_manager = self

    def fork(self) -> "LiteRLExploreEnv":
        """Create a lightweight branch env without reading maps or replaying history.

        The visual environment owns robot poses and occupancy maps, so it must
        be forked as well; sharing it would let counterfactual scans leak into
        the live rollout.
        """
        cls = type(self)
        branch = cls.__new__(cls)
        branch.visual_env = self.visual_env.fork()
        for key, value in self.__dict__.items():
            if key in {
                "visual_env",
                "graph_builder",
                "observation_manager",
                "logger",
            }:
                continue
            if key == "_server_ttt_memory":
                branch.__dict__[key] = (
                    value.clone() if value is not None and hasattr(value, "clone") else value
                )
                continue
            try:
                branch.__dict__[key] = copy.deepcopy(value)
            except Exception:
                branch.__dict__[key] = value
        branch.graph_builder = LiteGraphObservationBuilder(branch)
        branch.observation_manager = branch
        branch.logger = self.logger
        branch._latest_observation_events = []
        return branch

    def _apply_packet(self, packet: Dict[str, Any]) -> None:
        self.prev_robot_positions_dict = {name: pos.copy() for name, pos in self.robot_positions_dict.items()}
        self.prev_coverage_rate = float(self.coverage_rate)
        self._last_packet = packet

        # --- Phase 1: Update true state from lite simulation ---
        self.global_map = np.asarray(packet["global"]["occupancy"], dtype=np.int16).copy()
        self.ground_truth_map = self.global_map
        true_coverage = float(packet["global"].get("coverage_rate", 0.0))
        self.time_seconds = float(packet["global"].get("time_s", 0.0))

        for robot_name in self.robot_names:
            agent_obs = packet["agents"][robot_name]
            pose = agent_obs["pose"]
            self.robot_positions_dict[robot_name] = np.array([float(pose[0]), float(pose[1]), float(pose[2])], dtype=np.float32)
            self.robot_local_maps[robot_name] = np.asarray(agent_obs["occupancy"], dtype=np.int16).copy()

        # --- Phase 2: Resource simulation with sub-step QoS aggregation ---
        dt = float(self.visual_env.map_resolution) / 0.5 if not hasattr(self, '_last_update_time') else max(self.time_seconds - getattr(self, '_last_update_time', 0.0), 0.1)
        self._last_update_time = self.time_seconds
        dt = max(dt, 0.1)

        self._prev_power_status = list(self.power_status)
        self._prev_computation_status = list(self.computation_status)

        for i, robot_name in enumerate(self.robot_names):
            pos = self.robot_positions_dict[robot_name]
            prev_pos = self.prev_robot_positions_dict.get(robot_name, pos)
            local_map = self.robot_local_maps.get(robot_name, self.global_map)
            resource_input = build_resource_input_for_robot(
                robot_name=robot_name,
                time_s=self.time_seconds,
                pos=pos,
                prev_pos=prev_pos,
                dt=dt,
                local_map=local_map,
                global_map=self.global_map,
                frontier_count=len(self.frontier_clusters.clusters),
                frontier_cluster_count=len(self.frontier_clusters.clusters),
                active_frontier_count=len(self.selected_frontiers),
                map_resolution=self.visual_env.map_resolution,
                map_origin_xy=self.visual_env.map_origin_xy,
                base_station_xy=self._base_station_xy,
                astar_expanded_nodes=0,
            )
            output = self._resource_engines[robot_name].step(resource_input)

            self.power_status[i] = PowerStatus(
                soc_percent=float(output.battery.soc * 100.0),
                power_consumption_rate=float(output.battery.total_power_w),
                low_battery_warning=bool(output.battery.low_battery),
            )

            self.computation_status[i] = ComputationStatus(
                cpu_usage_percent=float(output.compute.cpu_util * 100.0),
                gpu_usage_percent=-1.0,
                task_load_percent=float(min(output.compute.cpu_util * 100.0, 100.0)),
                current_tasks=min(max(int(len(self.frontier_clusters.clusters) // 5 + 1), 1), 10),
                max_tasks=10,
            )

            # Final-step QoS (from ResourceEngine at final position)
            qos = self._apply_fixed_comm_impairment(output.communication.qos)
            connection_status = 0 if not qos.connected else (2 if qos.quality_level == "good" else 1)
            self.communication_qos[i] = CommunicationQoS(
                latency_ms=float(qos.latency_ms + qos.queue_delay_ms),
                packet_loss_percent=float(qos.loss_rate * 100.0),
                bandwidth_mbps=float(qos.bandwidth_mbps),
                connection_status=int(connection_status),
            )

            # Sub-step QoS aggregation: compute QoS at each scan point along the path
            sub_qos_list = [
                self._apply_fixed_comm_impairment(sub_qos)
                for sub_qos in self._compute_substep_qos(i, robot_name, dt)
            ]
            if sub_qos_list:
                sub_dt = max(float(dt) / max(len(sub_qos_list), 1), 0.01)
                self._comm_substep_metrics[robot_name] = self._aggregate_comm_metrics(sub_qos_list, sub_dt)
            else:
                self._comm_substep_metrics[robot_name] = {
                    "comm_latency_mean": float(qos.latency_ms + qos.queue_delay_ms),
                    "comm_latency_p95": float(qos.latency_ms + qos.queue_delay_ms),
                    "comm_packet_loss_rate": float(qos.loss_rate),
                    "comm_bandwidth_mean": float(qos.bandwidth_mbps),
                    "comm_bandwidth_p10": float(qos.bandwidth_mbps),
                    "comm_bandwidth_min": float(qos.bandwidth_mbps),
                    "comm_queue_delay_mean": float(qos.queue_delay_ms),
                    "comm_queue_delay_p95": float(qos.queue_delay_ms),
                    "comm_blackout_duration": 0.0,
                    "comm_blackout_ratio": 0.0,
                    "sub_step_count": 0,
                }

        self.comm_qos = self.communication_qos

        # Pre-enqueue online RGB-D capture hook (zero extra 1-step staleness):
        # renders & projects each robot's current executed pose BEFORE status packets are packed.
        pre_obs_fn = getattr(self, "_pre_comm_online_observe_fn", None)
        if callable(pre_obs_fn):
            pre_obs_fn()

        if self.simulate_comm_delivery:
            # --- Phase 3: Communication delivery simulation (uplink) ---
            for i, robot_name in enumerate(self.robot_names):
                qos = self.communication_qos[i]
                latency_s = float(qos.latency_ms) / 1000.0
                connection_status = int(getattr(qos, "connection_status", 2))
                loss_rate = float(qos.packet_loss_percent) / 100.0

                # Map update: queue with delay, apply loss probabilistically
                local_map = self.robot_local_maps.get(robot_name)
                if local_map is not None:
                    self._attempt_map_delivery(robot_name, local_map, latency_s, connection_status, loss_rate)

                # Robot status (pose, resource, vision mask, contact events): apply loss + latency
                if connection_status != 0:
                    step_duration = max(float(dt), 0.1)
                    n_status_msgs = max(1, int(step_duration / 0.2))  # 5Hz
                    if self._delivery_window_succeeds(
                        "status", n_status_msgs, loss_rate, connection_status
                    ):
                        if self.live_resource_belief or self.strict_map_delivery:
                            status_msg = self._build_robot_status_message(i, robot_name)
                            self._queue_robot_status(robot_name, status_msg, latency_s, connection_status)
                        else:
                            self._server_prev_robot_positions[robot_name] = self._server_robot_positions[robot_name].copy()
                            self._server_robot_positions[robot_name] = self.robot_positions_dict[robot_name].copy()

            # Apply delivered map updates from previous steps
            self._apply_delivered_messages()
            post_sync_fn = getattr(self, "_post_comm_online_sync_fn", None)
            if callable(post_sync_fn):
                post_sync_fn()

            # --- Phase 4: Build server-side state from delivered data ---
            if self.server_global_map is not None:
                merged = self.server_global_map.copy()
                for name in self.robot_names:
                    srv_map = self._server_maps.get(name)
                    if srv_map is not None:
                        known = srv_map != -1
                        _lf_assign(merged, known, srv_map)  # LITE_LIDAR_FIX v1
                self.server_global_map = merged
            else:
                self.server_global_map = self.global_map.copy()

            # Frontier detection on server map
            self.frontier_clusters = LiteFrontierArray(
                clusters=self._build_server_frontier_clusters()
            )
            self.selected_frontiers = self._select_relevant_frontiers(self.frontier_clusters.clusters)
            self.long_term_memory.update_from_occupancy(
                self.server_global_map,
                grid_to_world=self.visual_env.grid_to_world,
                resolution=self.visual_env.map_resolution,
            )

            # Server coverage from delivered map
            self.coverage_rate = _coverage_rate_against_ground_truth(
                self.server_global_map,
                np.asarray(self.visual_env._gt_map.grid),
            )
        else:
            # No delivery simulation: merge per-robot local maps into server global map
            # (instead of copying full ground truth, which leaks unexplored regions).
            merged = None
            for name in self.robot_names:
                idx = self.robot_names.index(name)
                self._apply_server_robot_status(name, self._build_robot_status_message(idx, name))
                local = self.robot_local_maps.get(name)
                if local is not None:
                    self._server_maps[name] = local.copy()
                    if merged is None:
                        merged = local.copy()
                    else:
                        known = local != -1
                        _lf_assign(merged, known, local)  # LITE_LIDAR_FIX v1
            self.server_global_map = merged if merged is not None else self.global_map.copy()

            self.frontier_clusters = LiteFrontierArray(
                clusters=self._build_server_frontier_clusters()
            )
            self.selected_frontiers = self._select_relevant_frontiers(self.frontier_clusters.clusters)
            self.long_term_memory.update_from_occupancy(
                self.server_global_map,
                grid_to_world=self.visual_env.grid_to_world,
                resolution=self.visual_env.map_resolution,
            )

            self.coverage_rate = _coverage_rate_against_ground_truth(
                self.server_global_map,
                np.asarray(self.visual_env._gt_map.grid),
            )

        self.exploration_time = self.time_seconds

        # --- Phase 5: Frontier delay buffer (uses server frontier data) ---
        self._comm_delay_buffer.append((
            self.time_seconds * 1000.0,
            {
                "global_map": self.server_global_map.copy(),
                "frontier_clusters": list(self.frontier_clusters.clusters),
                "coverage_rate": float(self.coverage_rate),
            },
        ))
        if len(self._comm_delay_buffer) > self._comm_delay_buffer_max:
            self._comm_delay_buffer.pop(0)

        for robot_name in self.robot_names:
            delayed = self.get_delayed_global_state(robot_name)
            if delayed is not None:
                self._delayed_frontiers[robot_name] = delayed.get("frontier_clusters", [])
            else:
                self._delayed_frontiers[robot_name] = []

        self._obs_dict = {name: self.get_local_observation(name) for name in self.robot_names}


    def _compute_substep_qos(
        self,
        robot_idx: int,
        robot_name: str,
        dt: float,
    ) -> list:
        """Compute QoS at each sub-step (scan point) along the A* path."""
        lite_envs = getattr(self.visual_env, "_lite_envs", None)
        if lite_envs is None or robot_idx >= len(lite_envs):
            return []
        poses = getattr(lite_envs[robot_idx], "_intermediate_poses", None)
        if not poses:
            return []
        final_pos = self.robot_positions_dict[robot_name]
        all_poses = list(poses)
        last_pose = (float(final_pos[0]), float(final_pos[1]), float(final_pos[2]) if final_pos.size >= 3 else 0.0)
        if not all_poses or all_poses[-1] != last_pose:
            all_poses.append(last_pose)
        if len(all_poses) <= 1:
            return []
        sub_dt = max(float(dt) / max(len(all_poses), 1), 0.01)
        engine = copy.deepcopy(self._resource_engines[robot_name])
        local_map = self.robot_local_maps.get(robot_name, self.global_map)
        global_map = self.global_map
        map_resolution = self.visual_env.map_resolution
        map_origin_xy = self.visual_env.map_origin_xy
        qos_list = []
        prev_xy = (float(all_poses[0][0]), float(all_poses[0][1]))
        for pose in all_poses:
            pos_arr = np.array([float(pose[0]), float(pose[1]), float(pose[2])], dtype=np.float32)
            prev_arr = np.array([prev_xy[0], prev_xy[1], 0.0], dtype=np.float32)
            resource_input = build_resource_input_for_robot(
                robot_name=robot_name, time_s=self.time_seconds,
                pos=pos_arr, prev_pos=prev_arr, dt=sub_dt,
                local_map=local_map, global_map=global_map,
                frontier_count=len(self.frontier_clusters.clusters),
                frontier_cluster_count=len(self.frontier_clusters.clusters),
                active_frontier_count=len(self.selected_frontiers),
                map_resolution=map_resolution, map_origin_xy=map_origin_xy,
                base_station_xy=self._base_station_xy, astar_expanded_nodes=0,
            )
            output = engine.step(resource_input)
            qos_list.append(output.communication.qos)
            prev_xy = (float(pose[0]), float(pose[1]))
        return qos_list

    @staticmethod
    def _empty_comm_delivery_counters() -> Dict[str, int]:
        return {
            "map_packets_attempted": 0,
            "map_packets_dropped": 0,
            "map_delivery_windows": 0,
            "map_delivery_windows_lost": 0,
            "map_updates_enqueued": 0,
            "map_updates_delivered": 0,
            "status_packets_attempted": 0,
            "status_packets_dropped": 0,
            "status_delivery_windows": 0,
            "status_delivery_windows_lost": 0,
            "status_updates_enqueued": 0,
            "status_updates_delivered": 0,
        }

    def _apply_fixed_comm_impairment(self, qos: QoSState) -> QoSState:
        """Apply exact latency/loss controls after analytic link modeling."""

        if not self._fixed_comm_impairment_enabled:
            return qos
        fixed_latency = self.comm_fixed_latency_ms
        fixed_loss = self.comm_fixed_packet_loss_percent
        return QoSState(
            connected=bool(qos.connected),
            latency_ms=(
                float(qos.latency_ms)
                if fixed_latency is None
                else float(fixed_latency)
            ),
            jitter_ms=(
                float(qos.jitter_ms) if fixed_latency is None else 0.0
            ),
            loss_rate=(
                float(qos.loss_rate)
                if fixed_loss is None
                else float(fixed_loss) / 100.0
            ),
            timeout_rate=float(qos.timeout_rate),
            bandwidth_mbps=float(qos.bandwidth_mbps),
            queue_delay_ms=(
                float(qos.queue_delay_ms) if fixed_latency is None else 0.0
            ),
            quality_level=str(qos.quality_level),
        )

    def _delivery_window_succeeds(
        self,
        kind: str,
        packet_count: int,
        loss_rate: float,
        connection_status: int,
    ) -> bool:
        if kind not in {"map", "status"}:
            raise ValueError(f"unsupported communication message kind: {kind}")
        count = max(int(packet_count), 1)
        loss = float(np.clip(float(loss_rate), 0.0, 1.0))
        self._comm_delivery_counters[f"{kind}_packets_attempted"] += count
        self._comm_delivery_counters[f"{kind}_delivery_windows"] += 1
        if int(connection_status) == 0:
            dropped = count
        elif self._fixed_comm_impairment_enabled:
            # Consume one common-random-number draw per packet even at p=0/1,
            # so paired QoS conditions share the same random stream until their
            # physical trajectories or emission counts genuinely diverge.
            dropped = int(np.count_nonzero(self._rng.random(count) < loss))
        else:
            # Keep the historical one-draw window outcome bit-exact when no
            # stress control is configured. Partial legacy drops were not
            # observable, so only all-lost windows enter the packet counter.
            dropped = count if self._rng.random() < loss**count else 0
        self._comm_delivery_counters[f"{kind}_packets_dropped"] += dropped
        success = dropped < count
        if not success:
            self._comm_delivery_counters[
                f"{kind}_delivery_windows_lost"
            ] += 1
        return success

    def _attempt_map_delivery(
        self, robot_name: str, local_map: np.ndarray,
        latency_s: float, connection_status: int, loss_rate: float = 0.0,
    ) -> None:
        """Compute map delta vs server and queue update for delivery."""
        diff_base = self._sent_maps if self.strict_map_delivery else self._server_maps
        prev_server = diff_base.get(robot_name)
        if prev_server is None:
            prev_server = np.full_like(local_map, -1)
        diff_mask = local_map != prev_server
        n_diff = int(diff_mask.sum())
        if n_diff == 0:
            return
        if connection_status == 0 and not self._fixed_comm_impairment_enabled:
            return
        if self.strict_map_delivery:
            last_attempt = self._last_map_attempt_time.get(robot_name, self.time_seconds - 0.1)
            step_duration = max(float(self.time_seconds - last_attempt), 0.1)
            self._last_map_attempt_time[robot_name] = float(self.time_seconds)
        else:
            step_duration = max(float(self.time_seconds - getattr(self, "_last_update_time", self.time_seconds)), 0.1)
        n_map_msgs = max(1, int(step_duration / 0.5))
        if not self._delivery_window_succeeds(
            "map", n_map_msgs, loss_rate, connection_status
        ):
            return
        n_total = max(int(local_map.size), 1)
        delta_ratio = float(n_diff) / n_total
        if delta_ratio > 0.5:
            payload = local_map.copy()
            diff_mask = None
        else:
            payload = local_map.copy()
            diff_mask = diff_mask.astype(np.int8)
        delivery_time = self.time_seconds + max(float(latency_s), 0.0)
        seq = int(self._map_seq_counter.get(robot_name, 0)) + 1
        self._map_seq_counter[robot_name] = seq
        self._map_update_queue.append((delivery_time, robot_name, payload, diff_mask, seq))
        self._comm_delivery_counters["map_updates_enqueued"] += 1
        if self.strict_map_delivery:
            # Server belief updates only when the packet is delivered
            # (_apply_map_update); remember what was sent for diffing.
            self._sent_maps[robot_name] = local_map.copy()
        else:
            self._server_maps[robot_name] = local_map.copy()

    def _queue_robot_status(
        self, robot_name: str, status_msg: dict,
        latency_s: float, connection_status: int,
    ) -> None:
        """Queue robot status message for delivery."""
        if connection_status == 0:
            return
        delivery_time = self.time_seconds + max(float(latency_s), 0.0)
        self._robot_status_queue.append((delivery_time, {**status_msg, "_robot": robot_name}))
        self._comm_delivery_counters["status_updates_enqueued"] += 1
        if len(self._robot_status_queue) > self._status_queue_max:
            self._robot_status_queue.pop(0)

    def _comm_quality_from_qos(self, robot_idx: int, qos: Any, robot_name: Optional[str] = None) -> float:
        """Return collector-aligned communication quality from QoS/sub-step metrics."""
        if robot_name is None and 0 <= robot_idx < len(self.robot_names):
            robot_name = self.robot_names[robot_idx]
        engine = self._resource_engines.get(robot_name) if robot_name is not None else None
        model = getattr(engine, "comm_qos_model", None)
        metrics = self._comm_substep_metrics.get(robot_name, {}) if robot_name is not None else {}
        agent = {
            "comm_latency_mean": float(metrics.get("comm_latency_mean", getattr(qos, "latency_ms", 0.0))),
            "comm_packet_loss_rate": float(
                metrics.get("comm_packet_loss_rate", float(getattr(qos, "packet_loss_percent", 0.0)) / 100.0)
            ),
            "comm_blackout_ratio": float(metrics.get("comm_blackout_ratio", 0.0)),
        }
        return _comm_quality_from_agent_metrics(
            agent,
            base_latency_ms=float(getattr(model, "base_latency_ms", 8.0)),
            max_latency_ms=float(getattr(model, "max_latency_ms", 400.0)),
            max_packet_loss_rate=float(getattr(model, "max_packet_loss_rate", 0.45)),
        )

    def _build_robot_status_message(self, robot_idx: int, robot_name: str) -> Dict[str, Any]:
        self._sync_server_blind_spot_init(force=False)
        qos = self.communication_qos[robot_idx] if 0 <= robot_idx < len(self.communication_qos) else CommunicationQoS()
        power = self.power_status[robot_idx] if 0 <= robot_idx < len(self.power_status) else PowerStatus()
        comp = self.computation_status[robot_idx] if 0 <= robot_idx < len(self.computation_status) else ComputationStatus()
        metrics = self._comm_substep_metrics.get(robot_name, {})
        comm_latency_mean = float(metrics.get("comm_latency_mean", getattr(qos, "latency_ms", 0.0)))
        comm_packet_loss_rate = float(
            metrics.get("comm_packet_loss_rate", float(getattr(qos, "packet_loss_percent", 0.0)) / 100.0)
        )
        comm_blackout_ratio = float(metrics.get("comm_blackout_ratio", 0.0))
        seq = int(self._status_seq_counter.get(robot_name, 0)) + 1
        self._status_seq_counter[robot_name] = seq

        disabled = False
        camera_seen_copy = None
        contact_events_payload: List[Dict[str, Any]] = []
        lite_envs = list(getattr(self.visual_env, "_lite_envs", ()) or ())
        if 0 <= robot_idx < len(lite_envs):
            bs = getattr(lite_envs[robot_idx], "_blind_spots", None)
            if bs is not None:
                disabled = bool(bs.disabled)
                if bs.camera_seen is not None:
                    camera_seen_copy = bs.camera_seen.copy()
                max_acked = int(self._server_max_contact_seq.get(robot_name, 0))
                for ev in getattr(bs, "contact_events_log", ()):
                    ev_seq = int(ev.get("seq", 0))
                    if ev_seq > max_acked:
                        contact_events_payload.append({
                            "event_id": (str(robot_name), ev_seq),
                            "seq": ev_seq,
                            "xy": tuple(int(v) for v in ev["xy"]),
                            "camera_seen_at_contact": bool(ev.get("camera_seen_at_contact", False)),
                            "mech_col": ev.get("mech_col"),
                            "feature_vec": ev.get("feature_vec"),
                        })

        online_bev_snap = None
        snap_fn = getattr(self, "_robot_online_bev_snapshot_fn", None)
        if callable(snap_fn):
            raw_snap = snap_fn(robot_name)
            online_bev_snap = self._pack_online_bev_snapshot(raw_snap) if isinstance(raw_snap, Mapping) else None

        return {
            "seq": seq,
            "sent_time_s": float(self.time_seconds),
            "pose": self.robot_positions_dict.get(robot_name, np.zeros(3, dtype=np.float32)).copy(),
            "disabled": disabled,
            "camera_seen": camera_seen_copy,
            "online_bev_snapshot": online_bev_snap,
            "contact_events": contact_events_payload,
            "battery_soc": float(getattr(power, "soc_percent", 100.0)),
            "cpu_usage": float(getattr(comp, "cpu_usage_percent", 0.0)),
            "comm_quality": self._comm_quality_from_qos(robot_idx, qos, robot_name=robot_name),
            "moving": float(self._robot_moving_flags.get(robot_name, 0.0)),
            "bandwidth_mbps": float(getattr(qos, "bandwidth_mbps", 100.0)),
            "packet_loss_percent": float(getattr(qos, "packet_loss_percent", 0.0)),
            "comm_latency_ms": float(getattr(qos, "latency_ms", 0.0)),
            "comm_latency_mean": comm_latency_mean,
            "comm_packet_loss_rate": comm_packet_loss_rate,
            "comm_blackout_ratio": comm_blackout_ratio,
        }

    def _apply_server_robot_status(self, robot_name: str, msg: Mapping[str, Any]) -> None:
        self._sync_server_blind_spot_init(force=False)
        msg_seq = msg.get("seq")
        if msg_seq is not None:
            msg_seq = int(msg_seq)
            latest_seq = int(self._server_status_seq.get(robot_name, 0))
            if msg_seq <= latest_seq:
                # Reject stale / out-of-order status message to prevent snapshot rollback.
                return
            self._server_status_seq[robot_name] = msg_seq
        if robot_name in self._server_robot_positions and "pose" in msg:
            self._server_prev_robot_positions[robot_name] = self._server_robot_positions[robot_name].copy()
            self._server_robot_positions[robot_name] = np.asarray(msg["pose"], dtype=np.float32).copy()
            if not hasattr(self, "_server_last_delivery_time_s"):
                self._server_last_delivery_time_s = {}
            self._server_last_delivery_time_s[robot_name] = float(msg.get("sent_time_s", self.time_seconds))
        if "disabled" in msg:
            self._server_robot_disabled[robot_name] = bool(msg["disabled"])
        cam_seen = msg.get("camera_seen")
        if cam_seen is not None:
            cam_arr = np.asarray(cam_seen, dtype=bool)
            prev_cam = self._server_camera_seen.get(robot_name)
            if prev_cam is not None and prev_cam.shape == cam_arr.shape:
                self._server_camera_seen[robot_name] = prev_cam | cam_arr
            else:
                self._server_camera_seen[robot_name] = cam_arr.copy()
        online_bev_snap = msg.get("online_bev_snapshot")
        if isinstance(online_bev_snap, Mapping):
            if not hasattr(self, "_server_online_bev"):
                self._server_online_bev = {}
            self._server_online_bev[robot_name] = self._unpack_online_bev_snapshot(online_bev_snap)
        contact_events = msg.get("contact_events") or ()
        if contact_events:
            delivered_seen = self._server_camera_seen.get(robot_name)
            visual_env = getattr(self, "visual_env", None)
            lite_envs = list(getattr(visual_env, "_lite_envs", ()) or ()) if visual_env is not None else []
            correction = None
            if lite_envs and getattr(lite_envs[0], "_blind_spots", None) is not None:
                correction = lite_envs[0]._blind_spots.static.correction
            for ev in sorted(contact_events, key=lambda item: int(item.get("seq", 0))):
                ev_seq = int(ev.get("seq", 0))
                ev_id = ev.get("event_id", (str(robot_name), ev_seq))
                if ev_id in self._server_contact_applied_ids:
                    continue
                self._server_contact_applied_ids.add(ev_id)
                if ev_seq > int(self._server_max_contact_seq.get(robot_name, 0)):
                    self._server_max_contact_seq[robot_name] = ev_seq
                if self._server_ttt_memory is not None and hasattr(self._server_ttt_memory, "apply_contact_event"):
                    self._server_ttt_memory.apply_contact_event(
                        ev_id,
                        tuple(int(v) for v in ev["xy"]),
                        delivered_seen,
                        correction=correction,
                        mech_col=ev.get("mech_col"),
                        feature_vec=ev.get("feature_vec"),
                    )
                if _os.environ.get("V13_BAYES_INTERVENTION", "0") == "1" and not getattr(self._server_ttt_memory, "prior_only", False):
                    if not hasattr(self, "_contact_relay_queue"):
                        self._contact_relay_queue = []
                    for peer_idx, peer_name in enumerate(self.robot_names):
                        if peer_name == robot_name:
                            continue
                        dl_latency_s = 0.0
                        dl_ok = True
                        if self.simulate_comm_delivery:
                            if self.comm_fixed_latency_ms is not None:
                                dl_latency_s = float(self.comm_fixed_latency_ms) / 1000.0
                            elif 0 <= peer_idx < len(self.communication_qos):
                                dl_latency_s = float(getattr(self.communication_qos[peer_idx], "latency_ms", 0.0)) / 1000.0
                            if self.comm_fixed_packet_loss_percent is not None:
                                dl_loss = float(self.comm_fixed_packet_loss_percent) / 100.0
                            elif 0 <= peer_idx < len(self.communication_qos):
                                dl_loss = float(getattr(self.communication_qos[peer_idx], "packet_loss_percent", 0.0)) / 100.0
                            else:
                                dl_loss = 0.0
                            if dl_loss >= 1.0:
                                dl_ok = False
                            elif dl_loss > 0.0:
                                dl_ok = bool(float(self._rng.random()) >= dl_loss)
                        if dl_ok:
                            self._contact_relay_queue.append((
                                float(self.time_seconds) + dl_latency_s,
                                peer_name,
                                ev_id,
                                tuple(int(v) for v in ev["xy"]),
                                ev.get("mech_col"),
                                ev.get("feature_vec"),
                                correction,
                            ))
        if robot_name in self._server_resource_state:
            next_state = {
                "battery_soc": float(msg.get("battery_soc", 100.0)),
                "cpu_usage": float(msg.get("cpu_usage", 0.0)),
                "comm_quality": float(msg.get("comm_quality", 1.0)),
                "moving": float(msg.get("moving", 0.0)),
            }
            for key in (
                "bandwidth_mbps",
                "packet_loss_percent",
                "comm_latency_ms",
                "comm_latency_mean",
                "comm_packet_loss_rate",
                "comm_blackout_ratio",
            ):
                if key in msg:
                    next_state[key] = float(msg.get(key, 0.0))
            self._server_resource_state[robot_name] = next_state

    def _apply_delivered_messages(self) -> None:
        """Apply all messages whose delivery time has arrived in delivery/sequence order."""
        t = float(self.time_seconds)
        due_maps = []
        still_pending = []
        for item in self._map_update_queue:
            if len(item) >= 5:
                delivery_time, robot_name, payload, diff_mask, seq = item[:5]
            else:
                delivery_time, robot_name, payload, diff_mask = item[:4]
                seq = None
            if t >= delivery_time:
                due_maps.append((delivery_time, 0 if seq is None else int(seq), robot_name, payload, diff_mask, seq))
            else:
                still_pending.append(item)
        due_maps.sort(key=lambda x: (x[0], x[1]))
        for _, _, robot_name, payload, diff_mask, seq in due_maps:
            self._apply_map_update(robot_name, payload, diff_mask, seq=seq)
            self._comm_delivery_counters["map_updates_delivered"] += 1
        self._map_update_queue = still_pending

        self._server_resource_state_prev = {name: dict(vals) for name, vals in self._server_resource_state.items()}
        due_status = []
        still_pending_status = []
        for delivery_time, msg in self._robot_status_queue:
            if t >= delivery_time:
                due_status.append((delivery_time, int(msg.get("seq", 0)), msg))
            else:
                still_pending_status.append((delivery_time, msg))
        due_status.sort(key=lambda x: (x[0], x[1]))
        for _, _, msg in due_status:
            robot_name = msg.get("_robot", "")
            self._apply_server_robot_status(robot_name, msg)
            self._comm_delivery_counters["status_updates_delivered"] += 1
        self._robot_status_queue = still_pending_status

        # Causal downlink relay of server-delivered blind-spot contacts to teammates
        relay_q = getattr(self, "_contact_relay_queue", None)
        if relay_q:
            due_relays = []
            still_pending_relays = []
            for item in relay_q:
                if t >= float(item[0]):
                    due_relays.append(item)
                else:
                    still_pending_relays.append(item)
            self._contact_relay_queue = still_pending_relays
            if due_relays:
                visual_env = getattr(self, "visual_env", None)
                lite_envs = list(getattr(visual_env, "_lite_envs", ()) or ()) if visual_env is not None else []
                name_to_le = {name: le for name, le in zip(self.robot_names, lite_envs)}
                for _, peer_name, ev_id, xy, mech_col, feat_vec, correction in due_relays:
                    le = name_to_le.get(peer_name)
                    bs = getattr(le, "_blind_spots", None) if le is not None else None
                    if bs is not None and bs.ttt_memory is not None and hasattr(bs.ttt_memory, "apply_contact_event"):
                        bs.ttt_memory.apply_contact_event(
                            ev_id,
                            xy,
                            bs.camera_seen,
                            correction=correction,
                            mech_col=mech_col,
                            feature_vec=feat_vec,
                        )

    def _apply_map_update(
        self,
        robot_name: str,
        payload: np.ndarray,
        diff_mask=None,
        *,
        seq: Optional[int] = None,
    ) -> None:
        """Apply a delivered map update to the server global map using per-cell seq versioning."""
        if diff_mask is not None:
            update_mask = np.asarray(diff_mask, dtype=bool)
        else:
            update_mask = payload != -1

        if seq is not None:
            pkt_seq = int(seq)
            latest_seq = int(self._server_map_seq.get(robot_name, 0))
            if pkt_seq > latest_seq:
                self._server_map_seq[robot_name] = pkt_seq
            if not hasattr(self, "_server_map_cell_seq"):
                self._server_map_cell_seq = {}
            cell_seq = self._server_map_cell_seq.get(robot_name)
            if cell_seq is None or cell_seq.shape != payload.shape:
                cell_seq = np.full(payload.shape, -1, dtype=np.int32)
                self._server_map_cell_seq[robot_name] = cell_seq
            fresh_mask = update_mask & (pkt_seq > cell_seq)
            if not np.any(fresh_mask):
                return
            cell_seq[fresh_mask] = pkt_seq
        else:
            fresh_mask = update_mask
            if not np.any(fresh_mask):
                return

        if hasattr(self, "_lookahead_cache"):
            self._lookahead_cache.clear()

        if self.strict_map_delivery:
            prev = self._server_maps.get(robot_name)
            if prev is None or prev.shape != payload.shape:
                prev = np.full_like(payload, -1)
                self._server_maps[robot_name] = prev
            prev[fresh_mask] = payload[fresh_mask]
        if self.server_global_map is None:
            self.server_global_map = np.full_like(payload, -1)
            _lf_assign(self.server_global_map, fresh_mask, payload)  # LITE_LIDAR_FIX v1
            return
        if payload.shape != self.server_global_map.shape:
            return
        _lf_assign(self.server_global_map, fresh_mask, payload)  # LITE_LIDAR_FIX v1

    def _build_server_frontier_clusters(self) -> list:
        """Run frontier detection on the server's global map."""
        if self.server_global_map is None:
            return []
        frontier_dicts = self.visual_env._build_global_frontier_clusters(self.server_global_map)
        clusters = [self._frontier_from_payload(d) for d in frontier_dicts]
        self._purge_frontier_failure_cooldowns()
        # Keep candidates visible to the team. Cooldown is robot-specific and
        # is applied in get_action_masks(), because another robot may approach
        # the same physical opening from a reachable side.
        return clusters

    def _purge_frontier_failure_cooldowns(self) -> None:
        self._frontier_failure_cooldowns = [
            item
            for item in self._frontier_failure_cooldowns
            if int(item["expires_step"]) > int(self._step_count)
        ]

    def _frontier_is_execution_cooled(
        self,
        cluster: Any,
        *,
        robot_name: Optional[str] = None,
    ) -> bool:
        centroid = np.asarray(
            [float(cluster.centroid.x), float(cluster.centroid.y)],
            dtype=np.float32,
        )
        return any(
            (
                robot_name is None
                or str(item.get("robot_name", "")) == str(robot_name)
            )
            and float(np.linalg.norm(centroid - np.asarray(item["xy"])))
            <= float(item["radius_m"])
            for item in getattr(self, "_frontier_failure_cooldowns", ())
        )

    def _register_frontier_execution_failures(
        self,
        infos_by_robot: Mapping[str, Mapping[str, Any]],
        targets_by_robot: Mapping[str, Any],
    ) -> None:
        if self.frontier_failure_cooldown_updates <= 0:
            return
        self._purge_frontier_failure_cooldowns()
        for robot_name, info in infos_by_robot.items():
            if info.get("planning_reachable") is not False:
                continue
            target = targets_by_robot.get(robot_name)
            if target is None:
                continue
            xy = np.asarray(target, dtype=np.float32).reshape(-1)
            if xy.size < 2 or not np.isfinite(xy[:2]).all():
                continue
            expires_step = (
                int(self._step_count)
                + int(self.frontier_failure_cooldown_updates)
                + 1
            )
            merged = False
            for item in self._frontier_failure_cooldowns:
                if (
                    float(np.linalg.norm(np.asarray(item["xy"]) - xy[:2]))
                    <= self.frontier_failure_cooldown_radius_m
                ):
                    item["expires_step"] = max(
                        int(item["expires_step"]), expires_step
                    )
                    item["failure_count"] = int(item.get("failure_count", 1)) + 1
                    merged = True
                    break
            if not merged:
                self._frontier_failure_cooldowns.append(
                    {
                        "xy": xy[:2].copy(),
                        "radius_m": self.frontier_failure_cooldown_radius_m,
                        "expires_step": expires_step,
                        "reason": str(
                            info.get("planning_failure_reason")
                            or "hidden_navigation_unreachable"
                        ),
                        "robot_name": str(robot_name),
                        "failure_count": 1,
                    }
                )
            self._frontier_failure_cooldown_events += 1
            if isinstance(info, dict):
                info["frontier_cooldown_registered"] = True
                info["frontier_cooldown_expires_step"] = expires_step


    def get_delayed_global_state(self, robot_name: str) -> Optional[Dict[str, Any]]:
        """Get the global state as perceived by *robot_name*, filtered by comm quality."""
        idx = self.robot_names.index(robot_name) if robot_name in self.robot_names else -1
        if idx < 0 or idx >= len(self.communication_qos):
            return self._last_received_state.get(robot_name)
        qos = self.communication_qos[idx]
        connection_status = int(getattr(qos, "connection_status", 2))
        if connection_status == 0:
            return self._last_received_state.get(robot_name)
        if self.comm_fixed_latency_ms is not None:
            latency_ms = float(getattr(qos, "latency_ms", 0.0))
        elif connection_status == 1:
            latency_ms = max(float(getattr(qos, "latency_ms", 0.0)), 400.0)
        else:
            latency_ms = float(getattr(qos, "latency_ms", 0.0))
        if latency_ms < 5.0 or not self._comm_delay_buffer:
            result = {"global_map": self.global_map, "frontier_clusters": list(self.frontier_clusters.clusters), "coverage_rate": float(self.coverage_rate)}
            self._last_received_state[robot_name] = result
            return result
        current_time_ms = self.time_seconds * 1000.0
        target_time_ms = current_time_ms - latency_ms
        best = None
        best_dt = float("inf")
        for ts, state in self._comm_delay_buffer:
            dt_val = abs(ts - target_time_ms)
            if dt_val < best_dt:
                best_dt = dt_val
                best = state
        if best is not None:
            self._last_received_state[robot_name] = best
        return best

    def _update_short_term_memories_for_targets(self, target_map, selected_clusters):
        for robot_name, target in target_map.items():
            robot_pos = self.get_central_robot_pose(robot_name)
            if robot_pos is None:
                continue
            if target is None:
                self.short_term_memories[robot_name].update(robot_pos, None)
                continue
            cluster = selected_clusters.get(robot_name)
            if cluster is None:
                target_feature = np.array([float(target[0]), float(target[1]), 0.0, 0.5, 0.0, 0.0], dtype=np.float32)
            else:
                target_feature = np.array([float(target[0]), float(target[1]), float(cluster.info_gain), float(cluster.structure_coefficient), float(cluster.hazard_coefficient), float(cluster.objective_coefficient)], dtype=np.float32)
            self.short_term_memories[robot_name].update(robot_pos, target_feature)

    def _step_with_targets(
        self,
        target_map,
        *,
        selected_clusters,
        manual_override_robots=None,
        rejected_targets=None,
    ):
        rejected_targets = dict(rejected_targets or {})
        filtered_target_map = {}
        for robot_name, target in target_map.items():
            idx = self.robot_names.index(robot_name) if robot_name in self.robot_names else -1
            if idx >= 0 and idx < len(self.power_status):
                soc = getattr(self.power_status[idx], "soc_percent", 100.0)
                if soc <= 0.0:
                    filtered_target_map[robot_name] = None
                    continue
            filtered_target_map[robot_name] = target
        step_budgets, replan_meta = self._build_step_budgets(filtered_target_map)
        packet, rewards, dones, infos = self.visual_env.step_positions(
            filtered_target_map,
            step_budgets_by_robot=step_budgets,
            planning_belief_grid=(
                self.server_global_map
                if self.team_belief_planning
                and self.server_global_map is not None
                else None
            ),
        )
        infos = self._attach_replan_step_info(infos, replan_meta)
        self._register_frontier_execution_failures(infos, filtered_target_map)
        for robot_name, rejected_target in rejected_targets.items():
            robot_info = dict(infos.get(robot_name, {}))
            robot_info.update(
                {
                    "reason": "stale_frontier",
                    "stale_frontier": True,
                    "rejected_target": tuple(float(v) for v in rejected_target),
                }
            )
            infos[robot_name] = robot_info
        self._step_count += 1
        self._latest_observation_events = (
            self.visual_env.observation_events_for_step(self._step_count)
        )
        if getattr(self, '_lightweight_branch', False):
            # Lightweight branch: skip resource simulation, comm QoS, sub-step
            # aggregation, and memory updates. Still update positions, frontiers,
            # topology, and coverage so eval labels stay accurate.
            self.prev_robot_positions_dict = {n: p.copy() for n, p in self.robot_positions_dict.items()}
            self.prev_coverage_rate = float(self.coverage_rate)
            self._last_packet = packet
            self.global_map = np.asarray(packet["global"]["occupancy"], dtype=np.int16).copy()
            self.time_seconds = float(packet["global"].get("time_s", 0.0))
            for robot_name in self.robot_names:
                pose = packet["agents"][robot_name]["pose"]
                self.robot_positions_dict[robot_name] = np.array([float(pose[0]), float(pose[1]), float(pose[2])], dtype=np.float32)
                self.robot_local_maps[robot_name] = np.asarray(packet["agents"][robot_name]["occupancy"], dtype=np.int16).copy()
            # Update server global map from local maps (per-robot merge)
            merged = None
            for name in self.robot_names:
                local = self.robot_local_maps.get(name)
                if local is not None:
                    if merged is None:
                        merged = local.copy()
                    else:
                        known = local != -1
                        _lf_assign(merged, known, local)  # LITE_LIDAR_FIX v1
            self.server_global_map = merged if merged is not None else self.global_map.copy()
            # Rebuild frontiers and topology for accurate labels
            self.frontier_clusters = LiteFrontierArray(clusters=self._build_server_frontier_clusters())
            self.selected_frontiers = self._select_relevant_frontiers(self.frontier_clusters.clusters)
            self.long_term_memory.update_from_occupancy(self.server_global_map, grid_to_world=self.visual_env.grid_to_world, resolution=self.visual_env.map_resolution)
            self.coverage_rate = _coverage_rate_against_ground_truth(
                self.server_global_map,
                np.asarray(self.visual_env._gt_map.grid),
            )
            self._update_path_metrics(infos)
            self._update_short_term_memories_for_targets(filtered_target_map, selected_clusters)
            self._update_action_state_for_targets(filtered_target_map, selected_clusters, rewards)
        else:
            self._update_path_metrics(infos)
            self._apply_packet(packet)
            self._update_short_term_memories_for_targets(filtered_target_map, selected_clusters)
            self._update_action_state_for_targets(filtered_target_map, selected_clusters, rewards)
        done = bool(any(dones.values())) or self._compute_done()
        info = self._build_step_info(selected_clusters, rewards, infos, done, manual_override_robots=sorted(manual_override_robots) if manual_override_robots else None)
        info["rejected_targets"] = dict(rejected_targets)
        return self.get_observations(), rewards, done, info

    def _build_ctde_packet(self, robot_id, frontier_index, rewards, infos_by_robot, done, raw_packet):
        history_steps = {name: np.asarray(self.short_term_memories[name].get_memory()[0], dtype=np.float32).reshape(-1, 2) for name in self.robot_names}
        history_targets = {name: np.asarray(self.short_term_memories[name].get_memory()[1], dtype=np.float32).reshape(-1, 6) for name in self.robot_names}
        visited_nodes = self.long_term_memory.get_memory()
        visited = np.asarray([[float(n["pos"][0]), float(n["pos"][1]), float(n["known_ratio"]), float(n["free_ratio"])] for n in visited_nodes], dtype=np.float32).reshape(-1, 4)
        try:
            graph_data = self.build_graph_observation()
        except RuntimeError:
            graph_data = None
        return {"active_robot": robot_id, "frontier_index": int(frontier_index), "actor_obs": self.get_local_observation(robot_id).copy(), "joint_obs": self.get_observations(), "obs_dict": self.get_observations(), "graph_data": graph_data, "global_features": np.array([float(self.coverage_rate), float(np.clip(self._step_count / max(self._max_steps, 1), 0.0, 1.0))], dtype=np.float32), "action_masks": self.get_action_masks(), "frontiers": [self._frontier_to_dict(c) for c in self.selected_frontiers], "selected_frontiers": [self._frontier_to_dict(c) for c in self.selected_frontiers], "global_frontiers": [self._frontier_to_dict(c) for c in self.frontier_clusters.clusters], "global_occupancy": np.asarray(self.global_map, dtype=np.int16).copy() if self.global_map is not None else None, "history_step": history_steps, "history_target": history_targets, "visited": visited, "rewards": dict(rewards), "reward": float(rewards.get(robot_id, 0.0)), "done": bool(done), "info": self._build_step_info({name: self._cluster_from_assignment(self.last_cluster_assignments[name]) for name in self.robot_names}, rewards, infos_by_robot, done), "raw_env": raw_packet}

    @staticmethod
    def _cluster_distance_to_target(cluster, x, y):
        points = getattr(cluster, "frontier_points", None) or ()
        if points:
            return min(
                float(
                    np.hypot(
                        float(point.x) - float(x),
                        float(point.y) - float(y),
                    )
                )
                for point in points
            )
        return float(
            np.hypot(
                float(cluster.centroid.x) - float(x),
                float(cluster.centroid.y) - float(y),
            )
        )

    def _cluster_for_target_xy(
        self,
        x,
        y,
        *,
        max_distance_m=0.75,
        clusters=None,
    ):
        candidates = self.selected_frontiers if clusters is None else list(clusters)
        if not candidates:
            return None
        best_cluster = None
        best_distance = float("inf")
        for cluster in candidates:
            dist = self._cluster_distance_to_target(cluster, x, y)
            if dist < best_distance:
                best_distance = dist
                best_cluster = cluster
        if best_cluster is None or best_distance > float(max_distance_m):
            return None
        return best_cluster

    @property
    def map_cell_area_m2(self) -> float:
        """Area of one occupancy-grid cell in square meters."""
        resolution = float(self.visual_env.map_resolution)
        return resolution * resolution

    def frontier_pocket_cells(self, target_xy, *, max_distance_m: float = 0.75) -> Optional[np.ndarray]:
        """Grid cells of the unknown pocket behind the frontier nearest target_xy.

        The pocket is extracted from ``server_global_map`` -- the belief map
        that defined the frontier -- as the connected unknown region adjacent
        to the cluster's frontier cells. Returns an (K, 2) int array of (x, y)
        cells, or None when no frontier matches within ``max_distance_m`` or
        the belief map is unavailable.
        """
        from st_entrygraph_lite.frontier import unknown_pocket_cells

        if self.server_global_map is None:
            return None
        cluster = self._cluster_for_target_xy(
            float(target_xy[0]),
            float(target_xy[1]),
            max_distance_m=max_distance_m,
            clusters=getattr(self.frontier_clusters, "clusters", ()),
        )
        if cluster is None or not cluster.frontier_points:
            return None
        seed_cells = np.asarray(
            [self.visual_env.world_to_grid(float(p.x), float(p.y)) for p in cluster.frontier_points],
            dtype=np.int64,
        )
        grid = np.asarray(self.server_global_map)
        h, w = grid.shape
        in_bounds = (seed_cells[:, 0] >= 0) & (seed_cells[:, 0] < w) & (seed_cells[:, 1] >= 0) & (seed_cells[:, 1] < h)
        seed_cells = seed_cells[in_bounds]
        if seed_cells.size == 0:
            return None
        return unknown_pocket_cells(grid, seed_cells)

    def pocket_known_count(self, cells) -> int:
        """How many of the given (x, y) grid cells are known on the REAL merged map.

        Uses ``global_map`` (the union of what robots actually observed), not
        the delayed server belief, so before/after diffs measure real
        unknown-to-known conversion regardless of comm delivery.
        """
        from st_entrygraph_lite.frontier import count_known_cells

        if self.global_map is None or cells is None:
            return 0
        return count_known_cells(np.asarray(self.global_map), cells)

    def _resolve_action_clusters(self, actions):
        selected = {}
        frontier_count = len(self.selected_frontiers)
        for robot_name in self.robot_names:
            action = actions.get(robot_name)
            if action is None or frontier_count == 0:
                selected[robot_name] = None
                continue
            if isinstance(action, np.ndarray):
                idx = int(np.argmax(action[:frontier_count])) if action.size > 0 else -1
            elif isinstance(action, (list, tuple)):
                arr = np.asarray(action)
                idx = int(np.argmax(arr[:frontier_count])) if arr.size > 0 else -1
            else:
                idx = int(action)
            selected[robot_name] = self._cluster_from_selected_index(idx)
        return selected

    def _update_action_state_for_targets(self, target_map, selected_clusters, rewards):
        for robot_name, target in target_map.items():
            if target is None:
                self.last_cluster_assignments[robot_name] = -1
                self.last_goal_positions[robot_name] = None
                continue
            cluster = selected_clusters.get(robot_name)
            self.last_cluster_assignments[robot_name] = -1 if cluster is None else int(cluster.id)
            self.last_goal_positions[robot_name] = np.array([float(target[0]), float(target[1])], dtype=np.float32)
        _ = rewards



    def _cluster_from_selected_index(self, frontier_index: int) -> Optional[LiteFrontierCluster]:
        if not (0 <= int(frontier_index) < len(self.selected_frontiers)):
            return None
        return self.selected_frontiers[int(frontier_index)]

    def _cluster_from_assignment(self, cluster_id: int) -> Optional[LiteFrontierCluster]:
        if cluster_id < 0:
            return None
        for cluster in self.selected_frontiers:
            if int(cluster.id) == int(cluster_id):
                return cluster
        return None

    def _frontier_from_payload(self, payload: Mapping[str, Any]) -> LiteFrontierCluster:
        centroid = payload.get("centroid", (0.0, 0.0, 0.0))
        points = [LitePoint(float(p[0]), float(p[1]), float(p[2])) for p in payload.get("frontier_points", [])]
        pocket_area_m2 = payload.get("pocket_area_m2", None)
        return LiteFrontierCluster(
            id=int(payload.get("id", 0)),
            centroid=LitePoint(float(centroid[0]), float(centroid[1]), float(centroid[2])),
            size=int(payload.get("size", len(points))),
            info_gain=float(payload.get("info_gain", 0.0)),
            structure_coefficient=float(payload.get("structure_coefficient", 0.5)),
            hazard_coefficient=float(payload.get("hazard_coefficient", 0.0)),
            objective_coefficient=float(payload.get("objective_coefficient", 0.0)),
            associated_semantic_id=int(payload.get("associated_semantic_id", 0)),
            associated_semantic_name=str(payload.get("associated_semantic_name", "")),
            associated_semantic_category=str(payload.get("associated_semantic_category", "")),
            frontier_points=points,
            pocket_area_m2=None if pocket_area_m2 is None else float(pocket_area_m2),
        )

    @staticmethod
    def _frontier_to_dict(cluster: LiteFrontierCluster) -> Dict[str, Any]:
        payload = {
            "id": int(cluster.id),
            "centroid": (float(cluster.centroid.x), float(cluster.centroid.y), float(cluster.centroid.z)),
            "size": int(cluster.size),
            "info_gain": float(cluster.info_gain),
            "structure_coefficient": float(cluster.structure_coefficient),
            "hazard_coefficient": float(cluster.hazard_coefficient),
            "objective_coefficient": float(cluster.objective_coefficient),
            "associated_semantic_id": int(cluster.associated_semantic_id),
            "associated_semantic_name": str(cluster.associated_semantic_name),
            "associated_semantic_category": str(cluster.associated_semantic_category),
        }
        pocket_area_m2 = getattr(cluster, "pocket_area_m2", None)
        if pocket_area_m2 is not None:
            # Additive optional field: only present when the pocket feature is
            # enabled so legacy payload dicts stay byte-identical.
            payload["pocket_area_m2"] = float(pocket_area_m2)
        return payload




    def _select_relevant_frontiers(self, clusters):
        if len(clusters) <= self.max_frontiers:
            return list(sorted(clusters, key=lambda cluster: int(cluster.id)))
        selected_ids = set()
        ordered = []
        # Keep every still-live physical target in the model view before the
        # proximity top-k.  Otherwise a harmless ranking change is mistaken
        # for frontier disappearance by the execution lifecycle.
        for robot_name in self.robot_names:
            target = self.last_goal_positions.get(robot_name)
            if target is None or len(ordered) >= self.max_frontiers:
                continue
            cluster = self._cluster_for_target_xy(
                float(target[0]),
                float(target[1]),
                clusters=clusters,
            )
            if cluster is None or int(cluster.id) in selected_ids:
                continue
            selected_ids.add(int(cluster.id))
            ordered.append(cluster)

        proximity_ids = set()
        for robot_name in self.robot_names:
            robot_pos = self.get_central_robot_pose(robot_name)[:2]
            distances = sorted(((int(c.id), float(np.linalg.norm(robot_pos - np.array([c.centroid.x, c.centroid.y], dtype=np.float32)))) for c in clusters), key=lambda item: item[1])
            for cluster_id, _ in distances[: self.per_robot_frontiers]:
                proximity_ids.add(cluster_id)
        by_avg_distance = sorted(((int(c.id), float(np.mean([np.linalg.norm(self.get_central_robot_pose(name)[:2] - np.array([c.centroid.x, c.centroid.y], dtype=np.float32)) for name in self.robot_names])), c) for c in clusters), key=lambda item: item[1])
        for cluster_id, _, cluster in by_avg_distance:
            if cluster_id in proximity_ids and cluster_id not in selected_ids:
                ordered.append(cluster)
                selected_ids.add(cluster_id)
            if len(ordered) >= self.max_frontiers:
                return ordered
        for _, _, cluster in by_avg_distance:
            if int(cluster.id) not in selected_ids:
                ordered.append(cluster)
                selected_ids.add(int(cluster.id))
            if len(ordered) >= self.max_frontiers:
                break
        return ordered

    def _update_short_term_memories(self, selected_clusters):
        for robot_name, cluster in selected_clusters.items():
            robot_pos = self.get_central_robot_pose(robot_name)
            if robot_pos is None:
                continue
            if cluster is None:
                self.short_term_memories[robot_name].update(robot_pos, None)
                continue
            target_feature = np.array([float(cluster.centroid.x), float(cluster.centroid.y), float(cluster.info_gain), float(cluster.structure_coefficient), float(cluster.hazard_coefficient), float(cluster.objective_coefficient)], dtype=np.float32)
            self.short_term_memories[robot_name].update(robot_pos, target_feature)

    def _update_action_state(self, selected_clusters, rewards):
        for robot_name, cluster in selected_clusters.items():
            if cluster is None:
                self.last_cluster_assignments[robot_name] = -1
                self.last_goal_positions[robot_name] = None
                continue
            self.last_cluster_assignments[robot_name] = int(cluster.id)
            self.last_goal_positions[robot_name] = np.array([cluster.centroid.x, cluster.centroid.y], dtype=np.float32)
        _ = rewards

    def _local_coverage_ratio(self, robot_name):
        if self._use_delivered_central_state() and robot_name in getattr(self, "_server_maps", {}):
            grid = self._server_maps.get(robot_name)
        else:
            grid = self.robot_local_maps.get(robot_name)
        if grid is None or grid.size == 0:
            return 0.0
        return float(np.count_nonzero(grid != -1) / max(grid.size, 1))

    def _compute_done(self):
        if self._step_count >= self._max_steps:
            return True
        if self.coverage_rate >= self.coverage_stop_threshold:
            return True
        return len(self.frontier_clusters.clusters) == 0

    def _build_step_info(self, selected_clusters, rewards, infos_by_robot, done, *, manual_override_robots=None):
        cluster_assignments = {n: -1 if c is None else int(c.id) for n, c in selected_clusters.items()}
        info = {"coverage_rate": float(self.coverage_rate), "time_seconds": float(self.time_seconds), "path_length_meters": float(self.path_length_meters), "num_frontiers": int(len(self.frontier_clusters.clusters)), "cluster_assignments": cluster_assignments, "rewards": dict(rewards), "infos_by_robot": dict(infos_by_robot), "done": bool(done), "manual_override_robots": list(manual_override_robots or [])}
        info["observation_event_contract"] = {
            "schema": "lite_grid_scan_cells.v1",
            "scope": "evaluator_only_reset_and_execution_outcome",
            "cell_order": "row_col",
            "macro_step_dedup_key": "robot_id,step,cell",
            "model_input": False,
            "enabled": bool(
                self.visual_env.observation_event_recording_enabled
            ),
        }
        info["observation_events"] = self.get_last_observation_events()
        if getattr(self.visual_env, "planner_map_source", "ground_truth") == "belief_free":
            info["planner_contract"] = dict(self.visual_env.planner_contract)
        self._purge_frontier_failure_cooldowns()
        info["frontier_failure_cooldown"] = {
            "enabled": bool(self.frontier_failure_cooldown_updates > 0),
            "updates": int(self.frontier_failure_cooldown_updates),
            "radius_m": float(self.frontier_failure_cooldown_radius_m),
            "active": int(len(self._frontier_failure_cooldowns)),
            "events": int(self._frontier_failure_cooldown_events),
        }
        return info

    def _build_step_budgets(self, target_map):
        base_step_budget_m = getattr(self.visual_env, "base_step_distance_m", None)
        replan_meta = {}
        step_budgets = {}
        for robot_name in self.robot_names:
            target = target_map.get(robot_name)
            prev_goal = self.last_goal_positions.get(robot_name)
            target_changed = bool(target is not None and prev_goal is not None and not _goal_positions_equal(prev_goal, target, tolerance_m=self.target_match_tolerance_m))
            effective_step_budget_m = _compute_effective_step_budget_m(base_step_budget_m, target_changed=target_changed, replan_cost_m=self.target_switch_replan_distance_m)
            step_budgets[robot_name] = effective_step_budget_m
            base_budget = 0.0 if base_step_budget_m is None else float(base_step_budget_m)
            effective_budget = base_budget if effective_step_budget_m is None else float(effective_step_budget_m)
            replan_budget_cost_m = float(max(0.0, base_budget - effective_budget)) if target_changed else 0.0
            replan_meta[robot_name] = {"target_changed": target_changed, "base_step_budget_m": base_budget, "effective_step_budget_m": effective_budget, "replan_budget_cost_m": replan_budget_cost_m, "replan_motion_loss_m": replan_budget_cost_m}
        return step_budgets, replan_meta

    def execution_horizon_provenance(
        self,
        repeat_count: int,
        *,
        declared_execution_horizon_m: Optional[float] = None,
        scan_spacing_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Forward the visual environment's authoritative motion-cap record."""
        return self.visual_env.execution_horizon_provenance(
            repeat_count,
            declared_execution_horizon_m=declared_execution_horizon_m,
            scan_spacing_m=scan_spacing_m,
        )



    def _attach_replan_step_info(self, infos_by_robot, replan_meta):
        enriched = {}
        for robot_name, info in infos_by_robot.items():
            merged = dict(info)
            merged.update(replan_meta.get(robot_name, {}))
            enriched[robot_name] = merged
        return enriched



    def _update_path_metrics(self, infos_by_robot):
        moved_flags = {name: 0.0 for name in self.robot_names}
        for robot_name, info in infos_by_robot.items():
            attempt = info.get("attempt") if isinstance(info, Mapping) else None
            if attempt is None:
                continue
            path_len = float(getattr(attempt, "path_length_m", 0.0))
            self.path_length_meters += path_len
            self.robot_path_length_meters[robot_name] = float(self.robot_path_length_meters.get(robot_name, 0.0) + path_len)
            moved_flags[robot_name] = 1.0 if path_len > 1e-6 else 0.0
        self.path_length = self.path_length_meters
        self._robot_moving_flags = moved_flags


    @staticmethod
    def _aggregate_comm_metrics(qos_list, sub_dt):
        if not qos_list:
            return {"comm_latency_mean": 0.0, "comm_latency_p95": 0.0, "comm_packet_loss_rate": 0.0, "comm_bandwidth_mean": 0.0, "comm_bandwidth_p10": 0.0, "comm_bandwidth_min": 0.0, "comm_queue_delay_mean": 0.0, "comm_queue_delay_p95": 0.0, "comm_blackout_duration": 0.0, "comm_blackout_ratio": 0.0, "sub_step_count": 0}
        latencies = [float(q.latency_ms + q.queue_delay_ms) for q in qos_list]
        losses = [float(q.loss_rate) for q in qos_list]
        bws = [float(q.bandwidth_mbps) for q in qos_list]
        q_delays = [float(q.queue_delay_ms) for q in qos_list]
        connected = [bool(q.connected) for q in qos_list]
        sorted_lat = sorted(latencies); sorted_bw = sorted(bws); sorted_qd = sorted(q_delays)
        n = len(qos_list)
        blackout_count = sum(1 for c in connected if not c)
        def _pct(vals, p): idx = max(int(len(vals) * p), 0); return float(vals[min(idx, len(vals)-1)])
        return {"comm_latency_mean": float(sum(latencies)/n), "comm_latency_p95": _pct(sorted_lat, 0.95), "comm_packet_loss_rate": float(sum(losses)/n), "comm_bandwidth_mean": float(sum(bws)/n), "comm_bandwidth_p10": _pct(sorted_bw, 0.10), "comm_bandwidth_min": float(sorted_bw[0]), "comm_queue_delay_mean": float(sum(q_delays)/n), "comm_queue_delay_p95": _pct(sorted_qd, 0.95), "comm_blackout_duration": float(blackout_count * sub_dt), "comm_blackout_ratio": float(blackout_count / n), "sub_step_count": n}

def make_lite_rl_explore_env(
    visual_env: Optional[MultiLiteVisualEnv] = None,
    *,
    max_steps: int = 128,
    max_frontiers: int = 50,
    per_robot_frontiers: int = 20,
    history_capacity: int = 8,
    history_spatial_threshold: float = 1.0,
    coverage_stop_threshold: float = 0.98,
    simulate_comm_delivery: bool = False,
    comm_max_range_m: Optional[float] = None,
    comm_fixed_latency_ms: Optional[float] = None,
    comm_fixed_packet_loss_percent: Optional[float] = None,
    live_resource_belief: bool = False,
    strict_map_delivery: bool = False,
    team_belief_planning: bool = False,
    target_switch_replan_distance_m: Optional[float] = None,
    target_match_tolerance_m: float = 1.5,
    frontier_failure_cooldown_updates: int = 0,
    frontier_failure_cooldown_radius_m: float = 1.0,
    battery_init_soc_range: Optional[Tuple[float, float]] = None,
    rng_seed: Optional[int] = None,
    pocket_frontier_features: bool = False,
    **visual_env_kwargs: Any,
) -> LiteRLExploreEnv:
    # pocket_frontier_features (default False, bit-exact when off) switches the
    # server frontier payloads to the BFS-pocket info_gain + pocket_area_m2
    # field. It lives on the visual env; when the caller supplies a pre-built
    # visual_env the flag must be set on that env's constructor instead.
    if rng_seed is None and visual_env_kwargs.get("seed") is not None:
        rng_seed = int(visual_env_kwargs["seed"])
    if visual_env is None:
        visual_env = MultiLiteCoreEnv(
            pocket_frontier_features=bool(pocket_frontier_features),
            **visual_env_kwargs,
        )
    return LiteRLExploreEnv(
        visual_env=visual_env,
        max_steps=max_steps,
        max_frontiers=max_frontiers,
        per_robot_frontiers=per_robot_frontiers,
        history_capacity=history_capacity,
        history_spatial_threshold=history_spatial_threshold,
        coverage_stop_threshold=coverage_stop_threshold,
        simulate_comm_delivery=simulate_comm_delivery,
        comm_max_range_m=comm_max_range_m,
        comm_fixed_latency_ms=comm_fixed_latency_ms,
        comm_fixed_packet_loss_percent=comm_fixed_packet_loss_percent,
        live_resource_belief=live_resource_belief,
        strict_map_delivery=strict_map_delivery,
        team_belief_planning=team_belief_planning,
        target_switch_replan_distance_m=target_switch_replan_distance_m,
        target_match_tolerance_m=target_match_tolerance_m,
        frontier_failure_cooldown_updates=frontier_failure_cooldown_updates,
        frontier_failure_cooldown_radius_m=frontier_failure_cooldown_radius_m,
        battery_init_soc_range=battery_init_soc_range,
        rng_seed=rng_seed,
    )


# LITE_LIDAR_FIX v1 -- env-gated occupied-priority server fusion (see apply_lidar_fix.py). Off by default.
import os as _lf_os


def _lidar_fix_enabled() -> bool:
    return _lf_os.environ.get("LITE_LIDAR_FIX") == "1"


def _lf_assign(dst, mask, src):
    """dst[mask] = src[mask]; with LITE_LIDAR_FIX=1 an occupied dst cell is never set to free."""
    if _lidar_fix_enabled():
        mask = np.asarray(mask, dtype=bool) & ~((np.asarray(dst) > 0) & (np.asarray(src) == 0))
    dst[mask] = src[mask]
