"""ScorerGraphBuilder — builds HeteroData from LiteRLExploreEnv for the scorer model.

Constructs a heterogeneous graph with 3 node types and 9 edge types:
- Nodes: robot (23-dim), frontier (9-dim), visited (14-dim)
- Edges: robot-robot, robot-frontier, frontier-robot, frontier-frontier,
         robot-visited, visited-robot, visited-visited,
         frontier-visited, visited-frontier

All coordinates are normalized to [0, 1].
All distances are normalized by env.max_map_distance.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

try:
    from torch_geometric.data import HeteroData
except ImportError:  # pragma: no cover
    HeteroData = None  # type: ignore

from .node_features import build_robot_features, build_frontier_features, build_visited_features
from .edge_features import (
    build_robot_robot_edges,
    build_robot_frontier_edges,
    build_frontier_robot_edges,
    build_frontier_frontier_edges,
    build_robot_visited_edges,
    build_visited_robot_edges,
    build_visited_visited_edges,
    build_frontier_visited_edges,
    build_visited_frontier_edges,
)


class ScorerGraphBuilder:
    """Builds HeteroData from LiteRLExploreEnv for the scorer model."""

    def __init__(self, env=None):
        self.env = env
        self.max_map_distance = float(
            max(getattr(env, 'max_map_distance', 56.57), 1e-6)
        )

    def build_graph(self, env=None) -> HeteroData:
        if env is not None:
            self.env = env
            self.max_map_distance = float(
                max(getattr(env, 'max_map_distance', 56.57), 1e-6)
            )
        return self.build_graph_observation()

    def build_graph_observation(self) -> HeteroData:
        """Build complete HeteroData with 3 node types and 9 edge types.

        Returns:
            HeteroData with:
            - data['robot'].x           [N, 23]
            - data['frontier'].x        [M, 9]
            - data['visited'].x         [K, 14]
            - 9 edge types with edge_index and edge_attr
            - data.global_attr          [6]
            - data.num_robot_nodes      int
            - data.num_frontier_nodes   int
        """
        if HeteroData is None or torch is None:  # pragma: no cover
            raise RuntimeError(
                "torch and torch_geometric are required to build scorer graph observations"
            )

        env = self.env
        if env is None:
            raise ValueError("ScorerGraphBuilder requires an env before building a graph")
        data = HeteroData()

        # Gather names and frontiers
        robot_names = list(getattr(env, 'robot_names', []))
        robot_count = len(robot_names)
        frontier_clusters = list(getattr(env, 'selected_frontiers', []))
        visited_nodes = self._annotate_visited_topology(
            self._get_visited_nodes(env),
            frontier_clusters,
        )

        # ------------------------------------------------------------------
        # 1. Build node features
        # ------------------------------------------------------------------
        robot_features = self._build_robot_features(robot_names, robot_count)
        frontier_features = self._build_frontier_features(frontier_clusters, env)
        visited_features = self._build_visited_features(visited_nodes, env)

        data['robot'].x = torch.tensor(robot_features, dtype=torch.float32)
        data['frontier'].x = torch.tensor(frontier_features, dtype=torch.float32)
        data['visited'].x = torch.tensor(visited_features, dtype=torch.float32)

        # ------------------------------------------------------------------
        # 2. Build all 9 edge types
        # ------------------------------------------------------------------
        frontier_poses = frontier_clusters  # list of LiteFrontierCluster
        visited_centroids = visited_nodes   # list of dicts

        # (1) robot <-> robot (collaborate)
        rr_index, rr_attr = build_robot_robot_edges(env, robot_names, robot_count)
        data['robot', 'collaborate', 'robot'].edge_index = torch.tensor(rr_index, dtype=torch.long)
        data['robot', 'collaborate', 'robot'].edge_attr = torch.tensor(rr_attr, dtype=torch.float32)

        # (2) robot -> frontier (to)
        rf_index, rf_attr = build_robot_frontier_edges(
            env, robot_names, frontier_poses, robot_count
        )
        data['robot', 'to', 'frontier'].edge_index = torch.tensor(rf_index, dtype=torch.long)
        data['robot', 'to', 'frontier'].edge_attr = torch.tensor(rf_attr, dtype=torch.float32)

        # (3) frontier -> robot (from) — reverse
        fr_index, fr_attr = build_frontier_robot_edges(rf_index, rf_attr)
        data['frontier', 'from', 'robot'].edge_index = torch.tensor(fr_index, dtype=torch.long)
        data['frontier', 'from', 'robot'].edge_attr = torch.tensor(fr_attr, dtype=torch.float32)

        # (4) frontier <-> frontier (near)
        ff_index, ff_attr = build_frontier_frontier_edges(
            frontier_poses, threshold=8.0, max_map_distance=self.max_map_distance
        )
        data['frontier', 'near', 'frontier'].edge_index = torch.tensor(ff_index, dtype=torch.long)
        data['frontier', 'near', 'frontier'].edge_attr = torch.tensor(ff_attr, dtype=torch.float32)

        # (5) robot -> visited (near)
        rv_index, rv_attr = build_robot_visited_edges(
            env, robot_names, visited_centroids, robot_count
        )
        data['robot', 'near', 'visited'].edge_index = torch.tensor(rv_index, dtype=torch.long)
        data['robot', 'near', 'visited'].edge_attr = torch.tensor(rv_attr, dtype=torch.float32)

        # (6) visited -> robot (from) — reverse
        vr_index, vr_attr = build_visited_robot_edges(rv_index, rv_attr)
        data['visited', 'from', 'robot'].edge_index = torch.tensor(vr_index, dtype=torch.long)
        data['visited', 'from', 'robot'].edge_attr = torch.tensor(vr_attr, dtype=torch.float32)

        # (7) visited <-> visited (connect)
        vv_index, vv_attr = build_visited_visited_edges(
            visited_centroids, max_map_distance=self.max_map_distance
        )
        data['visited', 'connect', 'visited'].edge_index = torch.tensor(vv_index, dtype=torch.long)
        data['visited', 'connect', 'visited'].edge_attr = torch.tensor(vv_attr, dtype=torch.float32)

        # (8) frontier -> visited (near)
        fv_index, fv_attr = build_frontier_visited_edges(
            frontier_poses, visited_centroids, env=env, max_map_distance=self.max_map_distance
        )
        data['frontier', 'near', 'visited'].edge_index = torch.tensor(fv_index, dtype=torch.long)
        data['frontier', 'near', 'visited'].edge_attr = torch.tensor(fv_attr, dtype=torch.float32)

        # (9) visited -> frontier (from) — reverse
        vf_index, vf_attr = build_visited_frontier_edges(fv_index, fv_attr)
        data['visited', 'from', 'frontier'].edge_index = torch.tensor(vf_index, dtype=torch.long)
        data['visited', 'from', 'frontier'].edge_attr = torch.tensor(vf_attr, dtype=torch.float32)

        # ------------------------------------------------------------------
        # 3. Global attributes
        # ------------------------------------------------------------------
        global_features = self._build_global_features(env, frontier_clusters)
        data.global_attr = torch.tensor(global_features, dtype=torch.float32)

        data.num_robot_nodes = robot_count
        data.num_frontier_nodes = len(frontier_clusters)

        return data

    # ------------------------------------------------------------------
    # Node feature builders
    # ------------------------------------------------------------------

    def _build_robot_features(self, robot_names: List[str], robot_count: int) -> np.ndarray:
        """Build features for all robot nodes."""
        if robot_count == 0:
            return np.zeros((0, 23), dtype=np.float32)

        features = []
        for idx, name in enumerate(robot_names):
            feat = build_robot_features(self.env, name, idx, robot_count)
            features.append(feat)
        return np.vstack(features).astype(np.float32)

    def _build_frontier_features(self, frontier_clusters: list, env) -> np.ndarray:
        """Build features for all frontier nodes."""
        if not frontier_clusters:
            return np.zeros((0, 19), dtype=np.float32)

        features = []
        for cluster in frontier_clusters:
            feat = build_frontier_features(cluster, env)
            features.append(feat)
        return np.vstack(features).astype(np.float32)

    def _build_visited_features(self, visited_nodes: list, env) -> np.ndarray:
        """Build features for all visited nodes."""
        if not visited_nodes:
            return np.zeros((0, 14), dtype=np.float32)

        features = []
        for node in visited_nodes:
            feat = build_visited_features(node, env)
            features.append(feat)
        return np.vstack(features).astype(np.float32)

    def _annotate_visited_topology(self, visited_nodes: list, frontier_clusters: list) -> list:
        """Attach topology-derived scalar attributes used by visited features."""
        if not visited_nodes:
            return []

        annotated = [dict(node) for node in visited_nodes]
        region_ids = [node.get('region_id', idx) for idx, node in enumerate(annotated)]
        region_id_set = set(region_ids)
        adjacency = {
            rid: {
                int(neighbor)
                for neighbor in annotated[idx].get('neighbors', set())
                if int(neighbor) in region_id_set and int(neighbor) != rid
            }
            for idx, rid in enumerate(region_ids)
        }
        articulation = self._find_articulation_regions(adjacency)
        frontier_positions = self._extract_frontier_positions(frontier_clusters)

        for idx, node in enumerate(annotated):
            rid = region_ids[idx]
            neighbors = adjacency.get(rid, set())
            degree = len(neighbors)
            node['neighbors'] = set(neighbors)
            node['degree'] = float(degree)
            node['is_dead_end'] = 1.0 if degree == 1 else 0.0
            node['is_bottleneck'] = 1.0 if rid in articulation else 0.0
            node['nearby_frontier_count'] = float(
                self._count_nearby_frontiers(node, frontier_positions)
            )
        return annotated

    @staticmethod
    def _find_articulation_regions(adjacency: Dict[int, set]) -> set:
        """Tarjan articulation points on the visited-region graph."""
        visited = set()
        discovery: Dict[int, int] = {}
        low: Dict[int, int] = {}
        parent: Dict[int, Optional[int]] = {}
        articulation = set()
        time = 0

        def dfs(node: int) -> None:
            nonlocal time
            visited.add(node)
            discovery[node] = time
            low[node] = time
            time += 1
            children = 0

            for neighbor in adjacency.get(node, set()):
                if neighbor not in visited:
                    parent[neighbor] = node
                    children += 1
                    dfs(neighbor)
                    low[node] = min(low[node], low[neighbor])
                    if parent.get(node) is None and children > 1:
                        articulation.add(node)
                    if parent.get(node) is not None and low[neighbor] >= discovery[node]:
                        articulation.add(node)
                elif neighbor != parent.get(node):
                    low[node] = min(low[node], discovery[neighbor])

        for node in adjacency:
            if node not in visited:
                parent[node] = None
                dfs(node)
        return articulation

    @staticmethod
    def _extract_frontier_positions(frontier_clusters: list) -> np.ndarray:
        positions = []
        for cluster in frontier_clusters:
            centroid = getattr(cluster, 'centroid', None)
            if centroid is not None:
                positions.append([float(getattr(centroid, 'x', 0.0)), float(getattr(centroid, 'y', 0.0))])
            elif isinstance(cluster, dict):
                pos = cluster.get('centroid', cluster.get('pos', (0.0, 0.0)))
                positions.append([float(pos[0]), float(pos[1])])
        if not positions:
            return np.zeros((0, 2), dtype=np.float32)
        return np.asarray(positions, dtype=np.float32)

    def _count_nearby_frontiers(self, visited_node: dict, frontier_positions: np.ndarray) -> int:
        if frontier_positions.size == 0:
            return 0
        pos = np.asarray(visited_node.get('pos', np.zeros(2, dtype=np.float32))[:2], dtype=np.float32)
        area = max(float(visited_node.get('area', 0.0)), 0.0)
        radius = max(np.sqrt(area / np.pi) * 2.0, 2.0)
        distances = np.linalg.norm(frontier_positions - pos, axis=1)
        return int(np.count_nonzero(distances <= radius))

    # ------------------------------------------------------------------
    # Global features
    # ------------------------------------------------------------------

    def _build_global_features(self, env, frontier_clusters: list) -> np.ndarray:
        """Build 6-dim global feature vector.

        [coverage_rate, time_norm, path_norm, num_frontiers_norm,
         has_frontier, no_frontier]
        """
        coverage = float(getattr(env, 'coverage_rate', 0.0))
        time_secs = float(getattr(env, 'time_seconds', 0.0))
        path_len = float(getattr(env, 'path_length_meters', 0.0))

        max_steps = max(getattr(env, '_max_steps', 128), 1)
        max_path = max(self.max_map_distance * max_steps, 1.0)
        num_frontiers = float(len(frontier_clusters))

        time_norm = float(np.clip(time_secs / max_steps, 0.0, 1.0))
        path_norm = float(np.clip(path_len / max_path, 0.0, 1.0))
        num_frontiers_norm = float(np.clip(num_frontiers / 100.0, 0.0, 1.0))
        has_frontier = 1.0 if num_frontiers > 0 else 0.0

        return np.array(
            [coverage, time_norm, path_norm, num_frontiers_norm, has_frontier, 1.0 - has_frontier],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_visited_nodes(env) -> list:
        """Get visited nodes from env's long-term memory."""
        ltm = getattr(env, 'long_term_memory', None)
        if ltm is None:
            return []
        try:
            return list(ltm.get_memory())
        except Exception:
            return []
