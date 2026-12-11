"""One-step teacher labeling helpers for lite environment rollouts."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from graph_scorer.teacher.frontier_region import classify_target_region_outcome


class OneStepLabeler:
    """Builds one-step labels for valid robot-frontier pairs from lite snapshots."""

    def __init__(self, step_seconds: float = 5.0, match_tolerance_m: float = 0.5, observe_tolerance_m: float = 0.5):
        self.step_seconds = float(step_seconds)
        self.match_tolerance_m = float(match_tolerance_m)
        self.observe_tolerance_m = float(observe_tolerance_m)

    def label_pair_from_snapshots(
        self,
        before_snapshot: Dict[str, Any],
        after_snapshot: Dict[str, Any],
        robot_name: str,
        target_center_xy: Sequence[float],
        astar_distance_fn: Optional[Callable[[Tuple[float, float], Tuple[float, float]], Optional[float]]] = None,
    ) -> Dict[str, float | int]:
        before_cov = float(before_snapshot.get("coverage_rate", 0.0))
        after_cov = float(after_snapshot.get("coverage_rate", 0.0))

        robot_positions_before = before_snapshot.get("robot_positions", {})
        robot_positions_after = after_snapshot.get("robot_positions", {})

        rb0 = robot_positions_before.get(robot_name)
        rb1 = robot_positions_after.get(robot_name)

        future_frontiers = after_snapshot.get("selected_frontiers", [])
        future_frontier_centers = [f.get("centroid", (0.0, 0.0, 0.0))[:2] for f in future_frontiers]

        self_observed = self._observed_target(rb1, target_center_xy)

        outcome = classify_target_region_outcome(
            target_center_xy=target_center_xy,
            future_frontier_centers_xy=future_frontier_centers,
            self_observed=self_observed,
            match_tolerance_m=self.match_tolerance_m,
        )

        self_observed = self._observed_target(rb1, target_center_xy)

        outcome = classify_target_region_outcome(
            target_center_xy=target_center_xy,
            future_frontier_centers_xy=future_frontier_centers,
            self_observed=self_observed,
            match_tolerance_m=self.match_tolerance_m,
        )

        # A* distance for progress and remaining (fallback to Euclidean)
        target_xy = (float(target_center_xy[0]), float(target_center_xy[1]))
        d0 = self._astar_or_euclidean(rb0, target_xy, astar_distance_fn)
        d1 = self._astar_or_euclidean(rb1, target_xy, astar_distance_fn)

        # Override outcome: if the robot reached the target centroid (d1 < 0.5m),
        # it counts as cleared regardless of frontier cluster residuals.
        # This fixes dense scenes where a cluster shrinks but doesn't fully vanish.
        reached = d1 is not None and d1 < self.observe_tolerance_m
        if reached:
            outcome = 1  # OUTCOME_CLEARED_BY_SELF

        progress_rate = 0.0
        if d0 is not None and d0 > 1e-6 and d1 is not None:
            progress_rate = max(-1.0, min(1.0, (d0 - d1) / max(d0, 1e-6)))

        remaining_distance = 0.0 if outcome == 1 else float(d1 if d1 is not None else 0.0)

        # Executed path length: delta of cumulative trajectory lengths
        # (env accumulates trajectory over the episode, so we diff before/after)
        executed_path = 0.0
        traj_before = before_snapshot.get("robot_trajectories", {}).get(robot_name)
        traj_after = after_snapshot.get("robot_trajectories", {}).get(robot_name)
        if traj_after is not None and len(traj_after) >= 2:
            len_after = self._polyline_length(traj_after)
            len_before = self._polyline_length(traj_before) if traj_before is not None and len(traj_before) >= 2 else 0.0
            executed_path = max(0.0, len_after - len_before)

        before_frontiers = before_snapshot.get("selected_frontiers", [])
        after_frontiers = after_snapshot.get("selected_frontiers", [])
        before_frontier_count = len(before_frontiers)
        after_frontier_count = len(after_frontiers)
        frontier_cluster_count_delta = float(after_frontier_count - before_frontier_count)
        frontier_cluster_count_delta_ratio = frontier_cluster_count_delta / max(1.0, float(before_frontier_count))
        frontier_cluster_count_delta_abs = abs(frontier_cluster_count_delta)
        frontier_cluster_count_delta_abs_ratio = frontier_cluster_count_delta_abs / max(1.0, float(before_frontier_count))

        # Net frontier count change is the only metric that doesn't double-count
        # the same cluster before/after centroids shifting by >0.5m.
        frontier_activity_count = abs(frontier_cluster_count_delta)
        cleared_count = max(0.0, -frontier_cluster_count_delta)
        discovered_count = max(0.0, frontier_cluster_count_delta)

        # Topological region change: count unique region_ids in visited_nodes
        # before vs after.  This captures the number of connected exploration
        # regions discovered/cleared, and is robust to frontier cluster
        # fragmentation (a single room produces one region, not N clusters).
        _before_regions = set(n["region_id"] for n in before_snapshot.get("visited_nodes", []))
        _after_regions = set(n["region_id"] for n in after_snapshot.get("visited_nodes", []))
        _region_delta = len(_after_regions) - len(_before_regions)

        return {
            "future_coverage_gain": max(0.0, after_cov - before_cov),
            "future_frontier_cluster_count_delta": frontier_cluster_count_delta,
            "future_frontier_cluster_count_delta_ratio": frontier_cluster_count_delta_ratio,
            "future_frontier_cluster_count_delta_abs": frontier_cluster_count_delta_abs,
            "future_frontier_cluster_count_delta_abs_ratio": frontier_cluster_count_delta_abs_ratio,
            "future_frontier_activity_count": frontier_activity_count,
            "future_frontier_cleared_count": cleared_count,
            "future_frontier_discovered_count": discovered_count,
            "future_visited_region_delta": float(_region_delta),
            "future_executed_path_length": float(executed_path),
            "future_progress_rate": float(progress_rate),
            "remaining_distance": float(remaining_distance),
            "target_region_outcome": int(outcome),
        }

    def init_label_tensors(self, num_robots: int, num_frontiers: int, device: torch.device | None = None) -> Dict[str, torch.Tensor]:
        kwargs = {"device": device} if device is not None else {}
        return {
            "future_coverage_gain": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "future_frontier_cluster_count_delta": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "future_frontier_cluster_count_delta_ratio": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "future_frontier_cluster_count_delta_abs": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "future_frontier_cluster_count_delta_abs_ratio": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "future_frontier_activity_count": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "future_frontier_cleared_count": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "future_frontier_discovered_count": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "future_visited_region_delta": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "future_executed_path_length": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "future_progress_rate": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "remaining_distance": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "target_region_outcome": torch.zeros((num_robots, num_frontiers), dtype=torch.long, **kwargs),
            "arrived_within_k": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "better_frontier_before_arrival_margin_k": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "better_frontier_after_arrival_margin_k": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            # Local exploration value: m^2 of THIS frontier's unknown pocket
            # that actually flipped to known after the one-step rollout.
            # Computed by the collector from grid state (not snapshots); the
            # mask marks cells where the pocket was actually measured -- a
            # False cell is "not measured", never a fabricated zero.
            "target_local_unknown_to_known_gain": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "target_local_pocket_area_m2": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "target_local_unknown_to_known_gain_mask": torch.zeros((num_robots, num_frontiers), dtype=torch.bool, **kwargs),
            # Scale-free exact-rollout consequence.  The pocket is frozen at
            # decision time; the numerator is observed only on the branch's
            # real merged map.  Empty/unavailable pockets remain unmeasured.
            "target_transition_pocket_open_fraction": torch.zeros((num_robots, num_frontiers), dtype=torch.float32, **kwargs),
            "target_transition_pocket_open_fraction_mask": torch.zeros((num_robots, num_frontiers), dtype=torch.bool, **kwargs),
        }

    @staticmethod
    def _astar_or_euclidean(
        robot_pos: Any,
        target_xy: Tuple[float, float],
        astar_distance_fn: Optional[Callable] = None,
    ) -> Optional[float]:
        if robot_pos is None:
            return None
        if astar_distance_fn is not None:
            result = astar_distance_fn((float(robot_pos[0]), float(robot_pos[1])), target_xy)
            if result is not None:
                return float(result)
        # Fallback: Euclidean
        return ((float(robot_pos[0]) - target_xy[0]) ** 2 + (float(robot_pos[1]) - target_xy[1]) ** 2) ** 0.5

    def _observed_target(self, robot_pos: Any, target_center_xy: Sequence[float]) -> bool:
        d = self._distance_to_target(robot_pos, target_center_xy)
        return d is not None and d <= self.observe_tolerance_m

    @staticmethod
    def _distance_to_target(robot_pos: Any, target_center_xy: Sequence[float]) -> float | None:
        if robot_pos is None:
            return None
        rx = float(robot_pos[0])
        ry = float(robot_pos[1])
        tx = float(target_center_xy[0])
        ty = float(target_center_xy[1])
        return ((rx - tx) ** 2 + (ry - ty) ** 2) ** 0.5

    @staticmethod
    def _polyline_length(points: Sequence[Sequence[float]]) -> float:
        if len(points) < 2:
            return 0.0
        total = 0.0
        for idx in range(1, len(points)):
            x0, y0 = float(points[idx - 1][0]), float(points[idx - 1][1])
            x1, y1 = float(points[idx][0]), float(points[idx][1])
            total += ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        return total
