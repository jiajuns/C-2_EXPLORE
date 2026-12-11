from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .frontier import FrontierCluster2D, find_frontier_clusters
from .grid import OccupancyGridState, bresenham, make_lidar_rays, update_from_lidar_rays, update_from_range_scan
from .maps import PgmMap, load_ros_map
from .planner import PlanResult, astar_on_grid, weighted_astar_on_grid
from .fast_astar import belief_free_planning_grid, fast_astar_on_grid


# Per-plan A* cache shared across branch envs at the same plan generation.
# Keyed by (plan_generation, gx0, gy0, gx1, gy1) so different plan() calls
# or different env states never alias. Cleared implicitly by generation bump.
_PLAN_ASTAR_CACHE: Dict[Tuple[int, int, int, int, int], Optional[Tuple[Tuple[Tuple[int, int], ...], float, Tuple[int, int], bool]]] = {}
_PLAN_GENERATION: int = 0


def next_plan_generation() -> int:
    """Increment the global plan-generation counter for A* cache isolation."""
    global _PLAN_GENERATION
    _PLAN_GENERATION += 1
    return _PLAN_GENERATION


@dataclass(frozen=True)
class AttemptOutcome:
    reachable: bool
    path_length_m: float
    delta_known_cells: int
    frontier_count_before: int
    frontier_count_after: int
    planned_path_length_m: float = 0.0


class EntryGraphLiteEnv:
    def __init__(
        self,
        map_yaml: str | None = None,
        gt_map: PgmMap | None = None,
        perception_gt_map: PgmMap | None = None,
        navigation_gt_map: PgmMap | None = None,
        map_provenance: Optional[Mapping[str, Any]] = None,
        init_pose_xy_yaw: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        lidar_num_beams: int = 360,
        lidar_fov_rad: float = 2.0 * np.pi,
        lidar_max_range_m: float = 12.0,
        min_frontier_cluster_size: int = 5,
        frontier_fallback_min_cluster_size: Optional[int] = None,
        frontier_segment_length_m: Optional[float] = None,
        frontier_representative_mode: str = "centroid",
        frontier_standoff_distance_m: float = 0.0,
        frontier_min_spacing_m: float = 0.0,
        orient_to_frontier: bool = False,
        nominal_speed_mps: float = 0.5,
        nominal_angular_speed_radps: Optional[float] = None,
        min_step_time_s: float = 0.0,
        step_time_noise: float = 0.0,
        target_snap_radius_m: float = 1.5,
        max_step_distance_m: Optional[float] = None,
        scan_source: str = "grid",
        scan_provider: Optional[Callable[[Tuple[float, float, float]], Mapping[str, Any]]] = None,
        seed: Optional[int] = None,
        planner_downsample: int = 2,
        planner_map_source: str = "ground_truth",
        planner_unknown_policy: str = "traversable",
        planner_inflation_radius_m: float = 0.0,
        ground_height_grid: Optional[np.ndarray] = None,
        record_observation_events: bool = False,
    ):
        self._rng = np.random.default_rng(seed)
        explicit_two_layer = (
            perception_gt_map is not None or navigation_gt_map is not None
        )
        if explicit_two_layer:
            if perception_gt_map is None or navigation_gt_map is None:
                raise ValueError(
                    "perception_gt_map and navigation_gt_map must be provided together"
                )
            if map_yaml is not None or gt_map is not None:
                raise ValueError(
                    "two-layer maps cannot be combined with map_yaml or gt_map"
                )
            self._perception_gt = perception_gt_map
            self._nav_gt = navigation_gt_map
        else:
            if (map_yaml is None) == (gt_map is None):
                raise ValueError("Exactly one of map_yaml or gt_map must be provided")
            legacy_map = load_ros_map(map_yaml) if gt_map is None else gt_map
            self._perception_gt = legacy_map
            self._nav_gt = legacy_map
        if self._perception_gt.grid.shape != self._nav_gt.grid.shape:
            raise ValueError("perception and navigation grids must have identical shapes")
        if (
            float(self._perception_gt.meta.resolution)
            != float(self._nav_gt.meta.resolution)
            or tuple(self._perception_gt.meta.origin_xy)
            != tuple(self._nav_gt.meta.origin_xy)
        ):
            raise ValueError("perception and navigation map metadata must be aligned")
        # Backward-compatible alias: all coverage and physical execution code
        # historically reads _gt_map and must continue to see navigation truth.
        self._gt_map = self._nav_gt
        self._two_layer_map = bool(explicit_two_layer)
        self._map_provenance = dict(map_provenance or {})
        self._state = OccupancyGridState(
            resolution=self._perception_gt.meta.resolution,
            origin_xy=self._perception_gt.meta.origin_xy,
            grid=np.full_like(self._perception_gt.grid, fill_value=-1, dtype=np.int16),
        )
        self._pose = init_pose_xy_yaw
        self._lidar_angles = np.linspace(-lidar_fov_rad / 2, lidar_fov_rad / 2, lidar_num_beams).astype(np.float32)
        self._lidar_max_range_m = float(lidar_max_range_m)
        self._min_frontier_cluster_size = int(min_frontier_cluster_size)
        self._frontier_fallback_min_cluster_size = (
            max(3, self._min_frontier_cluster_size // 4)
            if frontier_fallback_min_cluster_size is None
            else max(int(frontier_fallback_min_cluster_size), 1)
        )
        self._frontier_representative_mode = str(
            frontier_representative_mode
        ).strip().lower()
        if self._frontier_representative_mode not in {
            "centroid",
            "medoid",
            "medoid_standoff",
        }:
            raise ValueError("unsupported frontier_representative_mode")
        self._frontier_standoff_distance_m = float(frontier_standoff_distance_m)
        self._frontier_min_spacing_m = float(frontier_min_spacing_m)
        if (
            self._frontier_standoff_distance_m < 0.0
            or self._frontier_min_spacing_m < 0.0
        ):
            raise ValueError("frontier standoff and spacing must be non-negative")
        self._orient_to_frontier = bool(orient_to_frontier)
        if frontier_segment_length_m is None:
            self._frontier_segment_size_cells: Optional[int] = None
        else:
            if float(frontier_segment_length_m) <= 0.0:
                raise ValueError("frontier_segment_length_m must be positive when set")
            self._frontier_segment_size_cells = max(
                self._min_frontier_cluster_size,
                int(round(float(frontier_segment_length_m) / self._state.resolution)),
            )
        self._nominal_speed_mps = float(nominal_speed_mps)
        if nominal_angular_speed_radps is not None and float(nominal_angular_speed_radps) <= 0.0:
            raise ValueError("nominal_angular_speed_radps must be positive when set")
        self._nominal_angular_speed_radps = (
            None
            if nominal_angular_speed_radps is None
            else float(nominal_angular_speed_radps)
        )
        if float(min_step_time_s) < 0.0:
            raise ValueError("min_step_time_s must be non-negative")
        self._min_step_time_s = float(min_step_time_s)
        self._step_time_noise = float(step_time_noise)
        self._target_snap_radius_m = float(max(target_snap_radius_m, 0.0))
        self._max_step_distance_m = float(max_step_distance_m) if max_step_distance_m is not None else None
        self._planner_downsample = int(max(planner_downsample, 1))
        self._planner_map_source = str(planner_map_source).strip().lower()
        if self._planner_map_source not in {"ground_truth", "belief_free"}:
            raise ValueError(
                "planner_map_source must be 'ground_truth' or 'belief_free'"
            )
        self._planner_unknown_policy = str(planner_unknown_policy).strip().lower()
        if self._planner_unknown_policy not in {"traversable", "blocked"}:
            raise ValueError(
                "planner_unknown_policy must be 'traversable' or 'blocked'"
            )
        if (
            self._planner_map_source == "belief_free"
            and self._planner_unknown_policy != "blocked"
        ):
            raise ValueError(
                "planner_map_source='belief_free' requires "
                "planner_unknown_policy='blocked'"
            )
        self._planner_inflation_radius_m = float(planner_inflation_radius_m)
        if (
            not np.isfinite(self._planner_inflation_radius_m)
            or self._planner_inflation_radius_m < 0.0
        ):
            raise ValueError(
                "planner_inflation_radius_m must be finite and non-negative"
            )
        # Belief plans are cached only within this robot instance and are
        # invalidated after every scan/restore. This prevents branch/env aliasing
        # and stale paths after the occupancy belief changes.
        self._belief_plan_cache: Dict[
            Tuple[bool, int, int, int, int],
            Tuple[Optional[Tuple[Tuple[int, int], ...]], float, Tuple[int, int], bool],
        ] = {}
        self._scan_source = str(scan_source)
        self._scan_provider = scan_provider
        self._time_s = 0.0
        self._last_frontiers: List[FrontierCluster2D] = []
        self._last_plan_world_xy: List[Tuple[float, float]] = []
        self._trajectory_world_xy: List[Tuple[float, float]] = []
        self._intermediate_poses: List[Tuple[float, float, float]] = []
        self._intermediate_capture_times_s: List[float] = []
        # Evaluator-only provenance for the scans performed by the current
        # reset/action.  These cells are never added to ``_make_obs`` and
        # therefore cannot become model inputs.
        self._observation_scan_events: List[Dict[str, Any]] = []
        self._record_observation_events = bool(record_observation_events)
        if self._scan_source not in {"grid", "habitat_lidar"}:
            raise ValueError(f"unsupported scan_source={self._scan_source!r}")
        if self._scan_source == "habitat_lidar" and self._scan_provider is None:
            raise ValueError("scan_provider is required when scan_source='habitat_lidar'")
        self._ground_height_grid = ground_height_grid
        # Opt-in lidar blind-spot protocol (st_entrygraph_lite.blind_spots).
        # None keeps every code path byte-identical to the legacy simulator.
        self._blind_spots = None
        self._wall_collision_events: int = 0

    def _execution_gt_grid(self) -> np.ndarray:
        if self._blind_spots is None:
            return self._nav_gt.grid
        return self._blind_spots.planner_constraint

    @property
    def ground_height_grid(self) -> Optional[np.ndarray]:
        """Per-cell ground height grid (relative to floor_y_m), or None if not available."""
        return self._ground_height_grid

    def get_ground_height_at(self, x: float, y: float) -> float:
        """Return the relative ground height at the given world position."""
        if self._ground_height_grid is None:
            return 0.0
        gx, gy = self._state.world_to_grid(float(x), float(y))
        if 0 <= gx < self._state.width and 0 <= gy < self._state.height:
            return float(self._ground_height_grid[gy, gx])
        return 0.0

    @property
    def planner_contract(self) -> Dict[str, Any]:
        """Public, serializable motion-planning provenance."""

        contract = {
            "map_source": self._planner_map_source,
            "unknown_policy": self._planner_unknown_policy,
            "inflation_radius_m": float(self._planner_inflation_radius_m),
            "ground_truth_adds_free_space": False,
            "ground_truth_collision_constraint": False,
            "action_mask_source": (
                "robot_local_belief"
                if self._planner_map_source == "belief_free"
                else "all_frontiers"
            ),
            "action_mask_ground_truth_used": False,
        }
        if self._two_layer_map:
            contract.update(
                {
                    "map_layers": "perception_navigation_split",
                    "perception_source": "perception_occupancy",
                    "execution_constraint_source": "navigation_mask",
                    "frontier_navigation_prefiltered": False,
                    "hidden_blocked_cells": int(
                        (
                            (np.asarray(self._perception_gt.grid) == 0)
                            & (np.asarray(self._nav_gt.grid) != 0)
                        ).sum()
                    ),
                    "map_provenance": copy.deepcopy(self._map_provenance),
                }
            )
        return contract

    @property
    def time_s(self) -> float:
        return float(self._time_s)

    @property
    def pose(self) -> Tuple[float, float, float]:
        return self._pose

    def begin_observation_step(self) -> None:
        """Clear scan provenance before a reset or macro action."""

        self._observation_scan_events = []

    def set_observation_event_recording(self, enabled: bool) -> None:
        """Enable evaluator-only retention without changing scan physics."""

        self._record_observation_events = bool(enabled)
        self.begin_observation_step()

    @property
    def observation_scan_events(self) -> List[Dict[str, Any]]:
        """Return a detached copy of evaluator-only scan provenance."""

        # Event values are scalars plus an immutable tuple-of-tuples cell set,
        # so shallow dict copies detach callers without re-walking every cell.
        return [dict(event) for event in self._observation_scan_events]

    def snapshot_state(
        self, *, include_observation_events: bool = True
    ) -> Dict[str, Any]:
        """Capture all mutable rollout state without copying static map data.

        Counterfactual teacher branches must be observationally pure: probing a
        target and restoring the snapshot must leave the real rollout exactly
        where it started.  The ground-truth map and sensor/planner configuration
        are immutable, so only the fields mutated by reset/step/scan are stored.
        """
        return {
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
            "occupancy_grid": np.asarray(self._state.grid, dtype=np.int16).copy(),
            "pose": tuple(float(v) for v in self._pose),
            "time_s": float(self._time_s),
            "last_frontiers": copy.deepcopy(self._last_frontiers),
            "last_plan_world_xy": copy.deepcopy(self._last_plan_world_xy),
            "trajectory_world_xy": copy.deepcopy(self._trajectory_world_xy),
            "intermediate_poses": copy.deepcopy(self._intermediate_poses),
            "intermediate_capture_times_s": copy.deepcopy(
                self._intermediate_capture_times_s
            ),
            "observation_scan_events": copy.deepcopy(
                self._observation_scan_events
                if include_observation_events
                else []
            ),
            "record_observation_events": bool(
                self._record_observation_events
                if include_observation_events
                else False
            ),
            "wall_collision_events": int(self._wall_collision_events),
            **(
                {}
                if self._blind_spots is None
                else {"blind_spot_metrics": self._blind_spots.snapshot()}
            ),
        }

    def restore_state(self, snapshot: Mapping[str, Any]) -> None:
        """Restore a snapshot produced by :meth:`snapshot_state` exactly."""
        occupancy = np.asarray(snapshot["occupancy_grid"], dtype=np.int16)
        if occupancy.shape != self._state.grid.shape:
            raise ValueError(
                "entry-graph snapshot grid shape mismatch: "
                f"{occupancy.shape} != {self._state.grid.shape}"
            )
        self._rng.bit_generator.state = copy.deepcopy(snapshot["rng_state"])
        self._state.grid[...] = occupancy
        self._pose = tuple(float(v) for v in snapshot["pose"])
        self._time_s = float(snapshot["time_s"])
        self._last_frontiers = copy.deepcopy(snapshot["last_frontiers"])
        self._last_plan_world_xy = copy.deepcopy(snapshot["last_plan_world_xy"])
        self._trajectory_world_xy = copy.deepcopy(snapshot["trajectory_world_xy"])
        self._intermediate_poses = copy.deepcopy(snapshot["intermediate_poses"])
        self._intermediate_capture_times_s = copy.deepcopy(
            snapshot.get("intermediate_capture_times_s", [])
        )
        self._observation_scan_events = copy.deepcopy(
            snapshot.get("observation_scan_events", [])
        )
        self._record_observation_events = bool(
            snapshot.get(
                "record_observation_events",
                getattr(self, "_record_observation_events", False),
            )
        )
        self._belief_plan_cache = {}
        self._wall_collision_events = int(snapshot.get("wall_collision_events", 0))
        if self._blind_spots is not None:
            self._blind_spots.restore(snapshot.get("blind_spot_metrics"))

    def fork(self) -> "EntryGraphLiteEnv":
        """Return an independent rollout branch sharing only immutable inputs."""
        branch = copy.copy(self)
        branch._rng = np.random.default_rng()
        if self._blind_spots is not None:
            branch._blind_spots = self._blind_spots.fork()
        branch._state = OccupancyGridState(
            resolution=float(self._state.resolution),
            origin_xy=tuple(float(v) for v in self._state.origin_xy),
            grid=np.asarray(self._state.grid, dtype=np.int16).copy(),
        )
        # Counterfactual branches are never metric-producing rollouts.  Do not
        # copy or retain potentially large evaluator-only scan payloads; this
        # also makes it impossible for branch scans to be mistaken for live
        # execution events.
        branch.restore_state(
            self.snapshot_state(include_observation_events=False)
        )
        return branch

    def reset(self, pose_xy_yaw: Optional[Tuple[float, float, float]] = None) -> Dict[str, Any]:
        self.begin_observation_step()
        if self._blind_spots is not None:
            self._blind_spots.reset_metrics()
        self._state.grid.fill(-1)
        self._time_s = 0.0
        self._wall_collision_events = 0
        self._belief_plan_cache.clear()
        if pose_xy_yaw is not None:
            self._pose = self._clamp_pose_to_map_bounds(pose_xy_yaw)
        else:
            self._pose = self._clamp_pose_to_map_bounds(self._pose)
        self._last_plan_world_xy = []
        self._trajectory_world_xy = [(float(self._pose[0]), float(self._pose[1]))]
        self._intermediate_poses = []
        self._intermediate_capture_times_s = []
        self._scan_once()
        obs = self._make_obs()
        return obs

    def teleport_to_pose(self, pose_xy_yaw: Tuple[float, ...]) -> Dict[str, Any]:
        self.begin_observation_step()
        prev_xy = (float(self._pose[0]), float(self._pose[1]))
        yaw = float(pose_xy_yaw[2]) if len(pose_xy_yaw) >= 3 else float(self._pose[2])
        self._pose = self._clamp_pose_to_map_bounds((float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), yaw))
        next_xy = (float(self._pose[0]), float(self._pose[1]))
        self._last_plan_world_xy = [prev_xy, next_xy]
        if not self._trajectory_world_xy:
            self._trajectory_world_xy = [prev_xy]
        if self._trajectory_world_xy[-1] != next_xy:
            self._trajectory_world_xy.append(next_xy)
        self._trajectory_world_xy = self._trajectory_world_xy[-2048:]
        self._scan_once()
        return self._make_obs()

    def step_to_frontier(
        self,
        frontier_index: int,
        *,
        step_budget_m: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        frontiers = self._last_frontiers
        if not (0 <= frontier_index < len(frontiers)):
            self.begin_observation_step()
            obs = self._make_obs()
            info = {
                "attempt": AttemptOutcome(
                    False, 0.0, 0, len(frontiers), len(frontiers)
                )
            }
            return obs, -1.0, False, info

        return self._step_to_target_xy(
            frontiers[frontier_index].centroid_xy,
            frontier_count_before=len(frontiers),
            step_budget_m=step_budget_m,
        )

    def step_to_position(
        self,
        target_xy: Tuple[float, ...],
        *,
        step_budget_m: Optional[float] = None,
        planning_belief_grid: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        target_yaw = None
        if len(target_xy) >= 3:
            target_yaw = float(target_xy[2])
        return self._step_to_target_xy(
            target_xy[:2],
            frontier_count_before=len(self._last_frontiers),
            target_yaw=target_yaw,
            step_budget_m=step_budget_m,
            planning_belief_grid=planning_belief_grid,
        )

    def _step_to_target_xy(
        self,
        target_xy: Tuple[float, float],
        frontier_count_before: Optional[int] = None,
        target_yaw: Optional[float] = None,
        step_budget_m: Optional[float] = None,
        planning_belief_grid: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        self.begin_observation_step()
        tx, ty = (float(target_xy[0]), float(target_xy[1]))

        gx0, gy0 = self._state.world_to_grid(self._pose[0], self._pose[1])
        gx1, gy1 = self._state.world_to_grid(tx, ty)

        if frontier_count_before is None:
            frontier_count_before = len(self._last_frontiers)
        known_before = int((self._state.grid != -1).sum())

        requested_goal = (gx1, gy1)
        # code_vis2: a robot disabled by a drop-off never moves again (no plan)
        _bs_disabled = self._blind_spots is not None and self._blind_spots.disabled
        if _bs_disabled:
            plan, resolved_goal, snapped_goal = None, requested_goal, False
        else:
            plan, resolved_goal, snapped_goal = self._plan_to_reachable_goal(
                (gx0, gy0),
                requested_goal,
                planning_belief_grid=planning_belief_grid,
            )
        if plan is None:
            if self._blind_spots is not None and not _bs_disabled:
                self._blind_spots.record_no_plan(
                    (int(gx0), int(gy0)), (int(gx1), int(gy1)), self._state.grid
                )
            execution_start_time_s = float(self._time_s)
            self._time_s += max(0.1, self._min_step_time_s)
            self._last_plan_world_xy = []
            self._scan_once(skip_frontier=getattr(self, "_fast_scan", False))
            obs = self._make_obs()
            frontier_count_after = len(self._last_frontiers)
            known_after = int((self._state.grid != -1).sum())
            outcome = AttemptOutcome(
                reachable=False,
                path_length_m=0.0,
                delta_known_cells=known_after - known_before,
                frontier_count_before=frontier_count_before,
                frontier_count_after=frontier_count_after,
                planned_path_length_m=0.0,
            )
            reward = -1.0
            info = {
                "attempt": outcome,
                "requested_target_xy": (tx, ty),
                "resolved_target_xy": (tx, ty),
                "target_yaw": None if target_yaw is None else float(target_yaw),
                "snapped_goal": False,
                "intermediate_poses": [],
                "intermediate_capture_times_s": [],
                "execution_start_time_s": execution_start_time_s,
                "execution_end_time_s": float(self._time_s),
                "configured_motion_budget_m": (
                    self._max_step_distance_m
                    if step_budget_m is None
                    else float(step_budget_m)
                ),
            }
            if self._planner_map_source == "belief_free":
                info.update(
                    {
                        "planner_contract": self.planner_contract,
                        "planning_reachable": False,
                        "planning_failure_reason": "no_reachable_belief_free_goal",
                        "planned_path_grid": [],
                        "executed_path_world_xy": [],
                    }
                )
            return obs, reward, False, info

        skip_f = getattr(self, "_fast_scan", False)
        execution_start_time_s = float(self._time_s)
        contact_xy = None
        contact_label = None
        if self._blind_spots is not None:
            cap = self._max_step_distance_m if step_budget_m is None else float(step_budget_m)
            if cap is not None and cap < 0.0:
                cap = None
            if self._blind_spots.dynamic:
                # code_vis2: an unfinished safety stop eats into this step's
                # motion budget and the episode clock.
                if cap is not None:
                    cap, stop_spent_s = self._blind_spots.consume_pending_stop(cap, self._nominal_speed_mps)
                    step_budget_m = cap
                else:
                    stop_spent_s = self._blind_spots.pending_stop_s
                    self._blind_spots.metrics["time_lost_s"] += stop_spent_s
                    self._blind_spots.pending_stop_s = 0.0
                self._time_s += float(stop_spent_s)
            if (
                self._blind_spots.static.correction in ("segformer", "static_soft_v2", "learned_soft_v2")
                and (cap is None or cap > 0.0)
                and len(plan.path) >= 2
            ):
                # Observe the intended travel heading from the current pose.
                heading_cell = plan.path[min(len(plan.path) - 1, 3)]
                dx = heading_cell[0] - plan.path[0][0]
                dy = heading_cell[1] - plan.path[0][1]
                if dx or dy:
                    self._blind_spots.apply_vision_correction(
                        self._state.grid,
                        (self._pose[0], self._pose[1], math.atan2(dy, dx)),
                        self._state.world_to_grid,
                        float(self._state.resolution),
                    )
        # First execute the translation and its intermediate scans through the
        # unified physical obstacle referee.  A target learned from another
        # robot may not yet be a frontier in this robot's local belief before it
        # travels there, so automatic viewing yaw must be computed from the
        # post-motion belief rather than at action start.
        executed_length_m, contact_xy, contact_label = self._apply_plan_with_referee(
            plan,
            final_yaw=None,
            max_distance_m=step_budget_m,
        )
        if contact_label == "wall" and contact_xy is not None:
            wcx, wcy = int(contact_xy[0]), int(contact_xy[1])
            if 0 <= wcy < self._state.grid.shape[0] and 0 <= wcx < self._state.grid.shape[1]:
                self._state.grid[wcy, wcx] = 1
            self._belief_plan_cache.clear()
            self._wall_collision_events += 1
        if self._blind_spots is not None:
            if contact_xy is not None and contact_label != "wall":
                vision_stop = contact_label == "vision_stop"
                self._blind_spots.mark_contact(self._state.grid, contact_xy, vision_stop=vision_stop)
                self._belief_plan_cache.clear()
                if vision_stop:
                    replan_time_s = max(0.1, self._min_step_time_s)
                    self._time_s += replan_time_s
                    self._blind_spots.metrics["vision_stop_time_s"] += replan_time_s
                else:
                    back_off, _ = self._blind_spots.on_contact(contact_label)
                    if back_off and self._last_plan_world_xy:
                        # short back-off along the executed path (then replanning next step)
                        k = int(round(self._blind_spots.static.backoff_m / max(float(self._state.resolution), 1e-6)))
                        pts = self._last_plan_world_xy
                        bx, by = pts[max(0, len(pts) - 1 - k)]
                        moved = math.hypot(bx - self._pose[0], by - self._pose[1])
                        self._pose = (float(bx), float(by), float(self._pose[2]))
                        dt_back = moved / max(self._nominal_speed_mps, 1e-3)
                        self._time_s += dt_back
                        self._blind_spots.metrics["time_lost_s"] += dt_back
            if self._last_plan_world_xy and len(self._last_plan_world_xy) >= 2:
                _pts = self._last_plan_world_xy[:-2] if contact_xy is not None else self._last_plan_world_xy
                if _pts:
                    _exec_cells = [self._state.world_to_grid(float(wx), float(wy)) for wx, wy in _pts]
                    self._blind_spots.observe_executed_safe(_exec_cells)
            self._blind_spots.record_action(
                (int(gx0), int(gy0)),
                (int(gx1), int(gy1)),
                float(executed_length_m),
                contact_label,
            )
        effective_target_yaw = target_yaw
        auto_frontier_yaw = False
        if effective_target_yaw is None and self._orient_to_frontier:
            effective_target_yaw = self._frontier_observation_yaw(resolved_goal)
            auto_frontier_yaw = effective_target_yaw is not None
        if effective_target_yaw is not None:
            previous_yaw = float(self._pose[2])
            self._pose = (
                float(self._pose[0]),
                float(self._pose[1]),
                float(effective_target_yaw),
            )
            if self._nominal_angular_speed_radps is not None:
                yaw_delta = abs(
                    math.atan2(
                        math.sin(float(effective_target_yaw) - previous_yaw),
                        math.cos(float(effective_target_yaw) - previous_yaw),
                    )
                )
                self._time_s += yaw_delta / self._nominal_angular_speed_radps

        # A control/replan/scan cycle takes non-zero wall time even when the
        # resolved goal is the robot's current grid cell.  Without this floor,
        # latency-queued map packets can never mature while a coordinator is
        # still seeing the old frontier.  The default zero preserves legacy
        # timing; realism profiles opt in explicitly.
        elapsed_s = float(self._time_s) - execution_start_time_s
        if elapsed_s < self._min_step_time_s:
            self._time_s += self._min_step_time_s - elapsed_s
        self._scan_once(skip_frontier=skip_f)

        resolved_xy = self._state.grid_to_world(resolved_goal[0], resolved_goal[1])

        frontier_count_after = len(self._last_frontiers)
        known_after = int((self._state.grid != -1).sum())
        outcome = AttemptOutcome(
            reachable=True,
            path_length_m=float(executed_length_m),
            delta_known_cells=known_after - known_before,
            frontier_count_before=frontier_count_before,
            frontier_count_after=frontier_count_after,
            planned_path_length_m=float(plan.length_m),
        )

        reward = float(outcome.delta_known_cells) - 0.1 * float(outcome.path_length_m)
        info = {
            "attempt": outcome,
            "requested_target_xy": (tx, ty),
            "resolved_target_xy": (float(resolved_xy[0]), float(resolved_xy[1])),
            "target_yaw": (
                None if effective_target_yaw is None else float(effective_target_yaw)
            ),
            "auto_frontier_yaw": bool(auto_frontier_yaw),
            "snapped_goal": bool(snapped_goal),
            "intermediate_poses": list(self._intermediate_poses),
            "intermediate_capture_times_s": list(
                self._intermediate_capture_times_s
            ),
            "execution_start_time_s": execution_start_time_s,
            "execution_end_time_s": float(self._time_s),
            "configured_motion_budget_m": (
                self._max_step_distance_m
                if step_budget_m is None
                else float(step_budget_m)
            ),
            "execution_contact_event": contact_label,
            "execution_contact_xy": contact_xy,
            "wall_collision_events": int(self._wall_collision_events),
        }
        if self._planner_map_source == "belief_free":
            info.update(
                {
                    "planner_contract": self.planner_contract,
                    "planning_reachable": True,
                    "planning_failure_reason": None,
                    "planned_path_grid": [
                        (int(point[0]), int(point[1])) for point in plan.path
                    ],
                    "executed_path_world_xy": list(self._last_plan_world_xy),
                }
            )
        obs = self._make_obs()
        return obs, reward, False, info

    def _frontier_observation_yaw(
        self,
        goal: Tuple[int, int],
        *,
        search_radius_cells: int = 5,
        unknown_radius_cells: int = 5,
    ) -> Optional[float]:
        """Belief-only viewing yaw from a nearby free frontier into unknown.

        Limited-FOV sensors must turn toward the unexplored side after reaching
        a frontier.  Without this, a zero-length repeat action preserves the
        arrival heading and can leave the unknown pocket permanently behind the
        sensor.  The direction is computed solely from the robot's occupancy
        belief; ground truth is never consulted.
        """

        grid = self._state.grid
        height, width = grid.shape
        goal_x, goal_y = int(goal[0]), int(goal[1])
        candidates: List[Tuple[int, int, int]] = []
        radius = max(int(search_radius_cells), 0)
        for y in range(max(0, goal_y - radius), min(height, goal_y + radius + 1)):
            for x in range(max(0, goal_x - radius), min(width, goal_x + radius + 1)):
                if int(grid[y, x]) != 0:
                    continue
                has_unknown = any(
                    0 <= nx < width
                    and 0 <= ny < height
                    and int(grid[ny, nx]) == -1
                    for nx, ny in (
                        (x + 1, y),
                        (x - 1, y),
                        (x, y + 1),
                        (x, y - 1),
                    )
                )
                if has_unknown:
                    candidates.append(((x - goal_x) ** 2 + (y - goal_y) ** 2, x, y))
        if not candidates:
            return None
        _, frontier_x, frontier_y = min(candidates)

        unknown_radius = max(int(unknown_radius_cells), 1)
        unknown_cells = []
        for y in range(
            max(0, frontier_y - unknown_radius),
            min(height, frontier_y + unknown_radius + 1),
        ):
            for x in range(
                max(0, frontier_x - unknown_radius),
                min(width, frontier_x + unknown_radius + 1),
            ):
                if int(grid[y, x]) == -1:
                    unknown_cells.append((x, y))
        if not unknown_cells:
            return None

        source_x, source_y = self._state.grid_to_world(frontier_x, frontier_y)
        target_world = [
            self._state.grid_to_world(x, y) for x, y in unknown_cells
        ]
        target_x = float(sum(point[0] for point in target_world) / len(target_world))
        target_y = float(sum(point[1] for point in target_world) / len(target_world))
        delta_x = target_x - float(source_x)
        delta_y = target_y - float(source_y)
        if abs(delta_x) + abs(delta_y) <= 1.0e-12:
            return None
        return float(math.atan2(delta_y, delta_x))

    def _resolve_execution_path(
        self,
        plan: PlanResult,
        *,
        max_distance_m: Optional[float] = None,
    ) -> Tuple[List[Tuple[int, int]], float, Optional[Tuple[int, int]], Optional[str]]:
        """Shared segment-wise physical referee for laser-only and blind-spot execution.

        Walks cell-by-cell along ``plan.path`` within the step movement budget,
        stopping before the first visual brake, blind-spot contact, or ordinary
        physical wall in ``self._execution_gt_grid()``.
        """
        raw_path = [tuple(int(v) for v in p) for p in plan.path]
        if len(raw_path) < 2:
            return raw_path, 0.0, None, None
        distance_cap = self._max_step_distance_m if max_distance_m is None else max_distance_m
        if distance_cap is not None and distance_cap < 0.0:
            distance_cap = None
        cap_m = math.inf if distance_cap is None else float(distance_cap)
        res = max(float(self._state.resolution), 1e-6)
        gt_occ = self._execution_gt_grid()
        h, w = gt_occ.shape
        bs = self._blind_spots
        kept: List[Tuple[int, int]] = [raw_path[0]]
        length = 0.0
        for i in range(1, len(raw_path)):
            seg = bresenham(raw_path[i - 1][0], raw_path[i - 1][1], raw_path[i][0], raw_path[i][1])
            for cx, cy in seg[1:]:
                if length >= cap_m:
                    return kept, float(length), None, None
                px, py = kept[-1]
                advance = math.hypot(float(cx - px), float(cy - py)) * res
                if 0 <= cx < w and 0 <= cy < h:
                    if bs is not None and bs._vision_stop_marked(cx, cy):
                        return kept, float(length), (cx, cy), "vision_stop"
                    if length + 0.5 * advance > cap_m:
                        return kept, float(length), None, None
                    if bs is not None and bs.static.contact_capable[cy, cx]:
                        label = bs.LABELS.get(int(bs.static.label[cy, cx]), "other")
                        return kept, float(length), (cx, cy), label
                    if int(gt_occ[cy, cx]) != 0:
                        return kept, float(length), (cx, cy), "wall"
                if length + advance > cap_m:
                    return kept, float(length), None, None
                length += advance
                kept.append((cx, cy))
        return kept, float(length), None, None

    def _apply_plan(
        self,
        plan: PlanResult,
        final_yaw: Optional[float] = None,
        *,
        max_distance_m: Optional[float] = None,
    ) -> float:
        executed_length_m, _, _ = self._apply_plan_with_referee(
            plan,
            final_yaw=final_yaw,
            max_distance_m=max_distance_m,
        )
        return float(executed_length_m)

    def _apply_plan_with_referee(
        self,
        plan: PlanResult,
        final_yaw: Optional[float] = None,
        *,
        max_distance_m: Optional[float] = None,
    ) -> Tuple[float, Optional[Tuple[int, int]], Optional[str]]:
        path, executed_length, contact_xy, contact_label = self._resolve_execution_path(
            plan,
            max_distance_m=max_distance_m,
        )

        length = 0.0
        res = max(float(self._state.resolution), 1e-6)
        cumulative_lengths = [0.0]
        for i in range(1, len(path)):
            gx0, gy0 = path[i - 1]
            gx1, gy1 = path[i]
            length += math.hypot(float(gx1 - gx0), float(gy1 - gy0)) * res
            cumulative_lengths.append(float(length))

        execution_start_time_s = float(self._time_s)
        if len(path) <= 1 or length <= 0.0:
            dt = 0.0
        else:
            dt = length / max(self._nominal_speed_mps, 1e-3)
            if self._step_time_noise > 0.0:
                dt = float(max(0.0, dt + self._rng.normal(0.0, self._step_time_noise)))
        self._time_s += dt
        world_path = [
            tuple(float(v) for v in self._state.grid_to_world(int(gx), int(gy)))
            for gx, gy in path
        ]
        self._last_plan_world_xy = world_path
        if not self._trajectory_world_xy and world_path:
            self._trajectory_world_xy = [world_path[0]]
        for point in world_path[1:]:
            if not self._trajectory_world_xy or self._trajectory_world_xy[-1] != point:
                self._trajectory_world_xy.append(point)
        self._trajectory_world_xy = self._trajectory_world_xy[-2048:]

        # Scan at intermediate waypoints to update explored area along the path.
        # Tree search branch sims (fast_scan) skip intermediate scans entirely:
        # only the final destination scan is needed for target_region_outcome and
        # coverage_gain.  Skipping intermediate scans saves ~4 lidar ray-trace
        # calls per step (~18000 cell updates each).
        skip_f = getattr(self, "_fast_scan", False)
        n_pts = len(path)
        scan_interval = max(1, n_pts // 4)  # ~4 scans along the path
        self._intermediate_poses = []
        self._intermediate_capture_times_s = []
        for i in range(0, n_pts - 1, scan_interval):
            gx_i, gy_i = path[i]
            x_i, y_i = self._state.grid_to_world(gx_i, gy_i)
            if i + 1 < n_pts:
                nx, ny = path[i + 1]
                wx_next, wy_next = self._state.grid_to_world(nx, ny)
                yaw_i = float(np.arctan2(wy_next - y_i, wx_next - x_i))
            else:
                yaw_i = float(self._pose[2])
            self._pose = (float(x_i), float(y_i), yaw_i)
            self._intermediate_poses.append(self._pose)
            path_fraction = float(cumulative_lengths[i] / max(length, 1.0e-12))
            self._intermediate_capture_times_s.append(
                float(execution_start_time_s + dt * path_fraction)
            )
            if not skip_f:
                self._scan_once(
                    capture_time_s=self._intermediate_capture_times_s[-1]
                )

        # Final pose at destination
        gx, gy = path[-1]
        x, y = self._state.grid_to_world(gx, gy)
        yaw = float(self._pose[2])
        if final_yaw is not None:
            yaw = float(final_yaw)
        elif len(path) >= 2:
            px, py = path[-2]
            wx0, wy0 = self._state.grid_to_world(px, py)
            wx1, wy1 = self._state.grid_to_world(gx, gy)
            yaw = float(np.arctan2(wy1 - wy0, wx1 - wx0))
        self._pose = (float(x), float(y), float(yaw))
        return float(length), contact_xy, contact_label

    def revoke_visual_risk(self, cell_xy: Optional[Tuple[int, int]] = None) -> int:
        """Revoke a local visual false-positive alert and invalidate the belief plan cache."""
        if self._blind_spots is None:
            return 0
        cleared = int(self._blind_spots.revoke_visual_risk(cell_xy))
        self._belief_plan_cache.clear()
        return cleared

    def _plan_to_reachable_goal(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        *,
        planning_belief_grid: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[PlanResult], Tuple[int, int], bool]:
        if self._planner_map_source == "belief_free":
            if planning_belief_grid is None:
                planning_grid = self._belief_planning_grid(
                    include_ground_truth_constraints=False
                )
            else:
                planning_grid = belief_free_planning_grid(
                    np.asarray(planning_belief_grid),
                    resolution=self._state.resolution,
                    inflation_radius_m=self._planner_inflation_radius_m,
                    ground_truth_grid=None,
                )
            return self._plan_on_belief_grid(
                planning_grid,
                start,
                goal,
                include_ground_truth_constraints=False,
                use_cache=planning_belief_grid is None,
            )

        # Preserve the historical ground-truth planner and its cache exactly
        # for legacy/guohua_v1 replay compatibility.
        global _PLAN_ASTAR_CACHE, _PLAN_GENERATION
        plan_gen = _PLAN_GENERATION
        cache_key = (plan_gen, start[0], start[1], goal[0], goal[1])
        cached = _PLAN_ASTAR_CACHE.get(cache_key)
        if cached is not None:
            path_tuple, length_m, resolved_goal, snapped = cached
            if path_tuple is None:
                return None, resolved_goal, snapped
            return PlanResult(path=list(path_tuple), length_m=length_m), resolved_goal, snapped

        plan = fast_astar_on_grid(self._nav_gt.grid, start, goal, self._state.resolution, downsample=self._planner_downsample)
        if plan is not None:
            _PLAN_ASTAR_CACHE[cache_key] = (tuple(tuple(p) for p in plan.path), plan.length_m, goal, False)
            return plan, goal, False

        radius_cells = int(np.ceil(self._target_snap_radius_m / max(self._state.resolution, 1e-6)))
        if radius_cells <= 0:
            _PLAN_ASTAR_CACHE[cache_key] = (None, 0.0, goal, False)
            return None, goal, False

        gx, gy = goal
        h, w = self._nav_gt.grid.shape
        candidates = []
        for ny in range(max(0, gy - radius_cells), min(h, gy + radius_cells + 1)):
            for nx in range(max(0, gx - radius_cells), min(w, gx + radius_cells + 1)):
                if self._nav_gt.grid[ny, nx] == 1:
                    continue
                dist_sq = float((nx - gx) ** 2 + (ny - gy) ** 2)
                if dist_sq > float(radius_cells * radius_cells):
                    continue
                candidates.append((dist_sq, nx, ny))
        candidates.sort(key=lambda item: item[0])

        snap_cache_key = (plan_gen, start[0], start[1], goal[0], goal[1], -1)  # -1 = snap
        cached_snap = _PLAN_ASTAR_CACHE.get(snap_cache_key)
        if cached_snap is not None:
            path_tuple, length_m, resolved_goal, snapped = cached_snap
            if path_tuple is None:
                return None, resolved_goal, snapped
            return PlanResult(path=list(path_tuple), length_m=length_m), resolved_goal, snapped

        for _, nx, ny in candidates:
            candidate_goal = (int(nx), int(ny))
            plan = fast_astar_on_grid(self._nav_gt.grid, start, candidate_goal, self._state.resolution, downsample=self._planner_downsample)
            if plan is not None:
                _PLAN_ASTAR_CACHE[snap_cache_key] = (tuple(tuple(p) for p in plan.path), plan.length_m, candidate_goal, candidate_goal != goal)
                return plan, candidate_goal, candidate_goal != goal

        _PLAN_ASTAR_CACHE[cache_key] = (None, 0.0, goal, False)
        return None, goal, False

    def _belief_planning_grid(
        self,
        *,
        include_ground_truth_constraints: bool,
    ) -> np.ndarray:
        return belief_free_planning_grid(
            self._state.grid,
            resolution=self._state.resolution,
            inflation_radius_m=self._planner_inflation_radius_m,
            ground_truth_grid=(
                self._execution_gt_grid() if include_ground_truth_constraints else None
            ),
        )

    def _plan_on_belief_grid(
        self,
        planning_grid: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        *,
        include_ground_truth_constraints: bool,
        use_cache: bool = True,
        avoid_tiers_override: Optional[List[np.ndarray]] = None,
    ) -> Tuple[Optional[PlanResult], Tuple[int, int], bool]:
        """Plan and snap only within explicitly traversable belief cells."""

        risk_ver = (
            self._blind_spots.ttt_version()
            if self._blind_spots is not None
            else (-1, 0)
        )
        cache_key = (
            bool(include_ground_truth_constraints),
            int(start[0]),
            int(start[1]),
            int(goal[0]),
            int(goal[1]),
            risk_ver,
        )
        effective_cache = bool(use_cache and avoid_tiers_override is None)
        if effective_cache and cache_key in self._belief_plan_cache:
            path_tuple, length_m, resolved_goal, snapped = self._belief_plan_cache[
                cache_key
            ]
            if path_tuple is None:
                return None, resolved_goal, snapped
            return (
                PlanResult(path=list(path_tuple), length_m=float(length_m)),
                resolved_goal,
                snapped,
            )

        plan = None
        if avoid_tiers_override is not None:
            avoid_tiers = list(avoid_tiers_override)
        elif self._blind_spots is not None:
            avoid_tiers = self._blind_spots.ttt_avoid_tiers()
        else:
            avoid_tiers = []
        import os as _os
        use_soft_cost = (
            avoid_tiers_override is None
            and self._blind_spots is not None
            and _os.environ.get("V13_SOFT_COST_ASTAR", "0") == "1"
        )
        if avoid_tiers:
            sx_i, sy_i = int(start[0]), int(start[1])
            # Pass 0: fast binary C-A* avoiding all observed risk cells (tier 0)
            tier0 = avoid_tiers[0]
            if tier0 is not None and bool(tier0.any()):
                safe_grid = np.where(tier0, 1, planning_grid).astype(np.int8, copy=False)
                if 0 <= sy_i < safe_grid.shape[0] and 0 <= sx_i < safe_grid.shape[1]:
                    safe_grid[sy_i, sx_i] = 0
                plan = fast_astar_on_grid(
                    safe_grid,
                    start,
                    goal,
                    self._state.resolution,
                    downsample=self._planner_downsample,
                )
            # Continuous soft-cost A* fallback when tier-0 is blocked: preserves
            # continuous risk-aware detouring across drop/glass/overhang/low instead
            # of throwing away overhang/low avoidance completely.
            if plan is None and use_soft_cost:
                cost_grid = self._blind_spots.ttt_soft_cost_grid()
                if cost_grid is not None:
                    # Keep confirmed drop/cliff hard-blocked on the first weighted attempt
                    hard_drop = avoid_tiers[-1] if len(avoid_tiers) >= 3 else None
                    w_grid = planning_grid
                    if hard_drop is not None and bool(hard_drop.any()):
                        w_grid = np.where(hard_drop, 1, planning_grid).astype(np.int8, copy=False)
                        if 0 <= sy_i < w_grid.shape[0] and 0 <= sx_i < w_grid.shape[1]:
                            w_grid[sy_i, sx_i] = 0
                    plan = weighted_astar_on_grid(
                        w_grid,
                        cost_grid,
                        start,
                        goal,
                        self._state.resolution,
                        downsample=self._planner_downsample,
                    )
                    if plan is None and hard_drop is not None:
                        plan = weighted_astar_on_grid(
                            planning_grid,
                            cost_grid,
                            start,
                            goal,
                            self._state.resolution,
                            downsample=self._planner_downsample,
                        )
            # Remaining binary relaxation tiers (fatal -> drop_only) if soft-cost off or fallback needed
            if plan is None:
                for avoid_mask in avoid_tiers[1:]:
                    if avoid_mask is None or not bool(avoid_mask.any()):
                        continue
                    safe_grid = np.where(avoid_mask, 1, planning_grid).astype(np.int8, copy=False)
                    if 0 <= sy_i < safe_grid.shape[0] and 0 <= sx_i < safe_grid.shape[1]:
                        safe_grid[sy_i, sx_i] = 0
                    plan = fast_astar_on_grid(
                        safe_grid,
                        start,
                        goal,
                        self._state.resolution,
                        downsample=self._planner_downsample,
                    )
                    if plan is not None:
                        break
        if plan is None:
            plan = fast_astar_on_grid(
                planning_grid,
                start,
                goal,
                self._state.resolution,
                downsample=self._planner_downsample,
            )
        if plan is not None:
            if effective_cache:
                self._belief_plan_cache[cache_key] = (
                    tuple(tuple(point) for point in plan.path),
                    float(plan.length_m),
                    goal,
                    False,
                )
            return plan, goal, False

        radius_cells = int(
            np.ceil(
                self._target_snap_radius_m
                / max(float(self._state.resolution), 1.0e-6)
            )
        )
        if radius_cells > 0:
            goal_x, goal_y = int(goal[0]), int(goal[1])
            height, width = planning_grid.shape
            candidates = []
            for candidate_y in range(
                max(0, goal_y - radius_cells),
                min(height, goal_y + radius_cells + 1),
            ):
                for candidate_x in range(
                    max(0, goal_x - radius_cells),
                    min(width, goal_x + radius_cells + 1),
                ):
                    if int(planning_grid[candidate_y, candidate_x]) != 0:
                        continue
                    distance_sq = float(
                        (candidate_x - goal_x) ** 2
                        + (candidate_y - goal_y) ** 2
                    )
                    if distance_sq > float(radius_cells * radius_cells):
                        continue
                    candidates.append(
                        (distance_sq, int(candidate_x), int(candidate_y))
                    )
            candidates.sort(key=lambda item: item[0])
            for _, candidate_x, candidate_y in candidates:
                candidate_goal = (candidate_x, candidate_y)
                plan = fast_astar_on_grid(
                    planning_grid,
                    start,
                    candidate_goal,
                    self._state.resolution,
                    downsample=self._planner_downsample,
                )
                if plan is None:
                    continue
                if effective_cache:
                    self._belief_plan_cache[cache_key] = (
                        tuple(tuple(point) for point in plan.path),
                        float(plan.length_m),
                        candidate_goal,
                        candidate_goal != goal,
                    )
                return plan, candidate_goal, candidate_goal != goal

        if effective_cache:
            self._belief_plan_cache[cache_key] = (None, 0.0, goal, False)
        return None, goal, False

    def belief_target_is_reachable(
        self,
        target_xy: Tuple[float, float],
        *,
        planning_belief_grid: Optional[np.ndarray] = None,
        start_pose_xy: Optional[Tuple[float, float]] = None,
        disabled: Optional[bool] = None,
        avoid_tiers: Optional[List[np.ndarray]] = None,
    ) -> bool:
        """Return model-visible reachability without consulting ground truth."""

        if self._planner_map_source != "belief_free":
            return True
        is_disabled = (
            bool(disabled)
            if disabled is not None
            else (self._blind_spots is not None and self._blind_spots.disabled)
        )
        if is_disabled:
            return False
        sx_world, sy_world = (
            (float(start_pose_xy[0]), float(start_pose_xy[1]))
            if start_pose_xy is not None
            else (self._pose[0], self._pose[1])
        )
        start = self._state.world_to_grid(sx_world, sy_world)
        goal = self._state.world_to_grid(float(target_xy[0]), float(target_xy[1]))
        if planning_belief_grid is None:
            planning_grid = self._belief_planning_grid(
                include_ground_truth_constraints=False
            )
        else:
            planning_grid = belief_free_planning_grid(
                np.asarray(planning_belief_grid),
                resolution=self._state.resolution,
                inflation_radius_m=self._planner_inflation_radius_m,
                ground_truth_grid=None,
            )
        plan, _, _ = self._plan_on_belief_grid(
            planning_grid,
            start,
            goal,
            include_ground_truth_constraints=False,
            use_cache=(planning_belief_grid is None and start_pose_xy is None and avoid_tiers is None),
            avoid_tiers_override=avoid_tiers,
        )
        return plan is not None

    def _clamp_pose_to_map_bounds(self, pose_xy_yaw: Tuple[float, float, float]) -> Tuple[float, float, float]:
        x, y, yaw = (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2]))
        ox, oy = self._state.origin_xy
        max_x = ox + (self._state.width - 0.5) * self._state.resolution
        max_y = oy + (self._state.height - 0.5) * self._state.resolution
        min_x = ox + 0.5 * self._state.resolution
        min_y = oy + 0.5 * self._state.resolution
        return (
            float(np.clip(x, min_x, max_x)),
            float(np.clip(y, min_y, max_y)),
            float(yaw),
        )

    def _scan_once(
        self,
        *,
        skip_frontier: bool = False,
        capture_time_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        if self._scan_source == "grid":
            rays = make_lidar_rays(self._state, self._pose, self._lidar_angles, self._lidar_max_range_m)
            observed_cells = update_from_lidar_rays(
                self._state,
                (
                    self._perception_gt.grid
                    if self._blind_spots is None
                    else self._blind_spots.perception_grid
                ),
                rays,
            )
            if self._blind_spots is not None:
                self._blind_spots.apply_vision_correction(
                    self._state.grid,
                    self._pose,
                    self._state.world_to_grid,
                    float(self._state.resolution),
                )
        else:
            assert self._scan_provider is not None
            scan = self._scan_provider(self._pose)
            ranges_m = np.asarray(scan.get("ranges_m"), dtype=np.float32).reshape(-1)
            hit_mask = np.asarray(scan.get("hit_mask"), dtype=bool).reshape(-1)
            if ranges_m.shape[0] != self._lidar_angles.shape[0] or hit_mask.shape[0] != self._lidar_angles.shape[0]:
                raise ValueError(
                    "habitat lidar scan beam count must match lidar_num_beams: "
                    f"expected {self._lidar_angles.shape[0]}, got ranges={ranges_m.shape[0]}, hits={hit_mask.shape[0]}"
                )
            observed_cells = update_from_range_scan(
                self._state,
                self._pose,
                self._lidar_angles,
                ranges_m,
                hit_mask,
                self._lidar_max_range_m,
            )
        event_time_s = (
            float(self._time_s)
            if capture_time_s is None
            else float(capture_time_s)
        )
        if not math.isfinite(event_time_s) or event_time_s < 0.0:
            raise ValueError("scan capture_time_s must be finite and nonnegative")
        event = {
            "scan_event_schema": "lite_grid_scan_cells.v1",
            "capture_time_s": event_time_s,
            "scan_source": str(self._scan_source),
            "observed_cells_rc": tuple(sorted(observed_cells)),
            "observed_cell_count": int(len(observed_cells)),
        }
        if self._record_observation_events:
            self._observation_scan_events.append(event)
        self._belief_plan_cache.clear()
        if skip_frontier:
            return dict(event)
        self._last_frontiers = find_frontier_clusters(
            self._state.grid.astype(np.int16),
            grid_to_world=self._state.grid_to_world,
            min_cluster_size=self._min_frontier_cluster_size,
            max_cluster_size=self._frontier_segment_size_cells,
            representative_mode=self._frontier_representative_mode,
            standoff_distance_m=self._frontier_standoff_distance_m,
            resolution_m=self._state.resolution,
            min_spacing_m=self._frontier_min_spacing_m,
        )
        # If no frontiers found, relax the cluster size filter to find smaller
        # frontier clusters (e.g., narrow passages, small openings)
        if not self._last_frontiers:
            self._last_frontiers = find_frontier_clusters(
                self._state.grid.astype(np.int16),
                grid_to_world=self._state.grid_to_world,
                min_cluster_size=self._frontier_fallback_min_cluster_size,
                max_cluster_size=self._frontier_segment_size_cells,
                representative_mode=self._frontier_representative_mode,
                standoff_distance_m=self._frontier_standoff_distance_m,
                resolution_m=self._state.resolution,
                min_spacing_m=self._frontier_min_spacing_m,
            )
        return dict(event)

    def _normalize_occupancy(self) -> np.ndarray:
        grid = self._state.grid.astype(np.int16, copy=True)
        grid[grid > 0] = 1
        return grid

    def _estimate_frontier_info_gain(self, cluster: FrontierCluster2D, cap_cells: int = 1000) -> float:
        """Absolute size of the unknown pocket behind this frontier, in [0, 1].

        BFS into the contiguous unknown region seeded by the cluster's adjacent
        4-neighbor unknown cells, capped at ``cap_cells`` (the one-step
        revealable scale).
        The previous implementation returned unknown-neighbor count DIVIDED BY
        cluster size, i.e. a per-cell density that is near-constant for every
        frontier (frontier cells border unknown space by definition) and that
        normalizes away the magnitude signal — a 2-cell wall crack and a wide
        doorway into a hall scored the same. Measured on clean one-step labels
        it carried no within-row ranking signal (spearman vs real coverage
        gain ~ -0.05), while raw cluster size reached +0.37.
        """
        from collections import deque

        if _os_v11.environ.get("LITE_V11_FAST") == "1":
            # v11: order-independent equivalent (the capped BFS count equals
            # min(|seed cells + reachable unknown cells|, cap)); numba flood fill.
            cells = np.ascontiguousarray(np.asarray(cluster.cells, dtype=np.int64).reshape(-1, 2))
            unknown = np.ascontiguousarray(self._state.grid == -1)
            count = _v11_infogain_count(unknown, cells, int(cap_cells))
            return float(min(count / float(cap_cells), 1.0))
        grid = self._normalize_occupancy()
        h, w = grid.shape
        seen: set = set()
        queue: deque = deque()
        for cell in cluster.cells:
            x = int(cell[0])
            y = int(cell[1])
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if (nx, ny) in seen:
                    continue
                if 0 <= nx < w and 0 <= ny < h and grid[ny, nx] == -1:
                    seen.add((nx, ny))
                    queue.append((nx, ny))
        while queue and len(seen) < cap_cells:
            x, y = queue.popleft()
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if (nx, ny) in seen:
                    continue
                if 0 <= nx < w and 0 <= ny < h and grid[ny, nx] == -1:
                    seen.add((nx, ny))
                    queue.append((nx, ny))
                    if len(seen) >= cap_cells:
                        break
        return float(min(len(seen) / float(cap_cells), 1.0))

    def _frontier_to_dict(self, frontier_id: int, cluster: FrontierCluster2D) -> Dict[str, Any]:
        points = []
        for cell in cluster.cells:
            wx, wy = self._state.grid_to_world(int(cell[0]), int(cell[1]))
            points.append((float(wx), float(wy), 0.0))
        return {
            "id": int(frontier_id),
            "centroid": (float(cluster.centroid_xy[0]), float(cluster.centroid_xy[1]), 0.0),
            "size": int(cluster.cells.shape[0]),
            "info_gain": self._estimate_frontier_info_gain(cluster),
            "structure_coefficient": 0.5,
            "hazard_coefficient": 0.0,
            "objective_coefficient": 0.0,
            "associated_semantic_id": 0,
            "associated_semantic_name": "",
            "associated_semantic_category": "",
            "frontier_points": points,
        }

    def _make_obs(self) -> Dict[str, Any]:
        frontier_clusters = [self._frontier_to_dict(i, c) for i, c in enumerate(self._last_frontiers)]
        return {
            "time_s": float(self._time_s),
            "pose": tuple(float(v) for v in self._pose),
            "occupancy": self._normalize_occupancy(),
            "frontiers": [c.centroid_xy for c in self._last_frontiers],
            "frontier_clusters": frontier_clusters,
            "last_plan_world_xy": [tuple(float(v) for v in point) for point in self._last_plan_world_xy],
            "trajectory_world_xy": [tuple(float(v) for v in point) for point in self._trajectory_world_xy],
        }


# ---- v11 fast-path helpers (enabled only with LITE_V11_FAST=1) ----
import os as _os_v11

_V11_INFOGAIN = None


def _v11_infogain_count(unknown, cells, cap):
    global _V11_INFOGAIN
    if _V11_INFOGAIN is None:
        import numba

        @numba.njit(cache=False)
        def _count(unknown, cells, cap):
            h, w = unknown.shape
            seen = np.zeros((h, w), dtype=np.bool_)
            stack = np.empty((h * w + 4, 2), dtype=np.int64)
            top = 0
            n = 0
            for k in range(cells.shape[0]):
                x = cells[k, 0]; y = cells[k, 1]
                for d in range(4):
                    nx = x + 1 if d == 0 else (x - 1 if d == 1 else x)
                    ny = y if d < 2 else (y + 1 if d == 2 else y - 1)
                    if 0 <= nx < w and 0 <= ny < h and unknown[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack[top, 0] = nx; stack[top, 1] = ny; top += 1
                        n += 1
            while top > 0 and n < cap:
                top -= 1
                x = stack[top, 0]; y = stack[top, 1]
                for d in range(4):
                    nx = x + 1 if d == 0 else (x - 1 if d == 1 else x)
                    ny = y if d < 2 else (y + 1 if d == 2 else y - 1)
                    if 0 <= nx < w and 0 <= ny < h and unknown[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack[top, 0] = nx; stack[top, 1] = ny; top += 1
                        n += 1
                        if n >= cap:
                            break
            return n

        _V11_INFOGAIN = _count
    return _V11_INFOGAIN(unknown, cells, cap)
