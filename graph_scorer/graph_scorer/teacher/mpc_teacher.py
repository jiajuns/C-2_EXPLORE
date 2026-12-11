from __future__ import annotations

import threading as _threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from graph_scorer.assignment import solve_assignment
from graph_scorer.teacher.frontier_region import OUTCOME_CLEARED_BY_SELF
from graph_scorer.teacher.utility_teacher import DEFAULT_TEACHER_WEIGHTS

try:
    from simulation_habitat.st_entrygraph_lite.env import next_plan_generation as _next_plan_gen
except ImportError:
    _next_plan_gen = lambda: 0


def enumerate_joint_actions(
    robot_names: Sequence[str],
    candidates: Mapping[str, Sequence["FrontierCandidate"]],
    *,
    forced_map: Optional[Mapping[str, "FrontierCandidate"]] = None,
    enforce_unique_frontiers: bool = True,
) -> List[Dict[str, Optional["FrontierCandidate"]]]:
    """Enumerate legal joint first-step actions over per-robot candidate lists."""
    ordered_candidates: List[List[Optional[FrontierCandidate]]] = []
    for robot_name in robot_names:
        if forced_map and robot_name in forced_map:
            ordered_candidates.append([forced_map[robot_name]])
            continue
        options = list(candidates.get(robot_name, []))
        if not options:
            ordered_candidates.append([None])
        else:
            ordered_candidates.append(options + [None])

    actions: List[Dict[str, Optional[FrontierCandidate]]] = []

    def backtrack(index: int, current: Dict[str, Optional[FrontierCandidate]], used_frontiers: set[int]) -> None:
        if index >= len(robot_names):
            actions.append(dict(current))
            return
        robot_name = robot_names[index]
        for option in ordered_candidates[index]:
            frontier_index = None if option is None else int(option.frontier_index)
            if enforce_unique_frontiers and frontier_index is not None and frontier_index in used_frontiers:
                continue
            current[robot_name] = option
            if frontier_index is None:
                backtrack(index + 1, current, used_frontiers)
            else:
                used_frontiers.add(frontier_index)
                backtrack(index + 1, current, used_frontiers)
                used_frontiers.remove(frontier_index)
        current.pop(robot_name, None)

    backtrack(0, {}, set())
    return actions


@dataclass(frozen=True)
class FrontierCandidate:
    frontier_index: int
    target_xy: Tuple[float, float]


@dataclass(frozen=True)
class MPCPlannerConfig:
    horizon_steps: int = 3
    beam_width: int = 6
    candidate_limit: int = 4
    discount: float = 0.9
    idle_penalty: float = 0.2
    enforce_unique_frontiers: bool = True
    teacher_weights: Optional[Dict[str, float]] = None
    # Tiebreaker: tiny preference for closer frontiers when scores are near-equal.
    # Applied at the final teacher_score level only (not during search), so the
    # MPC planner's internal ranking is unaffected. 1e-6 per meter is enough to
    # break Hungarian ties without skewing meaningful score differences.
    tiebreaker_distance_alpha: float = 1e-4
    # Phase D: progressive beam — narrower at deeper levels for speed
    beam_narrowing: tuple[float, ...] = (1.0, 0.6, 0.4)
    prune_threshold: float = 0.5


@dataclass
class PlannerNode:
    actions: List[Dict[str, Optional[FrontierCandidate]]] = field(default_factory=list)
    total_return: float = 0.0
    first_action: Optional[Dict[str, Optional[FrontierCandidate]]] = None
    first_labels: Optional[Dict[str, Dict[str, float | int]]] = None


@dataclass
class PlannerResult:
    teacher_scores: torch.Tensor
    teacher_assignment: torch.Tensor
    execution_targets: Dict[str, Optional[Tuple[float, float]]]
    execution_frontier_indices: Dict[str, int]
    labels: Dict[str, torch.Tensor]
    debug: Dict[str, Any]


class MPCOracleTeacher:
    def __init__(
        self,
        *,
        robot_names: Sequence[str],
        labeler,
        env_builder: Callable[[Sequence[Mapping[str, Optional[Tuple[float, float]]]]], Any],
        step_fn: Callable[[Any, Mapping[str, Optional[Tuple[float, float]]]], Any],
        future_candidate_selector: Callable[[Any, Sequence[str], int], Dict[str, List[FrontierCandidate]]],
        execute_repeat: int,
        config: Optional[MPCPlannerConfig] = None,
    ):
        self.robot_names = list(robot_names)
        self.labeler = labeler
        self.env_builder = env_builder
        self.step_fn = step_fn
        self.future_candidate_selector = future_candidate_selector
        self.execute_repeat = max(1, int(execute_repeat))
        self.config = config or MPCPlannerConfig()
        self.weights = dict(DEFAULT_TEACHER_WEIGHTS)
        if self.config.teacher_weights:
            self.weights.update(self.config.teacher_weights)
        # Per-plan depth-0 simulation cache (populated/garbage-collected by plan())
        self._depth0_cache: Dict[frozenset, Tuple[Dict[str, Dict[str, float | int]], float]] = {}
        self._depth0_lock = _threading.Lock()

    def plan(
        self,
        *,
        valid_mask: torch.Tensor,
        current_candidates: Mapping[str, Sequence[FrontierCandidate]],
    ) -> PlannerResult:
        num_robots, num_frontiers = valid_mask.shape
        labels = self.labeler.init_label_tensors(num_robots, num_frontiers)
        teacher_scores = torch.full((num_robots, num_frontiers), fill_value=-1e9, dtype=torch.float32)

        # Refresh per-plan caches and bump A* generation
        with self._depth0_lock:
            self._depth0_cache.clear()
        _next_plan_gen()

        best_plan = self._search(
            root_candidates=current_candidates,
            forced_robot=None,
            forced_candidate=None,
        )

        debug_pairs: Dict[str, Any] = {}
        forced_tasks: List[Tuple[int, str, FrontierCandidate]] = []
        for ridx, robot_name in enumerate(self.robot_names):
            for candidate in current_candidates.get(robot_name, []):
                forced_tasks.append((ridx, robot_name, candidate))

        # Sequential execution of all force-tasks (no ThreadPoolExecutor).
        # TPE is unsafe here because _search() creates branch envs via env_builder()
        # which touches C++ extensions and is not thread-safe. Concurrent access
        # to _depth0_cache also corrupts the dict even with locks.
        for ridx, robot_name, candidate in forced_tasks:
            conditioned_plan = self._search(
                root_candidates=current_candidates,
                forced_robot=robot_name,
                forced_candidate=candidate,
            )
            fi = candidate.frontier_index
            pair_label = (conditioned_plan.first_labels or {}).get(robot_name)
            if pair_label is None:
                pair_label = self._default_unreachable_label()
            total_return = float(conditioned_plan.total_return)
            # Distance tiebreaker: tiny preference for closer frontiers so that
            # the Hungarian solver sees deterministic rank when scores are tied.
            dist = float(pair_label.get("remaining_distance", 0.0))
            total_return -= float(self.config.tiebreaker_distance_alpha) * dist
            teacher_scores[ridx, fi] = total_return
            labels["future_coverage_gain"][ridx, fi] = float(pair_label["future_coverage_gain"])
            labels["future_executed_path_length"][ridx, fi] = float(pair_label["future_executed_path_length"])
            labels["future_progress_rate"][ridx, fi] = float(pair_label["future_progress_rate"])
            labels["remaining_distance"][ridx, fi] = float(pair_label["remaining_distance"])
            labels["target_region_outcome"][ridx, fi] = int(pair_label["target_region_outcome"])
            debug_pairs[f"{robot_name}:{fi}"] = {
                "score": float(conditioned_plan.total_return),
                "target_xy": [float(candidate.target_xy[0]), float(candidate.target_xy[1])],
            }

        assignment_result = solve_assignment(teacher_scores, valid_mask=valid_mask, maximize=True)
        teacher_assignment = torch.full((num_robots,), -1, dtype=torch.long)
        for robot_idx, frontier_idx in assignment_result["assignments"].items():
            teacher_assignment[int(robot_idx)] = int(frontier_idx)

        execution_targets, execution_frontier_indices = self._assignment_to_execution(
            teacher_assignment=teacher_assignment,
            current_candidates=current_candidates,
        )

        return PlannerResult(
            teacher_scores=teacher_scores,
            teacher_assignment=teacher_assignment,
            execution_targets=execution_targets,
            execution_frontier_indices=execution_frontier_indices,
            labels=labels,
            debug={
                "best_return": float(best_plan.total_return),
                "best_frontiers": {k: int(v) for k, v in execution_frontier_indices.items()},
                "conditioned_pairs": debug_pairs,
                "planner_horizon": int(self.config.horizon_steps),
                "planner_beam_width": int(self.config.beam_width),
                "planner_candidate_limit": int(self.config.candidate_limit),
            },
        )

    def _search(
        self,
        *,
        root_candidates: Mapping[str, Sequence[FrontierCandidate]],
        forced_robot: Optional[str],
        forced_candidate: Optional[FrontierCandidate],
    ) -> PlannerNode:
        beam: List[PlannerNode] = [PlannerNode()]
        horizon = max(1, int(self.config.horizon_steps))
        beam_width = max(1, int(self.config.beam_width))
        discount = float(self.config.discount)

        import random as _random
        _rng = _random.Random(0)

        for depth in range(horizon):
            # Collect all (node_idx, joint_action) pairs to evaluate at this depth.
            tasks: list[tuple[int, Mapping[str, Optional[FrontierCandidate]]]] = []
            candidates_cache: dict[int, Any] = {}
            for node_idx, node in enumerate(beam):
                if depth == 0:
                    cand = self._normalize_candidates(root_candidates)
                else:
                    state_env = self.env_builder(node.actions)
                    try:
                        cand = self.future_candidate_selector(state_env, self.robot_names, int(self.config.candidate_limit))
                    finally:
                        self._safe_close(state_env)
                candidates_cache[node_idx] = cand
                forced_map = None
                if depth == 0 and forced_robot is not None and forced_candidate is not None:
                    forced_map = {forced_robot: forced_candidate}
                joint_actions = self._enumerate_joint_actions(cand, forced_map=forced_map)
                if not joint_actions:
                    joint_actions = [{name: None for name in self.robot_names}]
                for ja in joint_actions:
                    tasks.append((node_idx, ja))

            def _eval_task(node_idx: int, joint_action: Mapping[str, Optional[FrontierCandidate]]) -> Optional[tuple[int, float, Dict[str, Dict[str, float | int]]]]:
                """Simulate one (node, joint_action) branch. Returns None if cached."""
                node = beam[node_idx]
                if depth == 0:
                    ja_key = frozenset(
                        (name, cand_.frontier_index if cand_ is not None else -1)
                        for name, cand_ in joint_action.items()
                    )
                    with self._depth0_lock:
                        cached = self._depth0_cache.get(ja_key)
                    if cached is not None:
                        return None
                    branch_env = self.env_builder(node.actions)
                    setattr(branch_env, "_fast_scan", True)
                    try:
                        labels, reward = self._simulate_joint_action(branch_env, joint_action)
                    finally:
                        self._safe_close(branch_env)
                    with self._depth0_lock:
                        self._depth0_cache[ja_key] = (labels, reward)
                else:
                    branch_env = self.env_builder(node.actions)
                    setattr(branch_env, "_fast_scan", True)
                    try:
                        labels, reward = self._simulate_joint_action(branch_env, joint_action)
                    finally:
                        self._safe_close(branch_env)
                return node_idx, reward, labels

            children: List[PlannerNode] = []
            # Sequential evaluation (no inner ThreadPoolExecutor — nested TPEs race on
            # _depth0_cache when outer TPE calls _search concurrently).
            for ni, ja in tasks:
                result = _eval_task(ni, ja)
                if result is None:
                    # depth-0 cache hit: retrieve cached result
                    node = beam[ni]
                    ja_key = frozenset(
                        (name, cand.frontier_index if cand is not None else -1)
                        for name, cand in ja.items()
                    )
                    with self._depth0_lock:
                        cached = self._depth0_cache.get(ja_key)
                    if cached is not None:
                        labels, reward = cached
                        first_action = node.first_action if node.first_action is not None else dict(ja)
                        first_labels = node.first_labels if node.first_labels is not None else labels
                        children.append(PlannerNode(
                            actions=node.actions + [dict(ja)],
                            total_return=float(node.total_return + (discount ** depth) * reward),
                            first_action=first_action,
                            first_labels=first_labels,
                        ))
                    continue
                ni, reward, labels = result
                node = beam[ni]
                first_action = node.first_action if node.first_action is not None else dict(ja)
                first_labels = node.first_labels if node.first_labels is not None else labels
                children.append(PlannerNode(
                    actions=node.actions + [dict(ja)],
                    total_return=float(node.total_return + (discount ** depth) * reward),
                    first_action=first_action,
                    first_labels=first_labels,
                ))

            if not children:
                break
            children.sort(key=lambda item: float(item.total_return), reverse=True)
            # Phase D: prune branches that trail the best by > prune_threshold
            if depth > 0 and float(self.config.prune_threshold) > 0.0 and len(children) > 1:
                best_r = float(children[0].total_return)
                _pt = float(self.config.prune_threshold)
                children = [c for c in children if float(c.total_return) >= best_r - _pt]
            # Phase D: progressive beam narrowing at deeper depths
            _bw = max(1, int(beam_width * (self.config.beam_narrowing[depth] if depth < len(self.config.beam_narrowing) else 1.0)))
            beam = children[:_bw]

        if not beam:
            return PlannerNode(
                actions=[],
                total_return=0.0,
                first_action={name: None for name in self.robot_names},
                first_labels={},
            )
        return max(beam, key=lambda item: float(item.total_return))

    def _simulate_joint_action(
        self,
        env,
        joint_action: Mapping[str, Optional[FrontierCandidate]],
        *,
        repeat: Optional[int] = None,
    ) -> Tuple[Dict[str, Dict[str, float | int]], float]:
        get_snap = getattr(env, "get_planner_snapshot", env.get_visualization_state)
        before = get_snap()
        target_map = self._targets_from_action(joint_action)
        steps = max(1, repeat if repeat is not None else self.execute_repeat)
        for _ in range(steps):
            self.step_fn(env, target_map)
        after = get_snap()

        labels: Dict[str, Dict[str, float | int]] = {}
        total_reward = 0.0
        for robot_name in self.robot_names:
            candidate = joint_action.get(robot_name)
            if candidate is None:
                total_reward -= float(self.config.idle_penalty)
                continue
            label = self.labeler.label_pair_from_snapshots(before, after, robot_name, candidate.target_xy)
            labels[robot_name] = label
            total_reward += self._score_label(label)
        return labels, float(total_reward)

    def _score_label(self, label: Mapping[str, float | int]) -> float:
        outcome = int(label["target_region_outcome"])
        score = 0.0
        score += self.weights["w_gain"] * float(label["future_coverage_gain"])
        score += self.weights["w_progress"] * float(label["future_progress_rate"])
        score -= self.weights["w_path"] * float(label["future_executed_path_length"])
        score -= self.weights["w_remain"] * float(label["remaining_distance"])
        comm_quality = float(label.get("comm_quality", 0.0))
        comm_risk = float(label.get("comm_risk", 0.0))
        battery_drain = float(label.get("battery_drain", 0.0))
        compute_cost = float(label.get("compute_cost", 0.0))
        score += self.weights["w_comm_quality"] * comm_quality
        score -= self.weights["w_comm_risk"] * comm_risk
        score -= self.weights["w_battery_drain"] * battery_drain
        score -= self.weights["w_compute_cost"] * compute_cost
        if outcome == OUTCOME_CLEARED_BY_SELF:
            score += self.weights["w_clear"]
        return float(score)

    def _enumerate_joint_actions(
        self,
        candidates: Mapping[str, Sequence[FrontierCandidate]],
        *,
        forced_map: Optional[Mapping[str, FrontierCandidate]] = None,
    ) -> List[Dict[str, Optional[FrontierCandidate]]]:
        return enumerate_joint_actions(
            self.robot_names,
            candidates,
            forced_map=forced_map,
            enforce_unique_frontiers=bool(self.config.enforce_unique_frontiers),
        )

    def _targets_from_action(
        self,
        joint_action: Mapping[str, Optional[FrontierCandidate]],
    ) -> Dict[str, Optional[Tuple[float, float]]]:
        return {
            robot_name: None if candidate is None else (float(candidate.target_xy[0]), float(candidate.target_xy[1]))
            for robot_name, candidate in joint_action.items()
        }

    def _assignment_to_execution(
        self,
        *,
        teacher_assignment: torch.Tensor,
        current_candidates: Mapping[str, Sequence[FrontierCandidate]],
    ) -> Tuple[Dict[str, Optional[Tuple[float, float]]], Dict[str, int]]:
        execution_targets: Dict[str, Optional[Tuple[float, float]]] = {}
        execution_frontier_indices: Dict[str, int] = {}
        for ridx, robot_name in enumerate(self.robot_names):
            assigned = int(teacher_assignment[ridx].item()) if ridx < int(teacher_assignment.numel()) else -1
            execution_frontier_indices[robot_name] = assigned
            target_xy: Optional[Tuple[float, float]] = None
            if assigned >= 0:
                for candidate in current_candidates.get(robot_name, []):
                    if int(candidate.frontier_index) == assigned:
                        target_xy = (float(candidate.target_xy[0]), float(candidate.target_xy[1]))
                        break
            execution_targets[robot_name] = target_xy
        return execution_targets, execution_frontier_indices

    def _default_unreachable_label(self) -> Dict[str, float | int]:
        return {
            "future_coverage_gain": 0.0,
            "future_executed_path_length": 0.0,
            "future_progress_rate": 0.0,
            "remaining_distance": 0.0,
            "target_region_outcome": 0,
            "comm_quality": 0.0,
            "comm_risk": 1.0,
            "battery_drain": 0.0,
            "compute_cost": 0.0,
        }

    def _normalize_candidates(
        self,
        current_candidates: Mapping[str, Sequence[FrontierCandidate]],
    ) -> Dict[str, List[FrontierCandidate]]:
        normalized: Dict[str, List[FrontierCandidate]] = {}
        for robot_name in self.robot_names:
            normalized[robot_name] = list(current_candidates.get(robot_name, []))
        return normalized

    @staticmethod
    def _safe_close(env: Any) -> None:
        try:
            env.close()
        except Exception:
            pass
