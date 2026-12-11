from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
import random
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from graph_scorer.assignment import solve_assignment
from graph_scorer.teacher.joint_projection import (
    PRIVATE_KEEP,
    PRIVATE_KEEP_HANDOFF_PROTOCOL,
    PRIVATE_NOOP,
    build_score_valid_mask,
    enumerate_exact_joint_actions,
    project_joint_table,
)
from graph_scorer.teacher.mpc_teacher import FrontierCandidate, enumerate_joint_actions
from graph_scorer.teacher.path_auc import execute_path_auc_rollout
from graph_scorer.teacher.rank_noise import calibrate_exact_replay_rank_noise
from graph_scorer.teacher.semantic_component_outcome import (
    COMPONENT_NAMES as PRIVILEGED_SEMANTIC_OPENED_COMPONENTS,
    MEMBERSHIP_SCHEMA as SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA,
    OUTCOME_SCHEMA as PRIVILEGED_SEMANTIC_COMPONENT_OUTCOME_SCHEMA,
)
from graph_scorer.teacher.semantic_opened_trace import (
    build_privileged_semantic_opened_trace,
)


SINGLE_REPLAY_RANK_METHOD = "single_replay_evidence_insufficient_v1"
SELECTION_PANEL_PURPOSE = "joint_label_selection"
EVALUATION_PANEL_PURPOSE = "independent_joint_evaluation"
TRANSITION_POCKET_SIDECAR_SCHEMA = "transition_pocket_consequence.v1"
TRANSITION_POCKET_OPEN_FRACTION_TARGET = (
    "target_transition_pocket_open_fraction"
)
TRANSITION_POCKET_OPEN_FRACTION_MASK = (
    "target_transition_pocket_open_fraction_mask"
)
TRANSITION_POCKET_JOINT_TABLE_SCHEMA = (
    "transition_pocket_joint_outcomes.v1"
)
TRANSITION_POCKET_JOINT_COMPONENTS = (
    "target_local_unknown_to_known_gain",
    "target_local_pocket_area_m2",
    TRANSITION_POCKET_OPEN_FRACTION_TARGET,
)
PRIVILEGED_SEMANTIC_OUTCOME_SCHEMA = (
    "privileged_semantic_joint_outcomes.v1"
)
PRIVILEGED_SEMANTIC_COMPONENTS = (
    "transition_novelty_cells",
    "room_novelty_cells",
)
PRIVILEGED_TRANSITION_CLASSES = (
    "door_opening",
    "window_glass_mirror",
    "stairs_railing",
)
PRIVILEGED_ROOM_CLASSES = (
    "seating",
    "table_counter",
    "storage_shelf",
    "bed_bedding",
    "kitchen_appliance",
    "bathroom_fixture",
    "soft_furnishing",
)


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _seed_panel_sha256(values: Sequence[int]) -> str:
    return _canonical_sha256([int(value) for value in values])


def _provenance_seed_panel(
    provenance: Mapping[str, Any],
    key: str,
) -> list[int]:
    raw = provenance.get(key)
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"sample_provenance.{key} must be a non-empty seed panel")
    if any(isinstance(value, bool) for value in raw):
        raise ValueError(f"sample_provenance.{key} cannot contain booleans")
    try:
        values = [int(value) for value in raw]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"sample_provenance.{key} must contain integer seeds"
        ) from exc
    if len(values) != len(set(values)):
        raise ValueError(f"sample_provenance.{key} must contain unique seeds")
    expected_hash = _seed_panel_sha256(values)
    if str(provenance.get(f"{key}_sha256", "")) != expected_hash:
        raise ValueError(f"sample_provenance.{key}_sha256 is not reproducible")
    return values


@dataclass(frozen=True)
class TeamChoiceTeacherConfig:
    """Config for lightweight team-choice teacher sampling.

    The teacher is team-aware but remains a pure scorer target:
    it aggregates the best team return obtainable when a given
    ``(robot, frontier)`` pair is forced into the first-step joint action.
    """

    execute_repeat: int = 1
    enforce_unique_frontiers: bool = True
    max_root_joint_actions: int = 0
    random_seed: int = 0
    clear_bonus_tiebreak: float = 1.0e-3
    remain_penalty_tiebreak: float = 1.0e-4
    idle_penalty: float = 1.0e-3
    # replanning-aware switch-risk (smoke: teacher-only replan cost)
    switch_replan_cost: float = 0.0
    switch_margin: float = 0.0
    switch_match_tolerance_m: float = 0.5
    # Corrected O3b is opt-in.  The historical pair-max/Hungarian path above
    # remains byte-for-byte selectable for the independent Stage-L anchor.
    corrected_exact: bool = False
    return_tie_tolerance: float = 0.0
    # Formal deterministic R1 calibration is separately opt-in so historical
    # Stage-L and one-pass corrected samples keep their exact execution path.
    exact_rank_replay_count: int = 1
    exact_rank_target_matrix: str = "mplus"
    exact_rank_train_return_iqr: Optional[float] = None
    exact_rank_alpha: float = 0.05
    exact_rank_replay_seed: Optional[int] = None
    # ``one_step`` preserves the historical O3b return byte-for-byte.
    # ``rollout_path_auc`` evaluates every legal first-step joint action to the
    # episode deadline under a shared continuation policy.
    return_objective: str = "one_step"
    rollout_deadline_steps: int = 1
    rollout_step_seconds: float = 1.0
    # Optional label-only sidecar.  It measures how much of each candidate's
    # decision-time frozen unknown pocket is known on the real merged map at
    # the branch deadline.  It must never affect the canonical rollout return.
    transition_pocket_sidecar_enabled: bool = False
    transition_pocket_sidecar_required: bool = False
    # Optional teacher-only HM3DSem consequence.  It never changes canonical
    # Path-AUC fields; two independent lexical targets are materialized only
    # inside the replay-noise equivalence contract.
    privileged_semantic_tiebreak_enabled: bool = False


@dataclass
class TeamChoiceTeacherResult:
    teacher_scores: torch.Tensor
    teacher_assignment: torch.Tensor
    execution_targets: Dict[str, Optional[Tuple[float, float]]]
    execution_frontier_indices: Dict[str, int]
    labels: Dict[str, torch.Tensor]
    label_mask: torch.Tensor
    action_mask: torch.Tensor
    switch_regret_labels: Dict[str, torch.Tensor]
    switch_regret_mask: torch.Tensor
    debug: Dict[str, Any]
    corrected_fields: Optional[Dict[str, Any]] = None


class TeamChoiceTeacherSampler:
    """Efficient team-choice teacher over pruned candidate sets.

    It evaluates only legal joint first-step actions over the current
    per-robot candidate shortlist, collects a team-level return from the
    one-step outcome, and aggregates pair-conditioned teacher scores.
    """

    def __init__(
        self,
        *,
        robot_names: Sequence[str],
        labeler,
        env_builder: Callable[[Sequence[Mapping[str, Optional[Tuple[float, float]]]]], Any],
        step_fn: Callable[[Any, Mapping[str, Optional[Tuple[float, float]]]], Any],
        seeded_env_builder: Optional[
            Callable[
                [
                    Sequence[Mapping[str, Optional[Tuple[float, float]]]],
                    int,
                ],
                Any,
            ]
        ] = None,
        continuation_fn: Optional[
            Callable[[Any], Optional[Mapping[str, Optional[Tuple[float, float]]]]]
        ] = None,
        rollout_metric_fn: Optional[Callable[[Any], tuple[float, float]]] = None,
        rollout_metric_factory: Optional[
            Callable[[Any], Callable[[Any], tuple[float, float]]]
        ] = None,
        privileged_semantic_grid: Optional[Mapping[str, Any]] = None,
        config: Optional[TeamChoiceTeacherConfig] = None,
    ):
        self.robot_names = list(robot_names)
        self.labeler = labeler
        self.env_builder = env_builder
        self.seeded_env_builder = seeded_env_builder
        self.step_fn = step_fn
        self.continuation_fn = continuation_fn
        self.rollout_metric_fn = rollout_metric_fn
        self.rollout_metric_factory = rollout_metric_factory
        self.config = config or TeamChoiceTeacherConfig()
        objective = str(self.config.return_objective)
        if objective not in {"one_step", "rollout_path_auc"}:
            raise ValueError(
                "return_objective must be 'one_step' or 'rollout_path_auc'"
            )
        if objective == "rollout_path_auc":
            if int(self.config.rollout_deadline_steps) <= 0:
                raise ValueError("rollout_deadline_steps must be positive")
            if self.continuation_fn is None or (
                self.rollout_metric_fn is None
                and self.rollout_metric_factory is None
            ):
                raise ValueError(
                    "rollout_path_auc requires continuation_fn and a rollout "
                    "metric function/factory"
                )
        sidecar_enabled = bool(self.config.transition_pocket_sidecar_enabled)
        sidecar_required = bool(self.config.transition_pocket_sidecar_required)
        if sidecar_required and not sidecar_enabled:
            raise ValueError(
                "transition_pocket_sidecar_required requires the sidecar to be enabled"
            )
        if sidecar_enabled and (
            objective != "rollout_path_auc" or not bool(self.config.corrected_exact)
        ):
            raise ValueError(
                "transition pocket sidecar requires corrected exact rollout_path_auc"
            )
        semantic_tiebreak = bool(
            self.config.privileged_semantic_tiebreak_enabled
        )
        if semantic_tiebreak and not sidecar_required:
            raise ValueError(
                "privileged semantic tie-break requires the transition pocket "
                "sidecar to be required"
            )
        if semantic_tiebreak and int(self.config.exact_rank_replay_count) < 3:
            raise ValueError(
                "privileged semantic tie-break requires at least three exact replays"
            )
        self._privileged_semantic_grid = self._normalize_privileged_semantic_grid(
            privileged_semantic_grid
        )
        self.rng = random.Random(int(self.config.random_seed))

    def plan(
        self,
        *,
        valid_mask: torch.Tensor,
        current_candidates: Mapping[str, Sequence[FrontierCandidate]],
        astar_distance_fn: Optional[Callable[[Tuple[float, float], Tuple[float, float]], Optional[float]]] = None,
        locked_targets: Optional[Mapping[str, Optional[Tuple[float, float]]]] = None,
        active_physical_target_ids: Optional[Sequence[str]] = None,
        locked_physical_target_ids: Optional[Mapping[str, Optional[str]]] = None,
        sample_provenance: Optional[Mapping[str, Any]] = None,
        decision_pocket_cells: Optional[
            Mapping[tuple[int, int], Any]
        ] = None,
    ) -> TeamChoiceTeacherResult:
        if bool(self.config.corrected_exact):
            return self._plan_corrected_exact(
                valid_mask=valid_mask,
                current_candidates=current_candidates,
                astar_distance_fn=astar_distance_fn,
                locked_targets=locked_targets,
                active_physical_target_ids=active_physical_target_ids,
                locked_physical_target_ids=locked_physical_target_ids,
                sample_provenance=sample_provenance,
                decision_pocket_cells=decision_pocket_cells,
            )
        if decision_pocket_cells is not None:
            raise ValueError(
                "decision_pocket_cells are supported only by corrected exact sampling"
            )
        num_robots, num_frontiers = valid_mask.shape
        label_mask = self._build_label_mask(current_candidates, num_frontiers=num_frontiers).to(dtype=torch.bool)
        action_mask = valid_mask.to(dtype=torch.bool)

        labels = self.labeler.init_label_tensors(num_robots, num_frontiers)
        teacher_scores = torch.full((num_robots, num_frontiers), fill_value=-1e9, dtype=torch.float32)

        joint_actions = enumerate_joint_actions(
            self.robot_names,
            current_candidates,
            enforce_unique_frontiers=bool(self.config.enforce_unique_frontiers),
        )
        if int(self.config.max_root_joint_actions) > 0 and len(joint_actions) > int(self.config.max_root_joint_actions):
            joint_actions = self._trim_joint_actions(joint_actions, int(self.config.max_root_joint_actions))

        best_plan_score = float("-inf")
        best_joint_action: Optional[Dict[str, Optional[FrontierCandidate]]] = None
        pair_debug: Dict[str, Any] = {}
        # Pairs that appear in at least one evaluated joint action. After
        # _trim_joint_actions some candidate pairs may never be evaluated;
        # label_mask must not mark them as supervised (-1e9 score, zero labels).
        evaluated_pairs = torch.zeros_like(label_mask)

        for joint_action in joint_actions:
            team_return, pair_labels = self._evaluate_joint_action(
                joint_action,
                astar_distance_fn=astar_distance_fn,
            )
            if team_return > best_plan_score:
                best_plan_score = team_return
                best_joint_action = dict(joint_action)

            for robot_idx, robot_name in enumerate(self.robot_names):
                candidate = joint_action.get(robot_name)
                if candidate is None:
                    continue
                frontier_idx = int(candidate.frontier_index)
                if frontier_idx < 0 or frontier_idx >= num_frontiers:
                    continue
                if not bool(label_mask[robot_idx, frontier_idx]):
                    continue
                evaluated_pairs[robot_idx, frontier_idx] = True
                if team_return <= float(teacher_scores[robot_idx, frontier_idx].item()):
                    continue
                teacher_scores[robot_idx, frontier_idx] = float(team_return)
                pair = pair_labels.get(robot_name, self._default_unreachable_label())
                # Copy EVERY label the labeler produced; hand-listing keys left
                # activity/cleared/discovered/region_delta as fake zeros under
                # the asserted label_mask (configs targeting them trained on 0).
                for label_key, label_value in pair.items():
                    if label_key not in labels:
                        continue
                    if label_key == "target_region_outcome":
                        labels[label_key][robot_idx, frontier_idx] = int(label_value)
                    else:
                        labels[label_key][robot_idx, frontier_idx] = float(label_value)
                pair_debug[f"{robot_name}:{frontier_idx}"] = {
                    "team_return": float(team_return),
                    "target_xy": [float(candidate.target_xy[0]), float(candidate.target_xy[1])],
                }

        label_mask = label_mask & evaluated_pairs

        switch_regret_labels, switch_regret_mask = self._build_switch_regret_labels(
            teacher_scores=teacher_scores,
            label_mask=label_mask,
            current_candidates=current_candidates,
            locked_targets=locked_targets,
        )

        assignment_result = solve_assignment(teacher_scores, valid_mask=label_mask, maximize=True)
        teacher_assignment = torch.full((num_robots,), -1, dtype=torch.long)
        for robot_idx, frontier_idx in assignment_result["assignments"].items():
            teacher_assignment[int(robot_idx)] = int(frontier_idx)

        execution_targets, execution_frontier_indices = self._assignment_to_execution(
            teacher_assignment=teacher_assignment,
            current_candidates=current_candidates,
        )

        return TeamChoiceTeacherResult(
            teacher_scores=teacher_scores,
            teacher_assignment=teacher_assignment,
            execution_targets=execution_targets,
            execution_frontier_indices=execution_frontier_indices,
            labels=labels,
            label_mask=label_mask,
            action_mask=action_mask,
            switch_regret_labels=switch_regret_labels,
            switch_regret_mask=switch_regret_mask,
            debug={
                "joint_action_count": int(len(joint_actions)),
                "best_plan_score": float(best_plan_score if best_plan_score != float("-inf") else 0.0),
                "best_joint_action": self._jsonable_joint_action(best_joint_action),
                "pair_scores": pair_debug,
            },
        )

    def _plan_corrected_exact(
        self,
        *,
        valid_mask: torch.Tensor,
        current_candidates: Mapping[str, Sequence[FrontierCandidate]],
        astar_distance_fn: Optional[
            Callable[[Tuple[float, float], Tuple[float, float]], Optional[float]]
        ],
        locked_targets: Optional[Mapping[str, Optional[Tuple[float, float]]]],
        active_physical_target_ids: Optional[Sequence[str]],
        locked_physical_target_ids: Optional[Mapping[str, Optional[str]]],
        sample_provenance: Optional[Mapping[str, Any]],
        decision_pocket_cells: Optional[Mapping[tuple[int, int], Any]],
    ) -> TeamChoiceTeacherResult:
        """Evaluate the complete corrected ``[N,M+N]`` joint table.

        This path never reuses the legacy ``None`` action as an ambiguous
        private action.  Every row owns exactly one private column whose
        semantic is frozen from the decision snapshot: KEEP when a physical
        lock exists, otherwise NOOP.  The canonical direct-best action is what
        the caller executes; m+/m-/advantage are projections only.
        """

        # The corrected table applies public/private de-duplication in-place;
        # never let that mutate a caller-owned deployment/Track-A mask.
        active_mask = (
            torch.as_tensor(valid_mask, dtype=torch.bool).detach().cpu().clone()
        )
        if active_mask.dim() != 2:
            raise ValueError("valid_mask must have shape [N,M]")
        num_robots, num_frontiers = map(int, active_mask.shape)
        if num_robots != len(self.robot_names):
            raise ValueError("valid_mask row count must equal robot_names")

        candidate_by_cell: Dict[tuple[int, int], FrontierCandidate] = {}
        candidate_xy_by_column: Dict[int, Tuple[float, float]] = {}
        pair_label_mask = torch.zeros_like(active_mask)
        for robot_idx, robot_name in enumerate(self.robot_names):
            for candidate in current_candidates.get(robot_name, ()):
                column = int(candidate.frontier_index)
                if not (0 <= column < num_frontiers):
                    continue
                candidate_by_cell[(robot_idx, column)] = candidate
                candidate_xy_by_column.setdefault(
                    column,
                    (float(candidate.target_xy[0]), float(candidate.target_xy[1])),
                )
                if bool(active_mask[robot_idx, column]):
                    pair_label_mask[robot_idx, column] = True
        # An edge cannot be evaluated merely because the environment mask says
        # it is legal; it also needs an explicit candidate/target binding.
        active_mask &= pair_label_mask
        pair_label_mask = active_mask.clone()

        frozen_pockets = self._normalize_decision_pocket_cells(
            decision_pocket_cells,
            pair_label_mask=pair_label_mask,
        )

        locked_targets = locked_targets or {}
        locked_physical_target_ids = locked_physical_target_ids or {}
        semantics: list[str] = []
        private_target_ids: list[Optional[str]] = []
        locked_valid = torch.zeros((num_robots,), dtype=torch.bool)
        locked_xy_tensor = torch.zeros((num_robots, 2), dtype=torch.float32)
        for robot_idx, robot_name in enumerate(self.robot_names):
            locked_xy = locked_targets.get(robot_name)
            if locked_xy is None:
                semantics.append(PRIVATE_NOOP)
                private_target_ids.append(None)
                continue
            locked_valid[robot_idx] = True
            locked_xy_tensor[robot_idx] = torch.tensor(
                [float(locked_xy[0]), float(locked_xy[1])], dtype=torch.float32
            )
            semantics.append(PRIVATE_KEEP)
            private_target_ids.append(
                str(locked_physical_target_ids.get(robot_name))
                if locked_physical_target_ids.get(robot_name) is not None
                else self._xy_physical_target_id(locked_xy)
            )

        if active_physical_target_ids is None:
            active_ids = [
                self._xy_physical_target_id(candidate_xy_by_column[column])
                if column in candidate_xy_by_column
                else f"frontier-column:{column}"
                for column in range(num_frontiers)
            ]
        else:
            active_ids = [str(value) for value in active_physical_target_ids]
        if len(active_ids) != num_frontiers:
            raise ValueError("active_physical_target_ids must contain M entries")

        suppressed_active_cells: list[tuple[int, int]] = []
        for robot_idx, private_target_id in enumerate(private_target_ids):
            if private_target_id is None:
                continue
            for column, active_target_id in enumerate(active_ids):
                if str(active_target_id) != str(private_target_id):
                    continue
                # KEEP and the owner's public cell are duplicate actions only
                # on the owner's row.  Other robots must retain the public
                # cell so the exact table can represent a hand-off where the
                # owner leaves for a different frontier.  Physical-target
                # uniqueness below still forbids selecting that public cell
                # simultaneously with the owner's KEEP column.
                active_mask[robot_idx, column] = False
                pair_label_mask[robot_idx, column] = False
                suppressed_active_cells.append((robot_idx, column))
        suppressed_active_columns = sorted(
            {column for _, column in suppressed_active_cells}
        )

        score_valid_mask = build_score_valid_mask(active_mask)
        physical_target_ids: list[Optional[str]] = active_ids + private_target_ids
        actions = enumerate_exact_joint_actions(
            score_valid_mask,
            active_column_count=num_frontiers,
            private_column_semantic=semantics,
            physical_target_ids=physical_target_ids,
            allow_noop=True,
            require_at_least_one_action=False,
        )
        if int(actions.shape[0]) == 0:
            raise ValueError("corrected exact sampler produced an empty action table")
        if int(self.config.max_root_joint_actions) > 0:
            raise ValueError(
                "corrected exact sampling forbids max_root_joint_actions truncation"
            )

        labels = self.labeler.init_label_tensors(num_robots, num_frontiers)
        pair_outcome_measured_by_name = {
            str(name): torch.zeros_like(pair_label_mask, dtype=torch.bool)
            for name in labels
        }
        pair_outcome_component_names = [str(name) for name in labels]
        pair_outcome_component_index = {
            name: index
            for index, name in enumerate(pair_outcome_component_names)
        }
        best_pair_returns = torch.full(
            (num_robots, num_frontiers), float("-inf"), dtype=torch.float64
        )
        best_pair_action_index = torch.full(
            (num_robots, num_frontiers), -1, dtype=torch.long
        )
        joint_returns: list[float] = []
        joint_return_components: list[list[float]] = []
        joint_returns_by_replay_rows: list[list[float]] = []
        joint_components_by_replay_rows: list[list[list[float]]] = []
        joint_semantic_outcomes_by_replay_rows: list[list[list[float]]] = []
        joint_semantic_traces_by_replay_rows: list[
            list[Optional[Mapping[str, torch.Tensor]]]
        ] = []
        joint_evaluation_returns_by_seed_rows: list[list[float]] = []
        joint_evaluation_components_by_seed_rows: list[list[list[float]]] = []
        declared_targets: list[Dict[str, Optional[Tuple[float, float]]]] = []
        rank_replay_count = int(self.config.exact_rank_replay_count)
        rank_replay_enabled = rank_replay_count != 1
        if rank_replay_count < 1 or rank_replay_count == 2:
            raise ValueError(
                "exact_rank_replay_count must be 1 (disabled) or at least 3"
            )
        if rank_replay_enabled and self.config.exact_rank_train_return_iqr is None:
            raise ValueError(
                "formal exact replay requires exact_rank_train_return_iqr"
            )
        provenance_payload = (
            None if sample_provenance is None else dict(sample_provenance)
        )
        selection_seed_panel: list[int] = []
        evaluation_seed_panel: list[int] = []
        if provenance_payload is not None:
            selection_seed_panel = _provenance_seed_panel(
                provenance_payload, "selection_seed_panel"
            )
            evaluation_seed_panel = _provenance_seed_panel(
                provenance_payload, "evaluation_seed_panel"
            )
            if set(selection_seed_panel).intersection(evaluation_seed_panel):
                raise ValueError(
                    "selection/evaluation seed panels must be mutually exclusive"
                )
            if len(selection_seed_panel) != rank_replay_count:
                raise ValueError(
                    "selection_seed_panel length must equal exact_rank_replay_count"
                )
            if provenance_payload.get("selection_seed_panel_purpose") != (
                SELECTION_PANEL_PURPOSE
            ):
                raise ValueError("selection seed panel purpose is not frozen")
            if provenance_payload.get("evaluation_seed_panel_purpose") != (
                EVALUATION_PANEL_PURPOSE
            ):
                raise ValueError("evaluation seed panel purpose is not frozen")
            if self.seeded_env_builder is None:
                raise ValueError(
                    "sample_provenance seed panels require seeded_env_builder"
                )
        pair_outcomes_by_seed = torch.full(
            (
                num_robots,
                num_frontiers,
                rank_replay_count,
                len(pair_outcome_component_names),
            ),
            fill_value=float("nan"),
            dtype=torch.float64,
        )
        pair_outcome_measured_by_seed = torch.zeros_like(
            pair_outcomes_by_seed, dtype=torch.bool
        )
        joint_transition_outcomes_by_seed: Optional[torch.Tensor] = None
        joint_transition_measured_by_seed: Optional[torch.Tensor] = None
        joint_transition_active_pair_mask: Optional[torch.Tensor] = None
        if bool(self.config.transition_pocket_sidecar_enabled):
            joint_transition_outcomes_by_seed = torch.full(
                (
                    int(actions.shape[0]),
                    num_robots,
                    num_frontiers,
                    rank_replay_count,
                    len(TRANSITION_POCKET_JOINT_COMPONENTS),
                ),
                fill_value=float("nan"),
                dtype=torch.float64,
            )
            joint_transition_measured_by_seed = torch.zeros_like(
                joint_transition_outcomes_by_seed, dtype=torch.bool
            )
            joint_transition_active_pair_mask = torch.zeros(
                (int(actions.shape[0]), num_robots, num_frontiers),
                dtype=torch.bool,
            )
        for joint_action_index, action in enumerate(actions.tolist()):
            target_map: Dict[str, Optional[Tuple[float, float]]] = {}
            active_candidates: Dict[str, FrontierCandidate] = {}
            for robot_idx, robot_name in enumerate(self.robot_names):
                column = int(action[robot_idx])
                if column < num_frontiers:
                    candidate = candidate_by_cell.get((robot_idx, column))
                    if candidate is None:
                        raise ValueError(
                            f"missing candidate binding for legal cell ({robot_idx},{column})"
                        )
                    target_map[robot_name] = (
                        float(candidate.target_xy[0]),
                        float(candidate.target_xy[1]),
                    )
                    active_candidates[robot_name] = candidate
                elif semantics[robot_idx] == PRIVATE_KEEP:
                    locked_xy = locked_targets.get(robot_name)
                    if locked_xy is None:  # defensive; frozen above
                        raise ValueError("KEEP action lost its locked target")
                    target_map[robot_name] = (
                        float(locked_xy[0]),
                        float(locked_xy[1]),
                    )
                else:
                    target_map[robot_name] = None
            if rank_replay_enabled:
                replay_returns: list[float] = []
                replay_components: list[list[float]] = []
                replay_semantic_outcomes: list[list[float]] = []
                replay_semantic_traces: list[
                    Optional[Mapping[str, torch.Tensor]]
                ] = []
                pair_labels_by_seed: list[
                    Dict[str, Dict[str, float | int]]
                ] = []
                for replay_idx in range(rank_replay_count):
                    selection_seed = (
                        selection_seed_panel[replay_idx]
                        if provenance_payload is not None
                        else None
                    )
                    (
                        replay_return,
                        current_labels,
                        current_components,
                        current_semantic_outcome,
                        current_semantic_trace,
                    ) = (
                        self._evaluate_exact_target_action(
                            target_map,
                            active_candidates=active_candidates,
                            decision_pocket_cells=frozen_pockets,
                            astar_distance_fn=astar_distance_fn,
                            branch_seed=selection_seed,
                        )
                    )
                    replay_returns.append(float(replay_return))
                    replay_components.append(current_components)
                    replay_semantic_outcomes.append(current_semantic_outcome)
                    replay_semantic_traces.append(current_semantic_trace)
                    pair_labels_by_seed.append(current_labels)
                team_return = float(
                    torch.tensor(replay_returns, dtype=torch.float64).mean().item()
                )
                components = (
                    torch.tensor(replay_components, dtype=torch.float64)
                    .mean(dim=0)
                    .tolist()
                )
                joint_returns_by_replay_rows.append(replay_returns)
                joint_components_by_replay_rows.append(replay_components)
                joint_semantic_outcomes_by_replay_rows.append(
                    replay_semantic_outcomes
                )
                joint_semantic_traces_by_replay_rows.append(
                    replay_semantic_traces
                )
            else:
                # One execution remains a valid central label, but it is never
                # evidence for a zero-width rank-noise band.
                (
                    team_return,
                    pair_labels,
                    components,
                    semantic_outcome,
                    semantic_trace,
                ) = (
                    self._evaluate_exact_target_action(
                        target_map,
                        active_candidates=active_candidates,
                        decision_pocket_cells=frozen_pockets,
                        astar_distance_fn=astar_distance_fn,
                        branch_seed=(
                            selection_seed_panel[0]
                            if provenance_payload is not None
                            else None
                        ),
                    )
                )
                pair_labels_by_seed = [pair_labels]
                joint_returns_by_replay_rows.append([float(team_return)])
                joint_components_by_replay_rows.append([components])
                joint_semantic_outcomes_by_replay_rows.append(
                    [semantic_outcome]
                )
                joint_semantic_traces_by_replay_rows.append([semantic_trace])
            if joint_transition_outcomes_by_seed is not None:
                assert joint_transition_measured_by_seed is not None
                assert joint_transition_active_pair_mask is not None
                for robot_name, candidate in active_candidates.items():
                    robot_idx = self.robot_names.index(robot_name)
                    column = int(candidate.frontier_index)
                    joint_transition_active_pair_mask[
                        joint_action_index, robot_idx, column
                    ] = True
                    for replay_idx, replay_labels in enumerate(
                        pair_labels_by_seed
                    ):
                        replay_pair = replay_labels.get(robot_name, {})
                        for component_idx, component_name in enumerate(
                            TRANSITION_POCKET_JOINT_COMPONENTS
                        ):
                            if component_name not in replay_pair:
                                continue
                            joint_transition_outcomes_by_seed[
                                joint_action_index,
                                robot_idx,
                                column,
                                replay_idx,
                                component_idx,
                            ] = float(replay_pair[component_name])
                            joint_transition_measured_by_seed[
                                joint_action_index,
                                robot_idx,
                                column,
                                replay_idx,
                                component_idx,
                            ] = True
            if provenance_payload is not None:
                evaluation_returns: list[float] = []
                evaluation_components: list[list[float]] = []
                for _evaluation_seed in evaluation_seed_panel:
                    evaluation_return, _, current_components, _, _ = (
                        self._evaluate_exact_target_action(
                            target_map,
                            active_candidates=active_candidates,
                            decision_pocket_cells=frozen_pockets,
                            astar_distance_fn=astar_distance_fn,
                            branch_seed=_evaluation_seed,
                        )
                    )
                    evaluation_returns.append(float(evaluation_return))
                    evaluation_components.append(current_components)
                joint_evaluation_returns_by_seed_rows.append(evaluation_returns)
                joint_evaluation_components_by_seed_rows.append(
                    evaluation_components
                )
            joint_returns.append(float(team_return))
            joint_return_components.append(components)
            declared_targets.append(dict(target_map))
            for robot_name in active_candidates:
                robot_idx = self.robot_names.index(robot_name)
                column = int(active_candidates[robot_name].frontier_index)
                if float(team_return) <= float(best_pair_returns[robot_idx, column]):
                    continue
                best_pair_returns[robot_idx, column] = float(team_return)
                best_pair_action_index[robot_idx, column] = int(
                    joint_action_index
                )
                pair_outcomes_by_seed[robot_idx, column].fill_(float("nan"))
                pair_outcome_measured_by_seed[robot_idx, column].fill_(False)
                for label_key in pair_outcome_component_names:
                    values: list[float | int] = []
                    component_index = pair_outcome_component_index[label_key]
                    for replay_idx, replay_labels in enumerate(
                        pair_labels_by_seed
                    ):
                        replay_pair = replay_labels.get(robot_name, {})
                        if label_key not in replay_pair:
                            continue
                        label_value = replay_pair[label_key]
                        values.append(label_value)
                        pair_outcomes_by_seed[
                            robot_idx, column, replay_idx, component_index
                        ] = float(label_value)
                        pair_outcome_measured_by_seed[
                            robot_idx, column, replay_idx, component_index
                        ] = True
                    if len(values) != rank_replay_count:
                        pair_outcome_measured_by_name[label_key][
                            robot_idx, column
                        ] = False
                        continue
                    if label_key == "target_region_outcome":
                        counts = {
                            int(value): sum(
                                int(other) == int(value) for other in values
                            )
                            for value in values
                        }
                        max_count = max(counts.values())
                        aggregated_value = min(
                            value
                            for value, count in counts.items()
                            if count == max_count
                        )
                        labels[label_key][robot_idx, column] = aggregated_value
                    else:
                        labels[label_key][robot_idx, column] = float(
                            sum(float(value) for value in values) / len(values)
                        )
                    pair_outcome_measured_by_name[label_key][
                        robot_idx, column
                    ] = True

        joint_returns_by_seed = torch.tensor(
            joint_returns_by_replay_rows, dtype=torch.float64
        )
        joint_return_components_by_seed = torch.tensor(
            joint_components_by_replay_rows, dtype=torch.float64
        )
        raw_joint_semantic_outcomes_by_seed = torch.tensor(
            joint_semantic_outcomes_by_replay_rows, dtype=torch.float64
        )
        semantic_component_width = (
            len(PRIVILEGED_SEMANTIC_COMPONENTS)
            if self._privileged_semantic_grid is None
            else len(self._privileged_semantic_grid["outcome_components"])
        )
        expected_semantic_shape = (
            int(actions.shape[0]),
            rank_replay_count,
            semantic_component_width,
        )
        if tuple(raw_joint_semantic_outcomes_by_seed.shape) != expected_semantic_shape:
            raise RuntimeError(
                "privileged semantic outcome table shape drifted: "
                f"{tuple(raw_joint_semantic_outcomes_by_seed.shape)} != "
                f"{expected_semantic_shape}"
            )
        if not bool(torch.isfinite(raw_joint_semantic_outcomes_by_seed).all()) or bool(
            (raw_joint_semantic_outcomes_by_seed < 0.0).any()
        ):
            raise RuntimeError(
                "privileged semantic raw outcomes must be finite/non-negative"
            )
        joint_semantic_outcomes_by_seed = raw_joint_semantic_outcomes_by_seed[
            :, :, : len(PRIVILEGED_SEMANTIC_COMPONENTS)
        ]
        joint_semantic_component_outcomes_by_seed = None
        if semantic_component_width > len(PRIVILEGED_SEMANTIC_COMPONENTS):
            joint_semantic_component_outcomes_by_seed = (
                raw_joint_semantic_outcomes_by_seed[
                    :, :, len(PRIVILEGED_SEMANTIC_COMPONENTS) :
                ]
            )
        joint_evaluation_returns_by_seed = None
        joint_evaluation_components_by_seed = None
        joint_evaluation_returns = None
        if provenance_payload is not None:
            joint_evaluation_returns_by_seed = torch.tensor(
                joint_evaluation_returns_by_seed_rows, dtype=torch.float64
            )
            joint_evaluation_components_by_seed = torch.tensor(
                joint_evaluation_components_by_seed_rows, dtype=torch.float64
            )
            joint_evaluation_returns = joint_evaluation_returns_by_seed.mean(dim=1)

        projection = project_joint_table(
            actions,
            joint_returns,
            score_valid_mask=score_valid_mask,
            active_column_count=num_frontiers,
            private_column_semantic=semantics,
            physical_target_ids=physical_target_ids,
            return_tie_tolerance=float(self.config.return_tie_tolerance),
            evaluation_returns=joint_evaluation_returns,
            joint_return_components=joint_return_components,
            allow_noop=True,
            require_at_least_one_action=False,
        ).as_dict()
        canonical_index = int(projection["canonical_best_action_index"])
        canonical_assignment = torch.as_tensor(
            projection["canonical_best_assignment"], dtype=torch.long
        )
        execution_targets = declared_targets[canonical_index]
        execution_frontier_indices: Dict[str, int] = {}
        for robot_idx, robot_name in enumerate(self.robot_names):
            column = int(canonical_assignment[robot_idx].item())
            execution_frontier_indices[robot_name] = (
                column if column < num_frontiers else -1
            )

        rank_indices: list[list[int]] = []
        for robot_idx in range(num_robots):
            valid_columns = torch.nonzero(
                score_valid_mask[robot_idx], as_tuple=False
            ).flatten().tolist()
            rank_indices.extend(
                [robot_idx, int(left), int(right)]
                for left, right in itertools.combinations(valid_columns, 2)
            )
        rank_pair_indices = torch.tensor(rank_indices, dtype=torch.long)
        if rank_pair_indices.numel() == 0:
            rank_pair_indices = torch.empty((0, 3), dtype=torch.long)
        rank_noise_halfwidth = torch.full(
            (rank_pair_indices.shape[0],),
            fill_value=float("nan"),
            dtype=torch.float64,
        )
        rank_pair_mask = torch.zeros(
            (rank_pair_indices.shape[0],), dtype=torch.bool
        )
        rank_replay_seed = int(
            self.config.random_seed
            if self.config.exact_rank_replay_seed is None
            else self.config.exact_rank_replay_seed
        )
        insufficient_rank_protocol = {
            "schema_version": "exact_rank_noise_replay_v1",
            "method": SINGLE_REPLAY_RANK_METHOD,
            "evidence_status": "insufficient",
            "target_matrix": str(self.config.exact_rank_target_matrix),
            "replay_seed": rank_replay_seed,
            "replay_repeat_count": 1,
            "alpha": float(self.config.exact_rank_alpha),
            "joint_action_hash": str(projection["joint_action_hash"]),
        }
        insufficient_rank_protocol_hash = _canonical_sha256(
            insufficient_rank_protocol
        )
        replay_calibration: Optional[Dict[str, Any]] = None
        if rank_replay_enabled:
            returns_by_replay = torch.tensor(
                joint_returns_by_replay_rows, dtype=torch.float64
            )
            replay_calibration = calibrate_exact_replay_rank_noise(
                actions,
                returns_by_replay,
                score_valid_mask=score_valid_mask,
                active_column_count=num_frontiers,
                private_column_semantic=semantics,
                physical_target_ids=physical_target_ids,
                target_matrix=str(self.config.exact_rank_target_matrix),
                train_return_iqr=float(
                    self.config.exact_rank_train_return_iqr
                ),
                replay_seed=rank_replay_seed,
                alpha=float(self.config.exact_rank_alpha),
                return_tie_tolerance=float(self.config.return_tie_tolerance),
                allow_noop=True,
                require_at_least_one_action=False,
                expected_joint_action_hash=str(projection["joint_action_hash"]),
            )
            if not torch.equal(
                torch.as_tensor(projection["joint_returns"], dtype=torch.float64),
                replay_calibration["joint_returns"],
            ):
                raise RuntimeError(
                    "central exact projection disagrees with replay-mean returns"
                )
            rank_pair_indices = replay_calibration["rank_pair_indices"]
            rank_noise_halfwidth = replay_calibration[
                "rank_noise_halfwidth"
            ]
            rank_pair_mask = replay_calibration["rank_pair_mask"]

        pair_outcomes = torch.stack(
            [
                torch.as_tensor(labels[name], dtype=torch.float64)
                for name in pair_outcome_component_names
            ],
            dim=-1,
        )
        pair_outcome_measured_mask = torch.stack(
            [
                pair_outcome_measured_by_name[name]
                for name in pair_outcome_component_names
            ],
            dim=-1,
        )
        for component_index, name in enumerate(pair_outcome_component_names):
            component_mask = pair_outcome_measured_mask[..., component_index]
            if name == "target_region_outcome":
                for robot_idx, frontier_idx in torch.nonzero(
                    component_mask, as_tuple=False
                ).tolist():
                    values = [
                        int(value)
                        for value in pair_outcomes_by_seed[
                            robot_idx, frontier_idx, :, component_index
                        ].tolist()
                    ]
                    counts = {
                        value: values.count(value) for value in set(values)
                    }
                    max_count = max(counts.values())
                    pair_outcomes[
                        robot_idx, frontier_idx, component_index
                    ] = min(
                        value
                        for value, count in counts.items()
                        if count == max_count
                    )
            else:
                aggregated = pair_outcomes_by_seed[
                    ..., component_index
                ].mean(dim=2)
                pair_outcomes[..., component_index][component_mask] = aggregated[
                    component_mask
                ]
        pair_outcome_aggregation_protocol = {
            "schema_version": 1,
            "selection_seed_panel_sha256": (
                None
                if provenance_payload is None
                else provenance_payload["selection_seed_panel_sha256"]
            ),
            "support": "max_selection_mean_joint_return_first_exact_table_index",
            "continuous": "arithmetic_mean_over_selection_seed_panel",
            "categorical": {
                "target_region_outcome": "mode_tie_smallest",
            },
            "missing": "measured_only_if_present_for_every_selection_seed",
        }

        return_components = torch.tensor(
            joint_return_components, dtype=torch.float64
        )
        return_component_names = self._joint_return_component_names()
        if int(return_components.shape[1]) != len(return_component_names):
            raise RuntimeError(
                "joint return component width disagrees with objective contract"
            )
        pair_conditioned_components = torch.full(
            (num_robots, num_frontiers, len(return_component_names)),
            fill_value=float("nan"),
            dtype=torch.float64,
        )
        pair_conditioned_component_mask = best_pair_action_index >= 0
        for robot_idx, frontier_idx in torch.nonzero(
            pair_conditioned_component_mask, as_tuple=False
        ).tolist():
            action_index = int(
                best_pair_action_index[robot_idx, frontier_idx].item()
            )
            pair_conditioned_components[robot_idx, frontier_idx] = (
                return_components[action_index]
            )
        private_keep_outcome = torch.full(
            (num_robots, return_components.shape[1]),
            fill_value=float("nan"),
            dtype=torch.float64,
        )
        private_noop_outcome = torch.full_like(
            private_keep_outcome, fill_value=float("nan")
        )
        private_keep_outcome_mask = torch.zeros(num_robots, dtype=torch.bool)
        private_noop_outcome_mask = torch.zeros(num_robots, dtype=torch.bool)
        private_outcome_action_index = torch.full(
            (num_robots,), fill_value=-1, dtype=torch.long
        )
        central_returns = torch.as_tensor(
            projection["joint_returns"], dtype=torch.float64
        )
        for robot_idx, semantic in enumerate(semantics):
            private_column = num_frontiers + robot_idx
            support = torch.nonzero(
                actions[:, robot_idx] == private_column, as_tuple=False
            ).flatten()
            if support.numel() == 0:
                raise RuntimeError("owner-private column has no exact-table support")
            support_returns = central_returns[support]
            best_value = support_returns.max()
            best_support = support[
                torch.nonzero(
                    support_returns == best_value, as_tuple=False
                ).flatten()
            ]
            action_index = int(best_support[0].item())
            private_outcome_action_index[robot_idx] = action_index
            if semantic == PRIVATE_KEEP:
                private_keep_outcome[robot_idx] = return_components[action_index]
                private_keep_outcome_mask[robot_idx] = True
            else:
                private_noop_outcome[robot_idx] = return_components[action_index]
                private_noop_outcome_mask[robot_idx] = True

        physical_target_owner: list[Optional[int]] = [None] * num_frontiers + list(
            range(num_robots)
        )
        physical_target_mapping_hash = _canonical_sha256(
            {
                "physical_target_id": physical_target_ids,
                "physical_target_owner": physical_target_owner,
                "private_column_semantic": semantics,
            }
        )
        private_outcome_protocol_hash = _canonical_sha256(
            {
                "joint_action_hash": projection["joint_action_hash"],
                "support": "mplus_conditioned_first_exact_table_index",
                "component_names": return_component_names,
            }
        )
        transition_pocket_cells_sha256 = (
            self._decision_pocket_cells_sha256(frozen_pockets)
            if frozen_pockets
            else None
        )
        joint_transition_fields: Dict[str, Any] = {}
        if joint_transition_outcomes_by_seed is not None:
            assert joint_transition_measured_by_seed is not None
            assert joint_transition_active_pair_mask is not None
            joint_transition_provenance = {
                "schema": TRANSITION_POCKET_JOINT_TABLE_SCHEMA,
                "axes": [
                    "joint_action",
                    "robot",
                    "frontier",
                    "selection_replay",
                    "component",
                ],
                "component_names": list(
                    TRANSITION_POCKET_JOINT_COMPONENTS
                ),
                "joint_action_hash": projection["joint_action_hash"],
                "joint_action_count": int(actions.shape[0]),
                "selection_replay_count": rank_replay_count,
                "selection_seed_panel_sha256": (
                    None
                    if provenance_payload is None
                    else provenance_payload[
                        "selection_seed_panel_sha256"
                    ]
                ),
                "transition_pocket_cells_sha256": (
                    transition_pocket_cells_sha256
                ),
                "measurement_timing": (
                    "branch_deadline_after_full_rollout"
                ),
                "label_source": "branch_real_merged_map",
                "semantic_input_used": False,
                "student_input_allowed": False,
                "raw_per_replay_values": True,
                "joint_action_table_complete": True,
                "canonical_teacher_mutated": False,
            }
            joint_transition_hash_payload = {
                "provenance": joint_transition_provenance,
                "outcomes_shape": list(
                    joint_transition_outcomes_by_seed.shape
                ),
                "outcomes_nan_filled_zero": torch.nan_to_num(
                    joint_transition_outcomes_by_seed,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ).tolist(),
                "measured": joint_transition_measured_by_seed.tolist(),
                "active_pair_mask": (
                    joint_transition_active_pair_mask.tolist()
                ),
            }
            joint_transition_fields = {
                "joint_transition_pocket_table_schema": (
                    TRANSITION_POCKET_JOINT_TABLE_SCHEMA
                ),
                "joint_transition_pocket_component_names": list(
                    TRANSITION_POCKET_JOINT_COMPONENTS
                ),
                "joint_transition_pocket_outcomes_by_seed": (
                    joint_transition_outcomes_by_seed
                ),
                "joint_transition_pocket_measured_by_seed": (
                    joint_transition_measured_by_seed
                ),
                "joint_transition_pocket_active_pair_mask": (
                    joint_transition_active_pair_mask
                ),
                "joint_transition_pocket_table_provenance": (
                    joint_transition_provenance
                ),
                "joint_transition_pocket_table_sha256": _canonical_sha256(
                    joint_transition_hash_payload
                ),
            }

        corrected_fields = dict(projection)
        corrected_fields.update(
            {
                "pair_label_mask": pair_label_mask,
                "pair_outcome_component_names": pair_outcome_component_names,
                "pair_outcomes": pair_outcomes,
                "pair_outcome_measured_mask": pair_outcome_measured_mask,
                "pair_outcomes_by_seed": pair_outcomes_by_seed,
                "pair_outcome_measured_by_seed": (
                    pair_outcome_measured_by_seed
                ),
                "pair_outcome_aggregation_protocol": (
                    pair_outcome_aggregation_protocol
                ),
                "pair_outcome_aggregation_protocol_hash": _canonical_sha256(
                    pair_outcome_aggregation_protocol
                ),
                "pair_best_joint_action_index": best_pair_action_index,
                "pair_conditioned_return_components": (
                    pair_conditioned_components
                ),
                "pair_conditioned_return_component_mask": (
                    pair_conditioned_component_mask
                ),
                "locked_target_valid": locked_valid,
                "locked_target_xy": locked_xy_tensor,
                "physical_target_owner": physical_target_owner,
                "physical_target_mapping_hash": physical_target_mapping_hash,
                "joint_returns_by_seed": joint_returns_by_seed,
                "joint_return_components_by_seed": (
                    joint_return_components_by_seed
                ),
                "private_keep_outcome": private_keep_outcome,
                "private_noop_outcome": private_noop_outcome,
                "private_keep_outcome_mask": private_keep_outcome_mask,
                "private_noop_outcome_mask": private_noop_outcome_mask,
                "private_outcome_action_index": private_outcome_action_index,
                "private_outcome_protocol_hash": private_outcome_protocol_hash,
                "rank_pair_indices": rank_pair_indices,
                "rank_noise_halfwidth": rank_noise_halfwidth,
                "rank_pair_mask": rank_pair_mask,
                "rank_pair_measured_mask": torch.zeros_like(rank_pair_mask),
                "rank_noise_method": SINGLE_REPLAY_RANK_METHOD,
                "rank_noise_evidence_status": "insufficient",
                "rank_replay_seed": rank_replay_seed,
                "rank_replay_repeat_count": 1,
                "rank_replay_indices": torch.arange(1, dtype=torch.long),
                "rank_replay_protocol": insufficient_rank_protocol,
                "rank_replay_protocol_hash": insufficient_rank_protocol_hash,
                "rank_replay_evidence_hash": _canonical_sha256(
                    {
                        "rank_replay_protocol_hash": (
                            insufficient_rank_protocol_hash
                        ),
                        "joint_returns_by_seed": (
                            joint_returns_by_seed.tolist()
                        ),
                    }
                ),
                "rank_resolvable_pair_count": 0,
                "rank_measured_pair_count": 0,
                "joint_protocol_hash": projection["joint_action_hash"],
                "joint_return_component_names": return_component_names,
                "joint_return_formula_id": self._joint_return_formula_id(),
                "joint_return_formula_weights": (
                    self._joint_return_formula_weights()
                ),
                "joint_return_objective": str(
                    self.config.return_objective
                ),
                "declared_action_columns": canonical_assignment.clone(),
                "executed_action_columns": canonical_assignment.clone(),
                "declared_execution_targets": declared_targets[canonical_index],
                "executed_execution_targets": dict(execution_targets),
                "transition_pocket_sidecar_schema": (
                    TRANSITION_POCKET_SIDECAR_SCHEMA
                ),
                "transition_pocket_sidecar_enabled": bool(
                    self.config.transition_pocket_sidecar_enabled
                ),
                "transition_pocket_sidecar_required": bool(
                    self.config.transition_pocket_sidecar_required
                ),
                "transition_pocket_measurement_timing": (
                    "branch_deadline_after_full_rollout"
                ),
                "transition_pocket_input_timing": (
                    "decision_time_hard_map_frozen"
                ),
                "transition_pocket_label_source": "branch_real_merged_map",
                "transition_pocket_semantic_input_used": False,
                "transition_pocket_frozen_pair_count": int(
                    len(frozen_pockets)
                ),
                "transition_pocket_nonempty_pair_count": int(
                    sum(int(cells.shape[0]) > 0 for cells in frozen_pockets.values())
                ),
                "transition_pocket_cells_sha256": (
                    transition_pocket_cells_sha256
                ),
                **joint_transition_fields,
            }
        )
        if str(self.config.return_objective) == "rollout_path_auc":
            component_index = {
                name: index for index, name in enumerate(return_component_names)
            }
            auc_index = component_index["coverage_auc_path_pp"]
            coverage_index = component_index["final_union_coverage"]
            path_index = component_index["team_path_m"]
            corrected_fields.update(
                {
                    "teacher_branch_coverage_auc_path_pp": (
                        pair_conditioned_components[..., auc_index].to(
                            dtype=torch.float32
                        )
                    ),
                    "teacher_branch_final_union_coverage": (
                        pair_conditioned_components[..., coverage_index].to(
                            dtype=torch.float32
                        )
                    ),
                    "teacher_branch_path_m": (
                        pair_conditioned_components[..., path_index].to(
                            dtype=torch.float32
                        )
                    ),
                    "joint_coverage_auc_path_pp": return_components[
                        :, auc_index
                    ],
                    "joint_final_union_coverage": return_components[
                        :, coverage_index
                    ],
                    "joint_path_m": return_components[:, path_index],
                }
            )
        if replay_calibration is not None:
            replay_fields = dict(replay_calibration)
            replay_fields.pop("rank_replay_central_projection", None)
            corrected_fields.update(replay_fields)
            corrected_fields["joint_return_components_by_replay"] = torch.tensor(
                joint_components_by_replay_rows, dtype=torch.float64
            )
        if provenance_payload is not None:
            collisions = sorted(set(provenance_payload).intersection(corrected_fields))
            if collisions:
                raise ValueError(
                    "sample_provenance cannot overwrite sampler fields: "
                    f"{collisions}"
                )
            corrected_fields.update(provenance_payload)
            corrected_fields["joint_evaluation_returns_by_seed"] = (
                joint_evaluation_returns_by_seed
            )
            corrected_fields["joint_evaluation_return_components_by_seed"] = (
                joint_evaluation_components_by_seed
            )
            corrected_fields["joint_evaluation_returns"] = (
                joint_evaluation_returns
            )
        if bool(self.config.privileged_semantic_tiebreak_enabled):
            if self._privileged_semantic_grid is None:
                raise RuntimeError(
                    "privileged semantic tie-break lost its normalized GT grid"
                )
            if not bool(torch.isfinite(joint_semantic_outcomes_by_seed).all()):
                raise RuntimeError(
                    "privileged semantic outcome table contains non-finite values"
                )
            if bool((joint_semantic_outcomes_by_seed < 0.0).any()):
                raise RuntimeError(
                    "privileged semantic novelty counts cannot be negative"
                )
            semantic_provenance = {
                "schema": PRIVILEGED_SEMANTIC_OUTCOME_SCHEMA,
                "axes": [
                    "joint_action",
                    "selection_replay",
                    "component",
                ],
                "component_names": list(PRIVILEGED_SEMANTIC_COMPONENTS),
                "joint_action_hash": projection["joint_action_hash"],
                "selection_seed_panel_sha256": corrected_fields.get(
                    "selection_seed_panel_sha256"
                ),
                "privileged_semantic_grid_sha256": (
                    self._privileged_semantic_grid["grid_sha256"]
                ),
                "opened_cell_support": (
                    "unique_union_of_active_decision_pockets_unknown_before_"
                    "and_known_at_branch_deadline"
                ),
                "overlapping_pockets_count_once_per_joint_action_replay": True,
                "semantic_input_used_for_label": False,
                "privileged_gt_label": True,
                "student_input_allowed": False,
                "derived_from_existing_selection_rollouts": True,
                "additional_rollout_count": 0,
                "canonical_teacher_mutated": False,
            }
            semantic_table_sha256 = _canonical_sha256(
                {
                    "provenance": semantic_provenance,
                    "outcomes": joint_semantic_outcomes_by_seed.tolist(),
                }
            )
            corrected_fields.update(
                {
                    "privileged_semantic_joint_outcome_schema": (
                        PRIVILEGED_SEMANTIC_OUTCOME_SCHEMA
                    ),
                    "privileged_semantic_joint_component_names": list(
                        PRIVILEGED_SEMANTIC_COMPONENTS
                    ),
                    "privileged_semantic_joint_outcomes_by_seed": (
                        joint_semantic_outcomes_by_seed
                    ),
                    "privileged_semantic_joint_outcome_provenance": (
                        semantic_provenance
                    ),
                    "privileged_semantic_joint_outcome_sha256": (
                        semantic_table_sha256
                    ),
                    "privileged_semantic_grid_provenance": dict(
                        self._privileged_semantic_grid["provenance"]
                    ),
                    "privileged_semantic_grid_sha256": (
                        self._privileged_semantic_grid["grid_sha256"]
                    ),
                    "privileged_semantic_input_used_for_label": False,
                    "privileged_semantic_gt_label": True,
                    "privileged_semantic_student_input_allowed": False,
                }
            )
            component_membership = self._privileged_semantic_grid.get(
                "component_membership"
            )
            if joint_semantic_component_outcomes_by_seed is not None:
                if not isinstance(component_membership, Mapping):
                    raise RuntimeError(
                        "component outcomes lost their membership contract"
                    )
                if any(
                    trace is None
                    for row in joint_semantic_traces_by_replay_rows
                    for trace in row
                ):
                    raise RuntimeError(
                        "component outcomes lost their opened-cell trace"
                    )
                trace_fields = build_privileged_semantic_opened_trace(
                    [
                        [trace for trace in row if trace is not None]
                        for row in joint_semantic_traces_by_replay_rows
                    ],
                    action_count=int(actions.shape[0]),
                    replay_count=rank_replay_count,
                    joint_action_hash=str(projection["joint_action_hash"]),
                    snapshot_id=str(corrected_fields.get("snapshot_id", "")),
                    selection_seed_panel=corrected_fields.get(
                        "selection_seed_panel", ()
                    ),
                    selection_seed_panel_sha256=str(
                        corrected_fields.get("selection_seed_panel_sha256", "")
                    ),
                    transition_pocket_cells_sha256=str(
                        transition_pocket_cells_sha256 or ""
                    ),
                    privileged_semantic_grid_sha256=str(
                        self._privileged_semantic_grid["grid_sha256"]
                    ),
                    membership_sha256=str(
                        component_membership["membership_sha256"]
                    ),
                    membership_component_count=int(
                        component_membership["provenance"]["component_count"]
                    ),
                    ontology_names=self._privileged_semantic_grid[
                        "ontology_names"
                    ],
                    map_shape=self._privileged_semantic_grid["provenance"][
                        "map_shape"
                    ],
                    expected_outcomes=(
                        joint_semantic_component_outcomes_by_seed
                    ),
                )
                component_provenance = {
                    "schema": PRIVILEGED_SEMANTIC_COMPONENT_OUTCOME_SCHEMA,
                    "axes": [
                        "joint_action",
                        "selection_replay",
                        "component",
                    ],
                    "component_names": list(
                        PRIVILEGED_SEMANTIC_OPENED_COMPONENTS
                    ),
                    "joint_action_hash": projection["joint_action_hash"],
                    "selection_seed_panel_sha256": corrected_fields.get(
                        "selection_seed_panel_sha256"
                    ),
                    "privileged_semantic_grid_sha256": (
                        self._privileged_semantic_grid["grid_sha256"]
                    ),
                    "semantic_component_membership_sha256": (
                        component_membership["membership_sha256"]
                    ),
                    "opened_trace_sha256": trace_fields[
                        "privileged_semantic_opened_trace_sha256"
                    ],
                    "opened_cell_support": (
                        "unique_union_of_active_decision_pockets_unknown_before_"
                        "and_known_at_branch_deadline"
                    ),
                    "component_reduction": (
                        "unique_component_ids_touching_opened_world_cells"
                    ),
                    "overlapping_pockets_count_once_per_joint_action_replay": True,
                    "component_area_used_as_weight": False,
                    "semantic_input_used_for_label": False,
                    "privileged_gt_label": True,
                    "student_input_allowed": False,
                    "derived_from_existing_selection_rollouts": True,
                    "additional_rollout_count": 0,
                    "canonical_teacher_mutated": False,
                }
                component_table_sha256 = _canonical_sha256(
                    {
                        "provenance": component_provenance,
                        "outcomes": (
                            joint_semantic_component_outcomes_by_seed.tolist()
                        ),
                    }
                )
                corrected_fields.update(
                    {
                        "privileged_semantic_component_joint_outcome_schema": (
                            PRIVILEGED_SEMANTIC_COMPONENT_OUTCOME_SCHEMA
                        ),
                        "privileged_semantic_component_joint_component_names": list(
                            PRIVILEGED_SEMANTIC_OPENED_COMPONENTS
                        ),
                        "privileged_semantic_component_joint_outcomes_by_seed": (
                            joint_semantic_component_outcomes_by_seed
                        ),
                        "privileged_semantic_component_joint_outcome_provenance": (
                            component_provenance
                        ),
                        "privileged_semantic_component_joint_outcome_sha256": (
                            component_table_sha256
                        ),
                        "privileged_semantic_component_membership_provenance": dict(
                            component_membership["provenance"]
                        ),
                        "privileged_semantic_component_membership_sha256": (
                            component_membership["membership_sha256"]
                        ),
                        "privileged_semantic_component_student_input_allowed": False,
                        **trace_fields,
                    }
                )
            from graph_scorer.teacher.path_auc_semantic_lexicographic import (
                build_path_auc_semantic_lexicographic_tiebreak,
            )

            lexical_bundle = build_path_auc_semantic_lexicographic_tiebreak(
                corrected_fields,
                transition_novelty_by_seed=(
                    joint_semantic_outcomes_by_seed[:, :, 0]
                ),
                room_novelty_by_seed=(
                    joint_semantic_outcomes_by_seed[:, :, 1]
                ),
                train_return_iqr=float(
                    self.config.exact_rank_train_return_iqr
                ),
                source="TeamChoiceTeacherSampler.corrected_exact",
            )
            corrected_fields[
                "path_auc_semantic_lexicographic_tiebreak"
            ] = lexical_bundle
        # Compatibility fields remain active-only; corrected trainers consume
        # corrected_fields and the canonical [M+N] assignment instead.
        teacher_scores = torch.as_tensor(
            projection["teacher_matrix_mplus"], dtype=torch.float32
        )[:, :num_frontiers]
        switch_regret_labels, switch_regret_mask = self._build_switch_regret_labels(
            teacher_scores=teacher_scores,
            label_mask=pair_label_mask,
            current_candidates=current_candidates,
            locked_targets=locked_targets,
        )
        return TeamChoiceTeacherResult(
            teacher_scores=teacher_scores,
            teacher_assignment=canonical_assignment,
            execution_targets=execution_targets,
            execution_frontier_indices=execution_frontier_indices,
            labels=labels,
            label_mask=pair_label_mask,
            action_mask=active_mask,
            switch_regret_labels=switch_regret_labels,
            switch_regret_mask=switch_regret_mask,
            debug={
                "protocol": "corrected_o3b_exact_v1",
                "joint_action_count": int(actions.shape[0]),
                "best_plan_score": float(projection["direct_best_return"]),
                "best_joint_action_columns": canonical_assignment.tolist(),
                "declared_execution_targets": self._jsonable_target_map(
                    execution_targets
                ),
                "executed_execution_targets": self._jsonable_target_map(
                    execution_targets
                ),
                "declared_execution_match": True,
                "joint_action_hash": projection["joint_action_hash"],
                "all_private_action_hash": projection["all_private_action_hash"],
                "private_keep_suppressed_active_columns": suppressed_active_columns,
                "private_keep_suppressed_active_cells": [
                    [int(robot_idx), int(column)]
                    for robot_idx, column in suppressed_active_cells
                ],
                "private_keep_handoff_protocol": PRIVATE_KEEP_HANDOFF_PROTOCOL,
                "rank_replay_enabled": bool(rank_replay_enabled),
                "rank_replay_repeat_count": int(rank_replay_count),
                "rank_replay_protocol_hash": (
                    None
                    if replay_calibration is None
                    else replay_calibration["rank_replay_protocol_hash"]
                ),
            },
            corrected_fields=corrected_fields,
        )

    def _evaluate_exact_target_action(
        self,
        target_map: Mapping[str, Optional[Tuple[float, float]]],
        *,
        active_candidates: Mapping[str, FrontierCandidate],
        decision_pocket_cells: Mapping[tuple[int, int], torch.Tensor],
        astar_distance_fn: Optional[
            Callable[[Tuple[float, float], Tuple[float, float]], Optional[float]]
        ],
        branch_seed: Optional[int] = None,
    ) -> tuple[
        float,
        Dict[str, Dict[str, float | int]],
        list[float],
        list[float],
        Optional[Mapping[str, torch.Tensor]],
    ]:
        if branch_seed is not None and self.seeded_env_builder is None:
            raise ValueError("branch_seed requires seeded_env_builder")
        env = (
            self.env_builder(())
            if branch_seed is None
            else self.seeded_env_builder((), int(branch_seed))
        )
        try:
            before = env.get_visualization_state()
            if str(self.config.return_objective) == "rollout_path_auc":
                return self._evaluate_rollout_path_auc_action(
                    env,
                    target_map=target_map,
                    active_candidates=active_candidates,
                    decision_pocket_cells=decision_pocket_cells,
                    before=before,
                    astar_distance_fn=astar_distance_fn,
                )
            for _ in range(max(1, int(self.config.execute_repeat))):
                self.step_fn(env, target_map)
            after = env.get_visualization_state()
        finally:
            self._safe_close(env)

        pair_labels: Dict[str, Dict[str, float | int]] = {}
        coverage_gain = max(
            0.0,
            float(after.get("coverage_rate", 0.0))
            - float(before.get("coverage_rate", 0.0)),
        )
        cleared_count = 0.0
        remain_sum = 0.0
        for robot_name, candidate in active_candidates.items():
            label = self.labeler.label_pair_from_snapshots(
                before,
                after,
                robot_name,
                candidate.target_xy,
                astar_distance_fn=astar_distance_fn,
            )
            pair_labels[robot_name] = label
            cleared_count += float(int(label["target_region_outcome"]) == 1)
            remain_sum += float(label["remaining_distance"])
        active_count = int(len(active_candidates))
        team_return = float(coverage_gain)
        if active_count == 0:
            team_return -= float(self.config.idle_penalty)
        team_return += float(self.config.clear_bonus_tiebreak) * cleared_count
        team_return -= float(self.config.remain_penalty_tiebreak) * remain_sum
        return (
            team_return,
            pair_labels,
            [
                float(coverage_gain),
                float(cleared_count),
                float(remain_sum),
                float(active_count),
            ],
            self._zero_privileged_semantic_outcome(),
            None,
        )

    def _evaluate_rollout_path_auc_action(
        self,
        env: Any,
        *,
        target_map: Mapping[
            str, Optional[Tuple[float, float]]
        ],
        active_candidates: Mapping[str, FrontierCandidate],
        decision_pocket_cells: Mapping[tuple[int, int], torch.Tensor],
        before: Mapping[str, Any],
        astar_distance_fn: Optional[
            Callable[[Tuple[float, float], Tuple[float, float]], Optional[float]]
        ],
    ) -> tuple[
        float,
        Dict[str, Dict[str, float | int]],
        list[float],
        list[float],
        Optional[Mapping[str, torch.Tensor]],
    ]:
        """Evaluate one joint first action with the frozen deadline AUC reward."""

        if self.continuation_fn is None or (
            self.rollout_metric_fn is None
            and self.rollout_metric_factory is None
        ):
            raise RuntimeError("rollout_path_auc callbacks were not configured")
        metric_fn = (
            self.rollout_metric_factory(env)
            if self.rollout_metric_factory is not None
            else self.rollout_metric_fn
        )
        if metric_fn is None:  # defensive narrowing for type checkers
            raise RuntimeError("rollout path-AUC metric callback is missing")
        pocket_measurements = self._measure_transition_pockets_before(
            env,
            active_candidates=active_candidates,
            decision_pocket_cells=decision_pocket_cells,
        )
        rollout = execute_path_auc_rollout(
            env,
            target_map,
            deadline_steps=int(self.config.rollout_deadline_steps),
            action_repeat=max(1, int(self.config.execute_repeat)),
            step_seconds=float(self.config.rollout_step_seconds),
            step_fn=self.step_fn,
            continuation_fn=self.continuation_fn,
            metric_fn=metric_fn,
        )
        after = env.get_visualization_state()
        pair_labels: Dict[str, Dict[str, float | int]] = {}
        opened_cells: list[torch.Tensor] = []
        for robot_name, candidate in active_candidates.items():
            label = self.labeler.label_pair_from_snapshots(
                before,
                after,
                robot_name,
                candidate.target_xy,
                astar_distance_fn=astar_distance_fn,
            )
            measurement = pocket_measurements.get(robot_name)
            if measurement is not None:
                pocket_result = self._finish_transition_pocket_measurement(
                    env,
                    robot_name=robot_name,
                    candidate=candidate,
                    measurement=measurement,
                )
                if pocket_result is not None:
                    pocket_label, pocket_opened_cells = pocket_result
                    label.update(pocket_label)
                    opened_cells.append(pocket_opened_cells)
            pair_labels[robot_name] = label
        semantic_outcome, semantic_trace = (
            self._privileged_semantic_outcome_and_trace(opened_cells)
        )
        return (
            float(rollout.score_pp),
            pair_labels,
            [
                float(rollout.score_pp),
                float(rollout.final_union_coverage),
                float(rollout.path_m),
                float(len(active_candidates)),
            ],
            semantic_outcome,
            semantic_trace,
        )

    def _normalize_decision_pocket_cells(
        self,
        value: Optional[Mapping[tuple[int, int], Any]],
        *,
        pair_label_mask: torch.Tensor,
    ) -> Dict[tuple[int, int], torch.Tensor]:
        enabled = bool(self.config.transition_pocket_sidecar_enabled)
        required = bool(self.config.transition_pocket_sidecar_required)
        if not enabled:
            if value is not None:
                raise ValueError(
                    "decision_pocket_cells were provided while the sidecar is disabled"
                )
            return {}
        if value is None:
            if required:
                raise ValueError(
                    "required transition pocket sidecar is missing decision pockets"
                )
            return {}

        num_robots, num_frontiers = map(int, pair_label_mask.shape)
        normalized: Dict[tuple[int, int], torch.Tensor] = {}
        for raw_key, raw_cells in value.items():
            if not isinstance(raw_key, tuple) or len(raw_key) != 2:
                raise ValueError(
                    "decision pocket keys must be (robot_index, frontier_index)"
                )
            robot_index, frontier_index = (int(raw_key[0]), int(raw_key[1]))
            if not (
                0 <= robot_index < num_robots
                and 0 <= frontier_index < num_frontiers
            ):
                raise ValueError("decision pocket key is outside [N,M]")
            if not bool(pair_label_mask[robot_index, frontier_index]):
                # The collector freezes deployment candidates before the exact
                # owner-private KEEP de-duplication.  Such cells are legitimate
                # inputs but must never become measured exact-pair labels.
                continue
            raw_tensor = torch.as_tensor(raw_cells)
            if raw_tensor.dim() != 2 or int(raw_tensor.shape[1]) != 2:
                raise ValueError("decision pocket cells must have shape [K,2]")
            if raw_tensor.dtype.is_floating_point:
                if not bool(torch.isfinite(raw_tensor).all()) or not bool(
                    (raw_tensor == raw_tensor.round()).all()
                ):
                    raise ValueError(
                        "decision pocket cells must contain finite integer coordinates"
                    )
            cells = raw_tensor.to(dtype=torch.long, device="cpu").clone()
            if bool((cells < 0).any()):
                raise ValueError("decision pocket cells cannot be negative")
            if int(torch.unique(cells, dim=0).shape[0]) != int(cells.shape[0]):
                raise ValueError("decision pocket cells must be unique")
            normalized[(robot_index, frontier_index)] = cells

        if required:
            missing = [
                (robot_index, frontier_index)
                for robot_index, frontier_index in torch.nonzero(
                    pair_label_mask, as_tuple=False
                ).tolist()
                if (int(robot_index), int(frontier_index)) not in normalized
            ]
            if missing:
                raise ValueError(
                    "required transition pocket sidecar is missing legal pairs: "
                    f"{missing[:5]}"
                )
        return normalized

    def _normalize_privileged_semantic_grid(
        self, value: Optional[Mapping[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        enabled = bool(self.config.privileged_semantic_tiebreak_enabled)
        if not enabled:
            if value is not None:
                raise ValueError(
                    "privileged_semantic_grid was provided while the tie-break is disabled"
                )
            return None
        if not isinstance(value, Mapping):
            raise ValueError(
                "privileged semantic tie-break requires a label-only GT grid"
            )
        if value.get("schema") != "privileged_semantic_grid.v1":
            raise ValueError("unexpected privileged semantic grid schema")
        names = [str(name) for name in value.get("ontology_names", ())]
        if not names or len(names) > 16 or len(names) != len(set(names)):
            raise ValueError("privileged semantic ontology names are invalid")
        missing_transition = sorted(
            set(PRIVILEGED_TRANSITION_CLASSES) - set(names)
        )
        missing_room = sorted(set(PRIVILEGED_ROOM_CLASSES) - set(names))
        if missing_transition or missing_room:
            raise ValueError(
                "privileged semantic ontology misses frozen classes: "
                f"transition={missing_transition}, room={missing_room}"
            )
        raw_bitmask = np.asarray(value.get("class_bitmask"))
        if raw_bitmask.dtype != np.uint16 or raw_bitmask.ndim != 2:
            raise TypeError(
                "privileged semantic class_bitmask must be uint16 [H,W]"
            )
        if raw_bitmask.size <= 0:
            raise ValueError("privileged semantic class_bitmask is empty")
        bitmask = np.ascontiguousarray(raw_bitmask)
        digest = hashlib.sha256()
        digest.update(str(bitmask.dtype).encode("ascii"))
        digest.update(json.dumps(list(bitmask.shape)).encode("ascii"))
        digest.update(bitmask.tobytes())
        bitmask_sha256 = digest.hexdigest()
        provenance = value.get("provenance")
        if not isinstance(provenance, Mapping):
            raise ValueError("privileged semantic grid provenance is missing")
        required_provenance = {
            "schema": "privileged_semantic_grid.v1",
            "semantic_input_used_for_label": False,
            "privileged_gt_label": True,
            "student_input_allowed": False,
            "class_bitmask_sha256": bitmask_sha256,
        }
        for key, expected in required_provenance.items():
            if provenance.get(key) != expected:
                raise ValueError(
                    "privileged semantic provenance drifted for "
                    f"{key}: {provenance.get(key)!r} != {expected!r}"
                )
        if list(provenance.get("ontology_names", ())) != names:
            raise ValueError("privileged semantic ontology provenance drifted")
        if list(provenance.get("map_shape", ())) != list(bitmask.shape):
            raise ValueError("privileged semantic map-shape provenance drifted")
        expected_grid_sha256 = _canonical_sha256(dict(provenance))
        if str(value.get("grid_sha256", "")) != expected_grid_sha256:
            raise ValueError("privileged semantic grid SHA-256 is not reproducible")
        transition_bits = sum(
            1 << names.index(name) for name in PRIVILEGED_TRANSITION_CLASSES
        )
        room_bits = sum(
            1 << names.index(name) for name in PRIVILEGED_ROOM_CLASSES
        )
        component_membership = self._normalize_semantic_component_membership(
            value.get("semantic_component_membership"),
            ontology_names=names,
            class_bitmask=bitmask,
            grid_provenance=provenance,
        )
        if component_membership is not None:
            binding = {
                "semantic_component_membership_schema": (
                    SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA
                ),
                "semantic_component_membership_sha256": (
                    component_membership["membership_sha256"]
                ),
                "semantic_component_membership_bound_to_grid": True,
            }
            for name, expected in binding.items():
                if provenance.get(name) != expected:
                    raise ValueError(
                        f"privileged semantic grid/component binding drifted for {name}"
                    )
        elif any(
            name in provenance
            for name in (
                "semantic_component_membership_schema",
                "semantic_component_membership_sha256",
                "semantic_component_membership_bound_to_grid",
            )
        ):
            raise ValueError("grid provenance binds a missing component membership")
        outcome_components = list(PRIVILEGED_SEMANTIC_COMPONENTS)
        if component_membership is not None:
            outcome_components.extend(PRIVILEGED_SEMANTIC_OPENED_COMPONENTS)
        return {
            "class_bitmask": torch.from_numpy(
                bitmask.astype(np.int64, copy=True)
            ),
            "ontology_names": names,
            "transition_bits": int(transition_bits),
            "room_bits": int(room_bits),
            "transition_class_ids": tuple(
                names.index(name) for name in PRIVILEGED_TRANSITION_CLASSES
            ),
            "room_class_ids": tuple(
                names.index(name) for name in PRIVILEGED_ROOM_CLASSES
            ),
            "grid_sha256": expected_grid_sha256,
            "provenance": dict(provenance),
            "component_membership": component_membership,
            "outcome_components": tuple(outcome_components),
        }

    @staticmethod
    def _normalize_semantic_component_membership(
        value: Any,
        *,
        ontology_names: Sequence[str],
        class_bitmask: np.ndarray,
        grid_provenance: Mapping[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if value is None:
            return None
        if not isinstance(value, Mapping) or value.get("schema") != (
            SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA
        ):
            raise ValueError("unexpected semantic component membership schema")
        expected_keys = {
            "schema",
            "cell_offsets",
            "component_ids",
            "component_class",
            "component_area_m2",
            "component_instance_id",
            "component_source_index",
            "provenance",
            "membership_sha256",
        }
        if set(value) != expected_keys:
            raise ValueError("semantic component membership keys drifted")
        array_contract = {
            "cell_offsets": np.dtype(np.int64),
            "component_ids": np.dtype(np.int32),
            "component_class": np.dtype(np.uint8),
            "component_area_m2": np.dtype(np.float32),
            "component_instance_id": np.dtype(np.int64),
            "component_source_index": np.dtype(np.int32),
        }
        arrays: Dict[str, np.ndarray] = {}
        for name, dtype in array_contract.items():
            raw = np.asarray(value.get(name))
            if raw.dtype != dtype or raw.ndim != 1:
                raise TypeError(
                    f"semantic component {name} must be one-dimensional {dtype}"
                )
            arrays[name] = np.ascontiguousarray(raw)

        height, width = map(int, class_bitmask.shape)
        class_bitmask_sha256 = _array_sha256(class_bitmask)
        offsets = arrays["cell_offsets"]
        component_ids = arrays["component_ids"]
        component_class = arrays["component_class"]
        component_count = int(component_class.size)
        if offsets.shape != (height * width + 1,):
            raise ValueError("semantic component cell_offsets length drifted")
        if int(offsets[0]) != 0 or int(offsets[-1]) != int(component_ids.size):
            raise ValueError("semantic component CSR endpoints drifted")
        if bool((np.diff(offsets) < 0).any()):
            raise ValueError("semantic component CSR offsets are not monotone")
        if component_ids.size and (
            int(component_ids.min()) < 0
            or int(component_ids.max()) >= component_count
        ):
            raise ValueError("semantic component ID lies outside the table")
        cell_ids = np.repeat(
            np.arange(height * width, dtype=np.int64),
            np.diff(offsets),
        )
        if int(cell_ids.size) != int(component_ids.size):
            raise ValueError("semantic component CSR expansion drifted")
        if component_ids.size:
            classes_by_edge = component_class[component_ids].astype(
                np.int64, copy=False
            )
            bits_by_edge = np.asarray(class_bitmask).reshape(-1)[cell_ids]
            if bool(
                (
                    (
                        bits_by_edge.astype(np.int64, copy=False)
                        & (np.int64(1) << classes_by_edge)
                    )
                    == 0
                ).any()
            ):
                raise ValueError(
                    "semantic component membership disagrees with class bitmask"
                )
            same_cell = cell_ids[1:] == cell_ids[:-1]
            if bool(
                (
                    same_cell
                    & (component_ids[1:] <= component_ids[:-1])
                ).any()
            ):
                raise ValueError(
                    "semantic component IDs must be unique/sorted within each cell"
                )
        reconstructed = np.zeros((height * width,), dtype=np.uint16)
        if component_ids.size:
            edge_bits = (
                np.uint32(1)
                << component_class[component_ids].astype(np.uint32, copy=False)
            ).astype(np.uint16, copy=False)
            np.bitwise_or.at(reconstructed, cell_ids, edge_bits)
        if not np.array_equal(reconstructed, class_bitmask.reshape(-1)):
            raise ValueError(
                "semantic component membership is not a complete inverse of class bitmask"
            )
        if component_class.size and int(component_class.max()) >= len(
            ontology_names
        ):
            raise ValueError("semantic component class lies outside the ontology")
        for name in (
            "component_area_m2",
            "component_instance_id",
            "component_source_index",
        ):
            if int(arrays[name].size) != component_count:
                raise ValueError(f"semantic component {name} length drifted")
        if bool(~np.isfinite(arrays["component_area_m2"]).all()) or bool(
            (arrays["component_area_m2"] <= 0.0).any()
        ):
            raise ValueError("semantic component area must be finite and positive")
        if bool((arrays["component_instance_id"] <= 0).any()) or bool(
            (arrays["component_source_index"] < 0).any()
        ):
            raise ValueError("semantic component source identity is invalid")
        if component_count:
            source_identity = np.stack(
                (
                    arrays["component_instance_id"],
                    arrays["component_source_index"].astype(np.int64),
                ),
                axis=1,
            )
            if int(np.unique(source_identity, axis=0).shape[0]) != component_count:
                raise ValueError("semantic component source identity is not unique")
        resolution = float(grid_provenance.get("map_resolution_m", float("nan")))
        if not np.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("semantic component grid resolution is invalid")
        expected_area = (
            np.bincount(component_ids, minlength=component_count).astype(
                np.float64
            )
            * resolution
            * resolution
        ).astype(np.float32)
        if not np.array_equal(arrays["component_area_m2"], expected_area):
            raise ValueError("semantic component area does not match CSR support")

        provenance = value.get("provenance")
        if not isinstance(provenance, Mapping):
            raise ValueError("semantic component membership provenance is missing")
        expected_provenance_keys = {
            "schema",
            "object_table_sha256",
            "class_bitmask_sha256",
            "ontology_artifact_sha256",
            "ontology_names",
            "map_shape",
            "map_origin_xy",
            "map_resolution_m",
            "component_id_assignment",
            "cell_layout",
            "component_count",
            "membership_edge_count",
            "cell_offsets_sha256",
            "component_ids_sha256",
            "component_class_sha256",
            "component_area_m2_sha256",
            "component_instance_id_sha256",
            "component_source_index_sha256",
            "semantic_input_used_for_label",
            "privileged_gt_label",
            "student_input_allowed",
        }
        if set(provenance) != expected_provenance_keys:
            raise ValueError("semantic component provenance keys drifted")
        fixed = {
            "schema": SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA,
            "class_bitmask_sha256": str(class_bitmask_sha256),
            "ontology_names": [str(name) for name in ontology_names],
            "map_shape": [height, width],
            "component_id_assignment": (
                "dense_rasterized_mapped_object_component_order"
            ),
            "cell_layout": "flat_index=y*width+x",
            "component_count": component_count,
            "membership_edge_count": int(component_ids.size),
            "semantic_input_used_for_label": False,
            "privileged_gt_label": True,
            "student_input_allowed": False,
        }
        for name, expected in fixed.items():
            if provenance.get(name) != expected:
                raise ValueError(
                    f"semantic component provenance drifted for {name}"
                )
        for name in (
            "object_table_sha256",
            "ontology_artifact_sha256",
            "map_origin_xy",
            "map_resolution_m",
        ):
            if provenance.get(name) != grid_provenance.get(name):
                raise ValueError(
                    f"semantic component provenance is not bound to grid {name}"
                )
        for name in array_contract:
            if provenance.get(f"{name}_sha256") != _array_sha256(arrays[name]):
                raise ValueError(
                    f"semantic component {name} SHA-256 is not reproducible"
                )
        membership_sha256 = _canonical_sha256(dict(provenance))
        if str(value.get("membership_sha256", "")) != membership_sha256:
            raise ValueError("semantic component membership SHA-256 drifted")
        return {
            **{
                name: torch.from_numpy(array.copy())
                for name, array in arrays.items()
            },
            "provenance": dict(provenance),
            "membership_sha256": membership_sha256,
        }

    @staticmethod
    def _decision_pocket_cells_sha256(
        pockets: Mapping[tuple[int, int], torch.Tensor],
    ) -> str:
        payload = [
            {
                "robot_index": int(robot_index),
                "frontier_index": int(frontier_index),
                "cells_xy": torch.as_tensor(cells, dtype=torch.long).tolist(),
            }
            for (robot_index, frontier_index), cells in sorted(pockets.items())
        ]
        return _canonical_sha256(payload)

    def _measure_transition_pockets_before(
        self,
        env: Any,
        *,
        active_candidates: Mapping[str, FrontierCandidate],
        decision_pocket_cells: Mapping[tuple[int, int], torch.Tensor],
    ) -> Dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
        if not bool(self.config.transition_pocket_sidecar_enabled):
            return {}
        required = bool(self.config.transition_pocket_sidecar_required)
        measurements: Dict[
            str, tuple[torch.Tensor, torch.Tensor, float]
        ] = {}
        for robot_name, candidate in active_candidates.items():
            robot_index = self.robot_names.index(robot_name)
            frontier_index = int(candidate.frontier_index)
            cells = decision_pocket_cells.get((robot_index, frontier_index))
            if cells is None:
                if required:
                    raise RuntimeError(
                        "required transition pocket is missing during branch evaluation"
                    )
                continue
            cell_count = int(cells.shape[0])
            if cell_count == 0:
                continue
            try:
                known_before = self._pocket_known_mask(env, cells)
                cell_area_m2 = float(env.map_cell_area_m2)
                if not torch.isfinite(torch.tensor(cell_area_m2)) or cell_area_m2 <= 0.0:
                    raise ValueError("map_cell_area_m2 must be finite and positive")
            except Exception as exc:
                if required:
                    raise RuntimeError(
                        "required transition pocket pre-rollout measurement failed for "
                        f"{robot_name}:{frontier_index}"
                    ) from exc
                continue
            measurements[robot_name] = (cells, known_before, cell_area_m2)
        return measurements

    @staticmethod
    def _pocket_known_mask(env: Any, cells: torch.Tensor) -> torch.Tensor:
        """Return cell-level truth matching ``pocket_known_count`` exactly."""

        grid = getattr(env, "global_map", None)
        coordinates = torch.as_tensor(cells, dtype=torch.long).detach().cpu()
        if coordinates.dim() != 2 or int(coordinates.shape[1]) != 2:
            raise ValueError("transition pocket cells must have shape [K,2]")
        if grid is None:
            # Lightweight test/fallback environments may expose only the
            # public count API. Querying one cell at a time is exactly
            # equivalent and is never used by the formal Lite runtime.
            known = torch.tensor(
                [
                    int(env.pocket_known_count(cell.view(1, 2).numpy())) == 1
                    for cell in coordinates
                ],
                dtype=torch.bool,
            )
        else:
            value = np.asarray(grid)
            if value.ndim != 2:
                raise ValueError("branch global_map must be two-dimensional")
            x = coordinates[:, 0].numpy()
            y = coordinates[:, 1].numpy()
            if bool(
                (
                    (x < 0)
                    | (x >= value.shape[1])
                    | (y < 0)
                    | (y >= value.shape[0])
                ).any()
            ):
                raise ValueError(
                    "transition pocket cell is outside branch global_map"
                )
            known = torch.from_numpy(
                np.asarray(value[y, x] != -1, dtype=np.bool_)
            )
        expected_count = int(env.pocket_known_count(coordinates.numpy()))
        if int(known.sum().item()) != expected_count:
            raise RuntimeError(
                "cell-level known mask disagrees with pocket_known_count"
            )
        return known.clone()

    def _finish_transition_pocket_measurement(
        self,
        env: Any,
        *,
        robot_name: str,
        candidate: FrontierCandidate,
        measurement: tuple[torch.Tensor, torch.Tensor, float],
    ) -> Optional[tuple[Dict[str, float | int], torch.Tensor]]:
        cells, known_before, cell_area_m2 = measurement
        required = bool(self.config.transition_pocket_sidecar_required)
        cell_count = int(cells.shape[0])
        try:
            known_after = self._pocket_known_mask(env, cells)
            if tuple(known_after.shape) != tuple(known_before.shape):
                raise ValueError("transition pocket known-mask shape drifted")
            if bool((known_before & ~known_after).any()):
                raise ValueError(
                    "transition pocket knowledge regressed during one branch"
                )
            opened_mask = ~known_before & known_after
            opened_cell_coordinates = cells[opened_mask].clone()
            opened_cells = int(opened_mask.sum().item())
            pocket_area_m2 = float(cell_count) * float(cell_area_m2)
            opened_area_m2 = float(opened_cells) * float(cell_area_m2)
            open_fraction = float(opened_cells) / float(cell_count)
            if not 0.0 <= open_fraction <= 1.0:
                raise ValueError("transition pocket open fraction is outside [0,1]")
        except Exception as exc:
            if required:
                raise RuntimeError(
                    "required transition pocket deadline measurement failed for "
                    f"{robot_name}:{int(candidate.frontier_index)}"
                ) from exc
            return None
        return (
            {
                "target_local_unknown_to_known_gain": opened_area_m2,
                "target_local_pocket_area_m2": pocket_area_m2,
                "target_local_unknown_to_known_gain_mask": True,
                TRANSITION_POCKET_OPEN_FRACTION_TARGET: open_fraction,
                TRANSITION_POCKET_OPEN_FRACTION_MASK: True,
            },
            opened_cell_coordinates,
        )

    def _privileged_semantic_outcome_and_trace(
        self, opened_cells: Sequence[torch.Tensor]
    ) -> tuple[list[float], Optional[Mapping[str, torch.Tensor]]]:
        grid = self._privileged_semantic_grid
        if grid is None:
            return [0.0, 0.0], None
        nonempty = [
            torch.as_tensor(cells, dtype=torch.long).reshape(-1, 2)
            for cells in opened_cells
            if int(torch.as_tensor(cells).numel()) > 0
        ]
        union = (
            torch.unique(torch.cat(nonempty, dim=0), dim=0)
            if nonempty
            else torch.empty((0, 2), dtype=torch.long)
        )
        bitmask = torch.as_tensor(grid["class_bitmask"], dtype=torch.long)
        x = union[:, 0]
        y = union[:, 1]
        if bool(
            (
                (x < 0)
                | (x >= int(bitmask.shape[1]))
                | (y < 0)
                | (y >= int(bitmask.shape[0]))
            ).any()
        ):
            raise ValueError(
                "opened transition cell is outside privileged semantic grid"
            )
        values = bitmask[y, x]
        transition_count = int(
            ((values & int(grid["transition_bits"])) != 0).sum().item()
        )
        room_count = int(
            ((values & int(grid["room_bits"])) != 0).sum().item()
        )
        result = [float(transition_count), float(room_count)]
        membership = grid.get("component_membership")
        if membership is None:
            return result, None
        offsets = torch.as_tensor(
            membership["cell_offsets"], dtype=torch.long
        )
        component_ids = torch.as_tensor(
            membership["component_ids"], dtype=torch.long
        )
        flat = y * int(bitmask.shape[1]) + x
        touched_parts = [
            component_ids[int(offsets[index]) : int(offsets[index + 1])]
            for index in flat.tolist()
            if int(offsets[index + 1]) > int(offsets[index])
        ]
        if touched_parts:
            touched = torch.unique(torch.cat(touched_parts)).sort().values
            component_class = torch.as_tensor(
                membership["component_class"], dtype=torch.long
            )[touched]
            transition_classes = torch.as_tensor(
                grid["transition_class_ids"], dtype=torch.long
            )
            room_classes = torch.as_tensor(
                grid["room_class_ids"], dtype=torch.long
            )
            transition_components = int(
                (component_class[:, None] == transition_classes[None, :])
                .any(dim=1)
                .sum()
                .item()
            )
            room_components = int(
                (component_class[:, None] == room_classes[None, :])
                .any(dim=1)
                .sum()
                .item()
            )
        else:
            touched = torch.empty((0,), dtype=torch.long)
            component_class = torch.empty((0,), dtype=torch.long)
            transition_components = 0
            room_components = 0
        result.extend(
            [float(transition_components), float(room_components)]
        )
        return result, {
            "opened_cell_xy": union.to(dtype=torch.int64).clone(),
            "component_ids": touched.to(dtype=torch.int32).clone(),
            "component_class": component_class.to(dtype=torch.uint8).clone(),
        }

    def _zero_privileged_semantic_outcome(self) -> list[float]:
        width = len(PRIVILEGED_SEMANTIC_COMPONENTS)
        if self._privileged_semantic_grid is not None:
            width = len(self._privileged_semantic_grid["outcome_components"])
        return [0.0] * int(width)

    def _joint_return_component_names(self) -> list[str]:
        if str(self.config.return_objective) == "rollout_path_auc":
            return [
                "coverage_auc_path_pp",
                "final_union_coverage",
                "team_path_m",
                "active_count",
            ]
        return [
            "coverage_gain",
            "cleared_count",
            "remaining_distance_sum",
            "active_count",
        ]

    def _joint_return_formula_id(self) -> str:
        if str(self.config.return_objective) == "rollout_path_auc":
            return "deadline_team_union_coverage_auc_path_v1"
        return "o1_matched_one_step_v1"

    def _joint_return_formula_weights(self) -> Dict[str, float]:
        if str(self.config.return_objective) == "rollout_path_auc":
            return {"coverage_auc_path_pp": 1.0}
        return {
            "coverage_gain": 1.0,
            "cleared_count": float(self.config.clear_bonus_tiebreak),
            "remaining_distance_sum": -float(
                self.config.remain_penalty_tiebreak
            ),
            "all_private_idle_indicator": -float(self.config.idle_penalty),
        }

    def _evaluate_joint_action(
        self,
        joint_action: Mapping[str, Optional[FrontierCandidate]],
        *,
        astar_distance_fn: Optional[Callable[[Tuple[float, float], Tuple[float, float]], Optional[float]]] = None,
    ) -> tuple[float, Dict[str, Dict[str, float | int]]]:
        env = self.env_builder(())
        try:
            before = env.get_visualization_state()
            target_map = self._targets_from_action(joint_action)
            if str(self.config.return_objective) == "rollout_path_auc":
                active_candidates = {
                    robot_name: candidate
                    for robot_name, candidate in joint_action.items()
                    if candidate is not None
                }
                team_return, pair_labels, _ = (
                    self._evaluate_rollout_path_auc_action(
                        env,
                        target_map=target_map,
                        active_candidates=active_candidates,
                        decision_pocket_cells={},
                        before=before,
                        astar_distance_fn=astar_distance_fn,
                    )
                )
                return team_return, pair_labels
            for _ in range(max(1, int(self.config.execute_repeat))):
                self.step_fn(env, target_map)
            after = env.get_visualization_state()
        finally:
            self._safe_close(env)

        pair_labels: Dict[str, Dict[str, float | int]] = {}
        coverage_gain = max(0.0, float(after.get("coverage_rate", 0.0)) - float(before.get("coverage_rate", 0.0)))
        cleared_count = 0.0
        remain_sum = 0.0
        active_count = 0

        for robot_name in self.robot_names:
            candidate = joint_action.get(robot_name)
            if candidate is None:
                continue
            label = self.labeler.label_pair_from_snapshots(
                before,
                after,
                robot_name,
                candidate.target_xy,
                astar_distance_fn=astar_distance_fn,
            )
            pair_labels[robot_name] = label
            cleared_count += float(int(label["target_region_outcome"]) == 1)
            remain_sum += float(label["remaining_distance"])
            active_count += 1

        team_return = float(coverage_gain)
        if active_count == 0:
            team_return -= float(self.config.idle_penalty)
        team_return += float(self.config.clear_bonus_tiebreak) * float(cleared_count)
        team_return -= float(self.config.remain_penalty_tiebreak) * float(remain_sum)
        return team_return, pair_labels

    def _build_label_mask(
        self,
        current_candidates: Mapping[str, Sequence[FrontierCandidate]],
        *,
        num_frontiers: int,
    ) -> torch.Tensor:
        mask = torch.zeros((len(self.robot_names), int(num_frontiers)), dtype=torch.bool)
        for robot_idx, robot_name in enumerate(self.robot_names):
            for candidate in current_candidates.get(robot_name, []):
                frontier_idx = int(candidate.frontier_index)
                if 0 <= frontier_idx < int(num_frontiers):
                    mask[robot_idx, frontier_idx] = True
        return mask

    def _trim_joint_actions(
        self,
        joint_actions: Sequence[Dict[str, Optional[FrontierCandidate]]],
        limit: int,
    ) -> list[Dict[str, Optional[FrontierCandidate]]]:
        if len(joint_actions) <= limit:
            return list(joint_actions)
        scored = sorted(
            joint_actions,
            key=lambda action: sum(1 for candidate in action.values() if candidate is not None),
            reverse=True,
        )
        head = scored[: max(1, limit // 2)]
        tail_pool = scored[max(1, limit // 2) :]
        remaining = max(0, limit - len(head))
        if remaining <= 0 or not tail_pool:
            return head[:limit]
        sampled = self.rng.sample(tail_pool, min(remaining, len(tail_pool)))
        return head + sampled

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
        for robot_idx, robot_name in enumerate(self.robot_names):
            assigned = int(teacher_assignment[robot_idx].item()) if robot_idx < int(teacher_assignment.numel()) else -1
            execution_frontier_indices[robot_name] = assigned
            target_xy: Optional[Tuple[float, float]] = None
            if assigned >= 0:
                for candidate in current_candidates.get(robot_name, []):
                    if int(candidate.frontier_index) == assigned:
                        target_xy = (float(candidate.target_xy[0]), float(candidate.target_xy[1]))
                        break
            execution_targets[robot_name] = target_xy
        return execution_targets, execution_frontier_indices

    def _build_switch_regret_labels(
        self,
        *,
        teacher_scores: torch.Tensor,
        label_mask: torch.Tensor,
        current_candidates: Mapping[str, Sequence[FrontierCandidate]],
        locked_targets: Optional[Mapping[str, Optional[Tuple[float, float]]]],
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Derive replanning-aware switch-regret labels from conditioned pair values.

        For each robot ``i`` with a valid locked target column ``c``:
          keep_value_i      = teacher_scores[i, c]
          switch_value_ij   = teacher_scores[i, j] - replan_cost * 1[j != c]
          switch_regret_ij  = max(0, keep_value_i + margin - switch_value_ij)
        Cells are only marked usable (``switch_regret_mask``) when the robot's
        locked target is valid AND the pair was actually evaluated by the teacher.
        """
        num_robots, num_frontiers = teacher_scores.shape
        same = torch.zeros((num_robots, num_frontiers), dtype=torch.float32)
        required = torch.zeros((num_robots, num_frontiers), dtype=torch.float32)
        switch_value = torch.zeros((num_robots, num_frontiers), dtype=torch.float32)
        switch_regret = torch.zeros((num_robots, num_frontiers), dtype=torch.float32)
        keep_value_i = torch.zeros((num_robots,), dtype=torch.float32)
        locked_valid_i = torch.zeros((num_robots,), dtype=torch.bool)
        usable_mask = torch.zeros((num_robots, num_frontiers), dtype=torch.bool)

        replan = float(self.config.switch_replan_cost)
        margin = float(self.config.switch_margin)
        tol = float(self.config.switch_match_tolerance_m)
        locked_targets = locked_targets or {}

        for robot_idx, robot_name in enumerate(self.robot_names):
            locked_xy = locked_targets.get(robot_name)
            locked_col = self._match_frontier_column(
                locked_xy, current_candidates.get(robot_name, []), tol
            )
            valid = (
                locked_col is not None
                and 0 <= locked_col < num_frontiers
                and bool(label_mask[robot_idx, locked_col])
                and float(teacher_scores[robot_idx, locked_col].item()) > -1e8
            )
            locked_valid_i[robot_idx] = bool(valid)
            if not valid:
                continue
            keep = float(teacher_scores[robot_idx, locked_col].item())
            keep_value_i[robot_idx] = keep
            for frontier_idx in range(num_frontiers):
                if not bool(label_mask[robot_idx, frontier_idx]):
                    continue
                score_ij = float(teacher_scores[robot_idx, frontier_idx].item())
                if score_ij <= -1e8:
                    continue
                is_same = frontier_idx == locked_col
                same[robot_idx, frontier_idx] = 1.0 if is_same else 0.0
                required[robot_idx, frontier_idx] = 0.0 if is_same else 1.0
                sv = score_ij - (0.0 if is_same else replan)
                switch_value[robot_idx, frontier_idx] = sv
                switch_regret[robot_idx, frontier_idx] = max(0.0, keep + margin - sv)
                usable_mask[robot_idx, frontier_idx] = True

        switch_regret_labels = {
            "same_as_locked_target_ij": same,
            "switch_required_ij": required,
            "switch_value_ij": switch_value,
            "switch_regret_ij": switch_regret,
            "keep_value_i": keep_value_i,
            "locked_target_valid_i": locked_valid_i,
        }
        return switch_regret_labels, usable_mask

    @staticmethod
    def _match_frontier_column(
        locked_xy: Optional[Tuple[float, float]],
        candidates: Sequence[FrontierCandidate],
        tol: float,
    ) -> Optional[int]:
        """Match a locked-target world position to the nearest current frontier
        column within ``tol`` metres; return its frontier_index or None."""
        if locked_xy is None:
            return None
        lx, ly = float(locked_xy[0]), float(locked_xy[1])
        best_idx: Optional[int] = None
        best_d: Optional[float] = None
        for cand in candidates:
            cx, cy = float(cand.target_xy[0]), float(cand.target_xy[1])
            d = ((lx - cx) ** 2 + (ly - cy) ** 2) ** 0.5
            if d <= tol and (best_d is None or d < best_d):
                best_d = d
                best_idx = int(cand.frontier_index)
        return best_idx

    @staticmethod
    def _default_unreachable_label() -> Dict[str, float | int]:
        return {
            "future_coverage_gain": 0.0,
            "future_frontier_cluster_count_delta": 0.0,
            "future_frontier_cluster_count_delta_ratio": 0.0,
            "future_executed_path_length": 0.0,
            "future_progress_rate": 0.0,
            "remaining_distance": 0.0,
            "target_region_outcome": 0,
        }

    @staticmethod
    def _jsonable_joint_action(
        joint_action: Optional[Mapping[str, Optional[FrontierCandidate]]],
    ) -> Optional[Dict[str, Any]]:
        if joint_action is None:
            return None
        payload: Dict[str, Any] = {}
        for robot_name, candidate in joint_action.items():
            if candidate is None:
                payload[robot_name] = None
            else:
                payload[robot_name] = {
                    "frontier_index": int(candidate.frontier_index),
                    "target_xy": [float(candidate.target_xy[0]), float(candidate.target_xy[1])],
                }
        return payload

    @staticmethod
    def _xy_physical_target_id(target_xy: Tuple[float, float]) -> str:
        """Stable physical identity used when the environment has no target ID."""

        return f"xy:{float(target_xy[0]):.6f}:{float(target_xy[1]):.6f}"

    @staticmethod
    def _jsonable_target_map(
        target_map: Mapping[str, Optional[Tuple[float, float]]],
    ) -> Dict[str, Optional[list[float]]]:
        return {
            str(robot_name): (
                None
                if target_xy is None
                else [float(target_xy[0]), float(target_xy[1])]
            )
            for robot_name, target_xy in target_map.items()
        }

    @staticmethod
    def _safe_close(env: Any) -> None:
        try:
            env.close()
        except Exception:
            pass
