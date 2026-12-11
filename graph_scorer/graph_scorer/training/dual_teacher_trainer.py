"""Opt-in trainer that adds an independent RL-teacher KL term.

The rollout-teacher trainer and its loss remain unchanged.  This module wraps
the existing criterion and obtains RL targets from the same sample immediately
before the criterion call.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import UninitializedParameter

from .dual_teacher import dual_teacher_kl
from .teacher_trainer import (
    TeacherTrainer,
    require_effective_score_supervision,
    require_score_supervision,
)
from .v22_losses import _structured_hamming_margin_loss


def _configure_conservative_trainable_modules(
    model: nn.Module,
    prefixes: Sequence[str],
) -> Tuple[Tuple[nn.Parameter, ...], Tuple[str, ...], Tuple[str, ...]]:
    """Freeze the model except for an explicit list of complete modules.

    This is intentionally local to the opt-in dual-teacher trainer.  The
    rollout-only trainer's ``train_only_head_prefixes`` contract is restricted
    to auxiliary probes and remains unchanged.
    """

    module_names = tuple(
        dict.fromkeys(str(prefix).strip().rstrip(".") for prefix in prefixes)
    )
    if not module_names or any(not name for name in module_names):
        raise ValueError(
            "dual_teacher.conservative_trainable_prefixes must contain "
            "at least one non-empty complete module name"
        )
    modules = dict(model.named_modules())
    missing_modules = sorted(name for name in module_names if name not in modules)
    if missing_modules:
        raise ValueError(
            "dual_teacher conservative prefixes must name complete modules: "
            f"{missing_modules}"
        )

    selected_parameters = []
    selected_names = []
    for name, parameter in model.named_parameters():
        selected = any(
            name == module_name or name.startswith(f"{module_name}.")
            for module_name in module_names
        )
        if isinstance(parameter, UninitializedParameter):
            parameter.requires_grad = selected
        else:
            parameter.requires_grad_(selected)
        if selected:
            selected_parameters.append(parameter)
            selected_names.append(name)
    if not selected_parameters:
        raise ValueError(
            "dual_teacher.conservative_trainable_prefixes selected no parameters"
        )
    return (
        tuple(selected_parameters),
        module_names,
        tuple(selected_names),
    )


def validate_rl_teacher_sample(
    sample: Mapping[str, Any],
    *,
    required_checkpoint_sha256: Optional[str] = None,
    required_ownership_bias_per_meter: Optional[float] = None,
    allow_action_mask_subset: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if sample.get("rl_teacher_logits") is None:
        raise KeyError("dual-teacher sample is missing rl_teacher_logits")
    if sample.get("rl_teacher_valid_mask") is None:
        raise KeyError("dual-teacher sample is missing rl_teacher_valid_mask")
    logits = torch.as_tensor(sample["rl_teacher_logits"], dtype=torch.float32)
    mask = torch.as_tensor(sample["rl_teacher_valid_mask"], dtype=torch.bool)
    if logits.dim() != 2 or logits.shape != mask.shape:
        raise ValueError("RL teacher logits and mask must have identical [N,M] shape")
    if bool(torch.isnan(logits).any()):
        raise ValueError("RL teacher logits contain NaN")
    if bool(mask.any()) and not bool(torch.isfinite(logits[mask]).all()):
        raise ValueError("RL teacher logits must be finite on valid cells")
    action_mask_value = sample.get("action_mask")
    if action_mask_value is not None:
        action_mask = torch.as_tensor(action_mask_value, dtype=torch.bool)
        same_shape = action_mask.shape == mask.shape
        exact_match = same_shape and torch.equal(action_mask, mask)
        valid_subset = bool(
            same_shape and not bool((action_mask & ~mask).any())
        )
        if not exact_match and not (
            allow_action_mask_subset and valid_subset
        ):
            raise ValueError(
                "RL teacher mask must exactly match the captured action mask, "
                "or contain it when exact-shortlist projection is enabled"
            )
        if allow_action_mask_subset:
            mask = action_mask

    provenance = sample.get("rl_teacher_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("dual-teacher sample has no RL provenance")
    checkpoint_metadata = provenance.get("checkpoint_metadata")
    checkpoint_sha256 = (
        checkpoint_metadata.get("sha256")
        if isinstance(checkpoint_metadata, Mapping)
        else None
    )
    if (
        required_checkpoint_sha256 is not None
        and checkpoint_sha256 != required_checkpoint_sha256
    ):
        raise ValueError(
            "RL teacher checkpoint mismatch: "
            f"{checkpoint_sha256!r} != {required_checkpoint_sha256!r}"
        )
    if required_ownership_bias_per_meter is not None:
        actual_bias = provenance.get("ownership_bias_per_meter")
        if actual_bias is None or not math.isclose(
            float(actual_bias),
            float(required_ownership_bias_per_meter),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                "RL teacher ownership bias mismatch: "
                f"{actual_bias!r} != {required_ownership_bias_per_meter!r}"
            )
    replay_audit = provenance.get("replay_graph_audit")
    replay_passed = (
        isinstance(replay_audit, Mapping)
        and replay_audit.get("passed") is True
    )
    same_process_capture = bool(
        provenance.get("capture_schema")
        == "graph_scorer.online_owned_rl_capture.v1"
        and provenance.get("capture_timing")
        == "same_process_exact_decision_state"
        and provenance.get("rollout_collector_source_modified") is False
        and provenance.get("observation_contract")
        == "LiteFineTuneEnv activated v1"
    )
    load_audit = provenance.get("load_audit")
    load_audit_passed = bool(
        isinstance(load_audit, Mapping)
        and all(
            load_audit.get(key) == []
            for key in (
                "graph_missing",
                "graph_unexpected",
                "actor_missing",
                "actor_unexpected",
            )
        )
    )
    if not replay_passed and not (same_process_capture and load_audit_passed):
        raise ValueError(
            "RL teacher requires either a passed replay audit or an exact "
            "same-process capture with a clean checkpoint load audit"
        )
    return logits, mask


def build_safe_rl_joint_target(
    sample: Mapping[str, Any],
    *,
    rl_valid_mask: torch.Tensor,
    max_rollout_regret: float,
    max_path_ratio: Optional[float] = None,
    require_disagreement: bool = True,
) -> Dict[str, Any]:
    """Validate the RL matching and gate it with measured rollout outcomes.

    The RL joint action is used only when every selected cell was evaluated by
    the unchanged rollout teacher and its mean rollout score is within the
    configured regret budget.  This prevents unmeasured actor preferences from
    silently becoming global coordination labels.
    """

    if not math.isfinite(float(max_rollout_regret)) or float(
        max_rollout_regret
    ) < 0.0:
        raise ValueError("dual_teacher.rl_joint_max_rollout_regret must be finite and nonnegative")
    if max_path_ratio is not None and (
        not math.isfinite(float(max_path_ratio))
        or float(max_path_ratio) <= 0.0
    ):
        raise ValueError(
            "dual_teacher.rl_joint_max_path_ratio must be finite and positive"
        )
    provenance = sample.get("rl_teacher_provenance")
    if not isinstance(provenance, Mapping) or provenance.get(
        "joint_assignment_contract"
    ) != "strict_hungarian_maximum_cardinality_partial.v1":
        raise ValueError(
            "RL joint supervision requires the strict partial-Hungarian contract"
        )
    raw_assignment = sample.get("rl_teacher_assignment_optimal_unique")
    if raw_assignment is None:
        raise KeyError("dual-teacher sample is missing rl_teacher_assignment_optimal_unique")
    assignment = torch.as_tensor(raw_assignment, dtype=torch.long).reshape(-1)
    mask = torch.as_tensor(rl_valid_mask, dtype=torch.bool)
    if mask.dim() != 2 or assignment.shape != (mask.shape[0],):
        raise ValueError("RL joint assignment must be [N] for an [N,M] mask")
    rows = torch.arange(mask.shape[0])
    assigned = assignment >= 0
    if bool((assignment < -1).any()) or bool((assignment >= mask.shape[1]).any()):
        raise ValueError("RL joint assignment contains an out-of-range column")
    if bool(assigned.any()):
        assigned_rows = rows[assigned]
        assigned_columns = assignment[assigned]
        if not bool(mask[assigned_rows, assigned_columns].all()):
            raise ValueError("RL joint assignment selects an invalid action")
        if int(torch.unique(assigned_columns).numel()) != int(
            assigned_columns.numel()
        ):
            raise ValueError("RL joint assignment must be one-to-one")

    rollout_assignment_value = sample.get("teacher_assignment")
    rollout_scores_value = sample.get("teacher_scores")
    rollout_mask_value = sample.get("valid_mask")
    if (
        rollout_assignment_value is None
        or rollout_scores_value is None
        or rollout_mask_value is None
    ):
        raise KeyError("safe RL joint supervision requires rollout assignment, scores, and mask")
    rollout_assignment = torch.as_tensor(
        rollout_assignment_value, dtype=torch.long
    ).reshape(-1)
    rollout_scores = torch.as_tensor(rollout_scores_value, dtype=torch.float32)
    rollout_mask = torch.as_tensor(rollout_mask_value, dtype=torch.bool)
    if (
        rollout_assignment.shape != assignment.shape
        or rollout_scores.shape != mask.shape
        or rollout_mask.shape != mask.shape
    ):
        raise ValueError("rollout and RL joint targets do not align")
    if bool((rollout_mask & ~mask).any()):
        raise ValueError("rollout teacher mask contains a non-executable action")

    measured = True
    rl_joint_score = 0.0
    rollout_joint_score = 0.0
    for row in range(mask.shape[0]):
        rl_column = int(assignment[row].item())
        rollout_column = int(rollout_assignment[row].item())
        if rl_column >= 0:
            if not bool(rollout_mask[row, rl_column]):
                measured = False
            else:
                rl_joint_score += float(rollout_scores[row, rl_column].item())
        if rollout_column >= 0:
            if not bool(rollout_mask[row, rollout_column]):
                raise ValueError("rollout assignment selects an unmeasured action")
            rollout_joint_score += float(
                rollout_scores[row, rollout_column].item()
            )
    normalizer = float(max(mask.shape[0], 1))
    regret = (rollout_joint_score - rl_joint_score) / normalizer
    path_ratio = None
    path_eligible = True
    if max_path_ratio is not None:
        path_values = sample.get("future_executed_path_length")
        if path_values is None:
            raise KeyError(
                "path-gated RL joint supervision requires future_executed_path_length"
            )
        path_lengths = torch.as_tensor(path_values, dtype=torch.float32)
        if path_lengths.shape != mask.shape:
            raise ValueError("joint path labels do not align with the action mask")
        rl_path = 0.0
        rollout_path = 0.0
        for row in range(mask.shape[0]):
            rl_column = int(assignment[row].item())
            rollout_column = int(rollout_assignment[row].item())
            if rl_column >= 0:
                value = float(path_lengths[row, rl_column].item())
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError("RL joint action has an invalid path label")
                rl_path += value
            if rollout_column >= 0:
                value = float(path_lengths[row, rollout_column].item())
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError("rollout action has an invalid path label")
                rollout_path += value
        if rollout_path <= 1.0e-12:
            path_ratio = 1.0 if rl_path <= 1.0e-12 else float("inf")
        else:
            path_ratio = rl_path / rollout_path
        path_eligible = path_ratio <= float(max_path_ratio) + 1.0e-12
    disagreement = not torch.equal(assignment, rollout_assignment)
    eligible = bool(
        measured
        and regret <= float(max_rollout_regret) + 1.0e-12
        and path_eligible
        and (disagreement or not require_disagreement)
    )
    return {
        "assignment": assignment,
        "eligible": eligible,
        "measured": measured,
        "disagreement": disagreement,
        "rollout_regret": float(regret),
        "path_ratio": path_ratio,
        "path_eligible": path_eligible,
    }


def build_exact_constrained_dual_target(
    sample: Mapping[str, Any],
    *,
    rl_logits: torch.Tensor,
    rl_valid_mask: torch.Tensor,
    max_final_coverage_regret: float,
    max_path_auc_regret_pp: float,
    max_path_ratio: float,
    rl_preference_weight: float,
    require_rl_disagreement: bool = True,
    require_candidate_injection: bool = False,
) -> Dict[str, Any]:
    """Project RL preferences through an exact active-only rollout table.

    Unlike ``build_safe_rl_joint_target``, this mode never approximates a
    joint outcome by adding independent robot branches.  It uses the exact
    Path-AUC collector's measured joint coverage and path for every legal
    shortlist action.  Owner-private actions are accepted only as unmatched
    rows in a maximum-cardinality partial active assignment.
    """

    numeric_limits = {
        "max_final_coverage_regret": max_final_coverage_regret,
        "max_path_auc_regret_pp": max_path_auc_regret_pp,
        "rl_preference_weight": rl_preference_weight,
    }
    for name, value in numeric_limits.items():
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(f"dual_teacher.{name} must be finite and nonnegative")
    if not math.isfinite(float(max_path_ratio)) or float(max_path_ratio) <= 0.0:
        raise ValueError("dual_teacher.max_path_ratio must be finite and positive")

    meta = sample.get("meta")
    if not isinstance(meta, Mapping):
        raise ValueError("exact dual-teacher sample has no metadata")
    if meta.get("teacher_scoring_mode") != "rollout_path_auc":
        raise ValueError("exact dual target requires rollout_path_auc samples")
    if meta.get("objective_schema") != (
        "team_union_coverage_auc_over_team_path.v2"
    ):
        raise ValueError("exact dual target requires the Path-AUC v2 objective")
    if sample.get("joint_table_complete") is not True:
        raise ValueError("exact dual target requires a complete joint table")
    if sample.get("teacher_label_exact_or_sampled") != "exact":
        raise ValueError("exact dual target rejects sampled joint labels")
    if require_candidate_injection:
        provenance = sample.get("rl_teacher_provenance")
        injection = (
            provenance.get("candidate_injection")
            if isinstance(provenance, Mapping)
            else None
        )
        if not isinstance(injection, Mapping) or injection.get("enabled") is not True:
            raise ValueError("exact dual target requires RL candidate injection")
        verified_rows = injection.get("verified_rows")
        required_rows = injection.get("required_rows")
        if (
            not isinstance(verified_rows, list)
            or not isinstance(required_rows, int)
            or len(set(int(row) for row in verified_rows)) != required_rows
            or injection.get("original_collector_modified") is not False
        ):
            raise ValueError("RL candidate injection provenance is incomplete")

    logits = torch.as_tensor(rl_logits, dtype=torch.float64).detach().cpu()
    valid_mask = torch.as_tensor(
        rl_valid_mask, dtype=torch.bool
    ).detach().cpu()
    if logits.dim() != 2 or logits.shape != valid_mask.shape:
        raise ValueError("RL logits and mask must have identical [N,M] shape")
    if bool(valid_mask.any()) and not bool(torch.isfinite(logits[valid_mask]).all()):
        raise ValueError("RL logits must be finite on valid cells")
    robot_count, active_columns = valid_mask.shape

    action_columns = torch.as_tensor(
        sample.get("joint_action_columns"), dtype=torch.long
    ).detach().cpu()
    final_coverage = torch.as_tensor(
        sample.get("joint_final_union_coverage"), dtype=torch.float64
    ).detach().cpu().reshape(-1)
    path_auc = torch.as_tensor(
        sample.get("joint_coverage_auc_path_pp"), dtype=torch.float64
    ).detach().cpu().reshape(-1)
    joint_path = torch.as_tensor(
        sample.get("joint_path_m"), dtype=torch.float64
    ).detach().cpu().reshape(-1)
    if action_columns.dim() != 2 or action_columns.shape[1] != robot_count:
        raise ValueError("joint_action_columns must be [A,N]")
    action_count = int(action_columns.shape[0])
    if any(
        values.shape != (action_count,)
        for values in (final_coverage, path_auc, joint_path)
    ):
        raise ValueError("exact joint outcome vectors must align with actions")
    if int(sample.get("joint_action_count_evaluated", -1)) != action_count:
        raise ValueError("exact joint table evaluated-count mismatch")
    if not bool(
        torch.isfinite(final_coverage).all()
        and torch.isfinite(path_auc).all()
        and torch.isfinite(joint_path).all()
    ):
        raise ValueError("exact joint outcomes must be finite")
    if bool((final_coverage < 0.0).any()) or bool((final_coverage > 1.0).any()):
        raise ValueError("joint final coverage must be a fraction in [0,1]")
    if bool((joint_path < 0.0).any()):
        raise ValueError("joint path must be nonnegative")

    assignments = torch.full(
        (action_count, robot_count), -1, dtype=torch.long
    )
    legal = torch.ones(action_count, dtype=torch.bool)
    cardinality = torch.zeros(action_count, dtype=torch.long)
    for action_idx in range(action_count):
        used_active: set[int] = set()
        for robot_idx in range(robot_count):
            column = int(action_columns[action_idx, robot_idx].item())
            if 0 <= column < active_columns:
                if not bool(valid_mask[robot_idx, column]) or column in used_active:
                    legal[action_idx] = False
                    break
                used_active.add(column)
                assignments[action_idx, robot_idx] = column
                cardinality[action_idx] += 1
            elif column != active_columns + robot_idx:
                legal[action_idx] = False
                break
    if not bool(legal.any()):
        raise ValueError("exact joint table has no legal active/private action")
    maximum_cardinality = int(cardinality[legal].max().item())
    eligible = legal & (cardinality == maximum_cardinality)
    if maximum_cardinality <= 0:
        raise ValueError("exact joint table has no executable active action")

    eligible_indices = torch.nonzero(eligible, as_tuple=False).reshape(-1)
    best_coverage = float(final_coverage[eligible_indices].max().item())
    coverage_safe = eligible & (
        final_coverage
        >= best_coverage - float(max_final_coverage_regret) - 1.0e-12
    )
    coverage_indices = torch.nonzero(
        coverage_safe, as_tuple=False
    ).reshape(-1)
    if coverage_indices.numel() == 0:
        raise RuntimeError("coverage constraint removed every exact joint action")

    def _best_index(indices: torch.Tensor, scores: torch.Tensor) -> int:
        return max(
            (int(index.item()) for index in indices),
            key=lambda index: (
                float(scores[index].item()),
                float(final_coverage[index].item()),
                -float(joint_path[index].item()),
                -index,
            ),
        )

    path_auc_reference_index = _best_index(coverage_indices, path_auc)
    reference_auc = float(path_auc[path_auc_reference_index].item())
    reference_path = float(joint_path[path_auc_reference_index].item())
    auc_safe = coverage_safe & (
        path_auc >= reference_auc - float(max_path_auc_regret_pp) - 1.0e-12
    )
    path_ceiling = float(max_path_ratio) * reference_path
    if reference_path <= 1.0e-12:
        path_safe = joint_path <= 1.0e-12
    else:
        path_safe = joint_path <= path_ceiling + 1.0e-12
    fused_pool = auc_safe & path_safe
    fused_indices = torch.nonzero(fused_pool, as_tuple=False).reshape(-1)
    if fused_indices.numel() == 0:
        raise RuntimeError("Path-AUC/path constraints removed every exact action")

    masked_logits = logits.masked_fill(~valid_mask, -torch.inf)
    row_log_prob = torch.log_softmax(masked_logits, dim=-1)
    rl_compatibility = torch.full(
        (action_count,), -torch.inf, dtype=torch.float64
    )
    for action_idx in fused_indices.tolist():
        assigned = assignments[action_idx] >= 0
        rows = torch.arange(robot_count)[assigned]
        columns = assignments[action_idx, assigned]
        rl_compatibility[action_idx] = row_log_prob[rows, columns].mean()

    fused_score = path_auc + float(rl_preference_weight) * rl_compatibility
    selected_index = _best_index(fused_indices, fused_score)
    selected_assignment = assignments[selected_index].clone()
    disagreement = not torch.equal(
        selected_assignment, assignments[path_auc_reference_index]
    )
    selected_eligible = bool(disagreement or not require_rl_disagreement)
    return {
        "assignment": selected_assignment,
        "eligible": selected_eligible,
        "disagreement": disagreement,
        "selected_action_index": selected_index,
        "path_auc_reference_action_index": path_auc_reference_index,
        "maximum_cardinality": maximum_cardinality,
        "candidate_count": int(fused_indices.numel()),
        "best_final_coverage": best_coverage,
        "selected_final_coverage": float(final_coverage[selected_index].item()),
        "final_coverage_regret": (
            best_coverage - float(final_coverage[selected_index].item())
        ),
        "reference_path_auc_pp": reference_auc,
        "selected_path_auc_pp": float(path_auc[selected_index].item()),
        "path_auc_regret_pp": reference_auc - float(path_auc[selected_index].item()),
        "reference_path_m": reference_path,
        "selected_path_m": float(joint_path[selected_index].item()),
        "path_ratio": (
            1.0
            if reference_path <= 1.0e-12
            else float(joint_path[selected_index].item()) / reference_path
        ),
        "rl_compatibility": float(rl_compatibility[selected_index].item()),
    }


class DualTeacherCriterion(nn.Module):
    """Add RL KL to an already-configured rollout-teacher criterion."""

    def __init__(
        self,
        base: nn.Module,
        target_provider: Callable[[], Optional[Dict[str, torch.Tensor]]],
        *,
        rl_weight: float,
        rl_temperature: float,
        rl_joint_weight: float = 0.0,
        rl_joint_ce_weight: float = 0.0,
        anchor_kl_weight: float = 0.0,
        anchor_temperature: float = 1.0,
        base_teacher_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(rl_weight)) or float(rl_weight) < 0.0:
            raise ValueError("dual_teacher.rl_weight must be finite and nonnegative")
        if not math.isfinite(float(rl_temperature)) or float(rl_temperature) <= 0.0:
            raise ValueError("dual_teacher.rl_temperature must be finite and positive")
        if not math.isfinite(float(rl_joint_weight)) or float(rl_joint_weight) < 0.0:
            raise ValueError("dual_teacher.rl_joint_weight must be finite and nonnegative")
        if not math.isfinite(float(rl_joint_ce_weight)) or float(rl_joint_ce_weight) < 0.0:
            raise ValueError("dual_teacher.rl_joint_ce_weight must be finite and nonnegative")
        if not math.isfinite(float(anchor_kl_weight)) or float(anchor_kl_weight) < 0.0:
            raise ValueError("dual_teacher.anchor_kl_weight must be finite and nonnegative")
        if not math.isfinite(float(anchor_temperature)) or float(anchor_temperature) <= 0.0:
            raise ValueError("dual_teacher.anchor_temperature must be finite and positive")
        if not math.isfinite(float(base_teacher_weight)) or float(base_teacher_weight) < 0.0:
            raise ValueError("dual_teacher.base_teacher_weight must be finite and nonnegative")
        self.base = base
        self.target_provider = target_provider
        self.rl_weight = float(rl_weight)
        self.rl_temperature = float(rl_temperature)
        self.rl_joint_weight = float(rl_joint_weight)
        self.rl_joint_ce_weight = float(rl_joint_ce_weight)
        self.anchor_kl_weight = float(anchor_kl_weight)
        self.anchor_temperature = float(anchor_temperature)
        self.base_teacher_weight = float(base_teacher_weight)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            base = super().__getattr__("base")
            return getattr(base, name)

    def forward(self, predictions: Dict[str, torch.Tensor], *args: Any, **kwargs: Any):
        losses = dict(self.base(predictions, *args, **kwargs))
        target = self.target_provider()
        if target is None:
            raise RuntimeError("RL teacher target was not prepared for this batch")
        scores = predictions["scores"]
        rl_logits = target["logits"].to(device=scores.device, dtype=scores.dtype)
        rl_mask = target["mask"].to(device=scores.device, dtype=torch.bool)
        if scores.size(0) != rl_logits.size(0) or scores.size(1) < rl_logits.size(1):
            raise ValueError(
                "student decision scores cannot align to RL teacher: "
                f"{tuple(scores.shape)} vs {tuple(rl_logits.shape)}"
            )

        # rollout_weight=0 keeps the existing rollout KL exclusively in the
        # untouched base criterion.  This call contributes only the RL term.
        dual = dual_teacher_kl(
            student_logits=scores,
            rollout_teacher_scores=rl_logits,
            rollout_valid_mask=rl_mask,
            rl_teacher_logits=rl_logits,
            rl_valid_mask=rl_mask,
            rollout_weight=0.0,
            rl_weight=self.rl_weight,
            rollout_temperature=self.rl_temperature,
            rl_temperature=self.rl_temperature,
        )
        base_total = losses["total"]
        losses["single_teacher_total"] = base_total
        losses["weighted_single_teacher_total"] = (
            self.base_teacher_weight * base_total
        )
        losses["rl_teacher_kl"] = dual["rl_teacher_kl"]
        losses["weighted_rl_teacher_kl"] = dual["weighted_rl_teacher_kl"]
        joint_assignment = target.get("joint_assignment")
        if self.rl_joint_weight > 0.0 or self.rl_joint_ce_weight > 0.0:
            if joint_assignment is None:
                raise RuntimeError("RL joint target was not prepared for this batch")
            joint_loss = _structured_hamming_margin_loss(
                scores[:, : rl_logits.shape[1]],
                joint_assignment,
                rl_mask,
            )
            joint_gate = target["joint_eligible"].to(
                device=scores.device, dtype=scores.dtype
            )
            joint_scores = scores[:, : rl_logits.shape[1]].masked_fill(
                ~rl_mask, -1.0e9
            )
            assigned_rows = joint_assignment >= 0
            if bool(assigned_rows.any()):
                joint_ce = F.cross_entropy(
                    joint_scores[assigned_rows],
                    joint_assignment[assigned_rows],
                )
            else:
                joint_ce = scores.sum() * 0.0
        else:
            joint_loss = scores.sum() * 0.0
            joint_ce = scores.sum() * 0.0
            joint_gate = scores.new_tensor(0.0)
        weighted_joint = self.rl_joint_weight * joint_gate * joint_loss
        weighted_joint_ce = self.rl_joint_ce_weight * joint_gate * joint_ce

        if self.anchor_kl_weight > 0.0:
            anchor_scores = predictions.get("anchor_scores")
            if anchor_scores is None:
                raise RuntimeError(
                    "anchor KL requires --init-from and an installed frozen anchor"
                )
            anchor_scores = anchor_scores.to(device=scores.device, dtype=scores.dtype)
            anchor_mask = target.get("anchor_mask", rl_mask).to(
                device=scores.device, dtype=torch.bool
            )
            if anchor_mask.shape != rl_logits.shape:
                raise ValueError("anchor trust-region mask must align to [N,M]")
            anchor = dual_teacher_kl(
                student_logits=scores,
                rollout_teacher_scores=anchor_scores[:, : rl_logits.shape[1]],
                rollout_valid_mask=anchor_mask,
                rl_teacher_logits=anchor_scores[:, : rl_logits.shape[1]],
                rl_valid_mask=anchor_mask,
                rollout_weight=self.anchor_kl_weight,
                rl_weight=0.0,
                rollout_temperature=self.anchor_temperature,
                rl_temperature=self.anchor_temperature,
            )
            # KL is non-negative analytically; clamp sub-ULP negative values
            # from float32 reduction so the trust-region contribution can
            # never reward moving away from the anchor.
            anchor_kl = anchor["rollout_teacher_kl"].clamp_min(0.0)
            weighted_anchor_kl = self.anchor_kl_weight * anchor_kl
        else:
            anchor_kl = scores.sum() * 0.0
            weighted_anchor_kl = scores.sum() * 0.0

        losses["rl_joint_structured"] = joint_loss
        losses["rl_joint_eligible"] = joint_gate
        losses["weighted_rl_joint_structured"] = weighted_joint
        losses["rl_joint_ce"] = joint_ce
        losses["weighted_rl_joint_ce"] = weighted_joint_ce
        losses["anchor_teacher_kl"] = anchor_kl
        losses["weighted_anchor_teacher_kl"] = weighted_anchor_kl
        losses["total"] = (
            losses["weighted_single_teacher_total"]
            + dual["weighted_rl_teacher_kl"]
            + weighted_joint
            + weighted_joint_ce
            + weighted_anchor_kl
        )
        return losses


class DualTeacherTrainer(TeacherTrainer):
    """TeacherTrainer variant enabled only by a ``dual_teacher`` config block."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Exact Path-AUC sources retain owner-private columns in their complete
        # action table.  The base trainer preflights canonical_best_assignment
        # before this subclass can project it to [N,M], so defer only that
        # preflight and rerun it below on the exact active-only target view.
        base_args = list(args)
        requested_score_preflight = bool(
            kwargs.get("require_decision_score_supervision", False)
        )
        if len(base_args) > 11:
            requested_score_preflight = bool(base_args[11])
            base_args[11] = False
        else:
            kwargs = dict(kwargs)
            kwargs["require_decision_score_supervision"] = False
        config_path = (
            kwargs.get("config_path")
            if kwargs.get("config_path") is not None
            else (base_args[1] if len(base_args) > 1 else None)
        )
        super().__init__(*base_args, **kwargs)
        config = self.config.get("dual_teacher") or {}
        if not isinstance(config, Mapping) or config.get("enabled") is not True:
            raise ValueError("dual_teacher.enabled must be true for this trainer")
        self.rl_teacher_weight = float(config.get("rl_weight", 0.0))
        self.rl_teacher_temperature = float(config.get("rl_temperature", 1.0))
        self.rl_joint_weight = float(config.get("rl_joint_weight", 0.0))
        self.rl_joint_ce_weight = float(config.get("rl_joint_ce_weight", 0.0))
        self.rl_joint_max_rollout_regret = float(
            config.get("rl_joint_max_rollout_regret", 0.02)
        )
        raw_max_path_ratio = config.get("rl_joint_max_path_ratio")
        self.rl_joint_max_path_ratio = (
            None
            if raw_max_path_ratio is None
            else float(raw_max_path_ratio)
        )
        self.rl_joint_require_disagreement = bool(
            config.get("rl_joint_require_disagreement", True)
        )
        self.rl_joint_target_mode = str(
            config.get("rl_joint_target_mode", "conditional_branch_approx")
        ).strip().lower()
        if self.rl_joint_target_mode not in {
            "conditional_branch_approx",
            "exact_constrained_path_auc",
        }:
            raise ValueError(
                "dual_teacher.rl_joint_target_mode must be "
                "conditional_branch_approx or exact_constrained_path_auc"
            )
        self.exact_max_final_coverage_regret = float(
            config.get("exact_max_final_coverage_regret", 0.005)
        )
        self.exact_max_path_auc_regret_pp = float(
            config.get("exact_max_path_auc_regret_pp", 0.5)
        )
        self.exact_rl_preference_weight = float(
            config.get("exact_rl_preference_weight", 0.25)
        )
        self.exact_require_candidate_injection = bool(
            config.get("exact_require_candidate_injection", True)
        )
        self.anchor_kl_weight = float(config.get("anchor_kl_weight", 0.0))
        self.anchor_temperature = float(config.get("anchor_temperature", 1.0))
        self.base_teacher_weight = float(config.get("base_teacher_weight", 1.0))
        self.required_rl_checkpoint_sha256 = config.get(
            "required_checkpoint_sha256"
        )
        self.required_ownership_bias_per_meter = config.get(
            "required_ownership_bias_per_meter"
        )
        if requested_score_preflight:
            self.score_supervision_weights = require_score_supervision(
                self.config,
                config_path=config_path,
            )
            supervision_samples: Any = self.train_dataset
            if self.rl_joint_target_mode == "exact_constrained_path_auc":
                projected_samples = []
                for sample_index in range(len(self.train_dataset)):
                    sample = self.train_dataset[sample_index]
                    logits, mask = validate_rl_teacher_sample(
                        sample,
                        required_checkpoint_sha256=(
                            self.required_rl_checkpoint_sha256
                        ),
                        required_ownership_bias_per_meter=(
                            None
                            if self.required_ownership_bias_per_meter is None
                            else float(self.required_ownership_bias_per_meter)
                        ),
                        allow_action_mask_subset=True,
                    )
                    joint_target = self._build_exact_joint_target(
                        sample,
                        logits=logits,
                        mask=mask,
                    )
                    projected = dict(sample)
                    projected["canonical_best_assignment"] = joint_target[
                        "assignment"
                    ]
                    projected_samples.append(projected)
                supervision_samples = projected_samples
            self.score_supervision_stats = require_effective_score_supervision(
                supervision_samples,
                self.config,
                self.score_supervision_weights,
                config_path=config_path,
            )
            self.dataset_info["score_supervision"] = self.score_supervision_stats
        raw_conservative_prefixes = config.get(
            "conservative_trainable_prefixes", ()
        )
        if isinstance(raw_conservative_prefixes, (str, bytes)):
            raise TypeError(
                "dual_teacher.conservative_trainable_prefixes must be a sequence"
            )
        self.conservative_trainable_prefixes = tuple(
            str(prefix) for prefix in raw_conservative_prefixes
        )
        self.conservative_trainable_parameter_names: Tuple[str, ...] = ()
        if self.conservative_trainable_prefixes:
            if self.train_only_head_prefixes:
                raise ValueError(
                    "dual_teacher.conservative_trainable_prefixes cannot be combined "
                    "with offline_training.train_only_head_prefixes"
                )
            (
                optimizer_parameters,
                conservative_modules,
                selected_parameter_names,
            ) = _configure_conservative_trainable_modules(
                self.model,
                self.conservative_trainable_prefixes,
            )
            optimizer_lr = float(
                (self.config.get("offline_training") or {}).get("lr", 1.0e-4)
            )
            self.optimizer = torch.optim.Adam(
                optimizer_parameters,
                lr=optimizer_lr,
                weight_decay=float(
                    (self.config.get("offline_training") or {}).get(
                        "optimizer_weight_decay", 0.0
                    )
                ),
            )
            # Reuse TeacherTrainer's frozen-module mode enforcement on every
            # training epoch.  It accepts complete module names independently
            # of the auxiliary-only parameter selector used during base init.
            self.train_only_head_prefixes = conservative_modules
            self.train_only_frozen_modules_eval = True
            self.train_only_training_modules = conservative_modules
            self.conservative_trainable_parameter_names = (
                selected_parameter_names
            )
            self._base_requires_grad = {
                name: bool(parameter.requires_grad)
                for name, parameter in self.model.named_parameters()
            }
        self._current_rl_teacher_target: Optional[Dict[str, torch.Tensor]] = None
        self._anchor_model: Optional[nn.Module] = None
        self._anchor_hook_handle: Any = None
        self.criterion = DualTeacherCriterion(
            self.criterion,
            lambda: self._current_rl_teacher_target,
            rl_weight=self.rl_teacher_weight,
            rl_temperature=self.rl_teacher_temperature,
            rl_joint_weight=self.rl_joint_weight,
            rl_joint_ce_weight=self.rl_joint_ce_weight,
            anchor_kl_weight=self.anchor_kl_weight,
            anchor_temperature=self.anchor_temperature,
            base_teacher_weight=self.base_teacher_weight,
        ).to(self.device)
        self.dataset_info["dual_teacher"] = {
            "enabled": True,
            "rl_weight": self.rl_teacher_weight,
            "rl_temperature": self.rl_teacher_temperature,
            "rl_joint_weight": self.rl_joint_weight,
            "rl_joint_ce_weight": self.rl_joint_ce_weight,
            "rl_joint_max_rollout_regret": self.rl_joint_max_rollout_regret,
            "rl_joint_max_path_ratio": self.rl_joint_max_path_ratio,
            "rl_joint_require_disagreement": self.rl_joint_require_disagreement,
            "rl_joint_target_mode": self.rl_joint_target_mode,
            "exact_max_final_coverage_regret": (
                self.exact_max_final_coverage_regret
            ),
            "exact_max_path_auc_regret_pp": self.exact_max_path_auc_regret_pp,
            "exact_rl_preference_weight": self.exact_rl_preference_weight,
            "exact_require_candidate_injection": (
                self.exact_require_candidate_injection
            ),
            "anchor_kl_weight": self.anchor_kl_weight,
            "anchor_temperature": self.anchor_temperature,
            "base_teacher_weight": self.base_teacher_weight,
            "required_checkpoint_sha256": self.required_rl_checkpoint_sha256,
            "required_ownership_bias_per_meter": (
                self.required_ownership_bias_per_meter
            ),
            "conservative_trainable_prefixes": list(
                self.conservative_trainable_prefixes
            ),
            "conservative_frozen_modules_eval": bool(
                self.conservative_trainable_prefixes
            ),
            "conservative_trainable_parameter_names": list(
                self.conservative_trainable_parameter_names
            ),
        }

    def _build_exact_joint_target(
        self,
        sample: Mapping[str, Any],
        *,
        logits: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, Any]:
        if self.rl_joint_max_path_ratio is None:
            raise ValueError(
                "exact constrained dual supervision requires "
                "dual_teacher.rl_joint_max_path_ratio"
            )
        return build_exact_constrained_dual_target(
            sample,
            rl_logits=logits,
            rl_valid_mask=mask,
            max_final_coverage_regret=self.exact_max_final_coverage_regret,
            max_path_auc_regret_pp=self.exact_max_path_auc_regret_pp,
            max_path_ratio=self.rl_joint_max_path_ratio,
            rl_preference_weight=self.exact_rl_preference_weight,
            require_rl_disagreement=self.rl_joint_require_disagreement,
            require_candidate_injection=self.exact_require_candidate_injection,
        )

    def initialize_from(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        info = super().initialize_from(*args, **kwargs)
        if self.anchor_kl_weight <= 0.0:
            return info
        if self._anchor_hook_handle is not None:
            raise RuntimeError("frozen anchor hook is already installed")
        self._anchor_model = copy.deepcopy(self.model).to(self.device)
        self._anchor_model.eval()
        for parameter in self._anchor_model.parameters():
            parameter.requires_grad_(False)

        def add_anchor_scores(
            _module: nn.Module,
            forward_args: Tuple[Any, ...],
            forward_kwargs: Dict[str, Any],
            output: Dict[str, torch.Tensor],
        ) -> Dict[str, torch.Tensor]:
            if self._anchor_model is None:
                raise RuntimeError("frozen anchor model is unavailable")
            anchor_kwargs = dict(forward_kwargs)
            anchor_kwargs["emit_aux"] = False
            with torch.no_grad():
                anchor_output = self._anchor_model(
                    *forward_args, **anchor_kwargs
                )
            output["anchor_scores"] = anchor_output["scores"].detach()
            return output

        self._anchor_hook_handle = self.model.register_forward_hook(
            add_anchor_scores,
            with_kwargs=True,
        )
        info = dict(info)
        info["anchor_trust_region"] = {
            "enabled": True,
            "anchor_kl_weight": self.anchor_kl_weight,
            "anchor_temperature": self.anchor_temperature,
            "source": "exact_init_from_weights",
        }
        self.initialization_info = dict(info)
        return info

    def _to_device_targets(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        result = super()._to_device_targets(sample)
        logits, mask = validate_rl_teacher_sample(
            sample,
            required_checkpoint_sha256=self.required_rl_checkpoint_sha256,
            required_ownership_bias_per_meter=(
                None
                if self.required_ownership_bias_per_meter is None
                else float(self.required_ownership_bias_per_meter)
            ),
            allow_action_mask_subset=(
                self.rl_joint_target_mode == "exact_constrained_path_auc"
            ),
        )
        joint_target = None
        needs_joint_target = bool(
            self.rl_joint_weight > 0.0
            or self.rl_joint_ce_weight > 0.0
            or self.rl_joint_target_mode == "exact_constrained_path_auc"
        )
        if needs_joint_target:
            if self.rl_joint_target_mode == "exact_constrained_path_auc":
                joint_target = self._build_exact_joint_target(
                    sample,
                    logits=logits,
                    mask=mask,
                )
                # The unchanged exact teacher criterion now sees the projected
                # active-only assignment. Its public mplus score matrix remains
                # untouched; recipes should disable score KL when they want the
                # projected hard assignment to be the sole decision target.
                result["teacher_assignment"] = joint_target["assignment"].to(
                    self.device, dtype=torch.long
                )
            else:
                joint_target = build_safe_rl_joint_target(
                    sample,
                    rl_valid_mask=mask,
                    max_rollout_regret=self.rl_joint_max_rollout_regret,
                    max_path_ratio=self.rl_joint_max_path_ratio,
                    require_disagreement=self.rl_joint_require_disagreement,
                )
        self._current_rl_teacher_target = {
            "logits": logits.to(self.device, dtype=torch.float32),
            "mask": mask.to(self.device, dtype=torch.bool),
            "anchor_mask": torch.as_tensor(
                sample["rl_teacher_valid_mask"], dtype=torch.bool
            ).to(self.device),
        }
        if joint_target is not None:
            self._current_rl_teacher_target.update(
                {
                    "joint_assignment": joint_target["assignment"].to(
                        self.device, dtype=torch.long
                    ),
                    "joint_eligible": torch.tensor(
                        float(joint_target["eligible"]),
                        device=self.device,
                        dtype=torch.float32,
                    ),
                    "joint_rollout_regret": torch.tensor(
                        float(
                            joint_target.get(
                                "rollout_regret",
                                joint_target.get(
                                    "final_coverage_regret", 0.0
                                ),
                            )
                        ),
                        device=self.device,
                        dtype=torch.float32,
                    ),
                    "joint_path_ratio": torch.tensor(
                        float(
                            joint_target["path_ratio"]
                            if joint_target["path_ratio"] is not None
                            else 1.0
                        ),
                        device=self.device,
                        dtype=torch.float32,
                    ),
                }
            )
            if self.rl_joint_target_mode == "exact_constrained_path_auc":
                self._current_rl_teacher_target.update(
                    {
                        "joint_final_coverage_regret": torch.tensor(
                            float(joint_target["final_coverage_regret"]),
                            device=self.device,
                            dtype=torch.float32,
                        ),
                        "joint_path_auc_regret_pp": torch.tensor(
                            float(joint_target["path_auc_regret_pp"]),
                            device=self.device,
                            dtype=torch.float32,
                        ),
                    }
                )
        return result
