"""v2.2 Phase 1 losses: weak rule-score KL + auxiliary one-step supervision.

Design doc: designv2.2.md

L_total = λ_rule_score · L_rule_score + λ_aux · L_aux

L_rule_score = KL(softmax(score/τ_student), softmax(rule_score/τ_rule))

L_aux = λ_event · BCE(has_exploration_event)
      + λ_opp · WeightedSmoothL1(delta_frontier_opportunity)
      + λ_valid · BCE(target_frontier_valid_t1)
      + λ_energy · SmoothL1(energy_used_wh)
      + λ_compute · SmoothL1(compute_delay_ms)
      + λ_comm · SmoothL1(comm_risk)
"""

from __future__ import annotations

import logging
import math
from itertools import product
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_scorer.model.outcome_decomposed_score import (
    OUTCOME_NAMES as LEGACY_OUTCOME_NAMES,
)
from graph_scorer.model.consequence_score_fusion import CONSEQUENCE_NAMES

from graph_scorer.assignment import solve_assignment

from .teacher_losses import _masked_temperature_kl, _row_ce_with_mask

logger = logging.getLogger(__name__)


def _finite_zero(reference: torch.Tensor) -> torch.Tensor:
    """Return a differentiable zero even when ``reference`` contains +/-inf."""

    finite_values = reference[torch.isfinite(reference)]
    if finite_values.numel() > 0:
        return finite_values.reshape(-1)[0] * 0.0
    return reference.reshape(-1)[:0].sum()


def _decision_scores_with_private(
    active_scores: torch.Tensor,
    private_scores: Optional[torch.Tensor],
) -> torch.Tensor:
    if private_scores is None:
        return active_scores
    private = private_scores
    if private.dim() == 2 and private.shape[1] == 1:
        private = private[:, 0]
    if private.shape != (active_scores.shape[0],):
        raise ValueError("private_scores must have shape [N]")
    num_robots = int(active_scores.shape[0])
    owner = torch.eye(num_robots, dtype=torch.bool, device=active_scores.device)
    private_block = torch.where(
        owner,
        private[:, None].expand(-1, num_robots),
        torch.full(
            (num_robots, num_robots),
            float("-inf"),
            dtype=active_scores.dtype,
            device=active_scores.device,
        ),
    )
    return torch.cat((active_scores, private_block), dim=1)


def _sparse_pairwise_rank_loss(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    rank_pair_indices: torch.Tensor,
    rank_noise_halfwidth: torch.Tensor,
    rank_pair_mask: torch.Tensor,
    *,
    margin: float = 0.0,
) -> torch.Tensor:
    """Pair-specific noise-gated RankNet loss from the frozen schema."""

    indices = rank_pair_indices.to(device=student_scores.device, dtype=torch.long)
    halfwidth = rank_noise_halfwidth.to(
        device=student_scores.device, dtype=teacher_scores.dtype
    )
    pair_mask = rank_pair_mask.to(device=student_scores.device, dtype=torch.bool)
    if indices.dim() != 2 or indices.shape[1:] != (3,):
        raise ValueError("rank_pair_indices must have shape [P,3]")
    if halfwidth.shape != (indices.shape[0],) or pair_mask.shape != (
        indices.shape[0],
    ):
        raise ValueError("rank noise/mask must have shape [P]")
    if indices.shape[0] == 0:
        return _finite_zero(student_scores)
    rows, left, right = indices.unbind(dim=1)
    if bool((rows < 0).any()) or bool((rows >= student_scores.shape[0]).any()):
        raise ValueError("rank pair row index is out of range")
    if bool((left < 0).any()) or bool((right < 0).any()) or bool(
        (left >= student_scores.shape[1]).any()
    ) or bool((right >= student_scores.shape[1]).any()):
        raise ValueError("rank pair column index is out of range")
    teacher_diff = teacher_scores[rows, left] - teacher_scores[rows, right]
    resolvable = pair_mask & torch.isfinite(teacher_diff) & (
        teacher_diff.abs() > halfwidth
    )
    if not bool(resolvable.any()):
        return _finite_zero(student_scores)
    student_diff = student_scores[rows, left] - student_scores[rows, right]
    sign = teacher_diff.sign().detach()
    return F.softplus(float(margin) - sign[resolvable] * student_diff[resolvable]).mean()


def _structured_hamming_margin_loss(
    student_scores: torch.Tensor,
    teacher_assignment: torch.Tensor,
    score_valid_mask: torch.Tensor,
    *,
    row_weights: Optional[torch.Tensor] = None,
    weight_score_terms: bool = False,
) -> torch.Tensor:
    """Exact loss-augmented Hungarian inference for a partial matching.

    ``teacher_assignment[i] == -1`` is a real unmatched-row target, not a
    missing label.  This occurs naturally for a public ``[N, M]`` decision
    matrix when fewer mutually compatible frontiers than robots are
    available.  The target must still be a legal maximum-cardinality
    matching; malformed or merely incomplete targets fail closed.
    """

    if student_scores.dim() != 2:
        raise ValueError("structured loss expects [N,K] student scores")
    num_robots, num_columns = map(int, student_scores.shape)
    target = teacher_assignment.to(
        device=student_scores.device, dtype=torch.long
    ).reshape(-1)
    mask = score_valid_mask.to(device=student_scores.device, dtype=torch.bool)
    if target.shape != (num_robots,) or mask.shape != student_scores.shape:
        raise ValueError("structured target/mask shape mismatch")
    rows = torch.arange(num_robots, device=student_scores.device)
    if bool((target < -1).any()) or bool((target >= num_columns).any()):
        raise ValueError(
            "structured teacher_assignment entries must be -1 or an in-range column"
        )
    target_assigned = target >= 0
    if bool(target_assigned.any()):
        assigned_rows = rows[target_assigned]
        assigned_columns = target[target_assigned]
        if not bool(mask[assigned_rows, assigned_columns].all()):
            raise ValueError(
                "structured teacher_assignment selects an invalid decision cell"
            )
        if int(torch.unique(assigned_columns).numel()) != int(
            assigned_columns.numel()
        ):
            raise ValueError(
                "structured teacher_assignment must be a one-to-one matching"
            )
    weight_objective_scores = bool(
        weight_score_terms and row_weights is not None
    )
    weights = (
        torch.ones(num_robots, dtype=student_scores.dtype, device=student_scores.device)
        if row_weights is None
        else row_weights.to(device=student_scores.device, dtype=student_scores.dtype).reshape(-1)
    )
    if (
        weights.shape != (num_robots,)
        or not bool(torch.isfinite(weights).all())
        or bool((weights < 0).any())
    ):
        raise ValueError("structured row weights must be finite, non-negative [N]")
    # For a partial target, Hamming loss cannot be represented only by adding
    # +w to non-target edges: an unmatched decoded row has no selected edge on
    # which to place its penalty.  Drop the target-dependent constant and use
    # the equivalent edge adjustments below.  Actual Hamming is restored
    # exactly after decoding.
    hamming_adjustment = torch.zeros_like(student_scores)
    unmatched_target = ~target_assigned
    if bool(unmatched_target.any()):
        hamming_adjustment[unmatched_target] = weights[unmatched_target, None]
    if bool(target_assigned.any()):
        hamming_adjustment[assigned_rows, assigned_columns] = -weights[
            target_assigned
        ]
    # Historically ``row_weights`` affected only the Hamming augmentation,
    # while the selected-vs-target score difference stayed unweighted.  A
    # zero-weight row could therefore still emit a full structured gradient.
    # Keep the legacy default exactly as before.  The unified supervision gate
    # opts into coherent weighting of both halves of the structured objective.
    # Invalid private cross-cells can contain -inf, so clear them before
    # multiplication to avoid 0 * -inf -> NaN.
    if weight_objective_scores:
        objective_scores = (
            student_scores.masked_fill(~mask, 0.0) * weights[:, None]
        )
    else:
        objective_scores = student_scores
    augmented = objective_scores + hamming_adjustment
    decoded = solve_assignment(
        augmented.detach().cpu(), valid_mask=mask.detach().cpu(), maximize=True
    )["assignments"]
    target_cardinality = int(target_assigned.sum().item())
    if len(decoded) != target_cardinality:
        raise ValueError(
            "structured teacher_assignment must be a maximum-cardinality legal matching"
        )
    selected = torch.full(
        (num_robots,), -1, dtype=torch.long, device=student_scores.device
    )
    for row_index, column_index in decoded.items():
        selected[int(row_index)] = int(column_index)
    delta = (weights * (selected != target).to(weights.dtype)).sum()
    selected_assigned = selected >= 0
    selected_score = _finite_zero(student_scores)
    if bool(selected_assigned.any()):
        selected_score = selected_score + objective_scores[
            rows[selected_assigned], selected[selected_assigned]
        ].sum()
    target_score = _finite_zero(student_scores)
    if bool(target_assigned.any()):
        target_score = target_score + objective_scores[
            assigned_rows, assigned_columns
        ].sum()
    return delta + selected_score - target_score


def _active_private_contrast_loss(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    score_valid_mask: torch.Tensor,
    *,
    active_column_count: int,
    noise_epsilon: float = 0.0,
) -> torch.Tensor:
    """Calibrate the best active decision against each owner-private action."""

    num_robots, total_columns = map(int, student_scores.shape)
    active_column_count = int(active_column_count)
    if total_columns != active_column_count + num_robots:
        raise ValueError("active/private contrast expects K=M+N columns")
    mask = score_valid_mask.to(device=student_scores.device, dtype=torch.bool)
    teacher = teacher_scores.to(
        device=student_scores.device, dtype=student_scores.dtype
    )
    losses = []
    for robot_idx in range(num_robots):
        active_mask = mask[robot_idx, :active_column_count]
        private_col = active_column_count + robot_idx
        if not bool(active_mask.any()) or not bool(mask[robot_idx, private_col]):
            continue
        active_values = teacher[robot_idx, :active_column_count].masked_fill(
            ~active_mask, float("-inf")
        )
        best_active = int(torch.argmax(active_values).item())
        teacher_diff = teacher[robot_idx, best_active] - teacher[robot_idx, private_col]
        if not bool(torch.isfinite(teacher_diff)) or abs(float(teacher_diff.item())) <= float(noise_epsilon):
            continue
        student_diff = (
            student_scores[robot_idx, best_active]
            - student_scores[robot_idx, private_col]
        )
        losses.append(F.softplus(-teacher_diff.sign().detach() * student_diff))
    if not losses:
        return _finite_zero(student_scores)
    return torch.stack(losses).mean()


def _row_pairwise_rank_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor],
    min_diff: float = 1.0e-4,
    margin: float = 0.0,
) -> torch.Tensor:
    """RankNet-style logistic loss over candidate pairs within each robot row.

    For every row, every valid ordered pair (i, j) with target_i - target_j >
    min_diff contributes softplus(margin - (pred_i - pred_j)). Rows with < 2
    valid candidates or all-equal targets contribute nothing. The default
    margin=0.0 is bit-exact with the historical softplus(-(pred_i - pred_j))
    formula (the margin is only added when non-zero).
    """
    num_frontiers = pred.size(-1)
    pred2 = pred.reshape(-1, num_frontiers)
    target2 = target.reshape(-1, num_frontiers)
    mask2 = (
        valid_mask.reshape(-1, num_frontiers).to(dtype=torch.bool)
        if valid_mask is not None
        else torch.ones_like(pred2, dtype=torch.bool)
    )
    row_losses = []
    for row in range(pred2.size(0)):
        vm = mask2[row]
        if int(vm.sum()) < 2:
            continue
        p = pred2[row][vm]
        t = target2[row][vm]
        target_diff = t.unsqueeze(1) - t.unsqueeze(0)  # (i, j) -> t_i - t_j
        pair_mask = target_diff > min_diff
        if not bool(pair_mask.any()):
            continue
        pred_diff = p.unsqueeze(1) - p.unsqueeze(0)
        arg = -pred_diff[pair_mask]
        if margin != 0.0:
            arg = arg + margin
        row_losses.append(F.softplus(arg).mean())
    if not row_losses:
        return _finite_zero(pred)
    return torch.stack(row_losses).mean()


def _row_rank_pair_counts(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor],
    min_diff: float = 1.0e-4,
) -> tuple:
    """(correctly ordered, total) candidate pairs within rows, for metrics."""
    num_frontiers = pred.size(-1)
    pred2 = pred.reshape(-1, num_frontiers)
    target2 = target.reshape(-1, num_frontiers)
    mask2 = (
        valid_mask.reshape(-1, num_frontiers).to(dtype=torch.bool)
        if valid_mask is not None
        else torch.ones_like(pred2, dtype=torch.bool)
    )
    correct = 0
    total = 0
    for row in range(pred2.size(0)):
        vm = mask2[row]
        if int(vm.sum()) < 2:
            continue
        p = pred2[row][vm]
        t = target2[row][vm]
        pair_mask = (t.unsqueeze(1) - t.unsqueeze(0)) > min_diff
        if not bool(pair_mask.any()):
            continue
        pred_diff = p.unsqueeze(1) - p.unsqueeze(0)
        correct += int((pred_diff[pair_mask] > 0).sum())
        total += int(pair_mask.sum())
    return correct, total


def _gap_weighted_row_ce(
    student_logits: torch.Tensor,
    teacher_assignment: torch.Tensor,
    valid_mask: torch.Tensor,
    teacher_scores: torch.Tensor,
    *,
    gap_scale: float,
    min_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row CE weighted by the teacher row's top-1/top-2 score gap.

    Rows whose best two candidates are nearly tied should not contribute the
    same hard-label gradient as decisive rows.  Weights are ``gap/gap_scale``
    clipped to ``[min_weight, 1]`` and normalized by their sum, preserving the
    CE scale while changing only the relative row contribution.
    """
    if student_logits.dim() != 2:
        raise ValueError(f"gap-weighted CE expects [N, M] logits, got {tuple(student_logits.shape)}")
    num_rows, num_frontiers = student_logits.shape
    if num_frontiers == 0:
        zero = _finite_zero(student_logits)
        return zero, zero.detach()

    mask = valid_mask.to(device=student_logits.device, dtype=torch.bool)
    assignments = teacher_assignment.to(device=student_logits.device, dtype=torch.long).reshape(-1)
    teacher = teacher_scores.to(device=student_logits.device, dtype=student_logits.dtype)
    row_idx = torch.arange(num_rows, device=student_logits.device)
    clamped = assignments.clamp(min=0, max=num_frontiers - 1)
    valid_rows = (assignments >= 0) & (assignments < num_frontiers)
    valid_rows = valid_rows & mask.any(dim=-1) & mask[row_idx, clamped]
    if not bool(valid_rows.any()):
        zero = _finite_zero(student_logits)
        return zero, zero.detach()

    masked_logits = student_logits.masked_fill(~mask, -1e9)
    row_losses = F.cross_entropy(masked_logits[valid_rows], assignments[valid_rows], reduction="none")

    masked_teacher = teacher.masked_fill(~mask, float("-inf"))
    valid_counts = mask.sum(dim=-1)
    top_k = min(2, num_frontiers)
    top_values = torch.topk(masked_teacher, k=top_k, dim=-1).values
    if top_k == 1:
        gaps = torch.full_like(top_values[:, 0], float(gap_scale))
    else:
        gaps = top_values[:, 0] - top_values[:, 1]
        gaps = torch.where(valid_counts >= 2, gaps, torch.full_like(gaps, float(gap_scale)))
    scale = max(float(gap_scale), 1.0e-8)
    floor = min(max(float(min_weight), 0.0), 1.0)
    weights = (gaps / scale).clamp(min=floor, max=1.0)[valid_rows].detach()
    weight_sum = weights.sum()
    if float(weight_sum.item()) <= 0.0:
        zero = _finite_zero(student_logits)
        return zero, weights.mean() if weights.numel() else zero.detach()
    return (row_losses * weights).sum() / weight_sum, weights.mean()


def _score_supervision_gap_row_weights(
    teacher_scores: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    gap_scale: float,
    gap_floor: float = 0.0,
    min_weight: float = 0.0,
) -> torch.Tensor:
    """Build one detached identifiability weight per teacher row.

    The gap is measured after the teacher's configured global normalization,
    so a percentage-point Path-AUC target and a fraction-valued legacy target
    cannot silently use different effective thresholds.  Rows at or below the
    noise floor, and rows with fewer than two legal decisions, receive exactly
    zero weight.  Above the floor the ramp is ``(gap-floor)/scale`` clipped to
    one; ``min_weight`` is applied only to already-resolvable rows.
    """

    if teacher_scores.dim() != 2:
        raise ValueError("score supervision gap gate expects [N,K] teacher scores")
    mask = valid_mask.to(device=teacher_scores.device, dtype=torch.bool)
    if mask.shape != teacher_scores.shape:
        raise ValueError("score supervision gap mask must match teacher scores")
    if bool(mask.any()) and not bool(torch.isfinite(teacher_scores[mask]).all()):
        raise ValueError(
            "score supervision gap teacher scores must be finite on valid cells"
        )
    scale = float(gap_scale)
    floor = float(gap_floor)
    minimum = float(min_weight)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("score supervision gap scale must be finite and positive")
    if not math.isfinite(floor) or floor < 0.0:
        raise ValueError("score supervision gap floor must be finite and non-negative")
    if not math.isfinite(minimum) or not 0.0 <= minimum <= 1.0:
        raise ValueError("score supervision gap min weight must be finite in [0,1]")

    num_rows, num_columns = teacher_scores.shape
    weights = torch.zeros(
        num_rows, dtype=teacher_scores.dtype, device=teacher_scores.device
    )
    if num_columns < 2 or num_rows == 0:
        return weights.detach()
    valid_counts = mask.sum(dim=-1)
    masked_teacher = teacher_scores.masked_fill(~mask, float("-inf"))
    top_values = torch.topk(masked_teacher, k=2, dim=-1).values
    gaps = top_values[:, 0] - top_values[:, 1]
    resolvable = (
        (valid_counts >= 2)
        & torch.isfinite(gaps)
        & (gaps > floor)
    )
    ramp = ((gaps - floor) / scale).clamp(min=0.0, max=1.0)
    if minimum > 0.0:
        ramp = torch.maximum(ramp, torch.full_like(ramp, minimum))
    weights = torch.where(resolvable, ramp, weights)
    return weights.detach()


def _row_weighted_temperature_kl(
    student_logits: torch.Tensor,
    teacher_scores: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
    row_weights: torch.Tensor,
) -> torch.Tensor:
    """Temperature KL with absolute (not renormalized-away) row weights."""

    if student_logits.shape != teacher_scores.shape or mask.shape != student_logits.shape:
        raise ValueError("weighted score KL tensors must have matching [N,K] shapes")
    weights = row_weights.to(
        device=student_logits.device, dtype=student_logits.dtype
    ).reshape(-1)
    if (
        weights.shape != (student_logits.shape[0],)
        or not bool(torch.isfinite(weights).all())
        or bool((weights < 0).any())
    ):
        raise ValueError("weighted score KL row weights must be finite, non-negative [N]")
    valid_rows = mask.any(dim=-1)
    if not bool(valid_rows.any()):
        return _finite_zero(student_logits)
    t = float(max(temperature, 1.0e-6))
    masked_student = student_logits.masked_fill(~mask, -1.0e9)
    masked_teacher = teacher_scores.masked_fill(~mask, -1.0e9)
    student_log_prob = F.log_softmax(masked_student / t, dim=-1)
    teacher_prob = F.softmax(masked_teacher / t, dim=-1)
    per_cell = F.kl_div(student_log_prob, teacher_prob, reduction="none")
    per_row = per_cell.sum(dim=-1) * (t ** 2)
    # Divide by the supervised-row count, not by sum(weights): with batch size
    # one, normalizing by sum(weights) would cancel the confidence ramp.
    return (per_row[valid_rows] * weights[valid_rows]).mean()


def _row_ce_with_absolute_weights(
    student_logits: torch.Tensor,
    teacher_assignment: torch.Tensor,
    mask: torch.Tensor,
    row_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hard row CE whose confidence weights retain their absolute magnitude."""

    if student_logits.dim() != 2:
        raise ValueError("weighted row CE expects [N,K] logits")
    num_rows, num_columns = student_logits.shape
    if num_columns == 0:
        zero = _finite_zero(student_logits)
        return zero, zero.detach()
    assignments = teacher_assignment.to(
        device=student_logits.device, dtype=torch.long
    ).reshape(-1)
    valid = mask.to(device=student_logits.device, dtype=torch.bool)
    weights = row_weights.to(
        device=student_logits.device, dtype=student_logits.dtype
    ).reshape(-1)
    if assignments.shape != (num_rows,) or valid.shape != student_logits.shape:
        raise ValueError("weighted row CE target/mask shape mismatch")
    if (
        weights.shape != (num_rows,)
        or not bool(torch.isfinite(weights).all())
        or bool((weights < 0).any())
    ):
        raise ValueError("weighted row CE weights must be finite, non-negative [N]")
    rows = torch.arange(num_rows, device=student_logits.device)
    clamped = assignments.clamp(min=0, max=num_columns - 1)
    valid_rows = (
        (assignments >= 0)
        & (assignments < num_columns)
        & valid.any(dim=-1)
        & valid[rows, clamped]
    )
    if not bool(valid_rows.any()):
        zero = _finite_zero(student_logits)
        return zero, zero.detach()
    masked_logits = student_logits.masked_fill(~valid, -1.0e9)
    per_row = F.cross_entropy(
        masked_logits[valid_rows], assignments[valid_rows], reduction="none"
    )
    selected_weights = weights[valid_rows]
    return (per_row * selected_weights).mean(), selected_weights.mean()


def _log_sinkhorn_normalize(log_alpha: torch.Tensor, n_iters: int) -> torch.Tensor:
    """Alternating log-domain row/col normalization toward a doubly-stochastic
    coupling. Ends on a column normalization so every column sums to exactly 1
    in probability space (hence any row-subset of a column sums to <= 1)."""
    for _ in range(int(n_iters)):
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)  # rows -> sum 1
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=0, keepdim=True)  # cols -> sum 1
    return log_alpha


def _sinkhorn_log_assign_matrix(
    scores: torch.Tensor,               # [N, M] assignment logits
    valid_mask: Optional[torch.Tensor], # [N, M] bool
    tau: float = 0.1,
    iters: int = 20,
) -> torch.Tensor:
    """Log-domain Sinkhorn coupling of the [N, M] score matrix. Returns log P
    [N, M] for the real robot/frontier block.

    A square augmentation of size ``S = max(N, M)`` plus one dustbin row and
    column absorbs the ``N != M`` slack: every column sums to 1 over ALL rows so
    the real-row portion of any column sums to <= 1 (column competition), and the
    dustbin column keeps every real row finite so fully-masked rows never yield
    NaN and contribute no gradient (their scores are -inf-filled constants).
    """
    if scores.dim() != 2:
        raise ValueError(f"sinkhorn assign expects [N, M] scores, got {tuple(scores.shape)}")
    N, M = scores.shape
    dtype = scores.dtype
    vm = (
        valid_mask.to(device=scores.device, dtype=torch.bool)
        if valid_mask is not None
        else torch.ones_like(scores, dtype=torch.bool)
    )
    # finfo.min (not -inf) keeps logsumexp NaN-free.
    scaled = (scores / max(float(tau), 1e-6)).masked_fill(~vm, torch.finfo(dtype).min)
    S = max(N, M)
    aug = scores.new_zeros((S + 1, S + 1))  # neutral 0 = virtual rows / dustbin col+row
    aug[:N, :M] = scaled
    log_P = _log_sinkhorn_normalize(aug, iters)
    return log_P[:N, :M]


def _sinkhorn_assign_loss(
    scores: torch.Tensor,               # [N, M] assignment logits
    teacher_assignment: torch.Tensor,   # [N] target frontier idx, -1 = unassigned
    valid_mask: Optional[torch.Tensor], # [N, M] bool
    tau: float = 0.1,
    iters: int = 20,
) -> torch.Tensor:
    """Differentiable balanced-assignment NLL via log-domain Sinkhorn.

    Loss = mean over valid robots of ``-log P[i, j*_i]`` where ``j*_i`` is the
    teacher-selected frontier (the same target index the score CE consumes). The
    Sinkhorn column normalization makes two robots contending for one frontier
    suppress each other in the gradient, unlike the per-row softmax CE.
    """
    if scores.dim() != 2:
        raise ValueError(f"_sinkhorn_assign_loss expects [N, M] scores, got {tuple(scores.shape)}")
    N, M = scores.shape
    device = scores.device
    assign = teacher_assignment.to(device=device, dtype=torch.long).reshape(-1)

    # Valid robots: teacher target in range and (if given) its target cell valid.
    valid_robot = (assign >= 0) & (assign < M)
    if valid_mask is not None:
        vm = valid_mask.to(device=device, dtype=torch.bool)
        row_idx = torch.arange(N, device=device)
        clamped = assign.clamp(min=0, max=max(M - 1, 0))
        valid_robot = valid_robot & vm.any(dim=1) & vm[row_idx, clamped]
    if M == 0 or not bool(valid_robot.any()):
        return _finite_zero(scores)

    log_P_real = _sinkhorn_log_assign_matrix(scores, valid_mask, tau=tau, iters=iters)
    row_idx = torch.arange(N, device=device)
    sel = log_P_real[row_idx, assign.clamp(min=0, max=max(M - 1, 0))]  # [N]
    return -(sel[valid_robot]).mean()


def _sinkhorn_teacher_team_utility(
    scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    tau: float,
    iters: int,
) -> torch.Tensor:
    """Differentiable proxy for the audit's Hungarian team utility.

    The formal audit sums held-out teacher scores at the hard Hungarian
    assignment.  Assignment NLL alone ignores the magnitude of near-optimal
    alternatives, so it can improve while hard teacher team utility gets
    worse.  This proxy evaluates the same teacher-score matrix under the
    Sinkhorn coupling.  Real-candidate mass is normalized per robot after
    column competition; the artificial dustbin therefore cannot look better
    merely because a row's teacher utilities are negative.
    """

    if scores.dim() != 2 or teacher_scores.shape != scores.shape:
        raise ValueError(
            "Sinkhorn teacher team utility expects matching [N,M] scores"
        )
    mask = valid_mask.to(device=scores.device, dtype=torch.bool)
    if mask.shape != scores.shape:
        raise ValueError("Sinkhorn teacher team utility mask must match scores")
    if bool(mask.any()) and not bool(
        torch.isfinite(teacher_scores[mask]).all()
    ):
        raise ValueError(
            "Sinkhorn teacher team utility requires finite valid targets"
        )
    if scores.shape[1] == 0 or not bool(mask.any()):
        return _finite_zero(scores)
    log_coupling = _sinkhorn_log_assign_matrix(
        scores,
        mask,
        tau=tau,
        iters=iters,
    )
    coupling = torch.exp(log_coupling).masked_fill(~mask, 0.0)
    real_mass = coupling.sum(dim=1, keepdim=True)
    conditional = torch.where(
        real_mass > 0.0,
        coupling / real_mass.clamp_min(torch.finfo(scores.dtype).tiny),
        torch.zeros_like(coupling),
    )
    teacher = teacher_scores.to(
        device=scores.device, dtype=scores.dtype
    ).detach()
    return (conditional * torch.where(mask, teacher, 0.0)).sum()


def _hard_row_non_harmful_target(
    score_with_head: torch.Tensor,
    score_without_head: torch.Tensor,
    teacher_scores: torch.Tensor,
    teacher_assignment: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    rank_epsilon: float,
) -> torch.Tensor:
    """Label rows whose exact hard decision metrics are not degraded.

    This target is label-only and non-differentiable by design. It mirrors the
    formal audit at row resolution: teacher score of the Hungarian-selected
    candidate, pair ordering accuracy, and teacher-assignment accuracy. The
    reliability gate is suppressed only when at least one of these exact
    train-split metrics becomes strictly worse.
    """

    with torch.no_grad():
        device = score_with_head.device
        dtype = score_with_head.dtype
        full = score_with_head.detach().cpu().to(torch.float32)
        without = score_without_head.detach().cpu().to(torch.float32)
        teacher = teacher_scores.detach().cpu().to(torch.float32)
        assignment = teacher_assignment.detach().cpu().to(torch.long).reshape(-1)
        mask = valid_mask.detach().cpu().to(torch.bool)
        num_rows, num_columns = full.shape
        full_assignment = solve_assignment(
            full, valid_mask=mask, maximize=True
        )["assignments"]
        without_assignment = solve_assignment(
            without, valid_mask=mask, maximize=True
        )["assignments"]
        non_harmful = torch.ones(num_rows, dtype=torch.bool)
        epsilon = float(rank_epsilon)
        for row in range(num_rows):
            columns = torch.nonzero(mask[row], as_tuple=False).reshape(-1)
            full_pair_correct = 0
            without_pair_correct = 0
            pair_total = 0
            for left_offset in range(max(int(columns.numel()) - 1, 0)):
                left = int(columns[left_offset].item())
                for right_offset in range(
                    left_offset + 1, int(columns.numel())
                ):
                    right = int(columns[right_offset].item())
                    teacher_delta = float(
                        (teacher[row, left] - teacher[row, right]).item()
                    )
                    if abs(teacher_delta) <= epsilon:
                        continue
                    pair_total += 1
                    full_pair_correct += int(
                        float((full[row, left] - full[row, right]).item())
                        * teacher_delta
                        > 0.0
                    )
                    without_pair_correct += int(
                        float(
                            (
                                without[row, left]
                                - without[row, right]
                            ).item()
                        )
                        * teacher_delta
                        > 0.0
                    )
            pair_delta = (
                0.0
                if pair_total <= 0
                else float(
                    (full_pair_correct - without_pair_correct) / pair_total
                )
            )

            target_column = int(assignment[row].item())
            target_valid = (
                0 <= target_column < num_columns
                and bool(mask[row, target_column])
            )
            full_column = int(full_assignment.get(row, -1))
            without_column = int(without_assignment.get(row, -1))
            assignment_delta = 0
            if target_valid:
                assignment_delta = int(full_column == target_column) - int(
                    without_column == target_column
                )

            full_teacher_score = (
                float(teacher[row, full_column].item())
                if 0 <= full_column < num_columns
                and bool(mask[row, full_column])
                else 0.0
            )
            without_teacher_score = (
                float(teacher[row, without_column].item())
                if 0 <= without_column < num_columns
                and bool(mask[row, without_column])
                else 0.0
            )
            teacher_score_delta = full_teacher_score - without_teacher_score
            non_harmful[row] = bool(
                teacher_score_delta >= -1.0e-7
                and pair_delta >= 0.0
                and assignment_delta >= 0
            )
        return non_harmful.to(device=device, dtype=dtype)


def _hard_row_oracle_scale_target(
    score_without_head: torch.Tensor,
    contribution: torch.Tensor,
    reliability: torch.Tensor,
    teacher_scores: torch.Tensor,
    teacher_assignment: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    rank_epsilon: float,
    nominal_scale: float = 1.0,
    scale_grid: Sequence[float] = (
        0.05,
        0.25,
        0.5,
        0.75,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
    ),
    coordinate_passes: int = 2,
) -> torch.Tensor:
    """Find hard-Hungarian row scales using train-only teacher labels.

    The current exact LOO contribution is divided by its positive row scale
    to recover the unit effect. ``scale_grid`` contains multipliers of the
    declared physical ``nominal_scale``; it never denotes an absolute scale.
    Callers using this target are required to declare an exact-linear row-scale
    contract, so every grid candidate is an exact score reconstruction rather
    than a local approximation through a nonlinear ScoreHead. Coordinate
    search first rejects any candidate that is worse than exact no-head on
    teacher team utility, assignment hits, or pair-order correctness.  Among
    Pareto-non-harmful candidates it favors balanced normalized gains and then
    the scale closest to the nominal physical value.  Exact no-head, the
    current learned scale, and every preregistered nominal multiplier are
    explicit candidates.  This detached target is train-only and never an
    input to deployment inference.
    """

    with torch.no_grad():
        device = contribution.device
        dtype = contribution.dtype
        without = score_without_head.detach().cpu().to(torch.float32)
        effect = contribution.detach().cpu().to(torch.float32)
        current_scale = reliability.detach().cpu().to(torch.float32)
        teacher = teacher_scores.detach().cpu().to(torch.float32)
        assignment = teacher_assignment.detach().cpu().to(torch.long).reshape(-1)
        mask = valid_mask.detach().cpu().to(torch.bool)
        num_rows, num_columns = without.shape
        if current_scale.shape != (num_rows,):
            raise ValueError("oracle reliability must have shape [N]")
        nominal = float(nominal_scale)
        if not math.isfinite(nominal) or nominal <= 0.0:
            raise ValueError("oracle nominal_scale must be finite and positive")
        grid = tuple(float(value) for value in scale_grid)
        if (
            not grid
            or any(not math.isfinite(value) or value <= 0.0 for value in grid)
            or tuple(sorted(set(grid))) != grid
        ):
            raise ValueError(
                "oracle scale grid must be sorted, unique, finite, and positive"
            )
        if int(coordinate_passes) <= 0:
            raise ValueError("oracle coordinate passes must be positive")
        unit_effect = effect / current_scale.clamp_min(1.0e-4).unsqueeze(1)

        pair_total = 0
        for row in range(num_rows):
            columns = torch.nonzero(mask[row], as_tuple=False).reshape(-1)
            for left_offset in range(max(int(columns.numel()) - 1, 0)):
                left = int(columns[left_offset].item())
                for right_offset in range(
                    left_offset + 1, int(columns.numel())
                ):
                    right = int(columns[right_offset].item())
                    teacher_delta = float(
                        (teacher[row, left] - teacher[row, right]).item()
                    )
                    pair_total += int(abs(teacher_delta) > float(rank_epsilon))
        valid_ranges = []
        for row in range(num_rows):
            values = teacher[row, mask[row]]
            if int(values.numel()) > 0:
                valid_ranges.append(float((values.max() - values.min()).item()))
        utility_scale = max(sum(valid_ranges), 1.0e-6)
        assignment_scale = float(max(num_rows, 1))
        pair_scale = float(max(pair_total, 1))

        def raw_metrics(
            absolute_scales: torch.Tensor,
        ) -> tuple[float, int, int]:
            candidate = without + unit_effect * absolute_scales.unsqueeze(1)
            decoded = solve_assignment(
                candidate, valid_mask=mask, maximize=True
            )["assignments"]
            team_utility = 0.0
            assignment_hits = 0
            pair_correct = 0
            epsilon = float(rank_epsilon)
            for row in range(num_rows):
                column = int(decoded.get(row, -1))
                if 0 <= column < num_columns and bool(mask[row, column]):
                    team_utility += float(teacher[row, column].item())
                target = int(assignment[row].item())
                assignment_hits += int(column == target)
                columns = torch.nonzero(
                    mask[row], as_tuple=False
                ).reshape(-1)
                for left_offset in range(max(int(columns.numel()) - 1, 0)):
                    left = int(columns[left_offset].item())
                    for right_offset in range(
                        left_offset + 1, int(columns.numel())
                    ):
                        right = int(columns[right_offset].item())
                        teacher_delta = float(
                            (teacher[row, left] - teacher[row, right]).item()
                        )
                        if abs(teacher_delta) <= epsilon:
                            continue
                        score_delta = float(
                            (candidate[row, left] - candidate[row, right]).item()
                        )
                        pair_correct += int(score_delta * teacher_delta > 0.0)
            return team_utility, assignment_hits, pair_correct

        zero_scales = torch.zeros(num_rows, dtype=torch.float32)
        baseline = raw_metrics(zero_scales)

        def objective(
            absolute_scales: torch.Tensor,
        ) -> tuple[int, float, float, float, float, float, float]:
            metrics = raw_metrics(absolute_scales)
            team_gain = float(metrics[0] - baseline[0])
            assignment_gain = int(metrics[1] - baseline[1])
            pair_gain = int(metrics[2] - baseline[2])
            normalized = (
                team_gain / utility_scale,
                float(assignment_gain) / assignment_scale,
                float(pair_gain) / pair_scale,
            )
            non_harmful = bool(
                team_gain >= -1.0e-7
                and assignment_gain >= 0
                and pair_gain >= 0
            )
            minimum_gain = min(normalized) if non_harmful else min(normalized)
            total_gain = sum(normalized)
            relative = absolute_scales / nominal
            distance = float(
                torch.log(relative.clamp_min(grid[0])).abs().sum().item()
            )
            return (
                int(non_harmful),
                minimum_gain,
                total_gain,
                normalized[0],
                normalized[1],
                normalized[2],
                -distance,
            )

        nominal_scales = torch.full((num_rows,), nominal, dtype=torch.float32)
        minimum_grid_scales = torch.full(
            (num_rows,), nominal * grid[0], dtype=torch.float32
        )
        initial_candidates = (
            minimum_grid_scales,
            nominal_scales,
            current_scale.clone(),
        )
        scales = max(initial_candidates, key=objective).clone()
        best = objective(scales)
        for _ in range(int(coordinate_passes)):
            changed = False
            for row in range(num_rows):
                best_row_scale = float(scales[row].item())
                best_row_objective = best
                row_candidates = sorted(
                    {
                        float(current_scale[row].item()),
                        *(nominal * multiplier for multiplier in grid),
                    }
                )
                for candidate_scale in row_candidates:
                    candidate = scales.clone()
                    candidate[row] = candidate_scale
                    candidate_objective = objective(candidate)
                    if candidate_objective > best_row_objective:
                        best_row_scale = candidate_scale
                        best_row_objective = candidate_objective
                if best_row_scale != float(scales[row].item()):
                    scales[row] = best_row_scale
                    best = best_row_objective
                    changed = True
            if not changed:
                break
        return scales.to(device=device, dtype=dtype)


def _hard_decision_common_mode_scale_target(
    score_without_head: torch.Tensor,
    contribution: torch.Tensor,
    reliability: torch.Tensor,
    teacher_scores: torch.Tensor,
    teacher_assignment: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    rank_epsilon: float,
    multiplier_grid: Sequence[float] = (
        0.0,
        0.05,
        0.25,
        0.5,
        0.75,
        1.0,
    ),
) -> torch.Tensor:
    """Return an exact, one-sided decision-level safety target.

    Every robot row receives the same multiplier of its current contribution,
    matching the representational contract of the pooled common-mode gate.
    Exact no-head is always present.  A nonzero multiplier is eligible only
    when it is Pareto-non-harmful versus no-head on the three formal decision
    metrics; balanced gains and proximity to the identity multiplier break
    ties.  The returned tensor remains an absolute per-row reliability target
    for the existing calibration loss.
    """

    with torch.no_grad():
        device = contribution.device
        dtype = contribution.dtype
        without = score_without_head.detach().cpu().to(torch.float32)
        effect = contribution.detach().cpu().to(torch.float32)
        current_scale = reliability.detach().cpu().to(torch.float32)
        teacher = teacher_scores.detach().cpu().to(torch.float32)
        assignment = teacher_assignment.detach().cpu().to(torch.long).reshape(-1)
        mask = valid_mask.detach().cpu().to(torch.bool)
        num_rows, num_columns = without.shape
        if effect.shape != without.shape or mask.shape != without.shape:
            raise ValueError("common-mode oracle score/effect/mask shapes must match")
        if current_scale.shape != (num_rows,):
            raise ValueError("common-mode oracle reliability must have shape [N]")
        grid = tuple(float(value) for value in multiplier_grid)
        if (
            not grid
            or any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in grid)
            or tuple(sorted(set(grid))) != grid
            or grid[0] != 0.0
            or grid[-1] != 1.0
        ):
            raise ValueError(
                "common-mode multiplier grid must be sorted, unique, and span [0,1]"
            )

        pair_total = 0
        valid_ranges = []
        for row in range(num_rows):
            columns = torch.nonzero(mask[row], as_tuple=False).reshape(-1)
            values = teacher[row, columns]
            if int(values.numel()) > 0:
                valid_ranges.append(float((values.max() - values.min()).item()))
            for left_offset in range(max(int(columns.numel()) - 1, 0)):
                left = int(columns[left_offset].item())
                for right_offset in range(left_offset + 1, int(columns.numel())):
                    right = int(columns[right_offset].item())
                    teacher_delta = float(
                        (teacher[row, left] - teacher[row, right]).item()
                    )
                    pair_total += int(abs(teacher_delta) > float(rank_epsilon))
        utility_scale = max(sum(valid_ranges), 1.0e-6)
        assignment_scale = float(max(num_rows, 1))
        pair_scale = float(max(pair_total, 1))

        def metrics(multiplier: float) -> tuple[float, int, int]:
            candidate = without + float(multiplier) * effect
            decoded = solve_assignment(
                candidate,
                valid_mask=mask,
                maximize=True,
            )["assignments"]
            team_utility = 0.0
            assignment_hits = 0
            pair_correct = 0
            for row in range(num_rows):
                column = int(decoded.get(row, -1))
                if 0 <= column < num_columns and bool(mask[row, column]):
                    team_utility += float(teacher[row, column].item())
                assignment_hits += int(column == int(assignment[row].item()))
                columns = torch.nonzero(mask[row], as_tuple=False).reshape(-1)
                for left_offset in range(max(int(columns.numel()) - 1, 0)):
                    left = int(columns[left_offset].item())
                    for right_offset in range(
                        left_offset + 1,
                        int(columns.numel()),
                    ):
                        right = int(columns[right_offset].item())
                        teacher_delta = float(
                            (teacher[row, left] - teacher[row, right]).item()
                        )
                        if abs(teacher_delta) <= float(rank_epsilon):
                            continue
                        score_delta = float(
                            (candidate[row, left] - candidate[row, right]).item()
                        )
                        pair_correct += int(score_delta * teacher_delta > 0.0)
            return team_utility, assignment_hits, pair_correct

        baseline = metrics(0.0)

        def objective(
            multiplier: float,
        ) -> tuple[int, float, float, float, float, float, float]:
            candidate = metrics(multiplier)
            gains = (
                float(candidate[0] - baseline[0]) / utility_scale,
                float(candidate[1] - baseline[1]) / assignment_scale,
                float(candidate[2] - baseline[2]) / pair_scale,
            )
            non_harmful = bool(
                candidate[0] - baseline[0] >= -1.0e-7
                and candidate[1] >= baseline[1]
                and candidate[2] >= baseline[2]
            )
            distance = abs(math.log(max(float(multiplier), 0.05)))
            return (
                int(non_harmful),
                min(gains),
                sum(gains),
                gains[0],
                gains[1],
                gains[2],
                -distance,
            )

        selected = max(grid, key=objective)
        return (current_scale * selected).to(device=device, dtype=dtype)


def _hard_joint_common_mode_multiplier_targets(
    base_score: torch.Tensor,
    pre_common_contributions: Mapping[str, torch.Tensor],
    teacher_scores: torch.Tensor,
    teacher_assignment: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    rank_epsilon: float,
    enabled_heads: Sequence[str] = CONSEQUENCE_NAMES,
    multiplier_grid: Sequence[float] = (
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
    ),
) -> Dict[str, torch.Tensor]:
    """Choose one coherent discrete multiplier vector for enabled heads.

    A head changes the full score that acts as the conditional incumbent for
    every other leave-one-head-out (LOO) intervention.  Selecting four gate
    labels independently can therefore turn individually safe attenuations
    into a jointly harmful deployment score.  This train-only oracle searches
    the exact Cartesian grid once, caches each reconstructed score, and
    recomputes the bare-Hungarian teacher-team, assignment, and pair-order LOO
    benefits for all four physical heads.

    Every enabled head must be non-harmful on all three exact LOO metrics.
    Heads that are not being calibrated must remain component-wise no worse
    than their identity-vector incumbent.  When all four heads are enabled,
    the all-zero vector is an exact fail-safe candidate; otherwise identity is
    returned if the frozen-head constraints leave no feasible vector.  Among
    feasible vectors, the oracle maximizes the worst normalized enabled-head
    benefit, then total benefit, then proximity to the all-head identity.

    The returned labels are used only during training.  Held-out exact LOO and
    scene-bootstrap gates remain the authority for accepting a checkpoint.
    """

    with torch.no_grad():
        device = base_score.device
        dtype = base_score.dtype
        enabled = tuple(dict.fromkeys(str(name) for name in enabled_heads))
        if not enabled:
            raise ValueError(
                "joint common-mode oracle requires at least one enabled head"
            )
        unknown = sorted(set(enabled) - set(CONSEQUENCE_NAMES))
        if unknown:
            raise ValueError(
                "joint common-mode oracle has unsupported heads: "
                + ", ".join(unknown)
            )
        # Canonical ordering makes labels invariant to the order of repeated
        # CLI flags and keeps the Cartesian search deterministic.
        enabled = tuple(name for name in CONSEQUENCE_NAMES if name in enabled)
        base = base_score.detach().cpu().to(torch.float32)
        teacher = teacher_scores.detach().cpu().to(torch.float32)
        assignment = teacher_assignment.detach().cpu().to(torch.long).reshape(-1)
        mask = valid_mask.detach().cpu().to(torch.bool)
        if base.dim() != 2:
            raise ValueError("joint common-mode base score must have shape [N,M]")
        num_rows, num_columns = base.shape
        if teacher.shape != base.shape or mask.shape != base.shape:
            raise ValueError(
                "joint common-mode teacher scores/mask must match base score"
            )
        if assignment.shape != (num_rows,):
            raise ValueError(
                "joint common-mode teacher assignment must have shape [N]"
            )
        if set(pre_common_contributions) != set(CONSEQUENCE_NAMES):
            raise ValueError(
                "joint common-mode oracle requires exactly four consequence "
                "contributions"
            )
        contributions: Dict[str, torch.Tensor] = {}
        for name in CONSEQUENCE_NAMES:
            value = pre_common_contributions[name]
            if not isinstance(value, torch.Tensor) or value.shape != base.shape:
                raise ValueError(
                    f"joint common-mode contribution {name!r} must match base score"
                )
            contributions[name] = value.detach().cpu().to(torch.float32)
        finite_tensors = (base, teacher, *contributions.values())
        if bool(mask.any()) and any(
            not bool(torch.isfinite(value[mask]).all())
            for value in finite_tensors
        ):
            raise ValueError(
                "joint common-mode scores and contributions must be finite "
                "on valid cells"
            )
        epsilon = float(rank_epsilon)
        if not math.isfinite(epsilon) or epsilon < 0.0:
            raise ValueError(
                "joint common-mode rank_epsilon must be finite and non-negative"
            )
        grid = tuple(float(value) for value in multiplier_grid)
        if (
            not grid
            or tuple(sorted(set(grid))) != grid
            or grid[0] != 0.0
            or grid[-1] != 1.0
            or any(
                not math.isfinite(value) or not 0.0 <= value <= 1.0
                for value in grid
            )
        ):
            raise ValueError(
                "joint common-mode multiplier grid must be sorted, unique, "
                "and span [0,1]"
            )

        valid_assignment_rows = 0
        pair_total = 0
        valid_ranges = []
        pair_rows = []
        pair_left_columns = []
        pair_right_columns = []
        pair_teacher_deltas = []
        for row in range(num_rows):
            columns = torch.nonzero(mask[row], as_tuple=False).reshape(-1)
            values = teacher[row, columns]
            if int(values.numel()) > 0:
                valid_ranges.append(float((values.max() - values.min()).item()))
            target_column = int(assignment[row].item())
            valid_assignment_rows += int(
                0 <= target_column < num_columns
                and bool(mask[row, target_column])
            )
            for left_offset in range(max(int(columns.numel()) - 1, 0)):
                left = int(columns[left_offset].item())
                for right_offset in range(
                    left_offset + 1,
                    int(columns.numel()),
                ):
                    right = int(columns[right_offset].item())
                    teacher_delta = float(
                        (teacher[row, left] - teacher[row, right]).item()
                    )
                    if abs(teacher_delta) > epsilon:
                        pair_total += 1
                        pair_rows.append(row)
                        pair_left_columns.append(left)
                        pair_right_columns.append(right)
                        pair_teacher_deltas.append(teacher_delta)
        utility_scale = max(sum(valid_ranges), 1.0e-6)
        assignment_scale = float(max(valid_assignment_rows, 1))
        pair_scale = float(max(pair_total, 1))
        pair_row_index = torch.tensor(pair_rows, dtype=torch.long)
        pair_left_index = torch.tensor(
            pair_left_columns, dtype=torch.long
        )
        pair_right_index = torch.tensor(
            pair_right_columns, dtype=torch.long
        )
        pair_teacher_delta = torch.tensor(
            pair_teacher_deltas, dtype=torch.float32
        )

        def compose_score(
            multipliers: Mapping[str, float],
        ) -> torch.Tensor:
            score = base
            for name in CONSEQUENCE_NAMES:
                score = score + (
                    contributions[name] * float(multipliers[name])
                )
            return score

        def raw_metrics(score: torch.Tensor) -> tuple[float, int, int]:
            decoded = solve_assignment(
                score,
                valid_mask=mask,
                maximize=True,
            )["assignments"]
            team_utility = 0.0
            assignment_hits = 0
            for row in range(num_rows):
                column = int(decoded.get(row, -1))
                if 0 <= column < num_columns and bool(mask[row, column]):
                    team_utility += float(teacher[row, column].item())
                target_column = int(assignment[row].item())
                if (
                    0 <= target_column < num_columns
                    and bool(mask[row, target_column])
                ):
                    assignment_hits += int(column == target_column)
            if pair_total:
                score_delta = (
                    score[pair_row_index, pair_left_index]
                    - score[pair_row_index, pair_right_index]
                )
                pair_correct = int(
                    ((score_delta * pair_teacher_delta) > 0.0)
                    .sum()
                    .item()
                )
            else:
                pair_correct = 0
            return team_utility, assignment_hits, pair_correct

        metric_cache: Dict[
            tuple[float, ...], tuple[float, int, int]
        ] = {}

        def multiplier_key(
            multipliers: Mapping[str, float],
        ) -> tuple[float, ...]:
            return tuple(float(multipliers[name]) for name in CONSEQUENCE_NAMES)

        def cached_metrics(
            multipliers: Mapping[str, float],
        ) -> tuple[float, int, int]:
            key = multiplier_key(multipliers)
            if key not in metric_cache:
                metric_cache[key] = raw_metrics(compose_score(multipliers))
            return metric_cache[key]

        def conditional_benefits(
            multipliers: Mapping[str, float],
        ) -> Dict[str, tuple[float, int, int]]:
            full_metrics = cached_metrics(multipliers)
            result: Dict[str, tuple[float, int, int]] = {}
            for name in CONSEQUENCE_NAMES:
                without = dict(multipliers)
                without[name] = 0.0
                without_metrics = cached_metrics(without)
                result[name] = (
                    float(full_metrics[0] - without_metrics[0]),
                    int(full_metrics[1] - without_metrics[1]),
                    int(full_metrics[2] - without_metrics[2]),
                )
            return result

        identity = {name: 1.0 for name in CONSEQUENCE_NAMES}
        identity_benefits = conditional_benefits(identity)

        def feasible(
            benefits: Mapping[str, tuple[float, int, int]],
        ) -> bool:
            for name in CONSEQUENCE_NAMES:
                candidate = benefits[name]
                if name in enabled:
                    if (
                        candidate[0] < -1.0e-7
                        or candidate[1] < 0
                        or candidate[2] < 0
                    ):
                        return False
                else:
                    incumbent = identity_benefits[name]
                    if (
                        candidate[0] < incumbent[0] - 1.0e-7
                        or candidate[1] < incumbent[1]
                        or candidate[2] < incumbent[2]
                    ):
                        return False
            return True

        feasible_candidates = []
        for values in product(grid, repeat=len(enabled)):
            multipliers = dict(identity)
            multipliers.update(zip(enabled, values))
            benefits = conditional_benefits(multipliers)
            if feasible(benefits):
                feasible_candidates.append((multipliers, benefits))
        if not feasible_candidates:
            return {
                name: base_score.new_tensor(
                    1.0, device=device, dtype=dtype
                )
                for name in enabled
            }

        positive_floor = next(
            (value for value in grid if value > 0.0),
            1.0,
        )

        def objective(
            candidate: tuple[
                Mapping[str, float],
                Mapping[str, tuple[float, int, int]],
            ],
        ) -> tuple[float, float, float, float, float, float, float]:
            multipliers, benefits = candidate
            normalized_by_head = {
                name: (
                    benefits[name][0] / utility_scale,
                    float(benefits[name][1]) / assignment_scale,
                    float(benefits[name][2]) / pair_scale,
                )
                for name in enabled
            }
            flattened = tuple(
                value
                for name in enabled
                for value in normalized_by_head[name]
            )
            metric_sums = tuple(
                sum(normalized_by_head[name][index] for name in enabled)
                for index in range(3)
            )
            distance = sum(
                abs(math.log(max(float(multipliers[name]), positive_floor)))
                for name in enabled
            )
            return (
                min(flattened),
                sum(flattened),
                metric_sums[0],
                metric_sums[1],
                metric_sums[2],
                sum(float(multipliers[name]) for name in enabled),
                -distance,
            )

        selected, _ = max(feasible_candidates, key=objective)
        return {
            name: base_score.new_tensor(
                selected[name], device=device, dtype=dtype
            )
            for name in enabled
        }


def _hard_joint_coverage_common_mode_multiplier_target(
    base_score: torch.Tensor,
    pre_common_contributions: Mapping[str, torch.Tensor],
    teacher_scores: torch.Tensor,
    teacher_assignment: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    rank_epsilon: float,
    multiplier_grid: Sequence[float] = (
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
    ),
) -> torch.Tensor:
    """Backward-compatible single-Coverage view of the joint oracle."""

    return _hard_joint_common_mode_multiplier_targets(
        base_score,
        pre_common_contributions,
        teacher_scores,
        teacher_assignment,
        valid_mask,
        rank_epsilon=rank_epsilon,
        enabled_heads=("coverage_gain",),
        multiplier_grid=multiplier_grid,
    )["coverage_gain"]


def outcome_score_leave_one_head_out_benefit_loss(
    predictions: Mapping[str, Any],
    teacher_scores: torch.Tensor,
    teacher_assignment: torch.Tensor,
    score_valid_mask: torch.Tensor,
    *,
    rank_epsilon: float = 0.05,
    improvement_margin: float = 0.01,
    pair_weight: float = 1.0,
    assignment_weight: float = 1.0,
    team_utility_weight: float = 0.0,
    sinkhorn_tau: float = 0.1,
    sinkhorn_iters: int = 20,
    teacher_consequence_contributions: Optional[
        Mapping[str, torch.Tensor]
    ] = None,
    contribution_distillation_weight: float = 0.0,
    contribution_distillation_normalization: str = "none",
    contribution_distillation_scale_floor: float = 0.05,
    reliability_calibration_weight: float = 0.0,
    reliability_calibration_target_mode: str = "binary_non_harmful",
    reliability_calibration_log_space: bool = False,
    reliability_calibration_nonunit_weight: float = 1.0,
    base_residual_distillation_weight: float = 0.0,
    detach_counterfactual: bool = True,
) -> Dict[str, torch.Tensor]:
    """Require every outcome contribution to improve the decision surrogate.

    For every named contribution declared by the model decomposition, this
    compares the deployed public score with a same-forward-pass score whose
    signed contribution from that one head is removed.  The no-head matrix is
    detached before reconstruction, so this objective can improve only the
    held-out head's contribution path; the shared/base ScoreHead cannot game
    the comparison by making the counterfactual worse.

    Pairwise RankNet covers teacher-score ordering, while differentiable
    Sinkhorn NLL covers one-to-one assignment competition.  A positive hinge
    margin makes a zero or neutral contribution incur loss.  The hard held-out
    Hungarian/teacher-team-score audit remains the deployment authority; this
    loss is its train-time surrogate.
    """

    scores = predictions.get("scores")
    decomposition = predictions.get("score_decomposition")
    if not isinstance(scores, torch.Tensor) or scores.dim() != 2:
        raise ValueError("outcome score benefit loss requires public [N,M] scores")
    if not isinstance(decomposition, Mapping):
        raise ValueError("outcome score benefit loss requires score_decomposition")
    contributions = decomposition.get("signed_contributions")
    if not isinstance(contributions, Mapping):
        raise ValueError(
            "outcome score benefit loss requires signed outcome contributions"
        )
    raw_order = decomposition.get("outcome_order")
    if raw_order is None:
        # Backward compatibility for early v1 synthetic/checkpoint payloads.
        raw_order = LEGACY_OUTCOME_NAMES
    if not isinstance(raw_order, (tuple, list)) or not raw_order:
        raise ValueError(
            "outcome score benefit loss requires a non-empty outcome_order"
        )
    outcome_names = tuple(str(name) for name in raw_order)
    if len(set(outcome_names)) != len(outcome_names):
        raise ValueError("outcome_order must contain unique names")
    if set(contributions) != set(outcome_names):
        raise ValueError(
            "signed outcome contributions must contain exactly "
            + ", ".join(outcome_names)
        )

    teacher = torch.as_tensor(
        teacher_scores, device=scores.device, dtype=scores.dtype
    )
    assignment = torch.as_tensor(
        teacher_assignment, device=scores.device, dtype=torch.long
    ).reshape(-1)
    mask = torch.as_tensor(
        score_valid_mask, device=scores.device, dtype=torch.bool
    )
    if teacher.shape != scores.shape or mask.shape != scores.shape:
        raise ValueError(
            "outcome score benefit teacher scores/mask must match public scores"
        )
    if assignment.shape != (scores.shape[0],):
        raise ValueError("outcome score benefit assignment must have shape [N]")
    if bool(mask.any()) and not bool(torch.isfinite(teacher[mask]).all()):
        raise ValueError(
            "outcome score benefit teacher scores must be finite on valid cells"
        )

    scalar_values = {
        "rank_epsilon": float(rank_epsilon),
        "improvement_margin": float(improvement_margin),
        "pair_weight": float(pair_weight),
        "assignment_weight": float(assignment_weight),
        "team_utility_weight": float(team_utility_weight),
        "sinkhorn_tau": float(sinkhorn_tau),
        "contribution_distillation_weight": float(
            contribution_distillation_weight
        ),
        "contribution_distillation_scale_floor": float(
            contribution_distillation_scale_floor
        ),
        "reliability_calibration_weight": float(
            reliability_calibration_weight
        ),
        "reliability_calibration_nonunit_weight": float(
            reliability_calibration_nonunit_weight
        ),
        "base_residual_distillation_weight": float(
            base_residual_distillation_weight
        ),
    }
    if not all(math.isfinite(value) for value in scalar_values.values()):
        raise ValueError("outcome score benefit parameters must be finite")
    if scalar_values["rank_epsilon"] < 0.0:
        raise ValueError("outcome score benefit rank_epsilon must be non-negative")
    if scalar_values["improvement_margin"] <= 0.0:
        raise ValueError(
            "outcome score benefit improvement_margin must be positive"
        )
    if any(
        scalar_values[name] < 0.0
        for name in (
            "pair_weight",
            "assignment_weight",
            "team_utility_weight",
        )
    ):
        raise ValueError("outcome score benefit component weights must be non-negative")
    soft_component_weight = sum(
        scalar_values[name]
        for name in (
            "pair_weight",
            "assignment_weight",
            "team_utility_weight",
        )
    )
    non_soft_objective_weight = (
        scalar_values["contribution_distillation_weight"]
        + scalar_values["reliability_calibration_weight"]
        + scalar_values["base_residual_distillation_weight"]
    )
    if soft_component_weight <= 0.0 and non_soft_objective_weight <= 0.0:
        raise ValueError(
            "outcome score benefit requires a positive soft component or "
            "hard/distillation objective weight"
        )
    if scalar_values["sinkhorn_tau"] <= 0.0 or int(sinkhorn_iters) <= 0:
        raise ValueError("outcome score benefit Sinkhorn settings must be positive")
    if scalar_values["contribution_distillation_weight"] < 0.0:
        raise ValueError(
            "outcome contribution distillation weight must be non-negative"
        )
    if scalar_values["reliability_calibration_weight"] < 0.0:
        raise ValueError(
            "outcome reliability calibration weight must be non-negative"
        )
    if scalar_values["reliability_calibration_nonunit_weight"] < 1.0:
        raise ValueError(
            "outcome reliability non-unit weight must be at least one"
        )
    if scalar_values["base_residual_distillation_weight"] < 0.0:
        raise ValueError(
            "outcome base residual distillation weight must be non-negative"
        )
    normalization = str(contribution_distillation_normalization).strip().lower()
    if normalization not in {"none", "target_max_abs"}:
        raise ValueError(
            "outcome contribution distillation normalization must be none "
            "or target_max_abs"
        )
    if scalar_values["contribution_distillation_scale_floor"] <= 0.0:
        raise ValueError(
            "outcome contribution distillation scale floor must be positive"
        )
    reliability_target_mode = str(
        reliability_calibration_target_mode
    ).strip().lower()
    if reliability_target_mode not in {
        "binary_non_harmful",
        "hard_hungarian_oracle_scale",
        "joint_discrete_common_mode",
    }:
        raise ValueError(
            "outcome reliability target mode must be binary_non_harmful, "
            "hard_hungarian_oracle_scale, or joint_discrete_common_mode"
        )
    if reliability_target_mode == "joint_discrete_common_mode" and (
        scalar_values["reliability_calibration_weight"] <= 0.0
        or bool(reliability_calibration_log_space)
    ):
        raise ValueError(
            "joint discrete common-mode requires positive classification "
            "weight and forbids log-space regression"
        )
    teacher_contributions = teacher_consequence_contributions
    reliability_by_head = decomposition.get("reliability_by_head")
    score_architecture = (
        ((decomposition.get("contract") or {}).get("score_architecture") or {})
        if isinstance(decomposition.get("contract"), Mapping)
        else {}
    )
    stable_calibration = score_architecture.get(
        "stable_leverage_calibration"
    )
    independent_boundary_calibration = score_architecture.get(
        "independent_boundary_calibration"
    )
    reliability_calibration_contract = (
        independent_boundary_calibration
        if isinstance(independent_boundary_calibration, Mapping)
        and independent_boundary_calibration.get("enabled") is True
        and independent_boundary_calibration.get(
            "exact_linear_row_scale_effect"
        )
        is True
        else stable_calibration
    )
    stable_calibration_heads = (
        set(
            str(name)
            for name in reliability_calibration_contract.get("heads", ())
        )
        if isinstance(reliability_calibration_contract, Mapping)
        and reliability_calibration_contract.get("enabled") is True
        else set()
    )
    nominal_reliability_scales = (
        reliability_calibration_contract.get("initial_scales")
        if isinstance(reliability_calibration_contract, Mapping)
        else None
    )
    decision_common_mode_contract = (
        reliability_calibration_contract.get("decision_common_mode")
        if isinstance(reliability_calibration_contract, Mapping)
        else None
    )
    decision_common_mode_heads = (
        set(
            str(name)
            for name in decision_common_mode_contract.get("heads", ())
        )
        if isinstance(decision_common_mode_contract, Mapping)
        and decision_common_mode_contract.get("enabled") is True
        else set()
    )
    if decision_common_mode_heads and (
        decision_common_mode_contract.get(
            "exact_linear_decision_multiplier_effect"
        )
        is not True
    ):
        raise ValueError(
            "decision common-mode oracle targets require exact linear "
            "decision multiplier effects"
        )
    joint_common_grid: tuple[float, ...] = ()
    joint_common_target_multipliers: Optional[
        Dict[str, torch.Tensor]
    ] = None
    joint_common_target_indices: Optional[Dict[str, torch.Tensor]] = None
    joint_common_logits: Optional[Dict[str, torch.Tensor]] = None
    joint_pre_common_reliability: Optional[Mapping[str, torch.Tensor]] = None
    if (
        reliability_target_mode == "joint_discrete_common_mode"
        and scalar_values["reliability_calibration_weight"] > 0.0
    ):
        if not decision_common_mode_heads:
            raise ValueError(
                "joint discrete common-mode requires at least one enabled gate"
            )
        unknown_common_heads = sorted(
            decision_common_mode_heads - set(outcome_names)
        )
        if unknown_common_heads:
            raise ValueError(
                "joint discrete common-mode has unsupported gates: "
                + ", ".join(unknown_common_heads)
            )
        if not isinstance(decision_common_mode_contract, Mapping) or (
            decision_common_mode_contract.get("quantized_deployment") is not True
            or decision_common_mode_contract.get("full_boundary_evidence") is not True
        ):
            raise ValueError(
                "joint discrete common-mode requires quantized full-evidence contract"
            )
        joint_common_grid = tuple(
            float(value)
            for value in decision_common_mode_contract.get(
                "multiplier_grid", ()
            )
        )
        if (
            not joint_common_grid
            or tuple(sorted(set(joint_common_grid))) != joint_common_grid
            or joint_common_grid[0] != 0.0
            or joint_common_grid[-1] != 1.0
        ):
            raise ValueError(
                "joint discrete common-mode contract has an invalid grid"
            )
        logits_by_head = decomposition.get(
            "decision_common_mode_logits_by_head"
        )
        if (
            not isinstance(logits_by_head, Mapping)
            or set(logits_by_head) != decision_common_mode_heads
        ):
            raise ValueError(
                "joint discrete common-mode requires one class-logit vector "
                "for every enabled gate"
            )
        joint_common_logits = {}
        for name in outcome_names:
            if name not in decision_common_mode_heads:
                continue
            logits = logits_by_head[name]
            if (
                not isinstance(logits, torch.Tensor)
                or logits.shape != (len(joint_common_grid),)
                or not bool(torch.isfinite(logits).all())
            ):
                raise ValueError(
                    f"{name} common-mode logits must match the multiplier grid"
                )
            joint_common_logits[name] = logits
        pre_common_contributions = decomposition.get(
            "pre_common_additive_contributions"
        )
        base_for_joint = decomposition.get("base_score")
        if (
            not isinstance(pre_common_contributions, Mapping)
            or not isinstance(base_for_joint, torch.Tensor)
        ):
            raise ValueError(
                "joint discrete common-mode requires exact pre-common additions"
            )
        joint_common_target_multipliers = (
            _hard_joint_common_mode_multiplier_targets(
                base_for_joint,
                pre_common_contributions,
                teacher,
                assignment,
                mask,
                rank_epsilon=scalar_values["rank_epsilon"],
                enabled_heads=tuple(
                    name
                    for name in outcome_names
                    if name in decision_common_mode_heads
                ),
                multiplier_grid=joint_common_grid,
            )
        )
        joint_common_target_indices = {}
        for name, target_multiplier in (
            joint_common_target_multipliers.items()
        ):
            grid_tensor = target_multiplier.new_tensor(joint_common_grid)
            joint_common_target_indices[name] = torch.argmin(
                (grid_tensor - target_multiplier).abs()
            ).to(dtype=torch.long)
        joint_pre_common_reliability = decomposition.get(
            "pre_common_reliability_by_head"
        )
        if (
            not isinstance(joint_pre_common_reliability, Mapping)
            or set(joint_pre_common_reliability) != set(outcome_names)
        ):
            raise ValueError(
                "joint discrete common-mode requires pre-common reliabilities"
            )
    if (
        reliability_target_mode == "hard_hungarian_oracle_scale"
        and scalar_values["reliability_calibration_weight"] > 0.0
        and not stable_calibration_heads
    ):
        raise ValueError(
            "hard Hungarian oracle-scale targets require stable leverage "
            "calibration heads"
        )
    if (
        reliability_target_mode == "hard_hungarian_oracle_scale"
        and scalar_values["reliability_calibration_weight"] > 0.0
        and (
            not isinstance(reliability_calibration_contract, Mapping)
            or reliability_calibration_contract.get(
                "exact_linear_row_scale_effect"
            )
            is not True
        )
    ):
        raise ValueError(
            "hard Hungarian oracle-scale targets require exact linear row "
            "scale effects"
        )
    if (
        reliability_target_mode == "hard_hungarian_oracle_scale"
        and scalar_values["reliability_calibration_weight"] > 0.0
    ):
        if not isinstance(nominal_reliability_scales, Mapping) or set(
            nominal_reliability_scales
        ) != set(stable_calibration_heads):
            raise ValueError(
                "hard Hungarian oracle-scale targets require one nominal "
                "physical scale for every calibrated head"
            )
        for head_name, scale_value in nominal_reliability_scales.items():
            resolved_scale = float(scale_value)
            if not math.isfinite(resolved_scale) or resolved_scale <= 0.0:
                raise ValueError(
                    "hard Hungarian nominal physical scales must be finite "
                    f"and positive: {head_name!r}"
                )
    if (
        scalar_values["contribution_distillation_weight"] > 0.0
        or scalar_values["base_residual_distillation_weight"] > 0.0
    ):
        if not isinstance(teacher_contributions, Mapping) or set(
            teacher_contributions
        ) != set(outcome_names):
            raise ValueError(
                "enabled outcome contribution distillation requires exact "
                "teacher contributions for every outcome"
            )
    if scalar_values["reliability_calibration_weight"] > 0.0 and (
        not isinstance(reliability_by_head, Mapping)
        or set(reliability_by_head) != set(outcome_names)
    ):
        raise ValueError(
            "enabled outcome reliability calibration requires one gate "
            "for every outcome"
        )

    if scalar_values["base_residual_distillation_weight"] > 0.0:
        base_without_all = decomposition.get(
            "counterfactual_score_without_all_consequences"
        )
        if (
            not isinstance(base_without_all, torch.Tensor)
            or base_without_all.shape != scores.shape
        ):
            raise ValueError(
                "enabled base residual distillation requires the exact "
                "all-consequence counterfactual score"
            )
        assert isinstance(teacher_contributions, Mapping)
        target_base = teacher.clone()
        for name in outcome_names:
            target_contribution = torch.as_tensor(
                teacher_contributions[name],
                device=scores.device,
                dtype=scores.dtype,
            )
            if target_contribution.shape != scores.shape:
                raise ValueError(
                    f"teacher contribution {name!r} must match public scores"
                )
            target_base = target_base - target_contribution
        if bool(mask.any()):
            base_residual_distillation = F.smooth_l1_loss(
                base_without_all[mask],
                target_base.detach()[mask],
                reduction="mean",
            )
        else:
            base_residual_distillation = _finite_zero(base_without_all)
    else:
        # Preserve the historical no-base-gradient contract exactly when the
        # optional objective is disabled. A differentiable ``scores * 0``
        # would still materialize a zero-valued base gradient.
        base_residual_distillation = scores.new_zeros(())

    pair_support = False
    for row in range(int(scores.shape[0])):
        valid_columns = torch.nonzero(mask[row], as_tuple=False).reshape(-1)
        if int(valid_columns.numel()) < 2:
            continue
        values = teacher[row, valid_columns]
        differences = values.unsqueeze(1) - values.unsqueeze(0)
        if bool((differences.abs() > scalar_values["rank_epsilon"]).any()):
            pair_support = True
            break
    if scores.shape[1] == 0:
        assignment_support = False
    else:
        rows = torch.arange(scores.shape[0], device=scores.device)
        clamped = assignment.clamp(min=0, max=scores.shape[1] - 1)
        assignment_support = bool(
            (
                (assignment >= 0)
                & (assignment < scores.shape[1])
                & mask[rows, clamped]
            ).any()
        )
    team_utility_support = bool(mask.any())

    result: Dict[str, torch.Tensor] = {}
    head_losses = []
    exact_counterfactuals = decomposition.get(
        "counterfactual_scores_without_outcome"
    )
    for name in outcome_names:
        contribution = contributions[name]
        if not isinstance(contribution, torch.Tensor) or contribution.shape != scores.shape:
            raise ValueError(
                f"signed contribution {name!r} must match public scores"
            )
        if not bool(torch.isfinite(contribution[mask]).all()):
            raise ValueError(
                f"signed contribution {name!r} must be finite on valid cells"
            )

        # Anchor the comparison at the same forward pass but stop all shared
        # ScoreHead/base gradients.  Only this head's signed contribution can
        # reduce its own leave-one-out hinge.
        exact_counterfactual = (
            exact_counterfactuals.get(name)
            if isinstance(exact_counterfactuals, Mapping)
            else None
        )
        if isinstance(exact_counterfactual, torch.Tensor):
            if exact_counterfactual.shape != scores.shape:
                raise ValueError(
                    f"exact counterfactual {name!r} must match public scores"
                )
            score_without_head = (
                exact_counterfactual.detach()
                if bool(detach_counterfactual)
                else exact_counterfactual
            )
        else:
            score_without_head = scores - contribution
            if bool(detach_counterfactual):
                score_without_head = score_without_head.detach()
        score_with_head = score_without_head + contribution

        if pair_support and scalar_values["pair_weight"] > 0.0:
            pair_without = _row_pairwise_rank_loss(
                score_without_head,
                teacher,
                mask,
                min_diff=scalar_values["rank_epsilon"],
                margin=0.0,
            )
            if bool(detach_counterfactual):
                pair_without = pair_without.detach()
            pair_with = _row_pairwise_rank_loss(
                score_with_head,
                teacher,
                mask,
                min_diff=scalar_values["rank_epsilon"],
                margin=0.0,
            )
            pair_hinge = F.relu(
                scalar_values["improvement_margin"]
                + pair_with
                - pair_without
            )
            pair_gain = pair_without - pair_with
        else:
            pair_hinge = _finite_zero(contribution)
            pair_gain = pair_hinge.detach()

        if assignment_support and scalar_values["assignment_weight"] > 0.0:
            assignment_without = _sinkhorn_assign_loss(
                score_without_head,
                assignment,
                mask,
                tau=scalar_values["sinkhorn_tau"],
                iters=int(sinkhorn_iters),
            )
            if bool(detach_counterfactual):
                assignment_without = assignment_without.detach()
            assignment_with = _sinkhorn_assign_loss(
                score_with_head,
                assignment,
                mask,
                tau=scalar_values["sinkhorn_tau"],
                iters=int(sinkhorn_iters),
            )
            assignment_hinge = F.relu(
                scalar_values["improvement_margin"]
                + assignment_with
                - assignment_without
            )
            assignment_gain = assignment_without - assignment_with
        else:
            assignment_hinge = _finite_zero(contribution)
            assignment_gain = assignment_hinge.detach()

        if (
            team_utility_support
            and scalar_values["team_utility_weight"] > 0.0
        ):
            utility_without = _sinkhorn_teacher_team_utility(
                score_without_head,
                teacher,
                mask,
                tau=scalar_values["sinkhorn_tau"],
                iters=int(sinkhorn_iters),
            )
            if bool(detach_counterfactual):
                utility_without = utility_without.detach()
            utility_with = _sinkhorn_teacher_team_utility(
                score_with_head,
                teacher,
                mask,
                tau=scalar_values["sinkhorn_tau"],
                iters=int(sinkhorn_iters),
            )
            team_utility_hinge = F.relu(
                scalar_values["improvement_margin"]
                + utility_without
                - utility_with
            )
            team_utility_gain = utility_with - utility_without
        else:
            team_utility_hinge = _finite_zero(contribution)
            team_utility_gain = team_utility_hinge.detach()

        if scalar_values["contribution_distillation_weight"] > 0.0:
            assert isinstance(teacher_contributions, Mapping)
            target_contribution = torch.as_tensor(
                teacher_contributions[name],
                device=contribution.device,
                dtype=contribution.dtype,
            )
            if target_contribution.shape != contribution.shape:
                raise ValueError(
                    f"teacher contribution {name!r} must match public scores"
                )
            if bool(mask.any()):
                target_valid = target_contribution[mask]
                contribution_scale = contribution.new_ones(())
                if normalization == "target_max_abs":
                    contribution_scale = target_valid.abs().amax().detach().clamp_min(
                        scalar_values["contribution_distillation_scale_floor"]
                    )
                contribution_distillation = F.smooth_l1_loss(
                    contribution[mask] / contribution_scale,
                    target_valid / contribution_scale,
                    reduction="mean",
                )
            else:
                contribution_scale = contribution.new_ones(())
                contribution_distillation = _finite_zero(contribution)
        else:
            contribution_scale = contribution.new_ones(())
            contribution_distillation = _finite_zero(contribution)

        if scalar_values["reliability_calibration_weight"] > 0.0:
            assert isinstance(reliability_by_head, Mapping)
            reliability = reliability_by_head[name]
            if not isinstance(reliability, torch.Tensor) or (
                reliability.shape != (scores.shape[0],)
            ):
                raise ValueError(
                    f"outcome reliability {name!r} must have shape [N]"
                )
            if not bool(torch.isfinite(reliability).all()) or bool(
                (reliability < 0.0).any()
            ):
                raise ValueError(
                    f"outcome reliability {name!r} must be finite and "
                    "non-negative"
                )
            if reliability_target_mode == "joint_discrete_common_mode":
                assert joint_common_target_multipliers is not None
                assert joint_common_target_indices is not None
                assert joint_common_logits is not None
                assert isinstance(joint_pre_common_reliability, Mapping)
                if name in decision_common_mode_heads:
                    pre_common = joint_pre_common_reliability[name]
                    if (
                        not isinstance(pre_common, torch.Tensor)
                        or pre_common.shape != reliability.shape
                    ):
                        raise ValueError(
                            f"{name} pre-common reliability must have shape [N]"
                        )
                    target_multiplier = joint_common_target_multipliers[name]
                    target_index = joint_common_target_indices[name]
                    logits = joint_common_logits[name]
                    reliability_target_by_row = (
                        pre_common.detach()
                        * target_multiplier.detach()
                    )
                    reliability_calibration = F.cross_entropy(
                        logits.reshape(1, -1),
                        target_index.reshape(1),
                    )
                    if float(target_multiplier.item()) != 1.0:
                        reliability_calibration = (
                            reliability_calibration
                            * scalar_values[
                                "reliability_calibration_nonunit_weight"
                            ]
                        )
                else:
                    # Non-selected physical scales and row gates remain exact
                    # incumbent tensors and must not receive pseudo-targets.
                    reliability_target_by_row = reliability.detach()
                    reliability_calibration = _finite_zero(contribution)
            elif (
                reliability_target_mode
                == "hard_hungarian_oracle_scale"
                and name in stable_calibration_heads
            ):
                if name in decision_common_mode_heads:
                    reliability_target_by_row = (
                        _hard_decision_common_mode_scale_target(
                            score_without_head,
                            contribution,
                            reliability,
                            teacher,
                            assignment,
                            mask,
                            rank_epsilon=scalar_values["rank_epsilon"],
                        )
                    )
                else:
                    reliability_target_by_row = _hard_row_oracle_scale_target(
                        score_without_head,
                        contribution,
                        reliability,
                        teacher,
                        assignment,
                        mask,
                        rank_epsilon=scalar_values["rank_epsilon"],
                        nominal_scale=float(nominal_reliability_scales[name]),
                    )
            elif reliability_target_mode == "hard_hungarian_oracle_scale":
                reliability_target_by_row = torch.ones_like(reliability)
            else:
                reliability_target_by_row = _hard_row_non_harmful_target(
                    score_with_head,
                    score_without_head,
                    teacher,
                    assignment,
                    mask,
                    rank_epsilon=scalar_values["rank_epsilon"],
                )
            reliability_target = reliability_target_by_row.mean()
            reliability_mean = reliability.mean()
            if reliability_target_mode != "joint_discrete_common_mode":
                if bool(reliability_calibration_log_space):
                    calibration_prediction = torch.log(
                        reliability.clamp_min(1.0e-6)
                    )
                    calibration_target = torch.log(
                        reliability_target_by_row.clamp_min(1.0e-6)
                    )
                else:
                    calibration_prediction = reliability
                    calibration_target = reliability_target_by_row
                calibration_by_row = F.smooth_l1_loss(
                    calibration_prediction,
                    calibration_target,
                    reduction="none",
                )
                nonunit = (
                    reliability_target_by_row.sub(1.0).abs() > 1.0e-6
                )
                calibration_weights = torch.where(
                    nonunit,
                    calibration_by_row.new_full(
                        calibration_by_row.shape,
                        scalar_values[
                            "reliability_calibration_nonunit_weight"
                        ],
                    ),
                    torch.ones_like(calibration_by_row),
                )
                reliability_calibration = (
                    calibration_by_row * calibration_weights
                ).sum() / calibration_weights.sum().clamp_min(1.0)
        else:
            reliability_target = contribution.new_zeros(())
            reliability_mean = contribution.new_zeros(())
            reliability_calibration = _finite_zero(contribution)

        head_loss = (
            scalar_values["pair_weight"] * pair_hinge
            + scalar_values["assignment_weight"] * assignment_hinge
            + scalar_values["team_utility_weight"] * team_utility_hinge
            + scalar_values["contribution_distillation_weight"]
            * contribution_distillation
            + scalar_values["reliability_calibration_weight"]
            * reliability_calibration
        )
        head_losses.append(head_loss)
        result[f"outcome_score_benefit_{name}"] = head_loss
        result[f"outcome_score_benefit_{name}_pair_hinge"] = pair_hinge
        result[f"outcome_score_benefit_{name}_assignment_hinge"] = (
            assignment_hinge
        )
        result[f"outcome_score_benefit_{name}_pair_surrogate_gain"] = (
            pair_gain.detach()
        )
        result[
            f"outcome_score_benefit_{name}_assignment_surrogate_gain"
        ] = assignment_gain.detach()
        result[
            f"outcome_score_benefit_{name}_team_utility_hinge"
        ] = team_utility_hinge
        result[
            f"outcome_score_benefit_{name}_team_utility_surrogate_gain"
        ] = team_utility_gain.detach()
        result[
            f"outcome_score_benefit_{name}_contribution_distillation"
        ] = contribution_distillation
        result[
            f"outcome_score_benefit_{name}_contribution_distillation_scale"
        ] = contribution_scale
        result[
            f"outcome_score_benefit_{name}_reliability_calibration"
        ] = reliability_calibration
        result[
            f"outcome_score_benefit_{name}_reliability_mean"
        ] = reliability_mean.detach()
        result[
            f"outcome_score_benefit_{name}_reliability_target"
        ] = reliability_target.detach()
        result[
            f"outcome_score_benefit_{name}_reliability_target_min"
        ] = (
            reliability_target_by_row.amin().detach()
            if scalar_values["reliability_calibration_weight"] > 0.0
            else contribution.new_zeros(())
        )
        result[
            f"outcome_score_benefit_{name}_reliability_target_max"
        ] = (
            reliability_target_by_row.amax().detach()
            if scalar_values["reliability_calibration_weight"] > 0.0
            else contribution.new_zeros(())
        )
        result[
            f"outcome_score_benefit_{name}_reliability_target_above_one"
        ] = (
            (reliability_target_by_row > 1.0)
            .to(contribution.dtype)
            .mean()
            .detach()
            if scalar_values["reliability_calibration_weight"] > 0.0
            else contribution.new_zeros(())
        )
        result[
            f"outcome_score_benefit_{name}_reliability_target_below_one"
        ] = (
            (reliability_target_by_row < 1.0)
            .to(contribution.dtype)
            .mean()
            .detach()
            if scalar_values["reliability_calibration_weight"] > 0.0
            else contribution.new_zeros(())
        )
        result[
            f"outcome_score_benefit_{name}_reliability_target_nonunit"
        ] = (
            (reliability_target_by_row.sub(1.0).abs() > 1.0e-6)
            .to(contribution.dtype)
            .mean()
            .detach()
            if scalar_values["reliability_calibration_weight"] > 0.0
            else contribution.new_zeros(())
        )

    result["loss"] = (
        torch.stack(head_losses).mean()
        + scalar_values["base_residual_distillation_weight"]
        * base_residual_distillation
    )
    result["outcome_score_base_residual_distillation"] = (
        base_residual_distillation
    )
    result["pair_support"] = scores.new_tensor(float(pair_support))
    result["assignment_support"] = scores.new_tensor(float(assignment_support))
    result["team_utility_support"] = scores.new_tensor(
        float(team_utility_support)
    )
    result["counterfactual_detached"] = scores.new_tensor(
        float(bool(detach_counterfactual))
    )
    if reliability_target_mode == "joint_discrete_common_mode":
        assert joint_common_target_multipliers is not None
        assert joint_common_target_indices is not None
        assert joint_common_logits is not None
        for name in outcome_names:
            if name not in decision_common_mode_heads:
                continue
            target_multiplier = joint_common_target_multipliers[name]
            target_index = joint_common_target_indices[name]
            logits = joint_common_logits[name]
            predicted_index = torch.argmax(logits.detach())
            grid_tensor = target_multiplier.new_tensor(joint_common_grid)
            prefix = f"joint_common_{name}"
            result[f"{prefix}_target_multiplier"] = (
                target_multiplier.detach()
            )
            result[f"{prefix}_target_class"] = (
                target_index.to(dtype=scores.dtype).detach()
            )
            result[f"{prefix}_predicted_class"] = (
                predicted_index.to(dtype=scores.dtype).detach()
            )
            result[f"{prefix}_predicted_multiplier"] = (
                grid_tensor[predicted_index].detach()
            )
            result[f"{prefix}_class_correct"] = (
                (predicted_index == target_index)
                .to(dtype=scores.dtype)
                .detach()
            )
        # Preserve the scalar v22 logging API for old single-head Coverage
        # calibration runs and their already-materialized analysis scripts.
        if len(decision_common_mode_heads) == 1:
            name = next(iter(decision_common_mode_heads))
            prefix = f"joint_common_{name}"
            result["joint_common_target_multiplier"] = result[
                f"{prefix}_target_multiplier"
            ]
            result["joint_common_target_class"] = result[
                f"{prefix}_target_class"
            ]
            result["joint_common_predicted_class"] = result[
                f"{prefix}_predicted_class"
            ]
            result["joint_common_predicted_multiplier"] = result[
                f"{prefix}_predicted_multiplier"
            ]
            result["joint_common_class_correct"] = result[
                f"{prefix}_class_correct"
            ]
    return result


def _mask_valid(tensor: torch.Tensor, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Flatten tensor to 1D using valid_mask."""
    if valid_mask is None:
        return tensor.reshape(-1)
    mask = valid_mask.to(device=tensor.device, dtype=torch.bool)
    return tensor[mask]


class RuleScoreKLLoss(nn.Module):
    """KL divergence between student score distribution and rule-score distribution.

    L = KL(softmax(score/τ_student) || softmax(rule_score/τ_rule))

    High temperature → soft distribution → learns coarse preference, not hard labels.
    """

    def __init__(self, tau_student: float = 1.0, tau_rule: float = 3.0):
        super().__init__()
        self.tau_student = tau_student
        self.tau_rule = tau_rule

    def forward(
        self,
        score: torch.Tensor,  # [N, M]
        rule_score: torch.Tensor,  # [N, M] (already softmax-normalized)
        valid_mask: Optional[torch.Tensor] = None,  # [N, M] bool
    ) -> torch.Tensor:
        if score.numel() == 0:
            return score.sum() * 0.0

        if valid_mask is None:
            student_log_prob = F.log_softmax(score / self.tau_student, dim=-1)
            rule_prob = rule_score
            if abs(self.tau_rule - 1.0) > 1e-6:
                # Temperature-soften the rule distribution: softmax(log(p) / tau).
                # The previous softmax(log(p) * tau / tau) cancelled exactly,
                # making tau_rule a mathematical no-op.
                rule_logits = torch.log(rule_score.clamp(min=1e-8))
                rule_prob = F.softmax(rule_logits / self.tau_rule, dim=-1)
            return F.kl_div(student_log_prob, rule_prob, reduction="batchmean") * (self.tau_student ** 2)

        valid_rows = valid_mask.any(dim=1)
        if not valid_rows.any():
            return score.sum() * 0.0

        losses = []
        for row_idx in torch.where(valid_rows)[0]:
            row_mask = valid_mask[row_idx]
            student_row = score[row_idx, row_mask] / self.tau_student
            student_log_prob = F.log_softmax(student_row, dim=-1)
            teacher_row = rule_score[row_idx, row_mask]
            if abs(self.tau_rule - 1.0) > 1e-6:
                # See above: softmax(log(p) / tau); the old *tau/tau form was a no-op.
                teacher_logits = torch.log(teacher_row.clamp(min=1e-8))
                teacher_prob = F.softmax(teacher_logits / self.tau_rule, dim=-1)
            else:
                teacher_prob = teacher_row / teacher_row.sum().clamp_min(1e-8)
            losses.append(F.kl_div(student_log_prob, teacher_prob, reduction="sum"))

        return torch.stack(losses).mean() * (self.tau_student ** 2)


class V22AuxiliaryLoss(nn.Module):
    """Weighted auxiliary one-step losses with far-zero downweighting.

    For far-distance pairs where has_exploration_event=0,
    downweight exploration-related losses (event, opportunity).

    Opportunity can optionally use a hurdle-style objective:
    1) predict whether gain is present,
    2) regress positive gain magnitude on positive pairs,
    3) lightly regularize the final direct gain output.
    """

    DEFAULT_WEIGHTS = {
        "event": 1.0,
        "opportunity": 1.0,
        "valid": 0.5,
        "energy": 1.0,
        "compute": 0.5,
        "comm": 1.0,
        "before_arrival_margin": 0.0,
        "after_arrival_found": 0.0,
        "after_arrival_bucket": 0.0,
        "after_arrival_margin": 0.0,
        "switch_regret": 0.0,
        "switch_risk": 0.0,
        "switch_advantage": 0.0,
        "physical_switch": 0.0,
        "path_length": 0.0,
        "remaining": 0.0,
    }

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        far_distance_threshold: float = 0.7,
        far_zero_weight: float = 0.1,
        opportunity_mode: str = "hurdle",
        energy_label_transform: str = "none",
        comm_mode: str = "regression",
        comm_bce_threshold: float = 0.1,
        opportunity_label_scale: float = 1.0,
        opportunity_target_transform: str = "none",
        legacy_full_aux: bool = False,
    ):
        super().__init__()
        w = dict(self.DEFAULT_WEIGHTS)
        if weights is not None:
            w.update(weights)
        self.weights = w
        self.far_distance_threshold = far_distance_threshold
        self.far_zero_weight = far_zero_weight
        self.opportunity_mode = str(opportunity_mode or "hurdle").strip().lower()
        # signed_regression works in raw label units; future_coverage_gain has
        # std ~0.066, so its gradient is ~200x weaker than an O(1) target and
        # the head collapses to the row mean. Dividing pred and label by the
        # label std inside the loss restores O(1) gradients (and puts the
        # SmoothL1 knee at ~1 sigma) without changing the model's output units.
        scale = float(opportunity_label_scale or 1.0)
        self.opportunity_label_scale = scale if abs(scale) > 1.0e-8 else 1.0
        self.opportunity_target_transform = str(
            opportunity_target_transform or "none"
        ).strip().lower()
        if self.opportunity_target_transform not in {
            "none",
            "identity",
            "signed_sqrt",
        }:
            raise ValueError(
                "unsupported opportunity target transform: "
                f"{self.opportunity_target_transform}"
            )
        self.energy_label_transform = str(energy_label_transform or "none").strip().lower()
        self.comm_mode = str(comm_mode or "regression").strip().lower()
        self.comm_bce_threshold = float(comm_bce_threshold or 0.1)
        self.legacy_full_aux = bool(legacy_full_aux)
        self._missing_label_warned: set = set()
        self._missing_prediction_warned: set = set()

    def _warn_if_supervised_label_missing(self, key: str) -> None:
        # A weighted head with no label silently trains on a zero loss; that
        # exact failure shipped once (switch_risk_ij absent from a whole
        # dataset), so surface it loudly - once per key per loss instance.
        if float(self.weights.get(key, 0.0)) <= 0.0 or key in self._missing_label_warned:
            return
        self._missing_label_warned.add(key)
        logger.warning(
            "aux loss weight '%s' > 0 but its label is missing from the samples; "
            "the head is training on a zero loss (dataset not post-processed?)",
            key,
        )

    def _warn_if_weighted_prediction_missing(self, key: str, prediction_key: str) -> None:
        if float(self.weights.get(key, 0.0)) <= 0.0 or key in self._missing_prediction_warned:
            return
        self._missing_prediction_warned.add(key)
        logger.warning(
            "aux loss weight '%s' > 0 but prediction '%s' is missing: weight without active head; "
            "the term contributes a zero loss",
            key,
            prediction_key,
        )

    @staticmethod
    def _zero_loss(
        aux_predictions: Dict[str, torch.Tensor],
        zero_reference: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if zero_reference is not None:
            return zero_reference.sum() * 0.0
        for prediction in aux_predictions.values():
            if isinstance(prediction, torch.Tensor):
                return prediction.sum() * 0.0
        return torch.tensor(0.0)

    def forward(
        self,
        aux_predictions: Dict[str, torch.Tensor],
        aux_labels: Dict[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
        distance_norm: Optional[torch.Tensor] = None,  # [N, M] normalized distance
        zero_reference: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute all auxiliary losses.

        Args:
            aux_predictions: model output dict with 6 auxiliary tensors
            aux_labels: ground truth dict with matching keys
            valid_mask: [N, M] bool
            distance_norm: [N, M] normalized distance for far-zero downweighting

        Returns:
            dict with individual losses and total
        """
        losses = {}
        zero = self._zero_loss(aux_predictions, zero_reference)

        # 1. has_exploration_event (BCE)
        pred_event = aux_predictions.get("has_exploration_event")
        label_event = aux_labels.get("has_exploration_event")
        if (float(self.weights["event"]) <= 0.0 and not self.legacy_full_aux) or pred_event is None:
            loss_event = zero
            if pred_event is None:
                self._warn_if_weighted_prediction_missing("event", "has_exploration_event")
        elif label_event is not None:
            event_weight = self._exploration_weight(valid_mask, distance_norm, label_event)
            loss_event = self._weighted_bce(pred_event, label_event, valid_mask, event_weight)
        else:
            loss_event = pred_event.sum() * 0.0
        losses["event"] = loss_event

        # 2. delta_frontier_opportunity (hurdle-style if available)
        pred_opp = aux_predictions.get("delta_frontier_opportunity")
        label_opp = aux_labels.get("delta_frontier_opportunity")
        loss_opp_physical = zero
        loss_opp_physical_mse = zero
        loss_opp_fraction = zero
        # Per-cell measurement mask (e.g. target_local_unknown_to_known_gain
        # is only measured where a pocket was matched): unmeasured cells are
        # excluded from every opportunity term, never trained as zeros.
        opp_measured = aux_labels.get("delta_frontier_opportunity_mask")
        if opp_measured is not None:
            opp_measured = opp_measured.to(dtype=torch.bool)
            opp_valid_mask = opp_measured if valid_mask is None else (valid_mask & opp_measured)
        else:
            opp_valid_mask = valid_mask
        if (float(self.weights["opportunity"]) <= 0.0 and not self.legacy_full_aux) or pred_opp is None:
            loss_opp = zero
            losses["opportunity_has"] = zero
            losses["opportunity_positive"] = zero
            losses["opportunity_final"] = zero
            if pred_opp is None:
                self._warn_if_weighted_prediction_missing("opportunity", "delta_frontier_opportunity")
        elif label_opp is not None:
            opp_weight = self._exploration_weight(opp_valid_mask, distance_norm, label_opp)
            # Configurable via loss.gain_eps; was hardcoded 1e-4 so the
            # gatefix-era configs setting gain_eps: 0.01 were silent no-ops.
            gain_eps = float(self.weights.get("gain_eps", 1.0e-4))
            target_has_gain = (label_opp > gain_eps).to(dtype=label_opp.dtype)
            gain_has_logits = aux_predictions.get("delta_frontier_opportunity_has_gain_logits")
            gain_positive_value = aux_predictions.get("delta_frontier_opportunity_positive")
            if self.opportunity_mode == "signed_regression":
                gain_raw = aux_predictions.get("delta_frontier_opportunity_raw", pred_opp)
                opp_scale = self.opportunity_label_scale
                loss_opp = self._weighted_smooth_l1(
                    gain_raw / opp_scale, label_opp / opp_scale, opp_valid_mask, opp_weight
                )
                physical_beta = float(
                    self.weights.get("opportunity_physical_beta", 0.0)
                )
                physical_mse_beta = float(
                    self.weights.get("opportunity_physical_mse_beta", 0.0)
                )
                if physical_beta > 0.0 or physical_mse_beta > 0.0:
                    if self.opportunity_target_transform == "signed_sqrt":
                        physical_pred = torch.sign(gain_raw) * gain_raw.abs().square()
                        physical_label = torch.sign(label_opp) * label_opp.abs().square()
                    else:
                        physical_pred = gain_raw
                        physical_label = label_opp
                    physical_scale = max(
                        abs(
                            float(
                                self.weights.get(
                                    "opportunity_physical_label_scale",
                                    1.0,
                                )
                            )
                        ),
                        1.0e-8,
                    )
                    if physical_beta > 0.0:
                        loss_opp_physical = self._weighted_smooth_l1(
                            physical_pred / physical_scale,
                            physical_label / physical_scale,
                            opp_valid_mask,
                            opp_weight,
                        )
                        loss_opp = (
                            loss_opp + physical_beta * loss_opp_physical
                        )
                    else:
                        loss_opp_physical = gain_raw.sum() * 0.0
                    if physical_mse_beta > 0.0:
                        loss_opp_physical_mse = self._weighted_mse(
                            physical_pred / physical_scale,
                            physical_label / physical_scale,
                            opp_valid_mask,
                            opp_weight,
                        )
                        loss_opp = (
                            loss_opp
                            + physical_mse_beta * loss_opp_physical_mse
                        )
                    else:
                        loss_opp_physical_mse = gain_raw.sum() * 0.0
                else:
                    loss_opp_physical_mse = gain_raw.sum() * 0.0
                losses["opportunity_has"] = pred_opp.sum() * 0.0
                losses["opportunity_positive"] = pred_opp.sum() * 0.0
                losses["opportunity_final"] = loss_opp
            elif gain_has_logits is not None and gain_positive_value is not None:
                pos_weight = float(max(self.weights.get("opportunity_positive_weight", 4.0), 1.0))
                loss_opp_has = self._weighted_bce(gain_has_logits, target_has_gain, opp_valid_mask, opp_weight * torch.where(target_has_gain > 0, torch.full_like(opp_weight, pos_weight), torch.ones_like(opp_weight)))
                positive_mask = opp_valid_mask if opp_valid_mask is not None else torch.ones_like(target_has_gain, dtype=torch.bool)
                positive_mask = positive_mask & target_has_gain.to(dtype=torch.bool)
                loss_opp_positive = self._weighted_smooth_l1(gain_positive_value, label_opp, positive_mask, None)
                gain_raw = aux_predictions.get("delta_frontier_opportunity_raw", pred_opp)
                loss_opp_final = self._weighted_smooth_l1(gain_raw, label_opp, opp_valid_mask, opp_weight)
                loss_opp = (
                    loss_opp_has
                    + float(self.weights.get("opportunity_positive_beta", 1.0)) * loss_opp_positive
                    + float(self.weights.get("opportunity_final_beta", 0.1)) * loss_opp_final
                )
                losses["opportunity_has"] = loss_opp_has
                losses["opportunity_positive"] = loss_opp_positive
                losses["opportunity_final"] = loss_opp_final
            else:
                loss_opp = self._weighted_smooth_l1(pred_opp, label_opp, opp_valid_mask, opp_weight)
                losses["opportunity_has"] = pred_opp.sum() * 0.0
                losses["opportunity_positive"] = pred_opp.sum() * 0.0
                losses["opportunity_final"] = pred_opp.sum() * 0.0
        else:
            loss_opp = pred_opp.sum() * 0.0
            losses["opportunity_has"] = pred_opp.sum() * 0.0
            losses["opportunity_positive"] = pred_opp.sum() * 0.0
            losses["opportunity_final"] = pred_opp.sum() * 0.0
        fraction_beta = float(
            self.weights.get("opportunity_fraction_beta", 0.0)
        )
        if fraction_beta > 0.0:
            if self.opportunity_mode != "signed_regression":
                raise ValueError(
                    "opportunity_fraction_beta requires signed_regression"
                )
            if pred_opp is None or label_opp is None:
                raise ValueError(
                    "opportunity_fraction_beta requires Opportunity prediction "
                    "and label"
                )
            eligible_area = aux_labels.get(
                "delta_frontier_opportunity_eligible_area_m2"
            )
            if eligible_area is None:
                raise ValueError(
                    "opportunity_fraction_beta requires causal eligible-area "
                    "labels derived from gain_path_patch"
                )
            fraction_pred_source = aux_predictions.get(
                "delta_frontier_opportunity_raw", pred_opp
            )
            if self.opportunity_target_transform == "signed_sqrt":
                fraction_physical_pred = (
                    torch.sign(fraction_pred_source)
                    * fraction_pred_source.abs().square()
                )
                fraction_physical_label = (
                    torch.sign(label_opp) * label_opp.abs().square()
                )
            else:
                fraction_physical_pred = fraction_pred_source
                fraction_physical_label = label_opp
            typed_area = eligible_area.to(
                device=fraction_physical_pred.device,
                dtype=fraction_physical_pred.dtype,
            )
            if tuple(typed_area.shape) != tuple(fraction_physical_pred.shape):
                raise ValueError(
                    "Opportunity eligible area must match prediction shape"
                )
            fraction_mask = typed_area > 0.0
            if opp_valid_mask is not None:
                fraction_mask = fraction_mask & opp_valid_mask.to(
                    device=fraction_mask.device, dtype=torch.bool
                )
            finite = (
                torch.isfinite(typed_area)
                & torch.isfinite(fraction_physical_pred)
                & torch.isfinite(fraction_physical_label)
            )
            fraction_mask = fraction_mask & finite
            tolerance = torch.maximum(
                typed_area.abs() * 1.0e-5,
                torch.full_like(typed_area, 1.0e-5),
            )
            invalid_target = fraction_mask & (
                (fraction_physical_label < -tolerance)
                | (fraction_physical_label > typed_area + tolerance)
            )
            if bool(invalid_target.any()):
                raise ValueError(
                    "Opportunity physical target lies outside causal eligible area"
                )
            safe_area = typed_area.clamp_min(
                torch.finfo(typed_area.dtype).tiny
            )
            predicted_fraction = fraction_physical_pred / safe_area
            target_fraction = (fraction_physical_label / safe_area).clamp(
                0.0, 1.0
            )
            loss_opp_fraction = self._weighted_smooth_l1(
                predicted_fraction,
                target_fraction,
                fraction_mask,
                None,
            )
            loss_opp = loss_opp + fraction_beta * loss_opp_fraction
        else:
            loss_opp_fraction = (
                zero if pred_opp is None else pred_opp.sum() * 0.0
            )
        patch_beta = float(
            self.weights.get("opportunity_patch_beta", 0.0)
        )
        patch_logits = aux_predictions.get(
            "delta_frontier_opportunity_discovery_logits"
        )
        patch_target = aux_labels.get("gain_discovery_patch_probability")
        patch_mask = aux_labels.get("gain_discovery_patch_pixel_mask")
        patch_weight = aux_labels.get("gain_discovery_patch_weight")
        if patch_beta <= 0.0:
            loss_opp_patch = zero if patch_logits is None else patch_logits.sum() * 0.0
        elif patch_logits is None:
            raise ValueError(
                "opportunity_patch_beta requires discovery-logit prediction"
            )
        elif patch_target is None or patch_mask is None:
            raise ValueError(
                "opportunity patch prediction requires per-cell discovery labels"
            )
        else:
            if tuple(patch_logits.shape) != tuple(patch_target.shape):
                raise ValueError(
                    "opportunity patch prediction/label shape mismatch: "
                    f"{tuple(patch_logits.shape)} != {tuple(patch_target.shape)}"
                )
            typed_patch_target = patch_target.to(
                device=patch_logits.device,
                dtype=patch_logits.dtype,
            )
            typed_patch_mask = patch_mask.to(
                device=patch_logits.device, dtype=torch.bool
            )
            typed_patch_weight = (
                None
                if patch_weight is None
                else patch_weight.to(
                    device=patch_logits.device,
                    dtype=patch_logits.dtype,
                )
            )
            patch_normalization = str(
                self.weights.get(
                    "opportunity_patch_normalization", "pooled_bin_mean"
                )
                or "pooled_bin_mean"
            ).strip().lower()
            if patch_normalization == "pooled_bin_mean":
                loss_opp_patch = self._weighted_bce(
                    patch_logits,
                    typed_patch_target,
                    typed_patch_mask,
                    typed_patch_weight,
                )
            elif patch_normalization == "native_eligible_cells":
                if typed_patch_weight is None:
                    raise ValueError(
                        "native-cell Opportunity patch normalization requires "
                        "gain_discovery_patch_weight"
                    )
                if tuple(typed_patch_weight.shape) != tuple(patch_logits.shape):
                    raise ValueError(
                        "Opportunity patch weight must match discovery logits"
                    )
                if not bool(torch.isfinite(typed_patch_weight).all()) or bool(
                    (typed_patch_weight < 0.0).any()
                ):
                    raise ValueError(
                        "Opportunity patch weights must be finite and non-negative"
                    )
                elementwise = F.binary_cross_entropy_with_logits(
                    patch_logits,
                    typed_patch_target,
                    reduction="none",
                )
                effective_weight = torch.where(
                    typed_patch_mask,
                    typed_patch_weight,
                    torch.zeros_like(typed_patch_weight),
                )
                denominator = effective_weight.sum()
                loss_opp_patch = torch.where(
                    denominator > 0.0,
                    (elementwise * effective_weight).sum()
                    / denominator.clamp_min(torch.finfo(denominator.dtype).tiny),
                    patch_logits.sum() * 0.0,
                )
            else:
                raise ValueError(
                    "unsupported opportunity_patch_normalization: "
                    f"{patch_normalization!r}"
                )
            loss_opp = loss_opp + patch_beta * loss_opp_patch
        losses["opportunity_patch"] = loss_opp_patch
        # Optional row-wise pairwise ranking term. Per-cell regression
        # collapses to predicting the mean when most labels are zero (83% of
        # valid cells on replan_v1) - rmse_over_std pins at ~1.0. Ranking
        # supervises the ORDER of candidates within each robot row, the only
        # thing assignment consumes, and is immune to zero-inflation.
        rank_beta = float(self.weights.get("opportunity_rank_beta", 0.0))
        if pred_opp is not None and label_opp is not None and rank_beta > 0.0 and (
            self.legacy_full_aux or float(self.weights["opportunity"]) > 0.0
        ):
            # Some bounded heads expose a monotone pre-link score for ranking.
            # Using it avoids sigmoid saturation without changing regression
            # units or inference ordering.  Existing heads retain the legacy
            # raw-prediction fallback bit-for-bit.
            rank_pred = aux_predictions.get(
                "delta_frontier_opportunity_rank_score",
                aux_predictions.get("delta_frontier_opportunity_raw", pred_opp),
            )
            rank_margin = float(
                self.weights.get("opportunity_rank_margin", 0.0)
            )
            if not math.isfinite(rank_margin) or rank_margin < 0.0:
                raise ValueError(
                    "opportunity_rank_margin must be finite and non-negative"
                )
            loss_opp_rank = _row_pairwise_rank_loss(
                rank_pred,
                label_opp,
                opp_valid_mask,
                min_diff=float(
                    self.weights.get("opportunity_rank_min_diff", 1.0e-4)
                ),
                margin=rank_margin,
            )
            loss_opp = loss_opp + rank_beta * loss_opp_rank
        else:
            loss_opp_rank = zero if pred_opp is None else pred_opp.sum() * 0.0
        losses["opportunity_rank"] = loss_opp_rank
        losses["opportunity_physical"] = loss_opp_physical
        losses["opportunity_physical_mse"] = loss_opp_physical_mse
        losses["opportunity_fraction"] = loss_opp_fraction
        losses["opportunity"] = loss_opp

        # 3. target_frontier_valid_t1 (BCE)
        pred_valid = aux_predictions.get("target_frontier_valid_t1")
        label_valid = aux_labels.get("target_frontier_valid_t1")
        if (float(self.weights["valid"]) <= 0.0 and not self.legacy_full_aux) or pred_valid is None:
            loss_valid = zero
            if pred_valid is None:
                self._warn_if_weighted_prediction_missing("valid", "target_frontier_valid_t1")
        elif label_valid is not None:
            loss_valid = self._weighted_bce(pred_valid, label_valid.float(), valid_mask)
        else:
            loss_valid = pred_valid.sum() * 0.0
        losses["valid"] = loss_valid

        # 4. energy_used_wh (SmoothL1)
        pred_energy = aux_predictions.get("energy_used_wh")
        label_energy = aux_labels.get("energy_used_wh")
        if (float(self.weights["energy"]) <= 0.0 and not self.legacy_full_aux) or pred_energy is None:
            loss_energy = zero
            if pred_energy is None:
                self._warn_if_weighted_prediction_missing("energy", "energy_used_wh")
        elif label_energy is not None:
            if self.energy_label_transform == "signed_sqrt":
                label_energy = torch.sign(label_energy) * torch.sqrt(label_energy.abs().clamp_min(0.0))
                pred_energy = torch.sign(pred_energy) * torch.sqrt(pred_energy.abs().clamp_min(0.0))
            loss_energy = self._weighted_smooth_l1(pred_energy, label_energy, valid_mask)
        else:
            loss_energy = pred_energy.sum() * 0.0
            self._warn_if_supervised_label_missing("energy")
        losses["energy"] = loss_energy

        # 5. compute_delay_ms (SmoothL1)
        pred_compute = aux_predictions.get("compute_delay_ms")
        label_compute = aux_labels.get("compute_delay_ms")
        if (float(self.weights["compute"]) <= 0.0 and not self.legacy_full_aux) or pred_compute is None:
            loss_compute = zero
            if pred_compute is None:
                self._warn_if_weighted_prediction_missing("compute", "compute_delay_ms")
        elif label_compute is not None:
            loss_compute = self._weighted_smooth_l1(pred_compute, label_compute, valid_mask)
        else:
            loss_compute = pred_compute.sum() * 0.0
            self._warn_if_supervised_label_missing("compute")
        losses["compute"] = loss_compute

        # 6. comm_risk
        pred_comm = aux_predictions.get("comm_risk")
        label_comm = aux_labels.get("comm_risk")
        # Explicit k-step contracts carry a measured-cell mask.  Legacy
        # endpoint labels omit it and continue to use valid_mask exactly as
        # before.
        comm_measured = aux_labels.get("comm_risk_mask")
        comm_loss_mask = valid_mask
        if comm_measured is not None:
            comm_measured = comm_measured.to(
                device=pred_comm.device if pred_comm is not None else comm_measured.device,
                dtype=torch.bool,
            )
            comm_loss_mask = (
                comm_measured
                if valid_mask is None
                else valid_mask.to(device=comm_measured.device, dtype=torch.bool)
                & comm_measured
            )
        loss_comm_rank = zero
        loss_comm_residual_reg = zero
        if (float(self.weights["comm"]) <= 0.0 and not self.legacy_full_aux) or pred_comm is None:
            loss_comm = zero
            if pred_comm is None:
                self._warn_if_weighted_prediction_missing("comm", "comm_risk")
        elif label_comm is not None:
            if self.comm_mode == "binary":
                label_binary = (label_comm > float(self.comm_bce_threshold)).to(dtype=pred_comm.dtype)
                loss_comm = self._weighted_bce(pred_comm, label_binary, comm_loss_mask)
            elif self.comm_mode == "log":
                label_transform = torch.log1p(label_comm.clamp(min=0))
                pred_transform = torch.log1p(pred_comm.clamp(min=0))
                loss_comm = self._weighted_smooth_l1(pred_transform, label_transform, comm_loss_mask)
            elif self.comm_mode == "logit_residual":
                pred_residual = aux_predictions.get("comm_risk_residual")
                rule_risk = aux_labels.get("comm_rule_risk")
                if pred_residual is None or rule_risk is None:
                    raise KeyError(
                        "comm_mode=logit_residual requires comm_risk_residual "
                        "prediction and comm_rule_risk label"
                    )
                eps = 1.0e-4
                bounded_label = label_comm.clamp(eps, 1.0 - eps)
                bounded_rule = rule_risk.to(dtype=pred_residual.dtype).clamp(
                    eps,
                    1.0 - eps,
                )
                label_logit = torch.log(bounded_label) - torch.log1p(
                    -bounded_label
                )
                rule_logit = torch.log(bounded_rule) - torch.log1p(-bounded_rule)
                base_logit = (
                    float(self.weights.get("comm_rule_logit_scale", 1.0))
                    * rule_logit
                    + float(self.weights.get("comm_rule_logit_bias", 0.0))
                )
                target_residual = label_logit.to(dtype=pred_residual.dtype) - base_logit
                loss_comm = self._weighted_smooth_l1(
                    pred_residual,
                    target_residual,
                    comm_loss_mask,
                )
                residual_values = (
                    pred_residual.reshape(-1)
                    if comm_loss_mask is None
                    else pred_residual[comm_loss_mask]
                )
                loss_comm_residual_reg = (
                    residual_values.square().mean()
                    if residual_values.numel()
                    else pred_residual.sum() * 0.0
                )
                residual_l2_beta = float(
                    self.weights.get("comm_residual_l2_beta", 0.0)
                )
                if (
                    not math.isfinite(residual_l2_beta)
                    or residual_l2_beta < 0.0
                ):
                    raise ValueError(
                        "comm_residual_l2_beta must be finite and non-negative"
                    )
                loss_comm = (
                    loss_comm
                    + residual_l2_beta * loss_comm_residual_reg
                )
            else:
                loss_comm = self._weighted_smooth_l1(pred_comm, label_comm, comm_loss_mask)
            rank_beta = float(self.weights.get("comm_rank_beta", 0.0))
            if rank_beta > 0.0:
                loss_comm_rank = _row_pairwise_rank_loss(
                    pred_comm,
                    label_comm,
                    comm_loss_mask,
                    min_diff=float(self.weights.get("comm_rank_min_diff", 0.02)),
                )
                loss_comm = loss_comm + rank_beta * loss_comm_rank
        else:
            loss_comm = pred_comm.sum() * 0.0
            self._warn_if_supervised_label_missing("comm")
        losses["comm"] = loss_comm
        losses["comm_rank"] = loss_comm_rank
        losses["comm_residual_reg"] = loss_comm_residual_reg

        # 7. better_frontier_before_arrival_margin_k (SmoothL1)
        pred_before_arrival_margin = aux_predictions.get("better_frontier_before_arrival_margin_k")
        label_before_arrival_margin = aux_labels.get("better_frontier_before_arrival_margin_k")
        if (
            float(self.weights["before_arrival_margin"]) <= 0.0
            and not self.legacy_full_aux
        ) or pred_before_arrival_margin is None:
            loss_before_arrival_margin = zero
            if pred_before_arrival_margin is None:
                self._warn_if_weighted_prediction_missing(
                    "before_arrival_margin", "better_frontier_before_arrival_margin_k"
                )
        elif label_before_arrival_margin is not None:
            loss_before_arrival_margin = self._weighted_smooth_l1(pred_before_arrival_margin, label_before_arrival_margin, valid_mask)
        else:
            loss_before_arrival_margin = pred_before_arrival_margin.sum() * 0.0
        losses["before_arrival_margin"] = loss_before_arrival_margin

        # 8. after-arrival better frontier target (hurdle or bucket)
        pred_after_arrival_margin = aux_predictions.get("better_frontier_after_arrival_margin_k")
        label_after_arrival_margin = aux_labels.get("better_frontier_after_arrival_margin_k")
        target_after_arrival_found = aux_labels.get("after_arrival_better_found_k")
        pred_after_arrival_found_logits = aux_predictions.get("after_arrival_better_found_k_logits")
        pred_after_arrival_positive = aux_predictions.get("better_frontier_after_arrival_margin_positive")
        target_after_arrival_bucket = aux_labels.get("after_arrival_better_bucket_k")
        pred_after_arrival_bucket_logits = aux_predictions.get("after_arrival_better_bucket_k_logits")
        after_weights_active = self.legacy_full_aux or any(
            float(self.weights[key]) > 0.0
            for key in ("after_arrival_found", "after_arrival_bucket", "after_arrival_margin")
        )
        if not after_weights_active or pred_after_arrival_margin is None:
            loss_after_arrival_margin = zero
            losses["after_arrival_found"] = zero
            losses["after_arrival_positive"] = zero
            losses["after_arrival_final"] = zero
            losses["after_arrival_bucket"] = zero
            if pred_after_arrival_margin is None:
                for key in ("after_arrival_found", "after_arrival_bucket", "after_arrival_margin"):
                    self._warn_if_weighted_prediction_missing(
                        key, "better_frontier_after_arrival_margin_k"
                    )
        elif target_after_arrival_bucket is not None and pred_after_arrival_bucket_logits is not None:
            if valid_mask is not None:
                bucket_logits = pred_after_arrival_bucket_logits[valid_mask]
                bucket_target = target_after_arrival_bucket[valid_mask]
            else:
                bucket_logits = pred_after_arrival_bucket_logits.reshape(-1, pred_after_arrival_bucket_logits.size(-1))
                bucket_target = target_after_arrival_bucket.reshape(-1)
            if bucket_logits.numel() == 0:
                loss_after_arrival_bucket = pred_after_arrival_bucket_logits.sum() * 0.0
            else:
                loss_after_arrival_bucket = F.cross_entropy(bucket_logits, bucket_target.long())
            losses["after_arrival_found"] = pred_after_arrival_margin.sum() * 0.0
            losses["after_arrival_positive"] = pred_after_arrival_margin.sum() * 0.0
            losses["after_arrival_final"] = pred_after_arrival_margin.sum() * 0.0
            losses["after_arrival_bucket"] = loss_after_arrival_bucket
            loss_after_arrival_margin = self.weights["after_arrival_bucket"] * loss_after_arrival_bucket
        elif target_after_arrival_found is not None and pred_after_arrival_found_logits is not None and pred_after_arrival_positive is not None and label_after_arrival_margin is not None:
            loss_after_arrival_found = self._weighted_bce(pred_after_arrival_found_logits, target_after_arrival_found, valid_mask)
            positive_mask = valid_mask if valid_mask is not None else torch.ones_like(target_after_arrival_found, dtype=torch.bool)
            positive_mask = positive_mask & target_after_arrival_found.to(dtype=torch.bool)
            loss_after_arrival_positive = self._weighted_smooth_l1(pred_after_arrival_positive, label_after_arrival_margin, positive_mask, None)
            loss_after_arrival_final = self._weighted_smooth_l1(pred_after_arrival_margin, label_after_arrival_margin, valid_mask)
            loss_after_arrival_margin = (
                self.weights["after_arrival_found"] * loss_after_arrival_found
                + float(self.weights.get("after_arrival_positive_beta", 1.0)) * loss_after_arrival_positive
                + float(self.weights.get("after_arrival_final_beta", 0.1)) * loss_after_arrival_final
            )
            losses["after_arrival_found"] = loss_after_arrival_found
            losses["after_arrival_positive"] = loss_after_arrival_positive
            losses["after_arrival_final"] = loss_after_arrival_final
            losses["after_arrival_bucket"] = pred_after_arrival_margin.sum() * 0.0
        else:
            loss_after_arrival_margin = pred_after_arrival_margin.sum() * 0.0
            losses["after_arrival_found"] = pred_after_arrival_margin.sum() * 0.0
            losses["after_arrival_positive"] = pred_after_arrival_margin.sum() * 0.0
            losses["after_arrival_final"] = pred_after_arrival_margin.sum() * 0.0
            losses["after_arrival_bucket"] = pred_after_arrival_margin.sum() * 0.0
            if pred_after_arrival_bucket_logits is None:
                self._warn_if_weighted_prediction_missing(
                    "after_arrival_bucket", "after_arrival_better_bucket_k_logits"
                )
            if pred_after_arrival_found_logits is None or pred_after_arrival_positive is None:
                self._warn_if_weighted_prediction_missing(
                    "after_arrival_found", "after_arrival_better_found_k_logits"
                )
        losses["after_arrival_margin"] = loss_after_arrival_margin

        # 9. switch_regret (SmoothL1, masked by locked-target validity)
        pred_switch_regret = aux_predictions.get("switch_regret")
        label_switch_regret = aux_labels.get("switch_regret")
        if (float(self.weights["switch_regret"]) <= 0.0 and not self.legacy_full_aux) or pred_switch_regret is None:
            loss_switch_regret = zero
            if pred_switch_regret is None:
                self._warn_if_weighted_prediction_missing("switch_regret", "switch_regret")
        elif label_switch_regret is not None:
            switch_regret_mask = aux_labels.get("switch_regret_mask")
            if switch_regret_mask is not None:
                switch_regret_mask = switch_regret_mask.to(device=pred_switch_regret.device, dtype=torch.bool)
                if valid_mask is not None:
                    sr_mask = valid_mask.to(device=pred_switch_regret.device, dtype=torch.bool) & switch_regret_mask
                else:
                    sr_mask = switch_regret_mask
            else:
                sr_mask = valid_mask
            loss_switch_regret = self._weighted_smooth_l1(pred_switch_regret, label_switch_regret, sr_mask)
        else:
            self._warn_if_supervised_label_missing("switch_regret")
            loss_switch_regret = pred_switch_regret.sum() * 0.0
        losses["switch_regret"] = loss_switch_regret

        # 10. switch_risk (BCE: binary premature-switch indicator)
        pred_switch_risk = aux_predictions.get("switch_regret")
        label_switch_risk = aux_labels.get("switch_risk")
        if (float(self.weights["switch_risk"]) <= 0.0 and not self.legacy_full_aux) or pred_switch_risk is None:
            loss_switch_risk = zero
            if pred_switch_risk is None:
                self._warn_if_weighted_prediction_missing("switch_risk", "switch_regret")
        elif label_switch_risk is not None:
            sr_mask = valid_mask
            loss_switch_risk = self._weighted_bce(pred_switch_risk, label_switch_risk, sr_mask)
        else:
            self._warn_if_supervised_label_missing("switch_risk")
            loss_switch_risk = pred_switch_risk.sum() * 0.0
        losses["switch_risk"] = loss_switch_risk

        # 11. signed switch advantage (Huber/SmoothL1).  Targets are normalized
        # to O(1) before reaching this loss.  Huber retains a quadratic basin
        # around the decision boundary while limiting the influence of noisy
        # one-step rollout outliers better than plain MSE.
        pred_switch_advantage = aux_predictions.get("switch_advantage")
        label_switch_advantage = aux_labels.get("switch_advantage")
        advantage_mask = None
        if (
            float(self.weights["switch_advantage"]) <= 0.0
            and not self.legacy_full_aux
        ) or pred_switch_advantage is None:
            loss_switch_advantage = zero
            if pred_switch_advantage is None:
                self._warn_if_weighted_prediction_missing(
                    "switch_advantage", "switch_advantage"
                )
        elif label_switch_advantage is not None:
            measured = aux_labels.get("switch_advantage_mask")
            if measured is not None:
                measured = measured.to(
                    device=pred_switch_advantage.device, dtype=torch.bool
                )
                advantage_mask = measured if valid_mask is None else (
                    valid_mask.to(device=pred_switch_advantage.device, dtype=torch.bool)
                    & measured
                )
            else:
                advantage_mask = valid_mask
            loss_switch_advantage = self._weighted_smooth_l1(
                pred_switch_advantage,
                label_switch_advantage,
                advantage_mask,
            )
        else:
            self._warn_if_supervised_label_missing("switch_advantage")
            loss_switch_advantage = pred_switch_advantage.sum() * 0.0

        loss_switch_advantage_rank = zero
        loss_switch_advantage_sign = zero
        rank_beta = float(self.weights.get("switch_advantage_rank_beta", 0.0))
        sign_beta = float(self.weights.get("switch_advantage_sign_beta", 0.0))
        if (
            pred_switch_advantage is not None
            and label_switch_advantage is not None
            and (rank_beta > 0.0 or sign_beta > 0.0)
            and (self.legacy_full_aux or float(self.weights["switch_advantage"]) > 0.0)
        ):
            scale = max(
                abs(float(self.weights.get("switch_advantage_scale", 1.0))),
                1.0e-8,
            )
            if rank_beta > 0.0:
                physical_min_diff = float(
                    self.weights.get("switch_advantage_rank_min_diff", 1.0e-4)
                )
                loss_switch_advantage_rank = _row_pairwise_rank_loss(
                    pred_switch_advantage,
                    label_switch_advantage,
                    advantage_mask,
                    min_diff=physical_min_diff / scale,
                )
                loss_switch_advantage = (
                    loss_switch_advantage
                    + rank_beta * loss_switch_advantage_rank
                )
            if sign_beta > 0.0:
                physical_tie_abs = float(
                    self.weights.get("switch_advantage_sign_tie_abs", 0.05)
                )
                sign_mask = label_switch_advantage.abs() >= physical_tie_abs / scale
                if advantage_mask is not None:
                    sign_mask = sign_mask & advantage_mask
                if bool(sign_mask.any()):
                    target_sign = torch.sign(label_switch_advantage[sign_mask])
                    loss_switch_advantage_sign = F.softplus(
                        -target_sign * pred_switch_advantage[sign_mask]
                    ).mean()
                else:
                    loss_switch_advantage_sign = pred_switch_advantage.sum() * 0.0
                loss_switch_advantage = (
                    loss_switch_advantage
                    + sign_beta * loss_switch_advantage_sign
                )
        losses["switch_advantage"] = loss_switch_advantage
        losses["switch_advantage_rank"] = loss_switch_advantage_rank
        losses["switch_advantage_sign"] = loss_switch_advantage_sign

        # 12. Teacher-score-free physical keep-versus-switch outcomes.  Five
        # signed channels are normalized only inside the loss, retaining metre,
        # square-metre, and probability units in every model output.  Rank and
        # sign terms are computed per channel; the scalar risk target is the
        # unit-free adverse-component fraction derived from those labels.
        pred_physical = aux_predictions.get("physical_switch_deltas")
        label_physical = aux_labels.get("physical_switch_deltas")
        physical_mask = aux_labels.get("physical_switch_mask")
        loss_physical_regression = zero
        loss_physical_rank = zero
        loss_physical_sign = zero
        loss_physical_risk = zero
        loss_physical_channel_risk = zero
        loss_physical_risk_regression = zero
        loss_physical_risk_mse = zero
        loss_physical_risk_rank = zero
        loss_physical = zero
        physical_active = self.legacy_full_aux or float(
            self.weights["physical_switch"]
        ) > 0.0
        if not physical_active or pred_physical is None:
            if pred_physical is None:
                self._warn_if_weighted_prediction_missing(
                    "physical_switch", "physical_switch_deltas"
                )
        elif label_physical is None or physical_mask is None:
            self._warn_if_supervised_label_missing("physical_switch")
            loss_physical = pred_physical.sum() * 0.0
        else:
            if pred_physical.dim() != 3 or pred_physical.size(-1) != 5:
                raise ValueError(
                    "physical_switch_deltas prediction must have shape [N, M, 5]"
                )
            if tuple(label_physical.shape) != tuple(pred_physical.shape):
                raise ValueError(
                    "physical switch prediction/label shape mismatch: "
                    f"{tuple(pred_physical.shape)} != {tuple(label_physical.shape)}"
                )
            typed_mask = physical_mask.to(
                device=pred_physical.device, dtype=torch.bool
            )
            if valid_mask is not None:
                typed_mask = typed_mask & valid_mask.to(
                    device=pred_physical.device, dtype=torch.bool
                )
            scales = pred_physical.new_tensor(
                [
                    max(
                        abs(
                            float(
                                self.weights.get(
                                    f"physical_switch_scale_{index}", 1.0
                                )
                            )
                        ),
                        1.0e-8,
                    )
                    for index in range(5)
                ]
            ).view(1, 1, -1)
            typed_label = label_physical.to(
                device=pred_physical.device, dtype=pred_physical.dtype
            )
            loss_physical_regression = self._weighted_smooth_l1(
                pred_physical / scales,
                typed_label / scales,
                typed_mask,
            )

            rank_losses = []
            rank_beta = float(self.weights.get("physical_switch_rank_beta", 0.0))
            if rank_beta > 0.0:
                for component in range(5):
                    rank_losses.append(
                        _row_pairwise_rank_loss(
                            pred_physical[..., component] / scales[..., component],
                            typed_label[..., component] / scales[..., component],
                            typed_mask,
                            min_diff=float(
                                self.weights.get(
                                    f"physical_switch_min_diff_{component}",
                                    1.0e-4,
                                )
                            )
                            / float(scales[..., component].item()),
                        )
                    )
            if rank_losses:
                loss_physical_rank = torch.stack(rank_losses).mean()

            sign_beta = float(self.weights.get("physical_switch_sign_beta", 0.0))
            if sign_beta > 0.0:
                thresholds = pred_physical.new_tensor(
                    [
                        float(
                            self.weights.get(
                                f"physical_switch_min_diff_{component}",
                                1.0e-4,
                            )
                        )
                        for component in range(5)
                    ]
                ).view(1, 1, -1)
                sign_mask = typed_mask.unsqueeze(-1) & (
                    typed_label.abs() >= thresholds
                )
                if bool(sign_mask.any()):
                    target_sign = torch.sign(typed_label[sign_mask])
                    normalized_prediction = (pred_physical / scales)[sign_mask]
                    loss_physical_sign = F.softplus(
                        -target_sign * normalized_prediction
                    ).mean()

            risk_logits = aux_predictions.get("physical_switch_risk_logits")
            risk_prediction = aux_predictions.get("physical_switch_risk")
            risk_target = aux_labels.get("physical_switch_risk")
            risk_mask = aux_labels.get("physical_switch_required_mask")
            risk_beta = float(self.weights.get("physical_switch_risk_beta", 1.0))
            if risk_beta > 0.0:
                if risk_logits is None:
                    self._warn_if_weighted_prediction_missing(
                        "physical_switch", "physical_switch_risk_logits"
                    )
                elif risk_target is None or risk_mask is None:
                    self._warn_if_supervised_label_missing("physical_switch")
                else:
                    typed_risk_mask = risk_mask.to(
                        device=risk_logits.device, dtype=torch.bool
                    ) & typed_mask.to(device=risk_logits.device)
                    loss_physical_risk = self._weighted_bce(
                        risk_logits,
                        risk_target.to(
                            device=risk_logits.device, dtype=risk_logits.dtype
                        ),
                        typed_risk_mask,
                    )
            channel_risk_beta = float(
                self.weights.get("physical_switch_channel_risk_beta", 0.0)
            )
            adverse_logits = aux_predictions.get(
                "physical_switch_adverse_logits"
            )
            if channel_risk_beta > 0.0:
                if adverse_logits is None:
                    self._warn_if_weighted_prediction_missing(
                        "physical_switch", "physical_switch_adverse_logits"
                    )
                elif risk_mask is None:
                    self._warn_if_supervised_label_missing("physical_switch")
                else:
                    if tuple(adverse_logits.shape) != tuple(typed_label.shape):
                        raise ValueError(
                            "physical switch adverse logits must match component "
                            f"labels: {tuple(adverse_logits.shape)} != "
                            f"{tuple(typed_label.shape)}"
                        )
                    typed_risk_mask = risk_mask.to(
                        device=adverse_logits.device, dtype=torch.bool
                    ) & typed_mask.to(device=adverse_logits.device)
                    thresholds = adverse_logits.new_tensor(
                        [
                            float(
                                self.weights.get(
                                    f"physical_switch_min_diff_{component}",
                                    1.0e-4,
                                )
                            )
                            for component in range(5)
                        ]
                    ).view(1, 1, -1)
                    favorable_sign = adverse_logits.new_tensor(
                        [1.0, -1.0, -1.0, 1.0, -1.0]
                    ).view(1, 1, -1)
                    adverse_target = (
                        typed_label.to(
                            device=adverse_logits.device,
                            dtype=adverse_logits.dtype,
                        )
                        * favorable_sign
                        < -thresholds
                    ).to(dtype=adverse_logits.dtype)
                    loss_physical_channel_risk = self._weighted_bce(
                        adverse_logits,
                        adverse_target,
                        typed_risk_mask,
                    )
            risk_regression_beta = float(
                self.weights.get("physical_switch_risk_regression_beta", 0.0)
            )
            risk_mse_beta = float(
                self.weights.get("physical_switch_risk_mse_beta", 0.0)
            )
            risk_rank_beta = float(
                self.weights.get("physical_switch_risk_rank_beta", 0.0)
            )
            if any(
                beta > 0.0
                for beta in (risk_regression_beta, risk_mse_beta, risk_rank_beta)
            ):
                if risk_prediction is None:
                    self._warn_if_weighted_prediction_missing(
                        "physical_switch", "physical_switch_risk"
                    )
                elif risk_target is None or risk_mask is None:
                    self._warn_if_supervised_label_missing("physical_switch")
                else:
                    typed_risk_mask = risk_mask.to(
                        device=risk_prediction.device, dtype=torch.bool
                    ) & typed_mask.to(device=risk_prediction.device)
                    typed_risk_target = risk_target.to(
                        device=risk_prediction.device,
                        dtype=risk_prediction.dtype,
                    )
                    if risk_regression_beta > 0.0:
                        loss_physical_risk_regression = self._weighted_smooth_l1(
                            risk_prediction,
                            typed_risk_target,
                            typed_risk_mask,
                        )
                    if risk_mse_beta > 0.0:
                        loss_physical_risk_mse = self._weighted_mse(
                            risk_prediction,
                            typed_risk_target,
                            typed_risk_mask,
                        )
                    if risk_rank_beta > 0.0:
                        loss_physical_risk_rank = _row_pairwise_rank_loss(
                            risk_prediction,
                            typed_risk_target,
                            typed_risk_mask,
                            min_diff=float(
                                self.weights.get(
                                    "physical_switch_risk_rank_min_diff",
                                    0.19,
                                )
                            ),
                        )
            loss_physical = (
                loss_physical_regression
                + rank_beta * loss_physical_rank
                + sign_beta * loss_physical_sign
                + risk_beta * loss_physical_risk
                + channel_risk_beta * loss_physical_channel_risk
                + risk_regression_beta * loss_physical_risk_regression
                + risk_mse_beta * loss_physical_risk_mse
                + risk_rank_beta * loss_physical_risk_rank
            )
        losses["physical_switch"] = loss_physical
        losses["physical_switch_regression"] = loss_physical_regression
        losses["physical_switch_rank"] = loss_physical_rank
        losses["physical_switch_sign"] = loss_physical_sign
        losses["physical_switch_risk"] = loss_physical_risk
        losses["physical_switch_channel_risk"] = loss_physical_channel_risk
        losses["physical_switch_risk_regression"] = (
            loss_physical_risk_regression
        )
        losses["physical_switch_risk_mse"] = loss_physical_risk_mse
        losses["physical_switch_risk_rank"] = loss_physical_risk_rank

        # 13. future_executed_path_length (SmoothL1) - encourages shorter paths
        loss_path_len = zero
        loss_path_len_rank = zero
        loss_travel_residual_l2 = zero
        pred_path_len = aux_predictions.get("future_executed_path_length")
        label_path_len = aux_labels.get("future_executed_path_length")
        path_mask = valid_mask
        path_measured = aux_labels.get("future_executed_path_length_mask")
        if path_measured is not None:
            path_measured = path_measured.to(dtype=torch.bool)
            path_mask = path_measured if valid_mask is None else (
                valid_mask.to(device=path_measured.device, dtype=torch.bool)
                & path_measured
            )
        if (float(self.weights["path_length"]) <= 0.0 and not self.legacy_full_aux) or pred_path_len is None:
            if pred_path_len is None:
                self._warn_if_weighted_prediction_missing("path_length", "future_executed_path_length")
        elif label_path_len is not None:
            scale = max(
                abs(float(self.weights.get("travel_cost_scale_m", 1.0))),
                1.0e-8,
            )
            typed_label = label_path_len.to(dtype=pred_path_len.dtype)
            residual_target = aux_labels.get("travel_cost_residual_target_m")
            if residual_target is not None:
                # New v1 labels supervise the learned correction directly;
                # ranking/metrics still use the reconstructed final cost.
                residual = aux_predictions.get("travel_cost_residual_m")
                if residual is None:
                    raise KeyError(
                        "travel_cost_residual_target_m requires "
                        "travel_cost_residual_m prediction"
                    )
                residual_target = residual_target.to(
                    device=residual.device, dtype=residual.dtype
                )
                loss_path_len = self._weighted_smooth_l1(
                    residual / scale,
                    residual_target / scale,
                    path_mask,
                )
            else:
                loss_path_len = self._weighted_smooth_l1(
                    pred_path_len / scale,
                    typed_label / scale,
                    path_mask,
                )
            rank_beta = float(self.weights.get("travel_cost_rank_beta", 0.0))
            if rank_beta > 0.0:
                loss_path_len_rank = _row_pairwise_rank_loss(
                    pred_path_len,
                    typed_label,
                    path_mask,
                    min_diff=float(
                        self.weights.get("travel_cost_rank_min_diff_m", 0.05)
                    ),
                )
                loss_path_len = loss_path_len + rank_beta * loss_path_len_rank
            residual_l2_beta = float(
                self.weights.get("travel_residual_l2_beta", 0.0)
            )
            if not math.isfinite(residual_l2_beta) or residual_l2_beta < 0.0:
                raise ValueError(
                    "travel_residual_l2_beta must be finite and non-negative"
                )
            residual = aux_predictions.get("travel_cost_residual_m")
            if residual_l2_beta > 0.0:
                if residual is None:
                    raise KeyError(
                        "travel_residual_l2_beta requires travel_cost_residual_m"
                    )
                loss_travel_residual_l2 = self._weighted_mse(
                    residual / scale,
                    torch.zeros_like(residual),
                    path_mask,
                )
                loss_path_len = (
                    loss_path_len
                    + residual_l2_beta * loss_travel_residual_l2
                )
        else:
            self._warn_if_supervised_label_missing("path_length")
        losses["path_length"] = loss_path_len
        losses["path_length_rank"] = loss_path_len_rank
        losses["travel_residual_l2"] = loss_travel_residual_l2

        # remaining_distance (SmoothL1) - distance left to the target after the
        # one-step rollout; complements path_length (distance actually moved).
        pred_remaining = aux_predictions.get("remaining_distance")
        label_remaining = aux_labels.get("remaining_distance")
        if (float(self.weights["remaining"]) <= 0.0 and not self.legacy_full_aux) or pred_remaining is None:
            loss_remaining = zero
            if pred_remaining is None:
                self._warn_if_weighted_prediction_missing("remaining", "remaining_distance")
        elif label_remaining is not None:
            loss_remaining = self._weighted_smooth_l1(pred_remaining, label_remaining, valid_mask)
        else:
            loss_remaining = pred_remaining.sum() * 0.0
            self._warn_if_supervised_label_missing("remaining")
        losses["remaining"] = loss_remaining

        # Total weighted sum
        total = (
            self.weights["event"] * losses["event"]
            + self.weights["opportunity"] * losses["opportunity"]
            + self.weights["valid"] * losses["valid"]
            + self.weights["energy"] * losses["energy"]
            + self.weights["compute"] * losses["compute"]
            + self.weights["comm"] * losses["comm"]
            + self.weights["before_arrival_margin"] * losses["before_arrival_margin"]
            + losses["after_arrival_margin"]
            + self.weights["switch_regret"] * losses["switch_regret"]
            + self.weights["switch_risk"] * losses["switch_risk"]
            + self.weights["path_length"] * losses["path_length"]
            + self.weights["remaining"] * losses["remaining"]
        )
        # Keep the historical summation expression untouched while the new
        # default-off term is disabled.
        if float(self.weights["switch_advantage"]) > 0.0:
            total = total + self.weights["switch_advantage"] * losses["switch_advantage"]
        if float(self.weights["physical_switch"]) > 0.0:
            total = total + self.weights["physical_switch"] * losses[
                "physical_switch"
            ]
        losses["total"] = total

        return losses

    def _exploration_weight(
        self,
        valid_mask: Optional[torch.Tensor],
        distance_norm: Optional[torch.Tensor],
        label: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-pair weight with far-zero downweighting.

        For far pairs (distance > threshold) with label=0,
        weight = far_zero_weight (0.1) instead of 1.0.
        """
        weight = torch.ones_like(label)
        if distance_norm is not None:
            far = distance_norm > self.far_distance_threshold
            zero_event = (label == 0)
            far_zero = far & zero_event
            weight = torch.where(far_zero, torch.full_like(weight, self.far_zero_weight), weight)
        return weight

    def _weighted_bce(
        self,
        pred: torch.Tensor,
        label: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Weighted binary cross-entropy."""
        if valid_mask is not None:
            pred = pred[valid_mask]
            label = label[valid_mask]
            if sample_weight is not None:
                sample_weight = sample_weight[valid_mask]
        if pred.numel() == 0:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        loss = F.binary_cross_entropy_with_logits(pred, label, reduction="none")
        if sample_weight is not None:
            return (loss * sample_weight).mean()
        return loss.mean()

    def _weighted_smooth_l1(
        self,
        pred: torch.Tensor,
        label: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Weighted SmoothL1 loss."""
        if valid_mask is not None:
            pred = pred[valid_mask]
            label = label[valid_mask]
            if sample_weight is not None:
                sample_weight = sample_weight[valid_mask]
        if pred.numel() == 0:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        loss = F.smooth_l1_loss(pred, label, reduction="none")
        if sample_weight is not None:
            return (loss * sample_weight).mean()
        return loss.mean()

    def _weighted_mse(
        self,
        pred: torch.Tensor,
        label: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Weighted MSE used only by explicitly enabled physical refinements."""
        if valid_mask is not None:
            pred = pred[valid_mask]
            label = label[valid_mask]
            if sample_weight is not None:
                sample_weight = sample_weight[valid_mask]
        if pred.numel() == 0:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        loss = (pred - label).square()
        if sample_weight is not None:
            return (loss * sample_weight).mean()
        return loss.mean()


class V22Phase1Loss(nn.Module):
    """Combined v2.2 Phase 1 loss: rule-score KL + auxiliary losses.

    L_total = λ_rule_score · L_rule_score + λ_aux · L_aux
            + λ_score_kl · L_score_kl + λ_score_ce · L_score_ce

    The two optional score terms supervise the decision head ``scores`` against
    an expert teacher (``teacher_scores`` / ``teacher_assignment`` carried in the
    offline samples). They are inert unless both a positive weight and the
    matching teacher tensor are provided, so opportunity-only training is
    unaffected.
    """

    def __init__(
        self,
        lambda_rule_score: float = 0.1,
        lambda_aux: float = 1.0,
        tau_student: float = 1.0,
        tau_rule: float = 3.0,
        aux_weights: Optional[Dict[str, float]] = None,
        far_distance_threshold: float = 0.7,
        far_zero_weight: float = 0.1,
        opportunity_mode: str = "hurdle",
        energy_label_transform: str = "none",
        comm_mode: str = "regression",
        comm_bce_threshold: float = 0.1,
        opportunity_label_scale: float = 1.0,
        opportunity_target_transform: str = "none",
        lambda_score_kl: float = 0.0,
        lambda_score_ce: float = 0.0,
        teacher_temperature: float = 2.0,
        lambda_sinkhorn_assign: float = 0.0,
        sinkhorn_tau: float = 0.1,
        sinkhorn_iters: int = 20,
        lambda_score_rank: float = 0.0,
        score_rank_eps: float = 0.05,
        score_rank_margin: float = 0.0,
        lambda_outcome_score_benefit: float = 0.0,
        outcome_score_benefit_margin: float = 0.01,
        outcome_score_benefit_pair_weight: float = 1.0,
        outcome_score_benefit_assignment_weight: float = 1.0,
        outcome_score_benefit_team_utility_weight: float = 0.0,
        outcome_score_benefit_sinkhorn_tau: float = 0.1,
        outcome_score_benefit_sinkhorn_iters: int = 20,
        outcome_score_contribution_distillation_weight: float = 0.0,
        outcome_score_contribution_distillation_normalization: str = "none",
        outcome_score_contribution_distillation_scale_floor: float = 0.05,
        outcome_score_reliability_calibration_weight: float = 0.0,
        outcome_score_reliability_calibration_target_mode: str = (
            "binary_non_harmful"
        ),
        outcome_score_reliability_calibration_log_space: bool = False,
        outcome_score_reliability_calibration_nonunit_weight: float = 1.0,
        outcome_score_base_residual_distillation_weight: float = 0.0,
        outcome_score_benefit_detach_counterfactual: bool = True,
        score_ce_gap_scale: float = 0.0,
        score_ce_gap_min_weight: float = 0.0,
        score_supervision_gap_scale: float = 0.0,
        score_supervision_gap_floor: float = 0.0,
        score_supervision_gap_min_weight: float = 0.0,
        lambda_structured_match: float = 0.0,
        lambda_active_private: float = 0.0,
        teacher_global_center: float = 0.0,
        teacher_global_scale: float = 1.0,
        legacy_full_aux: bool = False,
    ):
        super().__init__()
        self.lambda_rule_score = lambda_rule_score
        self.lambda_aux = lambda_aux
        self.lambda_score_kl = lambda_score_kl
        self.lambda_score_ce = lambda_score_ce
        self.teacher_temperature = float(max(teacher_temperature, 1e-6))
        # Optional differentiable-assignment (Sinkhorn) term. Default 0 keeps the
        # total loss bit-exact with the pre-Sinkhorn code for every existing arm.
        self.lambda_sinkhorn_assign = float(lambda_sinkhorn_assign)
        self.sinkhorn_tau = float(sinkhorn_tau)
        self.sinkhorn_iters = int(sinkhorn_iters)
        # Optional eps-gated pairwise ranking term on the score head. Only
        # teacher pairs separated by more than score_rank_eps are supervised,
        # so near-ties emit zero gradient instead of pulling the student toward
        # uniform. Default 0 keeps the total bit-exact for every existing arm.
        self.lambda_score_rank = float(lambda_score_rank)
        self.score_rank_eps = float(score_rank_eps)
        self.score_rank_margin = float(score_rank_margin)
        self.lambda_outcome_score_benefit = float(
            lambda_outcome_score_benefit
        )
        self.outcome_score_benefit_margin = float(
            outcome_score_benefit_margin
        )
        self.outcome_score_benefit_pair_weight = float(
            outcome_score_benefit_pair_weight
        )
        self.outcome_score_benefit_assignment_weight = float(
            outcome_score_benefit_assignment_weight
        )
        self.outcome_score_benefit_team_utility_weight = float(
            outcome_score_benefit_team_utility_weight
        )
        self.outcome_score_benefit_sinkhorn_tau = float(
            outcome_score_benefit_sinkhorn_tau
        )
        self.outcome_score_benefit_sinkhorn_iters = int(
            outcome_score_benefit_sinkhorn_iters
        )
        self.outcome_score_contribution_distillation_weight = float(
            outcome_score_contribution_distillation_weight
        )
        self.outcome_score_contribution_distillation_normalization = str(
            outcome_score_contribution_distillation_normalization
        ).strip().lower()
        self.outcome_score_contribution_distillation_scale_floor = float(
            outcome_score_contribution_distillation_scale_floor
        )
        self.outcome_score_reliability_calibration_weight = float(
            outcome_score_reliability_calibration_weight
        )
        self.outcome_score_reliability_calibration_target_mode = str(
            outcome_score_reliability_calibration_target_mode
        ).strip().lower()
        self.outcome_score_reliability_calibration_log_space = bool(
            outcome_score_reliability_calibration_log_space
        )
        self.outcome_score_reliability_calibration_nonunit_weight = float(
            outcome_score_reliability_calibration_nonunit_weight
        )
        self.outcome_score_base_residual_distillation_weight = float(
            outcome_score_base_residual_distillation_weight
        )
        self.outcome_score_benefit_detach_counterfactual = bool(
            outcome_score_benefit_detach_counterfactual
        )
        benefit_scalars = {
            "lambda_outcome_score_benefit": self.lambda_outcome_score_benefit,
            "outcome_score_benefit_margin": self.outcome_score_benefit_margin,
            "outcome_score_benefit_pair_weight": (
                self.outcome_score_benefit_pair_weight
            ),
            "outcome_score_benefit_assignment_weight": (
                self.outcome_score_benefit_assignment_weight
            ),
            "outcome_score_benefit_team_utility_weight": (
                self.outcome_score_benefit_team_utility_weight
            ),
            "outcome_score_benefit_sinkhorn_tau": (
                self.outcome_score_benefit_sinkhorn_tau
            ),
            "outcome_score_contribution_distillation_weight": (
                self.outcome_score_contribution_distillation_weight
            ),
            "outcome_score_contribution_distillation_scale_floor": (
                self.outcome_score_contribution_distillation_scale_floor
            ),
            "outcome_score_reliability_calibration_weight": (
                self.outcome_score_reliability_calibration_weight
            ),
            "outcome_score_reliability_calibration_nonunit_weight": (
                self.outcome_score_reliability_calibration_nonunit_weight
            ),
            "outcome_score_base_residual_distillation_weight": (
                self.outcome_score_base_residual_distillation_weight
            ),
        }
        if not all(math.isfinite(value) for value in benefit_scalars.values()):
            raise ValueError("outcome score benefit settings must be finite")
        if self.lambda_outcome_score_benefit < 0.0:
            raise ValueError("lambda_outcome_score_benefit must be non-negative")
        if self.outcome_score_contribution_distillation_weight < 0.0:
            raise ValueError(
                "outcome score contribution distillation weight must be "
                "non-negative"
            )
        if self.outcome_score_reliability_calibration_weight < 0.0:
            raise ValueError(
                "outcome score reliability calibration weight must be "
                "non-negative"
            )
        if self.outcome_score_reliability_calibration_nonunit_weight < 1.0:
            raise ValueError(
                "outcome score reliability non-unit weight must be at least one"
            )
        if self.outcome_score_reliability_calibration_target_mode not in {
            "binary_non_harmful",
            "hard_hungarian_oracle_scale",
            "joint_discrete_common_mode",
        }:
            raise ValueError(
                "outcome score reliability calibration target mode is invalid"
            )
        if self.outcome_score_reliability_calibration_target_mode == (
            "joint_discrete_common_mode"
        ) and (
            self.outcome_score_reliability_calibration_weight <= 0.0
            or self.outcome_score_reliability_calibration_log_space
        ):
            raise ValueError(
                "joint discrete common-mode requires positive classification "
                "weight and forbids log-space regression"
            )
        if self.outcome_score_base_residual_distillation_weight < 0.0:
            raise ValueError(
                "outcome score base residual distillation weight must be "
                "non-negative"
            )
        if self.outcome_score_contribution_distillation_normalization not in {
            "none",
            "target_max_abs",
        }:
            raise ValueError(
                "outcome score contribution distillation normalization must "
                "be none or target_max_abs"
            )
        if self.outcome_score_contribution_distillation_scale_floor <= 0.0:
            raise ValueError(
                "outcome score contribution distillation scale floor must be "
                "positive"
            )
        if self.outcome_score_benefit_margin <= 0.0:
            raise ValueError("outcome_score_benefit_margin must be positive")
        if (
            self.outcome_score_benefit_pair_weight < 0.0
            or self.outcome_score_benefit_assignment_weight < 0.0
            or self.outcome_score_benefit_team_utility_weight < 0.0
        ):
            raise ValueError(
                "outcome score benefit component weights must be non-negative"
            )
        soft_benefit_weight = (
            self.outcome_score_benefit_pair_weight
            + self.outcome_score_benefit_assignment_weight
            + self.outcome_score_benefit_team_utility_weight
        )
        non_soft_benefit_weight = (
            self.outcome_score_contribution_distillation_weight
            + self.outcome_score_reliability_calibration_weight
            + self.outcome_score_base_residual_distillation_weight
        )
        if (
            self.lambda_outcome_score_benefit > 0.0
            and soft_benefit_weight <= 0.0
            and non_soft_benefit_weight <= 0.0
        ):
            raise ValueError(
                "enabled outcome score benefit requires a positive soft "
                "component or hard/distillation objective weight"
            )
        if (
            self.outcome_score_benefit_sinkhorn_tau <= 0.0
            or self.outcome_score_benefit_sinkhorn_iters <= 0
        ):
            raise ValueError("outcome score benefit Sinkhorn settings must be positive")
        self.score_ce_gap_scale = max(float(score_ce_gap_scale), 0.0)
        self.score_ce_gap_min_weight = min(max(float(score_ce_gap_min_weight), 0.0), 1.0)
        self.score_supervision_gap_scale = float(score_supervision_gap_scale)
        self.score_supervision_gap_floor = float(score_supervision_gap_floor)
        self.score_supervision_gap_min_weight = float(
            score_supervision_gap_min_weight
        )
        if (
            not math.isfinite(self.score_supervision_gap_scale)
            or self.score_supervision_gap_scale < 0.0
        ):
            raise ValueError(
                "score_supervision_gap_scale must be finite and non-negative"
            )
        if (
            not math.isfinite(self.score_supervision_gap_floor)
            or self.score_supervision_gap_floor < 0.0
        ):
            raise ValueError(
                "score_supervision_gap_floor must be finite and non-negative"
            )
        if (
            not math.isfinite(self.score_supervision_gap_min_weight)
            or not 0.0 <= self.score_supervision_gap_min_weight <= 1.0
        ):
            raise ValueError(
                "score_supervision_gap_min_weight must be finite in [0,1]"
            )
        if self.score_supervision_gap_scale == 0.0 and (
            self.score_supervision_gap_floor != 0.0
            or self.score_supervision_gap_min_weight != 0.0
        ):
            raise ValueError(
                "score supervision gap floor/min_weight require a positive scale"
            )
        if (
            self.score_supervision_gap_scale > 0.0
            and self.score_ce_gap_scale > 0.0
        ):
            raise ValueError(
                "legacy score_ce_gap_scale and unified "
                "score_supervision_gap_scale cannot both be enabled"
            )
        self.lambda_structured_match = float(lambda_structured_match)
        self.lambda_active_private = float(lambda_active_private)
        self.teacher_global_center = float(teacher_global_center)
        self.teacher_global_scale = float(teacher_global_scale)
        if not torch.isfinite(torch.tensor(self.teacher_global_center)):
            raise ValueError("teacher_global_center must be finite")
        if not torch.isfinite(torch.tensor(self.teacher_global_scale)) or self.teacher_global_scale <= 0.0:
            raise ValueError("teacher_global_scale must be finite and positive")

        self.rule_score_loss = RuleScoreKLLoss(
            tau_student=tau_student,
            tau_rule=tau_rule,
        )
        self.aux_loss = V22AuxiliaryLoss(
            weights=aux_weights,
            far_distance_threshold=far_distance_threshold,
            far_zero_weight=far_zero_weight,
            opportunity_mode=opportunity_mode,
            energy_label_transform=energy_label_transform,
            comm_mode=comm_mode,
            comm_bce_threshold=comm_bce_threshold,
            opportunity_label_scale=opportunity_label_scale,
            opportunity_target_transform=opportunity_target_transform,
            legacy_full_aux=legacy_full_aux,
        )

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        rule_score: torch.Tensor,
        aux_labels: Dict[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
        distance_norm: Optional[torch.Tensor] = None,
        teacher_scores: Optional[torch.Tensor] = None,
        teacher_assignment: Optional[torch.Tensor] = None,
        score_valid_mask: Optional[torch.Tensor] = None,
        pair_label_mask: Optional[torch.Tensor] = None,
        rank_pair_indices: Optional[torch.Tensor] = None,
        rank_noise_halfwidth: Optional[torch.Tensor] = None,
        rank_pair_mask: Optional[torch.Tensor] = None,
        structured_row_weights: Optional[torch.Tensor] = None,
        teacher_consequence_contributions: Optional[
            Mapping[str, torch.Tensor]
        ] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute total v2.2 Phase 1 loss.

        Args:
            predictions: model output dict with 'scores', 'aux_predictions'
            rule_score: [N, M] normalized rule-score (from compute_rule_score)
            aux_labels: ground truth dict with 6 auxiliary labels
            valid_mask: [N, M] bool
            distance_norm: [N, M] normalized distance for far-zero downweighting
            teacher_scores: [N, M] expert/teacher score logits for KL imitation
            teacher_assignment: [N] expert per-robot frontier index for row CE
                (use -1 for robots the teacher left unassigned)

        Returns:
            dict with all loss components and total
        """
        # Rule-score KL loss
        active_scores = predictions["scores"]
        pair_mask = pair_label_mask if pair_label_mask is not None else valid_mask
        l_rule = self.rule_score_loss(
            active_scores,
            rule_score,
            valid_mask=pair_mask,
        )

        # Auxiliary losses
        aux_prediction_dict = predictions.get("aux_predictions") if isinstance(predictions, dict) else None
        if aux_prediction_dict is None:
            aux_prediction_dict = predictions
        aux_losses = self.aux_loss(
            aux_prediction_dict,
            aux_labels,
            valid_mask=pair_mask,
            distance_norm=distance_norm,
            zero_reference=active_scores,
        )

        # Expert score supervision (optional): imitate a planner/oracle teacher.
        scores = _decision_scores_with_private(
            active_scores,
            predictions.get("private_scores") if isinstance(predictions, dict) else None,
        )
        if score_valid_mask is not None:
            score_mask = score_valid_mask.to(device=scores.device, dtype=torch.bool)
        elif valid_mask is not None:
            score_mask = valid_mask.to(device=scores.device, dtype=torch.bool)
        else:
            score_mask = torch.ones_like(scores, dtype=torch.bool)
        if score_mask.shape != scores.shape:
            raise ValueError(
                f"score_valid_mask shape {tuple(score_mask.shape)} != decision score "
                f"shape {tuple(scores.shape)}"
            )

        if teacher_scores is not None:
            teacher_scores = teacher_scores.to(device=scores.device, dtype=scores.dtype)
            if teacher_scores.shape != scores.shape:
                raise ValueError("teacher_scores must match the full decision matrix")
            normalized_teacher = (
                teacher_scores - self.teacher_global_center
            ) / self.teacher_global_scale
        else:
            normalized_teacher = None

        supervision_row_weights: Optional[torch.Tensor] = None
        if self.score_supervision_gap_scale > 0.0:
            if normalized_teacher is None:
                raise ValueError(
                    "enabled score supervision gap gate requires teacher_scores"
                )
            supervision_row_weights = _score_supervision_gap_row_weights(
                normalized_teacher,
                score_mask,
                gap_scale=self.score_supervision_gap_scale,
                gap_floor=self.score_supervision_gap_floor,
                min_weight=self.score_supervision_gap_min_weight,
            )
            multi_candidate_rows = score_mask.sum(dim=-1) >= 2
            if bool(multi_candidate_rows.any()):
                score_supervision_row_weight_mean = supervision_row_weights[
                    multi_candidate_rows
                ].mean()
            else:
                score_supervision_row_weight_mean = scores.new_tensor(0.0)
            score_supervision_active_rows = (
                supervision_row_weights > 0.0
            ).sum().to(dtype=scores.dtype)
        else:
            score_supervision_row_weight_mean = scores.new_tensor(0.0)
            score_supervision_active_rows = scores.new_tensor(0.0)

        if normalized_teacher is not None:
            if supervision_row_weights is None:
                l_score_kl = _masked_temperature_kl(
                    scores,
                    normalized_teacher,
                    score_mask,
                    self.teacher_temperature,
                )
            else:
                l_score_kl = _row_weighted_temperature_kl(
                    scores,
                    normalized_teacher,
                    score_mask,
                    self.teacher_temperature,
                    supervision_row_weights,
                )
        else:
            l_score_kl = active_scores.sum() * 0.0

        if teacher_assignment is not None:
            assignments = teacher_assignment.to(
                device=scores.device, dtype=torch.long
            ).reshape(-1)
            if assignments.shape != (scores.shape[0],):
                raise ValueError("teacher_assignment must have shape [N]")
            if scores.shape[1] == 0:
                valid_assignment_rows = torch.zeros_like(assignments, dtype=torch.bool)
            else:
                rows = torch.arange(scores.shape[0], device=scores.device)
                clamped = assignments.clamp(min=0, max=scores.shape[1] - 1)
                valid_assignment_rows = (
                    (assignments >= 0)
                    & (assignments < scores.shape[1])
                    & score_mask[rows, clamped]
                )
            if not bool(valid_assignment_rows.any()):
                l_score_ce = _finite_zero(scores)
                score_ce_row_weight_mean = scores.new_tensor(0.0)
            elif supervision_row_weights is not None:
                l_score_ce, score_ce_row_weight_mean = (
                    _row_ce_with_absolute_weights(
                        scores,
                        assignments,
                        score_mask,
                        supervision_row_weights,
                    )
                )
            elif self.score_ce_gap_scale > 0.0 and normalized_teacher is not None:
                l_score_ce, score_ce_row_weight_mean = _gap_weighted_row_ce(
                    scores,
                    assignments,
                    score_mask,
                    normalized_teacher,
                    gap_scale=self.score_ce_gap_scale,
                    min_weight=self.score_ce_gap_min_weight,
                )
            else:
                l_score_ce = _row_ce_with_mask(scores, assignments, score_mask)
                score_ce_row_weight_mean = scores.new_tensor(1.0)
        else:
            l_score_ce = active_scores.sum() * 0.0
            score_ce_row_weight_mean = scores.new_tensor(0.0)

        # Optional eps-gated pairwise ranking loss on the score head: only
        # teacher pairs with a gap above score_rank_eps are supervised, so
        # near-ties contribute zero gradient instead of pulling the student
        # toward the near-uniform softened-KL target.
        if self.lambda_score_rank > 0.0 and normalized_teacher is not None:
            if (
                rank_pair_indices is not None
                or rank_noise_halfwidth is not None
                or rank_pair_mask is not None
            ):
                if (
                    rank_pair_indices is None
                    or rank_noise_halfwidth is None
                    or rank_pair_mask is None
                ):
                    raise ValueError("all pair-specific rank tensors are required together")
                l_score_rank = _sparse_pairwise_rank_loss(
                    scores,
                    normalized_teacher,
                    rank_pair_indices,
                    rank_noise_halfwidth,
                    rank_pair_mask,
                    margin=self.score_rank_margin,
                )
            else:
                l_score_rank = _row_pairwise_rank_loss(
                    scores,
                    normalized_teacher,
                    score_mask,
                    min_diff=self.score_rank_eps,
                    margin=self.score_rank_margin,
                )
        else:
            l_score_rank = active_scores.sum() * 0.0

        if self.lambda_structured_match > 0.0:
            if teacher_assignment is None:
                raise ValueError("structured match requires teacher_assignment")
            effective_structured_row_weights = structured_row_weights
            if supervision_row_weights is not None:
                if structured_row_weights is None:
                    effective_structured_row_weights = supervision_row_weights
                else:
                    supplied_structured_weights = torch.as_tensor(
                        structured_row_weights,
                        device=scores.device,
                        dtype=scores.dtype,
                    ).reshape(-1)
                    if supplied_structured_weights.shape != (
                        scores.shape[0],
                    ):
                        raise ValueError(
                            "structured_row_weights must have shape [N]"
                        )
                    effective_structured_row_weights = (
                        supplied_structured_weights * supervision_row_weights
                    )
            l_structured = _structured_hamming_margin_loss(
                scores,
                teacher_assignment,
                score_mask,
                row_weights=effective_structured_row_weights,
                weight_score_terms=supervision_row_weights is not None,
            )
        else:
            l_structured = active_scores.sum() * 0.0

        if self.lambda_active_private > 0.0:
            if normalized_teacher is None or scores.shape[1] == active_scores.shape[1]:
                raise ValueError(
                    "active-private loss requires private_scores and full teacher_scores"
                )
            l_active_private = _active_private_contrast_loss(
                scores,
                normalized_teacher,
                score_mask,
                active_column_count=int(active_scores.shape[1]),
                noise_epsilon=self.score_rank_eps,
            )
        else:
            l_active_private = active_scores.sum() * 0.0

        # Optional differentiable Sinkhorn assignment loss: unlike per-row CE, its
        # column normalization makes robots contending for one frontier suppress
        # each other in the gradient.
        if self.lambda_sinkhorn_assign > 0.0 and teacher_assignment is not None:
            l_sinkhorn = _sinkhorn_assign_loss(
                scores,
                teacher_assignment,
                score_mask,
                tau=self.sinkhorn_tau,
                iters=self.sinkhorn_iters,
            )
        else:
            # ``scores`` contains intentional -inf cross-private cells.  A
            # naive scores.sum()*0 is NaN even when Sinkhorn is disabled.
            l_sinkhorn = active_scores.sum() * 0.0

        if self.lambda_outcome_score_benefit > 0.0:
            if normalized_teacher is None or teacher_assignment is None:
                raise ValueError(
                    "enabled outcome score benefit requires teacher scores "
                    "and teacher assignment"
                )
            outcome_benefit = (
                outcome_score_leave_one_head_out_benefit_loss(
                    predictions,
                    normalized_teacher,
                    teacher_assignment,
                    score_mask,
                    rank_epsilon=self.score_rank_eps,
                    improvement_margin=self.outcome_score_benefit_margin,
                    pair_weight=self.outcome_score_benefit_pair_weight,
                    assignment_weight=(
                        self.outcome_score_benefit_assignment_weight
                    ),
                    team_utility_weight=(
                        self.outcome_score_benefit_team_utility_weight
                    ),
                    sinkhorn_tau=self.outcome_score_benefit_sinkhorn_tau,
                    sinkhorn_iters=self.outcome_score_benefit_sinkhorn_iters,
                    teacher_consequence_contributions=(
                        None
                        if teacher_consequence_contributions is None
                        else {
                            name: value.to(
                                device=scores.device, dtype=scores.dtype
                            )
                            / self.teacher_global_scale
                            for name, value in (
                                teacher_consequence_contributions.items()
                            )
                        }
                    ),
                    contribution_distillation_weight=(
                        self.outcome_score_contribution_distillation_weight
                    ),
                    contribution_distillation_normalization=(
                        self.outcome_score_contribution_distillation_normalization
                    ),
                    contribution_distillation_scale_floor=(
                        self.outcome_score_contribution_distillation_scale_floor
                    ),
                    reliability_calibration_weight=(
                        self.outcome_score_reliability_calibration_weight
                    ),
                    reliability_calibration_target_mode=(
                        self.outcome_score_reliability_calibration_target_mode
                    ),
                    reliability_calibration_log_space=(
                        self.outcome_score_reliability_calibration_log_space
                    ),
                    reliability_calibration_nonunit_weight=(
                        self.outcome_score_reliability_calibration_nonunit_weight
                    ),
                    base_residual_distillation_weight=(
                        self.outcome_score_base_residual_distillation_weight
                    ),
                    detach_counterfactual=(
                        self.outcome_score_benefit_detach_counterfactual
                    ),
                )
            )
            l_outcome_score_benefit = outcome_benefit["loss"]
        else:
            l_outcome_score_benefit = _finite_zero(active_scores)
            outcome_benefit = {
                "pair_support": l_outcome_score_benefit.detach(),
                "assignment_support": l_outcome_score_benefit.detach(),
            }

        total = (
            self.lambda_rule_score * l_rule
            + self.lambda_aux * aux_losses["total"]
            + self.lambda_score_kl * l_score_kl
            + self.lambda_score_ce * l_score_ce
        )
        # Added only when enabled so the total is bit-exact with the pre-Sinkhorn
        # code for every arm that leaves loss.sinkhorn_assign at 0.
        if self.lambda_sinkhorn_assign > 0.0:
            total = total + self.lambda_sinkhorn_assign * l_sinkhorn
        # Added only when enabled so the total is bit-exact with the pre-rank
        # code for every arm that leaves loss.lambda_score_rank at 0.
        if self.lambda_score_rank > 0.0:
            total = total + self.lambda_score_rank * l_score_rank
        if self.lambda_structured_match > 0.0:
            total = total + self.lambda_structured_match * l_structured
        if self.lambda_active_private > 0.0:
            total = total + self.lambda_active_private * l_active_private
        if self.lambda_outcome_score_benefit > 0.0:
            total = (
                total
                + self.lambda_outcome_score_benefit
                * l_outcome_score_benefit
            )
        # Build both optimization branches independently. Reconstructing the
        # decision branch as ``total - auxiliary`` leaves a zero-valued graph
        # path to auxiliary-only parameters. autograd then reports a zero
        # tensor instead of ``None`` and PCGrad misclassifies those parameters
        # as shared, applying the decision-relative norm cap to the heads it
        # was explicitly meant to leave untouched.
        decision_total = (
            self.lambda_rule_score * l_rule
            + self.lambda_score_kl * l_score_kl
            + self.lambda_score_ce * l_score_ce
        )
        if self.lambda_sinkhorn_assign > 0.0:
            decision_total = (
                decision_total
                + self.lambda_sinkhorn_assign * l_sinkhorn
            )
        if self.lambda_score_rank > 0.0:
            decision_total = (
                decision_total + self.lambda_score_rank * l_score_rank
            )
        if self.lambda_structured_match > 0.0:
            decision_total = (
                decision_total
                + self.lambda_structured_match * l_structured
            )
        if self.lambda_active_private > 0.0:
            decision_total = (
                decision_total
                + self.lambda_active_private * l_active_private
            )
        if self.lambda_outcome_score_benefit > 0.0:
            decision_total = (
                decision_total
                + self.lambda_outcome_score_benefit
                * l_outcome_score_benefit
            )
        auxiliary_total = self.lambda_aux * aux_losses["total"]

        return {
            "total": total,
            "decision_total": decision_total,
            "auxiliary_total": auxiliary_total,
            "rule_score_kl": l_rule,
            "score_kl": l_score_kl,
            "score_ce": l_score_ce,
            "score_ce_row_weight_mean": score_ce_row_weight_mean,
            "score_supervision_row_weight_mean": (
                score_supervision_row_weight_mean
            ),
            "score_supervision_active_rows": score_supervision_active_rows,
            "score_rank": l_score_rank,
            "structured_match": l_structured,
            "active_private": l_active_private,
            "sinkhorn_assign": l_sinkhorn,
            "outcome_score_benefit": l_outcome_score_benefit,
            "outcome_score_benefit_pair_support": outcome_benefit[
                "pair_support"
            ],
            "outcome_score_benefit_assignment_support": outcome_benefit[
                "assignment_support"
            ],
            **{
                name: value
                for name, value in outcome_benefit.items()
                if name not in {"loss", "pair_support", "assignment_support"}
            },
            "aux_total": aux_losses["total"],
            "aux_event": aux_losses["event"],
            "aux_opportunity": aux_losses["opportunity"],
            "aux_opportunity_patch": aux_losses["opportunity_patch"],
            "aux_opportunity_rank": aux_losses["opportunity_rank"],
            "aux_opportunity_physical": aux_losses["opportunity_physical"],
            "aux_opportunity_physical_mse": aux_losses[
                "opportunity_physical_mse"
            ],
            "aux_opportunity_fraction": aux_losses[
                "opportunity_fraction"
            ],
            "aux_valid": aux_losses["valid"],
            "aux_energy": aux_losses["energy"],
            "aux_compute": aux_losses["compute"],
            "aux_comm": aux_losses["comm"],
            "aux_before_arrival_margin": aux_losses["before_arrival_margin"],
            "aux_after_arrival_found": aux_losses["after_arrival_found"],
            "aux_after_arrival_bucket": aux_losses["after_arrival_bucket"],
            "aux_after_arrival_positive": aux_losses["after_arrival_positive"],
            "aux_after_arrival_final": aux_losses["after_arrival_final"],
            "aux_after_arrival_margin": aux_losses["after_arrival_margin"],
            "aux_switch_regret": aux_losses["switch_regret"],
            "aux_switch_risk": aux_losses["switch_risk"],
            "aux_switch_advantage": aux_losses["switch_advantage"],
            "aux_switch_advantage_rank": aux_losses["switch_advantage_rank"],
            "aux_switch_advantage_sign": aux_losses["switch_advantage_sign"],
            "aux_physical_switch": aux_losses["physical_switch"],
            "aux_physical_switch_regression": aux_losses[
                "physical_switch_regression"
            ],
            "aux_physical_switch_rank": aux_losses["physical_switch_rank"],
            "aux_physical_switch_sign": aux_losses["physical_switch_sign"],
            "aux_physical_switch_risk": aux_losses["physical_switch_risk"],
            "aux_physical_switch_channel_risk": aux_losses[
                "physical_switch_channel_risk"
            ],
            "aux_physical_switch_risk_regression": aux_losses[
                "physical_switch_risk_regression"
            ],
            "aux_physical_switch_risk_mse": aux_losses[
                "physical_switch_risk_mse"
            ],
            "aux_physical_switch_risk_rank": aux_losses[
                "physical_switch_risk_rank"
            ],
            "aux_path_length": aux_losses["path_length"],
            "aux_remaining": aux_losses["remaining"],
        }
