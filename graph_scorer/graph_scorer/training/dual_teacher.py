"""Optional dual-teacher KL objective kept separate from rollout-teacher code."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def _masked_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have identical shapes")
    if valid_mask.shape != student_logits.shape:
        raise ValueError("valid_mask must match logits")
    mask = valid_mask.to(device=student_logits.device, dtype=torch.bool)
    valid_rows = mask.any(dim=-1)
    if not bool(valid_rows.any()):
        return student_logits.sum() * 0.0
    temperature = float(max(temperature, 1.0e-6))
    student_log_probability = F.log_softmax(
        student_logits.masked_fill(~mask, -1.0e9) / temperature,
        dim=-1,
    )
    teacher_probability = F.softmax(
        teacher_logits.to(student_logits).masked_fill(~mask, -1.0e9)
        / temperature,
        dim=-1,
    )
    return F.kl_div(
        student_log_probability[valid_rows],
        teacher_probability[valid_rows],
        reduction="batchmean",
    ) * (temperature ** 2)


def dual_teacher_kl(
    *,
    student_logits: torch.Tensor,
    rollout_teacher_scores: torch.Tensor,
    rollout_valid_mask: torch.Tensor,
    rl_teacher_logits: torch.Tensor,
    rl_valid_mask: torch.Tensor,
    rollout_weight: float = 1.0,
    rl_weight: float = 0.25,
    rollout_temperature: float = 2.0,
    rl_temperature: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute two independent masked KL terms on their own support.

    RL supervision may cover all executable public frontiers while rollout
    labels are candidate-sparse.  Keeping two masks avoids pretending that
    unmeasured rollout cells contain zero-valued oracle labels.
    """
    rollout_logits = student_logits[:, : rollout_teacher_scores.shape[1]]
    rl_logits = student_logits[:, : rl_teacher_logits.shape[1]]
    rollout_loss = _masked_kl(
        rollout_logits,
        rollout_teacher_scores,
        rollout_valid_mask,
        rollout_temperature,
    )
    rl_loss = _masked_kl(
        rl_logits,
        rl_teacher_logits,
        rl_valid_mask,
        rl_temperature,
    )
    weighted_rollout = float(rollout_weight) * rollout_loss
    weighted_rl = float(rl_weight) * rl_loss
    return {
        "total": weighted_rollout + weighted_rl,
        "rollout_teacher_kl": rollout_loss,
        "rl_teacher_kl": rl_loss,
        "weighted_rollout_teacher_kl": weighted_rollout,
        "weighted_rl_teacher_kl": weighted_rl,
    }
