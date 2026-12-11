"""Inference-time assignment decoding utilities."""

from .decoder import (
    apply_comm_penalty,
    decode_assignment,
    locked_target_xy_and_steps,
    same_as_locked_mask,
)
from .explanations import build_assignment_consequence_explanations
from .random_audit import (
    audit_assignment_against_feasible_random,
    summarize_feasible_random_audits,
)

__all__ = [
    "apply_comm_penalty",
    "decode_assignment",
    "locked_target_xy_and_steps",
    "same_as_locked_mask",
    "build_assignment_consequence_explanations",
    "audit_assignment_against_feasible_random",
    "summarize_feasible_random_audits",
]
