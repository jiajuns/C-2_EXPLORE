"""Teacher utilities for one-step label generation and supervision targets."""

from .frontier_region import classify_target_region_outcome, find_region_frontiers
from .utility_teacher import build_teacher_assignment, build_teacher_scores

__all__ = [
    "find_region_frontiers",
    "classify_target_region_outcome",
    "build_teacher_scores",
    "build_teacher_assignment",
]
