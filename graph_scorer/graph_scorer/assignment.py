"""Assignment utilities for robot-frontier score matrices."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _to_numpy(value: Any, dtype=None) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def solve_assignment(score_matrix: Any, valid_mask: Any = None, maximize: bool = True) -> Dict[str, Any]:
    """Solve one-to-one robot-frontier assignment from a score matrix.

    Args:
        score_matrix: array-like ``[N, M]``.
        valid_mask: optional bool array-like ``[N, M]`` where True means assignable.
        maximize: maximize scores when True, minimize values when False.
    """
    scores = _to_numpy(score_matrix, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("score_matrix must have shape [N, M]")

    num_robots, num_frontiers = scores.shape
    assignment_matrix = np.zeros((num_robots, num_frontiers), dtype=bool)
    if num_robots == 0 or num_frontiers == 0:
        empty = np.array([], dtype=np.int64)
        return {
            "robot_indices": empty,
            "frontier_indices": empty,
            "assignments": {},
            "assignment_matrix": assignment_matrix,
        }

    if valid_mask is None:
        mask = np.ones_like(scores, dtype=bool)
    else:
        mask = _to_numpy(valid_mask, dtype=bool)
        if mask.shape != scores.shape:
            raise ValueError("valid_mask must have the same shape as score_matrix")

    finite_scores = np.where(np.isfinite(scores), scores, -np.inf if maximize else np.inf)
    finite_valid = mask & np.isfinite(finite_scores)
    if not finite_valid.any():
        empty = np.array([], dtype=np.int64)
        return {
            "robot_indices": empty,
            "frontier_indices": empty,
            "assignments": {},
            "assignment_matrix": assignment_matrix,
        }

    # Build the cost matrix first, then fill invalid cells in COST domain.
    # Filling with a score-domain value is wrong when all valid scores are
    # extremely negative (maximize): the invalid fill could become cheaper
    # than every valid cost, so Hungarian would pick invalid cells and the
    # post-filter would drop legal assignments entirely.
    if maximize:
        cost = -finite_scores
    else:
        cost = finite_scores.copy()
    max_valid_cost = float(np.max(cost[finite_valid]))
    fill_value = max_valid_cost + abs(max_valid_cost) + 1e6
    cost[~finite_valid] = fill_value
    if not np.isfinite(cost).all():
        raise FloatingPointError(
            "assignment cost matrix must be finite before linear_sum_assignment"
        )

    row_ind, col_ind = linear_sum_assignment(cost)
    keep = finite_valid[row_ind, col_ind]
    row_ind = row_ind[keep].astype(np.int64)
    col_ind = col_ind[keep].astype(np.int64)

    assignment_matrix[row_ind, col_ind] = True
    assignments = {int(r): int(c) for r, c in zip(row_ind, col_ind)}

    return {
        "robot_indices": row_ind,
        "frontier_indices": col_ind,
        "assignments": assignments,
        "assignment_matrix": assignment_matrix,
    }
