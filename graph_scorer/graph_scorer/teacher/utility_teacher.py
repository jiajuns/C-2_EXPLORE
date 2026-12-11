"""Teacher utility scoring and assignment construction."""

from __future__ import annotations

import logging
from typing import Any, Dict

import torch

logger = logging.getLogger(__name__)

from graph_scorer.assignment import solve_assignment
from graph_scorer.teacher.frontier_region import (
    OUTCOME_CLEARED_BY_SELF,
)


DEFAULT_TEACHER_WEIGHTS: Dict[str, float] = {
    "w_gain": 1.0,
    "w_progress": 0.6,
    "w_path": 0.25,
    "w_remain": 0.3,
    "w_clear": 0.5,
    "w_comm_quality": 0.8,
    "w_comm_risk": 0.3,
    "w_battery_drain": 0.3,
    "w_compute_cost": 0.1,
    # Distance tiebreaker: normalized per-robot distance penalty so the nearest
    # frontier among score-tied options gets a deterministic advantage. 0.01
    # means the farthest valid frontier pays 0.01 vs the closest — enough to
    # break Hungarian ties without distorting meaningful score differences.
    "w_tiebreaker_distance": 0.01,
}


def _normalize_matrix(x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Min-max normalize a [N, M] matrix using only valid entries.

    Returns values in [0, 1]. If all valid values are identical, returns 0.

    NOTE: this GLOBAL normalization compresses each robot row into a
    sub-interval of [0, 1], flattening within-row contrast — measured on
    v51/v52/v53 the resulting per-row softmax(teacher/T=2) target has median
    normalized entropy ~0.99 (96% near-uniform rows), which caps what score
    distillation can teach. Use ``norm_mode="per_row"`` in
    ``build_teacher_scores`` for a row-contrastive target.
    """
    valid_vals = x[valid_mask]
    if valid_vals.numel() == 0:
        return torch.zeros_like(x)
    vmin = valid_vals.min()
    vmax = valid_vals.max()
    rng = vmax - vmin
    if rng < 1e-8:
        return torch.zeros_like(x)
    return ((x - vmin) / rng).clamp(0.0, 1.0)


def _normalize_matrix_per_row(x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Per-ROW min-max normalize a [N, M] matrix using only valid entries.

    Each robot row is normalized over its own valid cells, so within-row
    contrast (the thing row-wise softmax distillation actually consumes) is
    preserved at full scale. Rows with no valid cells or a constant valid
    value return 0 for that row.
    """
    x = x.to(dtype=torch.float32)
    pos_inf = torch.full_like(x, float("inf"))
    neg_inf = torch.full_like(x, float("-inf"))
    vmin = torch.where(valid_mask, x, pos_inf).amin(dim=1, keepdim=True)
    vmax = torch.where(valid_mask, x, neg_inf).amax(dim=1, keepdim=True)
    rng = vmax - vmin
    row_ok = valid_mask.any(dim=1, keepdim=True) & torch.isfinite(rng) & (rng >= 1e-8)
    safe_rng = torch.where(row_ok, rng, torch.ones_like(rng))
    safe_min = torch.where(row_ok, vmin, torch.zeros_like(vmin))
    normalized = ((x - safe_min) / safe_rng).clamp(0.0, 1.0)
    return torch.where(row_ok.expand_as(x), normalized, torch.zeros_like(x))


_NORMALIZERS = {
    "global": _normalize_matrix,
    "per_row": _normalize_matrix_per_row,
}


def _score_mask_from_labels(labels: Dict[str, torch.Tensor], valid_mask: torch.Tensor | None) -> torch.Tensor:
    if valid_mask is not None:
        return valid_mask.to(dtype=torch.bool)
    gain = labels["future_coverage_gain"]
    return torch.ones_like(gain, dtype=torch.bool)


def build_teacher_scores(
    labels: Dict[str, torch.Tensor],
    weights: Dict[str, float] | None = None,
    valid_mask: torch.Tensor | None = None,
    gain_key: str = "future_coverage_gain",
    norm_mode: str = "global",
) -> torch.Tensor:
    """Utility-score one-step labels into a [N, M] teacher matrix.

    ``gain_key`` selects which label matrix feeds the w_gain term (default:
    whole-map future_coverage_gain). When ``labels[f"{gain_key}_mask"]`` is
    present, unmeasured cells hold fabricated zeros rather than observations,
    so they are filled with the measured mean before min-max normalization —
    a neutral value that grants them no per-cell advantage or penalty.

    ``norm_mode`` selects how continuous terms are min-max normalized:
    ``"global"`` (legacy, bit-exact default) normalizes over the whole valid
    [N, M] matrix and is known to flatten within-row contrast (near-uniform
    distillation targets); ``"per_row"`` normalizes each robot row over its
    own valid cells, preserving the row-wise contrast that softmax
    distillation actually consumes.
    """
    if norm_mode not in _NORMALIZERS:
        raise ValueError(f"norm_mode must be one of {sorted(_NORMALIZERS)}, got {norm_mode!r}")
    normalize = _NORMALIZERS[norm_mode]
    w = dict(DEFAULT_TEACHER_WEIGHTS)
    if weights:
        w.update(weights)
    score_mask = _score_mask_from_labels(labels, valid_mask)

    gain = labels[gain_key]
    gain_measured = labels.get(f"{gain_key}_mask")
    if gain_measured is not None:
        gain_measured = gain_measured.to(dtype=torch.bool)
        observed = gain[gain_measured & score_mask]
        fill = observed.mean() if observed.numel() > 0 else gain.new_zeros(())
        gain = torch.where(gain_measured, gain, fill)
    progress = labels["future_progress_rate"]
    path_length = labels["future_executed_path_length"]
    remaining_distance = labels["remaining_distance"]
    outcome = labels["target_region_outcome"].to(dtype=torch.long)

    # Normalize all continuous terms to [0, 1] before weighting
    gain_n = normalize(gain, score_mask)
    progress_n = normalize(progress.clamp(-1.0, 1.0), score_mask)
    path_n = normalize(path_length, score_mask)
    remain_n = normalize(remaining_distance, score_mask)

    scores = (
        w["w_gain"] * gain_n
        + w["w_progress"] * progress_n
        - w["w_path"] * path_n
        - w["w_remain"] * remain_n
        + w["w_clear"] * (outcome == OUTCOME_CLEARED_BY_SELF).to(dtype=gain.dtype)
    )

    # Distance tiebreaker: normalized per-robot so the nearest frontier among
    # score-tied options gets a deterministic advantage (~0.01 score point),
    # enough to break Hungarian ties without distorting meaningful differences.
    _td = w.get("w_tiebreaker_distance", 0.0)
    if abs(_td) > 1e-12:
        dist_min = remaining_distance.amin(dim=1, keepdim=True).clamp_min(0)
        dist_range = (remaining_distance.amax(dim=1, keepdim=True) - dist_min).clamp_min(1e-8)
        dist_norm = (remaining_distance - dist_min) / dist_range
        scores = scores - _td * dist_norm

    # Resource labels: penalize high battery drain, high compute cost
    resource_labels = labels.get("resource_labels")
    if resource_labels is not None:
        bat = resource_labels.get("battery_drain")
        cpu = resource_labels.get("compute_cost")
        if bat is not None:
            scores = scores - w["w_battery_drain"] * normalize(bat, score_mask)
        if cpu is not None:
            scores = scores - w["w_compute_cost"] * normalize(cpu, score_mask)

    # Communication labels: penalize high latency, high loss, low bandwidth, high queue delay
    comm_labels = labels.get("comm_labels")
    if comm_labels is not None:
        quality = comm_labels.get("comm_quality")
        risk = comm_labels.get("comm_risk")
        if quality is not None:
            scores = scores + w["w_comm_quality"] * quality
        if risk is not None:
            scores = scores - w["w_comm_risk"] * risk

    return scores.masked_fill(~score_mask, -1e9)


def build_teacher_assignment(teacher_scores: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    result = solve_assignment(teacher_scores, valid_mask=valid_mask, maximize=True)
    assignments = torch.full((teacher_scores.shape[0],), -1, dtype=torch.long)
    for robot_idx, frontier_idx in result["assignments"].items():
        assignments[int(robot_idx)] = int(frontier_idx)
    return assignments


def build_outcome_oracle_targets(
    labels: Dict[str, torch.Tensor],
    lambda_cost: float = 0.5,
    w_clear: float = 0.25,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hindsight one-step outcome oracle teacher.

    Ranks each (robot, frontier) pair by the MEASURED one-step outcome:

        utility = norm(future_coverage_gain)
                + w_clear * 1[target_region_outcome == cleared_by_self]
                - lambda_cost * norm(remaining_distance)

    ``remaining_distance`` (the A* reach-distance) is the cost term;
    ``future_executed_path_length`` is intentionally NOT used because the lite
    step cap makes it near-constant and thus useless as a cost signal.
    Continuous terms are per-sample min-max normalized (via _normalize_matrix)
    so gain and distance are comparable before weighting.

    Returns (teacher_scores [N, M], teacher_assignment [N]) where unassigned
    robots are marked -1 and invalid pairs are masked to -1e9.
    """
    score_mask = _score_mask_from_labels(labels, valid_mask)

    gain = labels["future_coverage_gain"]
    remaining_distance = labels["remaining_distance"]
    outcome = labels["target_region_outcome"].to(dtype=torch.long)

    gain_n = _normalize_matrix(gain, score_mask)
    remain_n = _normalize_matrix(remaining_distance, score_mask)
    cleared = (outcome == OUTCOME_CLEARED_BY_SELF).to(dtype=gain.dtype)

    utility = gain_n + w_clear * cleared - lambda_cost * remain_n
    teacher_scores = utility.masked_fill(~score_mask, -1e9)
    teacher_assignment = build_teacher_assignment(teacher_scores, score_mask)
    return teacher_scores, teacher_assignment


def attach_outcome_oracle_targets(
    sample: Dict[str, Any],
    lambda_cost: float = 0.5,
    w_clear: float = 0.25,
) -> Dict[str, Any]:
    """Recompute teacher_scores/teacher_assignment on a sample via the outcome oracle."""
    labels = {
        "future_coverage_gain": sample["future_coverage_gain"],
        "remaining_distance": sample["remaining_distance"],
        "target_region_outcome": sample["target_region_outcome"],
    }
    label_mask = sample.get("label_mask", sample["valid_mask"])
    teacher_scores, teacher_assignment = build_outcome_oracle_targets(
        labels, lambda_cost=lambda_cost, w_clear=w_clear, valid_mask=label_mask
    )
    sample = dict(sample)
    sample["teacher_scores"] = teacher_scores
    sample["teacher_assignment"] = teacher_assignment
    return sample


def attach_teacher_targets(
    sample: Dict[str, Any],
    teacher_weights: Dict[str, float] | None = None,
    gain_key: str = "future_coverage_gain",
    norm_mode: str = "global",
) -> Dict[str, Any]:
    labels = {
        "future_coverage_gain": sample["future_coverage_gain"],
        "future_progress_rate": sample["future_progress_rate"],
        "future_executed_path_length": sample["future_executed_path_length"],
        "remaining_distance": sample["remaining_distance"],
        "target_region_outcome": sample["target_region_outcome"],
    }
    if gain_key != "future_coverage_gain":
        labels[gain_key] = torch.as_tensor(sample[gain_key], dtype=torch.float32)
        gain_mask = sample.get(f"{gain_key}_mask")
        if gain_mask is not None:
            labels[f"{gain_key}_mask"] = torch.as_tensor(gain_mask)
    if "comm_labels" in sample:
        labels["comm_labels"] = sample["comm_labels"]
    if "resource_labels" in sample:
        labels["resource_labels"] = sample["resource_labels"]
    label_mask = sample.get("label_mask", sample["valid_mask"])
    teacher_scores = build_teacher_scores(
        labels, teacher_weights, valid_mask=label_mask, gain_key=gain_key, norm_mode=norm_mode
    )
    teacher_assignment = build_teacher_assignment(teacher_scores, label_mask)
    sample = dict(sample)
    sample["teacher_scores"] = teacher_scores
    sample["teacher_assignment"] = teacher_assignment
    return sample


def reteacher_sample(
    sample: Dict[str, Any],
    gain_key: str,
    teacher_weights: Dict[str, float] | None = None,
    norm_mode: str = "global",
) -> tuple[Dict[str, Any], str]:
    """Recompute a saved sample's teacher targets with a swapped gain source.

    Offline post-processing: datasets collected at or after the pocket-label
    collector already store target_local_unknown_to_known_gain (+ _mask)
    alongside every label matrix the utility teacher consumes, so a
    local-gain teacher needs no re-collection and no collection-side deploy.

    Falls back to future_coverage_gain when the requested gain is absent or
    has no measured cell in this sample — re-teachered scores must never be
    built from fabricated zeros. Returns ``(new_sample, used_gain_key)``;
    the original scores survive under ``teacher_scores_pre_reteacher``.
    """
    used_key = gain_key
    if gain_key != "future_coverage_gain":
        gain = sample.get(gain_key)
        mask = sample.get(f"{gain_key}_mask")
        if gain is None:
            used_key = "future_coverage_gain"
        elif mask is not None and not torch.as_tensor(mask).any():
            used_key = "future_coverage_gain"
    original_scores = sample.get("teacher_scores")
    new_sample = attach_teacher_targets(dict(sample), teacher_weights, gain_key=used_key, norm_mode=norm_mode)
    if original_scores is not None:
        new_sample["teacher_scores_pre_reteacher"] = original_scores
    new_sample["teacher_gain_key"] = used_key
    new_sample["teacher_norm_mode"] = norm_mode
    return new_sample, used_key


FRONTIER_SIZE_NORM_COL = 9
BACKTRACK_ENDGAME_MIN_FRONTIERS = 3


def build_backbone_teacher_scores(
    sample: Dict[str, Any],
    *,
    beta: float = 1.0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Hungarian-form analytic backbone teacher (offline, label-free).

    score[i, j] = rel_cell_count[j] - beta * euclid_dist_norm[i, j]

    computed purely from the sample's stored decision-time graph, mirroring
    the live hungarian_rule baseline (measured 0.9877 privileged rollout on
    heldout30[:8], above every measured one-step teacher variant):

    - rel_cell_count: frontier feature col 9 (cluster_size_norm = size/200,
      clipped) re-normalized by its per-sample max, matching the baseline's
      count/count.max(). All-zero sizes fall back to uniform utility exactly
      like the live baseline. Frontiers above the 200-cell clip tie at 1.0.
    - euclid_dist_norm: robot->frontier euclidean distance in world meters
      (positions denormalized via map_bounds_xy) divided by the map diagonal
      -- the same normalize_distance the live baseline consumes.

    Measured one-step consequence labels do NOT enter the backbone; they are
    optional residuals applied by the caller. Returns None when the sample
    lacks the graph/bounds needed (caller must fall back loudly, never
    silently fabricate).
    """
    from graph_scorer.model.aux_features import _parse_map_bounds

    graph_data = sample.get("graph_data")
    bounds = _parse_map_bounds(sample.get("map_bounds_xy"))
    if graph_data is None or bounds is None:
        return None
    try:
        robot_x = torch.as_tensor(graph_data["robot"].x, dtype=torch.float32)
        frontier_x = torch.as_tensor(graph_data["frontier"].x, dtype=torch.float32)
    except (KeyError, AttributeError, TypeError):
        return None
    if robot_x.numel() == 0 or frontier_x.numel() == 0:
        return None
    if frontier_x.shape[1] <= FRONTIER_SIZE_NORM_COL:
        return None

    x_min, x_max, y_min, y_max = bounds
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)
    diagonal = max(float((x_span ** 2 + y_span ** 2) ** 0.5), 1e-6)

    robot_xy = robot_x[:, :2] * torch.tensor([x_span, y_span]) + torch.tensor([x_min, y_min])
    frontier_xy = frontier_x[:, :2] * torch.tensor([x_span, y_span]) + torch.tensor([x_min, y_min])
    dist_m = torch.cdist(robot_xy, frontier_xy)
    dist_norm = (dist_m / diagonal).clamp(0.0, 1.0)

    size_norm = frontier_x[:, FRONTIER_SIZE_NORM_COL].clamp_min(0.0)
    max_size = float(size_norm.max())
    if max_size > 1e-8:
        utility = size_norm / max_size
    else:
        utility = torch.ones_like(size_norm)

    scores = utility.unsqueeze(0) - float(beta) * dist_norm
    if valid_mask is not None:
        scores = scores.masked_fill(~valid_mask.to(dtype=torch.bool), -1e9)
    return scores


def _denormalized_graph_positions(sample: Dict[str, Any]):
    """(robot_xy, frontier_xy) in world meters from the stored graph, or None."""
    from graph_scorer.model.aux_features import _parse_map_bounds

    graph_data = sample.get("graph_data")
    bounds = _parse_map_bounds(sample.get("map_bounds_xy"))
    if graph_data is None or bounds is None:
        return None
    try:
        robot_x = torch.as_tensor(graph_data["robot"].x, dtype=torch.float32)
        frontier_x = torch.as_tensor(graph_data["frontier"].x, dtype=torch.float32)
    except (KeyError, AttributeError, TypeError):
        return None
    if robot_x.numel() == 0 or frontier_x.numel() == 0:
        return None
    x_min, x_max, y_min, y_max = bounds
    span = torch.tensor([max(x_max - x_min, 1e-6), max(y_max - y_min, 1e-6)])
    offset = torch.tensor([x_min, y_min])
    return robot_x[:, :2] * span + offset, frontier_x[:, :2] * span + offset


def backtrack_penalty_matrix(
    sample: Dict[str, Any],
    *,
    sample_points: int = 8,
    corridor_radius_m: float = 1.0,
    recent_exclude_m: float = 2.0,
) -> torch.Tensor | None:
    """Fraction of the robot->frontier segment that re-walks the robot's OWN
    past trajectory corridor.

    For candidate (i, j), sample points along the straight segment from robot
    i's position to frontier j's centroid; a point counts as re-walked when it
    lies within ``corridor_radius_m`` of robot i's executed trajectory
    (``path_data.robot_paths[i].trajectory_xy``, world meters), excluding
    trajectory points within ``recent_exclude_m`` of the robot's current
    position (the robot always stands on its own trail). Returns [N, M] in
    [0, 1]; None when the sample lacks graph/bounds; rows without a stored
    trajectory are zero (no penalty, never fabricated).

    The straight segment is a route proxy: in corridor maps the executed
    trajectories trace the corridors, so segment-versus-trail proximity is a
    cheap stand-in for route re-traversal without needing candidate A* paths.
    """
    positions = _denormalized_graph_positions(sample)
    if positions is None:
        return None
    robot_xy, frontier_xy = positions
    num_robots, num_frontiers = int(robot_xy.shape[0]), int(frontier_xy.shape[0])
    penalty = torch.zeros((num_robots, num_frontiers), dtype=torch.float32)
    path_data = sample.get("path_data")
    robot_paths = path_data.get("robot_paths") if isinstance(path_data, dict) else None
    if not isinstance(robot_paths, (list, tuple)):
        return penalty
    ts = torch.linspace(0.1, 1.0, int(sample_points)).unsqueeze(-1)
    for i in range(min(num_robots, len(robot_paths))):
        entry = robot_paths[i]
        traj = entry.get("trajectory_xy") if isinstance(entry, dict) else None
        if traj is None:
            continue
        traj = torch.as_tensor(traj, dtype=torch.float32).reshape(-1, 2)
        if traj.shape[0] < 2:
            continue
        keep = (traj - robot_xy[i]).norm(dim=-1) > float(recent_exclude_m)
        trail = traj[keep]
        if trail.shape[0] == 0:
            continue
        for j in range(num_frontiers):
            pts = robot_xy[i] + ts * (frontier_xy[j] - robot_xy[i])
            d = torch.cdist(pts, trail).min(dim=-1).values
            penalty[i, j] = float((d < float(corridor_radius_m)).float().mean())
    return penalty


def build_costutil_backbone_scores(
    sample: Dict[str, Any],
    *,
    beta: float = 2.0,
    visibility_radius_m: float = 3.0,
    valid_mask: torch.Tensor | None = None,
    backtrack_penalty: torch.Tensor | None = None,
    backtrack_weight: float = 0.0,
) -> torch.Tensor | None:
    """Burgard cost-utility backbone (offline, procedure-faithful rows).

    Replicates the live costutil baseline that won the 120-fresh-scene
    efficiency verdict (beta=2: 97/120 complete, cheapest meters, lowest
    redundancy): sequential award of argmax ``U_f - beta * d_norm``, after
    which every remaining frontier g is discounted by
    ``min(1, dist(g, awarded)/visibility_radius_m)`` — the spatial de-overlap
    that per-pair static scores cannot express. Each robot's TARGET row is the
    score snapshot at its own award time, so distillation rows carry the
    coordination discount the procedure actually applied. Robots left
    unawarded (fewer frontiers) get the final discounted utilities.

    ``backtrack_penalty`` (already value-aware/gated by the caller) is
    subtracted from award scores so the procedure itself avoids re-walk
    detours. Returns None when graph/bounds are missing.
    """
    positions = _denormalized_graph_positions(sample)
    if positions is None:
        return None
    robot_xy, frontier_xy = positions
    graph_data = sample["graph_data"]
    frontier_x = torch.as_tensor(graph_data["frontier"].x, dtype=torch.float32)
    if frontier_x.shape[1] <= FRONTIER_SIZE_NORM_COL:
        return None
    num_robots, num_frontiers = int(robot_xy.shape[0]), int(frontier_xy.shape[0])

    from graph_scorer.model.aux_features import _parse_map_bounds

    x_min, x_max, y_min, y_max = _parse_map_bounds(sample.get("map_bounds_xy"))
    diagonal = max(float(((x_max - x_min) ** 2 + (y_max - y_min) ** 2) ** 0.5), 1e-6)
    dist_norm = (torch.cdist(robot_xy, frontier_xy) / diagonal).clamp(0.0, 1.0)
    ff_dist_m = torch.cdist(frontier_xy, frontier_xy)

    size_norm = frontier_x[:, FRONTIER_SIZE_NORM_COL].clamp_min(0.0)
    max_size = float(size_norm.max())
    utility = (size_norm / max_size if max_size > 1e-8 else torch.ones_like(size_norm)).clone()

    mask = (
        valid_mask.to(dtype=torch.bool)
        if valid_mask is not None
        else torch.ones((num_robots, num_frontiers), dtype=torch.bool)
    )
    penalty = (
        float(backtrack_weight) * backtrack_penalty
        if backtrack_penalty is not None and float(backtrack_weight) > 0.0
        else torch.zeros((num_robots, num_frontiers))
    )

    scores = torch.full((num_robots, num_frontiers), float("nan"))
    remaining_robots = set(range(num_robots))
    remaining_frontiers = set(range(num_frontiers))
    radius = max(float(visibility_radius_m), 1e-6)
    while remaining_robots and remaining_frontiers:
        best = None
        for i in sorted(remaining_robots):
            for j in sorted(remaining_frontiers):
                if not bool(mask[i, j]):
                    continue
                v = float(utility[j] - beta * dist_norm[i, j] - penalty[i, j])
                if best is None or v > best[0]:
                    best = (v, i, j)
        if best is None:
            break
        _, win_i, win_j = best
        scores[win_i] = utility - beta * dist_norm[win_i] - penalty[win_i]
        discount = (ff_dist_m[win_j] / radius).clamp(0.0, 1.0)
        utility = utility * torch.where(
            torch.arange(num_frontiers) == win_j, torch.ones_like(discount), discount
        )
        remaining_robots.discard(win_i)
        remaining_frontiers.discard(win_j)
    for i in range(num_robots):
        if bool(torch.isnan(scores[i]).any()):
            scores[i] = utility - beta * dist_norm[i] - penalty[i]
    return scores.masked_fill(~mask, -1e9)


def attach_backbone_teacher_targets(
    sample: Dict[str, Any],
    *,
    beta: float = 1.0,
    residual_weight: float = 0.0,
    gain_key: str = "future_coverage_gain",
    norm_mode: str = "per_row",
    backtrack_weight: float = 0.0,
    form: str = "hungarian_form",
    visibility_radius_m: float = 3.0,
) -> Dict[str, Any] | None:
    """Backbone-inversion teacher: analytic hungarian_form base + optional
    small measured-consequence residual + optional own-trail backtrack penalty.

    With residual_weight == 0 (default) the labels are never consulted and
    the teacher is >= the live hungarian_rule baseline by construction.
    ``backtrack_weight`` > 0 subtracts w * backtrack_penalty_matrix, making
    the teacher's targets history-DEPENDENT for the first time (candidates
    whose route re-walks the robot's own executed trail score lower), which
    is also what gives the student's history/path inputs a learnable job.
    Returns None when the backbone cannot be built from this sample.
    """
    label_mask = torch.as_tensor(
        sample.get("label_mask", sample["valid_mask"])
    ).to(dtype=torch.bool)
    score_mask = torch.as_tensor(
        sample.get("score_valid_mask", label_mask)
    ).to(dtype=torch.bool)
    if tuple(score_mask.shape) != tuple(label_mask.shape):
        raise ValueError("score_valid_mask must match the active label-mask shape")
    if bool((label_mask & ~score_mask).any()):
        raise ValueError("label_mask must be a subset of score_valid_mask")
    if form == "costutil_form":
        # Value-aware gated backtrack penalty is computed FIRST so the award
        # procedure itself avoids re-walk detours (same gate/value semantics
        # as the hungarian_form path below).
        frontier_cols = int(score_mask.any(dim=0).sum())
        gate = min(max((frontier_cols - BACKTRACK_ENDGAME_MIN_FRONTIERS) / 5.0, 0.0), 1.0)
        penalty = None
        if float(backtrack_weight) > 0.0 and gate > 0.0:
            penalty = backtrack_penalty_matrix(sample)
            if penalty is not None:
                frontier_x = torch.as_tensor(sample["graph_data"]["frontier"].x, dtype=torch.float32)
                size_norm = frontier_x[:, FRONTIER_SIZE_NORM_COL].clamp_min(0.0)
                max_size = float(size_norm.max())
                u = size_norm / max_size if max_size > 1e-8 else torch.ones_like(size_norm)
                penalty = penalty * (1.0 - u).unsqueeze(0) * gate
        scores = build_costutil_backbone_scores(
            sample,
            beta=beta,
            visibility_radius_m=visibility_radius_m,
            valid_mask=score_mask,
            backtrack_penalty=penalty,
            backtrack_weight=backtrack_weight if penalty is not None else 0.0,
        )
        if scores is None:
            return None
        if float(residual_weight) > 0.0:
            residual_sample = attach_teacher_targets(
                dict(sample), gain_key=gain_key, norm_mode=norm_mode
            )
            residual = torch.as_tensor(
                residual_sample["teacher_scores"], dtype=torch.float32
            )
            residual = residual.masked_fill(residual <= -1e8, 0.0)
            scores = scores + float(residual_weight) * residual
            scores = scores.masked_fill(~score_mask, -1e9)
        teacher_assignment = build_teacher_assignment(scores, score_mask)
        new_sample = dict(sample)
        if sample.get("teacher_scores") is not None:
            new_sample["teacher_scores_pre_backbone"] = sample["teacher_scores"]
        new_sample["teacher_scores"] = scores
        new_sample["teacher_assignment"] = teacher_assignment
        new_sample["teacher_backbone"] = "costutil_form"
        new_sample["teacher_backbone_beta"] = float(beta)
        new_sample["teacher_backbone_residual_weight"] = float(residual_weight)
        new_sample["teacher_backbone_backtrack_weight"] = float(backtrack_weight)
        new_sample["teacher_score_valid_cells"] = int(score_mask.sum())
        new_sample["teacher_label_measured_cells"] = int(label_mask.sum())
        if penalty is not None:
            new_sample["teacher_backtrack_penalty"] = penalty
        return new_sample
    backbone = build_backbone_teacher_scores(
        sample, beta=beta, valid_mask=score_mask
    )
    if backbone is None:
        return None
    scores = backbone
    if float(backtrack_weight) > 0.0:
        # VALUE-AWARE + continuously gated penalty (v4). The hard <=3 endgame
        # gate proved insufficient: on branching maps ALL remaining work sits
        # behind swept corridors while 4+ frontiers remain, and a flat penalty
        # deferred the necessary return trip (measured: scene 00530 0.9702 ->
        # 0.8222, scene 00848 0.9772 -> 0.9308 vs the penalty-free backbone).
        # Two safeguards replace it:
        #   1. value-aware: penalty *= (1 - rel_cell_count) -- re-walking
        #      toward the LARGEST remaining pocket is never penalized; only
        #      detours back for small scraps are discouraged.
        #   2. continuous abundance gate: fades linearly from full strength at
        #      >=8 candidate frontiers to zero at <=3, removing the cliff.
        frontier_cols = int(score_mask.any(dim=0).sum())
        gate = min(max((frontier_cols - BACKTRACK_ENDGAME_MIN_FRONTIERS) / 5.0, 0.0), 1.0)
        if gate > 0.0:
            penalty = backtrack_penalty_matrix(sample)
            positions = _denormalized_graph_positions(sample)
            if penalty is not None and positions is not None:
                graph_data = sample["graph_data"]
                size_norm = torch.as_tensor(
                    graph_data["frontier"].x, dtype=torch.float32
                )[:, FRONTIER_SIZE_NORM_COL].clamp_min(0.0)
                max_size = float(size_norm.max())
                utility = size_norm / max_size if max_size > 1e-8 else torch.ones_like(size_norm)
                penalty = penalty * (1.0 - utility).unsqueeze(0) * gate
                scores = scores - float(backtrack_weight) * penalty
                scores = scores.masked_fill(~score_mask, -1e9)
                sample = dict(sample)
                sample["teacher_backtrack_penalty"] = penalty
    if float(residual_weight) > 0.0:
        residual_sample = attach_teacher_targets(
            dict(sample), gain_key=gain_key, norm_mode=norm_mode
        )
        residual = torch.as_tensor(residual_sample["teacher_scores"], dtype=torch.float32)
        residual = residual.masked_fill(residual <= -1e8, 0.0)
        scores = scores + float(residual_weight) * residual
        scores = scores.masked_fill(~score_mask, -1e9)
    teacher_assignment = build_teacher_assignment(scores, score_mask)
    new_sample = dict(sample)
    if sample.get("teacher_scores") is not None:
        new_sample["teacher_scores_pre_backbone"] = sample["teacher_scores"]
    new_sample["teacher_scores"] = scores
    new_sample["teacher_assignment"] = teacher_assignment
    new_sample["teacher_backbone"] = "hungarian_form"
    new_sample["teacher_backbone_beta"] = float(beta)
    new_sample["teacher_backbone_residual_weight"] = float(residual_weight)
    new_sample["teacher_backbone_backtrack_weight"] = float(backtrack_weight)
    new_sample["teacher_score_valid_cells"] = int(score_mask.sum())
    new_sample["teacher_label_measured_cells"] = int(label_mask.sum())
    if "teacher_backtrack_penalty" in sample:
        new_sample["teacher_backtrack_penalty"] = sample["teacher_backtrack_penalty"]
    return new_sample


def recover_locked_frontier_columns(
    sample: Dict[str, Any],
    n_rows: int,
    tolerance_m: float,
) -> torch.Tensor:
    """Match each robot's last executed target back to a frontier column.

    The lock source is the flat history tensors saved with every sample:
    ``history_mask`` [N, T], ``history_target_present`` [N, T] and
    ``history_target_xy`` [N, T, 2] in RAW WORLD METERS. The last present
    history step is the robot's currently-locked target; it is normalized
    into the graph's [0, 1] map frame via ``map_bounds_xy`` and matched
    against the frontier centroids ``graph_data['frontier'].x[:, :2]`` after
    scaling each axis back to world metres (mirrors the switch semantics in
    graph_scorer.model.aux_features.switch_semantic_features).

    Returns a LongTensor [n_rows] of frontier columns, -1 where the lock is
    unrecoverable (missing history/bounds/graph or no frontier in tolerance).
    """
    # Lazy import: cycle-free (model never imports teacher), but keeps the
    # heavy model package out of this module's import path.
    from graph_scorer.model.aux_features import _parse_map_bounds

    cols = torch.full((n_rows,), -1, dtype=torch.long)
    graph_data = sample.get("graph_data")
    history_mask = sample.get("history_mask")
    target_present = sample.get("history_target_present")
    target_xy = sample.get("history_target_xy")
    bounds = _parse_map_bounds(sample.get("map_bounds_xy"))
    if graph_data is None or history_mask is None or target_present is None or target_xy is None or bounds is None:
        return cols
    try:
        frontier_x = graph_data["frontier"].x
    except (KeyError, AttributeError, TypeError) as exc:
        # Narrow catch: a malformed graph payload must not silently read as
        # "no commitment match" for unrelated errors.
        logger.debug("commitment lock recovery: frontier read failed (%s)", exc)
        return cols
    if frontier_x is None or frontier_x.numel() == 0:
        return cols
    frontier_xy = torch.as_tensor(frontier_x)[:, :2].to(dtype=torch.float32)
    history_mask = torch.as_tensor(history_mask).to(dtype=torch.bool)
    target_present = torch.as_tensor(target_present).to(dtype=torch.bool)
    target_xy = torch.as_tensor(target_xy, dtype=torch.float32)
    x_min, x_max, y_min, y_max = bounds
    span = torch.tensor(
        [max(x_max - x_min, 1e-6), max(y_max - y_min, 1e-6)],
        dtype=torch.float32,
        device=frontier_xy.device,
    )
    for robot_idx in range(min(n_rows, int(history_mask.shape[0]))):
        valid_steps = torch.where(history_mask[robot_idx])[0]
        if valid_steps.numel() == 0:
            continue
        last_idx = int(valid_steps[-1].item())
        if not bool(target_present[robot_idx, last_idx].item()):
            continue
        raw = target_xy[robot_idx, last_idx, :2]
        locked = torch.tensor(
            [
                (float(raw[0]) - x_min) / max(x_max - x_min, 1e-6),
                (float(raw[1]) - y_min) / max(y_max - y_min, 1e-6),
            ],
            dtype=torch.float32,
            device=frontier_xy.device,
        )
        # Compare in world metres.  Normalized Euclidean distance with a
        # max-axis denominator under-matches targets on rectangular maps.
        dists = ((frontier_xy - locked) * span).square().sum(dim=-1).sqrt()
        best = int(dists.argmin())
        if float(dists[best]) <= float(tolerance_m):
            cols[robot_idx] = best
    return cols


# Historical private name retained for callers outside the package that may
# have imported it while commitment re-teaching was being developed.
_recover_locked_columns = recover_locked_frontier_columns


def commit_teacher_targets(
    sample: Dict[str, Any],
    bonus: float,
    tolerance_m: float = 1.5,
) -> tuple[Dict[str, Any], Dict[str, int]]:
    """Bounded-regret commitment re-teacher (offline).

    The one-step teacher's rows are often near-ties, so the imitating student
    thrashes targets. This bakes commitment into the teacher itself: each
    robot's currently-locked frontier column (recovered from the sample's
    history tensors, see ``recover_locked_frontier_columns``) gets ``+bonus`` on a
    CLONE of ``teacher_scores`` before the Hungarian assignment is recomputed.

    Regret bound (GLOBAL, not per-row): the new Hungarian maximizes
    ``T + bonus * locked``, so ``sum(T[old]) - sum(T[new]) <= bonus *
    matched_rows``. Individual rows can exceed ``bonus`` through displacement
    chains (a locked row's flip can bump a non-locked row off its best
    column); the honest per-run numbers are returned in ``info`` as
    ``regret_total`` (provably <= bonus * matched_rows) and
    ``regret_max_row``.

    The matched column must be a valid score cell (``score_valid_mask``, then
    ``label_mask``/``valid_mask`` as fallbacks) with a real score (> -1e8);
    otherwise the row is left untouched (locked_col -1).

    Pure function: returns ``(new_sample, info)`` where ``new_sample`` is a
    shallow copy carrying the new ``teacher_scores`` / ``teacher_assignment``
    plus provenance (``teacher_scores_pre_commitment``,
    ``teacher_commitment_bonus``, ``teacher_commitment_locked_col``) and
    ``info`` is ``{"matched_rows", "flipped_rows", "changed_rows_total",
    "rows_total", "regret_total", "regret_max_row"}`` (flipped = assignment
    changed on a matched row; changed_rows_total counts ALL rows whose
    assignment changed, including non-locked displaced rows). The input is
    not mutated.
    """
    teacher_scores = torch.as_tensor(sample["teacher_scores"])
    n_rows, n_cols = int(teacher_scores.shape[0]), int(teacher_scores.shape[1])
    score_mask = torch.as_tensor(
        sample.get(
            "score_valid_mask",
            sample.get("label_mask", sample["valid_mask"]),
        )
    ).to(dtype=torch.bool)

    locked_cols = recover_locked_frontier_columns(sample, n_rows, tolerance_m)
    for robot_idx in range(n_rows):
        col = int(locked_cols[robot_idx])
        if col < 0:
            continue
        if col >= n_cols or not bool(score_mask[robot_idx, col]) or float(teacher_scores[robot_idx, col]) <= -1e8:
            locked_cols[robot_idx] = -1

    old_assignment = sample.get("teacher_assignment")
    if old_assignment is None:
        old_assignment = build_teacher_assignment(teacher_scores, score_mask)
    else:
        old_assignment = torch.as_tensor(old_assignment, dtype=torch.long)

    new_scores = teacher_scores.clone()
    matched_rows = 0
    for robot_idx in range(n_rows):
        col = int(locked_cols[robot_idx])
        if col >= 0:
            new_scores[robot_idx, col] += float(bonus)
            matched_rows += 1
    new_assignment = build_teacher_assignment(new_scores, score_mask)
    flipped_rows = int(((locked_cols >= 0) & (old_assignment != new_assignment)).sum())
    changed_rows_total = int((old_assignment != new_assignment).sum())

    # Honest regret accounting under the ORIGINAL scores (see docstring: the
    # provable bound is global -- regret_total <= bonus * matched_rows).
    def _utility(assignment: torch.Tensor) -> float:
        total = 0.0
        for robot_idx in range(n_rows):
            col = int(assignment[robot_idx])
            if 0 <= col < n_cols:
                total += float(teacher_scores[robot_idx, col])
        return total

    regret_total = _utility(old_assignment) - _utility(new_assignment)
    regret_max_row = 0.0
    for robot_idx in range(n_rows):
        old_col, new_col = int(old_assignment[robot_idx]), int(new_assignment[robot_idx])
        if old_col != new_col and 0 <= old_col < n_cols and 0 <= new_col < n_cols:
            regret_max_row = max(
                regret_max_row,
                float(teacher_scores[robot_idx, old_col]) - float(teacher_scores[robot_idx, new_col]),
            )

    new_sample = dict(sample)
    new_sample["teacher_scores"] = new_scores
    new_sample["teacher_assignment"] = new_assignment
    new_sample["teacher_scores_pre_commitment"] = teacher_scores
    new_sample["teacher_commitment_bonus"] = float(bonus)
    new_sample["teacher_commitment_locked_col"] = locked_cols
    info = {
        "matched_rows": matched_rows,
        "flipped_rows": flipped_rows,
        "changed_rows_total": changed_rows_total,
        "rows_total": n_rows,
        "regret_total": float(regret_total),
        "regret_max_row": float(regret_max_row),
    }
    return new_sample, info
