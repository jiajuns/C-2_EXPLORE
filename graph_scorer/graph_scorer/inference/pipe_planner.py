"""Decision-time PIPE-style frontier scoring for the Lite multi-robot harness.

This module keeps the PIPE decision contract small and explicit: only the
server-delivered belief grid, robot poses and the currently selected frontier
clusters are consumed.  A light-weight occupancy ensemble is used when the
official KTH LaMa weights are not available on a deployment node; it predicts
occupancy uncertainty only in unknown cells and never reads the ground-truth
grid.  Frontier values are the pathwise sum of that predicted variance over
probabilistic visibility masks, normalized by path samples, following PIPE's
path-integrated information-gain readout.

The scorer deliberately returns a dense robot-by-frontier matrix.  The caller
still applies the existing validity mask and centralized Hungarian decoder, so
PIPE cannot change the assignment protocol or the delayed-belief protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PipeConfig:
    """CPU-friendly controls for the pathwise predictor-aware readout."""

    path_stride_cells: int = 3
    ray_count: int = 48
    ray_range_m: float = 12.0
    ray_step_cells: int = 2
    predictor_sigma_cells: Tuple[float, ...] = (2.0, 4.0, 7.0)
    predictor_mix: float = 0.35
    distance_weight: float = 0.15


def _bresenham(start: Tuple[int, int], end: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Integer grid line in ``(gx, gy)`` coordinates."""

    x0, y0 = int(start[0]), int(start[1])
    x1, y1 = int(end[0]), int(end[1])
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    out: List[Tuple[int, int]] = []
    while True:
        out.append((x0, y0))
        if x0 == x1 and y0 == y1:
            return out
        twice = 2 * err
        if twice >= dy:
            err += dy
            x0 += sx
        if twice <= dx:
            err += dx
            y0 += sy


def _gaussian_blur(array: np.ndarray, sigma: float) -> np.ndarray:
    """Use scipy when present, with a bounded separable fallback."""

    try:
        from scipy.ndimage import gaussian_filter

        return gaussian_filter(array, sigma=float(sigma), mode="nearest")
    except Exception:
        radius = max(1, int(round(2.5 * float(sigma))))
        coords = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-0.5 * (coords / max(float(sigma), 1.0)) ** 2)
        kernel /= max(float(kernel.sum()), 1.0e-8)
        padded = np.pad(array, ((radius, radius), (0, 0)), mode="edge")
        rows = np.zeros_like(array, dtype=np.float32)
        for i in range(array.shape[0]):
            rows[i] = np.tensordot(kernel, padded[i : i + 2 * radius + 1], axes=(0, 0))
        padded = np.pad(rows, ((0, 0), (radius, radius)), mode="edge")
        cols = np.zeros_like(array, dtype=np.float32)
        for j in range(array.shape[1]):
            cols[:, j] = np.tensordot(kernel, padded[:, j : j + 2 * radius + 1], axes=(0, 1))
        return cols


def _predictor_ensemble(belief_grid: np.ndarray, config: PipeConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Return predicted occupancy mean and variance, causal to the belief grid.

    Known cells are clamped to their delivered values.  For unknown cells, the
    predictor interpolates local occupied/free evidence at several scales.  The
    ensemble spread is intentionally retained as the PIPE information-gain
    signal; no true-map or future-observation access occurs here.
    """

    grid = np.asarray(belief_grid)
    if grid.ndim != 2:
        raise ValueError("belief grid must be two-dimensional")
    unknown = grid < 0
    known_occ = (grid > 0).astype(np.float32)
    known_free = (grid == 0).astype(np.float32)
    support = known_occ + known_free
    predictions: List[np.ndarray] = []
    mix = float(np.clip(config.predictor_mix, 0.0, 1.0))
    for sigma in config.predictor_sigma_cells:
        occ_mass = _gaussian_blur(known_occ, sigma)
        free_mass = _gaussian_blur(known_free, sigma)
        local = occ_mass / np.maximum(occ_mass + free_mass, 1.0e-6)
        # Unknown cells far from evidence remain maximally uncertain; nearby
        # evidence only nudges the prior, rather than creating oracle labels.
        evidence = np.clip(_gaussian_blur(support, sigma), 0.0, 1.0)
        pred = 0.5 + mix * evidence * (local - 0.5)
        pred = np.where(unknown, pred, known_occ)
        predictions.append(np.asarray(pred, dtype=np.float32))
    if not predictions:
        predictions = [np.where(unknown, 0.5, known_occ).astype(np.float32)]
    stack = np.stack(predictions, axis=0)
    mean = np.mean(stack, axis=0).astype(np.float32)
    variance = np.var(stack, axis=0).astype(np.float32)
    # PIPE scores uncertainty in still-unobserved cells only.
    variance[~unknown] = 0.0
    return mean, variance


def _belief_grid(env: Any) -> Optional[np.ndarray]:
    grid = getattr(env, "server_global_map", None)
    if grid is None:
        state = env.get_visualization_state()
        grid = state.get("global_map") if isinstance(state, dict) else None
    if grid is None:
        return None
    return np.asarray(grid, dtype=np.int16)


def _grid_point(env: Any, xy: Sequence[float]) -> Tuple[int, int]:
    gx, gy = env.visual_env.world_to_grid(float(xy[0]), float(xy[1]))
    return int(gx), int(gy)


def _path_to_frontier(env: Any, start_xy: Sequence[float], goal_xy: Sequence[float], grid: np.ndarray) -> List[Tuple[int, int]]:
    """Plan on delivered free cells, with a deterministic geometric fallback."""

    start = _grid_point(env, start_xy)
    goal = _grid_point(env, goal_xy)
    try:
        from st_entrygraph_lite.fast_astar import belief_free_planning_grid
        from st_entrygraph_lite.planner import astar_on_grid

        resolution = float(getattr(env.visual_env, "map_resolution", 0.1))
        planning = belief_free_planning_grid(grid, resolution=resolution)
        result = astar_on_grid(planning, start, goal, resolution)
        if result is not None and result.path:
            return [(int(x), int(y)) for x, y in result.path]
    except Exception:
        pass
    return _bresenham(start, goal)


def _path_visibility(path: Iterable[Tuple[int, int]], mean: np.ndarray, variance: np.ndarray, config: PipeConfig) -> float:
    """Compute pathwise probabilistic visibility-weighted variance."""

    h, w = mean.shape
    stride = max(1, int(config.path_stride_cells))
    ray_step = max(1, int(config.ray_step_cells))
    ray_count = max(8, int(config.ray_count))
    max_radius = max(1, int(round(float(config.ray_range_m) / 0.1)))
    offsets = np.linspace(0.0, 2.0 * np.pi, ray_count, endpoint=False)
    seen: set[Tuple[int, int]] = set()
    sampled = list(path)[::stride]
    if not sampled:
        return 0.0
    for px, py in sampled:
        if not (0 <= px < w and 0 <= py < h):
            continue
        seen.add((px, py))
        for angle in offsets:
            ex = int(round(px + max_radius * np.cos(angle)))
            ey = int(round(py + max_radius * np.sin(angle)))
            ray = _bresenham((px, py), (ex, ey))
            for idx, (cx, cy) in enumerate(ray[1:], start=1):
                if idx % ray_step:
                    continue
                if not (0 <= cx < w and 0 <= cy < h):
                    break
                # Stop where the predicted map says a wall is likely; unknown
                # cells before that wall form the expected observation mask.
                if float(mean[cy, cx]) >= 0.78:
                    break
                if variance[cy, cx] > 0.0:
                    seen.add((cx, cy))
    if not seen:
        return 0.0
    return float(sum(float(variance[cy, cx]) for cx, cy in seen) / max(len(sampled), 1))


def pipe_scores(
    env: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
    valid_mask: np.ndarray,
    *,
    config: Optional[PipeConfig] = None,
) -> np.ndarray:
    """Return PIPE-style predictor-aware path scores for shared Hungarian decode."""

    cfg = config or PipeConfig()
    frontiers = list(getattr(env, "selected_frontiers", []) or [])[: int(num_frontiers)]
    rows = len(robot_names)
    cols = len(frontiers)
    scores = np.full((rows, cols), -1.0e6, dtype=np.float32)
    if cols == 0:
        return scores
    grid = _belief_grid(env)
    if grid is None:
        return scores
    mean, variance = _predictor_ensemble(grid, cfg)
    resolution = float(getattr(env.visual_env, "map_resolution", 0.1))
    get_pose = getattr(env, "get_central_robot_pose", None)
    robot_xy = [
        np.asarray(get_pose(name) if callable(get_pose) else env.robot_positions_dict[name], dtype=np.float64)[:2]
        for name in robot_names
    ]
    for robot_idx, position in enumerate(robot_xy):
        for frontier_idx, frontier in enumerate(frontiers):
            if not bool(np.asarray(valid_mask)[robot_idx, frontier_idx]):
                continue
            target = (float(frontier.centroid.x), float(frontier.centroid.y))
            path = _path_to_frontier(env, position, target, grid)
            gain = _path_visibility(path, mean, variance, cfg)
            distance_m = max(0.0, (len(path) - 1) * resolution)
            scores[robot_idx, frontier_idx] = float(gain) - float(cfg.distance_weight) * distance_m
    return scores


__all__ = ["PipeConfig", "pipe_scores"]
