from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
except Exception as e:  # pragma: no cover
    raise RuntimeError("st_entrygraph_lite requires numpy") from e


GridCoord = Tuple[int, int]


@dataclass(frozen=True)
class PlanResult:
    path: List[GridCoord]
    length_m: float


def _neighbors8(x: int, y: int) -> List[Tuple[int, int, float]]:
    return [
        (x - 1, y, 1.0),
        (x + 1, y, 1.0),
        (x, y - 1, 1.0),
        (x, y + 1, 1.0),
        (x - 1, y - 1, 1.41421356237),
        (x - 1, y + 1, 1.41421356237),
        (x + 1, y - 1, 1.41421356237),
        (x + 1, y + 1, 1.41421356237),
    ]


def astar_on_grid(
    gt: "np.ndarray",
    start: GridCoord,
    goal: GridCoord,
    resolution: float,
) -> Optional[PlanResult]:
    h, w = gt.shape
    sx, sy = start
    gx, gy = goal
    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        return None
    if gt[sy, sx] == 1 or gt[gy, gx] == 1:
        return None

    def heuristic(ax: int, ay: int) -> float:
        return ((ax - gx) ** 2 + (ay - gy) ** 2) ** 0.5

    open_heap: List[Tuple[float, GridCoord]] = []
    heapq.heappush(open_heap, (0.0, (sx, sy)))
    came_from: Dict[GridCoord, GridCoord] = {}
    g_score: Dict[GridCoord, float] = {(sx, sy): 0.0}

    while open_heap:
        _, (cx, cy) = heapq.heappop(open_heap)
        if (cx, cy) == (gx, gy):
            path: List[GridCoord] = [(gx, gy)]
            while path[-1] in came_from:
                path.append(came_from[path[-1]])
            path.reverse()
            length_cells = g_score[(gx, gy)]
            return PlanResult(path=path, length_m=length_cells * resolution)

        for nx, ny, cost in _neighbors8(cx, cy):
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            if gt[ny, nx] == 1:
                continue
            tentative = g_score[(cx, cy)] + cost
            if tentative < g_score.get((nx, ny), float("inf")):
                came_from[(nx, ny)] = (cx, cy)
                g_score[(nx, ny)] = tentative
                f = tentative + heuristic(nx, ny)
                heapq.heappush(open_heap, (f, (nx, ny)))

    return None


def weighted_astar_on_grid(
    gt: "np.ndarray",
    cost_grid: "np.ndarray",
    start: GridCoord,
    goal: GridCoord,
    resolution: float,
    *,
    downsample: int = 2,
    max_expansions: int = 30000,
) -> Optional[PlanResult]:
    """Admissible soft-cost A* on a binary traversability grid + continuous cell costs (>= 1.0).

    Downsamples via max-pool on both occupancy (conservative) and cell cost so
    narrow hazards are preserved while keeping search fast (~1-3 ms on HM3D).
    """
    h, w = gt.shape
    sx, sy = int(start[0]), int(start[1])
    gx, gy = int(goal[0]), int(goal[1])
    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        return None
    if gt[sy, sx] >= 1 or gt[gy, gx] >= 1:
        return None

    factor = max(1, int(downsample))
    if factor > 1 and h >= factor * 2 and w >= factor * 2:
        dh, dw = h // factor, w // factor
        ds_gt = gt[: dh * factor, : dw * factor].reshape(dh, factor, dw, factor).max(axis=(1, 3))
        ds_cost = cost_grid[: dh * factor, : dw * factor].reshape(dh, factor, dw, factor).max(axis=(1, 3))
        ds_sx = max(0, min(sx // factor, dw - 1))
        ds_sy = max(0, min(sy // factor, dh - 1))
        ds_gx = max(0, min(gx // factor, dw - 1))
        ds_gy = max(0, min(gy // factor, dh - 1))
        if ds_gt[ds_sy, ds_sx] < 1 and ds_gt[ds_gy, ds_gx] < 1:
            sub = _weighted_astar_core(
                ds_gt, ds_cost, (ds_sx, ds_sy), (ds_gx, ds_gy),
                resolution * factor, max_expansions=max_expansions,
            )
            if sub is not None:
                orig_pts = [(int(p[0]) * factor, int(p[1]) * factor) for p in sub.path]
                if orig_pts:
                    orig_pts[0] = (sx, sy)
                    orig_pts[-1] = (gx, gy)
                return PlanResult(path=orig_pts, length_m=float(sub.length_m))

    return _weighted_astar_core(
        gt, cost_grid, (sx, sy), (gx, gy), resolution, max_expansions=max_expansions
    )


def _weighted_astar_core(
    gt: "np.ndarray",
    cost_grid: "np.ndarray",
    start: GridCoord,
    goal: GridCoord,
    resolution: float,
    *,
    max_expansions: int = 30000,
) -> Optional[PlanResult]:
    h, w = gt.shape
    sx, sy = start
    gx, gy = goal
    if gt[sy, sx] >= 1 or gt[gy, gx] >= 1:
        return None
    if (sx, sy) == (gx, gy):
        return PlanResult(path=[(sx, sy)], length_m=0.0)

    # Admissible heuristic since cost_grid >= 1.0 everywhere.
    open_heap: List[Tuple[float, int, int]] = [(float(((sx - gx) ** 2 + (sy - gy) ** 2) ** 0.5), sx, sy)]
    came_from: Dict[GridCoord, GridCoord] = {}
    g_score: Dict[GridCoord, float] = {(sx, sy): 0.0}
    euclid_len: Dict[GridCoord, float] = {(sx, sy): 0.0}
    closed: set = set()
    neighbors = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.41421356237), (-1, 1, 1.41421356237),
        (1, -1, 1.41421356237), (1, 1, 1.41421356237),
    )
    expansions = 0
    while open_heap and expansions < max_expansions:
        _, cx, cy = heapq.heappop(open_heap)
        if (cx, cy) in closed:
            continue
        closed.add((cx, cy))
        expansions += 1
        if cx == gx and cy == gy:
            path: List[GridCoord] = [(gx, gy)]
            while path[-1] in came_from:
                path.append(came_from[path[-1]])
            path.reverse()
            return PlanResult(path=path, length_m=euclid_len[(gx, gy)] * resolution)

        cur_g = g_score[(cx, cy)]
        cur_l = euclid_len[(cx, cy)]
        for dx, dy, step_d in neighbors:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h) or gt[ny, nx] >= 1:
                continue
            cell_mult = float(cost_grid[ny, nx])
            if cell_mult < 1.0:
                cell_mult = 1.0
            tentative_g = cur_g + step_d * cell_mult
            nk = (nx, ny)
            if tentative_g < g_score.get(nk, float("inf")):
                came_from[nk] = (cx, cy)
                g_score[nk] = tentative_g
                euclid_len[nk] = cur_l + step_d
                h_val = ((nx - gx) ** 2 + (ny - gy) ** 2) ** 0.5
                heapq.heappush(open_heap, (tentative_g + h_val, nx, ny))
    return None
