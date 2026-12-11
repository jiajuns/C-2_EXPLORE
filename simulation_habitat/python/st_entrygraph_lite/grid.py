from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Set, Tuple

try:
    import numpy as np
except Exception as e:  # pragma: no cover
    raise RuntimeError("st_entrygraph_lite requires numpy") from e


GridCoord = Tuple[int, int]
GridCellRC = Tuple[int, int]


@dataclass
class OccupancyGridState:
    resolution: float
    origin_xy: Tuple[float, float]
    grid: "np.ndarray"

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    def world_to_grid(self, x: float, y: float) -> GridCoord:
        ox, oy = self.origin_xy
        gx = int((x - ox) / self.resolution)
        gy = int((y - oy) / self.resolution)
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        ox, oy = self.origin_xy
        x = (gx + 0.5) * self.resolution + ox
        y = (gy + 0.5) * self.resolution + oy
        return x, y


def bresenham(x0: int, y0: int, x1: int, y1: int) -> List[GridCoord]:
    points: List[GridCoord] = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
    return points


def cast_ray_on_gt(
    gt: "np.ndarray",
    start: GridCoord,
    end: GridCoord,
) -> Tuple[GridCoord, bool]:
    h, w = gt.shape
    path = bresenham(start[0], start[1], end[0], end[1])
    for (x, y) in path[1:]:
        if x < 0 or x >= w or y < 0 or y >= h:
            return (x, y), True
        if gt[y, x] == 1:
            return (x, y), True
    return end, False


# v11: optional numba kernel for update_from_lidar_rays (LITE_NUMBA_LIDAR=1).  It performs the
# identical sequential integer Bresenham traversal, hit test and grid writes as the pure-Python
# path below (verified cell-for-cell, see teacher_diag/test_lidar_equiv.py); off by default.
import os as _os

_NUMBA_KERNEL = None


def _get_numba_kernel():
    global _NUMBA_KERNEL
    if _NUMBA_KERNEL is None:
        import numba

        @numba.njit(cache=False)
        def _kernel(grid, gt, rays, out):
            h, w = grid.shape
            hg, wg = gt.shape
            n_out = 0
            for k in range(rays.shape[0]):
                x0 = rays[k, 0]; y0 = rays[k, 1]; x1 = rays[k, 2]; y1 = rays[k, 3]
                # --- cast_ray_on_gt: walk bresenham(x0,y0,x1,y1), skip the first point
                dx = abs(x1 - x0); dy = -abs(y1 - y0)
                sx = 1 if x0 < x1 else -1; sy = 1 if y0 < y1 else -1
                err = dx + dy; x = x0; y = y0
                hx = x1; hy = y1; hit = False
                first = True
                while True:
                    if not first:
                        if x < 0 or x >= wg or y < 0 or y >= hg:
                            hx = x; hy = y; hit = True
                            break
                        if gt[y, x] == 1:
                            hx = x; hy = y; hit = True
                            break
                    first = False
                    if x == x1 and y == y1:
                        break
                    e2 = 2 * err
                    if e2 >= dy:
                        err += dy; x += sx
                    if e2 <= dx:
                        err += dx; y += sy
                # --- cells = bresenham(x0,y0,hx,hy); mark all but the last as free-observed
                dx = abs(hx - x0); dy = -abs(hy - y0)
                sx = 1 if x0 < hx else -1; sy = 1 if y0 < hy else -1
                err = dx + dy; x = x0; y = y0
                while True:
                    if x == hx and y == hy:
                        break
                    if 0 <= x < w and 0 <= y < h:
                        out[n_out, 0] = y; out[n_out, 1] = x; n_out += 1
                        if grid[y, x] == -1:
                            grid[y, x] = 0
                    e2 = 2 * err
                    if e2 >= dy:
                        err += dy; x += sx
                    if e2 <= dx:
                        err += dx; y += sy
                if hit:
                    if 0 <= hx < w and 0 <= hy < h:
                        out[n_out, 0] = hy; out[n_out, 1] = hx; n_out += 1
                        grid[hy, hx] = 1
            return n_out

        _NUMBA_KERNEL = _kernel
    return _NUMBA_KERNEL


def _update_from_lidar_rays_numba(state, gt, rays):
    arr = np.asarray([(s[0], s[1], e[0], e[1]) for s, e in rays], dtype=np.int64).reshape(-1, 4)
    if arr.shape[0] == 0:
        return set()
    span = int(np.abs(arr[:, 2] - arr[:, 0]).max() + np.abs(arr[:, 3] - arr[:, 1]).max()) + 2
    out = np.empty((arr.shape[0] * span, 2), dtype=np.int64)
    n = _get_numba_kernel()(state.grid, np.ascontiguousarray(gt), arr, out)
    return set(map(tuple, out[:n].tolist()))


def update_from_lidar_rays(
    state: OccupancyGridState,
    gt: "np.ndarray",
    rays: Sequence[Tuple[GridCoord, GridCoord]],
) -> Set[GridCellRC]:
    if _lidar_fix_enabled():  # LITE_LIDAR_FIX v1
        return _update_from_lidar_rays_prefix(state, gt, rays)
    if _os.environ.get("LITE_NUMBA_LIDAR") == "1" or _os.environ.get("LITE_V11_FAST") == "1":
        return _update_from_lidar_rays_numba(state, gt, rays)
    return _update_from_lidar_rays_py(state, gt, rays)


def _update_from_lidar_rays_py(
    state: OccupancyGridState,
    gt: "np.ndarray",
    rays: Sequence[Tuple[GridCoord, GridCoord]],
) -> Set[GridCellRC]:
    """Apply grid ray casts and return actually observed ``(row, col)`` cells.

    The returned set contains both in-bounds free-ray cells and occupied hit
    cells.  It is deliberately based on the physical ray traversal rather than
    on ``grid_after - grid_before``: observing an already-known cell is still a
    real observation event and is required for an honest redundancy metric.
    """

    h, w = state.grid.shape
    observed_cells: Set[GridCellRC] = set()
    for s, e in rays:
        hit_cell, hit = cast_ray_on_gt(gt, s, e)
        cells = bresenham(s[0], s[1], hit_cell[0], hit_cell[1])
        for (x, y) in cells[:-1]:
            if 0 <= x < w and 0 <= y < h:
                observed_cells.add((int(y), int(x)))
                if state.grid[y, x] == -1:
                    state.grid[y, x] = 0
        if hit:
            x, y = hit_cell
            if 0 <= x < w and 0 <= y < h:
                observed_cells.add((int(y), int(x)))
                state.grid[y, x] = 1
    return observed_cells


def update_from_range_scan(
    state: OccupancyGridState,
    pose_xy_yaw: Tuple[float, float, float],
    angles: "np.ndarray",
    ranges_m: "np.ndarray",
    hit_mask: "np.ndarray",
    max_range_m: float,
) -> Set[GridCellRC]:
    """Apply a measured range scan and return observed ``(row, col)`` cells."""

    x, y, yaw = pose_xy_yaw
    sx, sy = state.world_to_grid(float(x), float(y))
    h, w = state.grid.shape
    observed_cells: Set[GridCellRC] = set()

    ranges = np.asarray(ranges_m, dtype=np.float32).reshape(-1)
    hits = np.asarray(hit_mask, dtype=bool).reshape(-1)
    beam_angles = np.asarray(angles, dtype=np.float32).reshape(-1)
    if ranges.shape[0] != beam_angles.shape[0] or hits.shape[0] != beam_angles.shape[0]:
        raise ValueError("range scan shapes must match lidar angles")

    for angle, measured_range, hit in zip(beam_angles.tolist(), ranges.tolist(), hits.tolist()):
        distance = float(measured_range) if bool(hit) else float(max_range_m)
        ex = float(x) + distance * float(np.cos(float(yaw) + float(angle)))
        ey = float(y) + distance * float(np.sin(float(yaw) + float(angle)))
        gx, gy = state.world_to_grid(ex, ey)
        cells = bresenham(sx, sy, gx, gy)
        free_cells = cells[:-1] if hit and cells else cells
        for cx, cy in free_cells:
            if 0 <= cx < w and 0 <= cy < h:
                observed_cells.add((int(cy), int(cx)))
                if state.grid[cy, cx] == -1:
                    state.grid[cy, cx] = 0
        if hit and cells:
            hx, hy = cells[-1]
            if 0 <= hx < w and 0 <= hy < h:
                observed_cells.add((int(hy), int(hx)))
                state.grid[hy, hx] = 1
    return observed_cells


def make_lidar_rays(
    state: OccupancyGridState,
    pose_xy_yaw: Tuple[float, float, float],
    angles: "np.ndarray",
    max_range_m: float,
) -> List[Tuple[GridCoord, GridCoord]]:
    x, y, yaw = pose_xy_yaw
    sx, sy = state.world_to_grid(x, y)
    end_world = np.stack(
        [
            x + max_range_m * np.cos(yaw + angles),
            y + max_range_m * np.sin(yaw + angles),
        ],
        axis=-1,
    )
    ends: List[Tuple[GridCoord, GridCoord]] = []
    for ex, ey in end_world:
        gx, gy = state.world_to_grid(float(ex), float(ey))
        ends.append(((sx, sy), (gx, gy)))
    return ends


# LITE_LIDAR_FIX v1 -- env-gated ray-prefix fix (see apply_lidar_fix.py). Off by default.
import os as _lf_os


def _lidar_fix_enabled() -> bool:
    return _lf_os.environ.get("LITE_LIDAR_FIX") == "1"


def _update_from_lidar_rays_prefix(state, gt, rays):
    """Mark only the checked ray prefix before the first blocking cell (no re-rasterisation)."""
    h, w = state.grid.shape
    hg, wg = gt.shape
    observed_cells = set()
    for s, e in rays:
        path = bresenham(s[0], s[1], e[0], e[1])
        stop = None
        for idx in range(1, len(path)):
            x, y = path[idx]
            if x < 0 or x >= wg or y < 0 or y >= hg or gt[y, x] == 1:
                stop = idx
                break
        free_cells = path[:stop] if stop is not None else path[:-1]
        for (x, y) in free_cells:
            if 0 <= x < w and 0 <= y < h:
                observed_cells.add((int(y), int(x)))
                if state.grid[y, x] == -1:
                    state.grid[y, x] = 0
        if stop is not None:
            x, y = path[stop]
            if 0 <= x < w and 0 <= y < h:
                observed_cells.add((int(y), int(x)))
                state.grid[y, x] = 1
    return observed_cells
