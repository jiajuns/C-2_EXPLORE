"""Fast A* planner backed by a C extension with optional grid downsampling."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .planner import PlanResult

_LIB: Optional[ctypes.CDLL] = None
_LIB_DIR = Path(__file__).resolve().parent


def _inflate_occupied_mask(
    occupied: np.ndarray,
    radius_cells: float,
) -> np.ndarray:
    """Return an Euclidean disk inflation without a scipy dependency."""

    source = np.asarray(occupied, dtype=bool)
    radius = float(max(radius_cells, 0.0))
    if radius <= 0.0 or not bool(source.any()):
        return source.copy()
    limit = int(np.ceil(radius))
    height, width = source.shape
    inflated = source.copy()
    for delta_y in range(-limit, limit + 1):
        for delta_x in range(-limit, limit + 1):
            if float(np.hypot(delta_x, delta_y)) > radius + 1.0e-12:
                continue
            source_y0 = max(0, -delta_y)
            source_y1 = min(height, height - delta_y)
            source_x0 = max(0, -delta_x)
            source_x1 = min(width, width - delta_x)
            if source_y0 >= source_y1 or source_x0 >= source_x1:
                continue
            inflated[
                source_y0 + delta_y : source_y1 + delta_y,
                source_x0 + delta_x : source_x1 + delta_x,
            ] |= source[source_y0:source_y1, source_x0:source_x1]
    return inflated


def belief_free_planning_grid(
    belief_grid: np.ndarray,
    *,
    resolution: float,
    inflation_radius_m: float = 0.0,
    ground_truth_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build the explicit binary grid used by belief-limited planning.

    Only cells observed as free (value ``0``) are traversable. Unknown cells
    are blocked but are not themselves inflated, so an observed free frontier
    cell remains a legal goal. Known obstacles are inflated by the configured
    robot footprint. When ground truth is supplied it can only remove cells
    from the traversable set; this is the execution-time collision constraint,
    never a source of extra free-space information.
    """

    belief = np.asarray(belief_grid)
    if belief.ndim != 2:
        raise ValueError("belief_grid must be a 2-D occupancy grid")
    resolution_m = float(resolution)
    radius_m = float(inflation_radius_m)
    if not np.isfinite(resolution_m) or resolution_m <= 0.0:
        raise ValueError("resolution must be finite and positive")
    if not np.isfinite(radius_m) or radius_m < 0.0:
        raise ValueError("inflation_radius_m must be finite and non-negative")

    observed_free = belief == 0
    occupied = belief > 0
    if ground_truth_grid is not None:
        ground_truth = np.asarray(ground_truth_grid)
        if ground_truth.shape != belief.shape:
            raise ValueError("ground_truth_grid must match belief_grid shape")
        physical_obstacle = ground_truth != 0
        observed_free &= ~physical_obstacle
        occupied |= physical_obstacle

    inflated = _inflate_occupied_mask(occupied, radius_m / resolution_m)
    traversable = observed_free & ~inflated
    return np.where(traversable, 0, 1).astype(np.int8, copy=False)


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    so_path = _LIB_DIR / "libfast_astar.so"
    c_path = _LIB_DIR / "fast_astar.c"

    if not so_path.exists() or so_path.stat().st_mtime < c_path.stat().st_mtime:
        subprocess.check_call(
            ["gcc", "-shared", "-O2", "-fPIC", "-o", str(so_path), str(c_path), "-lm"],
            cwd=str(_LIB_DIR),
        )

    _LIB = ctypes.CDLL(str(so_path))

    # int fast_astar(const int8_t *grid, int width, int height,
    #                int sx, int sy, int gx, int gy,
    #                int *path_out, int max_pts, float *length_out)
    _LIB.fast_astar.restype = ctypes.c_int
    _LIB.fast_astar.argtypes = [
        ctypes.POINTER(ctypes.c_int8),  # grid
        ctypes.c_int,                    # width
        ctypes.c_int,                    # height
        ctypes.c_int,                    # sx
        ctypes.c_int,                    # sy
        ctypes.c_int,                    # gx
        ctypes.c_int,                    # gy
        ctypes.POINTER(ctypes.c_int),    # path_out
        ctypes.c_int,                    # max_pts
        ctypes.POINTER(ctypes.c_float),  # length_out
    ]
    return _LIB


def downsample_grid(grid: np.ndarray, factor: int) -> np.ndarray:
    """Max-pool downsampling: if ANY cell in a block is occupied, result is occupied."""
    h, w = grid.shape
    dh, dw = h // factor, w // factor
    cropped = grid[: dh * factor, : dw * factor]
    return cropped.reshape(dh, factor, dw, factor).max(axis=(1, 3)).astype(np.int8)


def upscale_path(points: np.ndarray, factor: int) -> list:
    """Map path points from downsampled grid back to original grid coords.

    Each downsampled cell (dx, dy) maps to original cell (dx*factor, dy*factor).
    Returns a list of (x, y) tuples in the original grid.
    """
    if len(points) == 0:
        return []
    return [(int(p[0]) * factor, int(p[1]) * factor) for p in points]


def _run_astar_c(
    grid: np.ndarray, sx: int, sy: int, gx: int, gy: int
) -> Optional[Tuple[list, float]]:
    """Run C A* on a grid. Returns (path_points, length_cells) or None."""
    lib = _get_lib()
    h, w = grid.shape
    n = w * h

    # Flatten grid to contiguous int8
    flat = np.ascontiguousarray(grid, dtype=np.int8)
    grid_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))

    # Output buffer: max path = n points (worst case)
    max_pts = min(n, 200000)
    path_buf = (ctypes.c_int * (max_pts * 2))()
    length_out = ctypes.c_float()

    count = lib.fast_astar(
        grid_ptr, w, h,
        sx, sy, gx, gy,
        path_buf, max_pts, ctypes.byref(length_out),
    )

    if count <= 0:
        return None

    pts = [(path_buf[i * 2], path_buf[i * 2 + 1]) for i in range(count)]
    return pts, float(length_out.value)


def fast_astar_on_grid(
    gt: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    resolution: float,
    downsample: int = 2,
) -> Optional[PlanResult]:
    """Drop-in replacement for astar_on_grid with C acceleration + downsampling.

    Args:
        gt: occupancy grid (0=free, >=1=occupied)
        start: (gx, gy) grid coordinate
        goal: (gx, gy) grid coordinate
        resolution: meters per cell of the ORIGINAL grid
        downsample: downsampling factor (1 = no downsampling)

    Returns:
        PlanResult with path in ORIGINAL grid coordinates and length in meters,
        or None if no path exists.
    """
    h, w = gt.shape
    sx, sy = int(start[0]), int(start[1])
    gx, gy = int(goal[0]), int(goal[1])

    # Bounds check
    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        return None
    if gt[sy, sx] >= 1 or gt[gy, gx] >= 1:
        return None

    if downsample > 1:
        ds_gt = downsample_grid(gt, downsample)
        ds_sx, ds_sy = sx // downsample, sy // downsample
        ds_gx, ds_gy = gx // downsample, gy // downsample

        # Clamp to downsampled bounds
        ds_h, ds_w = ds_gt.shape
        ds_sx = max(0, min(ds_sx, ds_w - 1))
        ds_sy = max(0, min(ds_sy, ds_h - 1))
        ds_gx = max(0, min(ds_gx, ds_w - 1))
        ds_gy = max(0, min(ds_gy, ds_h - 1))

        # Check validity in downsampled grid
        if ds_gt[ds_sy, ds_sx] >= 1 or ds_gt[ds_gy, ds_gx] >= 1:
            # Fallback: try on full grid
            result = _run_astar_c(gt, sx, sy, gx, gy)
        else:
            result = _run_astar_c(ds_gt, ds_sx, ds_sy, ds_gx, ds_gy)
            if result is not None:
                ds_pts, ds_length = result
                orig_pts = upscale_path(ds_pts, downsample)
                orig_length = ds_length * downsample * resolution
                return PlanResult(path=orig_pts, length_m=orig_length)
            else:
                # Blocked in downsampled grid — try full resolution
                result = _run_astar_c(gt, sx, sy, gx, gy)

    else:
        result = _run_astar_c(gt, sx, sy, gx, gy)

    if result is None:
        return None

    pts, length_cells = result
    return PlanResult(path=pts, length_m=length_cells * resolution)
