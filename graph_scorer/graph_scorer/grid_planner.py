"""Portable 8-connected belief-grid A* used by deployment features.

The Lite runtime has an optional C implementation.  Deployment packages may
not include that extension, so this module preserves the same downsample/fallback
and distance semantics in pure Python.
"""

from __future__ import annotations

import heapq
import logging
import math
import os
import threading
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


GridCoord = Tuple[int, int]


@dataclass(frozen=True)
class PlanResult:
    path: List[GridCoord]
    length_m: float


# Thread-local single-grid same-step A* result cache and Numba scratch buffers.
# Keyed strictly by exact grid content (shape + byte-identical np.array_equal
# check against a single owned copy, NEVER by id(grid)), so cross-scene,
# cross-step, and cross-thread stale hits are structurally impossible.
_TLS = threading.local()
_ASTAR_CACHE_STATS: Dict[str, int] = {
    "calls": 0,
    "hits": 0,
    "misses": 0,
    "grid_resets": 0,
    "numba_calls": 0,
    "py_calls": 0,
}


def _get_tls_state() -> Any:
    if not hasattr(_TLS, "last_grid_copy"):
        _TLS.last_grid_copy = None
        _TLS.last_downsampled = {}
        _TLS.last_plan_cache = {}
        _TLS.scratch_cap = 0
        _TLS.seen_stamp = None
        _TLS.g_score = None
        _TLS.closed = None
        _TLS.parent = None
        _TLS.stamp = 0
    return _TLS


def reset_astar_cache() -> None:
    """Clear the thread-local same-step A* cache and reset instrumentation counters."""
    st = _get_tls_state()
    st.last_grid_copy = None
    st.last_downsampled.clear()
    st.last_plan_cache.clear()
    for k in _ASTAR_CACHE_STATS:
        _ASTAR_CACHE_STATS[k] = 0


def get_astar_cache_stats() -> Dict[str, int]:
    """Return copy of same-step A* cache counters."""
    return dict(_ASTAR_CACHE_STATS)


_DIAG_COST = 1.41421356237

_NEIGHBORS = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, _DIAG_COST),
    (-1, 1, _DIAG_COST),
    (1, -1, _DIAG_COST),
    (1, 1, _DIAG_COST),
)

_NUMBA_ASTAR_FN: Any = None
_NUMBA_INIT_ATTEMPTED: bool = False
_ACTIVE_BACKEND: str = "uninitialized"
_BACKEND_ERROR: Optional[str] = None
_BACKEND_WARMED_UP: bool = False
_BACKEND_LOCK = threading.Lock()


def _astar_cells_numba_impl(
    grid: np.ndarray,
    start_x: int,
    start_y: int,
    goal_x: int,
    goal_y: int,
    seen_stamp: np.ndarray,
    g_score: np.ndarray,
    closed: np.ndarray,
    parent: np.ndarray,
    stamp: int,
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """Bit-exact float64 8-connected A* matching pure-Python _astar_cells_py."""
    height = grid.shape[0]
    width = grid.shape[1]
    empty = np.empty(0, dtype=np.int32)
    if (
        start_x < 0
        or start_x >= width
        or start_y < 0
        or start_y >= height
        or goal_x < 0
        or goal_x >= width
        or goal_y < 0
        or goal_y >= height
    ):
        return empty, empty, 0.0, False
    if grid[start_y, start_x] >= 1 or grid[goal_y, goal_x] >= 1:
        return empty, empty, 0.0, False

    start_idx = start_y * width + start_x
    seen_stamp[start_idx] = stamp
    g_score[start_idx] = 0.0
    closed[start_idx] = 0
    parent[start_idx] = -1

    heap_cap = 1024
    n_cells = height * width
    if n_cells < heap_cap:
        heap_cap = n_cells if n_cells > 16 else 16
    heap_f = np.empty(heap_cap, dtype=np.float64)
    heap_x = np.empty(heap_cap, dtype=np.int32)
    heap_y = np.empty(heap_cap, dtype=np.int32)
    heap_f[0] = 0.0
    heap_x[0] = start_x
    heap_y[0] = start_y
    heap_size = 1

    # Exact _NEIGHBORS order and diagonal constant as _astar_cells_py.
    dx_arr = (-1, 1, 0, 0, -1, -1, 1, 1)
    dy_arr = (0, 0, -1, 1, -1, 1, -1, 1)
    cost_arr = (
        1.0,
        1.0,
        1.0,
        1.0,
        1.41421356237,
        1.41421356237,
        1.41421356237,
        1.41421356237,
    )

    while heap_size > 0:
        cur_x = int(heap_x[0])
        cur_y = int(heap_y[0])
        heap_size -= 1
        if heap_size > 0:
            last_f = heap_f[heap_size]
            last_x = int(heap_x[heap_size])
            last_y = int(heap_y[heap_size])
            pos = 0
            while True:
                left = (pos << 1) + 1
                if left >= heap_size:
                    break
                best = left
                best_f = heap_f[left]
                best_x = int(heap_x[left])
                best_y = int(heap_y[left])
                right = left + 1
                if right < heap_size:
                    rf = heap_f[right]
                    rx = int(heap_x[right])
                    ry = int(heap_y[right])
                    if rf < best_f or (
                        rf == best_f
                        and (rx < best_x or (rx == best_x and ry < best_y))
                    ):
                        best = right
                        best_f = rf
                        best_x = rx
                        best_y = ry
                if best_f < last_f or (
                    best_f == last_f
                    and (best_x < last_x or (best_x == last_x and best_y < last_y))
                ):
                    heap_f[pos] = best_f
                    heap_x[pos] = best_x
                    heap_y[pos] = best_y
                    pos = best
                else:
                    break
            heap_f[pos] = last_f
            heap_x[pos] = last_x
            heap_y[pos] = last_y

        cur_idx = cur_y * width + cur_x
        if closed[cur_idx] != 0:
            continue
        if cur_x == goal_x and cur_y == goal_y:
            plen = 0
            walk = cur_idx
            while walk != -1:
                plen += 1
                walk = int(parent[walk])
            out_x = np.empty(plen, dtype=np.int32)
            out_y = np.empty(plen, dtype=np.int32)
            walk = cur_idx
            k = plen - 1
            while walk != -1:
                out_y[k] = walk // width
                out_x[k] = walk - out_y[k] * width
                walk = int(parent[walk])
                k -= 1
            return out_x, out_y, float(g_score[cur_idx]), True

        closed[cur_idx] = 1
        cur_g = g_score[cur_idx]

        for d_i in range(8):
            nx = cur_x + dx_arr[d_i]
            ny = cur_y + dy_arr[d_i]
            if nx < 0 or nx >= width or ny < 0 or ny >= height:
                continue
            if grid[ny, nx] >= 1:
                continue
            n_idx = ny * width + nx
            tentative = cur_g + cost_arr[d_i]
            if seen_stamp[n_idx] == stamp:
                if closed[n_idx] != 0:
                    continue
                if tentative >= g_score[n_idx]:
                    continue
            else:
                seen_stamp[n_idx] = stamp
                closed[n_idx] = 0
            parent[n_idx] = cur_idx
            g_score[n_idx] = tentative
            heuristic = math.hypot(float(nx - goal_x), float(ny - goal_y))
            nf = tentative + heuristic

            if heap_size >= heap_cap:
                new_cap = heap_cap * 2
                new_f = np.empty(new_cap, dtype=np.float64)
                new_x = np.empty(new_cap, dtype=np.int32)
                new_y = np.empty(new_cap, dtype=np.int32)
                for k in range(heap_size):
                    new_f[k] = heap_f[k]
                    new_x[k] = heap_x[k]
                    new_y[k] = heap_y[k]
                heap_f = new_f
                heap_x = new_x
                heap_y = new_y
                heap_cap = new_cap

            pos = heap_size
            heap_size += 1
            while pos > 0:
                p = (pos - 1) >> 1
                pf = heap_f[p]
                px = int(heap_x[p])
                py = int(heap_y[p])
                if nf < pf or (
                    nf == pf and (nx < px or (nx == px and ny < py))
                ):
                    heap_f[pos] = pf
                    heap_x[pos] = px
                    heap_y[pos] = py
                    pos = p
                else:
                    break
            heap_f[pos] = nf
            heap_x[pos] = nx
            heap_y[pos] = ny

    return empty, empty, 0.0, False


def _reset_backend_state_for_tests() -> None:
    """Reset module-level Numba backend state (intended for unit tests only)."""
    global _NUMBA_ASTAR_FN, _NUMBA_INIT_ATTEMPTED, _ACTIVE_BACKEND, _BACKEND_ERROR, _BACKEND_WARMED_UP
    with _BACKEND_LOCK:
        _NUMBA_ASTAR_FN = None
        _NUMBA_INIT_ATTEMPTED = False
        _ACTIVE_BACKEND = "uninitialized"
        _BACKEND_ERROR = None
        _BACKEND_WARMED_UP = False


def get_astar_backend_info() -> Dict[str, Any]:
    """Return active A* backend telemetry for startup verification & provenance."""
    return {
        "requested_numba": os.environ.get("GRAPH_SCORER_ASTAR_NUMBA", "0") != "0",
        "strict_numba": os.environ.get("GRAPH_SCORER_ASTAR_NUMBA_STRICT", "0") == "1",
        "cache_enabled": os.environ.get("GRAPH_SCORER_ASTAR_CACHE", "1") != "0",
        "active_backend": _ACTIVE_BACKEND,
        "warmed_up": _BACKEND_WARMED_UP,
        "error": _BACKEND_ERROR,
        "numba_calls": int(_ASTAR_CACHE_STATS["numba_calls"]),
        "py_calls": int(_ASTAR_CACHE_STATS["py_calls"]),
    }


def _compile_numba_astar_fn() -> Any:
    from numba import njit  # type: ignore

    try:
        return njit(cache=True, fastmath=False)(_astar_cells_numba_impl)
    except Exception as cache_exc:
        warnings.warn(
            f"[grid_planner] Numba cache=True failed ({type(cache_exc).__name__}: {cache_exc}); retrying cache=False",
            RuntimeWarning,
            stacklevel=3,
        )
        logger.warning(
            "Numba A* cache=True failed (%s: %s); retrying cache=False",
            type(cache_exc).__name__,
            cache_exc,
        )
        return njit(cache=False, fastmath=False)(_astar_cells_numba_impl)


def _run_numba_astar_fn(
    fn: Any,
    grid: np.ndarray,
    start: GridCoord,
    goal: GridCoord,
) -> Optional[Tuple[List[GridCoord], float]]:
    grid_c = np.ascontiguousarray(grid, dtype=np.int8)
    height, width = grid_c.shape
    n_cells = int(height * width)
    st = _get_tls_state()
    if st.scratch_cap < n_cells:
        st.seen_stamp = np.zeros(n_cells, dtype=np.int32)
        st.g_score = np.empty(n_cells, dtype=np.float64)
        st.closed = np.empty(n_cells, dtype=np.uint8)
        st.parent = np.empty(n_cells, dtype=np.int32)
        st.scratch_cap = n_cells
        st.stamp = 0
    st.stamp += 1
    if st.stamp >= 2_000_000_000:
        st.seen_stamp.fill(0)
        st.stamp = 1
    out_x, out_y, length_cells, found = fn(
        grid_c,
        int(start[0]),
        int(start[1]),
        int(goal[0]),
        int(goal[1]),
        st.seen_stamp,
        st.g_score,
        st.closed,
        st.parent,
        int(st.stamp),
    )
    if not found:
        return None
    path = list(zip(out_x.tolist(), out_y.tolist()))
    return path, float(length_cells)


def warmup_astar_backend(*, strict: bool = False) -> Dict[str, Any]:
    """Pre-compile and self-verify the A* backend before rollouts begin.

    Makes Numba startup or JIT compilation failures explicitly visible via
    warning/log + recorded backend metadata, and raises RuntimeError when
    ``strict=True`` or ``GRAPH_SCORER_ASTAR_NUMBA_STRICT=1`` so first-call JIT
    errors can never be silently swallowed as unreachable paths upstream.
    """
    global _NUMBA_ASTAR_FN, _NUMBA_INIT_ATTEMPTED, _ACTIVE_BACKEND, _BACKEND_ERROR, _BACKEND_WARMED_UP
    requested_numba = os.environ.get("GRAPH_SCORER_ASTAR_NUMBA", "0") != "0"
    effective_strict = bool(
        strict or os.environ.get("GRAPH_SCORER_ASTAR_NUMBA_STRICT", "0") == "1"
    )
    if not requested_numba:
        with _BACKEND_LOCK:
            _ACTIVE_BACKEND = "python_disabled"
            _BACKEND_ERROR = None
            _BACKEND_WARMED_UP = True
        return get_astar_backend_info()

    with _BACKEND_LOCK:
        if _BACKEND_WARMED_UP and _NUMBA_ASTAR_FN is not None:
            _ACTIVE_BACKEND = "numba"
            return get_astar_backend_info()
        if _NUMBA_INIT_ATTEMPTED and _NUMBA_ASTAR_FN is None:
            if effective_strict:
                raise RuntimeError(
                    f"Numba A* backend required (strict=True) but initialization previously failed: {_BACKEND_ERROR}"
                )
            return get_astar_backend_info()

        _NUMBA_INIT_ATTEMPTED = True
        try:
            fn = _compile_numba_astar_fn()
            # Force full JIT compilation AND verify exact parity on a 8x8 smoke grid.
            smoke = np.zeros((8, 8), dtype=np.int8)
            smoke[1:7, 4] = 1
            smoke[4, 4] = 0
            res_nb = _run_numba_astar_fn(fn, smoke, (0, 0), (7, 7))
            res_py = _astar_cells_py(smoke, (0, 0), (7, 7))
            if res_nb != res_py:
                raise RuntimeError(
                    f"Numba A* warmup parity mismatch: nb={res_nb!r} vs py={res_py!r}"
                )
            _NUMBA_ASTAR_FN = fn
            _ACTIVE_BACKEND = "numba"
            _BACKEND_ERROR = None
            _BACKEND_WARMED_UP = True
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            _NUMBA_ASTAR_FN = None
            _ACTIVE_BACKEND = "python_fallback"
            _BACKEND_ERROR = err_msg
            _BACKEND_WARMED_UP = True
            warnings.warn(
                f"[grid_planner] Numba A* backend initialization failed ({err_msg}); falling back to pure Python",
                RuntimeWarning,
                stacklevel=2,
            )
            logger.warning(
                "Numba A* backend initialization failed (%s); falling back to pure Python",
                err_msg,
            )
            if effective_strict:
                raise RuntimeError(
                    f"Numba A* backend required (strict=True) but failed: {err_msg}"
                ) from exc
    return get_astar_backend_info()


def _get_numba_astar_fn() -> Any:
    if not _BACKEND_WARMED_UP or (_NUMBA_ASTAR_FN is None and not _NUMBA_INIT_ATTEMPTED):
        warmup_astar_backend(strict=False)
    return _NUMBA_ASTAR_FN


def _astar_cells_numba(
    grid: np.ndarray,
    start: GridCoord,
    goal: GridCoord,
) -> Optional[Tuple[List[GridCoord], float]]:
    fn = _get_numba_astar_fn()
    if fn is None:
        raise RuntimeError(
            f"Numba A* backend unavailable ({_BACKEND_ERROR or 'not initialized'})"
        )
    return _run_numba_astar_fn(fn, grid, start, goal)


def belief_free_planning_grid(
    belief_grid: np.ndarray,
    *,
    resolution: float,
    inflation_radius_m: float = 0.0,
) -> np.ndarray:
    """Convert a ternary belief map into an explicit binary planning grid.

    Unknown cells are blocked, while only observed obstacles are inflated.
    This keeps free frontier boundary cells selectable and prevents A* from
    silently traversing value ``-1`` as the legacy planner does.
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

    occupied = belief > 0
    radius_cells = radius_m / resolution_m
    if radius_cells > 0.0 and bool(occupied.any()):
        source = occupied
        inflated = source.copy()
        limit = int(np.ceil(radius_cells))
        height, width = source.shape
        for delta_y in range(-limit, limit + 1):
            for delta_x in range(-limit, limit + 1):
                if (
                    float(np.hypot(delta_x, delta_y))
                    > radius_cells + 1.0e-12
                ):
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
    else:
        inflated = occupied
    traversable = (belief == 0) & ~inflated
    return np.where(traversable, 0, 1).astype(np.int8, copy=False)


def _astar_cells_py(
    grid: np.ndarray,
    start: GridCoord,
    goal: GridCoord,
) -> Optional[Tuple[List[GridCoord], float]]:
    height, width = grid.shape
    start_x, start_y = int(start[0]), int(start[1])
    goal_x, goal_y = int(goal[0]), int(goal[1])
    if not (
        0 <= start_x < width
        and 0 <= start_y < height
        and 0 <= goal_x < width
        and 0 <= goal_y < height
    ):
        return None
    if grid[start_y, start_x] >= 1 or grid[goal_y, goal_x] >= 1:
        return None

    start_cell = (start_x, start_y)
    goal_cell = (goal_x, goal_y)
    open_heap: List[Tuple[float, GridCoord]] = [(0.0, start_cell)]
    came_from: Dict[GridCoord, GridCoord] = {}
    g_score: Dict[GridCoord, float] = {start_cell: 0.0}
    closed = set()

    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal_cell:
            path = [current]
            while path[-1] in came_from:
                path.append(came_from[path[-1]])
            path.reverse()
            return path, float(g_score[current])
        closed.add(current)
        current_x, current_y = current
        for delta_x, delta_y, cost in _NEIGHBORS:
            neighbor = (current_x + delta_x, current_y + delta_y)
            neighbor_x, neighbor_y = neighbor
            if not (0 <= neighbor_x < width and 0 <= neighbor_y < height):
                continue
            if grid[neighbor_y, neighbor_x] >= 1 or neighbor in closed:
                continue
            tentative = g_score[current] + cost
            if tentative >= g_score.get(neighbor, float("inf")):
                continue
            came_from[neighbor] = current
            g_score[neighbor] = tentative
            heuristic = float(
                np.hypot(neighbor_x - goal_x, neighbor_y - goal_y)
            )
            heapq.heappush(open_heap, (tentative + heuristic, neighbor))
    return None


def _astar_cells(
    grid: np.ndarray,
    start: GridCoord,
    goal: GridCoord,
) -> Optional[Tuple[List[GridCoord], float]]:
    if os.environ.get("GRAPH_SCORER_ASTAR_NUMBA", "0") != "0":
        fn = _get_numba_astar_fn()
        if fn is not None:
            _ASTAR_CACHE_STATS["numba_calls"] += 1
            return _run_numba_astar_fn(fn, grid, start, goal)
    elif not _BACKEND_WARMED_UP:
        warmup_astar_backend(strict=False)
    _ASTAR_CACHE_STATS["py_calls"] += 1
    return _astar_cells_py(grid, start, goal)


def _downsample_grid(grid: np.ndarray, factor: int) -> Optional[np.ndarray]:
    height, width = grid.shape
    down_height, down_width = height // factor, width // factor
    if down_height <= 0 or down_width <= 0:
        return None
    cropped = grid[: down_height * factor, : down_width * factor]
    return (
        cropped.reshape(down_height, factor, down_width, factor)
        .max(axis=(1, 3))
        .astype(np.int8)
    )


def fast_astar_on_grid(
    grid: np.ndarray,
    start: GridCoord,
    goal: GridCoord,
    resolution: float,
    downsample: int = 2,
) -> Optional[PlanResult]:
    """Match the Lite fast-A* public contract without a compiled extension."""
    grid = np.asarray(grid, dtype=np.int8)
    if grid.ndim != 2:
        return None
    height, width = grid.shape
    start_x, start_y = int(start[0]), int(start[1])
    goal_x, goal_y = int(goal[0]), int(goal[1])
    if not (
        0 <= start_x < width
        and 0 <= start_y < height
        and 0 <= goal_x < width
        and 0 <= goal_y < height
    ):
        return None
    if grid[start_y, start_x] >= 1 or grid[goal_y, goal_x] >= 1:
        return None

    res_f = float(resolution)
    factor = max(int(downsample), 1)
    use_cache = os.environ.get("GRAPH_SCORER_ASTAR_CACHE", "1") != "0"
    _ASTAR_CACHE_STATS["calls"] += 1
    cache_key = (start_x, start_y, goal_x, goal_y, res_f, factor)
    st = _get_tls_state()

    if use_cache:
        same_grid = (
            st.last_grid_copy is not None
            and st.last_grid_copy.shape == grid.shape
            and bool(np.array_equal(st.last_grid_copy, grid))
        )
        if not same_grid:
            st.last_grid_copy = grid.copy()
            st.last_downsampled.clear()
            st.last_plan_cache.clear()
            _ASTAR_CACHE_STATS["grid_resets"] += 1
        elif cache_key in st.last_plan_cache:
            _ASTAR_CACHE_STATS["hits"] += 1
            cached = st.last_plan_cache[cache_key]
            if cached is None:
                return None
            return PlanResult(path=list(cached.path), length_m=cached.length_m)
        _ASTAR_CACHE_STATS["misses"] += 1

    result: Optional[PlanResult] = None
    if factor > 1:
        if use_cache and factor in st.last_downsampled:
            reduced = st.last_downsampled[factor]
        else:
            reduced = _downsample_grid(grid, factor)
            if use_cache:
                st.last_downsampled[factor] = reduced
        if reduced is not None:
            reduced_height, reduced_width = reduced.shape
            reduced_start = (
                min(start_x // factor, reduced_width - 1),
                min(start_y // factor, reduced_height - 1),
            )
            reduced_goal = (
                min(goal_x // factor, reduced_width - 1),
                min(goal_y // factor, reduced_height - 1),
            )
            if (
                reduced[reduced_start[1], reduced_start[0]] < 1
                and reduced[reduced_goal[1], reduced_goal[0]] < 1
            ):
                planned = _astar_cells(reduced, reduced_start, reduced_goal)
                if planned is not None:
                    path, length_cells = planned
                    result = PlanResult(
                        path=[(x * factor, y * factor) for x, y in path],
                        length_m=float(length_cells * factor * res_f),
                    )

    if result is None:
        planned = _astar_cells(grid, (start_x, start_y), (goal_x, goal_y))
        if planned is not None:
            path, length_cells = planned
            result = PlanResult(
                path=path,
                length_m=float(length_cells * res_f),
            )

    if use_cache:
        st.last_plan_cache[cache_key] = (
            None
            if result is None
            else PlanResult(path=list(result.path), length_m=result.length_m)
        )
    return result
