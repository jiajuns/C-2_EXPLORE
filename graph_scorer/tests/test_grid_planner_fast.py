"""Unit tests for Stage 1 same-step A* reuse and Stage 2 Numba bit-exact kernel."""

from __future__ import annotations

import importlib.util
import warnings

import numpy as np
import pytest

from graph_scorer import grid_planner as gp


def _make_corridor_grid(seed: int = 0, height: int = 41, width: int = 53) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = (rng.random((height, width)) < 0.22).astype(np.int8)
    # Carve a narrow 1-cell doorway across the center to force downsample=2 -> 1 fallback.
    mid_x = width // 2
    grid[:, mid_x] = 1
    grid[height // 2, mid_x] = 0
    grid[2:height - 2, 2] = 0
    grid[2:height - 2, width - 3] = 0
    grid[height // 2, 2:width - 2] = 0
    return grid


def test_same_step_cache_hits_and_defensive_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPH_SCORER_ASTAR_CACHE", "1")
    monkeypatch.setenv("GRAPH_SCORER_ASTAR_NUMBA", "0")
    gp.reset_astar_cache()

    grid = _make_corridor_grid(seed=1)
    r1 = gp.fast_astar_on_grid(grid, (2, 2), (50, 38), resolution=0.1, downsample=2)
    r2 = gp.fast_astar_on_grid(grid, (2, 2), (50, 38), resolution=0.1, downsample=2)
    assert r1 is not None and r2 is not None
    assert r1.path == r2.path
    assert r1.length_m == r2.length_m

    st = gp.get_astar_cache_stats()
    assert st["calls"] == 2
    assert st["hits"] == 1
    assert st["misses"] == 1
    assert st["grid_resets"] == 1
    assert st["py_calls"] >= 1
    assert st["numba_calls"] == 0

    # Mutating returned path must not corrupt cached entry.
    r1.path.append((999, 999))
    r3 = gp.fast_astar_on_grid(grid, (2, 2), (50, 38), resolution=0.1, downsample=2)
    assert r3 is not None
    assert r3.path == r2.path


def test_cache_invalidates_on_inplace_grid_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPH_SCORER_ASTAR_CACHE", "1")
    monkeypatch.setenv("GRAPH_SCORER_ASTAR_NUMBA", "0")
    gp.reset_astar_cache()

    grid = np.zeros((15, 15), dtype=np.int8)
    r1 = gp.fast_astar_on_grid(grid, (1, 1), (13, 13), resolution=0.1, downsample=1)
    assert r1 is not None

    # Block the entire center column in-place (same Python object id(grid)!).
    grid[:, 7] = 1
    r2 = gp.fast_astar_on_grid(grid, (1, 1), (13, 13), resolution=0.1, downsample=1)
    assert r2 is None

    st = gp.get_astar_cache_stats()
    assert st["grid_resets"] == 2
    assert st["hits"] == 0


def test_numba_backend_invocation_and_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPH_SCORER_ASTAR_CACHE", "0")
    gp._reset_backend_state_for_tests()
    gp.reset_astar_cache()
    has_numba = importlib.util.find_spec("numba") is not None

    if has_numba:
        monkeypatch.setenv("GRAPH_SCORER_ASTAR_NUMBA", "1")
        info = gp.warmup_astar_backend(strict=True)
        assert info["active_backend"] == "numba"
        assert info["warmed_up"] is True
        assert info["error"] is None

    rng = np.random.default_rng(7)
    for seed in (0, 1, 2):
        grid = _make_corridor_grid(seed=seed, height=45, width=57)
        free_yx = np.argwhere(grid == 0)
        idx = rng.integers(0, len(free_yx), size=(25, 2))
        queries = [
            ((int(free_yx[a, 1]), int(free_yx[a, 0])), (int(free_yx[b, 1]), int(free_yx[b, 0])))
            for a, b in idx
        ]
        queries.extend(
            [
                ((2, 2), (2, 2)),
                ((-1, 0), (2, 2)),
                ((2, 2), (grid.shape[1] + 1, 2)),
                ((grid.shape[1] // 2, 0), (2, 2)),
            ]
        )

        for ds in (2, 1):
            for start, goal in queries:
                monkeypatch.setenv("GRAPH_SCORER_ASTAR_NUMBA", "0")
                res_py = gp.fast_astar_on_grid(grid, start, goal, resolution=0.1, downsample=ds)

                monkeypatch.setenv("GRAPH_SCORER_ASTAR_NUMBA", "1")
                res_nb = gp.fast_astar_on_grid(grid, start, goal, resolution=0.1, downsample=ds)

                if res_py is None:
                    assert res_nb is None
                else:
                    assert res_nb is not None
                    assert res_nb.path == res_py.path
                    assert res_nb.length_m == res_py.length_m

    st = gp.get_astar_cache_stats()
    if has_numba:
        # Must actually have invoked the Numba backend, never silently bypassed it.
        assert st["numba_calls"] > 0
        assert gp.get_astar_backend_info()["active_backend"] == "numba"


def test_numba_startup_failure_is_visible_and_strict_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPH_SCORER_ASTAR_CACHE", "0")
    monkeypatch.setenv("GRAPH_SCORER_ASTAR_NUMBA", "1")
    monkeypatch.delenv("GRAPH_SCORER_ASTAR_NUMBA_STRICT", raising=False)
    gp._reset_backend_state_for_tests()
    gp.reset_astar_cache()

    def _boom():
        raise RuntimeError("simulated numba JIT failure")

    monkeypatch.setattr(gp, "_compile_numba_astar_fn", _boom)

    # Non-strict mode: must warn visibly, record python_fallback + error, and still return valid path (NOT None).
    with pytest.warns(RuntimeWarning, match="simulated numba JIT failure"):
        info = gp.warmup_astar_backend(strict=False)
    assert info["active_backend"] == "python_fallback"
    assert info["warmed_up"] is True
    assert "simulated numba JIT failure" in (info["error"] or "")

    grid = np.zeros((10, 10), dtype=np.int8)
    res = gp.fast_astar_on_grid(grid, (0, 0), (9, 9), resolution=0.1, downsample=1)
    assert res is not None and res.path[0] == (0, 0) and res.path[-1] == (9, 9)
    assert gp.get_astar_cache_stats()["py_calls"] == 1
    assert gp.get_astar_cache_stats()["numba_calls"] == 0

    # Strict mode via argument must raise loudly.
    with pytest.raises(RuntimeError, match="strict=True"):
        gp.warmup_astar_backend(strict=True)

    # Strict mode via env var on fresh startup must raise loudly on first call.
    gp._reset_backend_state_for_tests()
    monkeypatch.setenv("GRAPH_SCORER_ASTAR_NUMBA_STRICT", "1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(RuntimeError, match="simulated numba JIT failure"):
            gp.fast_astar_on_grid(grid, (0, 0), (9, 9), resolution=0.1, downsample=1)

    gp._reset_backend_state_for_tests()
