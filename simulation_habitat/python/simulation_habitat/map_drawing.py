"""Shared 2D map drawing utilities for exploration visualization.

Used by both lite_live_window.py and visualize_scorer.py to ensure
consistent map rendering. Changes here automatically sync to both.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
except ImportError:
    plt = None  # type: ignore
    Axes = None  # type: ignore


# Default color cycle for robots
ROBOT_COLORS = ["red", "blue", "green", "orange", "purple", "brown", "pink", "gray"]

# Pastel colors for topological graph regions (matches memory_visualization.py)
REGION_COLORS = ["#ff8080", "#80ff80", "#8080ff", "#ffff80", "#ff80ff", "#80ffff"]


def draw_occupancy_grid(
    ax: "Axes",
    occ: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    *,
    coloring: str = "rgb",
    alpha: float = 1.0,
) -> None:
    """Draw occupancy grid on an axes.

    Args:
        ax: matplotlib Axes
        occ: occupancy grid, values: -1=unknown, 0=free, 1=occupied
        x_min, x_max, y_min, y_max: world coordinate bounds
        coloring: 'rgb' for colored (gray/white/black) or 'gray_r' for inverted grayscale
        alpha: image alpha
    """
    if coloring == "rgb":
        img = np.zeros((occ.shape[0], occ.shape[1], 3), dtype=np.uint8)
        img[occ == -1] = (110, 110, 110)  # unknown = gray
        img[occ == 0] = (245, 245, 245)   # free = white
        img[occ == 1] = (15, 15, 15)      # occupied = black
        ax.imshow(
            img,
            origin="lower",
            extent=[x_min, x_max, y_min, y_max],
            interpolation="nearest",
            alpha=alpha,
        )
    else:
        ax.imshow(
            occ,
            cmap="gray_r",
            origin="lower",
            alpha=alpha,
            extent=[x_min, x_max, y_min, y_max],
            interpolation="nearest",
        )


def draw_frontiers(
    ax: "Axes",
    frontiers: Sequence[Mapping[str, Any]],
    *,
    marker: str = "o",
    color: str = "#ff9800",
    size: float = 24,
    alpha: float = 0.9,
) -> None:
    """Draw frontier centroids on an axes."""
    if not frontiers:
        return
    fx = [float(f["centroid"][0]) for f in frontiers]
    fy = [float(f["centroid"][1]) for f in frontiers]
    ax.scatter(fx, fy, s=size, c=color, marker=marker, alpha=alpha, zorder=5)


def draw_visited_nodes(
    ax: "Axes",
    visited_nodes: Sequence[Mapping[str, Any]],
    *,
    show_labels: bool = True,
    show_edges: bool = True,
    alpha: float = 0.7,
    colors: Optional[List[str]] = None,
) -> None:
    """Draw topological graph (visited regions) on an axes.

    Args:
        ax: matplotlib Axes
        visited_nodes: list of dicts with keys: region_id, pos, area, neighbors, visited
        show_labels: draw R{id} labels
        show_edges: draw adjacency edges
        alpha: marker alpha
        colors: per-region colors, defaults to REGION_COLORS
    """
    if not visited_nodes:
        return
    if colors is None:
        colors = REGION_COLORS

    region_map = {n["region_id"]: n for n in visited_nodes}

    # Adjacency edges
    if show_edges:
        drawn_edges: set[tuple[int, int]] = set()
        for node in visited_nodes:
            rid = node["region_id"]
            pos = node["pos"]
            for nid in node.get("neighbors", set()):
                edge = (min(rid, nid), max(rid, nid))
                if edge in drawn_edges:
                    continue
                drawn_edges.add(edge)
                neighbor = region_map.get(nid)
                if neighbor is None:
                    continue
                npos = neighbor["pos"]
                ax.plot(
                    [float(pos[0]), float(npos[0])],
                    [float(pos[1]), float(npos[1])],
                    "-", color="#999999", linewidth=0.8, alpha=0.4, zorder=3,
                )

    # Region centroids
    for node in visited_nodes:
        rid = node["region_id"]
        pos = node["pos"]
        x, y = float(pos[0]), float(pos[1])
        color = colors[rid % len(colors)]
        visited = node.get("visited", True)

        if visited:
            ax.plot(x, y, "o", color=color, markersize=8, alpha=alpha, zorder=6)
        else:
            ax.plot(x, y, "o", markerfacecolor="none", markeredgecolor=color,
                    markersize=8, markeredgewidth=1.5, alpha=alpha, zorder=6)

        if show_labels:
            area = node.get("area", 0.0)
            ax.text(
                x + 0.06, y + 0.06, f"R{rid}",
                fontsize=6, color=color, fontweight="bold", alpha=0.8, zorder=7,
            )


def draw_robots(
    ax: "Axes",
    robot_positions: Mapping[str, Any],
    *,
    robot_trajectories: Optional[Mapping[str, np.ndarray]] = None,
    robot_last_plans: Optional[Mapping[str, np.ndarray]] = None,
    last_goal_positions: Optional[Mapping[str, Any]] = None,
    actions: Optional[Mapping[str, int]] = None,
    frontiers: Optional[Sequence[Mapping[str, Any]]] = None,
    colors: Optional[List[str]] = None,
    show_trajectories: bool = True,
    show_plans: bool = True,
    show_goals: bool = True,
    show_action_arrows: bool = False,
    selected_robot: Optional[str] = None,
) -> None:
    """Draw robots with trajectories, plans, goals, and action arrows.

    Args:
        ax: matplotlib Axes
        robot_positions: {robot_name: [x, y, ...]}
        robot_trajectories: {robot_name: ndarray of (x,y) points}
        robot_last_plans: {robot_name: ndarray of (x,y) points from A*}
        last_goal_positions: {robot_name: [x, y] or None}
        actions: {robot_name: frontier_index} for action arrows
        frontiers: list of frontier dicts with 'centroid' key
        colors: per-robot colors, defaults to ROBOT_COLORS
        show_trajectories: draw historical trajectory
        show_plans: draw last A* plan path
        show_goals: draw goal positions
        show_action_arrows: draw arrows to selected frontiers
        selected_robot: robot name to highlight with *
    """
    if colors is None:
        colors = ROBOT_COLORS

    for idx, rname in enumerate(robot_positions):
        pos = np.asarray(robot_positions[rname], dtype=np.float32).reshape(-1)
        if pos.size < 2:
            continue
        color = colors[idx % len(colors)]
        x, y = float(pos[0]), float(pos[1])

        # Trajectory (solid, faded)
        if show_trajectories and robot_trajectories:
            traj = np.asarray(robot_trajectories.get(rname, []), dtype=np.float32).reshape((-1, 2))
            if traj.shape[0] >= 2:
                ax.plot(traj[:, 0], traj[:, 1], "-", color=color, linewidth=1.4, alpha=0.35)

        # Last A* plan (dashed, bold)
        if show_plans and robot_last_plans:
            plan = np.asarray(robot_last_plans.get(rname, []), dtype=np.float32).reshape((-1, 2))
            if plan.shape[0] >= 2:
                ax.plot(plan[:, 0], plan[:, 1], "--", color=color, linewidth=2.0, alpha=0.9)

        # Robot position
        ax.plot(x, y, "o", color=color, markersize=12, zorder=10)
        label = rname + (" *" if rname == selected_robot else "")
        ax.text(x + 0.08, y + 0.08, label, fontsize=8, color=color, fontweight="bold")

        # Goal
        if show_goals and last_goal_positions:
            goal = last_goal_positions.get(rname)
            if goal is not None:
                gx, gy = float(goal[0]), float(goal[1])
                ax.plot(gx, gy, "x", color=color, markersize=10, markeredgewidth=2, zorder=9)
                ax.plot([x, gx], [y, gy], ":", color=color, alpha=0.5, linewidth=1)

        # Action arrow to selected frontier
        if show_action_arrows and actions and frontiers and rname in actions:
            aidx = actions[rname]
            if aidx < len(frontiers):
                tx = float(frontiers[aidx]["centroid"][0])
                ty = float(frontiers[aidx]["centroid"][1])
                ax.annotate(
                    "", xy=(tx, ty), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color=color, lw=2, alpha=0.7),
                )


def draw_map_snapshot(
    ax: "Axes",
    snapshot: Mapping[str, Any],
    *,
    title: str = "",
    coloring: str = "rgb",
    show_trajectories: bool = True,
    show_plans: bool = True,
    show_goals: bool = True,
    show_action_arrows: bool = False,
    show_visited_nodes: bool = True,
    actions: Optional[Mapping[str, int]] = None,
    frontiers_override: Optional[Sequence[Mapping[str, Any]]] = None,
    colors: Optional[List[str]] = None,
    selected_robot: Optional[str] = None,
) -> None:
    """Draw a complete map snapshot on an axes.

    This is the main entry point for drawing a full exploration state.
    Accepts the same snapshot dict format as get_visualization_state().

    Args:
        ax: matplotlib Axes
        snapshot: dict with keys: global_map, map_bounds_xy, selected_frontiers,
                  robot_positions, robot_trajectories, robot_last_plans,
                  last_goal_positions, visited_nodes
        title: axes title
        coloring: 'rgb' or 'gray_r' for occupancy grid
        show_trajectories: draw historical trajectories
        show_plans: draw last A* plan paths
        show_goals: draw goal positions
        show_action_arrows: draw arrows from robots to selected frontiers
        show_visited_nodes: draw topological graph (visited regions + adjacency)
        actions: {robot_name: frontier_index} for action arrows
        frontiers_override: use this frontier list instead of snapshot's selected_frontiers
        colors: per-robot colors list
        selected_robot: robot name to highlight
    """
    ax.clear()
    if title:
        ax.set_title(title, fontsize=11)

    occ = snapshot.get("global_map")
    bounds = snapshot.get("map_bounds_xy")
    if bounds is not None:
        (x_min, x_max), (y_min, y_max) = bounds
    else:
        x_min, x_max, y_min, y_max = 0.0, 1.0, 0.0, 1.0

    # Occupancy grid
    if isinstance(occ, np.ndarray) and occ.size > 0:
        draw_occupancy_grid(ax, occ, x_min, x_max, y_min, y_max, coloring=coloring)
    else:
        ax.text(0.5, 0.5, "No map", ha="center", va="center", transform=ax.transAxes)

    # Frontiers
    frontiers = frontiers_override if frontiers_override is not None else list(snapshot.get("selected_frontiers", []) or [])
    draw_frontiers(ax, frontiers)

    # Visited topological graph
    if show_visited_nodes:
        visited_nodes = snapshot.get("visited_nodes")
        if visited_nodes:
            draw_visited_nodes(ax, visited_nodes)

    # Robots
    draw_robots(
        ax,
        snapshot.get("robot_positions", {}),
        robot_trajectories=snapshot.get("robot_trajectories"),
        robot_last_plans=snapshot.get("robot_last_plans"),
        last_goal_positions=snapshot.get("last_goal_positions"),
        actions=actions,
        frontiers=frontiers,
        colors=colors,
        show_trajectories=show_trajectories,
        show_plans=show_plans,
        show_goals=show_goals,
        show_action_arrows=show_action_arrows,
        selected_robot=selected_robot,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
