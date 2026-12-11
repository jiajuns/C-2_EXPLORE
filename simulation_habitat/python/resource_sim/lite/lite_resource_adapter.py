from __future__ import annotations

import math

import numpy as np

from st_entrygraph_lite.grid import bresenham

from resource_sim.core.types import (
    BeliefMapMetrics,
    CommMessage,
    ComputeEvents,
    ResourceInput,
    RobotState,
    WorldFeatures,
)


def default_comm_messages(frontier_count: int, map_cell_count: int) -> list[CommMessage]:
    map_bytes = int(max(map_cell_count, 1))
    frontier_bytes = int(max(frontier_count, 1) * 128)
    return [
        CommMessage(
            name="map_bundle",
            protocol="udp",
            size_bytes=min(map_bytes, 512_000),
            deadline_ms=2000.0,
            priority=4,
            msg_type="map_bundle",
        ),
        CommMessage(
            name="frontier_info",
            protocol="udp",
            size_bytes=min(frontier_bytes, 64_000),
            deadline_ms=1000.0,
            priority=5,
            msg_type="frontier_info",
        ),
        CommMessage(
            name="action_goal",
            protocol="tcp",
            size_bytes=512,
            deadline_ms=3000.0,
            priority=10,
            msg_type="action_goal",
        ),
    ]


def _grid_comm_obstacle_features(
    *,
    robot_xy: tuple[float, float],
    base_station_xy: tuple[float, float],
    occupancy_grid: np.ndarray,
    map_origin_xy: tuple[float, float],
    resolution: float,
) -> tuple[int, float, float, tuple[int, int]]:
    if resolution <= 0.0:
        return 0, 0.0, 0.0, (0, 0)

    ox, oy = map_origin_xy
    h, w = occupancy_grid.shape
    x0 = int((float(robot_xy[0]) - ox) / resolution)
    y0 = int((float(robot_xy[1]) - oy) / resolution)
    x1 = int((float(base_station_xy[0]) - ox) / resolution)
    y1 = int((float(base_station_xy[1]) - oy) / resolution)

    cells = bresenham(x0, y0, x1, y1)
    total = 0
    blocked = 0
    for gx, gy in cells:
        if 0 <= gx < w and 0 <= gy < h:
            total += 1
            if int(occupancy_grid[gy, gx]) > 0:
                blocked += 1
    ratio = float(blocked / total) if total > 0 else 0.0
    distance = math.hypot(float(robot_xy[0]) - float(base_station_xy[0]), float(robot_xy[1]) - float(base_station_xy[1]))
    return blocked, ratio, float(distance), (blocked, total)


def build_resource_input_for_robot(
    *,
    robot_name: str,
    time_s: float,
    pos: np.ndarray,
    prev_pos: np.ndarray,
    dt: float,
    local_map: np.ndarray,
    global_map: np.ndarray,
    frontier_count: int,
    frontier_cluster_count: int,
    active_frontier_count: int,
    map_resolution: float,
    map_origin_xy: tuple[float, float],
    base_station_xy: tuple[float, float] = (0.0, 0.0),
    astar_expanded_nodes: int = 0,
) -> ResourceInput:
    dt = max(float(dt), 1e-3)
    dx = float(pos[0]) - float(prev_pos[0])
    dy = float(pos[1]) - float(prev_pos[1])
    dist = math.hypot(dx, dy)
    v = dist / dt

    yaw_curr = float(pos[2]) if pos.size > 2 else 0.0
    yaw_prev = float(prev_pos[2]) if prev_pos.size > 2 else 0.0
    dyaw = yaw_curr - yaw_prev
    while dyaw > math.pi:
        dyaw -= 2.0 * math.pi
    while dyaw < -math.pi:
        dyaw += 2.0 * math.pi
    omega = float(abs(dyaw) / dt)

    rs = RobotState(
        robot_id=robot_name,
        t=float(time_s),
        x=float(pos[0]),
        y=float(pos[1]),
        z=0.0,
        yaw=float(yaw_curr),
        v=float(v),
        omega=float(omega),
        acc=float(v / dt),
        mode="moving" if v > 1e-3 else "idle",
    )

    local_arr = np.asarray(local_map, dtype=np.int16)
    global_arr = np.asarray(global_map, dtype=np.int16)

    explored_cells = int(np.count_nonzero(local_arr != -1))
    unknown_cells = int(np.count_nonzero(local_arr == -1))
    occupied_cells = int(np.count_nonzero(local_arr > 0))
    total_local_cells = max(int(local_arr.size), 1)
    local_obstacle_density = float(occupied_cells / total_local_cells)

    bm = BeliefMapMetrics(
        explored_area_m2=float(explored_cells * map_resolution * map_resolution),
        unknown_area_m2=float(unknown_cells * map_resolution * map_resolution),
        occupied_area_m2=float(occupied_cells * map_resolution * map_resolution),
        frontier_count=int(frontier_count),
        frontier_cluster_count=int(frontier_cluster_count),
        active_frontier_count=int(active_frontier_count),
        map_update_cells=max(int(dist / max(map_resolution, 1e-6)), 0),
        local_obstacle_density=local_obstacle_density,
        map_resolution=float(map_resolution),
    )

    ev = ComputeEvents(
        map_update=True,
        frontier_update=frontier_cluster_count > 0,
        global_plan=True,
        local_plan=True,
        recovery_behavior=False,
        updated_cells=bm.map_update_cells,
        frontier_cells=int(frontier_count),
        frontier_clusters=int(frontier_cluster_count),
        astar_expanded_nodes=int(max(astar_expanded_nodes, 0)),
        nav2_replan_count=0,
    )

    world = WorldFeatures(
        floor_factor=1.0,
        true_obstacle_density=float(np.count_nonzero(global_arr > 0) / max(global_arr.size, 1)),
        nearest_true_obstacle_m=0.0,
        semantic_zone="unknown",
    )

    blocked_cells, blocked_ratio, comm_distance_m, comm_link_samples = _grid_comm_obstacle_features(
        robot_xy=(float(pos[0]), float(pos[1])),
        base_station_xy=base_station_xy,
        occupancy_grid=global_arr,
        map_origin_xy=map_origin_xy,
        resolution=float(map_resolution),
    )

    messages = default_comm_messages(
        frontier_count=int(frontier_count),
        map_cell_count=int(global_arr.size),
    )

    return ResourceInput(
        robot_state=rs,
        belief_map=bm,
        world_features=world,
        compute_events=ev,
        comm_messages=messages,
        comm_obstacle_count=int(blocked_cells),
        comm_blocked_ratio=float(blocked_ratio),
        comm_distance_m=float(comm_distance_m),
        comm_link_samples=comm_link_samples,
        dt=float(dt),
    )
