"""Communication QoS simulation for the lite environment.

Pure-math port of SenseSimulation/src/communication_simulation.
Models latency, bandwidth, packet-loss, and connection status as a
function of distance to a base station and obstacle count along the
line of sight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import numpy as np
import yaml

from .grid import bresenham


@dataclass
class CommunicationQoS:
    latency_ms: float = 5.0
    packet_loss_percent: float = 0.0
    bandwidth_mbps: float = 100.0
    connection_status: int = 2  # 0=disconnected, 1=connecting, 2=connected


@dataclass
class CommunicationSimulator:
    """Per-robot communication quality simulator."""

    base_station_xy: Tuple[float, float] = (0.0, 0.0)
    max_range_meters: float = 42.5
    base_latency_ms: float = 5.0
    max_latency_ms: float = 500.0
    max_bandwidth_mbps: float = 100.0
    max_packet_loss_percent: float = 50.0
    max_obstacles_count: int = 10
    obstacle_threshold: int = 1  # grid cell >= this is obstacle (for int8 occupancy)
    distance_weight: float = 0.6
    obstacle_weight: float = 0.4

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "CommunicationSimulator":
        """Load config from a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        comm_cfg = cfg.get("communication", cfg)
        base_xy = comm_cfg.get("base_station_xy", [0.0, 0.0])
        # Clamp max_bandwidth_mbps to [0, 100] so normalized bandwidth <= 1.0
        max_bw = min(float(comm_cfg.get("max_bandwidth_mbps", 100.0)), 100.0)
        return cls(
            base_station_xy=(float(base_xy[0]), float(base_xy[1])),
            max_range_meters=float(comm_cfg.get("max_range_meters", 42.5)),
            base_latency_ms=float(comm_cfg.get("base_latency_ms", 5.0)),
            max_latency_ms=float(comm_cfg.get("max_latency_ms", 500.0)),
            max_bandwidth_mbps=max_bw,
            max_packet_loss_percent=float(comm_cfg.get("max_packet_loss_percent", 50.0)),
            max_obstacles_count=int(comm_cfg.get("max_obstacles_count", 10)),
            obstacle_threshold=int(comm_cfg.get("obstacle_threshold", 1)),
            distance_weight=float(comm_cfg.get("distance_weight", 0.6)),
            obstacle_weight=float(comm_cfg.get("obstacle_weight", 0.4)),
        )

    def update(
        self,
        robot_x: float,
        robot_y: float,
        occupancy_grid: Optional[np.ndarray] = None,
        grid_to_world: Optional[Callable[[int, int], Tuple[float, float]]] = None,
        resolution: Optional[float] = None,
        map_origin_xy: Optional[Tuple[float, float]] = None,
    ) -> CommunicationQoS:
        """Compute QoS metrics for current robot position.

        Args:
            robot_x, robot_y: robot world position
            occupancy_grid: optional np.ndarray (int8/int16), grid[row, col]
            grid_to_world: callable (gx, gy) -> (wx, wy)
            resolution: cell size in meters
            map_origin_xy: (ox, oy) world coords of grid origin
        """
        # Distance to base station
        dx = robot_x - self.base_station_xy[0]
        dy = robot_y - self.base_station_xy[1]
        distance = math.sqrt(dx * dx + dy * dy)

        # Obstacle count via ray-casting
        obstacle_count = 0
        if (
            occupancy_grid is not None
            and map_origin_xy is not None
            and resolution is not None
            and resolution > 0
        ):
            obstacle_count = self._count_obstacles_on_ray(
                robot_x, robot_y, occupancy_grid, map_origin_xy, resolution
            )

        return self._calculate_qos(distance, obstacle_count)

    def _count_obstacles_on_ray(
        self,
        robot_x: float,
        robot_y: float,
        grid: np.ndarray,
        origin_xy: Tuple[float, float],
        resolution: float,
    ) -> int:
        h, w = grid.shape
        ox, oy = origin_xy

        x0 = int((robot_x - ox) / resolution)
        y0 = int((robot_y - oy) / resolution)
        x1 = int((self.base_station_xy[0] - ox) / resolution)
        y1 = int((self.base_station_xy[1] - oy) / resolution)

        count = 0
        for gx, gy in bresenham(x0, y0, x1, y1):
            if 0 <= gx < w and 0 <= gy < h:
                if int(grid[gy, gx]) >= self.obstacle_threshold:
                    count += 1
        return count

    def _calculate_qos(self, distance: float, obstacle_count: int) -> CommunicationQoS:
        distance_factor = min(distance / max(self.max_range_meters, 1e-6), 1.0)
        obstacle_factor = min(obstacle_count / max(self.max_obstacles_count, 1), 1.0)

        combined = min(
            self.distance_weight * distance_factor + self.obstacle_weight * obstacle_factor,
            1.0,
        )

        latency = self.base_latency_ms + combined * (self.max_latency_ms - self.base_latency_ms)
        packet_loss = (combined ** 1.5) * self.max_packet_loss_percent

        if distance >= self.max_range_meters:
            bandwidth = 0.0
        else:
            bandwidth = self.max_bandwidth_mbps * (1.0 - distance / self.max_range_meters)

        if combined < 0.5:
            status = 2  # CONNECTED
        elif combined < 0.8:
            status = 1  # CONNECTING
        else:
            status = 0  # DISCONNECTED

        return CommunicationQoS(
            latency_ms=float(latency),
            packet_loss_percent=float(packet_loss),
            bandwidth_mbps=float(bandwidth),
            connection_status=int(status),
        )
