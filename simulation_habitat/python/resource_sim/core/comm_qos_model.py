from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

from .shared_ap_queue import SharedAPQueue
from .types import QoSState, ResourceInput


@dataclass
class CommQoSModel:
    base_station_xy: Tuple[float, float] = (0.0, 0.0)
    max_range_meters: float = 25.3
    base_latency_ms: float = 8.0
    max_latency_ms: float = 400.0
    max_bandwidth_mbps: float = 80.0
    max_packet_loss_rate: float = 0.45
    distance_weight: float = 0.5
    obstacle_weight: float = 0.5

    def step(self, resource_input: ResourceInput, shared_queue: SharedAPQueue) -> QoSState:
        rs = resource_input.robot_state
        bm = resource_input.belief_map
        dx = float(rs.x) - float(self.base_station_xy[0])
        dy = float(rs.y) - float(self.base_station_xy[1])
        distance = math.sqrt(dx * dx + dy * dy)

        distance_factor = min(
            float(resource_input.comm_distance_m or distance) / max(self.max_range_meters, 1e-6),
            1.0,
        )
        local_density_factor = min(max(float(bm.local_obstacle_density), 0.0), 1.0)
        blocked_ratio_factor = min(max(float(resource_input.comm_blocked_ratio), 0.0), 1.0)
        blocked_count_factor = min(max(float(resource_input.comm_obstacle_count) / 12.0, 0.0), 1.0)
        obstacle_factor = min(0.15 * local_density_factor + 0.55 * blocked_ratio_factor + 0.30 * blocked_count_factor, 1.0)
        combined = min(self.distance_weight * distance_factor + self.obstacle_weight * obstacle_factor, 1.0)

        latency_ms = self.base_latency_ms + combined * (self.max_latency_ms - self.base_latency_ms)
        bandwidth_mbps = 0.0 if distance >= self.max_range_meters else self.max_bandwidth_mbps * (1.0 - distance_factor)
        loss_rate = (combined ** 1.5) * self.max_packet_loss_rate

        if combined < 0.5:
            quality = "good"
            timeout_rate = 0.005
            connected = True
        elif combined < 0.8:
            quality = "degraded"
            timeout_rate = 0.03
            connected = True
        elif combined < 0.98:
            quality = "bad"
            timeout_rate = 0.15
            connected = True
        else:
            quality = "disconnected"
            timeout_rate = 1.0
            connected = False

        return QoSState(
            connected=connected,
            latency_ms=float(latency_ms),
            jitter_ms=max(1.0, float(latency_ms) * 0.1),
            loss_rate=float(min(max(loss_rate, 0.0), 1.0)),
            timeout_rate=float(min(max(timeout_rate, 0.0), 1.0)),
            bandwidth_mbps=float(max(bandwidth_mbps, 0.0)),
            queue_delay_ms=float(shared_queue.queue_delay_ms() if connected else float("inf")),
            quality_level=quality,
        )
