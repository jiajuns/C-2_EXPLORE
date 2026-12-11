from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class RobotState:
    robot_id: str
    t: float
    x: float
    y: float
    z: float
    yaw: float
    v: float
    omega: float
    acc: float
    mode: str = "moving"


@dataclass
class BeliefMapMetrics:
    explored_area_m2: float = 0.0
    unknown_area_m2: float = 0.0
    occupied_area_m2: float = 0.0
    frontier_count: int = 0
    frontier_cluster_count: int = 0
    active_frontier_count: int = 0
    map_update_cells: int = 0
    local_obstacle_density: float = 0.0
    map_resolution: float = 0.05


@dataclass
class WorldFeatures:
    floor_factor: float = 1.0
    true_obstacle_density: float = 0.0
    nearest_true_obstacle_m: float = 0.0
    semantic_zone: str = "unknown"


@dataclass
class ComputeEvents:
    map_update: bool = False
    frontier_update: bool = False
    global_plan: bool = False
    local_plan: bool = False
    recovery_behavior: bool = False
    updated_cells: int = 0
    frontier_cells: int = 0
    frontier_clusters: int = 0
    astar_expanded_nodes: int = 0
    nav2_replan_count: int = 0


@dataclass
class CommMessage:
    name: str
    protocol: str
    size_bytes: int
    deadline_ms: float
    priority: int
    msg_type: str


@dataclass
class ResourceInput:
    robot_state: RobotState
    belief_map: BeliefMapMetrics
    world_features: WorldFeatures
    compute_events: ComputeEvents
    comm_messages: List[CommMessage] = field(default_factory=list)
    comm_obstacle_count: int = 0
    comm_blocked_ratio: float = 0.0
    comm_distance_m: float = 0.0
    comm_link_samples: Tuple[int, int] = (0, 0)
    dt: float = 0.1


@dataclass
class BatteryOutput:
    soc: float
    total_power_w: float
    motion_power_w: float
    sensor_power_w: float
    compute_power_w: float
    comm_power_w: float
    energy_used_wh: float
    low_battery: bool
    critical_battery: bool


@dataclass
class ComputeOutput:
    cpu_util: float
    memory_mb: float
    compute_delay_ms: float
    compute_power_w: float
    overloaded: bool


@dataclass
class QoSState:
    connected: bool
    latency_ms: float
    jitter_ms: float
    loss_rate: float
    timeout_rate: float
    bandwidth_mbps: float
    queue_delay_ms: float
    quality_level: str


@dataclass
class CommDecision:
    delivered: bool
    dropped: bool
    timeout: bool
    delay_ms: float
    reason: str


@dataclass
class CommunicationOutput:
    qos: QoSState
    delivered_messages: int
    dropped_messages: int
    timeout_messages: int
    avg_latency_ms: float
    message_loss_rate: float
    effective_bandwidth_mbps: float
    disconnected: bool


@dataclass
class ResourceOutput:
    battery: BatteryOutput
    compute: ComputeOutput
    communication: CommunicationOutput
    degrade_mode: str = "normal"
