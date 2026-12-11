from __future__ import annotations

from dataclasses import dataclass

from .types import ComputeOutput, ResourceInput


@dataclass
class ComputeModel:
    base_load: float = 0.10
    map_update_per_cell: float = 0.000001
    frontier_per_cell: float = 0.000002
    frontier_per_cluster: float = 0.0005
    astar_per_expanded_node: float = 0.000003
    nav2_replan_cost: float = 0.02
    local_plan_cost: float = 0.01
    recovery_cost: float = 0.08
    cpu_base_w: float = 8.0
    cpu_dynamic_w: float = 20.0
    overloaded_cpu: float = 0.90

    def step(self, resource_input: ResourceInput) -> ComputeOutput:
        ev = resource_input.compute_events
        load = self.base_load
        load += self.map_update_per_cell * max(int(ev.updated_cells), 0)
        load += self.frontier_per_cell * max(int(ev.frontier_cells), 0)
        load += self.frontier_per_cluster * max(int(ev.frontier_clusters), 0)
        load += self.astar_per_expanded_node * max(int(ev.astar_expanded_nodes), 0)
        load += self.nav2_replan_cost * max(int(ev.nav2_replan_count), 0)
        if ev.local_plan:
            load += self.local_plan_cost
        if ev.recovery_behavior:
            load += self.recovery_cost

        cpu_util = min(max(load, 0.0), 1.0)
        compute_delay_ms = 5.0 + 95.0 * cpu_util
        memory_mb = 200.0 + 800.0 * cpu_util
        compute_power_w = self.cpu_base_w + self.cpu_dynamic_w * cpu_util

        return ComputeOutput(
            cpu_util=float(cpu_util),
            memory_mb=float(memory_mb),
            compute_delay_ms=float(compute_delay_ms),
            compute_power_w=float(compute_power_w),
            overloaded=bool(cpu_util >= self.overloaded_cpu),
        )
