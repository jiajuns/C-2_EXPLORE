"""Computation status simulation for the lite environment.

Models CPU/GPU usage and task load based on exploration complexity
(frontier count, robot count).  No ROS dependency.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ComputationStatus:
    cpu_usage_percent: float = 10.0
    gpu_usage_percent: float = -1.0  # -1 = no GPU
    task_load_percent: float = 0.0
    current_tasks: int = 0
    max_tasks: int = 10


@dataclass
class ComputationSimulator:
    """Global computation resource simulator."""

    base_cpu: float = 10.0  # % idle CPU
    per_frontier_cpu: float = 0.5  # % per frontier
    per_robot_cpu: float = 3.0  # % per robot
    max_tasks: int = 10

    def update(self, frontier_count: int, robot_count: int) -> ComputationStatus:
        """Update computation status.  cpu_usage_percent is clamped to [0, 100]
        so that graph_scorer's normalized compute = 1.0 - cpu/500 is in [0.8, 1.0]."""
        cpu = self.base_cpu + self.per_frontier_cpu * frontier_count + self.per_robot_cpu * robot_count
        cpu = max(0.0, min(cpu, 100.0))

        current_tasks = min(robot_count + frontier_count // 5, self.max_tasks)
        task_load = (current_tasks / max(self.max_tasks, 1)) * 100.0

        return ComputationStatus(
            cpu_usage_percent=float(cpu),
            gpu_usage_percent=-1.0,  # no GPU model
            task_load_percent=float(task_load),
            current_tasks=int(current_tasks),
            max_tasks=int(self.max_tasks),
        )
