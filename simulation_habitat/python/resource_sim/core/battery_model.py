from __future__ import annotations

from dataclasses import dataclass

from .types import BatteryOutput, ResourceInput


@dataclass
class BatteryModel:
    capacity_wh: float = 12.7
    initial_soc: float = 1.0
    low_threshold: float = 0.20
    critical_threshold: float = 0.08
    idle_w: float = 25.1
    sensor_w: float = 8.0
    comm_base_w: float = 1.5
    compute_base_w: float = 8.0
    a0: float = 5.0
    a1: float = 8.0
    a2: float = 4.0
    a3: float = 2.0
    a4: float = 1.5
    k_cpu: float = 20.0
    k_data: float = 0.001
    k_bad_link: float = 1.2

    def __post_init__(self) -> None:
        self._soc = float(self.initial_soc)

    def reset(self, soc: float | None = None) -> None:
        self._soc = float(self.initial_soc if soc is None else soc)

    def step(self, resource_input: ResourceInput, cpu_util: float, link_degradation: float, data_rate_bytes: float) -> BatteryOutput:
        rs = resource_input.robot_state
        wf = resource_input.world_features
        dt = max(float(resource_input.dt), 1e-3)

        floor_factor = max(float(wf.floor_factor), 0.1)
        motion_power = floor_factor * (
            self.a0
            + self.a1 * abs(float(rs.v))
            + self.a2 * (float(rs.v) ** 2)
            + self.a3 * abs(float(rs.omega))
            + self.a4 * abs(float(rs.acc))
        )
        compute_power = self.compute_base_w + self.k_cpu * max(cpu_util, 0.0)
        comm_power = self.comm_base_w + self.k_data * max(data_rate_bytes, 0.0) + self.k_bad_link * max(link_degradation, 0.0)
        total_power = self.idle_w + self.sensor_w + motion_power + compute_power + comm_power

        energy_used_wh = total_power * dt / 3600.0
        self._soc = max(0.0, self._soc - energy_used_wh / max(self.capacity_wh, 1e-6))

        return BatteryOutput(
            soc=float(self._soc),
            total_power_w=float(total_power),
            motion_power_w=float(motion_power),
            sensor_power_w=float(self.sensor_w),
            compute_power_w=float(compute_power),
            comm_power_w=float(comm_power),
            energy_used_wh=float(energy_used_wh),
            low_battery=bool(self._soc <= self.low_threshold),
            critical_battery=bool(self._soc <= self.critical_threshold),
        )
