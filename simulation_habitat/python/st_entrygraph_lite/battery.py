"""Battery / power simulation for the lite environment.

Pure-math port of SenseSimulation/src/battery_simulation.
No ROS dependency.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import yaml


@dataclass
class PowerStatus:
    soc_percent: float = 100.0
    power_consumption_rate: float = 0.0  # W, positive = discharge
    low_battery_warning: bool = False


@dataclass
class BatterySimulator:
    """Per-robot battery simulator."""

    # Consumption rates (W)
    base_consumption_rate: float = 30.0
    motion_consumption_rate: float = 45.0
    angular_consumption_rate: float = 15.0

    # Capacity
    battery_capacity_wh: float = 10.0  # Wh

    # Thresholds
    low_battery_threshold: float = 20.0  # %

    # Noise
    consumption_noise_stddev: float = 0.1

    # Distance-based consumption
    distance_consumption_factor: float = 0.5  # Wh/m

    # Speed normalization
    max_linear_speed: float = 0.5  # m/s
    max_angular_speed: float = 1.0  # rad/s

    # Internal state
    _soc_percent: float = field(default=100.0, init=False)
    _prev_position: tuple[float, float] | None = field(default=None, init=False)
    _distance_accum: float = field(default=0.0, init=False)
    _total_distance: float = field(default=0.0, init=False)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "BatterySimulator":
        """Load config from a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        battery_cfg = cfg.get("battery", cfg)
        return cls(
            base_consumption_rate=float(battery_cfg.get("base_consumption_rate", 30.0)),
            motion_consumption_rate=float(battery_cfg.get("motion_consumption_rate", 45.0)),
            angular_consumption_rate=float(battery_cfg.get("angular_consumption_rate", 15.0)),
            battery_capacity_wh=float(battery_cfg.get("battery_capacity_wh", 10.0)),
            low_battery_threshold=float(battery_cfg.get("low_battery_threshold", 20.0)),
            consumption_noise_stddev=float(battery_cfg.get("consumption_noise_stddev", 0.1)),
            distance_consumption_factor=float(battery_cfg.get("distance_consumption_factor", 0.5)),
            max_linear_speed=float(battery_cfg.get("max_linear_speed", 0.5)),
            max_angular_speed=float(battery_cfg.get("max_angular_speed", 1.0)),
        )

    def reset(self, soc: float = 100.0) -> None:
        self._soc_percent = float(soc)
        self._prev_position = None
        self._distance_accum = 0.0
        self._total_distance = 0.0

    def update(
        self,
        linear_speed: float,
        angular_speed: float,
        position_xy: tuple[float, float],
        dt_seconds: float,
    ) -> PowerStatus:
        """Advance battery simulation by *dt_seconds*.

        Args:
            linear_speed: m/s
            angular_speed: rad/s (absolute value)
            position_xy: current (x, y) for distance tracking
            dt_seconds: elapsed time since last update
        """
        # Distance tracking
        if self._prev_position is not None:
            dx = position_xy[0] - self._prev_position[0]
            dy = position_xy[1] - self._prev_position[1]
            dist = math.sqrt(dx * dx + dy * dy)
            if dist > 0.001:
                if self.consumption_noise_stddev > 0:
                    noise = random.gauss(1.0, self.consumption_noise_stddev)
                    dist *= max(0.5, min(1.5, noise))
                self._distance_accum += dist
                self._total_distance += dist
        self._prev_position = (float(position_xy[0]), float(position_xy[1]))

        # Power consumption model
        is_moving = linear_speed > 0.01 or angular_speed > 0.01
        power = self.base_consumption_rate

        if is_moving:
            v_norm = min(linear_speed / max(self.max_linear_speed, 1e-6), 1.0)
            power += self.motion_consumption_rate * (v_norm ** 1.5)

            w_norm = min(abs(angular_speed) / max(self.max_angular_speed, 1e-6), 1.0)
            power += self.angular_consumption_rate * (w_norm ** 1.2)

            # Distance-based extra (convert to power: Wh/m * m / h = W)
            update_rate = 1.0 / max(dt_seconds, 1e-6)
            power += self._distance_accum * self.distance_consumption_factor * update_rate

        # Noise
        if self.consumption_noise_stddev > 0:
            noise = random.gauss(1.0, self.consumption_noise_stddev)
            power *= max(0.5, min(1.5, noise))

        power = max(power, 0.0)

        # SoC update
        dt_hours = dt_seconds / 3600.0
        soc_decrease = (power * dt_hours / max(self.battery_capacity_wh, 1e-6)) * 100.0
        self._soc_percent = max(0.0, self._soc_percent - soc_decrease)

        # Reset distance accumulator after consumption
        self._distance_accum = 0.0

        return PowerStatus(
            soc_percent=float(self._soc_percent),
            power_consumption_rate=float(power),
            low_battery_warning=bool(self._soc_percent < self.low_battery_threshold),
        )
