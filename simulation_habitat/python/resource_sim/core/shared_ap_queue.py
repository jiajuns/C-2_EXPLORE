from __future__ import annotations


class SharedAPQueue:
    def __init__(self, bandwidth_mbps: float, max_queue_bytes: float) -> None:
        self.bandwidth_mbps = float(max(bandwidth_mbps, 0.0))
        self.max_queue_bytes = float(max(max_queue_bytes, 0.0))
        self.queue_bytes = 0.0

    def step(self, dt: float) -> None:
        served_bytes = self.bandwidth_mbps * 1e6 * max(float(dt), 0.0) / 8.0
        self.queue_bytes = max(0.0, self.queue_bytes - served_bytes)

    def queue_delay_ms(self) -> float:
        if self.bandwidth_mbps <= 0.0:
            return float("inf")
        return self.queue_bytes * 8.0 / (self.bandwidth_mbps * 1e6) * 1000.0

    def enqueue(self, size_bytes: int) -> bool:
        if self.queue_bytes + float(size_bytes) > self.max_queue_bytes:
            return False
        self.queue_bytes += float(size_bytes)
        return True
