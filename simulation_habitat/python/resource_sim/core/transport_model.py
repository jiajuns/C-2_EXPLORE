from __future__ import annotations

import random
from dataclasses import dataclass

from .types import CommDecision, CommMessage, QoSState


@dataclass
class TransportModel:
    jitter_seed: int = 7

    def __post_init__(self) -> None:
        self._rng = random.Random(self.jitter_seed)

    def _size_factor(self, size_bytes: int) -> float:
        if size_bytes <= 1024:
            return 1.0
        if size_bytes <= 65536:
            return 1.5
        return 2.5

    def _tx_delay_ms(self, size_bytes: int, bandwidth_mbps: float) -> float:
        if bandwidth_mbps <= 0.0:
            return float("inf")
        return float(size_bytes) * 8.0 / (bandwidth_mbps * 1e6) * 1000.0

    def _sample_jitter(self, qos: QoSState) -> float:
        return self._rng.uniform(0.0, max(float(qos.jitter_ms), 0.0))

    def transmit(self, message: CommMessage, qos: QoSState) -> CommDecision:
        if message.protocol.lower() == "tcp":
            return self._transmit_tcp(message, qos)
        return self._transmit_udp(message, qos)

    def _transmit_udp(self, msg: CommMessage, qos: QoSState) -> CommDecision:
        if not qos.connected:
            return CommDecision(False, True, False, 0.0, "disconnected")

        tx_delay_ms = self._tx_delay_ms(msg.size_bytes, qos.bandwidth_mbps)
        delay_ms = qos.latency_ms + qos.queue_delay_ms + tx_delay_ms + self._sample_jitter(qos)
        effective_loss = min(1.0, qos.loss_rate * self._size_factor(msg.size_bytes))

        if self._rng.random() < effective_loss:
            return CommDecision(False, True, False, 0.0, "udp_loss")
        if delay_ms > msg.deadline_ms:
            return CommDecision(False, True, False, float(delay_ms), "udp_deadline_drop")
        return CommDecision(True, False, False, float(delay_ms), "delivered")

    def _transmit_tcp(self, msg: CommMessage, qos: QoSState) -> CommDecision:
        if not qos.connected:
            return CommDecision(False, False, True, 0.0, "disconnected")

        tx_delay_ms = self._tx_delay_ms(msg.size_bytes, qos.bandwidth_mbps)
        retx_penalty_ms = float(qos.timeout_rate) * 300.0
        delay_ms = qos.latency_ms + qos.queue_delay_ms + tx_delay_ms + retx_penalty_ms + self._sample_jitter(qos)
        effective_timeout = min(1.0, qos.timeout_rate * self._size_factor(msg.size_bytes))

        if delay_ms > msg.deadline_ms:
            return CommDecision(False, False, True, float(delay_ms), "tcp_deadline_timeout")
        if self._rng.random() < effective_timeout:
            return CommDecision(False, False, True, float(delay_ms), "tcp_timeout")
        return CommDecision(True, False, False, float(delay_ms), "delivered")
