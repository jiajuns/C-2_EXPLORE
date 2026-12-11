from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from .battery_model import BatteryModel
from .comm_qos_model import CommQoSModel
from .compute_model import ComputeModel
from .shared_ap_queue import SharedAPQueue
from .transport_model import TransportModel
from .types import (
    CommMessage,
    CommunicationOutput,
    ResourceInput,
    ResourceOutput,
)


@dataclass
class ResourceEngine:
    battery_model: BatteryModel
    compute_model: ComputeModel
    comm_qos_model: CommQoSModel
    transport_model: TransportModel
    shared_ap_queue: SharedAPQueue

    @classmethod
    def default(cls) -> "ResourceEngine":
        return cls(
            battery_model=BatteryModel(),
            compute_model=ComputeModel(),
            comm_qos_model=CommQoSModel(),
            transport_model=TransportModel(),
            shared_ap_queue=SharedAPQueue(bandwidth_mbps=30.0, max_queue_bytes=5_000_000),
        )

    def reset(self, soc: Optional[float] = None) -> None:
        self.battery_model.reset(soc=soc)
        self.shared_ap_queue.queue_bytes = 0.0

    def step(self, resource_input: ResourceInput, comm_messages: Optional[Iterable[CommMessage]] = None) -> ResourceOutput:
        messages = list(comm_messages if comm_messages is not None else resource_input.comm_messages)
        self.shared_ap_queue.step(resource_input.dt)
        total_queued_bytes = sum(max(int(m.size_bytes), 0) for m in messages)
        self.shared_ap_queue.enqueue(total_queued_bytes)

        qos = self.comm_qos_model.step(resource_input, self.shared_ap_queue)
        compute = self.compute_model.step(resource_input)

        delivered = 0
        dropped = 0
        timeout = 0
        latency_sum = 0.0
        for msg in messages:
            decision = self.transport_model.transmit(msg, qos)
            latency_sum += float(decision.delay_ms)
            if decision.delivered:
                delivered += 1
            elif decision.timeout:
                timeout += 1
            else:
                dropped += 1

        total = max(len(messages), 1)
        comm_output = CommunicationOutput(
            qos=qos,
            delivered_messages=delivered,
            dropped_messages=dropped,
            timeout_messages=timeout,
            avg_latency_ms=float(latency_sum / total),
            message_loss_rate=float((dropped + timeout) / total),
            effective_bandwidth_mbps=float(qos.bandwidth_mbps),
            disconnected=bool(not qos.connected),
        )

        link_degradation = 1.0 - max(min(qos.bandwidth_mbps / 80.0, 1.0), 0.0)
        battery = self.battery_model.step(
            resource_input=resource_input,
            cpu_util=compute.cpu_util,
            link_degradation=link_degradation,
            data_rate_bytes=float(total_queued_bytes / max(resource_input.dt, 1e-3)),
        )

        degrade_mode = "normal"
        if battery.critical_battery:
            degrade_mode = "critical_battery"
        elif battery.low_battery:
            degrade_mode = "low_battery"
        elif compute.overloaded:
            degrade_mode = "compute_overloaded"
        elif comm_output.disconnected:
            degrade_mode = "comm_disconnected"

        return ResourceOutput(
            battery=battery,
            compute=compute,
            communication=comm_output,
            degrade_mode=degrade_mode,
        )
