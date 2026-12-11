"""ROS-side deployment adapters for graph_scorer.

The model/training path stays ROS-free (README: "Future ROS Wrapping
Boundary"). ``belief_adapter`` is pure Python/numpy and implements the Lite
Environment Contract on top of middleware-agnostic inputs; the rclpy node
shell lives in ``scripts/ros2_scorer_node.py`` and is the only place that
imports ROS.
"""

from typing import Any

__all__ = ["RosBeliefAdapter"]


def __getattr__(name: str) -> Any:  # lazy: keep package import light
    if name == "RosBeliefAdapter":
        from graph_scorer.ros.belief_adapter import RosBeliefAdapter

        return RosBeliefAdapter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
