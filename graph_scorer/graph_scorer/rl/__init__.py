"""RL building blocks for the collaborative graph scorer.

The package is intentionally not wired into the default inference path.  All
components are research opt-ins and preserve legacy scorer behaviour unless a
caller explicitly constructs them.
"""

from .joint_world_model import (
    JointActorCriticOutput,
    JointDiscoveryMetrics,
    JointResidualActorCritic,
    SparseDiscoveryField,
    build_sparse_discovery_field,
    enumerate_feasible_assignments,
    joint_discovery_features,
    joint_discovery_utility,
)

__all__ = [
    "JointActorCriticOutput",
    "JointDiscoveryMetrics",
    "JointResidualActorCritic",
    "SparseDiscoveryField",
    "build_sparse_discovery_field",
    "enumerate_feasible_assignments",
    "joint_discovery_features",
    "joint_discovery_utility",
]
