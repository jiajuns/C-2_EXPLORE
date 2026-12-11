"""Decision-time analytic travel-cost contract shared by training and evaluation."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Tuple

import torch


TRAVEL_COST_ASTAR_HISTORY_KEY = "travel_cost_astar_m"


def truncated_belief_astar_cost(
    sample: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the fixed-horizon belief-A* cost and its measurement mask.

    The inputs are decision-time server-belief facts.  Branch execution truth
    is deliberately not consulted.  A residual head may learn only the
    correction from this analytic prediction to executed path length.
    """

    distance_value = sample.get("belief_astar_distance_m")
    if distance_value is None:
        raise KeyError("travel-cost residual requires belief_astar_distance_m")
    distance = torch.as_tensor(distance_value, dtype=torch.float32)
    if distance.dim() != 2:
        raise ValueError(
            "belief_astar_distance_m must be [N, M], got "
            f"{tuple(distance.shape)}"
        )

    mask_value = sample.get("belief_astar_distance_mask")
    if mask_value is None:
        raise KeyError("travel-cost residual requires belief_astar_distance_mask")
    measured = torch.as_tensor(mask_value, dtype=torch.bool)
    if tuple(measured.shape) != tuple(distance.shape):
        raise ValueError(
            "belief_astar_distance_mask shape must match belief_astar_distance_m: "
            f"{tuple(measured.shape)} != {tuple(distance.shape)}"
        )

    meta = sample.get("meta") or {}
    if str(meta.get("rollout_mode", "")) != "fixed_astar_distance":
        raise ValueError(
            "travel-cost residual requires meta.rollout_mode=fixed_astar_distance"
        )
    horizon_value = meta.get("execution_horizon_m")
    if horizon_value is not None:
        provenance = sample.get(
            "execution_horizon_provenance",
            meta.get("execution_horizon_provenance"),
        )
        if not isinstance(provenance, Mapping):
            raise ValueError(
                "travel-cost execution_horizon_m requires horizon provenance"
            )
        if provenance.get("declared_matches_actual") is not True:
            raise ValueError("travel-cost horizon declaration does not match actual")
        try:
            horizon_m = float(horizon_value)
            actual_horizon_m = float(
                provenance["actual_execution_horizon_m"]
            )
            declared_horizon_m = float(
                provenance["declared_execution_horizon_m"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("travel-cost horizon provenance is incomplete") from exc
        if not (
            abs(horizon_m - actual_horizon_m) <= 1.0e-9
            and abs(declared_horizon_m - actual_horizon_m) <= 1.0e-9
        ):
            raise ValueError("travel-cost horizon provenance is inconsistent")
    else:
        # Backward-compatible read path for pre-G0 datasets only.  New
        # collectors always write the environment-derived horizon above.
        repeat = meta.get("label_execute_repeat", meta.get("execute_repeat"))
        step_m = meta.get("rollout_distance_m")
        if repeat is None or step_m is None:
            raise KeyError(
                "travel-cost residual requires execution_horizon_m or legacy "
                "label_execute_repeat/execute_repeat and rollout_distance_m"
            )
        try:
            horizon_m = float(repeat) * float(step_m)
        except (TypeError, ValueError) as exc:
            raise ValueError("travel-cost fixed horizon must be numeric") from exc
    if not math.isfinite(horizon_m) or not horizon_m > 0.0:
        raise ValueError("travel-cost fixed horizon must be finite and positive")

    analytic = torch.minimum(distance, torch.full_like(distance, horizon_m))
    measured = measured & torch.isfinite(distance) & torch.isfinite(analytic)
    # Keep masked cells numerically inert.  Feeding NaN through a linear head
    # can contaminate parameter gradients even when the downstream loss mask
    # drops that output (zero gradient multiplied by a NaN input is not safe).
    analytic = torch.where(measured, analytic, torch.zeros_like(analytic))
    return analytic, measured
