"""Rank-normalized multi-objective utility from validated physical heads."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch

from graph_scorer.training.aux_head_acceptance import (
    binding_derived_validated_heads,
)


CONSEQUENCE_HEADS = {
    "coverage_gain": "opportunity",
    "travel_cost": "travel_cost_residual",
    "communication_risk": "comm_residual",
    "target_switching_risk": "physical_switch",
}


def row_midrank_desirability(
    values: Any,
    valid_mask: Any,
    *,
    higher_is_better: bool,
) -> torch.Tensor:
    """Return direction-aware midrank percentiles independently per robot."""

    matrix = torch.as_tensor(values).detach().cpu().to(dtype=torch.float32)
    mask = torch.as_tensor(valid_mask).detach().cpu().to(dtype=torch.bool)
    if matrix.dim() != 2 or tuple(matrix.shape) != tuple(mask.shape):
        raise ValueError("values and valid_mask must share a [N, M] shape")
    if not bool(torch.isfinite(matrix[mask]).all()):
        raise ValueError("rank-normalized values must be finite on valid candidates")

    result = torch.full_like(matrix, 0.5)
    for row in range(matrix.shape[0]):
        indices = torch.where(mask[row])[0]
        if indices.numel() == 0:
            continue
        row_values = matrix[row, indices]
        left = row_values[:, None]
        right = row_values[None, :]
        if higher_is_better:
            worse = right < left
        else:
            worse = right > left
        tied = right == left
        percentiles = (
            worse.to(dtype=torch.float32).sum(dim=1)
            + 0.5 * tied.to(dtype=torch.float32).sum(dim=1)
        ) / float(indices.numel())
        result[row, indices] = percentiles
    return result


def _require_validated_heads(
    aux_predictions: Optional[Mapping[str, Any]],
    aux_contract: Optional[Mapping[str, Any]],
) -> None:
    if aux_contract is None:
        raise ValueError("consequence reranking requires checkpoint aux_contract")
    trained = set(str(name) for name in (aux_contract.get("trained_heads") or ()))
    validated = set(binding_derived_validated_heads(aux_contract))
    required = set(CONSEQUENCE_HEADS.values())
    if not required.issubset(trained):
        raise ValueError(
            "consequence reranking requires all four trained physical heads"
        )
    if not required.issubset(validated):
        raise ValueError(
            "consequence reranking requires all four content-bound "
            "acceptance-validated heads"
        )
    if not isinstance(aux_predictions, Mapping):
        raise ValueError("consequence reranking requires auxiliary predictions")


def _pair_matrix(
    aux_predictions: Mapping[str, Any],
    key: str,
    shape: tuple[int, int],
) -> torch.Tensor:
    value = aux_predictions.get(key)
    if value is None:
        raise ValueError(f"consequence reranking requires aux output {key!r}")
    matrix = torch.as_tensor(value).detach().cpu().to(dtype=torch.float32)
    if tuple(matrix.shape) != shape:
        raise ValueError(
            f"consequence reranking output {key!r} has shape "
            f"{tuple(matrix.shape)}, expected {shape}"
        )
    return matrix


def _physical_gain(
    prediction: torch.Tensor,
    aux_contract: Mapping[str, Any],
) -> torch.Tensor:
    contract = ((aux_contract.get("head_contracts") or {}).get("opportunity") or {})
    transform = str(
        contract.get("target_transform", aux_contract.get("head_transform", "none"))
        or "none"
    ).strip().lower()
    if transform == "signed_sqrt":
        return torch.sign(prediction) * prediction.abs().square()
    if transform not in {"none", "identity"}:
        raise ValueError(f"unsupported coverage-gain transform {transform!r}")
    return prediction


def consequence_rank_utility(
    valid_mask: Any,
    aux_predictions: Optional[Mapping[str, Any]],
    aux_contract: Optional[Mapping[str, Any]],
    *,
    mode: str = "borda",
    head_weights: Optional[Mapping[str, float]] = None,
    nash_epsilon: float = 1.0e-3,
) -> Dict[str, Any]:
    """Build a unitless balanced utility without changing any head output."""

    _require_validated_heads(aux_predictions, aux_contract)
    assert isinstance(aux_predictions, Mapping)
    assert isinstance(aux_contract, Mapping)
    mask = torch.as_tensor(valid_mask).detach().cpu().to(dtype=torch.bool)
    if mask.dim() != 2:
        raise ValueError("valid_mask must have shape [N, M]")
    shape = (int(mask.shape[0]), int(mask.shape[1]))
    weights = {
        name: float((head_weights or {}).get(name, 1.0))
        for name in CONSEQUENCE_HEADS
    }
    if any(value < 0.0 for value in weights.values()) or not any(
        value > 0.0 for value in weights.values()
    ):
        raise ValueError("consequence head weights must be nonnegative and not all zero")
    if mode not in {"borda", "nash"}:
        raise ValueError("consequence rerank mode must be 'borda' or 'nash'")
    if not float(nash_epsilon) > 0.0:
        raise ValueError("nash_epsilon must be positive")

    matrices = {
        "coverage_gain": _physical_gain(
            _pair_matrix(aux_predictions, "delta_frontier_opportunity_raw", shape),
            aux_contract,
        ),
        "travel_cost": _pair_matrix(
            aux_predictions, "future_executed_path_length", shape
        ),
        "communication_risk": _pair_matrix(aux_predictions, "comm_risk", shape),
        "target_switching_risk": _pair_matrix(
            aux_predictions, "physical_switch_risk", shape
        ),
    }
    switch_available_raw = aux_predictions.get("physical_switch_available_mask")
    switch_available = (
        torch.ones(shape, dtype=torch.bool)
        if switch_available_raw is None
        else torch.as_tensor(switch_available_raw)
        .detach()
        .cpu()
        .to(dtype=torch.bool)
    )
    if tuple(switch_available.shape) != shape:
        raise ValueError("physical_switch_available_mask must match valid_mask")

    desirabilities: Dict[str, torch.Tensor] = {}
    active_masks: Dict[str, torch.Tensor] = {}
    for name, matrix in matrices.items():
        higher = name == "coverage_gain"
        if name == "target_switching_risk":
            rank_mask = mask & switch_available
            desirability = row_midrank_desirability(
                matrix,
                rank_mask,
                higher_is_better=False,
            )
            active = torch.zeros_like(mask)
            for row in range(mask.shape[0]):
                if bool(rank_mask[row].any()):
                    active[row] = mask[row]
            desirability = torch.where(switch_available, desirability, 0.5)
        else:
            desirability = row_midrank_desirability(
                matrix,
                mask,
                higher_is_better=higher,
            )
            active = mask.clone()
        desirabilities[name] = desirability
        active_masks[name] = active

    weighted = torch.zeros(shape, dtype=torch.float32)
    active_weight = torch.zeros(shape, dtype=torch.float32)
    if mode == "borda":
        for name, desirability in desirabilities.items():
            weight = weights[name]
            active = active_masks[name].to(dtype=torch.float32)
            weighted += weight * desirability * active
            active_weight += weight * active
        utility = weighted / active_weight.clamp_min(1.0e-12)
    else:
        for name, desirability in desirabilities.items():
            weight = weights[name]
            active = active_masks[name].to(dtype=torch.float32)
            weighted += (
                weight
                * torch.log(desirability.clamp_min(float(nash_epsilon)))
                * active
            )
            active_weight += weight * active
        utility = torch.exp(weighted / active_weight.clamp_min(1.0e-12))
    utility = torch.where(mask, utility, torch.zeros_like(utility))
    return {
        "utility": utility,
        "desirabilities": desirabilities,
        "active_masks": active_masks,
        "mode": mode,
        "head_weights": weights,
    }
