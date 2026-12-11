"""Strict targets, losses and calibration metrics for spatial completion."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F


SPATIAL_TARGET_SCHEMA_V1 = "spatial_completion.targets.v1"
SPATIAL_TARGET_SCHEMA_V2 = "spatial_completion.targets.v2"
# Historical import kept as the v1 writer default.  Readers accept both
# versions; only v2 carries the label-only hidden semantic oracle fields.
SPATIAL_TARGET_SCHEMA = SPATIAL_TARGET_SCHEMA_V1
SPATIAL_TARGET_SCHEMAS = {SPATIAL_TARGET_SCHEMA_V1, SPATIAL_TARGET_SCHEMA_V2}
SEMANTIC_TARGET_DISTRIBUTION_HARD = "hard_count"
SEMANTIC_TARGET_DISTRIBUTION_SOFT = "soft_probability"
SEMANTIC_TARGET_DISTRIBUTIONS = {
    SEMANTIC_TARGET_DISTRIBUTION_HARD,
    SEMANTIC_TARGET_DISTRIBUTION_SOFT,
}


def _tensor(value: Any, *, device: Optional[torch.device] = None) -> torch.Tensor:
    return torch.as_tensor(value, device=device)


def _mask(value: Any, shape: Sequence[int], *, name: str, device: torch.device) -> torch.Tensor:
    result = _tensor(value, device=device)
    if tuple(result.shape) != tuple(shape):
        raise ValueError(f"{name} shape {tuple(result.shape)} != {tuple(shape)}")
    if result.dtype != torch.bool:
        raise ValueError(f"{name} must be a bool tensor")
    return result


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if tuple(value.shape) != tuple(mask.shape):
        raise ValueError("loss and mask shapes must match")
    if not bool(mask.any()):
        return value.sum() * 0.0
    return value[mask].mean()


def exclude_invalid_patch_anchor_supervision(
    raw_targets: Mapping[str, Any],
    anchors_grid: torch.Tensor,
) -> Dict[str, Any]:
    """Remove legacy spatial labels attached to negative sentinel anchors.

    Older collectors represented a missing robot--frontier crop as ``(-1,-1)``
    but still built a real top-left target patch for it.  This helper repairs
    those already-materialized payloads without changing any valid pair or any
    Reachability/Detour label.  New target builders avoid creating the polluted
    labels in the first place.
    """

    anchors = torch.as_tensor(anchors_grid, dtype=torch.long)
    if anchors.dim() != 3 or int(anchors.shape[-1]) != 2:
        raise ValueError("anchors_grid must be [N,M,2]")
    invalid = (anchors < 0).any(dim=-1)
    result: Dict[str, Any] = dict(raw_targets)
    pair_shape = tuple(int(value) for value in invalid.shape)
    zero_fields = (
        "hidden_occupied_count",
        "hidden_cell_count",
        "hidden_occupancy_target",
        "hidden_occupancy_binary_target",
        "hidden_supervision_mask",
        "hidden_mask",
        "discovery_opened_count",
        "hidden_semantic_class_count",
        "hidden_semantic_valid_count",
        "hidden_semantic_target",
        "hidden_semantic_supervision_mask",
    )
    for name in zero_fields:
        if name not in result:
            continue
        value = torch.as_tensor(result[name]).clone()
        if tuple(value.shape[:2]) != pair_shape:
            raise ValueError(f"{name} does not align with anchors_grid")
        value[invalid.to(device=value.device)] = 0
        result[name] = value
    if "observed_mask" in result:
        observed = torch.as_tensor(result["observed_mask"]).clone()
        if tuple(observed.shape[:2]) != pair_shape:
            raise ValueError("observed_mask does not align with anchors_grid")
        observed[invalid.to(device=observed.device)] = True
        result["observed_mask"] = observed
    provenance = dict(result.get("label_provenance") or {})
    provenance.update(
        {
            "invalid_patch_anchors_excluded_from_spatial_supervision": True,
            "invalid_patch_anchor_count": int(invalid.sum().item()),
        }
    )
    result["label_provenance"] = provenance
    return result


def _rowwise_binary_logit_margin(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    margin_logit: float,
) -> torch.Tensor:
    """Require positive/negative candidate separation without moving the prior.

    Reachability is a robot-frontier pair panel, so candidates are compared
    only within the same robot row (the final tensor axis).  Averaging first
    over every positive-negative pair and then over eligible rows gives each
    row bounded influence even when a batch contains a rare negative.  The
    loss is invariant to a common logit offset; calibration of that offset is
    therefore left to the physical BCE/Brier objectives.
    """

    resolved_logits = torch.as_tensor(logits)
    resolved_target = torch.as_tensor(
        target,
        device=resolved_logits.device,
        dtype=resolved_logits.dtype,
    )
    resolved_mask = _mask(
        mask,
        resolved_logits.shape,
        name="mask",
        device=resolved_logits.device,
    )
    if resolved_logits.ndim == 0:
        return resolved_logits * 0.0

    row_width = int(resolved_logits.shape[-1])
    logit_rows = resolved_logits.reshape(-1, row_width)
    target_rows = resolved_target.reshape(-1, row_width)
    mask_rows = resolved_mask.reshape(-1, row_width)
    row_losses = []
    for logit_row, target_row, mask_row in zip(
        logit_rows, target_rows, mask_rows
    ):
        positive = mask_row & (target_row >= 0.5)
        negative = mask_row & (target_row < 0.5)
        if not bool(positive.any()) or not bool(negative.any()):
            continue
        separation = (
            logit_row[positive].unsqueeze(-1)
            - logit_row[negative].unsqueeze(0)
        )
        row_losses.append(F.relu(margin_logit - separation).mean())
    if not row_losses:
        return resolved_logits.sum() * 0.0
    return torch.stack(row_losses).mean()


def _binary_logit_threshold_margin(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    positive_min_logit: float,
    negative_max_logit: float,
) -> torch.Tensor:
    """Anchor both classes around the physical 0.5 decision threshold.

    A pairwise margin can improve AUROC while leaving both classes above zero
    logits.  Apply this class-balanced hinge only when the current batch
    contains both classes.  With batch_size=1, positive-only panels otherwise
    contribute an upward threshold gradient hundreds of times more often than
    rare mixed panels contribute a negative-class gradient, defeating the
    intended balancing.  BCE/Brier remain responsible for calibration on
    single-class panels and inside the two feasible regions.
    """

    resolved_logits = torch.as_tensor(logits)
    resolved_target = torch.as_tensor(
        target,
        device=resolved_logits.device,
        dtype=resolved_logits.dtype,
    )
    resolved_mask = _mask(
        mask,
        resolved_logits.shape,
        name="mask",
        device=resolved_logits.device,
    )
    positive = resolved_mask & (resolved_target >= 0.5)
    negative = resolved_mask & (resolved_target < 0.5)
    if not bool(positive.any()) or not bool(negative.any()):
        return resolved_logits.sum() * 0.0
    return torch.stack(
        (
            F.relu(
                float(positive_min_logit) - resolved_logits[positive]
            ).mean(),
            F.relu(
                resolved_logits[negative] - float(negative_max_logit)
            ).mean(),
        )
    ).mean()


def _rowwise_masked_mean_square(
    value: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Penalize row-common residual bias while preserving pair differences."""

    resolved = torch.as_tensor(value)
    resolved_mask = _mask(
        mask,
        resolved.shape,
        name="mask",
        device=resolved.device,
    )
    if resolved.ndim == 0:
        return resolved * 0.0
    row_width = int(resolved.shape[-1])
    rows = resolved.reshape(-1, row_width)
    masks = resolved_mask.reshape(-1, row_width)
    means = [row[m].mean() for row, m in zip(rows, masks) if bool(m.any())]
    if not means:
        return resolved.sum() * 0.0
    return torch.stack(means).square().mean()


def validate_spatial_completion_targets(targets: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
    """Validate separated continuous/binary targets and supervision masks.

    Hidden occupancy, reachability and detour masks intentionally have
    different names and semantics.  A generic ``label_mask`` is rejected so a
    caller cannot silently reuse one panel for all three tasks.
    """

    schema = targets.get("schema")
    if schema not in SPATIAL_TARGET_SCHEMAS:
        raise ValueError("unsupported spatial completion target schema")
    if "label_mask" in targets:
        raise ValueError("generic label_mask is forbidden for spatial completion")
    required = {
        "hidden_occupied_count",
        "hidden_cell_count",
        "hidden_occupancy_target",
        "hidden_occupancy_binary_target",
        "hidden_supervision_mask",
        "reachability_target",
        "reachability_measured_mask",
        "detour_target_m",
        "detour_measured_mask",
        "detour_censored_mask",
        "discovery_opened_count",
        "observed_mask",
        "hidden_mask",
        "label_provenance",
    }
    missing = sorted(required - set(targets))
    if missing:
        raise KeyError(f"spatial completion targets missing {missing}")

    occupied = _tensor(targets["hidden_occupied_count"]).to(torch.float64)
    cell_count = _tensor(targets["hidden_cell_count"]).to(torch.float64)
    if occupied.shape != cell_count.shape or occupied.dim() < 3:
        raise ValueError(
            "hidden occupied/count tensors must share pair and spatial bin axes"
        )
    if not bool(torch.isfinite(occupied).all()) or not bool(torch.isfinite(cell_count).all()):
        raise ValueError("hidden occupancy counts must be finite")
    if bool((occupied < 0).any()) or bool((cell_count < 0).any()) or bool((occupied > cell_count).any()):
        raise ValueError("hidden occupied count must be within hidden cell count")

    hidden_shape = occupied.shape
    pair_shape = occupied.shape[:-2]
    continuous = _tensor(targets["hidden_occupancy_target"]).to(torch.float64)
    binary = _tensor(targets["hidden_occupancy_binary_target"])
    if continuous.shape != hidden_shape or binary.shape != hidden_shape:
        raise ValueError("hidden occupancy targets must align with counts")
    if binary.dtype != torch.bool:
        raise ValueError("hidden_occupancy_binary_target must be bool")
    expected = torch.where(cell_count > 0, occupied / cell_count.clamp_min(1.0), torch.zeros_like(occupied))
    if not torch.allclose(continuous, expected, atol=1.0e-10, rtol=1.0e-10):
        raise ValueError("hidden_occupancy_target must equal count/cell_count per bin")
    threshold = float(targets.get("hidden_binary_threshold", 0.5))
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError("hidden_binary_threshold must be in [0,1]")
    if not torch.equal(binary, expected >= threshold):
        raise ValueError("hidden binary target does not match the preregistered threshold")

    device = occupied.device
    hidden_supervision = _mask(
        targets["hidden_supervision_mask"], hidden_shape,
        name="hidden_supervision_mask", device=device
    )
    reachability = _tensor(targets["reachability_target"], device=device).to(torch.float64)
    reachability_mask = _mask(
        targets["reachability_measured_mask"], pair_shape,
        name="reachability_measured_mask", device=device,
    )
    if reachability.shape != pair_shape or bool((reachability < 0).any()) or bool((reachability > 1).any()):
        raise ValueError("reachability_target must align and be in [0,1]")
    detour = _tensor(targets["detour_target_m"], device=device).to(torch.float64)
    detour_measured = _mask(
        targets["detour_measured_mask"], pair_shape,
        name="detour_measured_mask", device=device
    )
    detour_censored = _mask(
        targets["detour_censored_mask"], pair_shape,
        name="detour_censored_mask", device=device
    )
    if detour.shape != pair_shape or bool((detour[detour_measured] < 0).any()):
        raise ValueError("measured detour targets must be non-negative")
    if bool((detour_measured & detour_censored).any()):
        raise ValueError("detour measured and censored masks must be disjoint")

    opened = _tensor(targets["discovery_opened_count"], device=device).to(torch.float64)
    if opened.shape != hidden_shape or bool((opened < 0).any()) or bool((opened > cell_count).any()):
        raise ValueError("discovery opened count must be within hidden cell count")
    observed_mask = _tensor(targets["observed_mask"], device=device)
    hidden_mask = _tensor(targets["hidden_mask"], device=device)
    if observed_mask.dtype != torch.bool or hidden_mask.dtype != torch.bool:
        raise ValueError("observed_mask and hidden_mask must be bool")
    if observed_mask.shape != hidden_shape or hidden_mask.shape != hidden_shape:
        raise ValueError("observed_mask and hidden_mask must align")
    if bool((observed_mask & hidden_mask).any()):
        raise ValueError("observed and hidden masks must be mutually exclusive")
    if not torch.equal(hidden_mask, cell_count > 0):
        raise ValueError("hidden_mask must identify bins with hidden cells")
    if bool((hidden_supervision & ~hidden_mask).any()):
        raise ValueError("hidden supervision cannot include empty bins")
    provenance = targets["label_provenance"]
    provenance_ok = (
        isinstance(provenance, Mapping)
        and provenance.get("input_used_for_labels_only") is True
        and provenance.get("hidden_ground_truth_used_as_student_input") is False
        and provenance.get("unreachable_separated_by_measured_and_censored_masks") is True
        and len(str(provenance.get("same_start_grid_sha256", ""))) == 64
        and len(str(provenance.get("same_target_grid_sha256", ""))) == 64
        and bool(str(provenance.get("planner", "")))
    )
    if not provenance_ok:
        raise ValueError("spatial completion label provenance is invalid")

    result = {
        "hidden_occupied_count": occupied,
        "hidden_cell_count": cell_count,
        "hidden_occupancy_target": continuous,
        "hidden_occupancy_binary_target": binary,
        "hidden_supervision_mask": hidden_supervision,
        "reachability_target": reachability,
        "reachability_measured_mask": reachability_mask,
        "detour_target_m": detour,
        "detour_measured_mask": detour_measured,
        "detour_censored_mask": detour_censored,
        "discovery_opened_count": opened,
        "observed_mask": observed_mask,
        "hidden_mask": hidden_mask,
    }
    if schema == SPATIAL_TARGET_SCHEMA_V2:
        semantic_required = {
            "hidden_semantic_class_count",
            "hidden_semantic_valid_count",
            "hidden_semantic_target",
            "hidden_semantic_supervision_mask",
            "hidden_semantic_class_indices",
            "semantic_ontology_sha256",
        }
        semantic_missing = sorted(semantic_required - set(targets))
        if semantic_missing:
            raise KeyError(
                f"spatial semantic targets missing {semantic_missing}"
            )
        semantic_count = _tensor(
            targets["hidden_semantic_class_count"], device=device
        ).to(torch.float64)
        semantic_valid = _tensor(
            targets["hidden_semantic_valid_count"], device=device
        ).to(torch.float64)
        semantic_target = _tensor(
            targets["hidden_semantic_target"], device=device
        ).to(torch.float64)
        semantic_mask = _mask(
            targets["hidden_semantic_supervision_mask"],
            hidden_shape,
            name="hidden_semantic_supervision_mask",
            device=device,
        )
        class_indices = _tensor(
            targets["hidden_semantic_class_indices"], device=device
        ).to(torch.long)
        if semantic_count.dim() != occupied.dim() + 1:
            raise ValueError(
                "hidden semantic counts must add one class axis to hidden bins"
            )
        if (
            tuple(semantic_count.shape[:-3]) != tuple(pair_shape)
            or tuple(semantic_count.shape[-2:]) != tuple(hidden_shape[-2:])
            or semantic_count.shape[-3] <= 1
        ):
            raise ValueError("hidden semantic counts do not align with pair bins")
        if semantic_target.shape != semantic_count.shape:
            raise ValueError("hidden semantic target must align with class counts")
        if semantic_valid.shape != hidden_shape:
            raise ValueError("hidden semantic valid count must align with hidden bins")
        if class_indices.dim() != 1 or class_indices.numel() != semantic_count.shape[-3]:
            raise ValueError("hidden semantic class indices do not match class axis")
        if (
            bool((class_indices < 0).any())
            or int(torch.unique(class_indices).numel()) != int(class_indices.numel())
        ):
            raise ValueError("hidden semantic class indices must be unique and non-negative")
        if (
            not bool(torch.isfinite(semantic_count).all())
            or not bool(torch.isfinite(semantic_valid).all())
            or bool((semantic_count < 0).any())
            or bool((semantic_valid < 0).any())
        ):
            raise ValueError("hidden semantic counts must be finite and non-negative")
        class_total = semantic_count.sum(dim=-3)
        if not torch.allclose(class_total, semantic_valid, atol=1.0e-8, rtol=0.0):
            raise ValueError("hidden semantic class counts must sum to valid count")
        expected_semantic = torch.where(
            semantic_valid.unsqueeze(-3) > 0,
            semantic_count / semantic_valid.unsqueeze(-3).clamp_min(1.0),
            torch.zeros_like(semantic_count),
        )
        if not torch.allclose(
            semantic_target, expected_semantic, atol=1.0e-10, rtol=1.0e-10
        ):
            raise ValueError("hidden semantic target must equal normalized class counts")
        if not torch.equal(semantic_mask, semantic_valid > 0):
            raise ValueError("hidden semantic mask must identify bins with semantic labels")
        if bool((semantic_mask & ~hidden_mask).any()):
            raise ValueError("hidden semantic supervision cannot include observed bins")
        ontology_hash = str(targets["semantic_ontology_sha256"])
        semantic_provenance_ok = (
            len(ontology_hash) == 64
            and provenance.get("hidden_semantic_ground_truth_used_as_student_input")
            is False
            and bool(str(provenance.get("semantic_label_source", "")))
        )
        if not semantic_provenance_ok:
            raise ValueError("hidden semantic oracle provenance is invalid")
        semantic_distribution = str(
            provenance.get(
                "semantic_target_distribution",
                SEMANTIC_TARGET_DISTRIBUTION_HARD,
            )
        )
        if semantic_distribution not in SEMANTIC_TARGET_DISTRIBUTIONS:
            raise ValueError("hidden semantic target distribution is invalid")
        if semantic_distribution == SEMANTIC_TARGET_DISTRIBUTION_HARD:
            if not torch.equal(semantic_count, semantic_count.round()):
                raise ValueError("hard semantic class counts must be integers")
        else:
            soft_provenance_ok = (
                provenance.get("semantic_target_mass_semantics")
                == "expected_class_count_per_future_observed_cell"
                and provenance.get("semantic_selected_probability_renormalized")
                is True
                and provenance.get(
                    "semantic_multinomial_combinatorial_constant_valid"
                )
                is False
            )
            if not soft_provenance_ok:
                raise ValueError("soft semantic target provenance is invalid")
        result.update(
            {
                "hidden_semantic_class_count": semantic_count,
                "hidden_semantic_valid_count": semantic_valid,
                "hidden_semantic_target": semantic_target,
                "hidden_semantic_supervision_mask": semantic_mask,
                "hidden_semantic_class_indices": class_indices,
            }
        )
    return result


def spatial_binomial_nll(
    logits: torch.Tensor,
    occupied_count: torch.Tensor,
    cell_count: torch.Tensor,
    supervision_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact per-bin binomial NLL, including the combinatorial constant."""

    logits = torch.as_tensor(logits)
    occupied = torch.as_tensor(occupied_count, device=logits.device, dtype=logits.dtype)
    total = torch.as_tensor(cell_count, device=logits.device, dtype=logits.dtype)
    mask = _mask(supervision_mask, logits.shape, name="supervision_mask", device=logits.device)
    if occupied.shape != logits.shape or total.shape != logits.shape:
        raise ValueError("binomial tensors must have identical shapes")
    if bool((occupied < 0).any()) or bool((occupied > total).any()):
        raise ValueError("occupied_count must be in [0,cell_count]")
    log_combination = torch.lgamma(total + 1.0) - torch.lgamma(occupied + 1.0) - torch.lgamma(total - occupied + 1.0)
    nll = total * F.softplus(logits) - occupied * logits - log_combination
    return _masked_mean(nll, mask)


def spatial_multinomial_nll(
    logits: torch.Tensor,
    class_count: torch.Tensor,
    valid_count: torch.Tensor,
    supervision_mask: torch.Tensor,
    *,
    class_weights: Optional[torch.Tensor] = None,
    include_combinatorial_constant: bool = True,
) -> torch.Tensor:
    """Per-bin semantic count loss.

    With the defaults this is the historical exact multinomial NLL, including
    its combinatorial constant, and therefore remains bit-for-bit compatible.
    Fractional soft class mass is an expected count rather than a discrete
    multinomial outcome; callers must disable the combinatorial constant for
    that case.  Supplying class weights likewise selects weighted soft-count
    cross entropy because a class-weighted combinatorial term has no coherent
    likelihood interpretation.
    """

    logits = torch.as_tensor(logits)
    count = torch.as_tensor(class_count, device=logits.device, dtype=logits.dtype)
    total = torch.as_tensor(valid_count, device=logits.device, dtype=logits.dtype)
    if count.shape != logits.shape or logits.dim() < 4:
        raise ValueError("semantic logits/counts must share pair, class and bin axes")
    if tuple(total.shape) != tuple(logits.shape[:-3] + logits.shape[-2:]):
        raise ValueError("semantic valid count must omit only the class axis")
    mask = _mask(
        supervision_mask,
        total.shape,
        name="semantic_supervision_mask",
        device=logits.device,
    )
    if bool((count < 0).any()) or not torch.allclose(
        count.sum(dim=-3), total, atol=1.0e-5, rtol=0.0
    ):
        raise ValueError("semantic class counts must be non-negative and sum to total")
    if include_combinatorial_constant and not torch.equal(count, count.round()):
        raise ValueError(
            "multinomial combinatorial constant requires integer class counts"
        )
    log_probability = F.log_softmax(logits, dim=-3)
    weighted_count = count
    if class_weights is not None:
        weight = torch.as_tensor(
            class_weights, device=logits.device, dtype=logits.dtype
        )
        if weight.dim() != 1 or int(weight.numel()) != int(logits.shape[-3]):
            raise ValueError("semantic class weights must align with the class axis")
        if not bool(torch.isfinite(weight).all()) or bool((weight < 0).any()):
            raise ValueError("semantic class weights must be finite/non-negative")
        if not bool((weight > 0).any()):
            raise ValueError("at least one semantic class weight must be positive")
        broadcast_shape = [1] * logits.dim()
        broadcast_shape[-3] = int(weight.numel())
        weighted_count = count * weight.reshape(broadcast_shape)
        if include_combinatorial_constant:
            raise ValueError(
                "class-weighted semantic loss cannot include a multinomial "
                "combinatorial constant"
            )
    nll = -(weighted_count * log_probability).sum(dim=-3)
    if include_combinatorial_constant:
        log_combination = torch.lgamma(total + 1.0) - torch.lgamma(
            count + 1.0
        ).sum(dim=-3)
        nll = nll - log_combination
    return _masked_mean(nll, mask)


def effective_number_class_weights(
    class_mass: torch.Tensor,
    *,
    beta: float,
    normalize: bool = True,
) -> torch.Tensor:
    """Return Cui et al. effective-number weights for (possibly soft) mass.

    A class absent from the training split receives weight zero.  Positive
    weights are mean-normalized by default so enabling balancing does not
    arbitrarily rescale the semantic objective.
    """

    mass = torch.as_tensor(class_mass, dtype=torch.float64)
    if mass.dim() != 1 or mass.numel() <= 1:
        raise ValueError("semantic class mass must be a vector with >=2 classes")
    if not bool(torch.isfinite(mass).all()) or bool((mass < 0).any()):
        raise ValueError("semantic class mass must be finite/non-negative")
    resolved_beta = float(beta)
    if not math.isfinite(resolved_beta) or not 0.0 <= resolved_beta < 1.0:
        raise ValueError("effective-number beta must be finite and in [0,1)")
    present = mass > 0
    if not bool(present.any()):
        raise ValueError("training split contains no semantic class mass")
    result = torch.zeros_like(mass)
    if resolved_beta == 0.0:
        result[present] = 1.0
    else:
        denominator = -torch.expm1(
            mass[present] * math.log(resolved_beta)
        )
        result[present] = (1.0 - resolved_beta) / denominator
    if normalize:
        result[present] = result[present] / result[present].mean()
    if not bool(torch.isfinite(result).all()):
        raise ValueError("effective-number class weights are non-finite")
    return result


def brier_score(probability: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    probability = torch.as_tensor(probability)
    target = torch.as_tensor(target, device=probability.device, dtype=probability.dtype)
    resolved_mask = _mask(mask, probability.shape, name="mask", device=probability.device)
    return _masked_mean((probability - target).square(), resolved_mask)


def expected_calibration_error(
    probability: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    bins: int = 10,
) -> torch.Tensor:
    probability = torch.as_tensor(probability)
    target = torch.as_tensor(target, device=probability.device, dtype=probability.dtype)
    resolved_mask = _mask(mask, probability.shape, name="mask", device=probability.device)
    if bins <= 0:
        raise ValueError("bins must be positive")
    if not bool(resolved_mask.any()):
        return probability.sum() * 0.0
    p = probability[resolved_mask].clamp(0.0, 1.0)
    y = target[resolved_mask]
    indices = torch.clamp((p * bins).to(torch.long), max=bins - 1)
    ece = p.new_zeros(())
    for index in range(bins):
        selected = indices == index
        if bool(selected.any()):
            ece = ece + selected.to(p.dtype).mean() * (p[selected].mean() - y[selected].mean()).abs()
    return ece


def binary_auprc(probability: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Deterministic average precision at all distinct score thresholds."""

    probability = torch.as_tensor(probability)
    target = torch.as_tensor(target, device=probability.device, dtype=torch.bool)
    resolved_mask = _mask(mask, probability.shape, name="mask", device=probability.device)
    p = probability[resolved_mask]
    y = target[resolved_mask]
    positives = int(y.sum().item())
    if p.numel() == 0 or positives == 0:
        return probability.new_zeros(())
    order = torch.argsort(p, descending=True, stable=True)
    y_sorted = y[order].to(probability.dtype)
    true_positive = torch.cumsum(y_sorted, dim=0)
    precision = true_positive / torch.arange(
        1, y_sorted.numel() + 1, device=p.device, dtype=probability.dtype
    )
    return (precision * y_sorted).sum() / float(positives)


def binary_pairwise_rank_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    max_per_class: int = 128,
) -> torch.Tensor:
    """Rank positive spatial bins above negatives without shifting calibration.

    The pre-registered Occupancy AUPRC is defined on the ``>= 0.5`` event,
    while Brier is defined on the underlying soft occupied fraction. Directly
    adding a hard-label BCE changes the optimum probability and therefore
    fights Brier. This pairwise logistic loss depends only on logit
    differences, so it improves event ordering and is exactly invariant to a
    common calibration offset. Deterministic evenly-spaced subsampling keeps
    the Cartesian product bounded on 80x80 patches.
    """

    resolved_logits = torch.as_tensor(logits)
    resolved_target = torch.as_tensor(
        target, device=resolved_logits.device, dtype=torch.bool
    )
    resolved_mask = _mask(
        mask,
        resolved_logits.shape,
        name="mask",
        device=resolved_logits.device,
    )
    limit = int(max_per_class)
    if limit <= 0:
        raise ValueError("max_per_class must be positive")
    positive = resolved_logits[resolved_mask & resolved_target]
    negative = resolved_logits[resolved_mask & ~resolved_target]
    if positive.numel() == 0 or negative.numel() == 0:
        return resolved_logits.sum() * 0.0

    def _bounded(value: torch.Tensor) -> torch.Tensor:
        if value.numel() <= limit:
            return value
        indices = torch.linspace(
            0,
            value.numel() - 1,
            steps=limit,
            device=value.device,
            dtype=torch.float64,
        ).round().to(dtype=torch.long)
        return value.index_select(0, indices)

    positive = _bounded(positive)
    negative = _bounded(negative)
    return F.softplus(
        -(positive.unsqueeze(-1) - negative.unsqueeze(0))
    ).mean()


def censored_detour_loss(
    prediction_m: torch.Tensor,
    target_m: torch.Tensor,
    measured_mask: torch.Tensor,
    censored_mask: torch.Tensor,
    *,
    censor_lower_bound_m: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    prediction = torch.as_tensor(prediction_m)
    target = torch.as_tensor(target_m, device=prediction.device, dtype=prediction.dtype)
    measured = _mask(measured_mask, prediction.shape, name="measured_mask", device=prediction.device)
    censored = _mask(censored_mask, prediction.shape, name="censored_mask", device=prediction.device)
    if bool((measured & censored).any()):
        raise ValueError("measured and censored masks must be disjoint")
    losses = F.smooth_l1_loss(prediction, target, reduction="none") * measured.to(prediction.dtype)
    if censor_lower_bound_m is not None:
        lower = torch.as_tensor(censor_lower_bound_m, device=prediction.device, dtype=prediction.dtype)
        if lower.shape != prediction.shape:
            raise ValueError("censor lower bound must align with prediction")
        losses = losses + F.relu(lower - prediction) * censored.to(prediction.dtype)
    active = measured | censored
    return _masked_mean(losses, active)


def measured_detour_class_losses(
    prediction_m: torch.Tensor,
    target_m: torch.Tensor,
    measured_mask: torch.Tensor,
    *,
    positive_epsilon_m: float = 1.0e-6,
    mse_scale_m: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return positive, zero and positive-tail losses independently.

    Detour panels contain many exact zeros and a sparse long positive tail.
    A single averaged SmoothL1 objective can therefore minimize by emitting a
    small constant.  These terms let a formal recipe balance the two classes
    and add an MSE anchor that still reacts to physically important long
    detours instead of clipping all of their gradients.
    """

    prediction = torch.as_tensor(prediction_m)
    target = torch.as_tensor(
        target_m, device=prediction.device, dtype=prediction.dtype
    )
    measured = _mask(
        measured_mask,
        prediction.shape,
        name="measured_mask",
        device=prediction.device,
    )
    epsilon = float(positive_epsilon_m)
    scale = float(mse_scale_m)
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("positive_epsilon_m must be finite and non-negative")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("mse_scale_m must be finite and positive")
    positive = measured & (target > epsilon)
    zero = measured & ~positive
    smooth = F.smooth_l1_loss(prediction, target, reduction="none")
    positive_smooth_l1 = _masked_mean(smooth, positive)
    zero_smooth_l1 = _masked_mean(smooth, zero)
    positive_mse = _masked_mean(
        ((prediction - target) / scale).square(), positive
    )
    return positive_smooth_l1, zero_smooth_l1, positive_mse


def spatial_completion_loss(
    predictions: Mapping[str, torch.Tensor],
    raw_targets: Mapping[str, Any],
    *,
    weights: Optional[Mapping[str, float]] = None,
    semantic_class_weights: Optional[torch.Tensor] = None,
    reachability_class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    targets = validate_spatial_completion_targets(raw_targets)
    logits = torch.as_tensor(predictions["occupancy_bin_logits"])
    device = logits.device
    proper_logits = torch.as_tensor(
        predictions.get("occupancy_proper_bin_logits", logits),
        device=device,
        dtype=logits.dtype,
    )
    ranking_logits = torch.as_tensor(
        predictions.get("occupancy_ranking_bin_logits", logits),
        device=device,
        dtype=logits.dtype,
    )
    if (
        proper_logits.shape != logits.shape
        or ranking_logits.shape != logits.shape
    ):
        raise ValueError(
            "proper/ranking Occupancy logits must align with deployed logits"
        )
    if (
        not bool(torch.isfinite(proper_logits).all())
        or not bool(torch.isfinite(ranking_logits).all())
    ):
        raise ValueError("proper/ranking Occupancy logits must be finite")
    hidden_shape = logits.shape
    pair_shape = logits.shape[:-2]
    for name in (
        "hidden_occupied_count", "hidden_cell_count", "hidden_supervision_mask",
        "hidden_occupancy_target", "hidden_occupancy_binary_target",
    ):
        if tuple(targets[name].shape) != tuple(hidden_shape):
            raise ValueError(f"{name} must align with occupancy_bin_logits")
    for name in (
        "reachability_target", "reachability_measured_mask", "detour_target_m",
        "detour_measured_mask", "detour_censored_mask",
    ):
        if tuple(targets[name].shape) != tuple(pair_shape):
            raise ValueError(f"{name} must align with the pair panel")
    resolved = {
        name: value.to(device=device)
        for name, value in targets.items()
        if isinstance(value, torch.Tensor)
    }
    occupancy_nll = spatial_binomial_nll(
        proper_logits,
        resolved["hidden_occupied_count"],
        resolved["hidden_cell_count"],
        resolved["hidden_supervision_mask"],
    )
    # The count likelihood is statistically well-defined, but its gradient is
    # proportional to the number of native map cells in a pooled bin.  The
    # public Brier gate instead gives every spatial bin equal weight.  Keep the
    # exact likelihood as a metric/objective and expose an explicitly
    # equal-bin soft-label BCE so formal recipes can align training with that
    # deployment metric without changing or duplicating labels.
    occupancy_bin_bce = _masked_mean(
        F.binary_cross_entropy_with_logits(
            proper_logits,
            resolved["hidden_occupancy_target"].to(logits.dtype),
            reduction="none",
        ),
        resolved["hidden_supervision_mask"],
    )
    occupancy_binary_bce = _masked_mean(
        F.binary_cross_entropy_with_logits(
            proper_logits,
            resolved["hidden_occupancy_binary_target"].to(logits.dtype),
            reduction="none",
        ),
        resolved["hidden_supervision_mask"],
    )
    occupancy_binary_rank = binary_pairwise_rank_loss(
        ranking_logits,
        resolved["hidden_occupancy_binary_target"],
        resolved["hidden_supervision_mask"],
        max_per_class=int(
            (weights or {}).get("occupancy_binary_rank_max_per_class", 128)
        ),
    )
    probability = torch.sigmoid(proper_logits)
    occupancy_brier = brier_score(
        probability,
        resolved["hidden_occupancy_target"],
        resolved["hidden_supervision_mask"],
    )
    occupancy_stratified_brier_terms = []
    occupancy_target = resolved["hidden_occupancy_target"].to(
        dtype=probability.dtype
    )
    occupancy_support = resolved["hidden_supervision_mask"]
    for stratum_mask in (
        occupancy_support & (occupancy_target == 0.0),
        occupancy_support
        & (occupancy_target > 0.0)
        & (occupancy_target < 1.0),
        occupancy_support & (occupancy_target == 1.0),
    ):
        if bool(stratum_mask.any()):
            occupancy_stratified_brier_terms.append(
                _masked_mean(
                    (probability - occupancy_target).square(), stratum_mask
                )
            )
    occupancy_stratified_brier = (
        torch.stack(occupancy_stratified_brier_terms).mean()
        if occupancy_stratified_brier_terms
        else proper_logits.sum() * 0.0
    )
    path_support = predictions.get("reachability_path_support")
    if path_support is None:
        occupancy_path_bin_bce = logits.sum() * 0.0
        occupancy_path_brier = logits.sum() * 0.0
        occupancy_path_binary_rank = logits.sum() * 0.0
        occupancy_path_supervised_bins = logits.new_zeros(())
    else:
        path_support = torch.as_tensor(
            path_support, device=device, dtype=logits.dtype
        )
        if tuple(path_support.shape) != tuple(logits.shape):
            raise ValueError(
                "reachability_path_support must align with occupancy logits"
            )
        if (
            not bool(torch.isfinite(path_support).all())
            or bool((path_support < 0.0).any())
            or bool((path_support > 1.0).any())
        ):
            raise ValueError(
                "reachability_path_support must be finite and in [0,1]"
            )
        path_mask = (
            resolved["hidden_supervision_mask"] & (path_support > 0.0)
        )
        occupancy_path_bin_bce = _masked_mean(
            F.binary_cross_entropy_with_logits(
                proper_logits,
                resolved["hidden_occupancy_target"].to(logits.dtype),
                reduction="none",
            ),
            path_mask,
        )
        occupancy_path_brier = brier_score(
            probability,
            resolved["hidden_occupancy_target"],
            path_mask,
        )
        occupancy_path_binary_rank = binary_pairwise_rank_loss(
            ranking_logits,
            resolved["hidden_occupancy_binary_target"],
            path_mask,
            max_per_class=int(
                (weights or {}).get(
                    "occupancy_path_binary_rank_max_per_class", 128
                )
            ),
        )
        occupancy_path_supervised_bins = path_mask.to(logits.dtype).sum()
    reachability_logits = torch.as_tensor(
        predictions["reachability_logit"], device=device, dtype=logits.dtype
    )
    reachability_raw = F.binary_cross_entropy_with_logits(
        reachability_logits,
        resolved["reachability_target"].to(logits.dtype),
        reduction="none",
    )
    reachability_bce = _masked_mean(
        reachability_raw, resolved["reachability_measured_mask"]
    )
    # Keep this physical calibration score independent of the train-split
    # class weights below.  The weighted BCE/margin improve rare-class
    # discrimination, while this proper score anchors the emitted probability
    # to the real (unreweighted) Reachability distribution used by validation.
    reachability_brier = brier_score(
        torch.sigmoid(reachability_logits),
        resolved["reachability_target"],
        resolved["reachability_measured_mask"],
    )
    reachability_training_bce = reachability_bce
    if reachability_class_weights is not None:
        class_weights = torch.as_tensor(
            reachability_class_weights,
            device=device,
            dtype=reachability_raw.dtype,
        )
        if (
            tuple(class_weights.shape) != (2,)
            or not bool(torch.isfinite(class_weights).all())
            or bool((class_weights <= 0.0).any())
        ):
            raise ValueError(
                "reachability_class_weights must be finite positive [negative, positive]"
            )
        per_cell_weight = torch.where(
            resolved["reachability_target"] >= 0.5,
            class_weights[1],
            class_weights[0],
        )

        # A plain class-weighted BCE is not a proper score for the emitted
        # physical probability: its constant optimum follows the artificial
        # balanced class prior.  This is especially destructive with
        # batch_size=1 because the few negative-containing panels deliver a
        # large coherent update to the shared output offset.  Evaluate the
        # weighted loss at the corresponding prior-adjusted logit instead.
        # For eta=P(y=1|x), w0 and w1, the conditional optimum satisfies
        #
        #   sigmoid(z + log(w1/w0))
        #       = w1*eta / (w1*eta + w0*(1-eta)),
        #
        # hence z=logit(eta).  Rare negatives retain their relative gradient
        # weight, while the model's unadjusted sigmoid remains calibrated to
        # the physical Reachability distribution.
        prior_logit_adjustment = (
            class_weights[1].log() - class_weights[0].log()
        )
        reachability_balanced_raw = F.binary_cross_entropy_with_logits(
            reachability_logits + prior_logit_adjustment,
            resolved["reachability_target"].to(logits.dtype),
            reduction="none",
        )
        reachability_training_bce = _masked_mean(
            reachability_balanced_raw * per_cell_weight,
            resolved["reachability_measured_mask"],
        )
    detour = censored_detour_loss(
        predictions["detour_delta"],
        resolved["detour_target_m"],
        resolved["detour_measured_mask"],
        resolved["detour_censored_mask"],
        censor_lower_bound_m=raw_targets.get("detour_censor_lower_bound_m"),
    )
    (
        detour_positive,
        detour_zero,
        detour_positive_mse,
    ) = measured_detour_class_losses(
        predictions["detour_delta"],
        resolved["detour_target_m"],
        resolved["detour_measured_mask"],
        positive_epsilon_m=float(
            (weights or {}).get("detour_positive_epsilon_m", 1.0e-6)
        ),
        mse_scale_m=float(
            (weights or {}).get("detour_positive_mse_scale_m", 1.0)
        ),
    )
    detour_has_logit = predictions.get("detour_has_logit")
    detour_positive_magnitude = predictions.get(
        "detour_positive_magnitude"
    )
    hurdle_epsilon = float(
        (weights or {}).get("detour_hurdle_epsilon_m", 1.0e-4)
    )
    hurdle_positive_weight = float(
        (weights or {}).get("detour_hurdle_positive_weight", 1.0)
    )
    if (
        not math.isfinite(hurdle_epsilon)
        or hurdle_epsilon < 0.0
        or not math.isfinite(hurdle_positive_weight)
        or hurdle_positive_weight <= 0.0
    ):
        raise ValueError("Detour hurdle settings are invalid")
    if (detour_has_logit is None) != (detour_positive_magnitude is None):
        raise ValueError(
            "Detour hurdle logit and positive magnitude must appear together"
        )
    if detour_has_logit is None:
        detour_hurdle_presence = predictions["detour_delta"].sum() * 0.0
        detour_hurdle_magnitude = predictions["detour_delta"].sum() * 0.0
        detour_hurdle_magnitude_mse = (
            predictions["detour_delta"].sum() * 0.0
        )
    else:
        detour_has_logit = torch.as_tensor(
            detour_has_logit, device=device, dtype=logits.dtype
        )
        detour_positive_magnitude = torch.as_tensor(
            detour_positive_magnitude, device=device, dtype=logits.dtype
        )
        if (
            tuple(detour_has_logit.shape)
            != tuple(resolved["detour_target_m"].shape)
            or tuple(detour_positive_magnitude.shape)
            != tuple(resolved["detour_target_m"].shape)
        ):
            raise ValueError("Detour hurdle outputs must align with targets")
        material_positive = (
            resolved["detour_measured_mask"]
            & (resolved["detour_target_m"] > hurdle_epsilon)
        )
        presence_target = material_positive.to(dtype=logits.dtype)
        presence_raw = F.binary_cross_entropy_with_logits(
            detour_has_logit,
            presence_target,
            reduction="none",
            pos_weight=logits.new_tensor(hurdle_positive_weight),
        )
        detour_hurdle_presence = _masked_mean(
            presence_raw, resolved["detour_measured_mask"]
        )
        detour_hurdle_magnitude = _masked_mean(
            F.smooth_l1_loss(
                detour_positive_magnitude,
                resolved["detour_target_m"].to(logits.dtype),
                reduction="none",
            ),
            material_positive,
        )
        detour_hurdle_magnitude_mse = _masked_mean(
            (
                detour_positive_magnitude
                - resolved["detour_target_m"].to(logits.dtype)
            ).square(),
            material_positive,
        )
    semantic_logits = predictions.get("semantic_completion_logits")
    if "hidden_semantic_class_count" in resolved:
        if semantic_logits is None:
            raise KeyError(
                "v2 spatial targets require semantic_completion_logits"
            )
        semantic_logits = torch.as_tensor(
            semantic_logits, device=device, dtype=logits.dtype
        )
        expected_semantic_shape = resolved["hidden_semantic_class_count"].shape
        if tuple(semantic_logits.shape) != tuple(expected_semantic_shape):
            raise ValueError(
                "semantic completion logits must align with hidden semantic counts"
            )
        provenance = raw_targets.get("label_provenance")
        semantic_distribution = (
            str(
                provenance.get(
                    "semantic_target_distribution",
                    SEMANTIC_TARGET_DISTRIBUTION_HARD,
                )
            )
            if isinstance(provenance, Mapping)
            else SEMANTIC_TARGET_DISTRIBUTION_HARD
        )
        include_combinatorial_constant = (
            semantic_distribution == SEMANTIC_TARGET_DISTRIBUTION_HARD
        )
        semantic_nll = spatial_multinomial_nll(
            semantic_logits,
            resolved["hidden_semantic_class_count"],
            resolved["hidden_semantic_valid_count"],
            resolved["hidden_semantic_supervision_mask"],
            include_combinatorial_constant=include_combinatorial_constant,
        )
        semantic_training_loss = semantic_nll
        if semantic_class_weights is not None:
            semantic_training_loss = spatial_multinomial_nll(
                semantic_logits,
                resolved["hidden_semantic_class_count"],
                resolved["hidden_semantic_valid_count"],
                resolved["hidden_semantic_supervision_mask"],
                class_weights=semantic_class_weights,
                include_combinatorial_constant=False,
            )
        semantic_probability = torch.softmax(semantic_logits, dim=-3)
        semantic_brier = _masked_mean(
            (
                semantic_probability
                - resolved["hidden_semantic_target"].to(logits.dtype)
            )
            .square()
            .mean(dim=-3),
            resolved["hidden_semantic_supervision_mask"],
        )
        semantic_correct = (
            semantic_probability.argmax(dim=-3)
            == resolved["hidden_semantic_target"].argmax(dim=-3)
        ).to(logits.dtype)
        semantic_top1 = _masked_mean(
            semantic_correct, resolved["hidden_semantic_supervision_mask"]
        )
        semantic_top1_cross_entropy = _masked_mean(
            -torch.log_softmax(semantic_logits, dim=-3)
            .gather(
                -3,
                resolved["hidden_semantic_target"]
                .argmax(dim=-3, keepdim=True)
                .to(dtype=torch.long),
            )
            .squeeze(-3),
            resolved["hidden_semantic_supervision_mask"],
        )
        semantic_hard_index = resolved["hidden_semantic_target"].argmax(
            dim=-3, keepdim=True
        )
        semantic_correct_logit = semantic_logits.gather(
            -3, semantic_hard_index
        ).squeeze(-3)
        semantic_other_logit = semantic_logits.masked_fill(
            torch.zeros_like(semantic_logits, dtype=torch.bool).scatter(
                -3, semantic_hard_index, True
            ),
            float("-inf"),
        ).amax(dim=-3)
    else:
        semantic_nll = logits.sum() * 0.0
        semantic_training_loss = logits.sum() * 0.0
        semantic_brier = logits.sum() * 0.0
        semantic_top1 = logits.sum() * 0.0
        semantic_top1_cross_entropy = logits.sum() * 0.0
        semantic_correct_logit = None
        semantic_other_logit = None

    residual_terms = []
    for name in (
        "geometry_context_residual_logits",
        "geometry_global_context_residual_logits",
        "occupancy_ranking_residual_logits",
        "depth_effective_residual_logits",
        "feature_effective_residual_logits",
        "semantic_effective_residual_logits",
    ):
        value = predictions.get(name)
        if value is None:
            continue
        residual = torch.as_tensor(value, device=device, dtype=logits.dtype)
        if residual.shape != logits.shape:
            raise ValueError(f"{name} must align with occupancy_bin_logits")
        residual_terms.append(
            _masked_mean(
                residual.square(), resolved["hidden_supervision_mask"]
            )
        )
    occupancy_residual_l2 = (
        torch.stack(residual_terms).mean()
        if residual_terms
        else logits.sum() * 0.0
    )

    w = {
        "occupancy": 1.0,
        "occupancy_bin_bce": 0.0,
        "occupancy_binary_bce": 0.0,
        "occupancy_binary_rank": 0.0,
        "occupancy_binary_rank_max_per_class": 128.0,
        "occupancy_path_bin_bce": 0.0,
        "occupancy_path_brier": 0.0,
        "occupancy_path_binary_rank": 0.0,
        "occupancy_path_binary_rank_max_per_class": 128.0,
        "reachability": 1.0,
        "reachability_brier": 0.0,
        "reachability_margin": 0.0,
        "reachability_margin_logit": 0.5,
        "reachability_threshold_margin": 0.0,
        "reachability_positive_min_logit": 0.0,
        "reachability_negative_max_logit": 0.0,
        "reachability_world_row_bias": 0.0,
        "detour": 1.0,
        "detour_positive": 0.0,
        "detour_zero": 0.0,
        "detour_positive_mse": 0.0,
        "detour_positive_epsilon_m": 1.0e-6,
        "detour_positive_mse_scale_m": 1.0,
        "detour_hurdle_presence": 0.0,
        "detour_hurdle_magnitude": 0.0,
        "detour_hurdle_magnitude_mse": 0.0,
        "detour_hurdle_epsilon_m": 1.0e-4,
        "detour_hurdle_positive_weight": 1.0,
        "brier": 0.0,
        "occupancy_stratified_brier": 0.0,
        "semantic": 1.0,
        "semantic_brier": 0.0,
        "semantic_top1_cross_entropy": 0.0,
        "semantic_top1_margin": 0.0,
        "semantic_top1_margin_logit": 0.05,
        "residual_l2": 0.0,
    }
    if weights is not None:
        for name, value in weights.items():
            if name not in w:
                raise ValueError(f"unknown spatial loss weight {name!r}")
            w[name] = float(value)
    margin_beta = float(w["reachability_margin"])
    margin_logit = float(w["reachability_margin_logit"])
    threshold_margin_beta = float(w["reachability_threshold_margin"])
    positive_min_logit = float(w["reachability_positive_min_logit"])
    negative_max_logit = float(w["reachability_negative_max_logit"])
    world_row_bias_beta = float(w["reachability_world_row_bias"])
    reachability_brier_beta = float(w["reachability_brier"])
    semantic_brier_beta = float(w["semantic_brier"])
    semantic_top1_beta = float(w["semantic_top1_cross_entropy"])
    semantic_top1_margin_beta = float(w["semantic_top1_margin"])
    semantic_top1_margin_logit = float(w["semantic_top1_margin_logit"])
    if (
        not math.isfinite(reachability_brier_beta)
        or reachability_brier_beta < 0.0
        or not math.isfinite(margin_beta)
        or margin_beta < 0.0
        or not math.isfinite(margin_logit)
        or margin_logit < 0.0
        or not math.isfinite(threshold_margin_beta)
        or threshold_margin_beta < 0.0
        or not math.isfinite(positive_min_logit)
        or not math.isfinite(negative_max_logit)
        or positive_min_logit < negative_max_logit
        or not math.isfinite(world_row_bias_beta)
        or world_row_bias_beta < 0.0
        or not math.isfinite(semantic_brier_beta)
        or semantic_brier_beta < 0.0
        or not math.isfinite(semantic_top1_beta)
        or semantic_top1_beta < 0.0
        or not math.isfinite(semantic_top1_margin_beta)
        or semantic_top1_margin_beta < 0.0
        or not math.isfinite(semantic_top1_margin_logit)
        or semantic_top1_margin_logit < 0.0
    ):
        raise ValueError(
            "Reachability Brier/margin or semantic proper-score/margin "
            "settings are invalid"
        )
    if semantic_correct_logit is None or semantic_other_logit is None:
        semantic_top1_margin = logits.sum() * 0.0
    else:
        semantic_top1_margin = _masked_mean(
            F.relu(
                semantic_other_logit
                - semantic_correct_logit
                + semantic_top1_margin_logit
            ),
            resolved["hidden_semantic_supervision_mask"],
        )
    reachability_margin = _rowwise_binary_logit_margin(
        reachability_logits,
        resolved["reachability_target"],
        resolved["reachability_measured_mask"],
        margin_logit=margin_logit,
    )
    reachability_threshold_margin = _binary_logit_threshold_margin(
        reachability_logits,
        resolved["reachability_target"],
        resolved["reachability_measured_mask"],
        positive_min_logit=positive_min_logit,
        negative_max_logit=negative_max_logit,
    )
    world_residual = predictions.get("world_reachability_logit_residual")
    if world_residual is None:
        reachability_world_row_bias = reachability_logits.sum() * 0.0
    else:
        world_residual = torch.as_tensor(
            world_residual,
            device=device,
            dtype=reachability_logits.dtype,
        )
        if tuple(world_residual.shape) != tuple(reachability_logits.shape):
            raise ValueError(
                "world_reachability_logit_residual must align with reachability"
            )
        reachability_world_row_bias = _rowwise_masked_mean_square(
            world_residual,
            resolved["reachability_measured_mask"],
        )
    total = (
        w["occupancy"] * occupancy_nll
        + w["occupancy_bin_bce"] * occupancy_bin_bce
        + w["occupancy_binary_bce"] * occupancy_binary_bce
        + w["occupancy_binary_rank"] * occupancy_binary_rank
        + w["occupancy_path_bin_bce"] * occupancy_path_bin_bce
        + w["occupancy_path_brier"] * occupancy_path_brier
        + w["occupancy_path_binary_rank"] * occupancy_path_binary_rank
        + w["reachability"] * reachability_training_bce
        + reachability_brier_beta * reachability_brier
        + margin_beta * reachability_margin
        + threshold_margin_beta * reachability_threshold_margin
        + world_row_bias_beta * reachability_world_row_bias
        + w["detour"] * detour
        + w["detour_positive"] * detour_positive
        + w["detour_zero"] * detour_zero
        + w["detour_positive_mse"] * detour_positive_mse
        + w["detour_hurdle_presence"] * detour_hurdle_presence
        + w["detour_hurdle_magnitude"] * detour_hurdle_magnitude
        + w["detour_hurdle_magnitude_mse"]
        * detour_hurdle_magnitude_mse
        + w["brier"] * occupancy_brier
        + w["occupancy_stratified_brier"]
        * occupancy_stratified_brier
        + w["semantic"] * semantic_training_loss
        + semantic_brier_beta * semantic_brier
        + semantic_top1_beta * semantic_top1_cross_entropy
        + semantic_top1_margin_beta * semantic_top1_margin
        + w["residual_l2"] * occupancy_residual_l2
    )
    return {
        "loss": total,
        "occupancy_binomial_nll": occupancy_nll,
        "occupancy_bin_bce": occupancy_bin_bce,
        "occupancy_binary_bce": occupancy_binary_bce,
        "occupancy_binary_rank": occupancy_binary_rank,
        "occupancy_path_bin_bce": occupancy_path_bin_bce,
        "occupancy_path_brier": occupancy_path_brier,
        "occupancy_path_binary_rank": occupancy_path_binary_rank,
        "occupancy_path_supervised_bins": occupancy_path_supervised_bins,
        "occupancy_brier": occupancy_brier,
        "occupancy_stratified_brier": occupancy_stratified_brier,
        "occupancy_ece": expected_calibration_error(
            probability,
            resolved["hidden_occupancy_target"],
            resolved["hidden_supervision_mask"],
        ),
        "occupancy_auprc": binary_auprc(
            probability,
            resolved["hidden_occupancy_binary_target"],
            resolved["hidden_supervision_mask"],
        ),
        "occupancy_residual_l2": occupancy_residual_l2,
        "reachability_bce": reachability_bce,
        "reachability_training_bce": reachability_training_bce,
        "reachability_margin": reachability_margin,
        "reachability_threshold_margin": reachability_threshold_margin,
        "reachability_world_row_bias": reachability_world_row_bias,
        "reachability_brier": reachability_brier,
        "reachability_ece": expected_calibration_error(
            torch.sigmoid(reachability_logits),
            resolved["reachability_target"],
            resolved["reachability_measured_mask"],
        ),
        "detour_censored_loss": detour,
        "detour_positive_smooth_l1": detour_positive,
        "detour_zero_smooth_l1": detour_zero,
        "detour_positive_mse": detour_positive_mse,
        "detour_hurdle_presence_bce": detour_hurdle_presence,
        "detour_hurdle_magnitude_smooth_l1": detour_hurdle_magnitude,
        "detour_hurdle_magnitude_mse": detour_hurdle_magnitude_mse,
        "semantic_multinomial_nll": semantic_nll,
        "semantic_training_loss": semantic_training_loss,
        "semantic_brier": semantic_brier,
        "semantic_top1_accuracy": semantic_top1,
        "semantic_top1_cross_entropy": semantic_top1_cross_entropy,
        "semantic_top1_margin": semantic_top1_margin,
    }


__all__ = [
    "SEMANTIC_TARGET_DISTRIBUTION_HARD",
    "SEMANTIC_TARGET_DISTRIBUTION_SOFT",
    "SEMANTIC_TARGET_DISTRIBUTIONS",
    "SPATIAL_TARGET_SCHEMA",
    "SPATIAL_TARGET_SCHEMA_V1",
    "SPATIAL_TARGET_SCHEMA_V2",
    "SPATIAL_TARGET_SCHEMAS",
    "binary_auprc",
    "brier_score",
    "censored_detour_loss",
    "measured_detour_class_losses",
    "effective_number_class_weights",
    "expected_calibration_error",
    "spatial_binomial_nll",
    "spatial_multinomial_nll",
    "spatial_completion_loss",
    "validate_spatial_completion_targets",
]
