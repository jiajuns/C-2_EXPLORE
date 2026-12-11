"""Noise-floor evidence for repeated rollout teacher branches.

This module is deliberately independent from the training target.  A probe
contains repeated outcomes for the same frozen decision snapshot and the same
first action under a preregistered continuation-seed panel.  It never mutates
the central ``teacher_scores`` used by historical datasets.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from typing import Any, Mapping, Sequence

import torch


ROLLOUT_NOISE_SCHEMA = "rollout_teacher_noise_probe.v1"
ROLLOUT_NOISE_METHOD = "frozen_snapshot_seeded_continuation_replay_v1"
ROLLOUT_NOISE_MIN_REPEATS = 3
ROLLOUT_NOISE_ALPHA = 0.05


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _tensor_payload(value: torch.Tensor) -> Mapping[str, Any]:
    tensor = value.detach().cpu()
    values = tensor.tolist()
    if tensor.is_floating_point():
        # JSON does not have a portable NaN representation.  Invalid cells are
        # already identified by the measured mask, so hash a finite sentinel.
        values = torch.nan_to_num(
            tensor,
            nan=0.0,
            posinf=1.0e300,
            neginf=-1.0e300,
        ).tolist()
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "values": values,
    }


def derive_rollout_noise_seed_panel(
    *,
    snapshot_id: str,
    base_seed: int,
    count: int,
) -> list[int]:
    """Derive a stable, snapshot-scoped continuation seed panel."""

    snapshot = str(snapshot_id).strip()
    if not snapshot:
        raise ValueError("snapshot_id must be non-empty")
    repeats = int(count)
    if repeats < ROLLOUT_NOISE_MIN_REPEATS:
        raise ValueError("rollout noise probe requires at least 3 repeats")
    panel: list[int] = []
    for index in range(repeats):
        digest = hashlib.sha256(
            (
                f"{ROLLOUT_NOISE_SCHEMA}|{snapshot}|{int(base_seed)}|"
                f"continuation|{index}"
            ).encode("utf-8")
        ).digest()
        panel.append(int.from_bytes(digest[:8], "big") & ((1 << 63) - 1))
    if len(panel) != len(set(panel)):
        raise RuntimeError("derived rollout noise seed panel contains a collision")
    return panel


def _enumerate_pairs(measured_mask: torch.Tensor) -> torch.Tensor:
    pairs: list[list[int]] = []
    for row in range(int(measured_mask.shape[0])):
        columns = torch.nonzero(
            measured_mask[row], as_tuple=False
        ).flatten().tolist()
        pairs.extend(
            [row, int(left), int(right)]
            for left, right in itertools.combinations(columns, 2)
        )
    if not pairs:
        return torch.empty((0, 3), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long)


def _pair_sign_flip_rate(pair_gaps: torch.Tensor) -> torch.Tensor:
    """Fraction of seed pairs that disagree in sign for each candidate pair."""

    replay_count, pair_count = map(int, pair_gaps.shape)
    result = torch.zeros((pair_count,), dtype=torch.float64)
    comparisons = list(itertools.combinations(range(replay_count), 2))
    if not comparisons:
        return result
    signs = torch.sign(pair_gaps)
    for pair_idx in range(pair_count):
        disagreements = sum(
            int(signs[left, pair_idx] != signs[right, pair_idx])
            for left, right in comparisons
        )
        result[pair_idx] = float(disagreements) / float(len(comparisons))
    return result


def build_rollout_noise_probe(
    scores_by_seed: Any,
    *,
    measured_mask: Any,
    seed_panel: Sequence[int],
    snapshot_id: str,
    objective: str,
    alpha: float = ROLLOUT_NOISE_ALPHA,
    path_m_by_seed: Any | None = None,
    protocol_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build self-contained cell, pair-gap and row-level noise evidence.

    ``scores_by_seed`` has shape ``[R,N,M]``.  The seed axis represents fresh
    branch environments restored to the same state, with an identical first
    action and only continuation random sources reseeded.
    """

    scores = torch.as_tensor(scores_by_seed, dtype=torch.float64).detach().cpu()
    if scores.dim() != 3:
        raise ValueError("scores_by_seed must have shape [R,N,M]")
    replay_count, row_count, column_count = map(int, scores.shape)
    if replay_count < ROLLOUT_NOISE_MIN_REPEATS:
        raise ValueError("rollout noise probe requires at least 3 repeats")
    seeds = [int(seed) for seed in seed_panel]
    if len(seeds) != replay_count or len(seeds) != len(set(seeds)):
        raise ValueError("seed_panel must contain one unique seed per replay")
    measured = torch.as_tensor(measured_mask, dtype=torch.bool).detach().cpu()
    if tuple(measured.shape) != (row_count, column_count):
        raise ValueError("measured_mask shape disagrees with scores_by_seed")
    if measured.any() and not bool(torch.isfinite(scores[:, measured]).all()):
        raise ValueError("measured rollout scores must be finite for every seed")
    if not 0.0 < float(alpha) < 1.0 or not math.isfinite(float(alpha)):
        raise ValueError("alpha must be finite and strictly between 0 and 1")

    paths = None
    if path_m_by_seed is not None:
        paths = torch.as_tensor(
            path_m_by_seed, dtype=torch.float64
        ).detach().cpu()
        if paths.shape != scores.shape:
            raise ValueError("path_m_by_seed shape disagrees with scores_by_seed")
        if measured.any() and not bool(torch.isfinite(paths[:, measured]).all()):
            raise ValueError("measured rollout paths must be finite for every seed")

    cell_mean = torch.full_like(scores[0], float("nan"))
    cell_std = torch.full_like(scores[0], float("nan"))
    if measured.any():
        cell_mean[measured] = scores[:, measured].mean(dim=0)
        cell_std[measured] = scores[:, measured].std(dim=0, unbiased=True)

    pair_indices = _enumerate_pairs(measured)
    pair_count = int(pair_indices.shape[0])
    pair_gap_by_seed = torch.empty(
        (replay_count, pair_count), dtype=torch.float64
    )
    if pair_count:
        rows, left, right = pair_indices.unbind(dim=1)
        pair_gap_by_seed = scores[:, rows, left] - scores[:, rows, right]
        pair_gap_mean = pair_gap_by_seed.mean(dim=0)
        pair_gap_std = pair_gap_by_seed.std(dim=0, unbiased=True)
        deviations = (pair_gap_by_seed - pair_gap_mean.view(1, -1)).abs()
        pair_noise_halfwidth = torch.quantile(
            deviations,
            1.0 - float(alpha),
            dim=0,
            interpolation="linear",
        )
        pair_resolvable_mask = pair_gap_mean.abs() > pair_noise_halfwidth
        pair_sign_flip_rate = _pair_sign_flip_rate(pair_gap_by_seed)
    else:
        pair_gap_mean = torch.empty((0,), dtype=torch.float64)
        pair_gap_std = torch.empty((0,), dtype=torch.float64)
        pair_noise_halfwidth = torch.empty((0,), dtype=torch.float64)
        pair_resolvable_mask = torch.empty((0,), dtype=torch.bool)
        pair_sign_flip_rate = torch.empty((0,), dtype=torch.float64)

    row_signal_span = torch.full((row_count,), float("nan"), dtype=torch.float64)
    row_noise_halfwidth = torch.full_like(row_signal_span, float("nan"))
    row_signal_to_noise = torch.full_like(row_signal_span, float("nan"))
    row_sign_flip_rate = torch.full_like(row_signal_span, float("nan"))
    for row in range(row_count):
        columns = torch.nonzero(measured[row], as_tuple=False).flatten()
        if int(columns.numel()) < 2:
            continue
        means = cell_mean[row, columns]
        row_signal_span[row] = means.max() - means.min()
        row_pair_mask = pair_indices[:, 0] == row
        halfwidths = pair_noise_halfwidth[row_pair_mask]
        flips = pair_sign_flip_rate[row_pair_mask]
        row_noise_halfwidth[row] = torch.median(halfwidths)
        row_sign_flip_rate[row] = flips.mean()
        denominator = row_noise_halfwidth[row]
        if float(denominator) == 0.0:
            row_signal_to_noise[row] = (
                float("inf") if float(row_signal_span[row]) > 0.0 else 0.0
            )
        else:
            row_signal_to_noise[row] = row_signal_span[row] / denominator

    finite_deviations = (
        (pair_gap_by_seed - pair_gap_mean.view(1, -1)).abs().reshape(-1)
        if pair_count
        else torch.empty((0,), dtype=torch.float64)
    )
    pooled_epsilon = (
        float(
            torch.quantile(
                finite_deviations,
                1.0 - float(alpha),
                interpolation="linear",
            ).item()
        )
        if int(finite_deviations.numel())
        else float("nan")
    )
    protocol = {
        "schema": ROLLOUT_NOISE_SCHEMA,
        "method": ROLLOUT_NOISE_METHOD,
        "snapshot_id": str(snapshot_id),
        "objective": str(objective),
        "replay_count": replay_count,
        "seed_panel": seeds,
        "seed_panel_sha256": _stable_hash(seeds),
        "alpha": float(alpha),
        "quantile": "torch_linear",
        "branch_contract": (
            "same_snapshot_same_first_action_reseed_continuation_sources"
        ),
        "training_target_mutated": False,
    }
    if protocol_extra:
        overlap = set(protocol).intersection(protocol_extra)
        if overlap:
            raise ValueError(
                "protocol_extra cannot replace frozen fields: "
                + ", ".join(sorted(overlap))
            )
        protocol.update(dict(protocol_extra))
    evidence_payload = {
        "protocol": protocol,
        "measured_mask": _tensor_payload(measured),
        "scores_by_seed": _tensor_payload(scores),
        "pair_indices": _tensor_payload(pair_indices),
        "pair_gap_by_seed": _tensor_payload(pair_gap_by_seed),
        "pair_noise_halfwidth": _tensor_payload(pair_noise_halfwidth),
    }
    if paths is not None:
        evidence_payload["path_m_by_seed"] = _tensor_payload(paths)

    return {
        "rollout_noise_scores_by_seed": scores,
        "rollout_noise_path_m_by_seed": paths,
        "rollout_noise_measured_mask": measured,
        "rollout_noise_seed_panel": torch.tensor(seeds, dtype=torch.long),
        "rollout_noise_cell_mean": cell_mean,
        "rollout_noise_cell_std": cell_std,
        "rollout_noise_pair_indices": pair_indices,
        "rollout_noise_pair_gap_by_seed": pair_gap_by_seed,
        "rollout_noise_pair_gap_mean": pair_gap_mean,
        "rollout_noise_pair_gap_std": pair_gap_std,
        "rollout_noise_pair_halfwidth": pair_noise_halfwidth,
        "rollout_noise_pair_resolvable_mask": pair_resolvable_mask,
        "rollout_noise_pair_sign_flip_rate": pair_sign_flip_rate,
        "rollout_noise_row_signal_span": row_signal_span,
        "rollout_noise_row_halfwidth": row_noise_halfwidth,
        "rollout_noise_row_signal_to_noise": row_signal_to_noise,
        "rollout_noise_row_sign_flip_rate": row_sign_flip_rate,
        "rollout_noise_pooled_epsilon": pooled_epsilon,
        "rollout_noise_protocol": protocol,
        "rollout_noise_protocol_hash": _stable_hash(protocol),
        "rollout_noise_evidence_hash": _stable_hash(evidence_payload),
    }


__all__ = [
    "ROLLOUT_NOISE_ALPHA",
    "ROLLOUT_NOISE_METHOD",
    "ROLLOUT_NOISE_MIN_REPEATS",
    "ROLLOUT_NOISE_SCHEMA",
    "build_rollout_noise_probe",
    "derive_rollout_noise_seed_panel",
]
