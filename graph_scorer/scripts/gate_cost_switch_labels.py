#!/usr/bin/env python3
"""Gate proposed cost-correction and switch-advantage labels offline.

``switch_regret_labels`` is a teacher-score-unit, non-negative shortfall, not
a signed switch advantage. For robot i with locked frontier c, collection uses

    keep_i = teacher_scores[i, c]
    switch_value_ij = teacher_scores[i, j] - replan_cost * 1[j != c]
    switch_regret_ij = max(0, keep_i + margin - switch_value_ij)

Higher teacher scores are better. A positive label says candidate j falls
short of keeping the lock (plus margin) after the switch cost. A zero label on
a switch-required cell says switching is at least as good under that margin.
``switch_regret_mask`` is true only when the locked target matched a valid
frontier column and that candidate cell was actually evaluated by the teacher.
The unrelated legacy ``switch_risk_ij`` key is not used and may be None.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from graph_scorer.training.teacher_trainer import split_teacher_files
from graph_scorer.consequence_target_contracts import (
    TRAVEL_COST_OVERHEAD_SCHEMA,
    validate_travel_overhead_labels,
)


RANK_MIN_DIFF = 0.05
ZERO_EPS = 1.0e-8
LOCK_MATCH_TOLERANCE_M = 1.5


@dataclass
class SampleRecord:
    path: Path
    split: str
    sample: Dict[str, Any]
    valid: torch.Tensor
    progress: torch.Tensor
    path_length: torch.Tensor
    distance: torch.Tensor
    distance_m: torch.Tensor
    belief_astar_distance_m: torch.Tensor
    belief_astar_distance_mask: torch.Tensor
    nominal_truncated_distance_m: torch.Tensor
    area: torch.Tensor
    contract_mode: str = "legacy_fixed_horizon"


@dataclass
class CellTable:
    label: torch.Tensor
    distance: torch.Tensor
    area: torch.Tensor
    valid: torch.Tensor
    train: torch.Tensor
    val: torch.Tensor
    row_ids: List[Tuple[str, int]]
    scene_ids: List[str]
    analytic_cost: Optional[torch.Tensor] = None


def _as_matrix(value: Any, name: str, path: Path, dtype: torch.dtype) -> torch.Tensor:
    if value is None:
        raise KeyError(f"{path}: missing or None-valued {name}")
    tensor = torch.as_tensor(value, dtype=dtype).detach().cpu()
    if tensor.dim() != 2:
        raise ValueError(f"{path}: {name} must be [N, M], got {tuple(tensor.shape)}")
    return tensor


def _distance_matrix(graph_data: Any, shape: Tuple[int, int]) -> torch.Tensor:
    distance = torch.full(shape, float("nan"), dtype=torch.float32)
    try:
        edge_store = graph_data["robot", "to", "frontier"]
        edge_index = edge_store.edge_index.detach().cpu()
        edge_attr = edge_store.edge_attr.detach().cpu()
    except (AttributeError, KeyError, TypeError):
        return distance
    if edge_index.numel() == 0 or edge_attr.dim() != 2 or edge_attr.shape[1] <= 2:
        return distance
    robot_idx = edge_index[0].to(dtype=torch.long)
    frontier_idx = edge_index[1].to(dtype=torch.long)
    keep = (
        (robot_idx >= 0)
        & (robot_idx < shape[0])
        & (frontier_idx >= 0)
        & (frontier_idx < shape[1])
    )
    distance[robot_idx[keep], frontier_idx[keep]] = edge_attr[keep, 2].to(dtype=torch.float32)
    return distance


def _parse_map_bounds(bounds: Any) -> Optional[Tuple[float, float, float, float]]:
    try:
        flat = list(bounds)
        if len(flat) == 2:
            (x_min, x_max), (y_min, y_max) = flat
        elif len(flat) == 4:
            x_min, x_max, y_min, y_max = flat
        else:
            return None
        return float(x_min), float(x_max), float(y_min), float(y_max)
    except Exception:
        return None


def _map_diagonal_m(sample: Dict[str, Any]) -> Optional[float]:
    bounds = _parse_map_bounds(sample.get("map_bounds_xy"))
    if bounds is None:
        return None
    x_min, x_max, y_min, y_max = bounds
    x_span = abs(x_max - x_min)
    y_span = abs(y_max - y_min)
    diagonal = (x_span * x_span + y_span * y_span) ** 0.5
    return diagonal if diagonal > 1.0e-8 else None


def _nominal_horizon_m(sample: Dict[str, Any]) -> Optional[float]:
    meta = sample.get("meta") or {}
    if str(meta.get("rollout_mode", "")) != "fixed_astar_distance":
        return None
    repeat = meta.get("label_execute_repeat", meta.get("execute_repeat"))
    nominal_step = meta.get("rollout_distance_m")
    if repeat is None or nominal_step is None:
        return None
    try:
        value = float(repeat) * float(nominal_step)
    except (TypeError, ValueError):
        return None
    return value if value > 0.0 else None


def load_records(
    dataset_dir: Path,
    *,
    val_ratio: float,
    split_by: str,
    split_seed: int,
    max_samples: Optional[int],
) -> List[SampleRecord]:
    files = sorted(path for path in dataset_dir.glob("*.pt") if path.is_file())
    if max_samples is not None:
        files = files[: max(int(max_samples), 0)]
    if not files:
        raise ValueError(f"no .pt samples found in {dataset_dir}")
    train_files, val_files = split_teacher_files(
        files,
        val_ratio=float(val_ratio),
        split_by=str(split_by),
        seed=int(split_seed),
    )
    split_lookup = {path: "train" for path in train_files}
    split_lookup.update({path: "val" for path in val_files})
    records = []
    for path in files:
        sample = torch.load(path, map_location="cpu", weights_only=False)
        valid_raw = sample.get("valid_mask")
        if valid_raw is None:
            valid_raw = sample.get("label_mask")
        valid = _as_matrix(valid_raw, "valid_mask/label_mask", path, torch.bool)
        progress = _as_matrix(sample.get("future_progress_rate"), "future_progress_rate", path, torch.float32)
        travel_payload = sample.get("travel_cost_labels")
        strict_travel = (
            isinstance(travel_payload, Mapping)
            and travel_payload.get("schema") == TRAVEL_COST_OVERHEAD_SCHEMA
        )
        travel_supervision = None
        if strict_travel:
            travel_supervision = validate_travel_overhead_labels(
                sample, source=str(path)
            )
            valid = valid & travel_supervision.measured_mask
            path_length = travel_supervision.executed_cost_m
        else:
            path_length = _as_matrix(
                sample.get("future_executed_path_length"),
                "future_executed_path_length",
                path,
                torch.float32,
            )
        area = _as_matrix(
            sample.get("target_local_pocket_area_m2"),
            "target_local_pocket_area_m2",
            path,
            torch.float32,
        )
        shape = tuple(valid.shape)
        matrices = (
            ("future_progress_rate", progress),
            ("future_executed_path_length", path_length),
            ("target_local_pocket_area_m2", area),
        )
        for name, tensor in matrices:
            if tuple(tensor.shape) != shape:
                raise ValueError(f"{path}: {name} shape {tuple(tensor.shape)} != valid shape {shape}")
        distance = _distance_matrix(sample.get("graph_data"), shape)
        diagonal = _map_diagonal_m(sample)
        distance_m = distance * diagonal if diagonal is not None else torch.full_like(distance, float("nan"))
        stored_belief_astar = (
            travel_supervision.analytic_cost_m
            if travel_supervision is not None
            else sample.get("belief_astar_distance_m")
        )
        stored_belief_mask = (
            travel_supervision.measured_mask
            if travel_supervision is not None
            else sample.get("belief_astar_distance_mask")
        )
        if stored_belief_astar is None:
            belief_astar_distance_m = distance_m.clone()
            belief_astar_distance_mask = torch.isfinite(belief_astar_distance_m)
        else:
            belief_astar_distance_m = _as_matrix(
                stored_belief_astar,
                "belief_astar_distance_m",
                path,
                torch.float32,
            )
            if tuple(belief_astar_distance_m.shape) != shape:
                raise ValueError(
                    f"{path}: belief_astar_distance_m shape "
                    f"{tuple(belief_astar_distance_m.shape)} != valid shape {shape}"
                )
            belief_astar_distance_mask = (
                torch.isfinite(belief_astar_distance_m)
                if stored_belief_mask is None
                else _as_matrix(
                    stored_belief_mask,
                    "belief_astar_distance_mask",
                    path,
                    torch.bool,
                )
            )
            if tuple(belief_astar_distance_mask.shape) != shape:
                raise ValueError(
                    f"{path}: belief_astar_distance_mask shape "
                    f"{tuple(belief_astar_distance_mask.shape)} != valid shape {shape}"
                )
        horizon = _nominal_horizon_m(sample)
        nominal_truncated = (
            torch.minimum(
                belief_astar_distance_m,
                torch.full_like(belief_astar_distance_m, horizon),
            )
            if horizon is not None
            else torch.full_like(distance, float("nan"))
        )
        if travel_supervision is not None:
            nominal_truncated = travel_supervision.analytic_cost_m
        records.append(
            SampleRecord(
                path=path,
                split=split_lookup[path],
                sample=sample,
                valid=valid,
                progress=progress,
                path_length=path_length,
                distance=distance,
                distance_m=distance_m,
                belief_astar_distance_m=belief_astar_distance_m,
                belief_astar_distance_mask=belief_astar_distance_mask,
                nominal_truncated_distance_m=nominal_truncated,
                area=area,
                contract_mode=(
                    "executed_cost_residual_v1"
                    if strict_travel
                    else "legacy_fixed_horizon"
                ),
            )
        )
    return records


def _quantiles(values: torch.Tensor) -> Dict[str, Optional[float]]:
    values = values[torch.isfinite(values)].to(dtype=torch.float32)
    if values.numel() == 0:
        return {"q25": None, "median": None, "q75": None}
    q = torch.quantile(values, torch.tensor([0.25, 0.5, 0.75]))
    return {"q25": float(q[0].item()), "median": float(q[1].item()), "q75": float(q[2].item())}


def _distribution(values: torch.Tensor) -> Dict[str, Any]:
    values = values[torch.isfinite(values)].to(dtype=torch.float32)
    if values.numel() == 0:
        return {"count": 0, "mean": None, "std": None, **_quantiles(values)}
    return {
        "count": int(values.numel()),
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()),
        **_quantiles(values),
    }


def _pearson(left: torch.Tensor, right: torch.Tensor) -> Optional[float]:
    keep = torch.isfinite(left) & torch.isfinite(right)
    left = left[keep].to(dtype=torch.float64)
    right = right[keep].to(dtype=torch.float64)
    if left.numel() < 2:
        return None
    left = left - left.mean()
    right = right - right.mean()
    denominator = torch.sqrt((left ** 2).sum() * (right ** 2).sum())
    if float(denominator.item()) <= 1.0e-12:
        return None
    return float((left * right).sum().item() / denominator.item())


def _rankdata(values: torch.Tensor) -> torch.Tensor:
    values = values.to(dtype=torch.float64)
    order = torch.argsort(values, stable=True)
    ranks = torch.empty_like(values)
    start = 0
    while start < values.numel():
        end = start + 1
        while end < values.numel() and float(values[order[end]].item()) == float(values[order[start]].item()):
            end += 1
        average_rank = 0.5 * float(start + end - 1)
        ranks[order[start:end]] = average_rank
        start = end
    return ranks


def _spearman(left: torch.Tensor, right: torch.Tensor) -> Optional[float]:
    keep = torch.isfinite(left) & torch.isfinite(right)
    left = left[keep]
    right = right[keep]
    if left.numel() < 2:
        return None
    return _pearson(_rankdata(left), _rankdata(right))


def _median_iqr(values: Sequence[float]) -> Dict[str, Any]:
    tensor = torch.tensor(list(values), dtype=torch.float32)
    if tensor.numel() == 0:
        return {"count": 0, "median": None, "q25": None, "q75": None, "iqr": None}
    q = torch.quantile(tensor, torch.tensor([0.25, 0.5, 0.75]))
    return {
        "count": int(tensor.numel()),
        "median": float(q[1].item()),
        "q25": float(q[0].item()),
        "q75": float(q[2].item()),
        "iqr": float((q[2] - q[0]).item()),
    }


def _cell_table(records: Sequence[SampleRecord]) -> CellTable:
    labels = []
    distances = []
    areas = []
    valid = []
    train = []
    val = []
    row_ids: List[Tuple[str, int]] = []
    scene_ids: List[str] = []
    analytic_cost = []
    for record in records:
        cells = record.progress.numel()
        labels.append(record.progress.reshape(-1))
        distances.append(record.distance.reshape(-1))
        areas.append(record.area.reshape(-1))
        valid.append(record.valid.reshape(-1))
        train.append(torch.full((cells,), record.split == "train", dtype=torch.bool))
        val.append(torch.full((cells,), record.split == "val", dtype=torch.bool))
        analytic_cost.append(record.nominal_truncated_distance_m.reshape(-1))
        for robot_idx in range(record.progress.shape[0]):
            row_ids.extend([(record.path.name, robot_idx)] * record.progress.shape[1])
        scene = str((record.sample.get("meta") or {}).get("scene") or record.path.stem)
        scene_ids.extend([scene] * cells)
    return CellTable(
        label=torch.cat(labels),
        distance=torch.cat(distances),
        area=torch.cat(areas),
        valid=torch.cat(valid),
        train=torch.cat(train),
        val=torch.cat(val),
        row_ids=row_ids,
        scene_ids=scene_ids,
        analytic_cost=torch.cat(analytic_cost),
    )


def _cost_residual_gate(records: Sequence[SampleRecord], feature_table: CellTable) -> Dict[str, Any]:
    """Test whether learned correction can beat direct belief-distance cost.

    The analytic prediction is the decision-time server-belief distance
    truncated to the branch execution horizon.  The truth is branch-executed
    path length.  Training features may predict only the residual; all reported
    metrics are on the combined physical-cost prediction.
    """

    if feature_table.analytic_cost is None:
        raise RuntimeError("cost gate requires analytic_cost")
    actual = torch.cat([record.path_length.reshape(-1) for record in records])
    belief_masks = torch.cat(
        [record.belief_astar_distance_mask.reshape(-1) for record in records]
    )
    baseline = feature_table.analytic_cost
    finite = (
        feature_table.valid
        & torch.isfinite(actual)
        & torch.isfinite(baseline)
        & torch.isfinite(feature_table.distance)
        & torch.isfinite(feature_table.area)
        & belief_masks
    )
    residual = actual - baseline
    residual_table = CellTable(
        label=residual,
        distance=feature_table.distance,
        area=feature_table.area,
        valid=feature_table.valid,
        train=feature_table.train,
        val=feature_table.val,
        row_ids=feature_table.row_ids,
        scene_ids=feature_table.scene_ids,
        analytic_cost=baseline,
    )
    cost_table = CellTable(
        label=actual,
        distance=feature_table.distance,
        area=feature_table.area,
        valid=feature_table.valid,
        train=feature_table.train,
        val=feature_table.val,
        row_ids=feature_table.row_ids,
        scene_ids=feature_table.scene_ids,
        analytic_cost=baseline,
    )
    train = finite & feature_table.train
    val = finite & feature_table.val
    train_residual_mean = float(residual[train].mean().item()) if bool(train.any()) else 0.0
    predictions = {
        "analytic_astar_direct": baseline,
        "constant_residual": baseline + train_residual_mean,
    }
    if bool(train.any()) and bool(val.any()):
        binned_residual = _distance_binned_prediction(residual_table, train, val)
        knn_residual = _knn_prediction(residual_table, train, val, k=10)
        predictions["distance_binned_residual_5"] = baseline + binned_residual
        predictions["knn_distance_area_residual_k10"] = baseline + knn_residual
    metrics = {
        name: _metric_report(prediction, cost_table, val)
        for name, prediction in predictions.items()
    }
    for name, prediction in predictions.items():
        metrics[name]["per_scene"] = _per_scene_metric_report(
            prediction,
            cost_table,
            val,
        )
    baseline_rank = float(metrics["analytic_astar_direct"].get("row_rank_acc") or 0.0)
    residual_ranks = [
        float(report.get("row_rank_acc") or 0.0)
        for name, report in metrics.items()
        if name not in {"analytic_astar_direct", "constant_residual"}
    ]
    best_rank_gain = max(residual_ranks) - baseline_rank if residual_ranks else None

    eligible_rows = nonconstant_rows = 0
    for record in records:
        row_baseline = record.nominal_truncated_distance_m
        row_residual = record.path_length - row_baseline
        row_finite = (
            record.valid
            & record.belief_astar_distance_mask
            & torch.isfinite(row_residual)
        )
        for robot_idx in range(row_residual.shape[0]):
            values = row_residual[robot_idx, row_finite[robot_idx]]
            if values.numel() < 2:
                continue
            eligible_rows += 1
            nonconstant_rows += int(float((values.max() - values.min()).item()) > 0.10)
    residual_values = residual[finite]
    residual_stats = _distribution(residual_values)
    residual_stats["nonzero_fraction_abs_gt_0.10m"] = (
        float((residual_values.abs() > 0.10).float().mean().item())
        if residual_values.numel()
        else None
    )
    nonconstant_fraction = nonconstant_rows / max(eligible_rows, 1)
    stored_field_fraction = float(
        sum(
            int(
                record.sample.get("belief_astar_distance_m") is not None
                or record.contract_mode == "executed_cost_residual_v1"
            )
            for record in records
        )
        / max(len(records), 1)
    )
    valid_cells = int(feature_table.valid.sum().item())
    astar_coverage = float(
        (feature_table.valid & belief_masks).sum().item() / max(valid_cells, 1)
    )
    failures = []
    if int(finite.sum().item()) < 100:
        failures.append("cost_residual_cells<100")
    if float(residual_stats.get("std") or 0.0) <= 0.10:
        failures.append("cost_residual_std<=0.10m")
    if float(residual_stats.get("nonzero_fraction_abs_gt_0.10m") or 0.0) < 0.10:
        failures.append("cost_nonzero_residual_fraction<0.10")
    if nonconstant_fraction < 0.10:
        failures.append("cost_nonconstant_residual_row_fraction<0.10")
    if best_rank_gain is None or best_rank_gain < 0.05:
        failures.append("cost_residual_rank_gain_over_astar<0.05")
    if stored_field_fraction < 0.95:
        failures.append("stored_belief_astar_sample_fraction<0.95")
    if astar_coverage < 0.80:
        failures.append("belief_astar_coverage_among_valid<0.80")
    strict_contract = any(
        record.contract_mode == "executed_cost_residual_v1" for record in records
    )
    return {
        "contract": (
            "executed_cost_m = decision_time_belief_astar_m + delta_cost"
            if strict_contract
            else "executed_path_length = truncated_server_belief_astar + delta_cost"
        ),
        "target_schema": (
            TRAVEL_COST_OVERHEAD_SCHEMA if strict_contract else "legacy_fixed_horizon"
        ),
        "residual_distribution_m": residual_stats,
        "belief_astar": {
            "measured_cells": int(finite.sum().item()),
            "valid_cells": valid_cells,
            "coverage_among_valid": astar_coverage,
            "stored_field_sample_fraction": stored_field_fraction,
        },
        "row_signal": {
            "eligible_rows": eligible_rows,
            "nonconstant_residual_rows": nonconstant_rows,
            "nonconstant_residual_row_fraction": nonconstant_fraction,
        },
        "baselines_held_out": metrics,
        "rank_gain_over_analytic_astar": best_rank_gain,
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
    }


def _row_rank_pair_counts(
    prediction: torch.Tensor,
    label: torch.Tensor,
    mask: torch.Tensor,
    row_ids: Sequence[Any],
    *,
    min_diff: float,
) -> Tuple[int, int]:
    groups: Dict[Any, List[int]] = {}
    for index, row_id in enumerate(row_ids):
        if bool(mask[index]):
            groups.setdefault(row_id, []).append(index)
    correct = 0
    total = 0
    for indices in groups.values():
        for left_pos in range(len(indices) - 1):
            left = indices[left_pos]
            for right_pos in range(left_pos + 1, len(indices)):
                right = indices[right_pos]
                target_delta = float(label[left].item() - label[right].item())
                if abs(target_delta) <= float(min_diff):
                    continue
                pred_delta = float(prediction[left].item() - prediction[right].item())
                total += 1
                if pred_delta * target_delta > 0.0:
                    correct += 1
    return correct, total


def _metric_report(
    prediction: torch.Tensor,
    table: CellTable,
    mask: torch.Tensor,
) -> Dict[str, Any]:
    mask = mask & torch.isfinite(prediction) & torch.isfinite(table.label)
    if not bool(mask.any()):
        return {
            "count": 0,
            "rmse": None,
            "label_std": None,
            "rmse_over_std": None,
            "row_rank_acc": None,
            "row_rank_pairs": 0,
        }
    diff = prediction[mask] - table.label[mask]
    rmse = float(torch.sqrt((diff ** 2).mean()).item())
    label_std = float(table.label[mask].std(unbiased=False).item())
    correct, total = _row_rank_pair_counts(
        prediction,
        table.label,
        mask,
        table.row_ids,
        min_diff=RANK_MIN_DIFF,
    )
    return {
        "count": int(mask.sum().item()),
        "rmse": rmse,
        "label_std": label_std,
        "rmse_over_std": rmse / max(label_std, 1.0e-8),
        "row_rank_acc": None if total == 0 else float(correct / total),
        "row_rank_pairs": total,
    }


def _per_scene_metric_report(
    prediction: torch.Tensor,
    table: CellTable,
    mask: torch.Tensor,
) -> Dict[str, Any]:
    groups: Dict[str, List[int]] = {}
    for index, scene in enumerate(table.scene_ids):
        if bool(mask[index]):
            groups.setdefault(scene, []).append(index)
    reports: Dict[str, Dict[str, Any]] = {}
    rmse_ratios: List[float] = []
    ranks: List[float] = []
    for scene, indices in sorted(groups.items()):
        scene_mask = torch.zeros_like(mask, dtype=torch.bool)
        scene_mask[torch.tensor(indices, dtype=torch.long)] = True
        report = _metric_report(prediction, table, scene_mask)
        reports[scene] = report
        if report.get("label_std") is not None and float(report["label_std"]) > 1.0e-8:
            rmse_ratios.append(float(report["rmse_over_std"]))
        if report.get("row_rank_acc") is not None:
            ranks.append(float(report["row_rank_acc"]))
    return {
        "scene_count": len(reports),
        "scenes": reports,
        "quantiles": {
            "rmse_over_std": _median_iqr(rmse_ratios),
            "row_rank_acc": _median_iqr(ranks),
        },
    }


def _distance_binned_prediction(table: CellTable, train_mask: torch.Tensor, query_mask: torch.Tensor) -> torch.Tensor:
    prediction = torch.full_like(table.label, float("nan"))
    distance = table.distance[train_mask]
    label = table.label[train_mask]
    edges = torch.quantile(distance, torch.linspace(0.0, 1.0, 6))
    train_bins = torch.bucketize(distance, edges[1:-1])
    global_mean = label.mean()
    means = []
    for bin_idx in range(5):
        in_bin = train_bins == bin_idx
        means.append(label[in_bin].mean() if bool(in_bin.any()) else global_mean)
    means_tensor = torch.stack(means)
    query_bins = torch.bucketize(table.distance[query_mask], edges[1:-1])
    prediction[query_mask] = means_tensor[query_bins]
    return prediction


def _knn_prediction(table: CellTable, train_mask: torch.Tensor, query_mask: torch.Tensor, k: int = 10) -> torch.Tensor:
    prediction = torch.full_like(table.label, float("nan"))
    train_features = torch.stack((table.distance[train_mask], table.area[train_mask]), dim=1)
    query_features = torch.stack((table.distance[query_mask], table.area[query_mask]), dim=1)
    mean = train_features.mean(dim=0)
    scale = train_features.std(dim=0, unbiased=False).clamp_min(1.0e-8)
    train_features = (train_features - mean) / scale
    query_features = (query_features - mean) / scale
    neighbor_count = min(int(k), int(train_features.shape[0]))
    if neighbor_count <= 0:
        return prediction
    max_elements = 2_000_000
    chunk_size = max(1, min(1024, max_elements // max(int(train_features.shape[0]), 1)))
    outputs = []
    train_label = table.label[train_mask]
    for start in range(0, query_features.shape[0], chunk_size):
        distances = torch.cdist(query_features[start : start + chunk_size], train_features)
        indices = torch.topk(distances, k=neighbor_count, largest=False, dim=1).indices
        outputs.append(train_label[indices].mean(dim=1))
    prediction[query_mask] = torch.cat(outputs)
    return prediction


def gate_a(records: Sequence[SampleRecord]) -> Dict[str, Any]:
    values = []
    row_stds = []
    row_rhos = []
    eligible_rows = 0
    nonconstant_rows = 0
    path_values = []
    path_distances = []
    path_nominal = []
    path_rows = 0
    path_constant_rows = 0
    horizon_cells = 0
    horizon_saturated = 0

    for record in records:
        base_mask = record.valid & torch.isfinite(record.progress)
        values.append(record.progress[base_mask])
        path_mask = record.valid & torch.isfinite(record.path_length)
        path_values.append(record.path_length[path_mask])
        path_distances.append(record.distance[path_mask])
        path_nominal.append(record.nominal_truncated_distance_m[path_mask])
        horizon = _nominal_horizon_m(record.sample)
        if horizon is not None:
            horizon_cells += int(path_mask.sum().item())
            horizon_saturated += int((record.path_length[path_mask] >= 0.999 * horizon).sum().item())
        for robot_idx in range(record.progress.shape[0]):
            row_mask = base_mask[robot_idx]
            if int(row_mask.sum().item()) >= 2:
                eligible_rows += 1
                row_value = record.progress[robot_idx, row_mask]
                row_stds.append(float(row_value.std(unbiased=False).item()))
                if float((row_value.max() - row_value.min()).item()) > 0.05:
                    nonconstant_rows += 1
                rho = _spearman(row_value, record.distance[robot_idx, row_mask])
                if rho is not None:
                    row_rhos.append(rho)
            path_row_mask = path_mask[robot_idx]
            if int(path_row_mask.sum().item()) >= 2:
                path_rows += 1
                row_path = record.path_length[robot_idx, path_row_mask]
                if float((row_path.max() - row_path.min()).item()) <= ZERO_EPS:
                    path_constant_rows += 1

    progress_values = torch.cat(values) if values else torch.empty(0)
    progress_distribution = _distribution(progress_values)
    progress_distribution.update(
        {
            "p_zero": (
                float((progress_values.abs() <= ZERO_EPS).float().mean().item())
                if progress_values.numel()
                else None
            ),
            "p_saturated_ge_0_999": (
                float((progress_values >= 0.999).float().mean().item())
                if progress_values.numel()
                else None
            ),
        }
    )
    table = _cell_table(records)
    train_mask = table.train & table.valid & torch.isfinite(table.label)
    val_mask = table.val & table.valid & torch.isfinite(table.label)
    feature_train = train_mask & torch.isfinite(table.distance) & torch.isfinite(table.area)
    feature_val = val_mask & torch.isfinite(table.distance) & torch.isfinite(table.area)
    train_mean = float(table.label[train_mask].mean().item()) if bool(train_mask.any()) else 0.0
    predictions = {
        "constant_eta_1": torch.ones_like(table.label),
        "train_mean": torch.full_like(table.label, train_mean),
    }
    anchor_val_mask = val_mask
    if bool(feature_train.any()) and bool(feature_val.any()):
        predictions["distance_binned_5"] = _distance_binned_prediction(table, feature_train, feature_val)
        predictions["knn_distance_area_k10"] = _knn_prediction(table, feature_train, feature_val, k=10)
        anchor_val_mask = feature_val
    anchors = {
        name: _metric_report(prediction, table, anchor_val_mask)
        for name, prediction in predictions.items()
    }

    baseline_rank = max(
        float(metrics["row_rank_acc"] or 0.0)
        for name, metrics in anchors.items()
        if name in {"constant_eta_1", "train_mean"}
    )
    learned_ranks = [
        float(metrics["row_rank_acc"] or 0.0)
        for name, metrics in anchors.items()
        if name in {"distance_binned_5", "knn_distance_area_k10"}
    ]
    best_rank_improvement = max(learned_ranks) - baseline_rank if learned_ranks else None
    rho_summary = _median_iqr(row_rhos)
    nonconstant_fraction = nonconstant_rows / max(eligible_rows, 1)
    failures = []
    if nonconstant_fraction < 0.30:
        failures.append("non_constant_row_fraction<0.30")
    median_rho = rho_summary["median"]
    if median_rho is None:
        failures.append("median_distance_rho_not_available")
    elif abs(float(median_rho)) > 0.90:
        failures.append("abs_median_distance_rho>0.90")
    if best_rank_improvement is None or best_rank_improvement < 0.05:
        failures.append("anchor_rank_acc_improvement<0.05")

    path = torch.cat(path_values) if path_values else torch.empty(0)
    path_distance = torch.cat(path_distances) if path_distances else torch.empty(0)
    path_nominal_expected = torch.cat(path_nominal) if path_nominal else torch.empty(0)
    cost_residual = _cost_residual_gate(records, table)
    r3_degraded_samples = 0
    for record in records:
        meta = record.sample.get("meta") or {}
        comm_range = meta.get("comm_max_range_m")
        if bool(meta.get("simulate_comm_delivery", False)) and comm_range is not None:
            try:
                is_r3 = float(comm_range) <= 3.01
            except (TypeError, ValueError):
                is_r3 = False
            r3_degraded_samples += int(is_r3)
    r3_fraction = r3_degraded_samples / max(len(records), 1)
    strict_travel_fraction = sum(
        int(record.contract_mode == "executed_cost_residual_v1")
        for record in records
    ) / max(len(records), 1)
    mixed_travel_contracts = 0.0 < strict_travel_fraction < 0.95
    if mixed_travel_contracts:
        cost_residual["failures"].append("mixed_travel_target_contracts")
        cost_residual["verdict"] = "FAIL"
    # The v1 overhead contract is already an explicit fixed-target estimand;
    # it must not be downgraded to the historical R3/endpoint diagnostic gate.
    use_cost_residual_verdict = (
        strict_travel_fraction >= 0.95 or r3_fraction >= 0.80
    ) and not mixed_travel_contracts
    fixed_distance_fraction = sum(
        int(str((record.sample.get("meta") or {}).get("rollout_mode", "")) == "fixed_astar_distance")
        for record in records
    ) / max(len(records), 1)
    if strict_travel_fraction >= 0.95:
        fixed_distance_fraction = strict_travel_fraction
    if use_cost_residual_verdict and strict_travel_fraction < 0.95 and fixed_distance_fraction < 0.95:
        cost_residual["failures"].append("fixed_astar_distance_sample_fraction<0.95")
        cost_residual["verdict"] = "FAIL"
    cost_residual["fixed_astar_distance_sample_fraction"] = fixed_distance_fraction
    selected_failures = cost_residual["failures"] if use_cost_residual_verdict else failures
    return {
        "distribution": progress_distribution,
        "row_signal": {
            "eligible_rows": eligible_rows,
            "non_constant_rows": nonconstant_rows,
            "non_constant_row_fraction": nonconstant_fraction,
            "median_within_row_std": _median_iqr(row_stds)["median"],
        },
        "distance_copyability": {
            "within_row_spearman": rho_summary,
            "global_pearson": _pearson(table.label[table.valid], table.distance[table.valid]),
            "copyable_warning": median_rho is not None and abs(float(median_rho)) >= 0.90,
        },
        "anchors": anchors,
        "anchor_rank_acc_baseline": baseline_rank,
        "anchor_best_rank_acc_improvement": best_rank_improvement,
        "future_executed_path_length": {
            "distribution": _distribution(path),
            "pearson_with_distance_norm": _pearson(path, path_distance),
            "pearson_with_min_distance_k_nominal_step": _pearson(path, path_nominal_expected),
            "nominal_horizon_cells": horizon_cells,
            "p_at_nominal_horizon": horizon_saturated / max(horizon_cells, 1) if horizon_cells else None,
            "eligible_rows": path_rows,
            "p_row_constant": path_constant_rows / max(path_rows, 1),
        },
        "cost_residual_feasibility": cost_residual,
        "verdict_basis": (
            "cost_residual_under_r3_comm_degradation"
            if use_cost_residual_verdict
            else "legacy_progress_diagnostic"
        ),
        "r3_degraded_sample_fraction": r3_fraction,
        "strict_travel_contract_sample_fraction": strict_travel_fraction,
        "verdict": "PASS" if not selected_failures else "FAIL",
        "failures": selected_failures,
    }


def _latest_lock_rows(sample: Dict[str, Any], num_rows: int) -> List[bool]:
    present = sample.get("history_target_present")
    if present is None:
        return [False] * num_rows
    present = torch.as_tensor(present).to(dtype=torch.bool)
    history_mask = sample.get("history_mask")
    mask = None if history_mask is None else torch.as_tensor(history_mask).to(dtype=torch.bool)
    active = []
    for row in range(num_rows):
        if row >= present.shape[0]:
            active.append(False)
            continue
        if present.dim() == 1:
            active.append(bool(present[row].item()))
            continue
        if mask is not None and row < mask.shape[0] and bool(mask[row].any()):
            index = int(torch.where(mask[row])[0][-1].item())
        else:
            index = int(present.shape[1] - 1)
        active.append(bool(present[row, index].item()))
    return active


def _recover_locked_columns(
    sample: Dict[str, Any],
    num_rows: int,
    num_frontiers: int,
) -> List[Optional[int]]:
    """Match the latest historical target to current frontier columns."""
    columns: List[Optional[int]] = [None] * num_rows
    graph_data = sample.get("graph_data")
    target_xy = sample.get("history_target_xy")
    target_present = sample.get("history_target_present")
    history_mask = sample.get("history_mask")
    if graph_data is None or target_xy is None or target_present is None:
        return columns
    try:
        frontier_xy = torch.as_tensor(graph_data["frontier"].x, dtype=torch.float32)[:num_frontiers, :2]
        target_xy = torch.as_tensor(target_xy, dtype=torch.float32)
        target_present = torch.as_tensor(target_present, dtype=torch.bool)
        history_mask = (
            torch.ones_like(target_present, dtype=torch.bool)
            if history_mask is None
            else torch.as_tensor(history_mask, dtype=torch.bool)
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return columns
    if (
        frontier_xy.dim() != 2
        or frontier_xy.shape[1] < 2
        or frontier_xy.shape[0] == 0
        or target_xy.dim() != 3
        or target_present.dim() != 2
        or history_mask.dim() != 2
    ):
        return columns

    bounds = _parse_map_bounds(sample.get("map_bounds_xy"))
    available_rows = min(
        num_rows,
        int(target_xy.shape[0]),
        int(target_present.shape[0]),
        int(history_mask.shape[0]),
    )
    available_steps = min(
        int(target_xy.shape[1]),
        int(target_present.shape[1]),
        int(history_mask.shape[1]),
    )
    for row in range(available_rows):
        valid_steps = torch.where(history_mask[row, :available_steps])[0]
        if valid_steps.numel() == 0:
            continue
        last = int(valid_steps[-1].item())
        if not bool(target_present[row, last].item()):
            columns[row] = -1
            continue
        locked_xy = target_xy[row, last, :2]
        if bounds is not None:
            x_min, x_max, y_min, y_max = bounds
            span = torch.tensor(
                [max(x_max - x_min, 1.0e-6), max(y_max - y_min, 1.0e-6)],
                dtype=torch.float32,
            )
            origin = torch.tensor([x_min, y_min], dtype=torch.float32)
            locked_norm = (locked_xy - origin) / span
            distances = ((frontier_xy - locked_norm) * span).square().sum(dim=1).sqrt()
            tolerance = LOCK_MATCH_TOLERANCE_M
        elif bool((locked_xy.abs() <= 1.5).all().item()):
            distances = (frontier_xy - locked_xy).square().sum(dim=1).sqrt()
            tolerance = 0.03
        else:
            continue
        nearest = int(torch.argmin(distances).item())
        columns[row] = nearest if float(distances[nearest].item()) <= tolerance else -1
    return columns


def gate_b(records: Sequence[SampleRecord]) -> Dict[str, Any]:
    sample_any = 0
    total_rows = 0
    total_cells = 0
    masked_rows = 0
    valid_cells = 0
    masked_cells = 0
    labels_all = []
    masked_row_count = 0
    nonconstant_rows = 0
    active_lock_states = 0
    active_lock_rows = 0
    determinate_lock_rows = 0
    locked_inside_rows = 0
    advantage_values = []
    advantage_labels = []
    advantage_row_rhos = []
    advantage_rows = 0
    favorable_switch_cells = 0
    favorable_determinate_cells = 0
    semantic_caveats = [
        "switch_regret is a clipped non-negative shortfall, not a signed advantage",
        "zero regret is ambiguous for the keep cell unless switch_required_ij is checked",
        "raw teacher-score advantage excludes switch_replan_cost and switch_margin",
    ]

    for record in records:
        sample = record.sample
        shape = tuple(record.valid.shape)
        total_rows += shape[0]
        total_cells += record.valid.numel()
        valid_cells += int(record.valid.sum().item())
        labels = sample.get("switch_regret_labels")
        mask_value = sample.get("switch_regret_mask")
        if labels is None or mask_value is None:
            mask = torch.zeros(shape, dtype=torch.bool)
            regret = torch.zeros(shape, dtype=torch.float32)
            labels = {}
        else:
            mask = torch.as_tensor(mask_value, dtype=torch.bool)
            regret_value = labels.get("switch_regret_ij") if isinstance(labels, dict) else None
            if tuple(mask.shape) != shape or regret_value is None:
                mask = torch.zeros(shape, dtype=torch.bool)
                regret = torch.zeros(shape, dtype=torch.float32)
                labels = labels if isinstance(labels, dict) else {}
            else:
                regret = torch.as_tensor(regret_value, dtype=torch.float32)
                if tuple(regret.shape) != shape:
                    mask = torch.zeros(shape, dtype=torch.bool)
                    regret = torch.zeros(shape, dtype=torch.float32)
        mask = mask & record.valid & torch.isfinite(regret)
        if bool(mask.any()):
            sample_any += 1
            labels_all.append(regret[mask])
        masked_cells += int(mask.sum().item())

        lock_rows = _latest_lock_rows(sample, shape[0])
        recovered_columns = _recover_locked_columns(sample, shape[0], shape[1])
        if any(lock_rows):
            active_lock_states += 1
        active_lock_rows += sum(int(value) for value in lock_rows)
        meta = sample.get("meta") or {}
        robot_names = list(meta.get("robot_names") or [str(index) for index in range(shape[0])])
        available_meta = meta.get("locked_target_candidate_available")
        locked_valid = labels.get("locked_target_valid_i") if isinstance(labels, dict) else None
        same = labels.get("same_as_locked_target_ij") if isinstance(labels, dict) else None
        same_tensor = None if same is None else torch.as_tensor(same, dtype=torch.float32)
        locked_valid_tensor = None if locked_valid is None else torch.as_tensor(locked_valid, dtype=torch.bool)

        teacher_scores = sample.get("teacher_scores")
        teacher = None if teacher_scores is None else torch.as_tensor(teacher_scores, dtype=torch.float32)
        keep_values = labels.get("keep_value_i") if isinstance(labels, dict) else None
        keep_tensor = None if keep_values is None else torch.as_tensor(keep_values, dtype=torch.float32)
        required = labels.get("switch_required_ij") if isinstance(labels, dict) else None
        required_tensor = None if required is None else torch.as_tensor(required, dtype=torch.float32)
        if required_tensor is None and same_tensor is not None:
            required_tensor = 1.0 - same_tensor

        for row in range(shape[0]):
            row_mask = mask[row]
            if bool(row_mask.any()):
                masked_rows += 1
                masked_row_count += 1
                row_labels = regret[row, row_mask]
                if row_labels.numel() >= 2 and float((row_labels.max() - row_labels.min()).item()) > ZERO_EPS:
                    nonconstant_rows += 1
            if lock_rows[row]:
                determined = False
                inside = False
                if isinstance(available_meta, dict) and row < len(robot_names) and robot_names[row] in available_meta:
                    determined = True
                    inside = bool(available_meta[robot_names[row]])
                elif recovered_columns[row] is not None:
                    determined = True
                    inside = int(recovered_columns[row]) >= 0
                elif (
                    locked_valid_tensor is not None
                    and row < locked_valid_tensor.numel()
                    and bool(locked_valid_tensor[row].item())
                ):
                    determined = True
                    inside = True
                elif same_tensor is not None and row < same_tensor.shape[0] and bool((same_tensor[row] > 0.5).any()):
                    determined = True
                    inside = True
                if determined:
                    determinate_lock_rows += 1
                    locked_inside_rows += int(inside)

            if not bool(row_mask.any()) or teacher is None or tuple(teacher.shape) != shape:
                continue
            keep_value = None
            if keep_tensor is not None and row < keep_tensor.numel():
                keep_value = float(keep_tensor[row].item())
            elif same_tensor is not None and row < same_tensor.shape[0]:
                same_indices = torch.where((same_tensor[row] > 0.5) & row_mask)[0]
                if same_indices.numel() == 1:
                    keep_value = float(teacher[row, int(same_indices[0].item())].item())
            elif recovered_columns[row] is not None and int(recovered_columns[row]) >= 0:
                locked_col = int(recovered_columns[row])
                if locked_col < shape[1] and bool(row_mask[locked_col]):
                    keep_value = float(teacher[row, locked_col].item())
            if keep_value is not None:
                candidate_scores = teacher[row, row_mask]
                finite = torch.isfinite(candidate_scores) & (candidate_scores > -1.0e8)
                if bool(finite.any()):
                    advantage = keep_value - candidate_scores[finite]
                    row_regret = regret[row, row_mask][finite]
                    advantage_values.append(advantage)
                    advantage_labels.append(row_regret)
                    advantage_rows += 1
                    rho = _spearman(advantage, row_regret)
                    if rho is not None:
                        advantage_row_rhos.append(rho)

            if required_tensor is not None and tuple(required_tensor.shape) == shape:
                favorable = row_mask & (required_tensor[row] > 0.5) & (regret[row] <= ZERO_EPS)
                favorable_switch_cells += int(favorable.sum().item())
                favorable_determinate_cells += int(row_mask.sum().item())

    labels_tensor = torch.cat(labels_all) if labels_all else torch.empty(0)
    stats = _distribution(labels_tensor)
    stats.update(
        {
            "p_zero": float((labels_tensor.abs() <= ZERO_EPS).float().mean().item()) if labels_tensor.numel() else None,
            "p_negative": float((labels_tensor < -ZERO_EPS).float().mean().item()) if labels_tensor.numel() else None,
            "p_positive": float((labels_tensor > ZERO_EPS).float().mean().item()) if labels_tensor.numel() else None,
        }
    )
    row_coverage = masked_rows / max(total_rows, 1)
    nonconstant_fraction = nonconstant_rows / max(masked_row_count, 1)
    label_std = float(stats["std"] or 0.0)
    failures = []
    if row_coverage < 0.15:
        failures.append("masked_row_coverage<0.15")
    if label_std <= 0.0:
        failures.append("masked_label_std<=0")
    if nonconstant_fraction < 0.30:
        failures.append("non_constant_masked_row_fraction<0.30")

    advantage = torch.cat(advantage_values) if advantage_values else torch.empty(0)
    advantage_label = torch.cat(advantage_labels) if advantage_labels else torch.empty(0)
    if active_lock_rows > 0 and determinate_lock_rows == active_lock_rows:
        linkage_status = "DETERMINABLE"
    elif determinate_lock_rows > 0:
        linkage_status = "PARTIAL"
    else:
        linkage_status = "NOT-DETERMINABLE"
    if masked_row_count > 0 and advantage_rows == masked_row_count:
        advantage_status = "DETERMINABLE"
    elif advantage_rows > 0:
        advantage_status = "PARTIAL"
    else:
        advantage_status = "NOT-DETERMINABLE"
    return {
        "coverage": {
            "samples": len(records),
            "sample_any_mask_fraction": sample_any / max(len(records), 1),
            "robot_rows": total_rows,
            "masked_row_fraction": row_coverage,
            "total_cells": total_cells,
            "valid_cells": valid_cells,
            "mask_true_cells": masked_cells,
            "mask_true_cell_rate_overall": masked_cells / max(total_cells, 1),
            "mask_true_cell_rate_among_valid": masked_cells / max(valid_cells, 1),
        },
        "label_stats": stats,
        "row_signal": {
            "masked_rows": masked_row_count,
            "non_constant_masked_rows": nonconstant_rows,
            "non_constant_masked_row_fraction": nonconstant_fraction,
        },
        "lock_context": {
            "decision_states_with_active_lock_fraction": active_lock_states / max(len(records), 1),
            "robot_rows_with_active_lock_fraction": active_lock_rows / max(total_rows, 1),
            "candidate_linkage_status": linkage_status,
            "determinate_active_lock_rows": determinate_lock_rows,
            "locked_target_inside_candidate_fraction": (
                locked_inside_rows / determinate_lock_rows if determinate_lock_rows else None
            ),
            "required_extra_collection_field_if_not_determinable": (
                None
                if linkage_status == "DETERMINABLE"
                else "locked_frontier_index_i (-1 when the historical lock is absent from current candidates)"
            ),
        },
        "derived_advantage": {
            "status": advantage_status,
            "reason_if_not_determinable": (
                None
                if advantage_status == "DETERMINABLE"
                else (
                    "teacher_scores cannot be linked to keep without keep_value_i, "
                    "same_as_locked_target_ij, or locked_frontier_index_i"
                )
            ),
            "distribution": _distribution(advantage),
            "global_pearson_with_switch_regret": _pearson(advantage, advantage_label),
            "within_row_spearman": _median_iqr(advantage_row_rhos),
            "rows": advantage_rows,
        },
        "label_implied_behavior": {
            "favorable_switch_cells": favorable_switch_cells,
            "masked_cell_denominator": masked_cells,
            "determinable_masked_cells": favorable_determinate_cells,
            "fraction_masked_cells_switching_advantageous": (
                favorable_switch_cells / masked_cells
                if masked_cells and favorable_determinate_cells == masked_cells
                else None
            ),
            "definition": "switch_required_ij is true and switch_regret_ij is zero",
        },
        "semantics_caveats": semantic_caveats,
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
    }


def analyze_dataset(
    dataset_dir: Path,
    *,
    val_ratio: float = 0.2,
    split_by: str = "scene",
    split_seed: int = 1,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    records = load_records(
        dataset_dir,
        val_ratio=val_ratio,
        split_by=split_by,
        split_seed=split_seed,
        max_samples=max_samples,
    )
    return {
        "meta": {
            "dataset_dir": str(dataset_dir),
            "samples": len(records),
            "train_samples": sum(record.split == "train" for record in records),
            "val_samples": sum(record.split == "val" for record in records),
            "val_ratio": float(val_ratio),
            "split_by": split_by,
            "split_seed": int(split_seed),
            "max_samples": max_samples,
            "rank_min_diff": RANK_MIN_DIFF,
        },
        "gate_a": gate_a(records),
        "gate_b": gate_b(records),
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def print_report(report: Dict[str, Any]) -> None:
    meta = report["meta"]
    gate_a_report = report["gate_a"]
    gate_b_report = report["gate_b"]
    print(
        f"Dataset: {meta['dataset_dir']} samples={meta['samples']} "
        f"train={meta['train_samples']} val={meta['val_samples']}"
    )
    print()
    print("Gate A - cost-correction / future_progress_rate")
    print(json.dumps({
        "distribution": gate_a_report["distribution"],
        "row_signal": gate_a_report["row_signal"],
        "distance_copyability": gate_a_report["distance_copyability"],
        "future_executed_path_length": gate_a_report["future_executed_path_length"],
    }, indent=2, sort_keys=True))
    print(f"{'anchor':<28} {'rmse':>10} {'rmse/std':>10} {'rank@0.05':>10}")
    for name, metrics in gate_a_report["anchors"].items():
        print(
            f"{name:<28} {_fmt(metrics['rmse']):>10} "
            f"{_fmt(metrics['rmse_over_std']):>10} {_fmt(metrics['row_rank_acc']):>10}"
        )
    gate_a_suffix = "" if not gate_a_report["failures"] else ": " + ", ".join(gate_a_report["failures"])
    print(f"GATE_A: {gate_a_report['verdict']}{gate_a_suffix}")
    print("Gate A cost residual feasibility")
    print(json.dumps(gate_a_report["cost_residual_feasibility"], indent=2, sort_keys=True))
    print()
    print("Gate B - switch-regret / switch-advantage feasibility")
    print(json.dumps({
        "coverage": gate_b_report["coverage"],
        "label_stats": gate_b_report["label_stats"],
        "row_signal": gate_b_report["row_signal"],
        "lock_context": gate_b_report["lock_context"],
        "derived_advantage": gate_b_report["derived_advantage"],
        "label_implied_behavior": gate_b_report["label_implied_behavior"],
        "semantics_caveats": gate_b_report["semantics_caveats"],
    }, indent=2, sort_keys=True))
    gate_b_suffix = "" if not gate_b_report["failures"] else ": " + ", ".join(gate_b_report["failures"])
    print(f"GATE_B: {gate_b_report['verdict']}{gate_b_suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--split-by", choices=["episode", "scene"], default="scene")
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()
    report = analyze_dataset(
        Path(args.dataset_dir),
        val_ratio=float(args.val_ratio),
        split_by=str(args.split_by),
        split_seed=int(args.split_seed),
        max_samples=args.max_samples,
    )
    print_report(report)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
