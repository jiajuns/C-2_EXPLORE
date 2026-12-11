#!/usr/bin/env python3
"""Gate communication-consequence labels before residual-head training.

The learned contract is ``sigmoid(logit(R_rule) + delta)``.  ``R_rule`` must
come from decision-time server belief, while ``comm_risk`` and its latency,
loss, blackout and delivery-freshness facts must come from the branch
after-state.  This gate rejects missing outcome facts and rule/label aliases
before compute is spent on a head whose residual is identically zero.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from graph_scorer.training.teacher_trainer import split_teacher_files
from graph_scorer.consequence_target_contracts import (
    COMM_RISK_K_STEP_SCHEMA,
    validate_communication_k_step_labels,
)


EPS = 1.0e-4
RANK_MIN_DIFF = 0.02
RESIDUAL_NONZERO_EPS = 0.02
OUTCOME_KEYS = (
    "future_comm_latency_ms",
    "future_comm_packet_loss_rate_k",
    "future_comm_blackout_ratio",
    "future_comm_status_fresh",
)


@dataclass
class CommTable:
    target: torch.Tensor
    rule: torch.Tensor
    valid: torch.Tensor
    train: torch.Tensor
    val: torch.Tensor
    row_ids: List[Tuple[str, int]]
    scene_ids: List[str]
    outcomes: Dict[str, torch.Tensor]


def _matrix(value: Any, name: str, path: Path, shape: Optional[Tuple[int, int]] = None) -> torch.Tensor:
    if value is None:
        raise KeyError(f"{path}: missing {name}")
    tensor = torch.as_tensor(value, dtype=torch.float32).detach().cpu()
    if tensor.dim() != 2:
        raise ValueError(f"{path}: {name} must be [N, M], got {tuple(tensor.shape)}")
    if shape is not None and tuple(tensor.shape) != shape:
        raise ValueError(f"{path}: {name} shape {tuple(tensor.shape)} != {shape}")
    return tensor


def _scene(sample: Dict[str, Any], path: Path) -> str:
    meta = sample.get("meta") or {}
    return str(meta.get("scene") or meta.get("map_yaml") or path.stem)


def load_table(
    dataset_dir: Path,
    *,
    val_ratio: float,
    split_by: str,
    split_seed: int,
    max_samples: Optional[int] = None,
) -> Tuple[CommTable, Dict[str, Any]]:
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
    train_set, val_set = set(train_files), set(val_files)

    targets: List[torch.Tensor] = []
    rules: List[torch.Tensor] = []
    valid_values: List[torch.Tensor] = []
    train_values: List[torch.Tensor] = []
    val_values: List[torch.Tensor] = []
    row_ids: List[Tuple[str, int]] = []
    scene_ids: List[str] = []
    outcomes: Dict[str, List[torch.Tensor]] = {key: [] for key in OUTCOME_KEYS}
    missing_outcomes = {key: 0 for key in OUTCOME_KEYS}
    missing_comm_labels = 0
    missing_rule_inputs = 0
    strict_k_step_samples = 0

    for path in files:
        sample = torch.load(path, map_location="cpu", weights_only=False)
        valid_raw = sample.get("valid_mask")
        if valid_raw is None:
            valid_raw = sample.get("label_mask")
        if valid_raw is None:
            raise KeyError(f"{path}: missing valid_mask/label_mask")
        valid = torch.as_tensor(valid_raw, dtype=torch.bool).detach().cpu()
        if valid.dim() != 2:
            raise ValueError(f"{path}: valid_mask must be [N, M]")
        shape = tuple(valid.shape)
        rule_input = sample.get("frontier_distance_to_base_norm")
        if rule_input is None:
            missing_rule_inputs += 1
        else:
            _matrix(
                rule_input,
                "frontier_distance_to_base_norm",
                path,
                shape,
            )
        comm = sample.get("comm_labels")
        strict_outcome_keys = {}
        if not isinstance(comm, dict):
            missing_comm_labels += 1
            target = torch.full(shape, float("nan"), dtype=torch.float32)
            rule = torch.full(shape, float("nan"), dtype=torch.float32)
        else:
            if comm.get("schema") == COMM_RISK_K_STEP_SCHEMA:
                # A ``_k`` suffix alone is not evidence of a k-step target.
                # Reuse the strict validator so this gate cannot certify the
                # historical one-step endpoint fields under a new name.
                supervision = validate_communication_k_step_labels(
                    sample, source=str(path)
                )
                target = supervision.risk
                rule = supervision.rule_risk
                valid = valid & supervision.measured_mask
                strict_k_step_samples += 1
                strict_outcome_keys = {
                    "future_comm_latency_ms": "future_comm_latency_mean_ms_k",
                    "future_comm_packet_loss_rate_k": "future_comm_packet_loss_rate_mean_k",
                    "future_comm_blackout_ratio": "future_comm_blackout_ratio_k",
                    "future_comm_status_fresh": "future_comm_status_fresh_ratio_k",
                }
            else:
                target = _matrix(comm.get("comm_risk"), "comm_labels.comm_risk", path, shape)
                rule = _matrix(comm.get("comm_rule_risk"), "comm_labels.comm_rule_risk", path, shape)
                strict_outcome_keys = {}
        cells = int(valid.numel())
        targets.append(target.reshape(-1))
        rules.append(rule.reshape(-1))
        valid_values.append(valid.reshape(-1))
        train_values.append(torch.full((cells,), path in train_set, dtype=torch.bool))
        val_values.append(torch.full((cells,), path in val_set, dtype=torch.bool))
        scene = _scene(sample, path)
        scene_ids.extend([scene] * cells)
        for row in range(shape[0]):
            row_ids.extend([(path.name, row)] * shape[1])
        for key in OUTCOME_KEYS:
            source_key = strict_outcome_keys.get(key, key)
            value = None if not isinstance(comm, dict) else comm.get(source_key)
            if value is None:
                missing_outcomes[key] += 1
                outcomes[key].append(torch.full((cells,), float("nan"), dtype=torch.float32))
            else:
                outcomes[key].append(_matrix(value, f"comm_labels.{source_key}", path, shape).reshape(-1))

    table = CommTable(
        target=torch.cat(targets),
        rule=torch.cat(rules),
        valid=torch.cat(valid_values),
        train=torch.cat(train_values),
        val=torch.cat(val_values),
        row_ids=row_ids,
        scene_ids=scene_ids,
        outcomes={key: torch.cat(values) for key, values in outcomes.items()},
    )
    coverage = {
        "samples": len(files),
        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "missing_comm_label_samples": missing_comm_labels,
        "missing_rule_input_samples": missing_rule_inputs,
        "strict_k_step_samples": strict_k_step_samples,
        "contract_schema": (
            COMM_RISK_K_STEP_SCHEMA if strict_k_step_samples == len(files) else "mixed_or_legacy"
        ),
        "missing_outcome_samples": missing_outcomes,
    }
    return table, coverage


def _safe_logit(values: torch.Tensor) -> torch.Tensor:
    values = values.clamp(EPS, 1.0 - EPS)
    return torch.log(values) - torch.log1p(-values)


def _distribution(values: torch.Tensor) -> Dict[str, Any]:
    values = values[torch.isfinite(values)].to(dtype=torch.float32)
    if values.numel() == 0:
        return {"count": 0, "mean": None, "std": None, "q25": None, "median": None, "q75": None}
    q = torch.quantile(values, torch.tensor([0.25, 0.5, 0.75]))
    return {
        "count": int(values.numel()),
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()),
        "q25": float(q[0].item()),
        "median": float(q[1].item()),
        "q75": float(q[2].item()),
    }


def _row_rank_counts(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    row_ids: Sequence[Tuple[str, int]],
) -> Tuple[int, int]:
    groups: Dict[Tuple[str, int], List[int]] = {}
    for index, row_id in enumerate(row_ids):
        if bool(mask[index]):
            groups.setdefault(row_id, []).append(index)
    correct = total = 0
    for indices in groups.values():
        for left_pos in range(len(indices) - 1):
            left = indices[left_pos]
            for right in indices[left_pos + 1 :]:
                target_delta = float(target[left].item() - target[right].item())
                if abs(target_delta) <= RANK_MIN_DIFF:
                    continue
                pred_delta = float(prediction[left].item() - prediction[right].item())
                total += 1
                correct += int(pred_delta * target_delta > 0.0)
    return correct, total


def _metrics(prediction: torch.Tensor, table: CommTable, mask: torch.Tensor) -> Dict[str, Any]:
    mask = mask & torch.isfinite(prediction) & torch.isfinite(table.target)
    if not bool(mask.any()):
        return {
            "count": 0,
            "rmse": None,
            "label_std": None,
            "rmse_over_std": None,
            "row_rank_acc": None,
            "row_rank_pairs": 0,
        }
    diff = prediction[mask] - table.target[mask]
    rmse = float(torch.sqrt((diff.square()).mean()).item())
    std = float(table.target[mask].std(unbiased=False).item())
    correct, total = _row_rank_counts(prediction, table.target, mask, table.row_ids)
    return {
        "count": int(mask.sum().item()),
        "rmse": rmse,
        "label_std": std,
        "rmse_over_std": rmse / std if std > 1.0e-12 else None,
        "row_rank_acc": correct / total if total else None,
        "row_rank_pairs": total,
    }


def _metric_quantiles(values: Sequence[float]) -> Dict[str, Any]:
    tensor = torch.tensor(list(values), dtype=torch.float32)
    if tensor.numel() == 0:
        return {"count": 0, "q25": None, "median": None, "q75": None}
    q = torch.quantile(tensor, torch.tensor([0.25, 0.5, 0.75]))
    return {
        "count": int(tensor.numel()),
        "q25": float(q[0].item()),
        "median": float(q[1].item()),
        "q75": float(q[2].item()),
    }


def _per_scene_metrics(
    prediction: torch.Tensor,
    table: CommTable,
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
        report = _metrics(prediction, table, scene_mask)
        reports[scene] = report
        if report.get("label_std") is not None and float(report["label_std"]) > 1.0e-8:
            rmse_ratios.append(float(report["rmse_over_std"]))
        if report.get("row_rank_acc") is not None:
            ranks.append(float(report["row_rank_acc"]))
    return {
        "scene_count": len(reports),
        "scenes": reports,
        "quantiles": {
            "rmse_over_std": _metric_quantiles(rmse_ratios),
            "row_rank_acc": _metric_quantiles(ranks),
        },
    }


def _fit_calibrators(table: CommTable, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    train = mask & table.train
    rule_logit = _safe_logit(table.rule)
    target_logit = _safe_logit(table.target)
    residual = target_logit - rule_logit
    constant = float(residual[train].mean().item()) if bool(train.any()) else 0.0
    constant_prediction = torch.sigmoid(rule_logit + constant)

    if int(train.sum().item()) >= 2:
        design = torch.stack((rule_logit[train], torch.ones_like(rule_logit[train])), dim=1).to(torch.float64)
        response = target_logit[train].to(torch.float64)
        solution = torch.linalg.lstsq(design, response).solution.to(dtype=torch.float32)
        affine_prediction = torch.sigmoid(solution[0] * rule_logit + solution[1])
    else:
        solution = torch.tensor([1.0, 0.0], dtype=torch.float32)
        affine_prediction = table.rule.clone()
    return {
        "constant_residual": constant_prediction,
        "affine_logit": affine_prediction,
        "constant": torch.tensor(constant),
        "affine_parameters": solution,
    }


def analyze_dataset(
    dataset_dir: Path,
    *,
    val_ratio: float = 0.2,
    split_by: str = "scene",
    split_seed: int = 1,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    table, coverage = load_table(
        dataset_dir,
        val_ratio=val_ratio,
        split_by=split_by,
        split_seed=split_seed,
        max_samples=max_samples,
    )
    finite = table.valid & torch.isfinite(table.target) & torch.isfinite(table.rule)
    residual = _safe_logit(table.target) - _safe_logit(table.rule)
    residual_values = residual[finite]
    residual_stats = _distribution(residual_values)
    residual_stats.update(
        {
            "nonzero_fraction": (
                float((residual_values.abs() > RESIDUAL_NONZERO_EPS).float().mean().item())
                if residual_values.numel()
                else None
            ),
            "rule_alias_fraction": (
                float((residual_values.abs() <= EPS).float().mean().item())
                if residual_values.numel()
                else None
            ),
        }
    )

    row_total = row_nonconstant = 0
    grouped: Dict[Tuple[str, int], List[int]] = {}
    for index, row_id in enumerate(table.row_ids):
        if bool(finite[index]):
            grouped.setdefault(row_id, []).append(index)
    for indices in grouped.values():
        if len(indices) < 2:
            continue
        row_total += 1
        values = residual[torch.tensor(indices, dtype=torch.long)]
        row_nonconstant += int(float((values.max() - values.min()).item()) > RESIDUAL_NONZERO_EPS)

    calibrators = _fit_calibrators(table, finite)
    val_mask = finite & table.val
    baselines = {
        "rule_only": _metrics(table.rule, table, val_mask),
        "constant_logit_residual": _metrics(calibrators["constant_residual"], table, val_mask),
        "affine_logit_calibration": _metrics(calibrators["affine_logit"], table, val_mask),
    }
    for name, prediction in (
        ("rule_only", table.rule),
        ("constant_logit_residual", calibrators["constant_residual"]),
        ("affine_logit_calibration", calibrators["affine_logit"]),
    ):
        baselines[name]["per_scene"] = _per_scene_metrics(
            prediction,
            table,
            val_mask,
        )
    outcome_stats = {key: _distribution(values[table.valid]) for key, values in table.outcomes.items()}
    failures: List[str] = []
    if int(finite.sum().item()) < 100:
        failures.append("labeled_cells<100")
    if any(int(value) > 0 for value in coverage["missing_outcome_samples"].values()):
        failures.append("missing_after_outcome_fields")
    if int(coverage["missing_rule_input_samples"]) > 0:
        failures.append("missing_decision_rule_input_fields")
    if float(residual_stats.get("std") or 0.0) <= 0.05:
        failures.append("logit_residual_std<=0.05")
    if float(residual_stats.get("nonzero_fraction") or 0.0) < 0.10:
        failures.append("nonzero_residual_fraction<0.10")
    nonconstant_fraction = row_nonconstant / max(row_total, 1)
    if nonconstant_fraction < 0.10:
        failures.append("nonconstant_residual_row_fraction<0.10")
    if float(_distribution(table.target[finite]).get("std") or 0.0) <= 0.02:
        failures.append("comm_risk_std<=0.02")

    return {
        "meta": {
            "dataset_dir": str(dataset_dir),
            "val_ratio": float(val_ratio),
            "split_by": str(split_by),
            "split_seed": int(split_seed),
            "max_samples": max_samples,
            "residual_contract": "sigmoid(logit(comm_rule_risk) + delta)",
            "rank_min_diff": RANK_MIN_DIFF,
        },
        "gate_c": {
            "coverage": coverage,
            "target_distribution": _distribution(table.target[finite]),
            "rule_distribution": _distribution(table.rule[finite]),
            "residual_distribution": residual_stats,
            "row_signal": {
                "eligible_rows": row_total,
                "nonconstant_residual_rows": row_nonconstant,
                "nonconstant_residual_row_fraction": nonconstant_fraction,
            },
            "outcome_facts": outcome_stats,
            "baselines_held_out": baselines,
            "calibration_fit": {
                "constant_logit_residual": float(calibrators["constant"].item()),
                "affine_logit_scale": float(calibrators["affine_parameters"][0].item()),
                "affine_logit_bias": float(calibrators["affine_parameters"][1].item()),
            },
            "verdict": "PASS" if not failures else "FAIL",
            "failures": failures,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--split-by", choices=("episode", "scene"), default="scene")
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()
    report = analyze_dataset(
        Path(args.dataset_dir),
        val_ratio=args.val_ratio,
        split_by=args.split_by,
        split_seed=args.split_seed,
        max_samples=args.max_samples,
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
