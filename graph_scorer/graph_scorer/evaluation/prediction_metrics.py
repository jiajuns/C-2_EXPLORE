"""Evaluation helpers for prediction-head diagnostics."""

from __future__ import annotations

from typing import Dict

import torch


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float:
    vals = values[mask]
    if vals.numel() == 0:
        return 0.0
    return float(vals.mean().item())


def masked_threshold_rate(values: torch.Tensor, mask: torch.Tensor, eps: float) -> float:
    vals = values[mask]
    if vals.numel() == 0:
        return 0.0
    return float((vals > float(eps)).float().mean().item())


def regression_metrics(pred: torch.Tensor, tgt: torch.Tensor) -> Dict[str, float]:
    diff = pred - tgt
    return {
        "mae": float(diff.abs().mean().item()),
        "rmse": float(torch.sqrt((diff ** 2).mean()).item()),
    }


def zero_baseline_metrics(tgt: torch.Tensor) -> Dict[str, float]:
    zero_pred = torch.zeros_like(tgt)
    diff = zero_pred - tgt
    return {
        "zero_baseline_mae": float(diff.abs().mean().item()),
        "zero_baseline_rmse": float(torch.sqrt((diff ** 2).mean()).item()),
    }


def binary_classification_metrics(prob: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    pred = prob >= float(threshold)
    target_bool = target.to(dtype=torch.bool)
    tp = float((pred & target_bool).sum().item())
    fp = float((pred & ~target_bool).sum().item())
    fn = float((~pred & target_bool).sum().item())
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 0.0 if (precision + recall) <= 0.0 else (2.0 * precision * recall / (precision + recall))
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pred_positive_rate": float(pred.float().mean().item()) if pred.numel() else 0.0,
        "target_positive_rate": float(target_bool.float().mean().item()) if target_bool.numel() else 0.0,
    }
