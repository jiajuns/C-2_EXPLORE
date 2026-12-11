"""Matrix multi-task losses for the collaborative scorer."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mask_values(values: torch.Tensor, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if valid_mask is None:
        return values.reshape(-1)
    mask = valid_mask.to(device=values.device, dtype=torch.bool)
    return values[mask]


class ScoreLoss(nn.Module):
    """Cross-entropy loss over frontiers for each robot row."""

    def forward(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        logits = predictions["scores"]
        assignment = targets.get("assignment")
        if assignment is None:
            assignment = targets.get("selected_frontier")
        if assignment is None:
            return logits.sum() * 0.0

        if assignment.dim() == 0:
            assignment = assignment.unsqueeze(0)
        assignment = assignment.to(device=logits.device, dtype=torch.long)

        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        if assignment.size(0) != logits.size(0):
            fitted = torch.full((logits.size(0),), -1, dtype=torch.long, device=logits.device)
            n = min(fitted.size(0), assignment.size(0))
            fitted[:n] = assignment[:n]
            assignment = fitted

        valid_rows = (assignment >= 0) & (assignment < logits.size(1))
        valid_mask = targets.get("valid_mask")
        if valid_mask is not None:
            mask = valid_mask.to(device=logits.device, dtype=torch.bool)
            row_idx = torch.arange(logits.size(0), device=logits.device)
            valid_rows = valid_rows & mask[row_idx, assignment.clamp(min=0, max=max(logits.size(1) - 1, 0))]
            logits = logits.masked_fill(~mask, -1e9)

        if logits.size(1) == 0 or not valid_rows.any():
            return logits.sum() * 0.0
        return F.cross_entropy(logits[valid_rows], assignment[valid_rows])


class CoverageGainLoss(nn.Module):
    """MSE loss for coverage gain matrix prediction."""

    def forward(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        pred = predictions.get("future_coverage_gain", predictions.get("coverage_gain"))
        if pred is None:
            return torch.tensor(0.0)
        tgt = targets.get("actual_gain")
        if tgt is None:
            return pred.sum() * 0.0
        tgt = tgt.to(device=pred.device, dtype=pred.dtype)
        values = _mask_values(pred - tgt, targets.get("valid_mask"))
        if values.numel() == 0:
            return pred.sum() * 0.0
        return (values ** 2).mean()


class TravelCostLoss(nn.Module):
    """MSE loss for travel cost / path length matrix prediction."""

    def forward(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        pred = predictions.get("future_executed_path_length", predictions.get("travel_cost"))
        if pred is None:
            return torch.tensor(0.0)
        tgt = targets.get("actual_cost")
        if tgt is None:
            return pred.sum() * 0.0
        tgt = tgt.to(device=pred.device, dtype=pred.dtype)
        values = _mask_values(pred - tgt, targets.get("valid_mask"))
        if values.numel() == 0:
            return pred.sum() * 0.0
        return (values ** 2).mean()


class CommRiskLoss(nn.Module):
    """BCE loss for communication risk matrix prediction.

    Handles both legacy ``comm_risk`` [N, M] and new ``comm_predictions`` [N, M, 2]
    (channel 0 = quality, channel 1 = risk).
    """

    def forward(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        pred = predictions.get("comm_risk")
        if pred is None:
            comm_pred = predictions.get("comm_predictions")
            if comm_pred is not None and comm_pred.dim() == 3:
                pred = comm_pred[..., 1]  # risk channel
            elif comm_pred is not None:
                pred = comm_pred
        if pred is None:
            return torch.tensor(0.0)

        label = targets.get("actual_comm_disconnect")
        if label is None:
            return pred.sum() * 0.0
        label = label.to(device=pred.device, dtype=pred.dtype)
        pred_values = _mask_values(pred, targets.get("valid_mask"))
        label_values = _mask_values(label.expand_as(pred), targets.get("valid_mask"))
        if pred_values.numel() == 0:
            return pred.sum() * 0.0
        return F.binary_cross_entropy(pred_values.clamp(1e-6, 1.0 - 1e-6), label_values)


class SwitchRiskLoss(nn.Module):
    """BCE loss for target switching risk matrix prediction."""

    def forward(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        pred = predictions.get("switch_risk")
        if pred is None:
            return torch.tensor(0.0)
        label = targets.get("actual_switch")
        if label is None:
            return pred.sum() * 0.0
        label = label.to(device=pred.device, dtype=pred.dtype)
        pred_values = _mask_values(pred, targets.get("valid_mask"))
        label_values = _mask_values(label.expand_as(pred), targets.get("valid_mask"))
        if pred_values.numel() == 0:
            return pred.sum() * 0.0
        return F.binary_cross_entropy(pred_values.clamp(1e-6, 1.0 - 1e-6), label_values)


class MultiTaskScorerLoss(nn.Module):
    """Weighted sum of score, gain, cost, communication, and switch losses."""

    DEFAULT_WEIGHTS = {
        "score": 1.0,
        "coverage_gain": 0.5,
        "travel_cost": 0.3,
        "comm_risk": 0.2,
        "switch_risk": 0.1,
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        super().__init__()
        w = dict(self.DEFAULT_WEIGHTS)
        if weights is not None:
            w.update(weights)
        self.weights = w

        self.score_loss = ScoreLoss()
        self.coverage_gain_loss = CoverageGainLoss()
        self.travel_cost_loss = TravelCostLoss()
        self.comm_risk_loss = CommRiskLoss()
        self.switch_risk_loss = SwitchRiskLoss()

    def forward(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        l_score = self.score_loss(predictions, targets)
        l_gain = self.coverage_gain_loss(predictions, targets)
        l_cost = self.travel_cost_loss(predictions, targets)
        l_comm = self.comm_risk_loss(predictions, targets)
        l_switch = self.switch_risk_loss(predictions, targets)

        total = (
            self.weights["score"] * l_score
            + self.weights["coverage_gain"] * l_gain
            + self.weights["travel_cost"] * l_cost
            + self.weights["comm_risk"] * l_comm
            + self.weights["switch_risk"] * l_switch
        )

        return {
            "total": total,
            "score": l_score,
            "coverage_gain": l_gain,
            "travel_cost": l_cost,
            "comm_risk": l_comm,
            "switch_risk": l_switch,
        }
