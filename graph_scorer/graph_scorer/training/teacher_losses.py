"""Teacher-supervised losses for one-step collaborative scorer training."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


CLEARED_CLASS = 1


def _as_bool_mask(mask: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return mask.to(device=ref.device, dtype=torch.bool)


def _masked_mean_squared_error(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    values = (pred - tgt)[mask]
    if values.numel() == 0:
        return pred.sum() * 0.0
    return (values ** 2).mean()


def _masked_weighted_mean_squared_error(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    valid = mask
    diff_sq = (pred - tgt) ** 2
    diff_sq = diff_sq[valid]
    weight_vals = weights[valid]
    if diff_sq.numel() == 0:
        return pred.sum() * 0.0
    weight_sum = weight_vals.sum().clamp_min(1e-6)
    return (diff_sq * weight_vals).sum() / weight_sum


def _masked_weighted_smooth_l1(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    pred_vals = pred[mask]
    tgt_vals = tgt[mask]
    weight_vals = weights[mask]
    if pred_vals.numel() == 0:
        return pred.sum() * 0.0
    loss = F.smooth_l1_loss(pred_vals, tgt_vals, reduction="none")
    return (loss * weight_vals).sum() / weight_vals.sum().clamp_min(1e-6)


def _masked_binary_cross_entropy(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_values = pred[mask].clamp(1e-6, 1.0 - 1e-6)
    tgt_values = tgt[mask]
    if pred_values.numel() == 0:
        return pred.sum() * 0.0
    return F.binary_cross_entropy(pred_values, tgt_values)


def _masked_bce_with_logits(logits: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor, pos_weight: float | None = None) -> torch.Tensor:
    logits_values = logits[mask]
    tgt_values = tgt[mask]
    if logits_values.numel() == 0:
        return logits.sum() * 0.0
    if pos_weight is not None:
        weight_tensor = torch.tensor(float(max(pos_weight, 1e-6)), device=logits_values.device, dtype=logits_values.dtype)
        return F.binary_cross_entropy_with_logits(logits_values, tgt_values, pos_weight=weight_tensor)
    return F.binary_cross_entropy_with_logits(logits_values, tgt_values)


def _masked_multiclass_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    logits_values = logits[mask]
    labels_values = labels[mask]
    if logits_values.numel() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits_values, labels_values, weight=class_weights)


def _masked_temperature_kl(student_logits: torch.Tensor, teacher_scores: torch.Tensor, mask: torch.Tensor, temperature: float) -> torch.Tensor:
    t = float(max(temperature, 1e-6))
    masked_student = student_logits.masked_fill(~mask, -1e9)
    masked_teacher = teacher_scores.masked_fill(~mask, -1e9)
    student_log_prob = F.log_softmax(masked_student / t, dim=-1)
    teacher_prob = F.softmax(masked_teacher / t, dim=-1)

    valid_rows = mask.any(dim=-1)
    if not valid_rows.any():
        return student_logits.sum() * 0.0

    return F.kl_div(student_log_prob[valid_rows], teacher_prob[valid_rows], reduction="batchmean") * (t ** 2)


def _row_ce_with_mask(student_logits: torch.Tensor, teacher_assignment: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_logits = student_logits.masked_fill(~mask, -1e9)
    assignments = teacher_assignment.to(device=student_logits.device, dtype=torch.long)
    valid_rows = (assignments >= 0) & (assignments < student_logits.size(1))
    row_idx = torch.arange(student_logits.size(0), device=student_logits.device)
    valid_rows = valid_rows & mask[row_idx, assignments.clamp(min=0, max=max(student_logits.size(1) - 1, 0))]
    if student_logits.size(1) == 0 or not valid_rows.any():
        return student_logits.sum() * 0.0
    return F.cross_entropy(masked_logits[valid_rows], assignments[valid_rows])


class TeacherSupervisedLoss(nn.Module):
    """Combined teacher imitation and one-step auxiliary supervision loss."""

    DEFAULT_WEIGHTS = {
        "lambda_score_kl": 1.0,
        "lambda_score_ce": 0.7,
        "teacher_temperature": 2.0,
        "lambda_gain": 0.5,
        "lambda_path": 0.25,
        "lambda_progress": 0.4,
        "lambda_remain": 0.3,
        "lambda_outcome": 0.4,
        "lambda_comm_quality": 0.2,
        "lambda_battery_drain": 0.2,
        "lambda_compute_cost": 0.1,
        "gain_positive_weight": 2.5,
        "gain_focal_gamma": 0.5,
        "gain_eps": 1.0e-4,
        "compute_eps": 1.0e-5,
        "beta_gain_positive": 1.0,
        "beta_gain_final": 0.1,
        "beta_remain_final": 0.1,
        "beta_remain_raw": 1.0,
        "beta_remain_log": 0.3,
        "remain_long_weight_alpha": 1.0,
        "remain_long_weight_scale": 10.0,
        "outcome_persistent_weight": 1.0,
        "outcome_cleared_weight": 1.0,
        "beta_compute_positive": 1.0,
        "beta_compute_final": 0.1,
        "lambda_comm_residual_reg": 0.01,
    }

    def __init__(self, weights: Dict[str, float] | None = None, target_scales: Dict[str, float] | None = None):
        super().__init__()
        self.weights = dict(self.DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)
        self.target_scales = dict(target_scales or {})

    def _scale(self, key: str) -> float:
        return float(max(float(self.target_scales.get(key, 1.0)), 1e-6))

    def _normalize(self, key: str, value: torch.Tensor) -> torch.Tensor:
        return value / self._scale(key)

    def _scaled_mse(self, key: str, pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pred_scaled = self._normalize(key, pred)
        tgt_scaled = self._normalize(key, tgt)
        return _masked_mean_squared_error(pred_scaled, tgt_scaled, mask) * (self._scale(key) ** 2)

    def _smooth_l1(self, pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pred_vals = pred[mask]
        tgt_vals = tgt[mask]
        if pred_vals.numel() == 0:
            return pred.sum() * 0.0
        return F.smooth_l1_loss(pred_vals, tgt_vals)

    def _scaled_smooth_l1(self, key: str, pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor, log1p: bool = False) -> torch.Tensor:
        scale = self._scale(key)
        pred_norm = pred / scale
        tgt_norm = tgt / scale
        if log1p:
            pred_norm = torch.log1p(pred_norm.clamp_min(0.0))
            tgt_norm = torch.log1p(tgt_norm.clamp_min(0.0))
        return self._smooth_l1(pred_norm, tgt_norm, mask) * (scale ** 2 if not log1p else 1.0)

    def _scaled_weighted_smooth_l1(
        self,
        key: str,
        pred: torch.Tensor,
        tgt: torch.Tensor,
        mask: torch.Tensor,
        weights: torch.Tensor,
        log1p: bool = False,
    ) -> torch.Tensor:
        scale = self._scale(key)
        pred_norm = pred / scale
        tgt_norm = tgt / scale
        if log1p:
            pred_norm = torch.log1p(pred_norm.clamp_min(0.0))
            tgt_norm = torch.log1p(tgt_norm.clamp_min(0.0))
        loss = _masked_weighted_smooth_l1(pred_norm, tgt_norm, mask, weights)
        return loss * (scale ** 2 if not log1p else 1.0)

    def _scaled_gain_loss(self, pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scale = self._scale("future_coverage_gain")
        pred_scaled = pred / scale
        tgt_scaled = tgt / scale
        positive_weight = float(max(self.weights.get("gain_positive_weight", 1.0), 1.0))
        focal_gamma = float(max(self.weights.get("gain_focal_gamma", 0.0), 0.0))

        positive_mask = (tgt > 1e-8).to(dtype=pred.dtype)
        weights = torch.ones_like(pred_scaled)
        if positive_weight > 1.0:
            weights = weights + positive_mask * (positive_weight - 1.0)
        if focal_gamma > 0.0:
            magnitude = (tgt_scaled.abs() + pred_scaled.detach().abs()).clamp_min(1e-6)
            weights = weights * magnitude.pow(focal_gamma)
        return _masked_weighted_mean_squared_error(pred_scaled, tgt_scaled, mask, weights)

    def _gain_loss(self, predictions: Dict[str, torch.Tensor], future_gain: torch.Tensor, valid_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        zero = future_gain.sum() * 0.0
        gain_eps = float(self.weights.get("gain_eps", 1.0e-4))
        target_has_gain = (future_gain > gain_eps).to(dtype=future_gain.dtype)
        if "future_coverage_has_gain_logits" not in predictions or "future_coverage_gain_positive" not in predictions:
            return {"gain": self._scaled_gain_loss(predictions["future_coverage_gain"], future_gain, valid_mask), "gain_has": zero, "gain_positive": zero, "gain_final": zero}

        loss_gain_has = _masked_bce_with_logits(
            predictions["future_coverage_has_gain_logits"],
            target_has_gain,
            valid_mask,
            pos_weight=float(max(self.weights.get("gain_positive_weight", 1.0), 1.0)),
        )
        positive_mask = valid_mask & target_has_gain.to(dtype=torch.bool)
        loss_gain_positive = self._scaled_smooth_l1(
            "future_coverage_gain",
            predictions["future_coverage_gain_positive"],
            future_gain,
            positive_mask,
            log1p=True,
        )
        loss_gain_final = self._scaled_smooth_l1(
            "future_coverage_gain",
            predictions["future_coverage_gain"],
            future_gain,
            valid_mask,
            log1p=False,
        )
        loss_gain = (
            loss_gain_has
            + float(self.weights.get("beta_gain_positive", 1.0)) * loss_gain_positive
            + float(self.weights.get("beta_gain_final", 0.1)) * loss_gain_final
        )
        return {
            "gain": loss_gain,
            "gain_has": loss_gain_has,
            "gain_positive": loss_gain_positive,
            "gain_final": loss_gain_final,
        }

    def _remain_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        remaining_distance: torch.Tensor,
        target_outcome: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        zero = remaining_distance.sum() * 0.0
        if "remaining_distance_if_not_cleared" not in predictions:
            return {
                "remain": self._scaled_mse("remaining_distance", predictions["remaining_distance"], remaining_distance, valid_mask),
                "remain_positive": zero,
                "remain_positive_raw": zero,
                "remain_positive_log": zero,
                "remain_final": zero,
            }
        target_has_remaining = valid_mask & (target_outcome != CLEARED_CLASS)
        weight_alpha = float(max(self.weights.get("remain_long_weight_alpha", 0.0), 0.0))
        weight_scale = float(max(self.weights.get("remain_long_weight_scale", 10.0), 1e-6))
        remain_weights = 1.0 + weight_alpha * (remaining_distance / weight_scale).clamp(min=0.0, max=2.0)
        loss_remain_positive_raw = self._scaled_weighted_smooth_l1(
            "remaining_distance",
            predictions["remaining_distance_if_not_cleared"],
            remaining_distance,
            target_has_remaining,
            remain_weights,
            log1p=False,
        )
        loss_remain_positive_log = self._scaled_weighted_smooth_l1(
            "remaining_distance",
            predictions["remaining_distance_if_not_cleared"],
            remaining_distance,
            target_has_remaining,
            remain_weights,
            log1p=True,
        )
        loss_remain_final = self._scaled_smooth_l1(
            "remaining_distance",
            predictions["remaining_distance"],
            remaining_distance,
            valid_mask,
            log1p=False,
        )
        loss_remain_positive = (
            float(self.weights.get("beta_remain_raw", 1.0)) * loss_remain_positive_raw
            + float(self.weights.get("beta_remain_log", 0.3)) * loss_remain_positive_log
        )
        loss_remain = loss_remain_positive + float(self.weights.get("beta_remain_final", 0.1)) * loss_remain_final
        return {
            "remain": loss_remain,
            "remain_positive": loss_remain_positive,
            "remain_positive_raw": loss_remain_positive_raw,
            "remain_positive_log": loss_remain_positive_log,
            "remain_final": loss_remain_final,
        }

    def _comm_loss(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor], valid_mask: torch.Tensor, zero: torch.Tensor) -> Dict[str, torch.Tensor]:
        if "comm_predictions" not in predictions or "comm_labels" not in targets:
            return {"comm_quality": zero, "comm_value": zero, "comm_residual_reg": zero}
        pred_comm = predictions["comm_predictions"]
        comm_labels = targets["comm_labels"]
        if pred_comm.dim() != 2:
            raise ValueError(f"comm_predictions must have shape [N, M], got {tuple(pred_comm.shape)}")
        tgt_quality = comm_labels["comm_quality"].to(device=pred_comm.device, dtype=pred_comm.dtype)
        loss_comm_value = self._scaled_smooth_l1("comm_quality", pred_comm, tgt_quality, valid_mask)
        residual = predictions.get("comm_quality_residual")
        if residual is None:
            loss_comm_residual_reg = zero
        else:
            residual_vals = residual[valid_mask]
            loss_comm_residual_reg = residual_vals.pow(2).mean() if residual_vals.numel() else zero
        loss_comm = loss_comm_value + float(self.weights.get("lambda_comm_residual_reg", 0.01)) * loss_comm_residual_reg
        return {
            "comm_quality": loss_comm,
            "comm_value": loss_comm_value,
            "comm_residual_reg": loss_comm_residual_reg,
        }

    def _battery_compute_loss(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor], valid_mask: torch.Tensor, zero: torch.Tensor) -> Dict[str, torch.Tensor]:
        if "resource_cost_predictions" not in predictions or "resource_labels" not in targets:
            return {
                "battery_drain": zero,
                "battery_value": zero,
                "compute_cost": zero,
                "compute_nonzero": zero,
                "compute_positive": zero,
                "compute_final": zero,
            }
        pred_res = predictions["resource_cost_predictions"]
        res_labels = targets["resource_labels"]
        if pred_res.dim() != 3 or pred_res.size(2) != 2:
            return {
                "battery_drain": zero,
                "battery_value": zero,
                "compute_cost": zero,
                "compute_nonzero": zero,
                "compute_positive": zero,
                "compute_final": zero,
            }

        tgt_battery = res_labels["battery_drain"].to(device=pred_res.device, dtype=pred_res.dtype)
        tgt_compute = res_labels["compute_cost"].to(device=pred_res.device, dtype=pred_res.dtype)
        loss_battery_value = self._scaled_smooth_l1("battery_drain", pred_res[:, :, 0], tgt_battery, valid_mask, log1p=True)

        if "compute_cost_nonzero_logits" not in predictions or "compute_cost_positive" not in predictions:
            loss_compute = self._scaled_mse("compute_cost", pred_res[:, :, 1], tgt_compute, valid_mask)
            return {
                "battery_drain": loss_battery_value,
                "battery_value": loss_battery_value,
                "compute_cost": loss_compute,
                "compute_nonzero": zero,
                "compute_positive": zero,
                "compute_final": zero,
            }

        compute_eps = float(self.weights.get("compute_eps", 1.0e-5))
        target_compute_nonzero = (tgt_compute > compute_eps).to(dtype=tgt_compute.dtype)
        loss_compute_nonzero = _masked_bce_with_logits(predictions["compute_cost_nonzero_logits"], target_compute_nonzero, valid_mask)
        positive_mask = valid_mask & target_compute_nonzero.to(dtype=torch.bool)
        loss_compute_positive = self._scaled_smooth_l1(
            "compute_cost",
            predictions["compute_cost_positive"],
            tgt_compute,
            positive_mask,
            log1p=True,
        )
        loss_compute_final = self._scaled_smooth_l1("compute_cost", pred_res[:, :, 1], tgt_compute, valid_mask, log1p=False)
        loss_compute = (
            loss_compute_nonzero
            + float(self.weights.get("beta_compute_positive", 1.0)) * loss_compute_positive
            + float(self.weights.get("beta_compute_final", 0.1)) * loss_compute_final
        )
        return {
            "battery_drain": loss_battery_value,
            "battery_value": loss_battery_value,
            "compute_cost": loss_compute,
            "compute_nonzero": loss_compute_nonzero,
            "compute_positive": loss_compute_positive,
            "compute_final": loss_compute_final,
        }

    def forward(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        scores = predictions["scores"]
        mask_source = targets.get("label_mask", targets["valid_mask"])
        valid_mask = _as_bool_mask(mask_source, scores)

        teacher_scores = targets["teacher_scores"].to(device=scores.device, dtype=scores.dtype)
        teacher_assignment = targets["teacher_assignment"].to(device=scores.device, dtype=torch.long)

        l_score_kl = _masked_temperature_kl(
            scores,
            teacher_scores,
            valid_mask,
            self.weights["teacher_temperature"],
        )
        l_score_ce = _row_ce_with_mask(scores, teacher_assignment, valid_mask)

        future_gain = targets["future_coverage_gain"].to(device=scores.device, dtype=scores.dtype)
        future_path = targets["future_executed_path_length"].to(device=scores.device, dtype=scores.dtype)
        future_progress = targets["future_progress_rate"].to(device=scores.device, dtype=scores.dtype)
        remaining_distance = targets["remaining_distance"].to(device=scores.device, dtype=scores.dtype)
        target_outcome = targets["target_region_outcome"].to(device=scores.device, dtype=torch.long)

        gain_losses = self._gain_loss(predictions, future_gain, valid_mask)
        l_path = self._scaled_mse("future_executed_path_length", predictions["future_executed_path_length"], future_path, valid_mask)
        l_progress = self._scaled_mse("future_progress_rate", predictions["future_progress_rate"], future_progress, valid_mask)
        remain_losses = self._remain_loss(predictions, remaining_distance, target_outcome, valid_mask)
        outcome_weights = torch.tensor(
            [
                float(max(self.weights.get("outcome_persistent_weight", 1.0), 1e-6)),
                float(max(self.weights.get("outcome_cleared_weight", 1.0), 1e-6)),
            ],
            device=scores.device,
            dtype=scores.dtype,
        )
        l_outcome = _masked_multiclass_cross_entropy(
            predictions["target_region_outcome_logits"],
            target_outcome,
            valid_mask,
            class_weights=outcome_weights,
        )

        zero = scores.sum() * 0.0
        comm_losses = self._comm_loss(predictions, targets, valid_mask, zero)
        resource_losses = self._battery_compute_loss(predictions, targets, valid_mask, zero)

        total = (
            self.weights["lambda_score_kl"] * l_score_kl
            + self.weights["lambda_score_ce"] * l_score_ce
            + self.weights["lambda_gain"] * gain_losses["gain"]
            + self.weights["lambda_path"] * l_path
            + self.weights["lambda_progress"] * l_progress
            + self.weights["lambda_remain"] * remain_losses["remain"]
            + self.weights["lambda_outcome"] * l_outcome
            + self.weights["lambda_comm_quality"] * comm_losses["comm_quality"]
            + self.weights["lambda_battery_drain"] * resource_losses["battery_drain"]
            + self.weights["lambda_compute_cost"] * resource_losses["compute_cost"]
        )

        losses = {
            "total": total,
            "score_kl": l_score_kl,
            "score_ce": l_score_ce,
            "gain": gain_losses["gain"],
            "gain_has": gain_losses["gain_has"],
            "gain_positive": gain_losses["gain_positive"],
            "gain_final": gain_losses["gain_final"],
            "path": l_path,
            "progress": l_progress,
            "remain": remain_losses["remain"],
            "remain_positive": remain_losses["remain_positive"],
            "remain_positive_raw": remain_losses["remain_positive_raw"],
            "remain_positive_log": remain_losses["remain_positive_log"],
            "remain_final": remain_losses["remain_final"],
            "outcome": l_outcome,
            "comm_quality": comm_losses["comm_quality"],
            "comm_value": comm_losses["comm_value"],
            "comm_residual_reg": comm_losses["comm_residual_reg"],
            "battery_drain": resource_losses["battery_drain"],
            "battery_value": resource_losses["battery_value"],
            "compute_cost": resource_losses["compute_cost"],
            "compute_nonzero": resource_losses["compute_nonzero"],
            "compute_positive": resource_losses["compute_positive"],
            "compute_final": resource_losses["compute_final"],
        }
        weight_keys = {
            "score_kl": "lambda_score_kl",
            "score_ce": "lambda_score_ce",
            "gain": "lambda_gain",
            "path": "lambda_path",
            "progress": "lambda_progress",
            "remain": "lambda_remain",
            "outcome": "lambda_outcome",
            "comm_quality": "lambda_comm_quality",
            "battery_drain": "lambda_battery_drain",
            "compute_cost": "lambda_compute_cost",
        }
        for loss_key, weight_key in weight_keys.items():
            losses[f"weighted_{loss_key}"] = self.weights[weight_key] * losses[loss_key]
        return losses
