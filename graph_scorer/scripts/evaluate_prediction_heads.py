#!/usr/bin/env python3
"""Evaluate prediction heads with a focus on opportunity quality.

Output schema note: the backward-compatible ``future_coverage_gain`` report
key now evaluates the configured opportunity target under its measurement
mask.  It no longer compares the opportunity head with the stale
``sample["future_coverage_gain"]`` label when another target is configured.
Cell dumps always contain both trainer splits so train-only calibration can be
fit even when ``--split-eval val`` limits the JSON metrics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, IO, List, Mapping, Optional, Sequence, Tuple

import torch

from graph_scorer.evaluation.prediction_metrics import binary_classification_metrics, regression_metrics, zero_baseline_metrics
from graph_scorer.model.scorer import CollaborativeScorer
from graph_scorer.switch_advantage import (
    derive_switch_advantage_target,
    switch_advantage_scale,
)
from graph_scorer.physical_switch import (
    PHYSICAL_SWITCH_ADVERSE_THRESHOLDS,
    PHYSICAL_SWITCH_COMPONENTS,
    derive_physical_switch_outcomes,
    derive_physical_switch_risk,
    physical_switch_contract,
)
from graph_scorer.switch_public_identity import (
    EXPLICIT_KEEP_MATCH_CONTRACT,
    EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT,
    build_public_keep_identity,
    explicit_public_keep_enabled,
    validate_public_keep_identity,
)
from graph_scorer.training.teacher_trainer import split_teacher_files
from graph_scorer.training.joint_all_head_provenance import (
    TEACHER_FILE_CONTENT_PANEL_HASH_SCHEMA,
    canonical_sha256,
    teacher_file_panel_sha256,
)
from graph_scorer.training.semantic_target_overlay import (
    apply_semantic_target_overlay,
    semantic_target_overlay_path,
)
from graph_scorer.travel_cost import (
    TRAVEL_COST_ASTAR_HISTORY_KEY,
    truncated_belief_astar_cost,
)
from graph_scorer.consequence_target_contracts import (
    COMM_RISK_K_STEP_MODE,
    TRAVEL_COST_OVERHEAD_MODE,
    communication_risk_target_mode,
    resolve_communication_risk_supervision,
    resolve_travel_cost_supervision,
    travel_cost_target_mode,
)
from graph_scorer.visual_world_belief import resolve_world_belief_alias
try:
    from scripts.gate_comm_labels import analyze_dataset as analyze_comm_labels
except ImportError:  # direct ``python scripts/evaluate_prediction_heads.py``
    from gate_comm_labels import analyze_dataset as analyze_comm_labels
try:
    from scripts.gate_cost_switch_labels import analyze_dataset as analyze_cost_labels
except ImportError:  # direct ``python scripts/evaluate_prediction_heads.py``
    from gate_cost_switch_labels import analyze_dataset as analyze_cost_labels


EVAL_SCOPE_LEGACY_SPLIT = "legacy_split"
EVAL_SCOPE_EXTERNAL_ALL_FILES = "external_all_files"
EVAL_SCOPE_DIAGNOSTIC_ALL_FILES = "diagnostic_all_files"
EVAL_SCOPES = (
    EVAL_SCOPE_LEGACY_SPLIT,
    EVAL_SCOPE_EXTERNAL_ALL_FILES,
    EVAL_SCOPE_DIAGNOSTIC_ALL_FILES,
)
ALL_FILES_EVAL_SCOPES = (
    EVAL_SCOPE_EXTERNAL_ALL_FILES,
    EVAL_SCOPE_DIAGNOSTIC_ALL_FILES,
)
EVALUATION_PANEL_SCHEMA = "prediction_head_evaluation_panel.v1"
CELL_DUMP_SCHEMA = "four_consequence_prediction_cells.v3"
SWITCH_REPRESENTABILITY_SCHEMA = (
    "physical_switch_keep_representability.v2"
)


def _latest_locked_targets_for_identity(sample: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract the decision-time latest locked target without labels."""

    history_mask = torch.as_tensor(sample["history_mask"], dtype=torch.bool)
    target_xy = torch.as_tensor(sample["history_target_xy"], dtype=torch.float64)
    target_present = torch.as_tensor(
        sample["history_target_present"], dtype=torch.bool
    )
    if history_mask.dim() != 2 or target_xy.dim() != 3 or target_present.dim() != 2:
        raise ValueError("history target fields have invalid identity shapes")
    n = int(history_mask.size(0))
    latest = torch.zeros((n, 2), dtype=torch.float64)
    present = torch.zeros((n,), dtype=torch.bool)
    for row in range(n):
        valid = torch.where(history_mask[row])[0]
        if valid.numel() == 0:
            continue
        step = int(valid[-1].item())
        present[row] = bool(target_present[row, step])
        if bool(present[row]):
            latest[row] = target_xy[row, step, :2]
    return latest, present


def _public_keep_identity_for_evaluation(
    sample: Mapping[str, Any],
    action_mask: torch.Tensor,
    *,
    tolerance_m: float = 1.5,
):
    """Build/read explicit identity using deployment inputs only.

    The evaluator deliberately refuses to reconstruct identity from
    ``same_as_locked_target_ij`` or any measurement/teacher field.  A new
    collector can persist ``public_keep_identity`` directly; older decision
    snapshots may provide ``path_data.frontier_xy`` and history targets.
    """

    raw = sample.get("public_keep_identity")
    if raw is not None:
        return validate_public_keep_identity(
            raw,
            action_mask=action_mask,
            expected_shape=tuple(action_mask.shape),
        )
    # Primitive identity fields are accepted as a serialized equivalent.
    if all(
        key in sample
        for key in (
            "public_keep_index",
            "public_same_mask",
            "locked_target_present",
            "physical_switch_action_mask",
        )
    ):
        return validate_public_keep_identity(
            {
                "public_keep_index": sample["public_keep_index"],
                "public_same_mask": sample["public_same_mask"],
                "locked_target_present": sample["locked_target_present"],
                "action_mask": sample["physical_switch_action_mask"],
                "nearest_index": sample.get(
                    "public_keep_nearest_index",
                    torch.as_tensor(
                        sample["public_keep_index"], dtype=torch.long
                    ).clone(),
                ),
                "physical_switch_keep_match_contract": EXPLICIT_KEEP_MATCH_CONTRACT,
                "public_keep_input_contract": EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT,
            },
            action_mask=action_mask,
            expected_shape=tuple(action_mask.shape),
        )
    path_data = sample.get("path_data")
    frontier_xy = path_data.get("frontier_xy") if isinstance(path_data, Mapping) else None
    if frontier_xy is None:
        raise ValueError(
            "explicit Physical Switch evaluation requires public_keep_identity "
            "or decision-time path_data.frontier_xy; label same_as_locked_target_ij "
            "is not an accepted identity source"
        )
    locked_xy, locked_present = _latest_locked_targets_for_identity(sample)
    return build_public_keep_identity(
        frontier_xy,
        action_mask,
        locked_xy,
        locked_present,
        tolerance_m=tolerance_m,
    )


PHYSICAL_SWITCH_COMPONENT_DUMP_COLUMNS = tuple(
    column
    for component in PHYSICAL_SWITCH_COMPONENTS
    for column in (
        f"physical_switch_{component}_prediction",
        f"physical_switch_{component}_label",
        f"physical_switch_{component}_adverse_probability",
    )
)


CELL_DUMP_COLUMNS = (
    "sample_file",
    "scene",
    "robot_idx",
    "frontier_idx",
    "prediction",
    "label",
    "valid_mask",
    "label_mask",
    "action_mask",
    "decision_mask",
    "measurement_mask",
    "pocket_area_m2",
    "distance",
    "split",
    "travel_cost_prediction",
    "travel_cost_label",
    "travel_cost_mask",
    "switch_advantage_prediction_normalized",
    "switch_advantage_prediction",
    "switch_advantage_label",
    "switch_advantage_mask",
    "same_as_locked_target",
    "switch_advantage_zero_baseline",
    "switch_advantage_row_mean_baseline",
    "switch_advantage_score_difference_baseline",
    "comm_prediction",
    "comm_label",
    "comm_mask",
    "comm_rule",
    "physical_switch_risk_prediction",
    "physical_switch_risk_label",
    "physical_switch_risk_mask",
    "physical_switch_forward_available",
    "physical_switch_forward_required",
    "physical_switch_label_same_as_locked",
    "physical_switch_forward_same_as_locked",
    "physical_switch_supervised_unrepresentable",
    "physical_switch_locked_target_valid",
    "physical_switch_private_keep_row",
    "physical_switch_negative_score_delta",
    "physical_switch_astar_cost_delta",
    "physical_switch_comm_rule_delta",
) + PHYSICAL_SWITCH_COMPONENT_DUMP_COLUMNS


def _after_arrival_bucket_indices(margin: torch.Tensor) -> torch.Tensor:
    buckets = torch.zeros_like(margin, dtype=torch.long)
    buckets = torch.where(margin > 0.01, torch.full_like(buckets, 1), buckets)
    buckets = torch.where(margin > 0.03, torch.full_like(buckets, 2), buckets)
    buckets = torch.where(margin > 0.07, torch.full_like(buckets, 3), buckets)
    buckets = torch.where(margin > 0.15, torch.full_like(buckets, 4), buckets)
    return buckets


def _multiclass_report(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    if logits.numel() == 0:
        return {"accuracy": 0.0, "pred_class_mean": 0.0, "target_class_mean": 0.0}
    preds = logits.argmax(dim=-1)
    return {
        "accuracy": float((preds == labels).float().mean().item()),
        "pred_class_mean": float(preds.float().mean().item()),
        "target_class_mean": float(labels.float().mean().item()),
    }


def _after_arrival_margin_scale(config: Dict[str, Any]) -> float:
    target_scales = config.get("target_scales") or {}
    value = target_scales.get("better_frontier_after_arrival_margin_k", 1.0)
    try:
        scale = float(value)
    except Exception:
        scale = 1.0
    return scale if abs(scale) > 1.0e-8 else 1.0


def _load_checkpoint(model_path: Path) -> Dict[str, Any]:
    return torch.load(model_path, map_location="cpu", weights_only=False)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_model(model_path: Path, disable_path_refinement: bool = False) -> tuple[CollaborativeScorer, Dict[str, Any]]:
    ckpt = _load_checkpoint(model_path)
    config = ckpt.get("config") or {}
    if disable_path_refinement:
        config = dict(config)
        model_cfg = dict(config.get("model", {}))
        model_cfg["path_refinement_enabled"] = False
        config["model"] = model_cfg
    torch.manual_seed(0)
    model = CollaborativeScorer(config=config)
    load_result = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model._checkpoint_missing_keys = list(load_result.missing_keys)
    model._checkpoint_unexpected_keys = list(load_result.unexpected_keys)
    model.eval()
    return model, config


def _cat(values: List[torch.Tensor]) -> torch.Tensor:
    return torch.cat(values) if values else torch.empty(0, dtype=torch.float32)


def _resolve_opportunity_target_name(sample: Dict[str, Any], config: Dict[str, Any]) -> str:
    configured = str((((config.get("targets") or {}).get("opportunity_target", "auto")) or "auto")).strip()
    if configured and configured.lower() not in {"auto", "legacy"}:
        if configured not in sample:
            raise KeyError(f"Configured opportunity_target '{configured}' is missing from sample")
        return configured
    for key in (
        "future_frontier_cluster_count_delta_ratio",
        "future_frontier_cluster_count_delta",
        "future_coverage_gain",
    ):
        if key in sample:
            return key
    raise KeyError("Missing opportunity target in sample")


def _transform_opportunity_target_for_eval(target: torch.Tensor, config: Dict[str, Any]) -> torch.Tensor:
    loss_cfg = config.get("loss") or {}
    transformed = target
    clip_abs = loss_cfg.get("opportunity_clip_abs")
    if clip_abs is not None:
        transformed = transformed.clamp(min=-float(clip_abs), max=float(clip_abs))
    transform = str((loss_cfg.get("opportunity_target_transform", "none") or "none")).strip().lower()
    if transform == "signed_sqrt":
        transformed = torch.sign(transformed) * torch.sqrt(transformed.abs().clamp_min(0.0))
    return transformed


def _inverse_opportunity_prediction_for_physical(
    prediction: torch.Tensor,
    config: Dict[str, Any],
) -> torch.Tensor:
    """Map a trained opportunity output back to physical target units."""

    transform = str(
        ((config.get("loss") or {}).get("opportunity_target_transform", "none") or "none")
    ).strip().lower()
    if transform == "signed_sqrt":
        return torch.sign(prediction) * prediction.abs().square()
    return prediction


def _resolve_energy_target_name(sample: Dict[str, Any], config: Dict[str, Any]) -> str:
    configured = str((((config.get("targets") or {}).get("energy_target", "auto")) or "auto")).strip()
    resource_labels = sample.get("resource_labels") or {}
    if configured and configured.lower() not in {"auto", "legacy"}:
        if configured in resource_labels:
            return configured
        if configured == "nominal_motion_energy_wh" and "future_executed_path_length" in sample:
            return configured
        raise KeyError(f"Configured energy_target '{configured}' is missing from sample/resource_labels")
    if "nominal_motion_energy_wh" in resource_labels or "future_executed_path_length" in sample:
        return "nominal_motion_energy_wh"
    for key in ("motion_energy_wh", "battery_drain"):
        if key in resource_labels:
            return key
    raise KeyError("Missing energy target in sample/resource_labels")


def _resolve_opportunity_prediction(aux_predictions: Dict[str, torch.Tensor], config: Dict[str, Any]) -> tuple[torch.Tensor, str]:
    opportunity_mode = str((((config.get("loss") or {}).get("opportunity_mode", "hurdle")) or "hurdle")).strip().lower()
    if opportunity_mode == "signed_regression":
        return aux_predictions.get("delta_frontier_opportunity_raw", aux_predictions["delta_frontier_opportunity"]), "delta_frontier_opportunity_raw"
    return aux_predictions["delta_frontier_opportunity"], "delta_frontier_opportunity"


def _regression_report(pred: torch.Tensor, tgt: torch.Tensor) -> Dict[str, float | str]:
    pred = pred.to(dtype=torch.float32)
    tgt = tgt.to(dtype=torch.float32)
    if pred.numel() == 0:
        return {
            "count": 0.0,
            "pred_mean": 0.0,
            "pred_std": 0.0,
            "tgt_mean": 0.0,
            "tgt_std": 0.0,
            "mae": 0.0,
            "rmse": 0.0,
            "mean_baseline_mae": 0.0,
            "mean_baseline_rmse": 0.0,
            "zero_baseline_mae": 0.0,
            "zero_baseline_rmse": 0.0,
            "rmse_over_tgt_std": 0.0,
        }
    diff = pred - tgt
    mean_pred = torch.full_like(tgt, float(tgt.mean().item()))
    rmse = float(torch.sqrt((diff ** 2).mean()).item())
    tgt_std = float(tgt.std(unbiased=False).item())
    report: Dict[str, float | str] = {
        "count": float(pred.numel()),
        "pred_mean": float(pred.mean().item()),
        "pred_std": float(pred.std(unbiased=False).item()),
        "tgt_mean": float(tgt.mean().item()),
        "tgt_std": tgt_std,
        **regression_metrics(pred, tgt),
        "mean_baseline_mae": regression_metrics(mean_pred, tgt)["mae"],
        "mean_baseline_rmse": regression_metrics(mean_pred, tgt)["rmse"],
        **zero_baseline_metrics(tgt),
        "rmse_over_tgt_std": rmse / max(tgt_std, 1.0e-8),
    }
    return report


def _iter_sample_files(dataset_dir: Path) -> List[Path]:
    return sorted(path for path in dataset_dir.glob("*.pt") if path.is_file())


def _scene_identity(value: Any) -> str:
    """Normalize scene references with the same rule as formal audits."""

    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    text = str(value or "").strip()
    if not text:
        return ""
    path = Path(text)
    if path.suffix.lower() in {
        ".glb",
        ".json",
        ".navmesh",
        ".yaml",
        ".yml",
    }:
        name = path.parent.name
    else:
        name = path.name
    if not name:
        return ""
    map_directory = re.fullmatch(
        r"hm3d_(\d{5})_(.+)_auto",
        name,
        flags=re.IGNORECASE,
    )
    if map_directory is not None:
        return f"{map_directory.group(1)}-{map_directory.group(2)}"
    return name


def _external_file_scene_key(path: Path) -> str:
    """Read the explicit scene identity required by an external panel."""

    try:
        sample = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"cannot read external evaluation sample: {path}") from exc
    if not isinstance(sample, Mapping):
        raise ValueError(
            f"external evaluation sample must be a mapping: {path}"
        )
    meta = sample.get("meta")
    scene = meta.get("scene") if isinstance(meta, Mapping) else None
    identity = _scene_identity(scene)
    if not identity:
        raise ValueError(
            "external_all_files requires explicit meta.scene for every sample: "
            f"{path}"
        )
    return identity


def _external_sample_scene_key(sample: Mapping[str, Any]) -> str:
    meta = sample.get("meta")
    scene = meta.get("scene") if isinstance(meta, Mapping) else None
    identity = _scene_identity(scene)
    if not identity:
        raise ValueError(
            "external_all_files materialized a sample without explicit "
            "meta.scene"
        )
    return identity


def _read_scene_list(path: Path) -> tuple[List[str], Dict[str, Any]]:
    """Load and content-bind a newline or JSON training-scene list."""

    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"training scene list not found: {resolved}")
    raw_bytes = resolved.read_bytes()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"training scene list must be UTF-8: {resolved}"
        ) from exc

    entries: Any
    stripped = text.lstrip()
    if resolved.suffix.lower() == ".json" or stripped.startswith(("[", "{")):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"training scene list JSON is invalid: {resolved}"
            ) from exc
        if isinstance(payload, Mapping):
            entries = None
            for key in ("scenes", "scene_ids", "scene_list"):
                candidate = payload.get(key)
                if isinstance(candidate, list):
                    entries = candidate
                    break
            if entries is None:
                raise ValueError(
                    "training scene list JSON mapping must contain a list under "
                    "scenes, scene_ids, or scene_list"
                )
        elif isinstance(payload, list):
            entries = payload
        else:
            raise ValueError("training scene list JSON must be a list or mapping")
    else:
        entries = [
            line.strip()
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

    normalized = sorted(
        {identity for entry in entries if (identity := _scene_identity(entry))}
    )
    if not normalized:
        raise ValueError(f"training scene list is empty: {resolved}")
    return normalized, {
        "path": str(resolved),
        "file_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "entry_count": len(entries),
        "scene_count": len(normalized),
        "scenes": normalized,
        "scene_list_sha256": canonical_sha256(normalized),
    }


def _external_panel_provenance(
    *,
    dataset_dir: Path,
    files: Sequence[Path],
    training_scene_list_path: Optional[Path],
) -> Dict[str, Any]:
    """Bind every top-level sample and reject training-scene leakage."""

    if training_scene_list_path is None:
        raise ValueError(
            "external_all_files requires --training-scene-list so scene "
            "overlap can be rejected"
        )
    root = dataset_dir.expanduser().resolve()
    normalized_files = sorted(
        (Path(path).expanduser().absolute() for path in files),
        key=lambda path: path.as_posix(),
    )
    discovered_files = sorted(
        (path.absolute() for path in root.glob("*.pt") if path.is_file()),
        key=lambda path: path.as_posix(),
    )
    if normalized_files != discovered_files:
        raise ValueError(
            "external_all_files dataset view does not equal every top-level "
            ".pt file in dataset_dir"
        )
    if not normalized_files:
        raise ValueError("external_all_files dataset contains no .pt samples")

    relative_files: List[str] = []
    sample_scenes: List[str] = []
    for path in normalized_files:
        try:
            relative_files.append(path.relative_to(root).as_posix())
        except ValueError as exc:
            raise ValueError(
                f"external evaluation sample is outside dataset_dir: {path}"
            ) from exc
        sample_scenes.append(_external_file_scene_key(path))
    scenes = sorted(set(sample_scenes))

    training_scenes, training_scene_list = _read_scene_list(
        training_scene_list_path
    )
    overlap = sorted(set(scenes).intersection(training_scenes))
    if overlap:
        preview = ", ".join(overlap[:10])
        raise ValueError(
            "external evaluation scenes overlap training scenes "
            f"({len(overlap)}): {preview}"
        )

    return {
        "schema": EVALUATION_PANEL_SCHEMA,
        "scope": EVAL_SCOPE_EXTERNAL_ALL_FILES,
        "dataset_dir": str(root),
        "dataset_file_glob": "*.pt",
        "all_discovered_files_evaluated": True,
        "file_count": len(normalized_files),
        "relative_files": relative_files,
        "content_sha256_schema": TEACHER_FILE_CONTENT_PANEL_HASH_SCHEMA,
        "content_sha256": teacher_file_panel_sha256(
            normalized_files,
            dataset_dir=root,
        ),
        "scene_count": len(scenes),
        "sample_scenes": sample_scenes,
        "sample_scene_list_sha256": canonical_sha256(sample_scenes),
        "scenes": scenes,
        "unique_scene_list_sha256": canonical_sha256(scenes),
        "training_scene_list": training_scene_list,
        "scene_overlap_check": {
            "enforced": True,
            "required_overlap_count": 0,
            "actual_overlap_count": 0,
            "overlap_scenes": [],
            "pass": True,
        },
    }


def _diagnostic_panel_provenance(
    *,
    dataset_dir: Path,
    files: Sequence[Path],
    training_scene_list_path: Optional[Path],
    expected_scene_count: Optional[int],
) -> Dict[str, Any]:
    """Bind an explicitly selected all-file panel without claiming freshness.

    Unlike ``external_all_files``, this scope records training-scene overlap
    instead of rejecting it.  It is reserved for outcome-selected diagnostic
    panels such as hierarchy100 and cannot support an unbiased generalization
    claim.
    """

    if training_scene_list_path is None:
        raise ValueError(
            "diagnostic_all_files requires --training-scene-list so overlap "
            "can be measured and disclosed"
        )
    if expected_scene_count is None or int(expected_scene_count) <= 0:
        raise ValueError(
            "diagnostic_all_files requires a positive --expected-scene-count"
        )
    root = dataset_dir.expanduser().resolve()
    normalized_files = sorted(
        (Path(path).expanduser().absolute() for path in files),
        key=lambda path: path.as_posix(),
    )
    discovered_files = sorted(
        (path.absolute() for path in root.glob("*.pt") if path.is_file()),
        key=lambda path: path.as_posix(),
    )
    if normalized_files != discovered_files:
        raise ValueError(
            "diagnostic_all_files dataset view does not equal every top-level "
            ".pt file in dataset_dir"
        )
    if not normalized_files:
        raise ValueError("diagnostic_all_files dataset contains no .pt samples")

    relative_files: List[str] = []
    sample_scenes: List[str] = []
    for path in normalized_files:
        try:
            relative_files.append(path.relative_to(root).as_posix())
        except ValueError as exc:
            raise ValueError(
                f"diagnostic evaluation sample is outside dataset_dir: {path}"
            ) from exc
        sample_scenes.append(_external_file_scene_key(path))
    scenes = sorted(set(sample_scenes))
    if len(scenes) != int(expected_scene_count):
        raise ValueError(
            "diagnostic_all_files scene count mismatch: "
            f"expected {int(expected_scene_count)}, observed {len(scenes)}"
        )

    training_scenes, training_scene_list = _read_scene_list(
        training_scene_list_path
    )
    overlap = sorted(set(scenes).intersection(training_scenes))
    caveat = (
        "Outcome-selected hierarchy100 diagnostic panel; training-scene "
        "overlap is disclosed rather than excluded. These results cannot "
        "support an unbiased or fresh-scene generalization claim."
    )
    return {
        "schema": EVALUATION_PANEL_SCHEMA,
        "scope": EVAL_SCOPE_DIAGNOSTIC_ALL_FILES,
        "dataset_dir": str(root),
        "dataset_file_glob": "*.pt",
        "all_discovered_files_evaluated": True,
        "file_count": len(normalized_files),
        "relative_files": relative_files,
        "content_sha256_schema": TEACHER_FILE_CONTENT_PANEL_HASH_SCHEMA,
        "content_sha256": teacher_file_panel_sha256(
            normalized_files,
            dataset_dir=root,
        ),
        "expected_scene_count": int(expected_scene_count),
        "scene_count": len(scenes),
        "sample_scenes": sample_scenes,
        "sample_scene_list_sha256": canonical_sha256(sample_scenes),
        "scenes": scenes,
        "unique_scene_list_sha256": canonical_sha256(scenes),
        "training_scene_list": training_scene_list,
        "training_scene_overlap_count": len(overlap),
        "selected_diagnostic_panel": True,
        "selection_basis": "outcome_selected_hierarchy100",
        "supports_unbiased_generalization": False,
        "generalization_caveat": caveat,
        "scene_overlap_check": {
            "enforced": True,
            "policy": "record_and_disclose_not_reject",
            "required_overlap_count": None,
            "actual_overlap_count": len(overlap),
            "overlap_scenes": overlap,
            "zero_overlap": len(overlap) == 0,
            "pass": True,
        },
    }


def _as_float_tensor(value: Any) -> Optional[torch.Tensor]:
    if value is None:
        return None
    return torch.as_tensor(value).detach().cpu().to(dtype=torch.float32)


def _move_to_device(value: Any, device: torch.device) -> Any:
    """Mirror trainer input movement while leaving opaque metadata untouched."""

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        try:
            tensor = torch.as_tensor(value)
        except Exception:
            tensor = None
        else:
            return tensor.to(device)
        moved = [_move_to_device(item, device) for item in value]
        return tuple(moved) if isinstance(value, tuple) else moved
    if hasattr(value, "__array__"):
        try:
            return torch.as_tensor(value).to(device)
        except Exception:
            return value
    return value


def _move_history_to_device(
    history: Dict[str, Any], device: torch.device
) -> Dict[str, Any]:
    """Mirror ``TeacherTrainer._to_device_history`` for opaque beliefs.

    World-belief snapshots intentionally retain their original CPU tensors and
    Python provenance values.  Recursively tensorizing fields such as
    ``map_shape`` changes the protocol-hash payload; moving frame calibration
    tensors to CUDA also makes validation compare CPU and CUDA tensors.  The
    scorer lazily crops this snapshot and moves the resulting model inputs, as
    it does during training.
    """

    # ``TeacherTrainer._to_device_history`` deliberately leaves these values
    # on the host: the world-belief frame validator hashes/comparers them
    # against CPU snapshot provenance before lazy crops are transferred to the
    # model device.  Moving ``map_bounds_xy`` to CUDA used to make an otherwise
    # training-aligned evaluator fail with a CPU/CUDA comparison error.
    opaque = {
        "visual_world_belief",
        "semantic_belief",
        "map_bounds_xy",
        "private_column_semantic",
    }
    return {
        key: value if key in opaque else _move_to_device(value, device)
        for key, value in history.items()
    }


def _physical_switch_risk_rank_min_diff(config: Dict[str, Any]) -> float:
    """Resolve the exact risk-ranking margin used by the checkpoint recipe."""

    raw = (config.get("loss") or {}).get(
        "physical_switch_risk_rank_min_diff", 0.19
    )
    value = float(raw)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            "loss.physical_switch_risk_rank_min_diff must be finite and "
            "non-negative"
        )
    return value


def _physical_switch_representability_masks(
    physical_labels: Mapping[str, Any],
    physical_eval_mask: torch.Tensor,
    action_mask: torch.Tensor,
    forward_available_mask: Optional[torch.Tensor],
    forward_required_mask: Optional[torch.Tensor],
) -> Dict[str, Any]:
    """Audit label/forward KEEP support on the exact deployment action set."""

    same = torch.as_tensor(
        physical_labels["same_as_locked_target_ij"], dtype=torch.bool
    ).detach().cpu()
    locked = torch.as_tensor(
        physical_labels["locked_target_valid_i"], dtype=torch.bool
    ).detach().cpu().reshape(-1)
    evaluated = torch.as_tensor(
        physical_eval_mask, dtype=torch.bool
    ).detach().cpu()
    action = torch.as_tensor(action_mask, dtype=torch.bool).detach().cpu()
    if (
        same.dim() != 2
        or tuple(evaluated.shape) != tuple(same.shape)
        or tuple(action.shape) != tuple(same.shape)
    ):
        raise ValueError("Switch representability masks must be [N,M]")
    if locked.shape != (same.shape[0],):
        raise ValueError("Switch locked-target validity must be [N]")
    public_rows = locked & same.any(dim=1)
    private_rows = locked & ~same.any(dim=1)
    public_cells = evaluated & public_rows.unsqueeze(1)
    private_cells = evaluated & private_rows.unsqueeze(1)
    expected_available = (
        public_rows.unsqueeze(1).expand_as(same) & action
    )
    expected_required = expected_available & ~same
    label_same_outside_action = same & ~action
    label_same_multiple_rows = same.sum(dim=1) > 1
    summary: Dict[str, Any] = {
        "locked_rows": int(locked.sum().item()),
        "public_keep_rows": int(public_rows.sum().item()),
        "private_keep_rows": int(private_rows.sum().item()),
        "supervised_rows": int(evaluated.any(dim=1).sum().item()),
        "public_keep_supervised_rows": int(
            public_cells.any(dim=1).sum().item()
        ),
        "private_keep_supervised_rows": int(
            private_cells.any(dim=1).sum().item()
        ),
        "public_keep_supervised_cells": int(public_cells.sum().item()),
        "private_keep_supervised_cells": int(private_cells.sum().item()),
        "label_same_multiple_rows": int(label_same_multiple_rows.sum().item()),
        "label_same_outside_action_cells": int(
            label_same_outside_action.sum().item()
        ),
        "forward_available_present": forward_available_mask is not None,
        "forward_required_present": forward_required_mask is not None,
        "forward_available_mismatch_cells": None,
        "forward_available_mismatch_rows": None,
        "forward_required_mismatch_cells": None,
        "forward_required_mismatch_rows": None,
        "forward_same_mismatch_cells": None,
        "forward_same_mismatch_rows": None,
        "forward_same_multiple_rows": None,
        "forward_same_outside_action_cells": None,
        "supervised_unrepresentable_cells": None,
        "supervised_unrepresentable_rows": None,
        "private_keep_forward_active_cells": None,
    }
    available = None
    required = None
    forward_same = None
    supervised_unrepresentable = None
    if forward_available_mask is not None:
        available = torch.as_tensor(
            forward_available_mask, dtype=torch.bool
        ).detach().cpu()
        if tuple(available.shape) != tuple(same.shape):
            raise ValueError(
                "physical_switch_available_mask must align with [N,M]"
            )
        mismatch = available != expected_available
        summary.update(
            {
                "forward_available_mismatch_cells": int(
                    mismatch.sum().item()
                ),
                "forward_available_mismatch_rows": int(
                    mismatch.any(dim=1).sum().item()
                ),
                "private_keep_forward_active_cells": int(
                    (available & private_cells).sum().item()
                ),
            }
        )
    if forward_required_mask is not None:
        required = torch.as_tensor(
            forward_required_mask, dtype=torch.bool
        ).detach().cpu()
        if tuple(required.shape) != tuple(same.shape):
            raise ValueError(
                "physical_switch_required_mask must align with [N,M]"
            )
        required_mismatch = required != expected_required
        supervised_unrepresentable = evaluated & ~required
        summary.update(
            {
                "forward_required_mismatch_cells": int(
                    required_mismatch.sum().item()
                ),
                "forward_required_mismatch_rows": int(
                    required_mismatch.any(dim=1).sum().item()
                ),
                "supervised_unrepresentable_cells": int(
                    supervised_unrepresentable.sum().item()
                ),
                "supervised_unrepresentable_rows": int(
                    supervised_unrepresentable.any(dim=1).sum().item()
                ),
            }
        )
    if available is not None and required is not None:
        forward_same = available & ~required
        same_mismatch = forward_same != same
        summary.update(
            {
                "forward_same_mismatch_cells": int(
                    same_mismatch.sum().item()
                ),
                "forward_same_mismatch_rows": int(
                    same_mismatch.any(dim=1).sum().item()
                ),
                "forward_same_multiple_rows": int(
                    (forward_same.sum(dim=1) > 1).sum().item()
                ),
                "forward_same_outside_action_cells": int(
                    (forward_same & ~action).sum().item()
                ),
            }
        )
    return {
        "public_rows": public_rows,
        "private_rows": private_rows,
        "public_cells": public_cells,
        "private_cells": private_cells,
        "expected_available": expected_available,
        "expected_required": expected_required,
        "label_same": same,
        "forward_same": forward_same,
        "supervised_unrepresentable": supervised_unrepresentable,
        "summary": summary,
    }


def _requires_world_belief(model: Any) -> bool:
    """Return whether the loaded scorer requires a world-belief payload.

    A spatial-completion module with ``g_map=0`` is an intentional no-input
    ablation.  Every enabled ``g_map>0`` model, however, must be evaluated
    through the same world-belief path as training; silently falling back to a
    non-spatial forward pass would make the reported head metrics invalid.
    """

    if not bool(getattr(model, "spatial_completion_enabled", False)):
        return False
    gates = getattr(model, "spatial_completion_gates", None)
    if not isinstance(gates, dict):
        raise ValueError(
            "spatial-completion evaluator requires model.spatial_completion_gates"
        )
    try:
        g_map = float(gates["g_map"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "spatial-completion evaluator requires a numeric g_map gate"
        ) from exc
    return g_map != 0.0


def _robot_frontier_distance_norm(graph_data: Any, shape: Tuple[int, int]) -> Optional[torch.Tensor]:
    """Return the robot-frontier edge distance_norm as an [N, M] matrix."""
    try:
        edge_store = graph_data["robot", "to", "frontier"]
        edge_index = edge_store.edge_index.detach().cpu()
        edge_attr = edge_store.edge_attr.detach().cpu()
    except (AttributeError, KeyError, TypeError):
        return None
    if edge_index.numel() == 0 or edge_attr.dim() != 2 or edge_attr.shape[1] <= 2:
        return None
    distance = torch.full(shape, float("nan"), dtype=torch.float32)
    robot_idx = edge_index[0].to(dtype=torch.long)
    frontier_idx = edge_index[1].to(dtype=torch.long)
    in_bounds = (
        (robot_idx >= 0)
        & (robot_idx < shape[0])
        & (frontier_idx >= 0)
        & (frontier_idx < shape[1])
    )
    distance[robot_idx[in_bounds], frontier_idx[in_bounds]] = edge_attr[in_bounds, 2].to(dtype=torch.float32)
    return distance


def _write_cell_dump_rows(
    writer: csv.DictWriter,
    *,
    path: Path,
    scene: str,
    split: str,
    prediction: Optional[torch.Tensor],
    label: torch.Tensor,
    valid_mask: torch.Tensor,
    measurement_mask: torch.Tensor,
    pocket_area: Optional[torch.Tensor],
    distance: Optional[torch.Tensor],
    switch_cells: Optional[Dict[str, Optional[torch.Tensor]]] = None,
) -> int:
    tensors = [label, valid_mask, measurement_mask]
    tensors.extend(
        tensor for tensor in (prediction, pocket_area) if tensor is not None
    )
    shape = tuple(label.shape)
    if len(shape) != 2:
        raise ValueError(f"cell dump label must be [N, M], got {shape}")
    for tensor in tensors:
        if tuple(tensor.shape) != shape:
            raise ValueError(f"cell dump tensor shape {tuple(tensor.shape)} != label shape {shape}")
    if distance is not None and tuple(distance.shape) != shape:
        raise ValueError(f"cell dump distance shape {tuple(distance.shape)} != label shape {shape}")
    switch_cells = switch_cells or {}
    for name, tensor in switch_cells.items():
        if tensor is not None and tuple(tensor.shape) != shape:
            raise ValueError(
                f"cell dump {name} shape {tuple(tensor.shape)} != label shape {shape}"
            )

    def cell_value(name: str, robot_idx: int, frontier_idx: int) -> Any:
        tensor = switch_cells.get(name)
        if tensor is None:
            return ""
        value = tensor[robot_idx, frontier_idx]
        if value.dtype == torch.bool:
            return int(bool(value.item()))
        return float(value.item())

    rows, cols = shape
    count = 0
    for robot_idx in range(rows):
        for frontier_idx in range(cols):
            distance_value = ""
            if distance is not None:
                value = float(distance[robot_idx, frontier_idx].item())
                if torch.isfinite(distance[robot_idx, frontier_idx]):
                    distance_value = value
            writer.writerow(
                {
                    "sample_file": path.name,
                    "scene": str(scene),
                    "robot_idx": robot_idx,
                    "frontier_idx": frontier_idx,
                    "prediction": (
                        ""
                        if prediction is None
                        else float(prediction[robot_idx, frontier_idx].item())
                    ),
                    "label": float(label[robot_idx, frontier_idx].item()),
                    "valid_mask": int(bool(valid_mask[robot_idx, frontier_idx].item())),
                    "label_mask": int(bool(valid_mask[robot_idx, frontier_idx].item())),
                    "action_mask": cell_value(
                        "action_mask", robot_idx, frontier_idx
                    ),
                    "decision_mask": cell_value(
                        "decision_mask", robot_idx, frontier_idx
                    ),
                    "measurement_mask": int(bool(measurement_mask[robot_idx, frontier_idx].item())),
                    "pocket_area_m2": (
                        ""
                        if pocket_area is None
                        else float(pocket_area[robot_idx, frontier_idx].item())
                    ),
                    "distance": distance_value,
                    "split": split,
                    "travel_cost_prediction": cell_value(
                        "travel_cost_prediction", robot_idx, frontier_idx
                    ),
                    "travel_cost_label": cell_value(
                        "travel_cost_label", robot_idx, frontier_idx
                    ),
                    "travel_cost_mask": cell_value(
                        "travel_cost_mask", robot_idx, frontier_idx
                    ),
                    "switch_advantage_prediction_normalized": cell_value(
                        "switch_advantage_prediction_normalized", robot_idx, frontier_idx
                    ),
                    "switch_advantage_prediction": cell_value(
                        "switch_advantage_prediction", robot_idx, frontier_idx
                    ),
                    "switch_advantage_label": cell_value(
                        "switch_advantage_label", robot_idx, frontier_idx
                    ),
                    "switch_advantage_mask": cell_value(
                        "switch_advantage_mask", robot_idx, frontier_idx
                    ),
                    "same_as_locked_target": cell_value(
                        "same_as_locked_target", robot_idx, frontier_idx
                    ),
                    "switch_advantage_zero_baseline": cell_value(
                        "switch_advantage_zero_baseline", robot_idx, frontier_idx
                    ),
                    "switch_advantage_row_mean_baseline": cell_value(
                        "switch_advantage_row_mean_baseline", robot_idx, frontier_idx
                    ),
                    "switch_advantage_score_difference_baseline": cell_value(
                        "switch_advantage_score_difference_baseline", robot_idx, frontier_idx
                    ),
                    "comm_prediction": cell_value(
                        "comm_prediction", robot_idx, frontier_idx
                    ),
                    "comm_label": cell_value(
                        "comm_label", robot_idx, frontier_idx
                    ),
                    "comm_mask": cell_value(
                        "comm_mask", robot_idx, frontier_idx
                    ),
                    "comm_rule": cell_value(
                        "comm_rule", robot_idx, frontier_idx
                    ),
                    "physical_switch_risk_prediction": cell_value(
                        "physical_switch_risk_prediction", robot_idx, frontier_idx
                    ),
                    "physical_switch_risk_label": cell_value(
                        "physical_switch_risk_label", robot_idx, frontier_idx
                    ),
                    "physical_switch_risk_mask": cell_value(
                        "physical_switch_risk_mask", robot_idx, frontier_idx
                    ),
                    "physical_switch_forward_available": cell_value(
                        "physical_switch_forward_available",
                        robot_idx,
                        frontier_idx,
                    ),
                    "physical_switch_forward_required": cell_value(
                        "physical_switch_forward_required",
                        robot_idx,
                        frontier_idx,
                    ),
                    "physical_switch_label_same_as_locked": cell_value(
                        "physical_switch_label_same_as_locked",
                        robot_idx,
                        frontier_idx,
                    ),
                    "physical_switch_forward_same_as_locked": cell_value(
                        "physical_switch_forward_same_as_locked",
                        robot_idx,
                        frontier_idx,
                    ),
                    "physical_switch_supervised_unrepresentable": cell_value(
                        "physical_switch_supervised_unrepresentable",
                        robot_idx,
                        frontier_idx,
                    ),
                    "physical_switch_locked_target_valid": cell_value(
                        "physical_switch_locked_target_valid",
                        robot_idx,
                        frontier_idx,
                    ),
                    "physical_switch_private_keep_row": cell_value(
                        "physical_switch_private_keep_row",
                        robot_idx,
                        frontier_idx,
                    ),
                    "physical_switch_negative_score_delta": cell_value(
                        "physical_switch_negative_score_delta", robot_idx, frontier_idx
                    ),
                    "physical_switch_astar_cost_delta": cell_value(
                        "physical_switch_astar_cost_delta", robot_idx, frontier_idx
                    ),
                    "physical_switch_comm_rule_delta": cell_value(
                        "physical_switch_comm_rule_delta", robot_idx, frontier_idx
                    ),
                    **{
                        name: cell_value(name, robot_idx, frontier_idx)
                        for name in PHYSICAL_SWITCH_COMPONENT_DUMP_COLUMNS
                    },
                }
            )
            count += 1
    return count


def _crop_pair_and_mask(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pred = pred.detach().cpu().to(dtype=torch.float32)
    tgt = tgt.detach().cpu().to(dtype=torch.float32)
    mask = mask.detach().cpu().to(dtype=torch.bool)
    rows = min(pred.shape[0], tgt.shape[0], mask.shape[0])
    cols = min(pred.shape[1], tgt.shape[1], mask.shape[1])
    return pred[:rows, :cols], tgt[:rows, :cols], mask[:rows, :cols]


def _row_rank_pair_counts(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    mask: torch.Tensor,
    *,
    min_diff: float = 1.0e-8,
) -> Tuple[int, int]:
    pred, tgt, mask = _crop_pair_and_mask(pred, tgt, mask)
    correct = 0
    total = 0
    for ridx in range(pred.shape[0]):
        idx = torch.where(mask[ridx])[0]
        if idx.numel() < 2:
            continue
        row_pred = pred[ridx, idx]
        row_tgt = tgt[ridx, idx]
        for left in range(int(idx.numel()) - 1):
            for right in range(left + 1, int(idx.numel())):
                tgt_delta = float(row_tgt[left].item() - row_tgt[right].item())
                if abs(tgt_delta) <= float(min_diff):
                    continue
                pred_delta = float(row_pred[left].item() - row_pred[right].item())
                total += 1
                if pred_delta * tgt_delta > 0.0:
                    correct += 1
    return correct, total


def _empty_head_report(note: str) -> Dict[str, Any]:
    report: Dict[str, Any] = _regression_report(torch.empty(0), torch.empty(0))
    report["row_rank_acc"] = None
    report["row_rank_pairs"] = 0
    report["note"] = note
    return report


def _new_head_accumulator(
    prediction_name: str,
    target_name: str,
    *,
    rank_min_diff: float = 1.0e-8,
) -> Dict[str, Any]:
    return {
        "pred_batches": [],
        "tgt_batches": [],
        "rank_correct": 0,
        "rank_total": 0,
        "prediction_name": prediction_name,
        "target_name": target_name,
        "notes": [],
        "missing_labels": 0,
        "missing_predictions": 0,
        "rank_min_diff": float(rank_min_diff),
        "per_scene": {},
    }


def _append_head_sample(
    acc: Dict[str, Any],
    pred: Optional[torch.Tensor],
    tgt: Optional[torch.Tensor],
    mask: torch.Tensor,
    *,
    scene: Optional[str] = None,
) -> None:
    if pred is None:
        acc["missing_predictions"] += 1
        return
    if tgt is None:
        acc["missing_labels"] += 1
        return
    pred, tgt, mask = _crop_pair_and_mask(pred, tgt, mask)
    if pred.numel() == 0 or tgt.numel() == 0:
        return
    acc["pred_batches"].append(pred[mask])
    acc["tgt_batches"].append(tgt[mask])
    rank_correct, rank_total = _row_rank_pair_counts(
        pred,
        tgt,
        mask,
        min_diff=float(acc.get("rank_min_diff", 1.0e-8)),
    )
    acc["rank_correct"] += rank_correct
    acc["rank_total"] += rank_total
    if scene is not None:
        scene_acc = acc["per_scene"].setdefault(
            str(scene),
            {"pred_batches": [], "tgt_batches": [], "rank_correct": 0, "rank_total": 0},
        )
        scene_acc["pred_batches"].append(pred[mask])
        scene_acc["tgt_batches"].append(tgt[mask])
        scene_acc["rank_correct"] += rank_correct
        scene_acc["rank_total"] += rank_total


def _metric_quantiles(values: List[float]) -> Dict[str, Any]:
    tensor = torch.tensor(values, dtype=torch.float32)
    if tensor.numel() == 0:
        return {"count": 0, "q25": None, "median": None, "q75": None}
    q = torch.quantile(tensor, torch.tensor([0.25, 0.5, 0.75]))
    return {
        "count": int(tensor.numel()),
        "q25": float(q[0].item()),
        "median": float(q[1].item()),
        "q75": float(q[2].item()),
    }


def _finalize_head_report(acc: Dict[str, Any]) -> Dict[str, Any]:
    pred = _cat(acc["pred_batches"])
    tgt = _cat(acc["tgt_batches"])
    if pred.numel() == 0:
        if acc["missing_predictions"] and acc["missing_labels"]:
            note = "prediction and labels missing; head skipped"
        elif acc["missing_predictions"]:
            note = "prediction missing; head skipped"
        elif acc["missing_labels"]:
            note = "labels missing; head skipped"
        else:
            note = "no valid labeled entries; head skipped"
        report = _empty_head_report(note)
    else:
        report = _regression_report(pred, tgt)
        rank_total = int(acc["rank_total"])
        report["row_rank_acc"] = None if rank_total == 0 else float(acc["rank_correct"] / rank_total)
        report["row_rank_pairs"] = rank_total
    report["prediction_name"] = str(acc["prediction_name"])
    report["target_name"] = str(acc["target_name"])
    if acc["missing_labels"]:
        report["missing_label_samples"] = int(acc["missing_labels"])
    if acc["missing_predictions"]:
        report["missing_prediction_samples"] = int(acc["missing_predictions"])
    notes = [str(note) for note in acc.get("notes", []) if note]
    if notes:
        existing = report.get("note")
        if existing:
            notes.insert(0, str(existing))
        report["note"] = "; ".join(dict.fromkeys(notes))
    scene_reports: Dict[str, Dict[str, Any]] = {}
    scene_rmse_over_std: List[float] = []
    scene_rank: List[float] = []
    for scene, scene_acc in sorted(acc.get("per_scene", {}).items()):
        scene_pred = _cat(scene_acc["pred_batches"])
        scene_target = _cat(scene_acc["tgt_batches"])
        scene_report = _regression_report(scene_pred, scene_target)
        scene_rank_total = int(scene_acc["rank_total"])
        scene_report["row_rank_acc"] = (
            None
            if scene_rank_total == 0
            else float(scene_acc["rank_correct"] / scene_rank_total)
        )
        scene_report["row_rank_pairs"] = scene_rank_total
        scene_reports[scene] = scene_report
        if float(scene_report.get("tgt_std", 0.0)) > 1.0e-8:
            scene_rmse_over_std.append(float(scene_report["rmse_over_tgt_std"]))
        if scene_report["row_rank_acc"] is not None:
            scene_rank.append(float(scene_report["row_rank_acc"]))
    report["per_scene"] = {
        "scene_count": len(scene_reports),
        "scenes": scene_reports,
        "quantiles": {
            "rmse_over_tgt_std": _metric_quantiles(scene_rmse_over_std),
            "row_rank_acc": _metric_quantiles(scene_rank),
        },
    }
    return report


def _masked_row_mean_baseline(target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    baseline = torch.zeros_like(target, dtype=torch.float32)
    for robot_idx in range(target.shape[0]):
        row_mask = mask[robot_idx]
        if bool(row_mask.any()):
            baseline[robot_idx] = target[robot_idx, row_mask].mean()
    return baseline


def _score_difference_baseline(
    scores: torch.Tensor,
    same_as_locked: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return score_ij - score_i,locked and rows with a determinable lock."""

    scores, same_as_locked, mask = _crop_pair_and_mask(scores, same_as_locked, mask)
    baseline = torch.zeros_like(scores)
    baseline_mask = mask.clone()
    for robot_idx in range(scores.shape[0]):
        locked_columns = torch.where(same_as_locked[robot_idx].to(dtype=torch.bool) & mask[robot_idx])[0]
        if locked_columns.numel() == 0:
            baseline_mask[robot_idx] = False
            continue
        locked_column = int(locked_columns[0].item())
        baseline[robot_idx] = scores[robot_idx] - scores[robot_idx, locked_column]
    return baseline, baseline_mask


def _finalize_switch_advantage_report(
    acc: Dict[str, Any],
    *,
    sign_tie_abs: float = 0.05,
) -> Dict[str, Any]:
    report = _finalize_head_report(acc)
    report["within_row_rank_acc"] = report.get("row_rank_acc")
    report["within_row_rank_pairs"] = report.get("row_rank_pairs", 0)
    pred = _cat(acc["pred_batches"])
    target = _cat(acc["tgt_batches"])
    tie_mask = target.abs() >= float(sign_tie_abs)
    report["sign_tie_abs"] = float(sign_tie_abs)
    report["sign_cells"] = int(tie_mask.sum().item())
    report["sign_accuracy"] = (
        None
        if not bool(tie_mask.any())
        else float(
            (torch.sign(pred[tie_mask]) == torch.sign(target[tie_mask]))
            .to(dtype=torch.float32)
            .mean()
            .item()
        )
    )
    scene_sign_values: List[float] = []
    for scene, scene_report in report.get("per_scene", {}).get("scenes", {}).items():
        scene_acc = acc.get("per_scene", {}).get(scene, {})
        scene_pred = _cat(scene_acc.get("pred_batches", []))
        scene_target = _cat(scene_acc.get("tgt_batches", []))
        scene_tie = scene_target.abs() >= float(sign_tie_abs)
        scene_report["sign_cells"] = int(scene_tie.sum().item())
        scene_report["sign_accuracy"] = (
            None
            if not bool(scene_tie.any())
            else float(
                (torch.sign(scene_pred[scene_tie]) == torch.sign(scene_target[scene_tie]))
                .to(dtype=torch.float32)
                .mean()
                .item()
            )
        )
        if scene_report["sign_accuracy"] is not None:
            scene_sign_values.append(float(scene_report["sign_accuracy"]))
    report["per_scene"]["quantiles"]["sign_accuracy"] = _metric_quantiles(
        scene_sign_values
    )
    return report


def _rank_increment_gate(
    model_rank: Optional[float],
    baselines: Dict[str, Dict[str, Any]],
    *,
    minimum_gain: float = 0.05,
) -> Dict[str, Any]:
    baseline_ranks = {
        str(name): float(metrics["row_rank_acc"])
        for name, metrics in baselines.items()
        if metrics.get("row_rank_acc") is not None
    }
    strongest = max(baseline_ranks, key=baseline_ranks.get) if baseline_ranks else None
    gain = (
        None
        if model_rank is None or strongest is None
        else float(model_rank) - baseline_ranks[strongest]
    )
    return {
        "minimum_gain": float(minimum_gain),
        "strongest_rank_baseline": strongest,
        "strongest_rank_baseline_value": (
            None if strongest is None else baseline_ranks[strongest]
        ),
        "rank_gain_over_strongest_baseline": gain,
        "verdict": (
            "PASS"
            if gain is not None and gain >= float(minimum_gain)
            else "FAIL"
        ),
    }


def evaluate(
    model_path: Path,
    dataset_dir: Path,
    gain_eps: float,
    remain_eps: float,
    disable_path_refinement: bool = False,
    legacy_inputs: bool = False,
    dump_cells: Optional[Path] = None,
    split_seed: int = 0,
    val_ratio: float = 0.2,
    split_by: str = "episode",
    split_eval: str = "all",
    device: str = "cpu",
    semantic_target_overlay_dir: Optional[Path] = None,
    eval_scope: str = EVAL_SCOPE_LEGACY_SPLIT,
    training_scene_list_path: Optional[Path] = None,
    expected_scene_count: Optional[int] = None,
) -> Dict[str, Any]:
    eval_scope = str(eval_scope)
    if eval_scope not in EVAL_SCOPES:
        raise ValueError(
            f"unsupported eval_scope {eval_scope!r}; expected one of {EVAL_SCOPES}"
        )
    if eval_scope in ALL_FILES_EVAL_SCOPES:
        if split_eval != "all":
            raise ValueError(
                f"{eval_scope} forbids train/val subset evaluation; "
                "--split-eval must be all"
            )
        if training_scene_list_path is None:
            raise ValueError(
                f"{eval_scope} requires --training-scene-list so scene "
                "overlap can be audited"
            )
        if (
            eval_scope == EVAL_SCOPE_DIAGNOSTIC_ALL_FILES
            and expected_scene_count is None
        ):
            raise ValueError(
                "diagnostic_all_files requires --expected-scene-count"
            )
    elif training_scene_list_path is not None:
        raise ValueError(
            "--training-scene-list is only valid with "
            "--eval-scope external_all_files"
        )

    all_files = _iter_sample_files(dataset_dir)
    if eval_scope in ALL_FILES_EVAL_SCOPES:
        evaluation_panel = (
            _external_panel_provenance(
                dataset_dir=dataset_dir,
                files=all_files,
                training_scene_list_path=training_scene_list_path,
            )
            if eval_scope == EVAL_SCOPE_EXTERNAL_ALL_FILES
            else _diagnostic_panel_provenance(
                dataset_dir=dataset_dir,
                files=all_files,
                training_scene_list_path=training_scene_list_path,
                expected_scene_count=expected_scene_count,
            )
        )
        train_files: List[Path] = []
        val_files: List[Path] = []
        train_set: set[Path] = set()
        val_set: set[Path] = set()
        split_lookup = {
            path: eval_scope for path in all_files
        }
        files = all_files
    else:
        evaluation_panel = {
            "schema": EVALUATION_PANEL_SCHEMA,
            "scope": EVAL_SCOPE_LEGACY_SPLIT,
        }
        train_files, val_files = split_teacher_files(
            all_files,
            val_ratio=float(val_ratio),
            split_by=str(split_by),
            seed=int(split_seed),
        )
        train_set = set(train_files)
        val_set = set(val_files)
        split_lookup = {path: "train" for path in train_files}
        split_lookup.update({path: "val" for path in val_files})
        if split_eval == "train":
            files = train_files
        elif split_eval == "val":
            files = val_files
        elif split_eval == "all":
            files = all_files
        else:
            raise ValueError(f"invalid split_eval: {split_eval}")
        evaluation_panel.update(
            {
                "selected_split": str(split_eval),
                "selected_file_count": len(files),
                "content_sha256_schema": (
                    TEACHER_FILE_CONTENT_PANEL_HASH_SCHEMA
                ),
                "selected_files_content_sha256": teacher_file_panel_sha256(
                    files,
                    dataset_dir=dataset_dir.expanduser().resolve(),
                ),
                "all_files_content_sha256": teacher_file_panel_sha256(
                    all_files,
                    dataset_dir=dataset_dir.expanduser().resolve(),
                ),
                "split_seed": int(split_seed),
                "split_by": str(split_by),
                "val_ratio": float(val_ratio),
            }
        )

    selected_files = set(files)
    inference_files = all_files if dump_cells is not None else files
    model, config = _load_model(model_path, disable_path_refinement=disable_path_refinement)
    requested_device = torch.device(str(device))
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested but torch.cuda.is_available() is false")
    if hasattr(model, "to"):
        model = model.to(requested_device)
    elif requested_device.type != "cpu":
        raise TypeError("evaluation model does not support device transfer")
    cost_residual_active = "travel_cost_residual" in set(
        getattr(model, "active_aux_heads", ())
    )
    configured_travel_target_mode = travel_cost_target_mode(config)
    configured_comm_target_mode = communication_risk_target_mode(config)
    physical_switch_active = "physical_switch" in set(
        getattr(model, "active_aux_heads", ())
    )
    physical_switch_risk_rank_min_diff = (
        _physical_switch_risk_rank_min_diff(config)
    )
    head_accumulators = {
        "future_coverage_gain": _new_head_accumulator("delta_frontier_opportunity", "future_coverage_gain"),
        "future_executed_path_length": _new_head_accumulator(
            "future_executed_path_length",
            "future_executed_path_length",
            rank_min_diff=0.05 if cost_residual_active else 1.0e-8,
        ),
        "remaining_distance": _new_head_accumulator("remaining_distance", "remaining_distance"),
        "comm_risk": _new_head_accumulator(
            "comm_risk", "comm_labels.comm_risk", rank_min_diff=0.02
        ),
        "switch_risk": _new_head_accumulator("sigmoid(switch_regret)", "switch_risk_ij"),
    }
    switch_advantage_accumulators = {
        "model": _new_head_accumulator(
            "switch_advantage * scale", "switch_value_ij_minus_keep_value_i"
        ),
        "zero": _new_head_accumulator(
            "zero", "switch_value_ij_minus_keep_value_i"
        ),
        "row_mean": _new_head_accumulator(
            "masked target row mean", "switch_value_ij_minus_keep_value_i"
        ),
        "score_difference": _new_head_accumulator(
            "score_ij - score_i_locked", "switch_value_ij_minus_keep_value_i"
        ),
    }
    physical_switch_component_accumulators = {
        name: _new_head_accumulator(
            f"physical_switch_{name}",
            name,
            rank_min_diff=float(PHYSICAL_SWITCH_ADVERSE_THRESHOLDS[name]),
        )
        for name in PHYSICAL_SWITCH_COMPONENTS
    }
    physical_switch_risk_accumulator = _new_head_accumulator(
        "physical_switch_risk",
        physical_switch_contract(config)["risk_unit"],
        rank_min_diff=physical_switch_risk_rank_min_diff,
    )
    physical_switch_risk_strata = {
        "public_keep": _new_head_accumulator(
            "physical_switch_risk_public_keep",
            physical_switch_contract(config)["risk_unit"],
            rank_min_diff=physical_switch_risk_rank_min_diff,
        ),
        "private_keep": _new_head_accumulator(
            "physical_switch_risk_private_keep",
            physical_switch_contract(config)["risk_unit"],
            rank_min_diff=physical_switch_risk_rank_min_diff,
        ),
    }
    physical_switch_representability_counts: Dict[str, int] = {}
    physical_switch_private_keep_scenes: set[str] = set()
    physical_switch_risk_baselines = {
        "astar_cost_delta": _new_head_accumulator(
            "candidate_astar_minus_keep_astar",
            "adverse_component_fraction",
            rank_min_diff=physical_switch_risk_rank_min_diff,
        ),
        "negative_score_delta": _new_head_accumulator(
            "-(score_candidate-score_keep)",
            "adverse_component_fraction",
            rank_min_diff=physical_switch_risk_rank_min_diff,
        ),
        "comm_rule_delta": _new_head_accumulator(
            "candidate_comm_rule_minus_keep_comm_rule",
            "adverse_component_fraction",
            rank_min_diff=physical_switch_risk_rank_min_diff,
        ),
    }
    physical_switch_zero_control_max_abs = 0.0
    advantage_scale = switch_advantage_scale(config)
    head_accumulators["future_coverage_gain"]["notes"].append(
        "backward-compatible key; prediction and label use the configured opportunity target"
    )

    opportunity_pred_batches: List[torch.Tensor] = []
    opportunity_raw_pred_batches: List[torch.Tensor] = []
    opportunity_target_batches: List[torch.Tensor] = []
    opportunity_ratio_target_batches: List[torch.Tensor] = []
    target_valid_prob_batches: List[torch.Tensor] = []
    target_valid_label_batches: List[torch.Tensor] = []
    energy_pred_batches: List[torch.Tensor] = []
    energy_label_batches: List[torch.Tensor] = []
    compute_pred_batches: List[torch.Tensor] = []
    compute_label_batches: List[torch.Tensor] = []
    comm_pred_batches: List[torch.Tensor] = []
    comm_label_batches: List[torch.Tensor] = []
    comm_rule_output_batches: List[torch.Tensor] = []
    comm_rule_stored_batches: List[torch.Tensor] = []
    travel_cost_astar_output_batches: List[torch.Tensor] = []
    travel_cost_astar_stored_batches: List[torch.Tensor] = []
    before_arrival_margin_pred_batches: List[torch.Tensor] = []
    before_arrival_margin_label_batches: List[torch.Tensor] = []
    after_arrival_margin_pred_batches: List[torch.Tensor] = []
    after_arrival_margin_label_batches: List[torch.Tensor] = []
    after_arrival_bucket_logit_batches: List[torch.Tensor] = []
    after_arrival_bucket_label_batches: List[torch.Tensor] = []
    path_data_samples = 0
    opportunity_target_name = str((((config.get("targets") or {}).get("opportunity_target", "auto")) or "auto"))
    opportunity_prediction_name = "delta_frontier_opportunity"
    energy_target_name = str((((config.get("targets") or {}).get("energy_target", "auto")) or "auto"))
    dump_handle: Optional[IO[str]] = None
    dump_writer: Optional[csv.DictWriter] = None
    resolved_dump_path: Optional[Path] = None
    dumped_cells = 0
    evaluated_files: List[Path] = []
    evaluated_sample_scenes: List[str] = []
    if dump_cells is not None:
        resolved_dump_path = Path(dump_cells).expanduser().resolve()
        resolved_dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_handle = resolved_dump_path.open(
            "w", encoding="utf-8", newline=""
        )
        dump_writer = csv.DictWriter(dump_handle, fieldnames=CELL_DUMP_COLUMNS)
        dump_writer.writeheader()

    for path in inference_files:
        sample = torch.load(path, map_location="cpu", weights_only=False)
        if semantic_target_overlay_dir is not None:
            dataset_root = dataset_dir.expanduser().resolve()
            logical_source = Path(path).absolute()
            try:
                source_relative = logical_source.relative_to(dataset_root)
            except ValueError as exc:
                raise ValueError(
                    "evaluation sample is outside dataset_dir"
                ) from exc
            overlay_path = semantic_target_overlay_path(
                semantic_target_overlay_dir,
                dataset_dir=dataset_root,
                source_path=logical_source,
            )
            if not overlay_path.is_file():
                raise FileNotFoundError(
                    f"semantic target overlay is missing: {overlay_path}"
                )
            overlay = torch.load(
                overlay_path, map_location="cpu", weights_only=False
            )
            sample = apply_semantic_target_overlay(
                sample,
                overlay,
                expected_source_relative_path=source_relative,
            )
        scene_id = (
            _external_sample_scene_key(sample)
            if eval_scope in ALL_FILES_EVAL_SCOPES
            else str((sample.get("meta") or {}).get("scene") or path.stem)
        )
        graph_data = sample["graph_data"]
        # Model inputs must match training (teacher_trainer._to_device_history +
        # forward(frontier_mask=None)); the old evaluator dropped the lock
        # sidecars / map_bounds_xy / distance_to_base_norm and masked
        # cross-attention with the LABEL mask, so its head metrics were
        # measured under out-of-training-distribution inputs.
        history = {
            "history_states": sample["history_states"],
            "history_mask": sample["history_mask"],
        }
        world_belief = resolve_world_belief_alias(sample)
        if world_belief is None and _requires_world_belief(model):
            raise ValueError(
                "spatial completion evaluation with g_map>0 requires "
                "visual_world_belief/semantic_belief"
            )
        if world_belief is not None:
            spatial_targets = sample.get("spatial_completion_targets") or {}
            hidden_count = spatial_targets.get("hidden_cell_count")
            if hidden_count is None or sample.get(
                "spatial_patch_anchor_grid"
            ) is None:
                raise ValueError(
                    "world-belief evaluation requires aligned spatial targets "
                    "and anchors"
                )
            history["visual_world_belief"] = world_belief
            history["semantic_belief"] = world_belief
            history["spatial_patch_anchor_grid"] = torch.as_tensor(
                sample["spatial_patch_anchor_grid"], dtype=torch.long
            )
            history["spatial_patch_size"] = int(
                torch.as_tensor(hidden_count).shape[-1]
            )
            history["spatial_patch_resolution_m"] = float(
                (spatial_targets.get("label_provenance") or {}).get(
                    "patch_resolution_m", 0.5
                )
            )
        if sample.get("path_data") is not None:
            history["path_data"] = sample["path_data"]
            if path in selected_files:
                path_data_samples += 1
        if not legacy_inputs:
            for key in ("history_target_xy", "history_target_changed", "history_target_present"):
                if sample.get(key) is not None:
                    history[key] = sample[key]
            if sample.get("map_bounds_xy") is not None:
                history["map_bounds_xy"] = sample["map_bounds_xy"]
            if sample.get("frontier_distance_to_base_norm") is not None:
                history["distance_to_base_norm"] = sample["frontier_distance_to_base_norm"]
            elif sample.get("frontier_distance_to_center_norm") is not None:
                history["distance_to_base_norm"] = sample["frontier_distance_to_center_norm"]
            comm_rule = (sample.get("comm_labels") or {}).get("comm_rule_risk")
            if comm_rule is not None:
                history["comm_rule_risk"] = comm_rule
            for key in (
                "frontier_gain_geometry",
                "comm_path_geometry",
                "gain_path_visibility",
                "gain_path_patch",
                "gain_path_patch_anchor_grid",
                "gain_path_patch_provenance",
                "gain_patch_input_valid",
                "gain_physical_upper_bound_m2",
                "camera_seen_coverage",
                "validated_consequence_expert_levels",
            ):
                if sample.get(key) is not None:
                    history[key] = sample[key]
            gain_provenance = (sample.get("meta") or {}).get(
                "gain_path_patch_provenance"
            )
            if gain_provenance is not None:
                history["gain_path_patch_provenance"] = gain_provenance
        # Physical-upper Gain inputs are part of the decision-time contract,
        # not a legacy/label-only convenience.  Preserve them even when an
        # evaluator is explicitly requested to use legacy feature sidecars.
        if bool(
            (config.get("model") or {}).get(
                "opportunity_physical_upper_bound_enabled", False
            )
        ):
            for key in (
                "frontier_gain_geometry",
                "gain_path_patch",
                "gain_path_patch_anchor_grid",
                "gain_path_patch_provenance",
                "gain_patch_input_valid",
                "gain_physical_upper_bound_m2",
            ):
                if sample.get(key) is not None:
                    history[key] = sample[key]
            gain_provenance = (sample.get("meta") or {}).get(
                "gain_path_patch_provenance"
            )
            if gain_provenance is None:
                raise ValueError(
                    "opportunity_physical_upper_bound_enabled requires "
                    "meta.gain_path_patch_provenance"
                )
            history["gain_path_patch_provenance"] = gain_provenance
        label_mask_value = sample.get("label_mask")
        if label_mask_value is None:
            label_mask_value = sample.get("valid_mask")
        if label_mask_value is None:
            raise KeyError(f"Sample {path} missing label_mask/valid_mask")
        label_mask = torch.as_tensor(label_mask_value, dtype=torch.bool)
        raw_action_mask = sample.get("action_mask")
        if raw_action_mask is None and eval_scope in ALL_FILES_EVAL_SCOPES:
            raise ValueError(
                f"{eval_scope} requires explicit sample.action_mask for every "
                f"sample: {path}"
            )
        action_mask = torch.as_tensor(
            sample["valid_mask"] if raw_action_mask is None else raw_action_mask,
            dtype=torch.bool,
        )
        if tuple(action_mask.shape) != tuple(label_mask.shape):
            raise ValueError("action_mask must align with label_mask")
        valid_cpu = label_mask.cpu()
        analytic_cost = None
        travel_cost_mask = valid_cpu
        travel_target_tensor = _as_float_tensor(
            sample.get("future_executed_path_length")
        )
        comm_target_tensor = _as_float_tensor(
            (sample.get("comm_labels") or {}).get("comm_risk")
        )
        comm_target_mask = valid_cpu
        if cost_residual_active and configured_travel_target_mode == TRAVEL_COST_OVERHEAD_MODE:
            travel_supervision = resolve_travel_cost_supervision(
                sample,
                mode=TRAVEL_COST_OVERHEAD_MODE,
                source=str(path),
            )
            analytic_cost = travel_supervision.analytic_cost_m
            travel_target_tensor = travel_supervision.executed_cost_m
            travel_cost_mask = travel_supervision.measured_mask.cpu()
        elif cost_residual_active:
            analytic_cost = None
        if configured_comm_target_mode == COMM_RISK_K_STEP_MODE:
            comm_supervision = resolve_communication_risk_supervision(
                sample,
                mode=COMM_RISK_K_STEP_MODE,
                source=str(path),
            )
            comm_target_tensor = comm_supervision.risk
            comm_target_mask = comm_supervision.measured_mask.cpu()
        if (cost_residual_active or physical_switch_active) and not (
            cost_residual_active
            and configured_travel_target_mode == TRAVEL_COST_OVERHEAD_MODE
        ):
            analytic_cost, analytic_mask = truncated_belief_astar_cost(sample)
            history[TRAVEL_COST_ASTAR_HISTORY_KEY] = analytic_cost
            if cost_residual_active:
                travel_cost_mask = travel_cost_mask & analytic_mask.cpu()
        elif analytic_cost is not None:
            history[TRAVEL_COST_ASTAR_HISTORY_KEY] = analytic_cost

        model_graph_data = graph_data.to(requested_device)
        model_history = _move_history_to_device(history, requested_device)
        model_frontier_mask = (
            label_mask.to(requested_device) if legacy_inputs else None
        )
        model_decision_valid_mask = torch.as_tensor(
            action_mask,
            dtype=torch.bool,
            device=requested_device,
        )
        model_public_keep_identity = None
        if bool(
            getattr(
                model,
                "physical_switch_explicit_public_keep_identity",
                False,
            )
        ):
            model_public_keep_identity = _public_keep_identity_for_evaluation(
                sample,
                action_mask,
                tolerance_m=float(
                    (config.get("model") or {}).get(
                        "physical_switch_match_tolerance_m", 1.5
                    )
                ),
            )

        with torch.no_grad():
            # label_mask keeps gating METRICS below; it must not gate the
            # model's cross-attention (training uses frontier_mask=None).
            # Masked ScoreHeads still require the environment-valid action
            # mask, which is distinct from label availability and matches the
            # trainer/auditor decision_valid_mask contract.
            out = model(
                model_graph_data,
                history_data=model_history,
                frontier_mask=model_frontier_mask,
                decision_valid_mask=model_decision_valid_mask,
                physical_switch_action_mask=(
                    None
                    if model_public_keep_identity is None
                    else model_public_keep_identity.action_mask.to(
                        requested_device, dtype=torch.bool
                    )
                ),
                public_keep_identity=model_public_keep_identity,
                emit_aux=True,
            )
        if path in selected_files:
            evaluated_files.append(Path(path).expanduser().absolute())
            evaluated_sample_scenes.append(scene_id)

        aux_predictions = out["aux_predictions"]
        if model_public_keep_identity is not None:
            required_echo = {
                "public_keep_index": model_public_keep_identity.public_keep_index,
                "public_same_mask": model_public_keep_identity.public_same_mask,
                "locked_target_present": model_public_keep_identity.locked_target_present,
                "physical_switch_action_mask": model_public_keep_identity.action_mask,
            }
            for echo_key, expected_echo in required_echo.items():
                actual_echo = aux_predictions.get(echo_key)
                if actual_echo is None or not torch.equal(
                    torch.as_tensor(actual_echo).detach().cpu().to(
                        dtype=expected_echo.dtype
                    ),
                    expected_echo,
                ):
                    raise ValueError(
                        f"Physical Switch public identity echo mismatch: {echo_key}"
                    )
            if aux_predictions.get("public_keep_input_contract") != (
                EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT
            ):
                raise ValueError(
                    "Physical Switch public identity input contract echo mismatch"
                )
            if aux_predictions.get("physical_switch_keep_match_contract") != (
                EXPLICIT_KEEP_MATCH_CONTRACT
            ):
                raise ValueError(
                    "Physical Switch keep-match contract echo mismatch"
                )
            if aux_predictions.get("public_keep_identity_schema") != (
                model_public_keep_identity.schema
            ):
                raise ValueError(
                    "Physical Switch public identity schema echo mismatch"
                )
            if dict(aux_predictions.get("public_keep_identity_provenance") or {}) != dict(
                model_public_keep_identity.provenance
            ):
                raise ValueError(
                    "Physical Switch public identity provenance echo mismatch"
                )
        target_name = _resolve_opportunity_target_name(sample, config)
        if aux_predictions.get("delta_frontier_opportunity") is None:
            primary_pred = None
            physical_opportunity_pred = None
            pred_name = "delta_frontier_opportunity (missing)"
        else:
            primary_pred, pred_name = _resolve_opportunity_prediction(aux_predictions, config)
            physical_opportunity_pred = _inverse_opportunity_prediction_for_physical(
                primary_pred,
                config,
            )
        raw_target_tensor = torch.as_tensor(sample[target_name]).detach().cpu().to(dtype=torch.float32)
        action_cpu = action_mask.detach().cpu().to(dtype=torch.bool)
        decision_cpu = model_decision_valid_mask.detach().cpu().to(
            dtype=torch.bool
        )
        target_measured = sample.get(f"{target_name}_mask")
        measurement_cpu = (
            torch.ones_like(valid_cpu)
            if target_measured is None
            else torch.as_tensor(target_measured).cpu().to(dtype=torch.bool)
        )
        opp_valid_cpu = valid_cpu & measurement_cpu

        try:
            advantage_target, advantage_mask = derive_switch_advantage_target(sample)
        except KeyError:
            advantage_target = None
            advantage_mask = torch.zeros_like(valid_cpu)
        advantage_pred_normalized = aux_predictions.get("switch_advantage")
        advantage_pred_normalized = (
            None
            if advantage_pred_normalized is None
            else advantage_pred_normalized.detach().cpu().to(dtype=torch.float32)
        )
        advantage_pred = (
            None
            if advantage_pred_normalized is None
            else advantage_pred_normalized * advantage_scale
        )
        switch_labels = sample.get("switch_regret_labels") or {}
        same_value = switch_labels.get("same_as_locked_target_ij")
        same_as_locked = (
            None
            if same_value is None
            else torch.as_tensor(same_value).detach().cpu().to(dtype=torch.bool)
        )
        zero_baseline = None
        row_mean_baseline = None
        score_difference_baseline = None
        score_difference_mask = advantage_mask
        if advantage_target is not None:
            zero_baseline = torch.zeros_like(advantage_target)
            row_mean_baseline = _masked_row_mean_baseline(
                advantage_target, advantage_mask
            )
            if same_as_locked is not None:
                score_difference_baseline, score_difference_mask = (
                    _score_difference_baseline(
                        out["scores"].detach().cpu(),
                        same_as_locked,
                        advantage_mask,
                    )
                )

        try:
            physical_labels, physical_pair_mask = derive_physical_switch_outcomes(
                sample
            )
        except (KeyError, ValueError):
            physical_labels = None
            physical_pair_mask = torch.zeros_like(valid_cpu)
        physical_required = (
            torch.zeros_like(valid_cpu)
            if physical_labels is None
            else torch.as_tensor(
                physical_labels["switch_required_ij"], dtype=torch.bool
            )
        )
        physical_eval_mask = valid_cpu & physical_pair_mask & physical_required
        physical_risk_target = (
            None
            if physical_labels is None
            else derive_physical_switch_risk(physical_labels, config)
        )
        physical_deltas_pred = aux_predictions.get("physical_switch_deltas")
        physical_deltas_pred = (
            None
            if physical_deltas_pred is None
            else physical_deltas_pred.detach().cpu().to(dtype=torch.float32)
        )
        physical_risk_pred = aux_predictions.get("physical_switch_risk")
        physical_risk_pred = (
            None
            if physical_risk_pred is None
            else physical_risk_pred.detach().cpu().to(dtype=torch.float32)
        )
        physical_forward_available = aux_predictions.get(
            "physical_switch_available_mask"
        )
        physical_forward_available = (
            None
            if physical_forward_available is None
            else physical_forward_available.detach().cpu().to(dtype=torch.bool)
        )
        physical_forward_required = aux_predictions.get(
            "physical_switch_required_mask"
        )
        physical_forward_required = (
            None
            if physical_forward_required is None
            else physical_forward_required.detach().cpu().to(dtype=torch.bool)
        )
        physical_representability = (
            None
            if physical_labels is None
            else _physical_switch_representability_masks(
                physical_labels,
                physical_eval_mask,
                action_cpu,
                physical_forward_available,
                physical_forward_required,
            )
        )
        physical_adverse_probabilities = aux_predictions.get(
            "physical_switch_adverse_probabilities"
        )
        physical_adverse_probabilities = (
            None
            if physical_adverse_probabilities is None
            else physical_adverse_probabilities.detach()
            .cpu()
            .to(dtype=torch.float32)
        )
        physical_score_risk_baseline = None
        physical_astar_risk_baseline = None
        physical_comm_risk_baseline = None
        physical_score_baseline_mask = physical_eval_mask
        physical_astar_baseline_mask = physical_eval_mask
        physical_comm_baseline_mask = physical_eval_mask
        if physical_labels is not None:
            physical_same = torch.as_tensor(
                physical_labels["same_as_locked_target_ij"], dtype=torch.bool
            )
            # The keep cell is needed to form every diagnostic difference,
            # even though it is excluded from switch-only evaluation.  Using
            # ``physical_eval_mask`` here removed that keep cell first and
            # made all physical risk baselines empty.
            physical_lock_lookup_mask = valid_cpu & physical_pair_mask
            score_delta, score_mask = _score_difference_baseline(
                out["scores"].detach().cpu(),
                physical_same,
                physical_lock_lookup_mask,
            )
            physical_score_risk_baseline = -score_delta
            physical_score_baseline_mask = physical_eval_mask & score_mask
            if analytic_cost is not None:
                physical_astar_risk_baseline, astar_mask = (
                    _score_difference_baseline(
                        analytic_cost.detach().cpu(),
                        physical_same,
                        physical_lock_lookup_mask,
                    )
                )
                physical_astar_baseline_mask = physical_eval_mask & astar_mask
            comm_rule_value = (sample.get("comm_labels") or {}).get(
                "comm_rule_risk"
            )
            if comm_rule_value is not None:
                physical_comm_risk_baseline, comm_mask = (
                    _score_difference_baseline(
                        torch.as_tensor(comm_rule_value, dtype=torch.float32),
                        physical_same,
                        physical_lock_lookup_mask,
                    )
                )
                physical_comm_baseline_mask = physical_eval_mask & comm_mask
            if physical_deltas_pred is not None and bool(physical_same.any()):
                physical_switch_zero_control_max_abs = max(
                    physical_switch_zero_control_max_abs,
                    float(physical_deltas_pred[physical_same].abs().max().item()),
                )

        if dump_writer is not None:
            pocket_key = "target_local_pocket_area_m2"
            distance = _robot_frontier_distance_norm(graph_data, tuple(raw_target_tensor.shape))
            dumped_cells += _write_cell_dump_rows(
                dump_writer,
                path=path,
                scene=scene_id,
                split=split_lookup[path],
                prediction=(
                    None
                    if physical_opportunity_pred is None
                    else physical_opportunity_pred.detach().cpu().to(dtype=torch.float32)
                ),
                label=raw_target_tensor,
                valid_mask=valid_cpu,
                measurement_mask=measurement_cpu,
                pocket_area=(
                    None
                    if sample.get(pocket_key) is None
                    else torch.as_tensor(sample[pocket_key])
                    .detach()
                    .cpu()
                    .to(dtype=torch.float32)
                ),
                distance=distance,
                switch_cells={
                    "action_mask": action_cpu,
                    "decision_mask": decision_cpu,
                    "travel_cost_prediction": (
                        None
                        if aux_predictions.get("future_executed_path_length") is None
                        else aux_predictions["future_executed_path_length"]
                        .detach()
                        .cpu()
                        .to(dtype=torch.float32)
                    ),
                    "travel_cost_label": travel_target_tensor,
                    "travel_cost_mask": travel_cost_mask,
                    "switch_advantage_prediction_normalized": advantage_pred_normalized,
                    "switch_advantage_prediction": advantage_pred,
                    "switch_advantage_label": advantage_target,
                    "switch_advantage_mask": advantage_mask,
                    "same_as_locked_target": same_as_locked,
                    "switch_advantage_zero_baseline": zero_baseline,
                    "switch_advantage_row_mean_baseline": row_mean_baseline,
                    "switch_advantage_score_difference_baseline": score_difference_baseline,
                    "comm_prediction": (
                        None
                        if aux_predictions.get("comm_risk") is None
                        else aux_predictions["comm_risk"]
                        .detach()
                        .cpu()
                        .to(dtype=torch.float32)
                    ),
                    "comm_label": comm_target_tensor,
                    "comm_mask": comm_target_mask,
                    "comm_rule": _as_float_tensor(
                        (sample.get("comm_labels") or {}).get("comm_rule_risk")
                    ),
                    "physical_switch_risk_prediction": physical_risk_pred,
                    "physical_switch_risk_label": physical_risk_target,
                    "physical_switch_risk_mask": physical_eval_mask,
                    "physical_switch_forward_available": (
                        physical_forward_available
                    ),
                    "physical_switch_forward_required": (
                        physical_forward_required
                    ),
                    "physical_switch_label_same_as_locked": (
                        None
                        if physical_representability is None
                        else physical_representability["label_same"]
                    ),
                    "physical_switch_forward_same_as_locked": (
                        None
                        if physical_representability is None
                        else physical_representability["forward_same"]
                    ),
                    "physical_switch_supervised_unrepresentable": (
                        None
                        if physical_representability is None
                        else physical_representability[
                            "supervised_unrepresentable"
                        ]
                    ),
                    "physical_switch_locked_target_valid": (
                        None
                        if physical_representability is None
                        else (
                            physical_representability["public_rows"]
                            | physical_representability["private_rows"]
                        )
                        .unsqueeze(1)
                        .expand_as(physical_eval_mask)
                    ),
                    "physical_switch_private_keep_row": (
                        None
                        if physical_representability is None
                        else physical_representability["private_rows"]
                        .unsqueeze(1)
                        .expand_as(physical_eval_mask)
                    ),
                    "physical_switch_negative_score_delta": physical_score_risk_baseline,
                    "physical_switch_astar_cost_delta": physical_astar_risk_baseline,
                    "physical_switch_comm_rule_delta": physical_comm_risk_baseline,
                    **{
                        f"physical_switch_{name}_prediction": (
                            None
                            if physical_deltas_pred is None
                            else physical_deltas_pred[..., index]
                        )
                        for index, name in enumerate(PHYSICAL_SWITCH_COMPONENTS)
                    },
                    **{
                        f"physical_switch_{name}_label": (
                            None
                            if physical_labels is None
                            else torch.as_tensor(
                                physical_labels[name], dtype=torch.float32
                            )
                        )
                        for name in PHYSICAL_SWITCH_COMPONENTS
                    },
                    **{
                        f"physical_switch_{name}_adverse_probability": (
                            None
                            if physical_adverse_probabilities is None
                            else physical_adverse_probabilities[..., index]
                        )
                        for index, name in enumerate(PHYSICAL_SWITCH_COMPONENTS)
                    },
                },
            )

        if path not in selected_files:
            continue

        if physical_representability is not None:
            summary = physical_representability["summary"]
            physical_switch_representability_counts["samples"] = (
                physical_switch_representability_counts.get("samples", 0) + 1
            )
            physical_switch_representability_counts[
                "forward_available_missing_samples"
            ] = physical_switch_representability_counts.get(
                "forward_available_missing_samples", 0
            ) + int(not bool(summary["forward_available_present"]))
            physical_switch_representability_counts[
                "forward_required_missing_samples"
            ] = physical_switch_representability_counts.get(
                "forward_required_missing_samples", 0
            ) + int(not bool(summary["forward_required_present"]))
            for key, value in summary.items():
                if isinstance(value, bool) or value is None:
                    continue
                physical_switch_representability_counts[key] = (
                    physical_switch_representability_counts.get(key, 0)
                    + int(value)
                )
            if int(summary["private_keep_supervised_cells"]) > 0:
                physical_switch_private_keep_scenes.add(scene_id)
            _append_head_sample(
                physical_switch_risk_strata["public_keep"],
                physical_risk_pred,
                physical_risk_target,
                physical_representability["public_cells"],
                scene=scene_id,
            )
            _append_head_sample(
                physical_switch_risk_strata["private_keep"],
                physical_risk_pred,
                physical_risk_target,
                physical_representability["private_cells"],
                scene=scene_id,
            )

        opportunity_target_name = target_name
        opportunity_prediction_name = pred_name
        head_accumulators["future_coverage_gain"]["prediction_name"] = (
            f"inverse_transform({pred_name})"
        )
        head_accumulators["future_coverage_gain"]["target_name"] = target_name

        target_tensor = _transform_opportunity_target_for_eval(raw_target_tensor, config)
        _append_head_sample(
            head_accumulators["future_coverage_gain"],
            (
                None
                if physical_opportunity_pred is None
                else physical_opportunity_pred.detach().cpu()
            ),
            raw_target_tensor,
            opp_valid_cpu,
            scene=scene_id,
        )
        _append_head_sample(
            switch_advantage_accumulators["model"],
            advantage_pred,
            advantage_target,
            advantage_mask,
            scene=scene_id,
        )
        _append_head_sample(
            switch_advantage_accumulators["zero"],
            zero_baseline,
            advantage_target,
            advantage_mask,
            scene=scene_id,
        )
        _append_head_sample(
            switch_advantage_accumulators["row_mean"],
            row_mean_baseline,
            advantage_target,
            advantage_mask,
            scene=scene_id,
        )
        _append_head_sample(
            switch_advantage_accumulators["score_difference"],
            score_difference_baseline,
            advantage_target,
            score_difference_mask,
            scene=scene_id,
        )
        for component_index, component_name in enumerate(
            PHYSICAL_SWITCH_COMPONENTS
        ):
            _append_head_sample(
                physical_switch_component_accumulators[component_name],
                (
                    None
                    if physical_deltas_pred is None
                    else physical_deltas_pred[..., component_index]
                ),
                (
                    None
                    if physical_labels is None
                    else torch.as_tensor(
                        physical_labels[component_name], dtype=torch.float32
                    )
                ),
                physical_eval_mask,
                scene=scene_id,
            )
        _append_head_sample(
            physical_switch_risk_accumulator,
            physical_risk_pred,
            physical_risk_target,
            physical_eval_mask,
            scene=scene_id,
        )
        _append_head_sample(
            physical_switch_risk_baselines["astar_cost_delta"],
            physical_astar_risk_baseline,
            physical_risk_target,
            physical_astar_baseline_mask,
            scene=scene_id,
        )
        _append_head_sample(
            physical_switch_risk_baselines["negative_score_delta"],
            physical_score_risk_baseline,
            physical_risk_target,
            physical_score_baseline_mask,
            scene=scene_id,
        )
        _append_head_sample(
            physical_switch_risk_baselines["comm_rule_delta"],
            physical_comm_risk_baseline,
            physical_risk_target,
            physical_comm_baseline_mask,
            scene=scene_id,
        )
        _append_head_sample(
            head_accumulators["future_executed_path_length"],
            aux_predictions.get("future_executed_path_length"),
            travel_target_tensor,
            travel_cost_mask,
            scene=scene_id,
        )
        if (
            cost_residual_active
            and aux_predictions.get("travel_cost_astar_m") is not None
            and analytic_cost is not None
        ):
            travel_cost_astar_output_batches.append(
                aux_predictions["travel_cost_astar_m"]
                .detach()
                .cpu()[travel_cost_mask]
                .to(dtype=torch.float32)
            )
            travel_cost_astar_stored_batches.append(
                analytic_cost.cpu()[travel_cost_mask].to(dtype=torch.float32)
            )
        _append_head_sample(
            head_accumulators["remaining_distance"],
            aux_predictions.get("remaining_distance", aux_predictions.get("remaining_distance_if_not_cleared")),
            _as_float_tensor(sample.get("remaining_distance")),
            valid_cpu,
            scene=scene_id,
        )
        switch_risk_label = sample.get("switch_risk_ij")
        switch_pred = aux_predictions.get("switch_regret")
        _append_head_sample(
            head_accumulators["switch_risk"],
            torch.sigmoid(switch_pred.detach().cpu()) if switch_pred is not None else None,
            _as_float_tensor(switch_risk_label),
            valid_cpu,
            scene=scene_id,
        )
        # Per-cell measurement mask for the configured target (e.g.
        # target_local_unknown_to_known_gain_mask): unmeasured cells must
        # not enter the opportunity metrics.
        if primary_pred is not None:
            opportunity_pred_batches.append(primary_pred.detach().cpu()[opp_valid_cpu].to(dtype=torch.float32))
            opportunity_raw_pred_batches.append(
                aux_predictions.get("delta_frontier_opportunity_raw", aux_predictions["delta_frontier_opportunity"]).detach().cpu()[opp_valid_cpu].to(dtype=torch.float32)
            )
            opportunity_target_batches.append(target_tensor[opp_valid_cpu])
            if "future_frontier_cluster_count_delta_ratio" in sample:
                opportunity_ratio_target_batches.append(sample["future_frontier_cluster_count_delta_ratio"].detach().cpu()[opp_valid_cpu].to(dtype=torch.float32))

        outcome = sample["target_region_outcome"].detach().cpu()
        target_valid_pred = aux_predictions.get("target_frontier_valid_t1")
        if target_valid_pred is not None:
            target_valid_label_batches.append((outcome == 0)[valid_cpu])
            target_valid_prob_batches.append(torch.sigmoid(target_valid_pred.detach().cpu())[valid_cpu])

        resource_labels = sample.get("resource_labels") or {}
        comm_labels = sample.get("comm_labels") or {}
        energy_pred = aux_predictions.get("energy_used_wh")
        if energy_pred is not None:
            energy_pred_batches.append(energy_pred.detach().cpu()[valid_cpu].to(dtype=torch.float32))
            energy_target_name = _resolve_energy_target_name(sample, config)
            if energy_target_name == "nominal_motion_energy_wh" and energy_target_name not in resource_labels:
                energy_target_tensor = sample["future_executed_path_length"]
            else:
                energy_target_tensor = resource_labels[energy_target_name]
            energy_label_batches.append(torch.as_tensor(energy_target_tensor, dtype=torch.float32)[valid_cpu])
        compute_pred = aux_predictions.get("compute_delay_ms")
        if compute_pred is not None:
            compute_pred_batches.append(compute_pred.detach().cpu()[valid_cpu].to(dtype=torch.float32))
            compute_label_batches.append(torch.as_tensor(resource_labels.get("compute_cost", torch.zeros_like(target_tensor)), dtype=torch.float32)[valid_cpu])
        comm_metric_mask = comm_target_mask
        _append_head_sample(
            head_accumulators["comm_risk"],
            aux_predictions.get("comm_risk"),
            comm_target_tensor,
            comm_metric_mask,
            scene=scene_id,
        )
        if (
            "comm_risk" in comm_labels
            and comm_target_tensor is not None
            and aux_predictions.get("comm_risk") is not None
        ):
            comm_pred_batches.append(aux_predictions["comm_risk"].detach().cpu()[comm_metric_mask].to(dtype=torch.float32))
            comm_label_batches.append(comm_target_tensor[comm_metric_mask])
        if (
            "comm_rule_risk" in comm_labels
            and aux_predictions.get("comm_risk_rule") is not None
            and comm_metric_mask is not None
        ):
            comm_rule_output_batches.append(
                aux_predictions["comm_risk_rule"].detach().cpu()[comm_metric_mask].to(dtype=torch.float32)
            )
            comm_rule_stored_batches.append(
                torch.as_tensor(comm_labels["comm_rule_risk"], dtype=torch.float32)[comm_metric_mask]
            )
        after_arrival_scale = _after_arrival_margin_scale(config)
        before_pred = aux_predictions.get("better_frontier_before_arrival_margin_k")
        if "better_frontier_before_arrival_margin_k" in sample and before_pred is not None:
            before_arrival_margin_pred_batches.append(before_pred.detach().cpu()[valid_cpu].to(dtype=torch.float32))
            before_arrival_margin_label_batches.append(torch.as_tensor(sample["better_frontier_before_arrival_margin_k"], dtype=torch.float32)[valid_cpu])
        after_pred = aux_predictions.get("better_frontier_after_arrival_margin_k")
        if "better_frontier_after_arrival_margin_k" in sample and after_pred is not None:
            after_arrival_margin_pred_batches.append((after_pred.detach().cpu()[valid_cpu].to(dtype=torch.float32)) * after_arrival_scale)
            after_arrival_margin_label_batches.append(torch.as_tensor(sample["better_frontier_after_arrival_margin_k"], dtype=torch.float32)[valid_cpu])
            bucket_logits = aux_predictions.get("after_arrival_better_bucket_k_logits")
            if bucket_logits is not None:
                after_arrival_bucket_logit_batches.append(bucket_logits.detach().cpu()[valid_cpu].to(dtype=torch.float32))
                after_arrival_bucket_label_batches.append(_after_arrival_bucket_indices(torch.as_tensor(sample["better_frontier_after_arrival_margin_k"], dtype=torch.float32)[valid_cpu]))
    if dump_handle is not None:
        dump_handle.close()

    if eval_scope in ALL_FILES_EVAL_SCOPES:
        dataset_root = dataset_dir.expanduser().resolve()
        evaluated_relative_files = [
            path.relative_to(dataset_root).as_posix()
            for path in evaluated_files
        ]
        if evaluated_relative_files != evaluation_panel["relative_files"]:
            raise RuntimeError(
                "external_all_files did not evaluate every discovered file "
                "exactly once and in panel order"
            )
        if evaluated_sample_scenes != evaluation_panel["sample_scenes"]:
            raise RuntimeError(
                "external_all_files evaluated scene sequence differs from the "
                "content-bound panel"
            )
        evaluation_panel = dict(evaluation_panel)
        evaluation_panel["evaluated_sample_count"] = len(evaluated_files)
        evaluation_panel["evaluated_scene_count"] = len(
            set(evaluated_sample_scenes)
        )
    else:
        if len(evaluated_files) != int(
            evaluation_panel["selected_file_count"]
        ):
            raise RuntimeError(
                "legacy split did not evaluate every content-bound selected file"
            )
        evaluation_panel = dict(evaluation_panel)
        evaluation_panel["evaluated_sample_count"] = len(evaluated_files)
        evaluation_panel["evaluated_scene_count"] = len(
            set(evaluated_sample_scenes)
        )
        evaluation_panel["evaluated_scenes"] = sorted(
            set(evaluated_sample_scenes)
        )

    report: Dict[str, Any] = {}
    for head_name in (
        "future_coverage_gain",
        "future_executed_path_length",
        "remaining_distance",
        "comm_risk",
        "switch_risk",
    ):
        report[head_name] = _finalize_head_report(head_accumulators[head_name])
    if cost_residual_active:
        travel_report = report["future_executed_path_length"]
        if configured_travel_target_mode == TRAVEL_COST_OVERHEAD_MODE:
            travel_report["prediction_name"] = (
                "decision_time_belief_astar_m + travel_cost_residual_m"
            )
            travel_report["analytic_contract"] = (
                "executed_cost_m = decision_time_belief_astar_m + delta_cost"
            )
            travel_report["target_schema"] = (
                "travel_cost.executed_overhead_residual.v1"
            )
        else:
            travel_report["prediction_name"] = (
                "truncated_belief_astar_m + travel_cost_residual_m"
            )
            travel_report["analytic_contract"] = (
                "executed_path_length = truncated_server_belief_astar + delta_cost"
            )
        try:
            gate_a = analyze_cost_labels(
                dataset_dir,
                val_ratio=float(val_ratio),
                split_by=str(split_by),
                split_seed=int(split_seed),
            )["gate_a"]
            cost_gate = gate_a["cost_residual_feasibility"]
        except (KeyError, ValueError) as exc:
            travel_report["baseline_note"] = (
                f"Gate A cost baselines unavailable: {exc}"
            )
        else:
            travel_report["gate_a_verdict"] = gate_a["verdict"]
            travel_report["gate_a_verdict_basis"] = gate_a["verdict_basis"]
            travel_report["gate_a_failures"] = gate_a["failures"]
            travel_report["baselines"] = cost_gate["baselines_held_out"]
            increment_gate = _rank_increment_gate(
                travel_report.get("row_rank_acc"),
                cost_gate["baselines_held_out"],
            )
            travel_report["increment_gate"] = increment_gate
            travel_report["rank_gain_over_strongest_baseline"] = increment_gate[
                "rank_gain_over_strongest_baseline"
            ]
        if travel_cost_astar_output_batches and travel_cost_astar_stored_batches:
            astar_output = _cat(travel_cost_astar_output_batches)
            astar_stored = _cat(travel_cost_astar_stored_batches)
            travel_report["astar_alignment_max_abs_m"] = float(
                (astar_output - astar_stored).abs().max().item()
            )
        report["travel_cost"] = travel_report
    model_advantage_report = _finalize_switch_advantage_report(
        switch_advantage_accumulators["model"]
    )
    baseline_advantage_reports = {
        name: _finalize_switch_advantage_report(accumulator)
        for name, accumulator in switch_advantage_accumulators.items()
        if name != "model"
    }
    baseline_rank = {
        name: float(metrics["within_row_rank_acc"])
        for name, metrics in baseline_advantage_reports.items()
        if metrics.get("within_row_rank_acc") is not None
    }
    baseline_sign = {
        name: float(metrics["sign_accuracy"])
        for name, metrics in baseline_advantage_reports.items()
        if metrics.get("sign_accuracy") is not None
    }
    strongest_rank_name = max(baseline_rank, key=baseline_rank.get) if baseline_rank else None
    strongest_sign_name = max(baseline_sign, key=baseline_sign.get) if baseline_sign else None
    model_rank = model_advantage_report.get("within_row_rank_acc")
    model_sign = model_advantage_report.get("sign_accuracy")
    rank_gain = (
        None
        if model_rank is None or strongest_rank_name is None
        else float(model_rank) - baseline_rank[strongest_rank_name]
    )
    sign_gain = (
        None
        if model_sign is None or strongest_sign_name is None
        else float(model_sign) - baseline_sign[strongest_sign_name]
    )
    minimum_increment = 0.05
    increment_pass = (
        (rank_gain is not None and rank_gain >= minimum_increment)
        or (sign_gain is not None and sign_gain >= minimum_increment)
    )
    report["switch_advantage"] = {
        "target_name": "switch_value_ij_minus_keep_value_i",
        "signed": True,
        "margin_excluded": True,
        "scale": float(advantage_scale),
        "prediction_units": "raw_teacher_score_after_multiplying_normalized_head_by_scale",
        "model": model_advantage_report,
        "baselines": baseline_advantage_reports,
        "increment_gate": {
            "minimum_gain": minimum_increment,
            "strongest_rank_baseline": strongest_rank_name,
            "strongest_rank_baseline_value": (
                None if strongest_rank_name is None else baseline_rank[strongest_rank_name]
            ),
            "rank_gain_over_strongest_baseline": rank_gain,
            "strongest_sign_baseline": strongest_sign_name,
            "strongest_sign_baseline_value": (
                None if strongest_sign_name is None else baseline_sign[strongest_sign_name]
            ),
            "sign_gain_over_strongest_baseline": sign_gain,
            "verdict": "PASS" if increment_pass else "FAIL",
        },
    }
    physical_component_reports = {
        name: _finalize_switch_advantage_report(
            accumulator,
            sign_tie_abs=float(PHYSICAL_SWITCH_ADVERSE_THRESHOLDS[name]),
        )
        for name, accumulator in physical_switch_component_accumulators.items()
    }
    physical_risk_report = _finalize_head_report(
        physical_switch_risk_accumulator
    )
    physical_risk_strata_reports = {
        name: _finalize_head_report(accumulator)
        for name, accumulator in physical_switch_risk_strata.items()
    }
    representability_samples = int(
        physical_switch_representability_counts.get("samples", 0)
    )
    representability_missing = int(
        physical_switch_representability_counts.get(
            "forward_available_missing_samples", 0
        )
        + physical_switch_representability_counts.get(
            "forward_required_missing_samples", 0
        )
    )
    representability_mismatches = sum(
        int(physical_switch_representability_counts.get(key, 0))
        for key in (
            "label_same_multiple_rows",
            "label_same_outside_action_cells",
            "forward_available_mismatch_cells",
            "forward_required_mismatch_cells",
            "forward_same_mismatch_cells",
            "forward_same_multiple_rows",
            "forward_same_outside_action_cells",
            "private_keep_forward_active_cells",
        )
    )
    representability_private_cells = int(
        physical_switch_representability_counts.get(
            "private_keep_supervised_cells", 0
        )
    )
    representability_unrepresentable_cells = int(
        physical_switch_representability_counts.get(
            "supervised_unrepresentable_cells", 0
        )
    )
    if representability_samples <= 0:
        representability_verdict = "NOT_EVALUABLE"
    elif representability_missing > 0 or representability_mismatches > 0:
        representability_verdict = "FAIL_FORWARD_CONTRACT"
    elif representability_private_cells > 0:
        representability_verdict = "FAIL_PRIVATE_KEEP_UNREPRESENTABLE"
    elif representability_unrepresentable_cells > 0:
        representability_verdict = "FAIL_UNREPRESENTABLE_SUPERVISION"
    else:
        representability_verdict = "PASS"
    physical_baseline_reports = {
        name: _finalize_head_report(accumulator)
        for name, accumulator in physical_switch_risk_baselines.items()
    }
    physical_baseline_ranks = {
        name: float(metrics["row_rank_acc"])
        for name, metrics in physical_baseline_reports.items()
        if metrics.get("row_rank_acc") is not None
    }
    physical_strongest_name = (
        max(physical_baseline_ranks, key=physical_baseline_ranks.get)
        if physical_baseline_ranks
        else None
    )
    physical_model_rank = physical_risk_report.get("row_rank_acc")
    physical_rank_gain = (
        None
        if physical_model_rank is None or physical_strongest_name is None
        else float(physical_model_rank)
        - physical_baseline_ranks[physical_strongest_name]
    )
    report["physical_switch"] = {
        "contract": physical_switch_contract(config),
        "teacher_scores_used": False,
        "model_risk": physical_risk_report,
        "risk_by_keep_representability": physical_risk_strata_reports,
        "keep_representability": {
            "schema": SWITCH_REPRESENTABILITY_SCHEMA,
            "counts": dict(
                sorted(physical_switch_representability_counts.items())
            ),
            "private_keep_supervised_scenes": sorted(
                physical_switch_private_keep_scenes
            ),
            "required_forward_relation": (
                "on the explicit action set: forward_available equals "
                "locked-and-public-keep support; forward_required equals "
                "forward_available and not label_same; inferred forward_same "
                "equals the unique label_same cell"
            ),
            "current_public_column_head_requires_zero_private_supervision": True,
            "verdict": representability_verdict,
            "paper_claim_eligible": representability_verdict == "PASS",
        },
        "components": physical_component_reports,
        "risk_baselines": physical_baseline_reports,
        "same_as_locked_zero_control_max_abs": float(
            physical_switch_zero_control_max_abs
        ),
        "increment_gate": {
            "minimum_gain": 0.05,
            "strongest_diagnostic_baseline": physical_strongest_name,
            "strongest_diagnostic_rank_acc": (
                None
                if physical_strongest_name is None
                else physical_baseline_ranks[physical_strongest_name]
            ),
            "rank_gain_over_strongest_baseline": physical_rank_gain,
            "verdict": (
                "PASS"
                if physical_rank_gain is not None and physical_rank_gain >= 0.05
                else "FAIL"
            ),
        },
    }
    report["comm_risk"]["target_schema"] = (
        "communication_risk.k_step_mean_residual.v1"
        if configured_comm_target_mode == COMM_RISK_K_STEP_MODE
        else "legacy_endpoint"
    )
    if (
        configured_comm_target_mode != COMM_RISK_K_STEP_MODE
        and float(report["comm_risk"].get("tgt_std", 0.0)) <= 1.0e-8
    ):
        note = "labels are constant stub in v1/v2/v3; real eval needs v4"
        existing = report["comm_risk"].get("note")
        report["comm_risk"]["note"] = note if not existing else f"{existing}; {note}"
    missing_keys = list(getattr(model, "_checkpoint_missing_keys", []))
    if any("remaining_distance" in key for key in missing_keys):
        note = "checkpoint lacks remaining_distance head weights; newly exported head is randomly initialized"
        existing = report["remaining_distance"].get("note")
        report["remaining_distance"]["note"] = note if not existing else f"{existing}; {note}"

    opportunity_pred = _cat(opportunity_pred_batches)
    opportunity_raw_pred = _cat(opportunity_raw_pred_batches)
    opportunity_tgt = _cat(opportunity_target_batches)
    report["delta_frontier_opportunity"] = {
        **_regression_report(opportunity_pred, opportunity_tgt),
        "target_name": opportunity_target_name,
        "prediction_name": opportunity_prediction_name,
        "opportunity_mode": str((((config.get("loss") or {}).get("opportunity_mode", "hurdle")) or "hurdle")),
    }
    report["delta_frontier_opportunity_raw"] = {
        **_regression_report(opportunity_raw_pred, opportunity_tgt),
        "target_name": opportunity_target_name,
        "prediction_name": "delta_frontier_opportunity_raw",
    }
    if opportunity_ratio_target_batches:
        ratio_tgt = _cat(opportunity_ratio_target_batches)
        report["future_frontier_cluster_count_delta_ratio_label"] = {
            "count": float(ratio_tgt.numel()),
            "mean": float(ratio_tgt.mean().item()) if ratio_tgt.numel() else 0.0,
            "std": float(ratio_tgt.std(unbiased=False).item()) if ratio_tgt.numel() else 0.0,
            "zero_rate": float((ratio_tgt.abs() <= 1.0e-8).float().mean().item()) if ratio_tgt.numel() else 0.0,
        }

    valid_prob = _cat(target_valid_prob_batches)
    valid_label = _cat(target_valid_label_batches).to(dtype=torch.bool)
    report["target_frontier_valid_t1"] = binary_classification_metrics(valid_prob, valid_label) if valid_prob.numel() else {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "pred_positive_rate": 0.0,
        "target_positive_rate": 0.0,
    }

    report["energy_used_wh"] = {
        **_regression_report(_cat(energy_pred_batches), _cat(energy_label_batches)),
        "target_name": energy_target_name,
    }
    report["compute_delay_ms"] = _regression_report(_cat(compute_pred_batches), _cat(compute_label_batches))
    if comm_pred_batches:
        legacy_comm_report = _regression_report(_cat(comm_pred_batches), _cat(comm_label_batches))
        for key, value in legacy_comm_report.items():
            report["comm_risk"].setdefault(key, value)
    try:
        gate_c = analyze_comm_labels(
            dataset_dir,
            val_ratio=float(val_ratio),
            split_by=str(split_by),
            split_seed=int(split_seed),
        )["gate_c"]
    except (KeyError, ValueError) as exc:
        report["comm_risk"]["baseline_note"] = f"Gate C baselines unavailable: {exc}"
    else:
        report["comm_risk"]["baselines"] = gate_c["baselines_held_out"]
        report["comm_risk"]["gate_c_verdict"] = gate_c["verdict"]
        report["comm_risk"]["gate_c_failures"] = gate_c["failures"]
        model_rank = report["comm_risk"].get("row_rank_acc")
        increment_gate = _rank_increment_gate(
            None if model_rank is None else float(model_rank),
            gate_c["baselines_held_out"],
        )
        report["comm_risk"]["increment_gate"] = increment_gate
        report["comm_risk"]["rank_gain_over_strongest_baseline"] = increment_gate[
            "rank_gain_over_strongest_baseline"
        ]
    if comm_rule_output_batches and comm_rule_stored_batches:
        rule_output = _cat(comm_rule_output_batches)
        rule_stored = _cat(comm_rule_stored_batches)
        report["comm_risk"]["rule_alignment_max_abs"] = float(
            (rule_output - rule_stored).abs().max().item()
        )
    if before_arrival_margin_pred_batches:
        report["better_frontier_before_arrival_margin_k"] = _regression_report(_cat(before_arrival_margin_pred_batches), _cat(before_arrival_margin_label_batches))
    if after_arrival_margin_pred_batches:
        report["better_frontier_after_arrival_margin_k"] = _regression_report(_cat(after_arrival_margin_pred_batches), _cat(after_arrival_margin_label_batches))
        after_found_pred = (_cat(after_arrival_margin_pred_batches) > 1.0e-6).to(dtype=torch.float32)
        after_found_label = (_cat(after_arrival_margin_label_batches) > 1.0e-6).to(dtype=torch.bool)
        report["after_arrival_better_found_k"] = binary_classification_metrics(after_found_pred, after_found_label)
    if after_arrival_bucket_logit_batches:
        report["after_arrival_better_bucket_k"] = _multiclass_report(torch.cat(after_arrival_bucket_logit_batches), torch.cat(after_arrival_bucket_label_batches))

    report["_meta"] = {
        "dataset_dir": str(dataset_dir),
        "model_path": str(model_path),
        # Unit/integration callers may inject a fake model path while
        # monkeypatching _load_model.  Do not turn that diagnostic setup into
        # an unrelated filesystem failure; real checkpoint evaluations still
        # receive the content hash.
        "checkpoint_sha256": (
            _file_sha256(model_path)
            if Path(model_path).expanduser().is_file()
            else None
        ),
        "files_analyzed": len(files),
        "gain_eps": float(gain_eps),
        "remain_eps": float(remain_eps),
        "path_refinement_disabled": bool(disable_path_refinement),
        "input_alignment": "legacy_label_mask" if legacy_inputs else "training_aligned",
        "path_data_samples": path_data_samples,
        "evaluation_scope": eval_scope,
        "evaluation_panel": evaluation_panel,
        "split_eval": (
            eval_scope
            if eval_scope in ALL_FILES_EVAL_SCOPES
            else split_eval
        ),
        "split_seed": (
            None
            if eval_scope in ALL_FILES_EVAL_SCOPES
            else int(split_seed)
        ),
        "val_ratio": (
            None
            if eval_scope in ALL_FILES_EVAL_SCOPES
            else float(val_ratio)
        ),
        "split_by": (
            None
            if eval_scope in ALL_FILES_EVAL_SCOPES
            else str(split_by)
        ),
        "train_files": (
            None
            if eval_scope in ALL_FILES_EVAL_SCOPES
            else len(train_set)
        ),
        "val_files": (
            None
            if eval_scope in ALL_FILES_EVAL_SCOPES
            else len(val_set)
        ),
        "dump_cells": (
            None if resolved_dump_path is None else str(resolved_dump_path)
        ),
        "cell_dump_sha256": (
            None
            if resolved_dump_path is None
            else _file_sha256(resolved_dump_path)
        ),
        "dumped_cells": dumped_cells,
        "cell_dump_schema": CELL_DUMP_SCHEMA,
        "cell_dump_mask_contract": {
            "label_mask_column": "label_mask",
            "deployment_action_mask_column": "action_mask",
            "model_decision_mask_column": "decision_mask",
            "formal_scopes_require_explicit_action_mask": True,
            "action_and_decision_masks_must_be_bit_exact": True,
        },
        "cell_dump_head_contract": {
            "coverage_gain": {
                "prediction_column": "prediction",
                "label_column": "label",
                "mask_columns_all_true": ["label_mask", "measurement_mask"],
                "rank_label_min_abs_delta": 1.0e-8,
            },
            "travel_cost": {
                "prediction_column": "travel_cost_prediction",
                "label_column": "travel_cost_label",
                "mask_columns_all_true": ["travel_cost_mask"],
                "rank_label_min_abs_delta": (
                    0.05 if cost_residual_active else 1.0e-8
                ),
            },
            "communication_risk": {
                "prediction_column": "comm_prediction",
                "label_column": "comm_label",
                "mask_columns_all_true": ["comm_mask"],
                "rank_label_min_abs_delta": 0.02,
            },
            "target_switching_risk": {
                "prediction_column": "physical_switch_risk_prediction",
                "label_column": "physical_switch_risk_label",
                "mask_columns_all_true": [
                    "physical_switch_risk_mask",
                    "physical_switch_forward_required",
                ],
                "rank_label_min_abs_delta": physical_switch_risk_rank_min_diff,
            },
        },
        "dump_distance": "robot_frontier_edge_distance_norm",
        "switch_advantage_sign_tie_abs": 0.05,
        "physical_switch_risk_rank_min_diff": (
            physical_switch_risk_rank_min_diff
        ),
        "selection_metric": str((((config.get("targets") or {}).get("selection_metric", "total")) or "total")),
        "device": str(requested_device),
        "semantic_target_overlay_dir": (
            None
            if semantic_target_overlay_dir is None
            else str(semantic_target_overlay_dir.expanduser().resolve())
        ),
        "checkpoint_missing_keys": list(getattr(model, "_checkpoint_missing_keys", [])),
        "checkpoint_unexpected_keys": list(getattr(model, "_checkpoint_unexpected_keys", [])),
        "selected_diagnostic_panel": bool(
            eval_scope == EVAL_SCOPE_DIAGNOSTIC_ALL_FILES
        ),
        "supports_unbiased_generalization": bool(
            eval_scope == EVAL_SCOPE_EXTERNAL_ALL_FILES
        ),
        "generalization_caveat": (
            evaluation_panel.get("generalization_caveat")
            if isinstance(evaluation_panel, Mapping)
            else None
        ),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--semantic-target-overlay-dir", default=None)
    parser.add_argument("--gain-eps", type=float, default=1.0e-4)
    parser.add_argument("--remain-eps", type=float, default=0.1)
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--disable-path-refinement", action="store_true")
    parser.add_argument("--dump-cells", default=None, metavar="PATH.CSV")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--split-by", choices=["episode", "scene"], default="episode")
    parser.add_argument(
        "--eval-scope",
        choices=EVAL_SCOPES,
        default=EVAL_SCOPE_LEGACY_SPLIT,
        help=(
            "legacy_split preserves the historical split evaluator; "
            "external_all_files evaluates every top-level .pt file"
        ),
    )
    parser.add_argument(
        "--training-scene-list",
        type=Path,
        help=(
            "Required with external_all_files. Accepts newline or JSON scene "
            "lists and rejects any normalized train/evaluation overlap."
        ),
    )
    parser.add_argument(
        "--expected-scene-count",
        type=int,
        help=(
            "Required by diagnostic_all_files; hierarchy100 must pass 100. "
            "The evaluator rejects any other observed scene count."
        ),
    )
    parser.add_argument(
        "--split-eval",
        choices=["all", "val", "train"],
        default="all",
        help="Evaluate all files (backward compatible), or one trainer-exact split; use val for training-time comparison.",
    )
    parser.add_argument(
        "--legacy-inputs",
        action="store_true",
        help="Reproduce the pre-fix evaluator inputs (no lock sidecars/map bounds, "
        "frontier_mask=label_mask) for before/after comparison only.",
    )
    args = parser.parse_args()

    report = evaluate(
        Path(args.model_path),
        Path(args.dataset_dir),
        gain_eps=float(args.gain_eps),
        remain_eps=float(args.remain_eps),
        disable_path_refinement=bool(args.disable_path_refinement),
        legacy_inputs=bool(args.legacy_inputs),
        dump_cells=None if args.dump_cells is None else Path(args.dump_cells),
        split_seed=int(args.split_seed),
        val_ratio=float(args.val_ratio),
        split_by=str(args.split_by),
        split_eval=str(args.split_eval),
        device=str(args.device),
        semantic_target_overlay_dir=(
            None
            if args.semantic_target_overlay_dir is None
            else Path(args.semantic_target_overlay_dir)
        ),
        eval_scope=str(args.eval_scope),
        training_scene_list_path=args.training_scene_list,
        expected_scene_count=args.expected_scene_count,
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
