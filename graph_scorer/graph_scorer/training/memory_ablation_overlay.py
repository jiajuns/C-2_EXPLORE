"""Fail-closed frontier-centred targets for the memory ablation.

Historical visual samples crop dense completion labels around a truncated A*
endpoint.  The memory-off model instead crops its causal world belief around
the current frontier.  Endpoint-labelled tensors cannot be losslessly moved:
pooling has discarded the native-cell locations and translation would also
invent out-of-crop labels.  This sidecar therefore carries a complete target
payload rebuilt from label-only truth at the frontier anchors.  It never
contains a student input or an oracle raster.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Mapping

import torch

from graph_scorer.model.ablations import memoryless_frontier_anchor_grid
from graph_scorer.training.spatial_completion_losses import (
    SPATIAL_TARGET_SCHEMA_V1,
    SPATIAL_TARGET_SCHEMA_V2,
    validate_spatial_completion_targets,
)
from graph_scorer.visual_world_belief import resolve_world_belief_alias


MEMORY_TARGET_OVERLAY_SCHEMA = "memory_ablation.frontier_target_overlay.v1"
MEMORY_TARGET_OVERLAY_SUFFIX = ".memory_frontier_target_overlay.pt"
MEMORY_TARGET_OVERLAY_REPORT_FILENAME = "memory_frontier_target_overlay_report.json"
MEMORY_TARGET_OVERLAY_REPORT_SCHEMA = (
    "memory_ablation.frontier_target_overlay.report.v1"
)
MEMORY_TARGET_CONTRACT_SCHEMA = "memory_ablation.frontier_target_contract.v1"
MEMORY_TARGET_ANCHOR_KIND = "current_graph_frontier_xy.v1"
MEMORY_TARGET_COMPACT_SCHEMA = "memory_ablation.spatial_targets.compact.v1"


def _safe_relative(path: str | Path, *, name: str) -> Path:
    value = Path(path)
    if value.is_absolute() or ".." in value.parts or not value.name:
        raise ValueError(f"{name} must be a safe relative path")
    return value


def _anchor_sha256(value: Any) -> str:
    anchor = torch.as_tensor(value, dtype=torch.long).detach().cpu().contiguous()
    header = f"{tuple(anchor.shape)}|{anchor.dtype}|".encode("ascii")
    return hashlib.sha256(header + anchor.numpy().tobytes()).hexdigest()


def _snapshot_id(sample: Mapping[str, Any]) -> str:
    belief = resolve_world_belief_alias(sample, required=True)
    assert belief is not None
    value = str(belief.get("snapshot_id", "")).strip()
    if not value:
        raise ValueError("memory target overlay requires a world-belief snapshot_id")
    return value


def _derived_frontier_anchors(sample: Mapping[str, Any]) -> torch.Tensor:
    graph = sample.get("graph_data")
    if graph is None:
        raise ValueError("memory target overlay requires graph_data")
    history = {
        "visual_world_belief": resolve_world_belief_alias(sample, required=True),
        "map_bounds_xy": sample.get("map_bounds_xy"),
    }
    return memoryless_frontier_anchor_grid(history, graph).detach().cpu()


def _compact_count_tensor(value: torch.Tensor, *, name: str) -> torch.Tensor:
    rounded = torch.as_tensor(value).detach().cpu().round()
    if not torch.equal(torch.as_tensor(value).detach().cpu(), rounded):
        raise ValueError(f"{name} must contain integer counts")
    if bool((rounded < 0).any()) or bool((rounded > 255).any()):
        raise ValueError(f"{name} exceeds compact uint8 storage")
    return rounded.to(torch.uint8)


def _compact_spatial_targets(targets: Mapping[str, Any]) -> Dict[str, Any]:
    """Store dense occupancy counts and sparse semantic counts only once."""

    resolved = validate_spatial_completion_targets(targets)
    payload: Dict[str, Any] = {
        "storage_schema": MEMORY_TARGET_COMPACT_SCHEMA,
        "target_schema": str(targets["schema"]),
        "hidden_binary_threshold": float(
            targets.get("hidden_binary_threshold", 0.5)
        ),
        "hidden_occupied_count": _compact_count_tensor(
            resolved["hidden_occupied_count"], name="hidden_occupied_count"
        ),
        "hidden_cell_count": _compact_count_tensor(
            resolved["hidden_cell_count"], name="hidden_cell_count"
        ),
        "hidden_supervision_mask": resolved["hidden_supervision_mask"]
        .detach()
        .cpu()
        .to(torch.bool),
        "reachability_target": resolved["reachability_target"]
        .detach()
        .cpu()
        .to(torch.bool),
        "reachability_measured_mask": resolved["reachability_measured_mask"]
        .detach()
        .cpu()
        .to(torch.bool),
        "detour_target_m": resolved["detour_target_m"].detach().cpu(),
        "detour_measured_mask": resolved["detour_measured_mask"]
        .detach()
        .cpu()
        .to(torch.bool),
        "detour_censored_mask": resolved["detour_censored_mask"]
        .detach()
        .cpu()
        .to(torch.bool),
        "discovery_opened_count": _compact_count_tensor(
            resolved["discovery_opened_count"], name="discovery_opened_count"
        ),
        "label_provenance": dict(targets["label_provenance"]),
    }
    if "detour_censor_lower_bound_m" in targets:
        payload["detour_censor_lower_bound_m"] = torch.as_tensor(
            targets["detour_censor_lower_bound_m"]
        ).detach().cpu()
    if "hidden_semantic_class_count" in resolved:
        semantic = _compact_count_tensor(
            resolved["hidden_semantic_class_count"],
            name="hidden_semantic_class_count",
        )
        valid = semantic.to(torch.int16).sum(dim=2) > 0
        indices = valid.nonzero(as_tuple=False)
        class_last = semantic.permute(0, 1, 3, 4, 2)
        payload.update(
            {
                "hidden_semantic_class_indices": resolved[
                    "hidden_semantic_class_indices"
                ]
                .detach()
                .cpu()
                .to(torch.int16),
                "semantic_ontology_sha256": str(
                    targets["semantic_ontology_sha256"]
                ),
                "semantic_bin_indices": indices.to(torch.int16),
                "semantic_class_count": class_last[valid].to(torch.uint8),
            }
        )
    return payload


def _expand_spatial_targets(payload: Mapping[str, Any]) -> Dict[str, Any]:
    if payload.get("storage_schema") != MEMORY_TARGET_COMPACT_SCHEMA:
        raise ValueError("unsupported compact memory target storage schema")
    occupied = torch.as_tensor(payload.get("hidden_occupied_count")).to(
        torch.float64
    )
    cell_count = torch.as_tensor(payload.get("hidden_cell_count")).to(
        torch.float64
    )
    if occupied.shape != cell_count.shape or occupied.dim() != 4:
        raise ValueError("compact memory occupancy counts must be [N,M,H,W]")
    threshold = float(payload.get("hidden_binary_threshold", 0.5))
    occupancy = torch.where(
        cell_count > 0,
        occupied / cell_count.clamp_min(1.0),
        torch.zeros_like(cell_count),
    )
    hidden_mask = cell_count > 0
    targets: Dict[str, Any] = {
        "schema": str(payload.get("target_schema", "")),
        "hidden_binary_threshold": threshold,
        "hidden_occupied_count": occupied,
        "hidden_cell_count": cell_count,
        "hidden_occupancy_target": occupancy,
        "hidden_occupancy_binary_target": occupancy >= threshold,
        "hidden_supervision_mask": torch.as_tensor(
            payload.get("hidden_supervision_mask")
        ).to(torch.bool),
        "reachability_target": torch.as_tensor(
            payload.get("reachability_target")
        ).to(torch.float64),
        "reachability_measured_mask": torch.as_tensor(
            payload.get("reachability_measured_mask")
        ).to(torch.bool),
        "detour_target_m": torch.as_tensor(payload.get("detour_target_m")).to(
            torch.float64
        ),
        "detour_measured_mask": torch.as_tensor(
            payload.get("detour_measured_mask")
        ).to(torch.bool),
        "detour_censored_mask": torch.as_tensor(
            payload.get("detour_censored_mask")
        ).to(torch.bool),
        "discovery_opened_count": torch.as_tensor(
            payload.get("discovery_opened_count")
        ).to(torch.float64),
        "observed_mask": ~hidden_mask,
        "hidden_mask": hidden_mask,
        "label_provenance": dict(payload.get("label_provenance") or {}),
    }
    if "detour_censor_lower_bound_m" in payload:
        targets["detour_censor_lower_bound_m"] = torch.as_tensor(
            payload["detour_censor_lower_bound_m"]
        ).to(torch.float64)
    if "semantic_bin_indices" in payload:
        n, m, height, width = map(int, cell_count.shape)
        class_indices = torch.as_tensor(
            payload.get("hidden_semantic_class_indices")
        ).to(torch.long)
        indices = torch.as_tensor(payload.get("semantic_bin_indices")).to(
            torch.long
        )
        sparse_counts = torch.as_tensor(
            payload.get("semantic_class_count")
        ).to(torch.float64)
        if indices.dim() != 2 or tuple(indices.shape[1:]) != (4,):
            raise ValueError("compact semantic indices must be [K,4]")
        if tuple(sparse_counts.shape) != (
            int(indices.size(0)),
            int(class_indices.numel()),
        ):
            raise ValueError("compact semantic class counts do not align")
        if indices.numel():
            bounds = torch.tensor((n, m, height, width), dtype=torch.long)
            if bool((indices < 0).any()) or bool((indices >= bounds).any()):
                raise ValueError("compact semantic index is out of bounds")
        semantic_count = torch.zeros(
            (n, m, int(class_indices.numel()), height, width),
            dtype=torch.float64,
        )
        if indices.numel():
            semantic_count[
                indices[:, 0], indices[:, 1], :, indices[:, 2], indices[:, 3]
            ] = sparse_counts
        semantic_valid = semantic_count.sum(dim=2)
        semantic_target = torch.where(
            semantic_valid.unsqueeze(2) > 0,
            semantic_count / semantic_valid.unsqueeze(2).clamp_min(1.0),
            torch.zeros_like(semantic_count),
        )
        targets.update(
            {
                "hidden_semantic_class_count": semantic_count,
                "hidden_semantic_valid_count": semantic_valid,
                "hidden_semantic_target": semantic_target,
                "hidden_semantic_supervision_mask": semantic_valid > 0,
                "hidden_semantic_class_indices": class_indices,
                "semantic_ontology_sha256": str(
                    payload.get("semantic_ontology_sha256", "")
                ),
            }
        )
    validate_spatial_completion_targets(targets)
    return targets


def memory_target_overlay_path(
    overlay_dir: str | Path,
    *,
    dataset_dir: str | Path,
    source_path: str | Path,
) -> Path:
    """Return one collision-free overlay path inside ``overlay_dir``."""

    dataset_root = Path(dataset_dir).expanduser().resolve()
    source = Path(os.path.abspath(Path(source_path).expanduser()))
    try:
        relative = source.relative_to(dataset_root)
    except ValueError as exc:
        raise ValueError("memory overlay source must be inside dataset_dir") from exc
    return (
        Path(overlay_dir).expanduser().resolve()
        / relative.parent
        / f"{relative.stem}{MEMORY_TARGET_OVERLAY_SUFFIX}"
    )


def build_memory_target_overlay(
    *,
    sample: Mapping[str, Any],
    frontier_targets: Mapping[str, Any],
    targets_anchor_grid: Any,
    source_relative_path: str | Path,
) -> Dict[str, Any]:
    """Build a dense label-only sidecar from independently rebuilt targets.

    ``frontier_targets`` must already have been rebuilt from native label-only
    truth using ``targets_anchor_grid``.  Requiring the explicit anchor here
    prevents a caller from accidentally wrapping the old endpoint payload.
    """

    relative = _safe_relative(source_relative_path, name="memory overlay source")
    source_targets = sample.get("spatial_completion_targets")
    if not isinstance(source_targets, Mapping):
        raise ValueError("memory target overlay requires source spatial targets")
    validate_spatial_completion_targets(source_targets)
    resolved = validate_spatial_completion_targets(frontier_targets)

    derived = _derived_frontier_anchors(sample)
    supplied = torch.as_tensor(targets_anchor_grid, dtype=torch.long).detach().cpu()
    if not torch.equal(supplied, derived):
        raise ValueError(
            "memory target overlay anchors differ from current graph frontiers"
        )
    hidden_shape = tuple(resolved["hidden_cell_count"].shape)
    if len(hidden_shape) != 4 or tuple(derived.shape[:2]) != hidden_shape[:2]:
        raise ValueError("memory target overlay pair axes do not align")

    anchor_hash = _anchor_sha256(derived)
    targets = dict(frontier_targets)
    provenance = targets.get("label_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("memory target overlay requires label provenance")
    targets["label_provenance"] = {
        **dict(provenance),
        "patch_anchor_kind": MEMORY_TARGET_ANCHOR_KIND,
        "patch_anchor_grid_sha256": anchor_hash,
        "endpoint_target_reused": False,
    }
    validate_spatial_completion_targets(targets)
    return {
        "schema": MEMORY_TARGET_OVERLAY_SCHEMA,
        "source_relative_path": relative.as_posix(),
        "world_belief_snapshot_id": _snapshot_id(sample),
        "source_target_schema": str(source_targets.get("schema")),
        "source_spatial_anchor_sha256": _anchor_sha256(
            sample.get("spatial_patch_anchor_grid")
        ),
        "frontier_anchor_grid": derived,
        "frontier_anchor_grid_sha256": anchor_hash,
        "spatial_completion_targets": _compact_spatial_targets(targets),
        "target_payload_rebuilt_at_frontier": True,
        "endpoint_target_reused": False,
        "oracle_raster_included": False,
        "student_input_included": False,
    }


def apply_memory_target_overlay(
    sample: Mapping[str, Any],
    overlay: Mapping[str, Any],
    *,
    expected_source_relative_path: str | Path,
) -> Dict[str, Any]:
    """Validate and apply a complete frontier-centred spatial target payload."""

    allowed = {
        "schema",
        "source_relative_path",
        "world_belief_snapshot_id",
        "source_target_schema",
        "source_spatial_anchor_sha256",
        "frontier_anchor_grid",
        "frontier_anchor_grid_sha256",
        "spatial_completion_targets",
        "target_payload_rebuilt_at_frontier",
        "endpoint_target_reused",
        "oracle_raster_included",
        "student_input_included",
    }
    if not isinstance(overlay, Mapping) or overlay.get("schema") != (
        MEMORY_TARGET_OVERLAY_SCHEMA
    ):
        raise ValueError("unsupported memory target overlay schema")
    unexpected = sorted(set(overlay) - allowed)
    if unexpected:
        raise ValueError(f"memory target overlay contains unexpected fields {unexpected}")
    if (
        overlay.get("target_payload_rebuilt_at_frontier") is not True
        or overlay.get("endpoint_target_reused") is not False
        or overlay.get("oracle_raster_included") is not False
        or overlay.get("student_input_included") is not False
    ):
        raise ValueError("memory target overlay is not rebuilt and label-only")

    expected_relative = _safe_relative(
        expected_source_relative_path, name="expected memory overlay source"
    )
    if str(overlay.get("source_relative_path", "")) != expected_relative.as_posix():
        raise ValueError("memory target overlay source path differs from sample")
    if str(overlay.get("world_belief_snapshot_id", "")) != _snapshot_id(sample):
        raise ValueError("memory target overlay snapshot differs from sample")

    source_targets = sample.get("spatial_completion_targets")
    if not isinstance(source_targets, Mapping):
        raise ValueError("memory target overlay requires source spatial targets")
    overlay_source_schema = str(overlay.get("source_target_schema", ""))
    loaded_source_schema = str(source_targets.get("schema", ""))
    accepted_semantic_upgrade = (
        overlay_source_schema == SPATIAL_TARGET_SCHEMA_V1
        and loaded_source_schema == SPATIAL_TARGET_SCHEMA_V2
    )
    if overlay_source_schema != loaded_source_schema and not (
        accepted_semantic_upgrade
    ):
        raise ValueError("memory target overlay source target schema drifted")
    # TeacherDataset intentionally applies the separately SHA-bound accepted
    # semantic sidecar first.  That upgrade preserves every v1 field and only
    # adds label-only semantic counts; validate it before the complete
    # frontier-centred target replaces the endpoint-centred payload.
    validate_spatial_completion_targets(source_targets)
    source_anchor = sample.get("spatial_patch_anchor_grid")
    if source_anchor is None or str(
        overlay.get("source_spatial_anchor_sha256", "")
    ) != _anchor_sha256(source_anchor):
        raise ValueError("memory target overlay source anchor drifted")

    derived = _derived_frontier_anchors(sample)
    supplied = torch.as_tensor(
        overlay.get("frontier_anchor_grid"), dtype=torch.long
    ).detach().cpu()
    anchor_hash = _anchor_sha256(derived)
    if not torch.equal(supplied, derived) or str(
        overlay.get("frontier_anchor_grid_sha256", "")
    ) != anchor_hash:
        raise ValueError("memory target overlay frontier anchor drifted")

    compact_targets = overlay.get("spatial_completion_targets")
    if not isinstance(compact_targets, Mapping):
        raise ValueError("memory target overlay lacks spatial targets")
    targets = _expand_spatial_targets(compact_targets)
    resolved = validate_spatial_completion_targets(targets)
    if tuple(resolved["hidden_cell_count"].shape[:2]) != tuple(derived.shape[:2]):
        raise ValueError("memory target overlay target pair axes drifted")
    provenance = targets.get("label_provenance")
    if (
        not isinstance(provenance, Mapping)
        or provenance.get("patch_anchor_kind") != MEMORY_TARGET_ANCHOR_KIND
        or provenance.get("patch_anchor_grid_sha256") != anchor_hash
        or provenance.get("endpoint_target_reused") is not False
    ):
        raise ValueError("memory target overlay label anchor provenance is invalid")

    merged = dict(sample)
    merged["spatial_patch_anchor_grid"] = derived
    merged["spatial_completion_targets"] = dict(targets)
    merged["memory_ablation_target_alignment"] = {
        "schema": MEMORY_TARGET_OVERLAY_SCHEMA,
        "anchor_kind": MEMORY_TARGET_ANCHOR_KIND,
        "anchor_grid_sha256": anchor_hash,
        "endpoint_target_reused": False,
    }
    return merged


__all__ = [
    "MEMORY_TARGET_ANCHOR_KIND",
    "MEMORY_TARGET_COMPACT_SCHEMA",
    "MEMORY_TARGET_CONTRACT_SCHEMA",
    "MEMORY_TARGET_OVERLAY_REPORT_FILENAME",
    "MEMORY_TARGET_OVERLAY_REPORT_SCHEMA",
    "MEMORY_TARGET_OVERLAY_SCHEMA",
    "MEMORY_TARGET_OVERLAY_SUFFIX",
    "apply_memory_target_overlay",
    "build_memory_target_overlay",
    "memory_target_overlay_path",
]
