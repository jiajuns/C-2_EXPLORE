"""Coordinate-consistent D4 augmentation for pair-centred spatial patches."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Mapping

import torch


SPATIAL_D4_SCHEMA = "spatial_completion.d4_augmentation.v1"
SPATIAL_D4_TRANSFORMS = tuple(range(8))
SPATIAL_D4_RASTER_TARGET_KEYS = frozenset(
    {
        "hidden_occupied_count",
        "hidden_cell_count",
        "hidden_occupancy_target",
        "hidden_occupancy_binary_target",
        "hidden_supervision_mask",
        "discovery_opened_count",
        "observed_mask",
        "hidden_mask",
        "hidden_semantic_class_count",
        "hidden_semantic_valid_count",
        "hidden_semantic_target",
        "hidden_semantic_supervision_mask",
    }
)


def apply_spatial_d4(value: torch.Tensor, transform_index: int) -> torch.Tensor:
    """Apply one of four rotations, followed by an optional x reflection."""

    tensor = torch.as_tensor(value)
    index = int(transform_index)
    if index not in SPATIAL_D4_TRANSFORMS:
        raise ValueError("spatial D4 transform index must be in [0,7]")
    if tensor.dim() < 2:
        raise ValueError("spatial D4 tensor must have two raster axes")
    transformed = torch.rot90(tensor, index % 4, dims=(-2, -1))
    if index >= 4:
        transformed = torch.flip(transformed, dims=(-1,))
    return transformed.contiguous()


def transform_spatial_completion_targets_d4(
    targets: Mapping[str, Any], transform_index: int
) -> Dict[str, Any]:
    """Transform every raster label while leaving pair scalars/provenance fixed."""

    index = int(transform_index)
    if index not in SPATIAL_D4_TRANSFORMS:
        raise ValueError("spatial D4 transform index must be in [0,7]")
    if index == 0:
        return dict(targets)
    transformed = dict(targets)
    missing = sorted(
        key for key in SPATIAL_D4_RASTER_TARGET_KEYS if key not in targets
    )
    # V1 targets intentionally have no semantic raster fields.
    missing = [key for key in missing if not key.startswith("hidden_semantic_")]
    if missing:
        raise KeyError(f"spatial D4 targets missing raster fields {missing}")
    for key in SPATIAL_D4_RASTER_TARGET_KEYS.intersection(targets):
        transformed[key] = apply_spatial_d4(
            torch.as_tensor(targets[key]), index
        )
    return transformed


def deterministic_spatial_d4_index(
    snapshot_id: str, *, seed: int, epoch_index: int
) -> int:
    """Select a resume-stable transform from immutable sample provenance."""

    identity = str(snapshot_id).strip()
    if not identity:
        raise ValueError("spatial D4 augmentation requires snapshot_id")
    epoch = int(epoch_index)
    if epoch < 0:
        raise ValueError("spatial D4 epoch index must be non-negative")
    payload = f"{int(seed)}\n{epoch}\n{identity}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % 8


def validate_spatial_d4_config(value: Any) -> bool:
    """Validate the exact formal train-only augmentation contract."""

    if value is None or value is False:
        return False
    if not isinstance(value, Mapping):
        raise ValueError("spatial_d4_augmentation must be a mapping")
    expected = {
        "schema": SPATIAL_D4_SCHEMA,
        "enabled": True,
        "train_only": True,
        "validation_unchanged": True,
        "identity_source": "visual_world_belief.snapshot_id",
        "epoch_varying": True,
        "transform_indices": list(SPATIAL_D4_TRANSFORMS),
    }
    if dict(value) != expected:
        raise ValueError("spatial D4 augmentation contract drifted")
    return True


__all__ = [
    "SPATIAL_D4_RASTER_TARGET_KEYS",
    "SPATIAL_D4_SCHEMA",
    "SPATIAL_D4_TRANSFORMS",
    "apply_spatial_d4",
    "deterministic_spatial_d4_index",
    "transform_spatial_completion_targets_d4",
    "validate_spatial_d4_config",
]
