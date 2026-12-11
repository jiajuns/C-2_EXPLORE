"""Shared exact-count E1 recovery provenance and replay guards.

The recovery metadata is deliberately kept outside the scorer's model-input
schema.  It exists only so the runner and final auditor can prove that every
decision snapshot came from the frozen scene/attempt/seed protocol and was
not replayed under different provenance.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

import numpy as np
import torch


RECOVERY_SAMPLE_SCHEMA = "e1_recovery_sample_provenance.v1"


def _is_sha256(value: Any) -> bool:
    text = str(value)
    if len(text) != 64:
        return False
    try:
        int(text, 16)
    except ValueError:
        return False
    return True


def _tensor_identity(value: Any) -> dict[str, Any]:
    tensor = torch.as_tensor(value).detach().cpu().contiguous()
    # ``contiguous()`` may legally be a no-op for singleton or empty tensors
    # whose strides are zero.  Such a tensor is considered contiguous by
    # PyTorch, but a dtype view still requires the final stride to be one.
    # Materialize those exceptional layouts; ordinary contiguous tensors do
    # not need another full-size copy.  Flattening a scalar only supplies the
    # dimension required by the dtype-view API and does not change its bytes.
    byte_tensor = tensor.reshape(1) if tensor.ndim == 0 else tensor
    if byte_tensor.stride(-1) != 1:
        byte_tensor = byte_tensor.clone(memory_format=torch.contiguous_format)
    raw = byte_tensor.view(torch.uint8).numpy().tobytes()
    return {
        "kind": "tensor",
        "dtype": str(tensor.dtype),
        "shape": [int(size) for size in tensor.shape],
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _normalize(value: Any) -> Any:
    """Convert a decision-state value into a deterministic JSON identity."""

    if isinstance(value, torch.Tensor):
        return _tensor_identity(value)
    if isinstance(value, np.ndarray):
        return _tensor_identity(torch.as_tensor(value))
    if isinstance(value, np.generic):
        return _normalize(value.item())
    if isinstance(value, Mapping):
        return {
            str(key): _normalize(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return {"kind": "float", "value": repr(value)}
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _normalize(to_dict())
    raise TypeError(
        "unsupported value in canonical E1 decision state: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def canonical_decision_state_payload(sample: Mapping[str, Any]) -> dict[str, Any]:
    """Return model-visible decision state with timestamps/provenance removed."""

    decision_keys = (
        "graph_data",
        "history_states",
        "history_mask",
        "history_target_xy",
        "history_target_changed",
        "history_target_present",
        "map_bounds_xy",
        "valid_mask",
        "action_mask",
        "label_mask",
        "path_data",
        "belief_astar_distance_m",
        "belief_astar_distance_mask",
        "frontier_distance_to_base_norm",
        "frontier_gain_geometry",
        "gain_path_patch_anchor_grid",
        "gain_path_visibility",
        "gain_path_visibility_mask",
    )
    payload = {
        key: sample[key]
        for key in decision_keys
        if key in sample and sample[key] is not None
    }
    world = sample.get("visual_world_belief", sample.get("semantic_belief"))
    if isinstance(world, Mapping):
        payload["visual_world_belief"] = {
            key: world[key]
            for key in (
                "schema",
                "input_source",
                "map_resolution_m",
                "map_origin_xy",
                "map_shape",
                "belief",
            )
            if key in world
        }
    return _normalize(payload)


def canonical_decision_state_sha256(sample: Mapping[str, Any]) -> str:
    payload = canonical_decision_state_payload(sample)
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _pose_panel(
    robot_names: Sequence[str],
    poses: Sequence[Sequence[float]],
    *,
    name: str,
) -> dict[str, list[float]]:
    if len(robot_names) != len(poses):
        raise ValueError(f"{name} must contain one pose per robot")
    result: dict[str, list[float]] = {}
    for robot_name, pose in zip(robot_names, poses):
        values = [float(value) for value in pose]
        if len(values) < 3 or not all(math.isfinite(value) for value in values[:3]):
            raise ValueError(f"{name} contains a non-finite x/y/yaw pose")
        result[str(robot_name)] = values[:3]
    return result


def attach_recovery_sample_provenance(
    sample: MutableMapping[str, Any],
    *,
    scene_index: int,
    attempt_index: int,
    episode_seed: int,
    requested_initial_poses: Sequence[Sequence[float]],
    realized_initial_poses: Sequence[Sequence[float]],
    robot_names: Sequence[str],
    recovery_protocol_sha256: str,
) -> dict[str, Any]:
    """Attach recovery-only identity without adding any scorer feature."""

    if int(scene_index) < 0 or int(attempt_index) < 0:
        raise ValueError("recovery scene/attempt indices must be non-negative")
    if not _is_sha256(recovery_protocol_sha256):
        raise ValueError("recovery protocol identity must be a SHA-256 digest")
    meta = sample.get("meta")
    if not isinstance(meta, MutableMapping):
        raise ValueError("recovery sample meta must be a mutable mapping")
    episode_step = int(meta.get("episode_step", -1))
    if episode_step < 0:
        raise ValueError("recovery sample lacks a non-negative episode_step")
    world = sample.get("visual_world_belief", sample.get("semantic_belief"))
    if not isinstance(world, Mapping) or not str(world.get("snapshot_id", "")):
        raise ValueError("recovery sample lacks a visual snapshot_id")
    payload = {
        "schema": RECOVERY_SAMPLE_SCHEMA,
        "scene_index": int(scene_index),
        "attempt_index": int(attempt_index),
        "episode_step": episode_step,
        "episode_seed": int(episode_seed),
        "requested_initial_poses": _pose_panel(
            robot_names,
            requested_initial_poses,
            name="requested_initial_poses",
        ),
        "realized_initial_poses": _pose_panel(
            robot_names,
            realized_initial_poses,
            name="realized_initial_poses",
        ),
        "recovery_protocol_sha256": str(recovery_protocol_sha256),
        "snapshot_id": str(world["snapshot_id"]),
        "canonical_decision_state_sha256": canonical_decision_state_sha256(sample),
        "provenance_only_not_model_input": True,
    }
    sample["e1_recovery_provenance"] = payload
    meta["e1_recovery_provenance"] = dict(payload)
    return payload


def validate_recovery_sample_provenance(
    sample: Mapping[str, Any],
    *,
    protocol_sha256: str | None = None,
    recompute_decision_digest: bool = True,
) -> Mapping[str, Any]:
    value = sample.get("e1_recovery_provenance")
    if not isinstance(value, Mapping):
        raise ValueError("sample lacks E1 recovery provenance")
    if value.get("schema") != RECOVERY_SAMPLE_SCHEMA:
        raise ValueError("E1 recovery sample provenance schema mismatch")
    if int(value.get("scene_index", -1)) < 0:
        raise ValueError("E1 recovery scene_index is invalid")
    if int(value.get("attempt_index", -1)) < 0:
        raise ValueError("E1 recovery attempt_index is invalid")
    if int(value.get("episode_step", -1)) < 0:
        raise ValueError("E1 recovery episode_step is invalid")
    int(value["episode_seed"])
    if not _is_sha256(value.get("recovery_protocol_sha256")):
        raise ValueError("E1 recovery protocol SHA is invalid")
    if protocol_sha256 is not None and str(value["recovery_protocol_sha256"]) != str(
        protocol_sha256
    ):
        raise ValueError("E1 recovery protocol SHA mismatch")
    if not str(value.get("snapshot_id", "")):
        raise ValueError("E1 recovery snapshot_id is empty")
    digest = str(value.get("canonical_decision_state_sha256", ""))
    if not _is_sha256(digest):
        raise ValueError("E1 recovery decision-state digest is invalid")
    if recompute_decision_digest and canonical_decision_state_sha256(sample) != digest:
        raise ValueError("E1 recovery decision-state digest is not reproducible")
    for name in ("requested_initial_poses", "realized_initial_poses"):
        poses = value.get(name)
        if not isinstance(poses, Mapping) or not poses:
            raise ValueError(f"E1 recovery {name} is missing")
        for pose in poses.values():
            values = [float(item) for item in pose]
            if len(values) != 3 or not all(math.isfinite(item) for item in values):
                raise ValueError(f"E1 recovery {name} contains an invalid pose")
    meta = sample.get("meta")
    if not isinstance(meta, Mapping) or meta.get("e1_recovery_provenance") != value:
        raise ValueError("E1 recovery top-level/meta provenance mismatch")
    if value.get("provenance_only_not_model_input") is not True:
        raise ValueError("E1 recovery provenance/model-input separation is missing")
    return value


__all__ = [
    "RECOVERY_SAMPLE_SCHEMA",
    "attach_recovery_sample_provenance",
    "canonical_decision_state_payload",
    "canonical_decision_state_sha256",
    "validate_recovery_sample_provenance",
]
