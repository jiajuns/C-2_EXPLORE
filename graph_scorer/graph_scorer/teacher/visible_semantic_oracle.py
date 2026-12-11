"""Decision-time visible, spatially aligned privileged semantic oracle.

The teacher's connected-component OBB grid and the camera semantic belief use
different producers.  This module builds a diagnostic upper bound from the
same OBB grid as the label while exposing only cells with decision-time RGB
support.  The full grid and hidden cells are never serialized or returned.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import torch

from graph_scorer.model.role_local_semantic_calibrator import (
    ROLE_CHANNELS,
    SEMANTIC_CLASS_COUNT,
    extract_role_local_semantic_features,
)
from graph_scorer.visual_world_belief import lazy_crop_pair_patches


SCHEMA = "privileged_visible_semantic_role_oracle.v1"
BUNDLE_KEY = "privileged_visible_semantic_role_oracle"
OTHER_OBJECT_INDEX = 15
BUNDLE_KEYS = frozenset(
    {"schema", "role_features", "valid_mask", "provenance", "bundle_sha256"}
)
PROVENANCE_KEYS = frozenset(
    {
        "schema",
        "privileged_semantic_grid_sha256",
        "privileged_class_bitmask_sha256",
        "world_snapshot_id",
        "world_hard_map_sha256",
        "ontology_names",
        "visibility_source",
        "semantic_probability",
        "zero_gt_visible_fallback_class",
        "oracle_confidence",
        "hidden_gt_cells_zero",
        "source_world_semantic_probability_used",
        "source_world_semantic_confidence_used",
        "visible_support_cell_count",
        "visible_gt_class_cell_counts",
        "visible_mask",
        "anchors",
        "gain_path_patch",
        "patch_size",
        "patch_resolution_m",
        "role_channels",
        "oracle_only",
        "deployment_allowed",
        "student_input_allowed",
        "stored_in_history",
        "used_for_teacher_winner",
        "hidden_truth_used_as_student_input",
    }
)


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _tensor_payload(value: Any) -> Dict[str, Any]:
    tensor = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
    digest.update(tensor.numpy().tobytes())
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "sha256": digest.hexdigest(),
    }


def _rgb_visible_mask(value: Any, *, map_shape: Tuple[int, int]) -> torch.Tensor:
    support = torch.as_tensor(value, dtype=torch.float32).detach().cpu()
    if support.dim() == 3 and int(support.shape[0]) == 1:
        support = support.squeeze(0)
    if tuple(support.shape) != tuple(map_shape):
        raise ValueError("A_rgb does not align with privileged semantic grid")
    if not bool(torch.isfinite(support).all()) or bool((support < 0.0).any()):
        raise ValueError("A_rgb must be finite and non-negative")
    return support > 0.0


def _class_bitmask_tensor(value: Any) -> torch.Tensor:
    """Convert the native 16-bit grid on old and new PyTorch releases.

    Habitat emits ``numpy.uint16`` because the grid is a 16-class bitmask.
    PyTorch 1.12 cannot ingest that NumPy dtype directly, so promote it
    losslessly before constructing the tensor.  Values are range-checked by
    the caller after conversion.
    """

    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
    else:
        array = np.asarray(value)
        if array.dtype.kind == "u" and int(array.dtype.itemsize) > 1:
            array = array.astype(np.int64, copy=False)
        tensor = torch.as_tensor(array).detach().cpu()
    return tensor.to(dtype=torch.long)


def _visible_gt_probability(
    class_bitmask: Any,
    visible_mask: Any,
    *,
    class_count: int = SEMANTIC_CLASS_COUNT,
    other_object_index: int = OTHER_OBJECT_INDEX,
) -> torch.Tensor:
    """Return P(C|visible GT) without exposing any hidden semantic cell."""

    bitmask = _class_bitmask_tensor(class_bitmask)
    visible = torch.as_tensor(visible_mask, dtype=torch.bool).detach().cpu()
    if bitmask.dim() != 2 or tuple(visible.shape) != tuple(bitmask.shape):
        raise ValueError("visible mask and privileged class bitmask must be [H,W]")
    class_count = int(class_count)
    other_object_index = int(other_object_index)
    if class_count <= 0 or class_count > 16:
        raise ValueError("visible semantic oracle supports 1..16 classes")
    if not 0 <= other_object_index < class_count:
        raise ValueError("other-object index is outside the ontology")
    if bool((bitmask < 0).any()) or bool((bitmask >= (1 << class_count)).any()):
        raise ValueError("privileged semantic bitmask contains unknown class bits")

    bits = torch.arange(class_count, dtype=torch.long).view(-1, 1, 1)
    active = (bitmask.unsqueeze(0) & (1 << bits)) != 0
    active &= visible.unsqueeze(0)
    missing_visible = visible & ~active.any(dim=0)
    active[other_object_index] |= missing_visible
    count = active.sum(dim=0, keepdim=True)
    probability = active.to(torch.float32) / count.clamp_min(1).to(torch.float32)
    probability *= visible.unsqueeze(0).to(torch.float32)
    if bool((probability[:, ~visible] != 0.0).any()):
        raise RuntimeError("hidden GT semantic content leaked into oracle probability")
    visible_sum = probability.sum(dim=0)[visible]
    if int(visible_sum.numel()) and not torch.allclose(
        visible_sum,
        torch.ones_like(visible_sum),
        rtol=0.0,
        atol=1.0e-6,
    ):
        raise RuntimeError("visible GT semantic probabilities are not normalized")
    return probability


def _bundle_hash_payload(bundle: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "schema": bundle["schema"],
        "role_features": _tensor_payload(bundle["role_features"]),
        "valid_mask": _tensor_payload(bundle["valid_mask"]),
        "provenance": dict(bundle["provenance"]),
    }


def build_visible_semantic_role_oracle(
    sample: Mapping[str, Any],
    privileged_semantic_grid: Mapping[str, Any],
    *,
    patch_size: int,
    patch_resolution_m: float,
) -> Dict[str, Any]:
    """Build a non-deployment 3x16 oracle from RGB-visible OBB GT cells."""

    if privileged_semantic_grid.get("schema") != "privileged_semantic_grid.v1":
        raise ValueError("unexpected privileged semantic grid schema")
    grid_provenance = privileged_semantic_grid.get("provenance")
    if not isinstance(grid_provenance, Mapping):
        raise ValueError("privileged semantic grid provenance is missing")
    if (
        grid_provenance.get("semantic_input_used_for_label") is not False
        or grid_provenance.get("student_input_allowed") is not False
    ):
        raise ValueError("privileged semantic grid isolation contract drifted")
    names = [str(value) for value in privileged_semantic_grid.get("ontology_names", ())]
    if len(names) != SEMANTIC_CLASS_COUNT or names[OTHER_OBJECT_INDEX] != "other_object":
        raise ValueError("visible oracle requires the frozen indoor16 ontology")
    bitmask = _class_bitmask_tensor(
        privileged_semantic_grid.get("class_bitmask")
    )
    if bitmask.dim() != 2:
        raise ValueError("privileged semantic class bitmask must be [H,W]")

    world = sample.get("visual_world_belief")
    if not isinstance(world, Mapping):
        raise ValueError("visible oracle requires decision-time visual world belief")
    belief = world.get("belief")
    if not isinstance(belief, Mapping):
        raise ValueError("world belief payload is missing")
    visible = _rgb_visible_mask(belief.get("A_rgb"), map_shape=tuple(bitmask.shape))
    probability = _visible_gt_probability(bitmask, visible)

    oracle_belief = dict(belief)
    oracle_belief.update(
        {
            "semantic_probability": probability,
            "semantic_entropy": torch.zeros_like(bitmask, dtype=torch.float32),
            "A_sem": visible.to(torch.float32),
            "C_sem": visible.to(torch.float32),
        }
    )
    oracle_world = dict(world)
    oracle_world["belief"] = oracle_belief
    anchors = torch.as_tensor(sample.get("spatial_patch_anchor_grid"), dtype=torch.long)
    crops = lazy_crop_pair_patches(
        oracle_world,
        anchors,
        patch_size=int(patch_size),
        patch_resolution_m=float(patch_resolution_m),
        include_visual=True,
        include_semantic=True,
        include_semantic_evidence_statistics=True,
    )
    gain_patch = torch.as_tensor(sample.get("gain_path_patch"))
    if gain_patch.dtype == torch.uint8:
        gain_patch = gain_patch.to(torch.float32) / 255.0
    elif gain_patch.is_floating_point():
        gain_patch = gain_patch.to(torch.float32)
    else:
        raise TypeError("gain_path_patch must be uint8 or floating point")
    role_features, valid_mask = extract_role_local_semantic_features(
        crops["semantic_patch"],
        crops["semantic_availability"],
        crops["semantic_confidence"],
        gain_patch,
        crops["patch_valid_mask"],
    )
    role_features = role_features.detach().cpu().to(torch.float32)
    valid_mask = valid_mask.detach().cpu().bool()
    if tuple(role_features.shape[:2]) != tuple(anchors.shape[:2]):
        raise RuntimeError("visible oracle role features do not align with anchors")
    if not bool(torch.isfinite(role_features).all()) or bool(
        ((role_features < 0.0) | (role_features > 1.0)).any()
    ):
        raise RuntimeError("visible oracle role features are invalid")

    class_visible_counts = {
        names[index]: int((probability[index] > 0.0).sum().item())
        for index in range(SEMANTIC_CLASS_COUNT)
    }
    provenance = {
        "schema": SCHEMA,
        "privileged_semantic_grid_sha256": str(
            privileged_semantic_grid.get("grid_sha256")
        ),
        "privileged_class_bitmask_sha256": str(
            grid_provenance.get("class_bitmask_sha256")
        ),
        "world_snapshot_id": str(world.get("snapshot_id", "")),
        "world_hard_map_sha256": str(world.get("hard_map_sha256", "")),
        "ontology_names": names,
        "visibility_source": "decision_time_A_rgb_positive",
        "semantic_probability": "uniform_over_visible_gt_multilabel_bits",
        "zero_gt_visible_fallback_class": "other_object",
        "oracle_confidence": "one_on_visible_support_zero_elsewhere",
        "hidden_gt_cells_zero": True,
        "source_world_semantic_probability_used": False,
        "source_world_semantic_confidence_used": False,
        "visible_support_cell_count": int(visible.sum().item()),
        "visible_gt_class_cell_counts": class_visible_counts,
        "visible_mask": _tensor_payload(visible),
        "anchors": _tensor_payload(anchors),
        "gain_path_patch": _tensor_payload(gain_patch),
        "patch_size": int(patch_size),
        "patch_resolution_m": float(patch_resolution_m),
        "role_channels": [
            {"name": name, "channel": int(channel), "kernel": int(kernel)}
            for name, channel, kernel in ROLE_CHANNELS
        ],
        "oracle_only": True,
        "deployment_allowed": False,
        "student_input_allowed": False,
        "stored_in_history": False,
        "used_for_teacher_winner": False,
        "hidden_truth_used_as_student_input": False,
    }
    bundle: Dict[str, Any] = {
        "schema": SCHEMA,
        "role_features": role_features,
        "valid_mask": valid_mask,
        "provenance": provenance,
    }
    bundle["bundle_sha256"] = _canonical_sha256(_bundle_hash_payload(bundle))
    validate_visible_semantic_role_oracle(bundle)
    return bundle


def validate_visible_semantic_role_oracle(value: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != SCHEMA:
        raise ValueError("unexpected visible semantic oracle schema")
    if set(value) != BUNDLE_KEYS:
        raise ValueError("visible semantic oracle bundle keys drifted")
    features = torch.as_tensor(value.get("role_features"))
    valid = torch.as_tensor(value.get("valid_mask"), dtype=torch.bool)
    if features.dim() != 4 or tuple(features.shape[-2:]) != (
        len(ROLE_CHANNELS),
        SEMANTIC_CLASS_COUNT,
    ):
        raise ValueError("visible oracle role features must be [N,M,3,16]")
    if tuple(valid.shape) != tuple(features.shape[:2]):
        raise ValueError("visible oracle valid mask must be [N,M]")
    if not bool(torch.isfinite(features).all()) or bool(
        ((features < 0.0) | (features > 1.0)).any()
    ):
        raise ValueError("visible oracle role features must be finite in [0,1]")
    if bool((features[~valid] != 0.0).any()):
        raise ValueError("invalid visible oracle pair leaked nonzero features")
    provenance = value.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("visible oracle provenance is missing")
    if set(provenance) != PROVENANCE_KEYS:
        raise ValueError("visible semantic oracle provenance keys drifted")
    required = {
        "schema": SCHEMA,
        "visibility_source": "decision_time_A_rgb_positive",
        "hidden_gt_cells_zero": True,
        "source_world_semantic_probability_used": False,
        "source_world_semantic_confidence_used": False,
        "oracle_only": True,
        "deployment_allowed": False,
        "student_input_allowed": False,
        "stored_in_history": False,
        "used_for_teacher_winner": False,
        "hidden_truth_used_as_student_input": False,
    }
    for key, expected in required.items():
        if provenance.get(key) != expected:
            raise ValueError(f"visible oracle provenance drifted for {key}")
    patch_resolution = float(provenance.get("patch_resolution_m", float("nan")))
    if not math.isfinite(patch_resolution) or patch_resolution <= 0.0:
        raise ValueError("visible oracle patch resolution is invalid")
    expected_hash = _canonical_sha256(_bundle_hash_payload(value))
    if str(value.get("bundle_sha256", "")) != expected_hash:
        raise ValueError("visible oracle bundle SHA-256 is not reproducible")
    return {
        "role_features": features,
        "valid_mask": valid,
        "bundle_sha256": expected_hash,
        "provenance": dict(provenance),
    }


__all__ = [
    "BUNDLE_KEYS",
    "BUNDLE_KEY",
    "PROVENANCE_KEYS",
    "SCHEMA",
    "build_visible_semantic_role_oracle",
    "validate_visible_semantic_role_oracle",
]
