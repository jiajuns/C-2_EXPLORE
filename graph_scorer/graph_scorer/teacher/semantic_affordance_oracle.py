"""RGB-supported OBB-GT upper bound for Semantic Affordance Token v22."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping

import torch

from graph_scorer.model.semantic_affordance_token import (
    ONTOLOGY_NAMES,
    ROLE_NAMES,
    SCHEMA as TOKEN_SCHEMA,
    USEFUL_CLASS_INDICES,
    USEFUL_CLASS_NAMES,
    affordance_role_contract,
    extract_semantic_affordance_features,
)
from graph_scorer.teacher.visible_semantic_oracle import (
    _canonical_sha256,
    _class_bitmask_tensor,
    _rgb_visible_mask,
    _tensor_payload,
    _visible_gt_probability,
)
from graph_scorer.visual_world_belief import lazy_crop_pair_patches


SCHEMA = "privileged_visible_semantic_affordance_oracle.v2"
BUNDLE_KEY = "privileged_visible_semantic_affordance_oracle"
BUNDLE_KEYS = frozenset(
    {"schema", "role_features", "valid_mask", "provenance", "bundle_sha256"}
)
PROVENANCE_KEYS = frozenset(
    {
        "schema",
        "token_schema",
        "privileged_semantic_grid_sha256",
        "privileged_class_bitmask_sha256",
        "world_snapshot_id",
        "world_hard_map_sha256",
        "ontology_names",
        "useful_class_indices",
        "useful_class_names",
        "role_names",
        "role_contract",
        "visibility_source",
        "semantic_probability",
        "semantic_feature_definition",
        "support_control_definition",
        "zero_gt_visible_fallback_class",
        "oracle_confidence",
        "semantic_confidence_used",
        "hidden_gt_cells_zero",
        "source_world_semantic_probability_used",
        "source_world_semantic_confidence_used",
        "visible_support_cell_count",
        "visible_gt_class_cell_counts",
        "visible_gt_multilabel_cell_count",
        "visible_gt_multilabel_rate",
        "role_nonempty_pair_counts",
        "role_visible_cell_counts",
        "role_useful_mass_nonzero_pair_counts",
        "visible_mask",
        "anchors",
        "gain_path_patch",
        "role_mask",
        "patch_size",
        "patch_resolution_m",
        "oracle_only",
        "deployment_allowed",
        "student_input_allowed",
        "stored_in_history",
        "used_for_teacher_winner",
        "hidden_truth_used_as_student_input",
    }
)


def _hash_payload(bundle: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "schema": bundle["schema"],
        "role_features": _tensor_payload(bundle["role_features"]),
        "valid_mask": _tensor_payload(bundle["valid_mask"]),
        "provenance": dict(bundle["provenance"]),
    }


def build_visible_semantic_affordance_oracle(
    sample: Mapping[str, Any],
    privileged_semantic_grid: Mapping[str, Any],
    *,
    patch_size: int,
    patch_resolution_m: float,
) -> Dict[str, Any]:
    """Build a label-isolated, decision-time-visible OBB-GT upper bound."""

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
    names = tuple(
        str(value) for value in privileged_semantic_grid.get("ontology_names", ())
    )
    if names != ONTOLOGY_NAMES:
        raise ValueError("affordance oracle requires the frozen indoor16 ontology")
    bitmask = _class_bitmask_tensor(
        privileged_semantic_grid.get("class_bitmask")
    )
    if bitmask.dim() != 2:
        raise ValueError("privileged semantic class bitmask must be [H,W]")

    world = sample.get("visual_world_belief")
    if not isinstance(world, Mapping):
        raise ValueError("affordance oracle requires decision-time visual belief")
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
    features, valid, role_masks = extract_semantic_affordance_features(
        crops["semantic_patch"],
        crops["rgb_availability"],
        gain_patch,
        crops["patch_valid_mask"],
        patch_resolution_m=float(patch_resolution_m),
    )
    features = features.detach().cpu().to(torch.float32)
    valid = valid.detach().cpu().bool()
    role_masks = role_masks.detach().cpu().to(torch.float32)
    rgb_patch = (
        torch.as_tensor(crops["rgb_availability"], dtype=torch.float32)
        .detach()
        .cpu()
        > 0.0
    )
    if tuple(features.shape[:2]) != tuple(anchors.shape[:2]):
        raise RuntimeError("affordance oracle role features do not align with anchors")

    bits = torch.arange(len(ONTOLOGY_NAMES), dtype=torch.long).view(-1, 1, 1)
    active_gt = ((bitmask.unsqueeze(0) & (1 << bits)) != 0) & visible.unsqueeze(0)
    class_visible_counts = {
        ONTOLOGY_NAMES[index]: int(active_gt[index].sum().item())
        for index in range(len(ONTOLOGY_NAMES))
    }
    label_count = active_gt.sum(dim=0)
    visible_count = int(visible.sum().item())
    multilabel_count = int((label_count > 1).sum().item())
    role_nonempty = role_masks.sum(dim=(-2, -1)) > 0.0
    role_visible_counts = (
        role_masks * rgb_patch.to(dtype=role_masks.dtype)
    ).sum(dim=(-2, -1))
    role_useful_nonzero = features.sum(dim=-1) > 0.0

    provenance = {
        "schema": SCHEMA,
        "token_schema": TOKEN_SCHEMA,
        "privileged_semantic_grid_sha256": str(
            privileged_semantic_grid.get("grid_sha256")
        ),
        "privileged_class_bitmask_sha256": str(
            grid_provenance.get("class_bitmask_sha256")
        ),
        "world_snapshot_id": str(world.get("snapshot_id", "")),
        "world_hard_map_sha256": str(world.get("hard_map_sha256", "")),
        "ontology_names": list(ONTOLOGY_NAMES),
        "useful_class_indices": list(USEFUL_CLASS_INDICES),
        "useful_class_names": list(USEFUL_CLASS_NAMES),
        "role_names": list(ROLE_NAMES),
        "role_contract": affordance_role_contract(),
        "visibility_source": "decision_time_A_rgb_positive",
        "semantic_probability": "uniform_over_visible_gt_multilabel_bits",
        "semantic_feature_definition": (
            "sum(role*rgb_visible*P_useful_class)/sum(role)"
        ),
        "support_control_definition": (
            "sum(role*rgb_visible*gain_path_channel)/sum(role)"
        ),
        "zero_gt_visible_fallback_class": "other_object",
        "oracle_confidence": "not_used",
        "semantic_confidence_used": False,
        "hidden_gt_cells_zero": True,
        "source_world_semantic_probability_used": False,
        "source_world_semantic_confidence_used": False,
        "visible_support_cell_count": visible_count,
        "visible_gt_class_cell_counts": class_visible_counts,
        "visible_gt_multilabel_cell_count": multilabel_count,
        "visible_gt_multilabel_rate": (
            float(multilabel_count / visible_count) if visible_count else 0.0
        ),
        "role_nonempty_pair_counts": {
            name: int(role_nonempty[:, :, index].sum().item())
            for index, name in enumerate(ROLE_NAMES)
        },
        "role_visible_cell_counts": {
            name: int(role_visible_counts[:, :, index].sum().item())
            for index, name in enumerate(ROLE_NAMES)
        },
        "role_useful_mass_nonzero_pair_counts": {
            name: int(role_useful_nonzero[:, :, index].sum().item())
            for index, name in enumerate(ROLE_NAMES)
        },
        "visible_mask": _tensor_payload(visible),
        "anchors": _tensor_payload(anchors),
        "gain_path_patch": _tensor_payload(gain_patch),
        "role_mask": _tensor_payload(role_masks),
        "patch_size": int(patch_size),
        "patch_resolution_m": float(patch_resolution_m),
        "oracle_only": True,
        "deployment_allowed": False,
        "student_input_allowed": False,
        "stored_in_history": False,
        "used_for_teacher_winner": False,
        "hidden_truth_used_as_student_input": False,
    }
    bundle: Dict[str, Any] = {
        "schema": SCHEMA,
        "role_features": features,
        "valid_mask": valid,
        "provenance": provenance,
    }
    bundle["bundle_sha256"] = _canonical_sha256(_hash_payload(bundle))
    validate_visible_semantic_affordance_oracle(bundle)
    return bundle


def validate_visible_semantic_affordance_oracle(
    value: Mapping[str, Any],
) -> Dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != SCHEMA:
        raise ValueError("unexpected visible semantic affordance oracle schema")
    if set(value) != BUNDLE_KEYS:
        raise ValueError("semantic affordance oracle bundle keys drifted")
    features = torch.as_tensor(value.get("role_features"))
    valid = torch.as_tensor(value.get("valid_mask"), dtype=torch.bool)
    if features.dim() != 4 or tuple(features.shape[-2:]) != (
        len(ROLE_NAMES),
        len(USEFUL_CLASS_INDICES),
    ):
        raise ValueError("semantic affordance oracle features must be [N,M,3,10]")
    if tuple(valid.shape) != tuple(features.shape[:2]):
        raise ValueError("semantic affordance oracle valid mask must be [N,M]")
    if not bool(torch.isfinite(features).all()) or bool(
        ((features < 0.0) | (features > 1.0)).any()
    ):
        raise ValueError("semantic affordance oracle features must lie in [0,1]")
    if bool((features[~valid] != 0.0).any()):
        raise ValueError("invalid affordance pair leaked nonzero features")
    provenance = value.get("provenance")
    if not isinstance(provenance, Mapping) or set(provenance) != PROVENANCE_KEYS:
        raise ValueError("semantic affordance oracle provenance keys drifted")
    required = {
        "schema": SCHEMA,
        "token_schema": TOKEN_SCHEMA,
        "ontology_names": list(ONTOLOGY_NAMES),
        "useful_class_indices": list(USEFUL_CLASS_INDICES),
        "useful_class_names": list(USEFUL_CLASS_NAMES),
        "role_names": list(ROLE_NAMES),
        "role_contract": affordance_role_contract(),
        "visibility_source": "decision_time_A_rgb_positive",
        "semantic_feature_definition": (
            "sum(role*rgb_visible*P_useful_class)/sum(role)"
        ),
        "support_control_definition": (
            "sum(role*rgb_visible*gain_path_channel)/sum(role)"
        ),
        "oracle_confidence": "not_used",
        "semantic_confidence_used": False,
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
            raise ValueError(f"semantic affordance provenance drifted for {key}")
    resolution = float(provenance.get("patch_resolution_m", float("nan")))
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("semantic affordance patch resolution is invalid")
    for name in (
        "role_nonempty_pair_counts",
        "role_visible_cell_counts",
        "role_useful_mass_nonzero_pair_counts",
    ):
        counts = provenance.get(name)
        if not isinstance(counts, Mapping) or set(counts) != set(ROLE_NAMES):
            raise ValueError(f"semantic affordance {name} drifted")
        if any(isinstance(value, bool) or int(value) < 0 for value in counts.values()):
            raise ValueError(f"semantic affordance {name} must be non-negative")
    multilabel_rate = float(provenance.get("visible_gt_multilabel_rate", -1.0))
    if not 0.0 <= multilabel_rate <= 1.0:
        raise ValueError("visible GT multilabel rate is invalid")
    expected_hash = _canonical_sha256(_hash_payload(value))
    if str(value.get("bundle_sha256", "")) != expected_hash:
        raise ValueError("semantic affordance bundle SHA-256 is not reproducible")
    return {
        "role_features": features,
        "valid_mask": valid,
        "bundle_sha256": expected_hash,
        "provenance": dict(provenance),
    }


__all__ = [
    "BUNDLE_KEY",
    "SCHEMA",
    "build_visible_semantic_affordance_oracle",
    "validate_visible_semantic_affordance_oracle",
]
