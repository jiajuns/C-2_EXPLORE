"""Sparse label-only overlays for hidden semantic completion targets.

The visual E1 samples are large because each file stores a dense team world
belief.  Re-serializing the whole sample merely to add semantic labels wastes
many gigabytes and makes it too easy to confuse an oracle artifact with a
student input.  This module stores only non-zero per-bin semantic class counts
and reconstructs ``spatial_completion.targets.v2`` after the source sample has
been loaded.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import torch

from graph_scorer.training.spatial_completion_losses import (
    SEMANTIC_TARGET_DISTRIBUTION_HARD,
    SEMANTIC_TARGET_DISTRIBUTION_SOFT,
    SPATIAL_TARGET_SCHEMA_V1,
    SPATIAL_TARGET_SCHEMA_V2,
    effective_number_class_weights,
    validate_spatial_completion_targets,
)
from graph_scorer.visual_world_belief import resolve_world_belief_alias


SEMANTIC_TARGET_OVERLAY_SCHEMA_V1 = "spatial_completion.semantic_target_overlay.v1"
SEMANTIC_TARGET_OVERLAY_SCHEMA_V2 = "spatial_completion.semantic_target_overlay.v2"
# Historical alias: callers which do not opt into soft labels still write v1.
SEMANTIC_TARGET_OVERLAY_SCHEMA = SEMANTIC_TARGET_OVERLAY_SCHEMA_V1
SEMANTIC_TARGET_OVERLAY_SCHEMAS = {
    SEMANTIC_TARGET_OVERLAY_SCHEMA_V1,
    SEMANTIC_TARGET_OVERLAY_SCHEMA_V2,
}
SEMANTIC_TARGET_OVERLAY_SUFFIX = ".semantic_target_overlay.pt"
SEMANTIC_TARGET_OVERLAY_REPORT_FILENAME = "semantic_target_overlay_report.json"
SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA_V1 = "future_semantic_target_overlay.report.v1"
SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA_V2 = "future_semantic_target_overlay.report.v2"
SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA = SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA_V1
SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMAS = {
    SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA_V1,
    SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA_V2,
}


def semantic_target_overlay_path(
    overlay_dir: str | Path,
    *,
    dataset_dir: str | Path,
    source_path: str | Path,
) -> Path:
    """Return the collision-free overlay path for one dataset sample."""

    dataset_root = Path(dataset_dir).expanduser().resolve()
    # Preserve a dataset-local symlink's logical path.  Small fixed snapshots
    # commonly consist of symlinks into the immutable full dataset; resolving
    # the final component would incorrectly classify every such source as
    # outside ``dataset_dir``.  ``abspath`` still collapses ``..`` and the
    # relative-to check below prevents lexical traversal.
    source = Path(os.path.abspath(Path(source_path).expanduser()))
    try:
        relative = source.relative_to(dataset_root)
    except ValueError as exc:
        raise ValueError("semantic overlay source must be inside dataset_dir") from exc
    return (
        Path(overlay_dir).expanduser().resolve()
        / relative.parent
        / f"{relative.stem}{SEMANTIC_TARGET_OVERLAY_SUFFIX}"
    )


def _values_equal(left: Any, right: Any) -> bool:
    if torch.is_tensor(left) or torch.is_tensor(right):
        try:
            return bool(torch.equal(torch.as_tensor(left), torch.as_tensor(right)))
        except Exception:
            return False
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return False
        if set(left) != set(right):
            return False
        return all(_values_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
            return False
        return len(left) == len(right) and all(
            _values_equal(a, b) for a, b in zip(left, right)
        )
    return bool(left == right)


def _snapshot_id(sample: Mapping[str, Any]) -> str:
    belief = resolve_world_belief_alias(sample, required=True)
    assert belief is not None
    value = str(belief.get("snapshot_id", "")).strip()
    if not value:
        raise ValueError("semantic target overlay requires a world-belief snapshot_id")
    return value


def build_semantic_target_overlay(
    *,
    sample: Mapping[str, Any],
    upgraded_targets: Mapping[str, Any],
    source_relative_path: str | Path,
) -> Dict[str, Any]:
    """Compress the semantic-only delta between v1 and validated v2 targets."""

    base = sample.get("spatial_completion_targets")
    if not isinstance(base, Mapping) or base.get("schema") != SPATIAL_TARGET_SCHEMA_V1:
        raise ValueError("semantic target overlay requires v1 source targets")
    if upgraded_targets.get("schema") != SPATIAL_TARGET_SCHEMA_V2:
        raise ValueError("semantic target overlay requires v2 upgraded targets")
    validate_spatial_completion_targets(base)
    resolved = validate_spatial_completion_targets(upgraded_targets)

    for key, value in base.items():
        if key == "schema":
            continue
        if key == "label_provenance":
            upgraded_provenance = upgraded_targets.get("label_provenance")
            if not isinstance(value, Mapping) or not isinstance(
                upgraded_provenance, Mapping
            ):
                raise ValueError("semantic target provenance must be mappings")
            for provenance_key, provenance_value in value.items():
                if provenance_key not in upgraded_provenance or not _values_equal(
                    provenance_value, upgraded_provenance[provenance_key]
                ):
                    raise ValueError(
                        "semantic target overlay cannot alter v1 label provenance"
                    )
            continue
        if key not in upgraded_targets or not _values_equal(
            value, upgraded_targets[key]
        ):
            raise ValueError(f"semantic target overlay cannot alter v1 field {key!r}")

    base_provenance = dict(base["label_provenance"])
    upgraded_provenance = dict(upgraded_targets["label_provenance"])
    provenance_delta = {
        key: value
        for key, value in upgraded_provenance.items()
        if key not in base_provenance
    }
    if provenance_delta.get("hidden_semantic_ground_truth_used_as_student_input") is not False:
        raise ValueError("semantic target overlay must remain label-only")

    semantic_count = resolved["hidden_semantic_class_count"].detach().cpu()
    semantic_valid = resolved["hidden_semantic_valid_count"].detach().cpu()
    distribution = str(
        upgraded_provenance.get(
            "semantic_target_distribution",
            SEMANTIC_TARGET_DISTRIBUTION_HARD,
        )
    )
    soft_target = distribution == SEMANTIC_TARGET_DISTRIBUTION_SOFT
    if distribution not in {
        SEMANTIC_TARGET_DISTRIBUTION_HARD,
        SEMANTIC_TARGET_DISTRIBUTION_SOFT,
    }:
        raise ValueError("semantic target distribution is unsupported")
    if soft_target:
        if upgraded_provenance.get("semantic_target_mass_semantics") != (
            "expected_class_count_per_future_observed_cell"
        ):
            raise ValueError("soft semantic target mass semantics are missing")
        stored_values = semantic_count.to(torch.float32)
        schema = SEMANTIC_TARGET_OVERLAY_SCHEMA_V2
        value_field = "semantic_class_mass"
    else:
        rounded = semantic_count.round()
        if not torch.equal(semantic_count, rounded):
            raise ValueError("semantic target counts must be integers")
        if bool((rounded < 0).any()) or bool((rounded > 255).any()):
            raise ValueError("semantic target counts exceed compact uint8 storage")
        stored_values = rounded.to(torch.uint8)
        schema = SEMANTIC_TARGET_OVERLAY_SCHEMA_V1
        value_field = "semantic_class_count"
    nonzero_bins = semantic_valid > 0
    indices = nonzero_bins.nonzero(as_tuple=False)
    class_last = stored_values.permute(0, 1, 3, 4, 2)
    sparse_values = class_last[nonzero_bins]
    if indices.shape[0] != sparse_values.shape[0]:
        raise RuntimeError("semantic target sparse encoding is inconsistent")

    relative = Path(source_relative_path)
    if relative.is_absolute() or ".." in relative.parts or not relative.name:
        raise ValueError("semantic overlay source path must be a safe relative path")
    overlay = {
        "schema": schema,
        "source_relative_path": relative.as_posix(),
        "world_belief_snapshot_id": _snapshot_id(sample),
        "target_shape": list(resolved["hidden_cell_count"].shape),
        "hidden_semantic_class_indices": resolved[
            "hidden_semantic_class_indices"
        ].detach().cpu().to(torch.int16),
        "semantic_ontology_sha256": str(
            upgraded_targets["semantic_ontology_sha256"]
        ),
        "label_provenance_delta": provenance_delta,
        "semantic_bin_indices": indices.to(torch.int16),
        "oracle_raster_included": False,
        "student_input_included": False,
    }
    overlay[value_field] = sparse_values
    return overlay


def apply_semantic_target_overlay(
    sample: Mapping[str, Any],
    overlay: Mapping[str, Any],
    *,
    expected_source_relative_path: str | Path,
) -> Dict[str, Any]:
    """Merge one sparse semantic overlay while proving the v1 base is unchanged."""

    common_fields = {
        "schema",
        "source_relative_path",
        "world_belief_snapshot_id",
        "target_shape",
        "hidden_semantic_class_indices",
        "semantic_ontology_sha256",
        "label_provenance_delta",
        "semantic_bin_indices",
        "oracle_raster_included",
        "student_input_included",
    }
    if not isinstance(overlay, Mapping) or overlay.get("schema") not in (
        SEMANTIC_TARGET_OVERLAY_SCHEMAS
    ):
        raise ValueError("unsupported semantic target overlay schema")
    schema = str(overlay["schema"])
    value_field = (
        "semantic_class_count"
        if schema == SEMANTIC_TARGET_OVERLAY_SCHEMA_V1
        else "semantic_class_mass"
    )
    allowed = common_fields | {value_field}
    missing = sorted(allowed - set(overlay))
    unexpected = sorted(set(overlay) - allowed)
    if missing or unexpected:
        raise ValueError(
            "semantic target overlay fields differ from its schema: "
            f"missing={missing}, unexpected={unexpected}"
        )
    if overlay.get("oracle_raster_included") is not False or overlay.get(
        "student_input_included"
    ) is not False:
        raise ValueError("semantic target overlay must not contain student/oracle maps")
    delta = overlay.get("label_provenance_delta")
    if not isinstance(delta, Mapping):
        raise ValueError("semantic target overlay provenance delta must be a mapping")
    distribution = str(
        delta.get(
            "semantic_target_distribution",
            SEMANTIC_TARGET_DISTRIBUTION_HARD,
        )
    )
    if schema == SEMANTIC_TARGET_OVERLAY_SCHEMA_V2:
        if (
            distribution != SEMANTIC_TARGET_DISTRIBUTION_SOFT
            or delta.get("semantic_target_mass_semantics")
            != "expected_class_count_per_future_observed_cell"
            or delta.get("semantic_selected_probability_renormalized") is not True
            or delta.get("semantic_multinomial_combinatorial_constant_valid")
            is not False
        ):
            raise ValueError("v2 soft semantic overlay provenance is invalid")
    elif distribution != SEMANTIC_TARGET_DISTRIBUTION_HARD:
        raise ValueError("v1 semantic overlay cannot claim soft class mass")

    expected_relative = Path(expected_source_relative_path)
    if expected_relative.is_absolute() or ".." in expected_relative.parts:
        raise ValueError("expected semantic overlay source path must be relative")
    if str(overlay.get("source_relative_path", "")) != expected_relative.as_posix():
        raise ValueError("semantic target overlay source path differs from sample")
    if str(overlay.get("world_belief_snapshot_id", "")) != _snapshot_id(sample):
        raise ValueError("semantic target overlay snapshot differs from sample")

    base = sample.get("spatial_completion_targets")
    if not isinstance(base, Mapping) or base.get("schema") != SPATIAL_TARGET_SCHEMA_V1:
        raise ValueError("semantic target overlay can only upgrade v1 targets")
    resolved_base = validate_spatial_completion_targets(base)
    target_shape = tuple(int(value) for value in overlay.get("target_shape", ()))
    if target_shape != tuple(resolved_base["hidden_cell_count"].shape):
        raise ValueError("semantic target overlay shape differs from sample")
    if len(target_shape) != 4:
        raise ValueError("semantic target overlay requires [N,M,H,W] base bins")
    n, m, height, width = target_shape

    class_indices = torch.as_tensor(
        overlay.get("hidden_semantic_class_indices")
    ).to(torch.long)
    if (
        class_indices.dim() != 1
        or class_indices.numel() <= 1
        or bool((class_indices < 0).any())
        or int(torch.unique(class_indices).numel()) != int(class_indices.numel())
    ):
        raise ValueError("semantic target overlay class indices are invalid")
    ontology_hash = str(overlay.get("semantic_ontology_sha256", ""))
    if len(ontology_hash) != 64:
        raise ValueError("semantic target overlay ontology hash is invalid")

    indices = torch.as_tensor(overlay.get("semantic_bin_indices")).to(torch.long)
    counts = torch.as_tensor(overlay.get(value_field)).to(torch.float64)
    if indices.dim() != 2 or tuple(indices.shape[1:]) != (4,):
        raise ValueError("semantic target overlay bin indices must be [K,4]")
    if tuple(counts.shape) != (indices.shape[0], class_indices.numel()):
        raise ValueError("semantic target overlay sparse counts do not align")
    if not bool(torch.isfinite(counts).all()) or bool((counts < 0).any()):
        raise ValueError("semantic target overlay counts must be finite/non-negative")
    if schema == SEMANTIC_TARGET_OVERLAY_SCHEMA_V1:
        if not torch.equal(counts, counts.round()) or bool((counts > 255).any()):
            raise ValueError("v1 semantic target overlay requires uint8-range counts")
    if indices.numel():
        bounds = torch.tensor((n, m, height, width), dtype=torch.long)
        if bool((indices < 0).any()) or bool((indices >= bounds).any()):
            raise ValueError("semantic target overlay bin index is out of range")
        flat = (
            ((indices[:, 0] * m + indices[:, 1]) * height + indices[:, 2])
            * width
            + indices[:, 3]
        )
        if int(torch.unique(flat).numel()) != int(flat.numel()):
            raise ValueError("semantic target overlay has duplicate bin indices")

    semantic_count = torch.zeros(
        (n, m, int(class_indices.numel()), height, width), dtype=torch.float64
    )
    if indices.numel():
        semantic_count[
            indices[:, 0], indices[:, 1], :, indices[:, 2], indices[:, 3]
        ] = counts
    semantic_valid = semantic_count.sum(dim=2)
    semantic_target = torch.where(
        semantic_valid.unsqueeze(2) > 0,
        semantic_count / semantic_valid.unsqueeze(2).clamp_min(1.0),
        torch.zeros_like(semantic_count),
    )

    provenance = dict(base["label_provenance"])
    for key, value in delta.items():
        if key in provenance and not _values_equal(provenance[key], value):
            raise ValueError("semantic target overlay changes base provenance")
        provenance[key] = value
    upgraded = dict(base)
    upgraded.update(
        {
            "schema": SPATIAL_TARGET_SCHEMA_V2,
            "label_provenance": provenance,
            "hidden_semantic_class_count": semantic_count,
            "hidden_semantic_valid_count": semantic_valid,
            "hidden_semantic_target": semantic_target,
            "hidden_semantic_supervision_mask": semantic_valid > 0,
            "hidden_semantic_class_indices": class_indices,
            "semantic_ontology_sha256": ontology_hash,
        }
    )
    validate_spatial_completion_targets(upgraded)
    merged = dict(sample)
    merged["spatial_completion_targets"] = upgraded
    return merged


def summarize_semantic_overlay_class_mass(
    *,
    overlay_dir: str | Path,
    dataset_dir: str | Path,
    source_paths: Sequence[str | Path],
) -> Dict[str, Any]:
    """Accumulate class mass from only the selected split's sparse overlays.

    This intentionally does not read or materialize the large source samples.
    It is used only when class balancing is explicitly enabled; the default
    training path performs no extra scan.
    """

    if not source_paths:
        raise ValueError("semantic class-mass summary requires a non-empty split")
    expected_indices = None
    expected_ontology = None
    class_mass = None
    supervised_bins = 0
    soft_overlay_count = 0
    for source_path in source_paths:
        path = semantic_target_overlay_path(
            overlay_dir,
            dataset_dir=dataset_dir,
            source_path=source_path,
        )
        overlay = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(overlay, Mapping):
            raise TypeError(f"semantic overlay {path} must be a mapping")
        schema = overlay.get("schema")
        if schema not in SEMANTIC_TARGET_OVERLAY_SCHEMAS:
            raise ValueError(f"semantic overlay {path} has an unsupported schema")
        indices = torch.as_tensor(
            overlay.get("hidden_semantic_class_indices"), dtype=torch.long
        )
        if (
            indices.dim() != 1
            or indices.numel() <= 1
            or bool((indices < 0).any())
            or int(torch.unique(indices).numel()) != int(indices.numel())
        ):
            raise ValueError(f"semantic overlay {path} class indices are invalid")
        ontology = str(overlay.get("semantic_ontology_sha256", ""))
        if len(ontology) != 64:
            raise ValueError(f"semantic overlay {path} ontology hash is invalid")
        if expected_indices is None:
            expected_indices = indices.clone()
            expected_ontology = ontology
            class_mass = torch.zeros(indices.numel(), dtype=torch.float64)
        elif not torch.equal(indices, expected_indices) or ontology != expected_ontology:
            raise ValueError(
                "semantic overlay class order/ontology differs within training split"
            )

        value_field = (
            "semantic_class_count"
            if schema == SEMANTIC_TARGET_OVERLAY_SCHEMA_V1
            else "semantic_class_mass"
        )
        values = torch.as_tensor(overlay.get(value_field)).to(torch.float64)
        bin_indices = torch.as_tensor(overlay.get("semantic_bin_indices"))
        if (
            values.dim() != 2
            or values.shape[1] != indices.numel()
            or bin_indices.dim() != 2
            or tuple(bin_indices.shape[1:]) != (4,)
            or values.shape[0] != bin_indices.shape[0]
        ):
            raise ValueError(f"semantic overlay {path} sparse values do not align")
        if not bool(torch.isfinite(values).all()) or bool((values < 0).any()):
            raise ValueError(f"semantic overlay {path} class mass is invalid")
        if schema == SEMANTIC_TARGET_OVERLAY_SCHEMA_V1:
            if not torch.equal(values, values.round()):
                raise ValueError(f"semantic overlay {path} v1 counts are fractional")
        else:
            provenance = overlay.get("label_provenance_delta")
            if (
                not isinstance(provenance, Mapping)
                or provenance.get("semantic_target_distribution")
                != SEMANTIC_TARGET_DISTRIBUTION_SOFT
                or provenance.get("semantic_target_mass_semantics")
                != "expected_class_count_per_future_observed_cell"
            ):
                raise ValueError(f"semantic overlay {path} soft provenance is invalid")
            soft_overlay_count += 1
        if values.numel() and bool((values.sum(dim=1) <= 0).any()):
            raise ValueError(f"semantic overlay {path} contains an empty sparse bin")
        assert class_mass is not None
        class_mass += values.sum(dim=0)
        supervised_bins += int(values.shape[0])

    assert expected_indices is not None and class_mass is not None
    if supervised_bins <= 0 or not bool((class_mass > 0).any()):
        raise ValueError("training split contains no semantic supervision")
    return {
        "class_indices": expected_indices,
        "class_mass": class_mass,
        "overlay_count": len(source_paths),
        "supervised_bin_count": supervised_bins,
        "soft_overlay_count": soft_overlay_count,
        "semantic_ontology_sha256": expected_ontology,
    }


def resolve_semantic_class_balance(
    config: Any,
    *,
    split_summary: Mapping[str, Any] | None = None,
) -> tuple[torch.Tensor | None, Dict[str, Any]]:
    """Resolve an opt-in manual/effective-number class-balance contract."""

    if config is None:
        return None, {"enabled": False, "mode": "none"}
    if not isinstance(config, Mapping):
        raise ValueError("semantic_class_balance must be a mapping")
    allowed = {
        "mode",
        "class_weights",
        "effective_number_beta",
        "normalize_positive_mean",
        "source",
    }
    unexpected = sorted(set(config) - allowed)
    if unexpected:
        raise ValueError(
            f"semantic_class_balance contains unexpected fields {unexpected}"
        )
    mode = str(config.get("mode", "none")).strip().lower()
    if mode == "none":
        if set(config) - {"mode"}:
            raise ValueError("semantic class-balance options require an enabled mode")
        return None, {"enabled": False, "mode": "none"}
    if mode not in {"manual", "effective_number"}:
        raise ValueError("semantic class-balance mode must be none/manual/effective_number")
    if not isinstance(split_summary, Mapping):
        raise ValueError(
            "enabled semantic class balancing requires training-split statistics"
        )
    indices = torch.as_tensor(split_summary.get("class_indices"), dtype=torch.long)
    mass = torch.as_tensor(split_summary.get("class_mass"), dtype=torch.float64)
    if indices.dim() != 1 or mass.shape != indices.shape or indices.numel() <= 1:
        raise ValueError("training-split semantic class statistics are invalid")
    normalize = config.get("normalize_positive_mean", True)
    if not isinstance(normalize, bool):
        raise ValueError("normalize_positive_mean must be boolean")

    if mode == "manual":
        if "effective_number_beta" in config or "source" in config:
            raise ValueError("manual semantic class weights reject effective-number fields")
        raw_weights = config.get("class_weights")
        if isinstance(raw_weights, Mapping):
            try:
                keyed = {int(key): float(value) for key, value in raw_weights.items()}
            except (TypeError, ValueError) as exc:
                raise ValueError("manual semantic class weights are invalid") from exc
            expected_keys = set(int(value) for value in indices.tolist())
            if set(keyed) != expected_keys:
                raise ValueError(
                    "manual semantic class-weight IDs differ from overlay class IDs"
                )
            weights = torch.tensor(
                [keyed[int(value)] for value in indices.tolist()],
                dtype=torch.float64,
            )
        elif isinstance(raw_weights, Sequence) and not isinstance(
            raw_weights, (str, bytes)
        ):
            weights = torch.as_tensor(raw_weights, dtype=torch.float64)
        else:
            raise ValueError("manual mode requires semantic class_weights")
        if weights.shape != indices.shape:
            raise ValueError("manual semantic class weights do not align with classes")
        if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
            raise ValueError("manual semantic class weights must be finite/non-negative")
        positive = weights > 0
        if not bool(positive.any()):
            raise ValueError("at least one manual semantic class weight must be positive")
        if normalize:
            weights[positive] = weights[positive] / weights[positive].mean()
        beta = None
        source = "configured"
    else:
        if "class_weights" in config:
            raise ValueError("effective-number mode rejects manual class_weights")
        source = str(config.get("source", "train_split"))
        if source != "train_split":
            raise ValueError("effective-number source must be train_split")
        beta = float(config.get("effective_number_beta", 0.999))
        weights = effective_number_class_weights(
            mass, beta=beta, normalize=normalize
        )

    return weights, {
        "enabled": True,
        "mode": mode,
        "source": source,
        "class_indices": [int(value) for value in indices.tolist()],
        "training_split_class_mass": [float(value) for value in mass.tolist()],
        "resolved_class_weights": [float(value) for value in weights.tolist()],
        "normalize_positive_mean": normalize,
        "effective_number_beta": beta,
        "overlay_count": int(split_summary.get("overlay_count", 0)),
        "supervised_bin_count": int(
            split_summary.get("supervised_bin_count", 0)
        ),
        "semantic_ontology_sha256": str(
            split_summary.get("semantic_ontology_sha256", "")
        ),
    }


__all__ = [
    "SEMANTIC_TARGET_OVERLAY_SCHEMA",
    "SEMANTIC_TARGET_OVERLAY_SCHEMA_V1",
    "SEMANTIC_TARGET_OVERLAY_SCHEMA_V2",
    "SEMANTIC_TARGET_OVERLAY_SCHEMAS",
    "SEMANTIC_TARGET_OVERLAY_REPORT_FILENAME",
    "SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA",
    "SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA_V1",
    "SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA_V2",
    "SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMAS",
    "SEMANTIC_TARGET_OVERLAY_SUFFIX",
    "apply_semantic_target_overlay",
    "build_semantic_target_overlay",
    "semantic_target_overlay_path",
    "resolve_semantic_class_balance",
    "summarize_semantic_overlay_class_mass",
]
