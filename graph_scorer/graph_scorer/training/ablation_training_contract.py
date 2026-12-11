"""Strict identity contract for controlled structural-ablation training.

The ordinary trainers retain their historical drift-tolerant checkpoint path.
Formal scorer ablations are different: every arm is a fresh full retrain, so a
resume is valid only when the arm, complete effective config, dataset panel,
split and model seed are identical.  This module keeps that fail-closed logic
small and shared by the offline and Lite trainers.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Mapping, Optional

from graph_scorer.model.ablations import (
    apply_scorer_ablation_config,
    resolve_scorer_ablation,
)


ABLATION_TRAINING_CONTRACT_SCHEMA = (
    "collaborative_scorer_ablation_training_contract.v1"
)
ABLATION_PROVENANCE_SCHEMA = "collaborative_scorer_ablation_provenance.v1"


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def is_controlled_ablation_config(config: Any) -> bool:
    """Return whether ``config`` is subject to the strict ablation contract."""

    if not isinstance(config, Mapping):
        return False
    training = config.get("offline_training")
    return bool(
        resolve_scorer_ablation(config).active_names
        or isinstance(config.get("ablation_provenance"), Mapping)
        or (
            isinstance(training, Mapping)
            and training.get("ablation_full_retrain", False) is True
        )
    )


def _arm_name(config: Mapping[str, Any]) -> str:
    ablation = resolve_scorer_ablation(config)
    if not ablation.active_names:
        return "baseline"
    if len(ablation.active_names) != 1:
        return "+".join(ablation.active_names)
    return ablation.active_names[0]


def validate_controlled_ablation_config(
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Validate one effective arm and return its stable identity fields."""

    if not is_controlled_ablation_config(config):
        raise ValueError("config is not a controlled scorer ablation")
    effective = apply_scorer_ablation_config(config)
    if effective != dict(config):
        raise ValueError(
            "controlled ablation config must contain all derived effective values"
        )
    arm = _arm_name(config)
    provenance = config.get("ablation_provenance")
    if provenance is not None:
        if not isinstance(provenance, Mapping):
            raise ValueError("ablation_provenance must be a mapping")
        if provenance.get("schema") != ABLATION_PROVENANCE_SCHEMA:
            raise ValueError("unsupported ablation provenance schema")
        if str(provenance.get("arm", "")) != arm:
            raise ValueError(
                "ablation provenance arm disagrees with effective switches"
            )
        if provenance.get("one_factor_at_a_time") is not True:
            raise ValueError("formal ablation provenance must be one-factor-at-a-time")
        if provenance.get("training_mode") != "fresh_full_retrain":
            raise ValueError("formal ablation must use fresh_full_retrain")
        expected_changed = 0 if arm == "baseline" else 1
        if int(provenance.get("changed_factor_count", -1)) != expected_changed:
            raise ValueError("ablation changed_factor_count is inconsistent")
        base_hash = str(provenance.get("base_config_sha256", "")).lower()
        if len(base_hash) != 64 or any(
            character not in "0123456789abcdef" for character in base_hash
        ):
            raise ValueError("ablation base_config_sha256 is invalid")
    training = config.get("offline_training")
    if isinstance(training, Mapping) and training.get(
        "ablation_full_retrain", False
    ) is True:
        forbidden = {
            "freeze_backbone_epochs": 0,
            "warmup_trainable_prefixes": [],
            "train_only_head_prefixes": [],
        }
        for name, expected in forbidden.items():
            if training.get(name, expected) != expected:
                raise ValueError(
                    f"formal ablation full retrain requires {name}={expected!r}"
                )
    return {
        "arm": arm,
        "effective_config_sha256": _canonical_sha256(dict(config)),
        "provenance_sha256": (
            None if provenance is None else _canonical_sha256(dict(provenance))
        ),
    }


def _overlay_report_sha256(value: Any) -> Optional[str]:
    if not isinstance(value, Mapping) or value.get("enabled") is not True:
        return None
    digest = value.get("report_sha256")
    return None if digest is None else str(digest)


def dataset_resume_identity(dataset_info: Mapping[str, Any]) -> Dict[str, Any]:
    """Select path-independent fields that uniquely bind an offline run."""

    identity = {
        name: dataset_info.get(name)
        for name in (
            "num_total",
            "num_train",
            "num_val",
            "val_ratio",
            "split_by",
            "seed",
            "split_seed",
            "source_files_sha256",
            "train_files_sha256",
            "val_files_sha256",
            "dataset_manifest_sha256",
            "opportunity_target",
            "selection_metric",
            "selection_mode",
            "assignment_selection_metric",
            "assignment_selection_mode",
            "prediction_selection_metric",
            "prediction_selection_mode",
        )
    }
    required = (
        "num_total",
        "num_train",
        "num_val",
        "split_by",
        "seed",
        "split_seed",
        "source_files_sha256",
        "train_files_sha256",
        "val_files_sha256",
    )
    missing = [name for name in required if identity.get(name) is None]
    if missing:
        raise ValueError(
            f"controlled ablation dataset identity missing fields {missing}"
        )
    identity["semantic_target_overlay_report_sha256"] = (
        _overlay_report_sha256(dataset_info.get("semantic_target_overlay"))
    )
    identity["memory_target_overlay_report_sha256"] = (
        _overlay_report_sha256(dataset_info.get("memory_target_overlay"))
    )
    return identity


def build_ablation_training_contract(
    config: Mapping[str, Any],
    *,
    dataset_info: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build the exact contract serialized into a formal checkpoint."""

    if not is_controlled_ablation_config(config):
        return None
    identity = validate_controlled_ablation_config(config)
    dataset_identity = (
        None
        if dataset_info is None
        else dataset_resume_identity(dataset_info)
    )
    return {
        "schema": ABLATION_TRAINING_CONTRACT_SCHEMA,
        **identity,
        "dataset_identity": dataset_identity,
        "dataset_identity_sha256": (
            None
            if dataset_identity is None
            else _canonical_sha256(dataset_identity)
        ),
        "exact_rng_resume_required": True,
        "init_from_forbidden": True,
    }


def require_matching_ablation_training_contract(
    *,
    current_config: Mapping[str, Any],
    checkpoint_config: Mapping[str, Any],
    checkpoint_contract: Any,
    current_dataset_info: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Reject legacy, cross-arm or otherwise non-identical formal resumes."""

    current_controlled = is_controlled_ablation_config(current_config)
    checkpoint_controlled = is_controlled_ablation_config(checkpoint_config)
    if not current_controlled and not checkpoint_controlled:
        raise ValueError("neither side is a controlled scorer ablation")
    if current_controlled != checkpoint_controlled:
        raise RuntimeError(
            "controlled ablation resume refuses a legacy/non-ablation checkpoint"
        )
    current_identity = validate_controlled_ablation_config(current_config)
    checkpoint_identity = validate_controlled_ablation_config(checkpoint_config)
    if checkpoint_identity["arm"] != current_identity["arm"]:
        raise RuntimeError("checkpoint ablation arm differs from current config")
    expected = build_ablation_training_contract(
        current_config, dataset_info=current_dataset_info
    )
    if not isinstance(checkpoint_contract, Mapping):
        raise RuntimeError(
            "controlled ablation checkpoint lacks ablation_training_contract"
        )
    if dict(checkpoint_contract) != expected:
        checkpoint_arm = checkpoint_contract.get("arm")
        expected_arm = None if expected is None else expected.get("arm")
        if checkpoint_arm != expected_arm:
            raise RuntimeError("checkpoint ablation arm differs from current config")
        raise RuntimeError(
            "controlled ablation resume fingerprint differs in config, loss, "
            "dataset, split or seed"
        )
    assert expected is not None
    return expected


__all__ = [
    "ABLATION_PROVENANCE_SCHEMA",
    "ABLATION_TRAINING_CONTRACT_SCHEMA",
    "build_ablation_training_contract",
    "dataset_resume_identity",
    "is_controlled_ablation_config",
    "require_matching_ablation_training_contract",
    "validate_controlled_ablation_config",
]
