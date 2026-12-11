"""Fail-closed provenance helpers for formal joint-all-head training.

The formal selector must bind a checkpoint to more than its selection-policy
subtree.  This module provides one canonical digest for the fully resolved
training config and one content-addressed digest for an exact teacher-file
panel.  Both helpers are intentionally independent of YAML formatting and
machine-specific absolute dataset paths.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence


JOINT_RESOLVED_CONFIG_PROVENANCE_SCHEMA = (
    "joint_all_head_resolved_config_provenance.v1"
)
TEACHER_FILE_PANEL_HASH_SCHEMA = "teacher_file_relative_path_size_panel.v1"
TEACHER_FILE_CONTENT_PANEL_HASH_SCHEMA = "teacher_file_content_panel.v2"

_DYNAMIC_SCALE_FIELDS = {
    "loss.opportunity_label_scale": (
        "opportunity_label_scale",
        "resolved_opportunity_label_scale",
    ),
    "loss.opportunity_physical_label_scale": (
        "opportunity_physical_label_scale",
        "resolved_opportunity_physical_label_scale",
    ),
}


def canonical_sha256(value: Any) -> str:
    """Hash a JSON-compatible value independently of mapping order."""

    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def teacher_file_panel_sha256(
    files: Sequence[Path],
    *,
    dataset_dir: Path,
    digest_cache: Optional[MutableMapping[Path, str]] = None,
) -> str:
    """Hash ordered relative paths, byte sizes, and exact sample contents.

    A path/size-only inventory cannot detect an in-place replacement with the
    same serialized byte length.  Content hashes make the split identity
    suitable for promotion-time provenance checks.  ``digest_cache`` avoids
    re-reading samples shared by source/train/validation panel calculations.
    """

    # Identity is the path *as exposed by the materialized dataset*.  Formal
    # datasets intentionally use relative symlinks into immutable collection
    # shards, so resolving them first would move the lexical path outside
    # ``dataset_dir`` and falsely reject every valid sample.  File reads and
    # ``stat`` still follow the symlink, binding the exact target bytes.
    root = Path(dataset_dir).expanduser().absolute()
    cache: MutableMapping[Path, str]
    cache = {} if digest_cache is None else digest_cache
    panel = []
    normalized = sorted(
        (Path(raw_path).expanduser().absolute() for raw_path in files),
        key=lambda path: path.as_posix(),
    )
    for path in normalized:
        try:
            relative = path.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"teacher sample is outside dataset_dir: {path}"
            ) from exc
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = cache.get(path)
        if digest is None:
            digest = sha256_file(path)
            cache[path] = digest
        panel.append(
            {
                "relative_path": relative.as_posix(),
                "size_bytes": int(path.stat().st_size),
                "sha256": digest,
            }
        )
    payload = json.dumps(
        panel,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def teacher_file_inventory_sha256(
    files: Sequence[Path], *, dataset_dir: Path
) -> str:
    """Reproduce the legacy relative-path/byte-size panel identity.

    Existing non-formal resume contracts use this digest.  Formal promotion
    checks it for split membership compatibility and additionally requires the
    content-addressed v2 digest above, so strengthening formal provenance does
    not silently invalidate unrelated historical resume checkpoints.
    """

    root = Path(dataset_dir).expanduser().absolute()
    panel = []
    normalized = [
        Path(raw_path).expanduser().absolute() for raw_path in files
    ]
    for path in normalized:
        try:
            relative = path.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"teacher sample is outside dataset_dir: {path}"
            ) from exc
        if not path.is_file():
            raise FileNotFoundError(path)
        panel.append(
            {
                "relative_path": relative.as_posix(),
                "size_bytes": int(path.stat().st_size),
            }
        )
    payload = json.dumps(
        panel,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _positive_finite(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"resolved config {name} must be a positive number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"resolved config {name} must be a positive number"
        ) from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"resolved config {name} must be finite and positive")
    return number


def resolved_config_provenance(
    config: Mapping[str, Any],
    *,
    opportunity_scale_audit: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Bind the entire resolved config, including train-derived scales.

    ``opportunity_label_scale`` and its physical counterpart are intentionally
    dynamic: formal training recomputes them from the exact training split.
    They are not removed from the config digest.  Instead they are recorded
    explicitly and, when the scale audit is available, cross-checked against
    that independently written audit before any checkpoint can be saved.
    """

    if not isinstance(config, Mapping):
        raise TypeError("resolved joint config must be a mapping")
    loss = config.get("loss")
    if not isinstance(loss, Mapping):
        raise ValueError("resolved joint config has no loss mapping")

    dynamic_scales: Dict[str, float] = {}
    for qualified_name, (config_key, audit_key) in _DYNAMIC_SCALE_FIELDS.items():
        value = _positive_finite(loss.get(config_key), name=qualified_name)
        dynamic_scales[qualified_name] = value
        if opportunity_scale_audit is not None:
            audited = _positive_finite(
                opportunity_scale_audit.get(audit_key),
                name=f"opportunity scale audit {audit_key}",
            )
            if not math.isclose(value, audited, rel_tol=0.0, abs_tol=1.0e-12):
                raise ValueError(
                    f"resolved config {qualified_name} disagrees with its "
                    "train-split scale audit"
                )

    provenance = {
        "schema": JOINT_RESOLVED_CONFIG_PROVENANCE_SCHEMA,
        "canonical_sha256": canonical_sha256(config),
        "dynamic_scale_source": "exact_train_split_recomputed_before_training",
        "dynamic_scales": dynamic_scales,
    }
    if opportunity_scale_audit is not None:
        provenance["opportunity_scale_audit_sha256"] = canonical_sha256(
            opportunity_scale_audit
        )
    return provenance


__all__ = [
    "JOINT_RESOLVED_CONFIG_PROVENANCE_SCHEMA",
    "TEACHER_FILE_CONTENT_PANEL_HASH_SCHEMA",
    "TEACHER_FILE_PANEL_HASH_SCHEMA",
    "canonical_sha256",
    "resolved_config_provenance",
    "sha256_file",
    "teacher_file_inventory_sha256",
    "teacher_file_panel_sha256",
]
