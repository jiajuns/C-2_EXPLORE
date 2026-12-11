"""Fail-closed helpers for Habitat GT-semantic assets and observations.

The helpers in this module deliberately do not import :mod:`habitat_sim`.
They validate the on-disk contract before a simulator is constructed and the
small runtime contract after a semantic observation is rendered.  In
particular, a semantic sensor that silently returns only background is never
treated as a valid "unannotated" scene.
"""

from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


PathLike = Union[str, Path]


class SemanticValidationError(ValueError):
    """Raised when GT-semantic provenance cannot be proved."""


@dataclass(frozen=True)
class SemanticAssetBundle:
    """Validated assets and reproducible instance-to-category ontology.

    ``instance_to_category`` is copied into a read-only mapping so callers
    cannot mutate it after ``mapping_sha256`` has been computed.
    """

    scene_glb: Path
    scene_dataset_config: Path
    semantic_glb: Path
    semantic_txt: Path
    instance_to_category: Mapping[int, str]
    mapping_sha256: str

    def __post_init__(self) -> None:
        normalized = _normalize_instance_mapping(self.instance_to_category)
        expected_hash = semantic_mapping_hash(normalized)
        if self.mapping_sha256 != expected_hash:
            raise SemanticValidationError(
                "mapping_sha256 does not match instance_to_category"
            )
        object.__setattr__(
            self,
            "instance_to_category",
            MappingProxyType(normalized),
        )


@dataclass(frozen=True)
class SemanticRuntimeSummary:
    """Compact diagnostics returned by :func:`validate_semantic_runtime`."""

    semantic_object_count: int
    semantic_pixel_count: int
    semantic_nonzero_count: int
    semantic_nonzero_fraction: float
    visible_instance_ids: Tuple[int, ...]


def _load_json_object(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SemanticValidationError(
            "invalid scene dataset config {!s}: {}".format(path, exc)
        ) from exc
    if not isinstance(payload, dict):
        raise SemanticValidationError(
            "scene dataset config must contain a JSON object: {!s}".format(path)
        )
    return payload


def _iter_string_leaves(
    value: Any,
    key_path: Tuple[str, ...] = (),
) -> Iterable[Tuple[Tuple[str, ...], str]]:
    if isinstance(value, str):
        yield key_path, value
    elif isinstance(value, Mapping):
        for key, child in value.items():
            yield from _iter_string_leaves(child, key_path + (str(key),))
    elif isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        for child in value:
            yield from _iter_string_leaves(child, key_path)


def _normalized_posix_path(value: str) -> str:
    return value.strip().replace("\\", "/")


def _path_pattern_matches_scene(
    pattern: str,
    *,
    config_directory: Path,
    scene_glb: Path,
    key_path: Tuple[str, ...],
) -> bool:
    pattern = _normalized_posix_path(pattern)
    if not pattern:
        return False

    scene_absolute = scene_glb.as_posix()
    try:
        scene_relative = scene_glb.relative_to(config_directory).as_posix()
    except ValueError:
        scene_relative = Path(
            os.path.relpath(str(scene_glb), str(config_directory))
        ).as_posix()

    candidates = (scene_absolute, scene_relative, scene_glb.name)
    pattern_without_dot = pattern[2:] if pattern.startswith("./") else pattern
    for candidate in candidates:
        if fnmatch.fnmatchcase(candidate, pattern) or fnmatch.fnmatchcase(
            candidate, pattern_without_dot
        ):
            return True

    # Habitat scene-dataset configs may use a suffix key whose value is a
    # directory rather than a complete glob, for example
    # ``".basis.glb": ["train"]``.  Accept that form only when the key fixes
    # the current render-asset suffix and the scene really lies below it.
    suffix_keys = tuple(key for key in key_path if key.startswith("."))
    if not any(scene_glb.name.endswith(suffix) for suffix in suffix_keys):
        return False
    if any(character in pattern for character in "*?["):
        return False
    declared_directory = Path(pattern)
    if not declared_directory.is_absolute():
        declared_directory = config_directory / declared_directory
    try:
        scene_glb.relative_to(declared_directory.resolve())
    except ValueError:
        return False
    return True


def validate_scene_dataset_config_binding(
    scene_glb: PathLike,
    scene_dataset_config: PathLike,
) -> Path:
    """Validate that an annotated dataset config binds ``scene_glb``.

    Matching is performed against path entries under the config's ``stages``
    section.  Exact paths, glob paths, and Habitat's suffix-keyed directory
    form are supported.  Merely placing a config near the scene is not enough.
    """

    scene_path = Path(scene_glb).expanduser().resolve()
    config_path = Path(scene_dataset_config).expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    payload = _load_json_object(config_path)
    stages = payload.get("stages")
    if not isinstance(stages, (dict, list)):
        raise SemanticValidationError(
            "scene dataset config has no stages declaration: {!s}".format(
                config_path
            )
        )
    bound = any(
        _path_pattern_matches_scene(
            value,
            config_directory=config_path.parent,
            scene_glb=scene_path,
            key_path=key_path,
        )
        for key_path, value in _iter_string_leaves(stages, ("stages",))
    )
    if not bound:
        raise SemanticValidationError(
            "scene dataset config {!s} does not bind scene {!s}".format(
                config_path, scene_path
            )
        )
    return config_path


def _is_annotated_config_name(path: Path) -> bool:
    name = path.name.lower()
    return "annotated" in name and name.endswith(".scene_dataset_config.json")


def resolve_annotated_scene_dataset_config(
    scene_glb: PathLike,
    explicit_config: Optional[PathLike] = None,
) -> Path:
    """Resolve one annotated config, explicitly or from scene ancestors.

    With no explicit config, only immediate files in the scene directory and
    its ancestors are considered.  Exactly one annotated config must bind the
    current scene; ambiguity and absence both fail closed.
    """

    scene_path = Path(scene_glb).expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)

    if explicit_config is not None:
        config_path = Path(explicit_config).expanduser().resolve()
        if not _is_annotated_config_name(config_path):
            raise SemanticValidationError(
                "explicit config is not an annotated scene-dataset config: "
                "{!s}".format(config_path)
            )
        return validate_scene_dataset_config_binding(scene_path, config_path)

    candidates = []
    for directory in scene_path.parents:
        try:
            entries = directory.iterdir()
        except OSError:
            continue
        for candidate in entries:
            if candidate.is_file() and _is_annotated_config_name(candidate):
                resolved = candidate.resolve()
                if resolved not in candidates:
                    candidates.append(resolved)

    bound_candidates = []
    invalid_reasons = []
    for candidate in candidates:
        try:
            validate_scene_dataset_config_binding(scene_path, candidate)
        except (FileNotFoundError, SemanticValidationError) as exc:
            invalid_reasons.append("{!s}: {}".format(candidate, exc))
        else:
            bound_candidates.append(candidate)

    if len(bound_candidates) == 1:
        return bound_candidates[0]
    if len(bound_candidates) > 1:
        raise SemanticValidationError(
            "multiple annotated scene-dataset configs bind {!s}: {}".format(
                scene_path,
                ", ".join(str(path) for path in sorted(bound_candidates)),
            )
        )
    detail = ""
    if invalid_reasons:
        detail = "; candidates rejected: " + "; ".join(invalid_reasons)
    raise SemanticValidationError(
        "no unique annotated scene-dataset config binds {!s}{}".format(
            scene_path, detail
        )
    )


def semantic_asset_paths(scene_glb: PathLike) -> Tuple[Path, Path]:
    """Return the conventional HM3DSem mesh and descriptor siblings."""

    scene_path = Path(scene_glb).expanduser().resolve()
    name = scene_path.name
    if name.endswith(".basis.glb"):
        base_name = name[: -len(".basis.glb")]
    elif name.endswith(".glb") and not name.endswith(".semantic.glb"):
        base_name = name[: -len(".glb")]
    else:
        raise SemanticValidationError(
            "scene must be a render .glb, not a semantic asset: {!s}".format(
                scene_path
            )
        )
    return (
        scene_path.with_name(base_name + ".semantic.glb"),
        scene_path.with_name(base_name + ".semantic.txt"),
    )


def _descriptor_column_indices(row: Sequence[str]) -> Optional[Tuple[int, int]]:
    normalized = tuple(value.strip().lower() for value in row)
    id_names = ("instance_id", "object_id", "semantic_id", "id")
    category_names = (
        "category",
        "category_name",
        "class",
        "class_name",
        "label",
    )
    id_index = next(
        (normalized.index(name) for name in id_names if name in normalized),
        None,
    )
    category_index = next(
        (
            normalized.index(name)
            for name in category_names
            if name in normalized
        ),
        None,
    )
    if id_index is None or category_index is None:
        return None
    return id_index, category_index


def parse_semantic_descriptor(semantic_txt: PathLike) -> Dict[int, str]:
    """Parse an HM3DSem descriptor into ``instance_id -> category``.

    Both deployed headerless HM3D layouts are supported: the v0.2 assets use
    ``instance_id,color,category,region_id`` while older materialized panels
    may use ``instance_id,object_id,color,category,region_id``.  A CSV header
    with explicit instance/category columns is also supported.
    Duplicate IDs are rejected even when their labels happen to agree.
    """

    descriptor_path = Path(semantic_txt).expanduser().resolve()
    if not descriptor_path.is_file():
        raise FileNotFoundError(descriptor_path)
    if descriptor_path.stat().st_size <= 0:
        raise SemanticValidationError(
            "semantic descriptor is empty: {!s}".format(descriptor_path)
        )

    mapping: Dict[int, str] = {}
    header_indices: Optional[Tuple[int, int]] = None
    try:
        descriptor_file = descriptor_path.open(
            "r", encoding="utf-8-sig", newline=""
        )
        with descriptor_file:
            for line_number, row in enumerate(csv.reader(descriptor_file), 1):
                row = tuple(value.strip() for value in row)
                if not row or not any(row) or row[0].startswith("#"):
                    continue
                if header_indices is None:
                    try:
                        instance_id = int(row[0])
                    except ValueError:
                        detected_header = _descriptor_column_indices(row)
                        if detected_header is not None:
                            header_indices = detected_header
                            continue
                        if len(row) == 1 and row[0].lower().startswith(
                            "hm3d semantic annotations"
                        ):
                            continue
                        raise SemanticValidationError(
                            "unrecognized semantic descriptor row {} in {!s}"
                            .format(line_number, descriptor_path)
                        )
                else:
                    id_index, _ = header_indices
                    if id_index >= len(row):
                        raise SemanticValidationError(
                            "semantic descriptor row {} does not match its "
                            "header".format(line_number)
                        )
                    try:
                        instance_id = int(row[id_index])
                    except ValueError as exc:
                        raise SemanticValidationError(
                            "invalid instance ID on semantic descriptor row "
                            "{}".format(line_number)
                        ) from exc

                if header_indices is None:
                    if len(row) < 4:
                        raise SemanticValidationError(
                            "semantic descriptor row {} has fewer than four "
                            "columns".format(line_number)
                        )
                    # Official HM3D v0.2 descriptors have four columns and
                    # put the quoted category at index 2.  The legacy
                    # five-column form keeps it at index 3.  Treating every
                    # headerless row as five-column silently parsed the v0.2
                    # region ID as the category (typically "0" or "1").
                    category_index = 2 if len(row) == 4 else 3
                else:
                    id_index, category_index = header_indices
                    if max(id_index, category_index) >= len(row):
                        raise SemanticValidationError(
                            "semantic descriptor row {} does not match its "
                            "header".format(line_number)
                        )

                category = row[category_index].strip()
                if instance_id <= 0:
                    raise SemanticValidationError(
                        "semantic instance IDs must be positive; got {} on "
                        "row {}".format(instance_id, line_number)
                    )
                if not category:
                    raise SemanticValidationError(
                        "semantic category is empty on row {}".format(
                            line_number
                        )
                    )
                if instance_id in mapping:
                    raise SemanticValidationError(
                        "duplicate semantic instance ID {} on row {}".format(
                            instance_id, line_number
                        )
                    )
                mapping[instance_id] = category
    except (OSError, UnicodeError, csv.Error) as exc:
        raise SemanticValidationError(
            "cannot parse semantic descriptor {!s}: {}".format(
                descriptor_path, exc
            )
        ) from exc

    if not mapping:
        raise SemanticValidationError(
            "semantic descriptor contains no instance mapping: {!s}".format(
                descriptor_path
            )
        )
    return dict(sorted(mapping.items()))


def _normalize_instance_mapping(
    instance_to_category: Mapping[int, str],
) -> Dict[int, str]:
    if not isinstance(instance_to_category, Mapping):
        raise SemanticValidationError("instance_to_category must be a mapping")
    normalized: Dict[int, str] = {}
    for raw_instance_id, raw_category in instance_to_category.items():
        if isinstance(raw_instance_id, bool):
            raise SemanticValidationError("boolean semantic instance ID")
        try:
            instance_id = int(raw_instance_id)
        except (TypeError, ValueError) as exc:
            raise SemanticValidationError(
                "invalid semantic instance ID {!r}".format(raw_instance_id)
            ) from exc
        if instance_id <= 0 or instance_id != raw_instance_id:
            raise SemanticValidationError(
                "semantic instance ID must be a positive integer: {!r}".format(
                    raw_instance_id
                )
            )
        category = str(raw_category).strip()
        if not category:
            raise SemanticValidationError(
                "semantic category for instance {} is empty".format(instance_id)
            )
        if instance_id in normalized:
            raise SemanticValidationError(
                "duplicate normalized semantic instance ID {}".format(instance_id)
            )
        normalized[instance_id] = category
    if not normalized:
        raise SemanticValidationError("instance_to_category must not be empty")
    return dict(sorted(normalized.items()))


def semantic_mapping_hash(instance_to_category: Mapping[int, str]) -> str:
    """Return a stable SHA-256 over the normalized semantic mapping."""

    normalized = _normalize_instance_mapping(instance_to_category)
    canonical = json.dumps(
        {
            "schema_version": 1,
            "instance_to_category": [
                [instance_id, category]
                for instance_id, category in normalized.items()
            ],
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def resolve_semantic_asset_bundle(
    scene_glb: PathLike,
    scene_dataset_config: Optional[PathLike] = None,
    semantic_glb: Optional[PathLike] = None,
    semantic_txt: Optional[PathLike] = None,
) -> SemanticAssetBundle:
    """Resolve and fully validate the on-disk HM3DSem asset contract."""

    scene_path = Path(scene_glb).expanduser().resolve()
    config_path = resolve_annotated_scene_dataset_config(
        scene_path, explicit_config=scene_dataset_config
    )
    conventional_mesh, conventional_descriptor = semantic_asset_paths(scene_path)
    mesh_path = (
        conventional_mesh
        if semantic_glb is None
        else Path(semantic_glb).expanduser().resolve()
    )
    descriptor_path = (
        conventional_descriptor
        if semantic_txt is None
        else Path(semantic_txt).expanduser().resolve()
    )
    for asset_kind, asset_path in (
        ("semantic mesh", mesh_path),
        ("semantic descriptor", descriptor_path),
    ):
        if not asset_path.is_file():
            raise FileNotFoundError(asset_path)
        if asset_path.stat().st_size <= 0:
            raise SemanticValidationError(
                "{} is empty: {!s}".format(asset_kind, asset_path)
            )
    mapping = parse_semantic_descriptor(descriptor_path)
    return SemanticAssetBundle(
        scene_glb=scene_path,
        scene_dataset_config=config_path,
        semantic_glb=mesh_path,
        semantic_txt=descriptor_path,
        instance_to_category=mapping,
        mapping_sha256=semantic_mapping_hash(mapping),
    )


def _semantic_object_count(semantic_objects: Union[int, Sequence[Any]]) -> int:
    if isinstance(semantic_objects, bool):
        raise SemanticValidationError("semantic object count cannot be boolean")
    if isinstance(semantic_objects, (int, np.integer)):
        count = int(semantic_objects)
    else:
        try:
            count = sum(value is not None for value in semantic_objects)
        except TypeError as exc:
            raise SemanticValidationError(
                "semantic_objects must be a count or sequence"
            ) from exc
    if count <= 0:
        raise SemanticValidationError("runtime semantic object table is empty")
    return count


def validate_semantic_runtime(
    semantic_objects: Union[int, Sequence[Any]],
    semantic_frame: Any,
    instance_to_category: Optional[Mapping[int, str]] = None,
) -> SemanticRuntimeSummary:
    """Fail closed on an empty object table or unusable semantic frame.

    When ``instance_to_category`` is supplied, every visible non-background ID
    must be present in the descriptor mapping as an additional provenance
    check.
    """

    object_count = _semantic_object_count(semantic_objects)
    frame = np.asarray(semantic_frame)
    if frame.ndim != 2 or frame.size <= 0:
        raise SemanticValidationError(
            "semantic frame must be a non-empty two-dimensional array"
        )
    if frame.dtype.kind not in "iu":
        raise SemanticValidationError(
            "semantic frame must use an integer dtype, got {}".format(
                frame.dtype
            )
        )
    if np.any(frame < 0):
        raise SemanticValidationError("semantic frame contains negative IDs")

    visible_ids = tuple(
        int(value) for value in np.unique(frame) if int(value) != 0
    )
    if not visible_ids:
        raise SemanticValidationError(
            "semantic frame contains only background ID 0"
        )
    if instance_to_category is not None:
        normalized_mapping = _normalize_instance_mapping(instance_to_category)
        unmapped = tuple(
            instance_id
            for instance_id in visible_ids
            if instance_id not in normalized_mapping
        )
        if unmapped:
            raise SemanticValidationError(
                "semantic frame contains descriptor-unmapped instance IDs: {}"
                .format(", ".join(str(value) for value in unmapped))
            )

    nonzero_count = int(np.count_nonzero(frame))
    return SemanticRuntimeSummary(
        semantic_object_count=object_count,
        semantic_pixel_count=int(frame.size),
        semantic_nonzero_count=nonzero_count,
        semantic_nonzero_fraction=float(nonzero_count / frame.size),
        visible_instance_ids=visible_ids,
    )


__all__ = [
    "SemanticAssetBundle",
    "SemanticRuntimeSummary",
    "SemanticValidationError",
    "parse_semantic_descriptor",
    "resolve_annotated_scene_dataset_config",
    "resolve_semantic_asset_bundle",
    "semantic_asset_paths",
    "semantic_mapping_hash",
    "validate_scene_dataset_config_binding",
    "validate_semantic_runtime",
]
