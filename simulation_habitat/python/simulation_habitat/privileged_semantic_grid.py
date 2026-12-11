"""Label-only HM3DSem object footprints on the Lite occupancy grid.

This module is intentionally independent from the learned visual pipeline.
It converts Habitat semantic-object OBBs into a compact top-down class
bitmask used only to construct privileged teacher outcomes.  No value
returned here is a legal deployment/student input.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np


PRIVILEGED_SEMANTIC_GRID_SCHEMA = "privileged_semantic_grid.v1"
PRIVILEGED_SEMANTIC_OBJECT_TABLE_SCHEMA = (
    "privileged_semantic_object_footprints.v1"
)
SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA = (
    "semantic_component_membership.csr.v1"
)


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _normalize_category(value: Any) -> str:
    return " ".join(str(value).strip().lower().replace("_", " ").split())


def _inverse_map_alignment(
    habitat_x: float,
    habitat_z: float,
    *,
    tx_m: float,
    tz_m: float,
    yaw_rad: float,
) -> Tuple[float, float]:
    dx = float(habitat_x) - float(tx_m)
    dz = float(habitat_z) - float(tz_m)
    cosine = math.cos(float(yaw_rad))
    sine = math.sin(float(yaw_rad))
    return (
        cosine * dx + sine * dz,
        -sine * dx + cosine * dz,
    )


def _convex_hull(points: Sequence[Tuple[float, float]]) -> list[Tuple[float, float]]:
    unique = sorted({(float(x), float(y)) for x, y in points})
    if len(unique) <= 1:
        return unique

    def cross(
        origin: Tuple[float, float],
        left: Tuple[float, float],
        right: Tuple[float, float],
    ) -> float:
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (
            left[1] - origin[1]
        ) * (right[0] - origin[0])

    lower: list[Tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[Tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def extract_privileged_semantic_object_footprints(
    semantic_components_by_instance: Mapping[int, Sequence[Any]],
    *,
    semantic_asset_bundle: Any,
    map_to_habitat: Any,
    map_shape: Tuple[int, int],
    map_origin_xy: Tuple[float, float],
    map_resolution_m: float,
) -> Dict[str, Any]:
    """Extract deterministic Lite-frame connected-component OBB footprints.

    HM3D's ``semantic_scene.objects[*].obb`` may be a zero-sized placeholder.
    Callers must pass ``sim.build_semantic_CC_objects()`` instead.  Its mapping
    key is the real semantic instance ID; component objects themselves expose
    neither a usable category nor semantic ID.
    """

    try:
        import magnum as mn
    except Exception as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError(
            "privileged semantic footprint extraction requires magnum"
        ) from exc

    if not isinstance(semantic_components_by_instance, Mapping) or not (
        semantic_components_by_instance
    ):
        raise ValueError("privileged semantic component table is empty")
    instance_to_category = dict(
        getattr(semantic_asset_bundle, "instance_to_category", {})
    )
    if not instance_to_category:
        raise ValueError("semantic asset bundle has no instance mapping")

    tx_m = float(getattr(map_to_habitat, "tx_m"))
    tz_m = float(getattr(map_to_habitat, "tz_m"))
    yaw_rad = float(getattr(map_to_habitat, "yaw_rad"))
    ground_y_m = float(getattr(map_to_habitat, "ground_y_m"))
    map_height, map_width = (int(map_shape[0]), int(map_shape[1]))
    resolution = float(map_resolution_m)
    origin_x, origin_y = (float(map_origin_xy[0]), float(map_origin_xy[1]))
    if map_height <= 0 or map_width <= 0 or resolution <= 0.0:
        raise ValueError("invalid Lite map contract for semantic footprints")
    max_y = origin_y + float(map_height) * resolution
    footprints: list[Dict[str, Any]] = []
    rejected_degenerate = 0
    represented_instance_ids: set[int] = set()
    for raw_instance_id, components in sorted(
        semantic_components_by_instance.items(), key=lambda item: int(item[0])
    ):
        instance_id = int(raw_instance_id)
        if instance_id <= 0:
            continue
        category = instance_to_category.get(int(instance_id))
        if category is None:
            raise ValueError(
                "Habitat semantic object lacks descriptor mapping: {}".format(
                    instance_id
                )
            )
        for component_index, semantic_component in enumerate(components or ()):
            if semantic_component is None:
                continue
            obb = getattr(semantic_component, "obb", None)
            if obb is None:
                raise ValueError(
                    "semantic component {}:{} has no OBB".format(
                        instance_id, component_index
                    )
                )
            transform = obb.local_to_world
            corners = [
                transform.transform_point(
                    mn.Vector3(float(sign_x), float(sign_y), float(sign_z))
                )
                for sign_x, sign_y, sign_z in itertools.product(
                    (-1.0, 1.0), repeat=3
                )
            ]
            coordinates = np.asarray(
                [
                    [float(point.x), float(point.y), float(point.z)]
                    for point in corners
                ],
                dtype=np.float64,
            )
            if not np.isfinite(coordinates).all():
                raise ValueError(
                    "semantic component {}:{} OBB contains non-finite coordinates"
                    .format(instance_id, component_index)
                )
            map_points = []
            for point in coordinates:
                map_x, mirrored_map_y = _inverse_map_alignment(
                    point[0],
                    point[2],
                    tx_m=tx_m,
                    tz_m=tz_m,
                    yaw_rad=yaw_rad,
                )
                # Habitat receives _lite_visual_pose_xy_yaw(), which mirrors
                # the loaded Lite grid vertically before map_to_habitat.
                lite_y = origin_y + max_y - mirrored_map_y
                map_points.append((float(map_x), float(lite_y)))
            hull = _convex_hull(map_points)
            if len(hull) < 3:
                rejected_degenerate += 1
                continue
            represented_instance_ids.add(instance_id)
            footprints.append(
                {
                    "instance_id": int(instance_id),
                    "component_index": int(component_index),
                    "category": _normalize_category(category),
                    "footprint_xy": [[float(x), float(y)] for x, y in hull],
                    "min_habitat_y_m": float(coordinates[:, 1].min()),
                    "max_habitat_y_m": float(coordinates[:, 1].max()),
                }
            )

    if not footprints:
        raise ValueError("all privileged semantic OBB footprints are degenerate")
    semantic_glb = Path(semantic_asset_bundle.semantic_glb).expanduser().resolve()
    semantic_txt = Path(semantic_asset_bundle.semantic_txt).expanduser().resolve()
    scene_dataset_config = Path(
        semantic_asset_bundle.scene_dataset_config
    ).expanduser().resolve()
    asset_hashes = {
        "semantic_glb_sha256": _file_sha256(semantic_glb),
        "semantic_txt_sha256": _file_sha256(semantic_txt),
        "scene_dataset_config_sha256": _file_sha256(scene_dataset_config),
        "semantic_mapping_sha256": str(semantic_asset_bundle.mapping_sha256),
    }
    provenance = {
        "schema": PRIVILEGED_SEMANTIC_OBJECT_TABLE_SCHEMA,
        "component_count": int(len(footprints)),
        "represented_instance_count": int(len(represented_instance_ids)),
        "descriptor_object_count": int(len(instance_to_category)),
        "missing_instance_ids": sorted(
            set(int(value) for value in instance_to_category)
            - represented_instance_ids
        ),
        "degenerate_object_count": int(rejected_degenerate),
        "map_to_habitat": {
            "tx_m": tx_m,
            "tz_m": tz_m,
            "yaw_rad": yaw_rad,
            "ground_y_m": ground_y_m,
        },
        "habitat_to_lite_contract": {
            "horizontal_inverse_alignment": (
                "u=cos(yaw)*(hx-tx)+sin(yaw)*(hz-tz);"
                "v=-sin(yaw)*(hx-tx)+cos(yaw)*(hz-tz)"
            ),
            "lite_y": "origin_y+map_max_y-v",
            "loaded_grid_axis": "gx=+habitat_x;gy=-habitat_z_after_alignment",
        },
        "map_shape": [map_height, map_width],
        "map_origin_xy": [origin_x, origin_y],
        "map_resolution_m": resolution,
        **asset_hashes,
        "semantic_input_used_for_label": False,
        "privileged_gt_label": True,
        "student_input_allowed": False,
    }
    return {
        "schema": PRIVILEGED_SEMANTIC_OBJECT_TABLE_SCHEMA,
        "objects": footprints,
        "provenance": provenance,
        "table_sha256": _canonical_sha256(
            {"objects": footprints, "provenance": provenance}
        ),
    }


def _points_inside_convex_polygon(
    points: np.ndarray, polygon: np.ndarray
) -> np.ndarray:
    edges = np.roll(polygon, -1, axis=0) - polygon
    relative = points[:, None, :] - polygon[None, :, :]
    cross = edges[None, :, 0] * relative[:, :, 1] - edges[
        None, :, 1
    ] * relative[:, :, 0]
    return np.all(cross >= -1.0e-9, axis=1) | np.all(
        cross <= 1.0e-9, axis=1
    )


def _minimum_edge_distance_squared(
    points: np.ndarray, polygon: np.ndarray
) -> np.ndarray:
    starts = polygon
    ends = np.roll(polygon, -1, axis=0)
    edges = ends - starts
    edge_norm = np.sum(edges * edges, axis=1)
    edge_norm = np.maximum(edge_norm, 1.0e-18)
    relative = points[:, None, :] - starts[None, :, :]
    projection = np.sum(relative * edges[None, :, :], axis=2) / edge_norm[
        None, :
    ]
    projection = np.clip(projection, 0.0, 1.0)
    closest = starts[None, :, :] + projection[:, :, None] * edges[
        None, :, :
    ]
    delta = points[:, None, :] - closest
    return np.min(np.sum(delta * delta, axis=2), axis=1)


def rasterize_privileged_semantic_grid(
    object_table: Mapping[str, Any],
    *,
    habitat_category_to_ontology: Mapping[str, int],
    ontology_names: Sequence[str],
    ontology_artifact_sha256: str,
    map_shape: Tuple[int, int],
    map_origin_xy: Tuple[float, float],
    map_resolution_m: float,
    ground_height_grid: np.ndarray,
    min_height_from_ground_m: float = -0.15,
    max_height_from_ground_m: float = 2.50,
) -> Dict[str, Any]:
    """Rasterize semantic OBBs as a per-cell ontology bitmask.

    Cell-square intersection is approximated conservatively by testing the
    centre and a half-cell diagonal dilation.  This preserves recall for thin
    doors/windows whose OBB width is close to the 0.1 m occupancy resolution.
    """

    if object_table.get("schema") != PRIVILEGED_SEMANTIC_OBJECT_TABLE_SCHEMA:
        raise ValueError("unexpected privileged semantic object-table schema")
    height, width = (int(map_shape[0]), int(map_shape[1]))
    if height <= 0 or width <= 0:
        raise ValueError("map_shape must be positive")
    resolution = float(map_resolution_m)
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("map_resolution_m must be finite and positive")
    origin_x, origin_y = (float(map_origin_xy[0]), float(map_origin_xy[1]))
    ground_height = np.asarray(ground_height_grid, dtype=np.float64)
    if tuple(ground_height.shape) != (height, width):
        raise ValueError("ground_height_grid shape does not match map_shape")
    if not np.isfinite(ground_height).all():
        raise ValueError("ground_height_grid must be finite")
    names = [str(value) for value in ontology_names]
    if not names or len(names) > 16 or len(names) != len(set(names)):
        raise ValueError("ontology_names must contain 1..16 unique entries")
    category_mapping = {
        _normalize_category(category): int(index)
        for category, index in habitat_category_to_ontology.items()
    }
    if not category_mapping:
        raise ValueError("habitat_category_to_ontology must not be empty")
    if any(index < 0 or index >= len(names) for index in category_mapping.values()):
        raise ValueError("ontology category index is out of range")
    artifact_hash = str(ontology_artifact_sha256)
    if len(artifact_hash) != 64 or any(
        character not in "0123456789abcdef" for character in artifact_hash
    ):
        raise ValueError("ontology_artifact_sha256 must be a lowercase SHA-256")

    provenance = object_table.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("privileged semantic object table lacks provenance")
    ground_y_m = float(provenance["map_to_habitat"]["ground_y_m"])
    class_bitmask = np.zeros((height, width), dtype=np.uint16)
    membership_cell_parts: list[np.ndarray] = []
    membership_component_parts: list[np.ndarray] = []
    component_class: list[int] = []
    component_area_m2: list[float] = []
    component_instance_id: list[int] = []
    component_source_index: list[int] = []
    rasterized_objects = 0
    skipped_unmapped = 0
    dilation_radius_squared = 0.5 * resolution * resolution
    for raw_object in object_table.get("objects", ()):
        category = _normalize_category(raw_object.get("category", ""))
        ontology_id = category_mapping.get(category)
        if ontology_id is None:
            skipped_unmapped += 1
            continue
        polygon = np.asarray(raw_object.get("footprint_xy"), dtype=np.float64)
        if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
            raise ValueError("semantic object footprint must be a [K>=3,2] polygon")
        minimum = polygon.min(axis=0) - resolution
        maximum = polygon.max(axis=0) + resolution
        min_gx = max(0, int(math.floor((minimum[0] - origin_x) / resolution)))
        max_gx = min(
            width - 1,
            int(math.floor((maximum[0] - origin_x) / resolution)),
        )
        min_gy = max(0, int(math.floor((minimum[1] - origin_y) / resolution)))
        max_gy = min(
            height - 1,
            int(math.floor((maximum[1] - origin_y) / resolution)),
        )
        if min_gx > max_gx or min_gy > max_gy:
            continue
        grid_x, grid_y = np.meshgrid(
            np.arange(min_gx, max_gx + 1, dtype=np.int64),
            np.arange(min_gy, max_gy + 1, dtype=np.int64),
        )
        centers = np.stack(
            [
                origin_x + (grid_x.reshape(-1) + 0.5) * resolution,
                origin_y + (grid_y.reshape(-1) + 0.5) * resolution,
            ],
            axis=1,
        )
        inside = _points_inside_convex_polygon(centers, polygon)
        edge_distance = _minimum_edge_distance_squared(centers, polygon)
        horizontal = inside | (edge_distance <= dilation_radius_squared)
        absolute_ground = ground_y_m + ground_height[
            grid_y.reshape(-1), grid_x.reshape(-1)
        ]
        minimum_y = float(raw_object["min_habitat_y_m"])
        maximum_y = float(raw_object["max_habitat_y_m"])
        vertical = (
            maximum_y >= absolute_ground + float(min_height_from_ground_m)
        ) & (
            minimum_y <= absolute_ground + float(max_height_from_ground_m)
        )
        selected = horizontal & vertical
        if not bool(selected.any()):
            continue
        selected_x = grid_x.reshape(-1)[selected]
        selected_y = grid_y.reshape(-1)[selected]
        class_bitmask[selected_y, selected_x] |= np.uint16(1 << ontology_id)
        component_id = len(component_class)
        flat_cells = (
            selected_y.astype(np.int64, copy=False) * int(width)
            + selected_x.astype(np.int64, copy=False)
        )
        membership_cell_parts.append(np.ascontiguousarray(flat_cells))
        membership_component_parts.append(
            np.full(flat_cells.shape, component_id, dtype=np.int32)
        )
        component_class.append(int(ontology_id))
        component_area_m2.append(
            float(flat_cells.size) * float(resolution * resolution)
        )
        component_instance_id.append(int(raw_object.get("instance_id")))
        component_source_index.append(int(raw_object.get("component_index")))
        rasterized_objects += 1

    class_counts = {
        names[index]: int(
            np.count_nonzero(class_bitmask & np.uint16(1 << index))
        )
        for index in range(len(names))
    }
    grid_sha256 = _array_sha256(class_bitmask)
    cell_count = int(height) * int(width)
    if membership_cell_parts:
        membership_cells = np.concatenate(membership_cell_parts).astype(
            np.int64, copy=False
        )
        membership_ids = np.concatenate(membership_component_parts).astype(
            np.int32, copy=False
        )
        order = np.lexsort((membership_ids, membership_cells))
        membership_cells = np.ascontiguousarray(membership_cells[order])
        membership_ids = np.ascontiguousarray(membership_ids[order])
    else:
        membership_cells = np.empty((0,), dtype=np.int64)
        membership_ids = np.empty((0,), dtype=np.int32)
    cell_offsets = np.zeros((cell_count + 1,), dtype=np.int64)
    if membership_cells.size:
        counts = np.bincount(membership_cells, minlength=cell_count)
        cell_offsets[1:] = np.cumsum(counts, dtype=np.int64)
    component_class_array = np.asarray(component_class, dtype=np.uint8)
    component_area_array = np.asarray(component_area_m2, dtype=np.float32)
    component_instance_array = np.asarray(component_instance_id, dtype=np.int64)
    component_source_index_array = np.asarray(
        component_source_index, dtype=np.int32
    )
    membership_provenance = {
        "schema": SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA,
        "object_table_sha256": str(object_table.get("table_sha256")),
        "class_bitmask_sha256": grid_sha256,
        "ontology_artifact_sha256": artifact_hash,
        "ontology_names": names,
        "map_shape": [height, width],
        "map_origin_xy": [origin_x, origin_y],
        "map_resolution_m": resolution,
        "component_id_assignment": (
            "dense_rasterized_mapped_object_component_order"
        ),
        "cell_layout": "flat_index=y*width+x",
        "component_count": int(component_class_array.size),
        "membership_edge_count": int(membership_ids.size),
        "cell_offsets_sha256": _array_sha256(cell_offsets),
        "component_ids_sha256": _array_sha256(membership_ids),
        "component_class_sha256": _array_sha256(component_class_array),
        "component_area_m2_sha256": _array_sha256(component_area_array),
        "component_instance_id_sha256": _array_sha256(
            component_instance_array
        ),
        "component_source_index_sha256": _array_sha256(
            component_source_index_array
        ),
        "semantic_input_used_for_label": False,
        "privileged_gt_label": True,
        "student_input_allowed": False,
    }
    membership_sha256 = _canonical_sha256(membership_provenance)
    membership = {
        "schema": SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA,
        "cell_offsets": cell_offsets,
        "component_ids": membership_ids,
        "component_class": component_class_array,
        "component_area_m2": component_area_array,
        "component_instance_id": component_instance_array,
        "component_source_index": component_source_index_array,
        "provenance": membership_provenance,
        "membership_sha256": membership_sha256,
    }
    grid_provenance = {
        "schema": PRIVILEGED_SEMANTIC_GRID_SCHEMA,
        "object_table_sha256": str(object_table.get("table_sha256")),
        "ontology_artifact_sha256": artifact_hash,
        "ontology_names": names,
        "map_shape": [height, width],
        "map_origin_xy": [origin_x, origin_y],
        "map_resolution_m": resolution,
        "ground_height_grid_sha256": _array_sha256(ground_height),
        "vertical_band_from_local_ground_m": [
            float(min_height_from_ground_m),
            float(max_height_from_ground_m),
        ],
        "cell_intersection": "center_or_half_cell_diagonal_dilation",
        "rasterized_object_count": int(rasterized_objects),
        "unmapped_object_count": int(skipped_unmapped),
        "class_cell_counts": class_counts,
        "semantic_input_used_for_label": False,
        "privileged_gt_label": True,
        "student_input_allowed": False,
        "class_bitmask_sha256": grid_sha256,
        "semantic_component_membership_schema": (
            SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA
        ),
        "semantic_component_membership_sha256": membership_sha256,
        "semantic_component_membership_bound_to_grid": True,
    }
    return {
        "schema": PRIVILEGED_SEMANTIC_GRID_SCHEMA,
        "class_bitmask": class_bitmask,
        "ontology_names": names,
        "semantic_component_membership": membership,
        "provenance": grid_provenance,
        "grid_sha256": _canonical_sha256(grid_provenance),
    }


__all__ = [
    "PRIVILEGED_SEMANTIC_GRID_SCHEMA",
    "PRIVILEGED_SEMANTIC_OBJECT_TABLE_SCHEMA",
    "SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA",
    "extract_privileged_semantic_object_footprints",
    "rasterize_privileged_semantic_grid",
]
