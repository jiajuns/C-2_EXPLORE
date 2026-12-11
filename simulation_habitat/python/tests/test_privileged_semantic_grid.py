from __future__ import annotations

import numpy as np

from simulation_habitat.privileged_semantic_grid import (
    PRIVILEGED_SEMANTIC_GRID_SCHEMA,
    PRIVILEGED_SEMANTIC_OBJECT_TABLE_SCHEMA,
    SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA,
    rasterize_privileged_semantic_grid,
)


ONTOLOGY = [
    "wall_structure",
    "floor_ground",
    "ceiling",
    "door_opening",
    "window_glass_mirror",
    "stairs_railing",
    "seating",
    "table_counter",
    "storage_shelf",
    "bed_bedding",
    "kitchen_appliance",
    "bathroom_fixture",
    "soft_furnishing",
    "plant_nature",
    "person_animal",
    "other_object",
]


def _object_table():
    provenance = {
        "map_to_habitat": {
            "tx_m": 0.0,
            "tz_m": 0.0,
            "yaw_rad": 0.0,
            "ground_y_m": 0.1,
        }
    }
    return {
        "schema": PRIVILEGED_SEMANTIC_OBJECT_TABLE_SCHEMA,
        "table_sha256": "a" * 64,
        "provenance": provenance,
        "objects": [
            {
                "instance_id": 1,
                "component_index": 0,
                "category": "door",
                # A sub-cell-width component must still touch at least one
                # occupancy cell under the conservative square intersection.
                "footprint_xy": [
                    [0.99, 0.2],
                    [1.01, 0.2],
                    [1.01, 1.8],
                    [0.99, 1.8],
                ],
                "min_habitat_y_m": 0.05,
                "max_habitat_y_m": 2.1,
            },
            {
                "instance_id": 2,
                "component_index": 0,
                "category": "chair",
                "footprint_xy": [
                    [0.8, 0.8],
                    [1.2, 0.8],
                    [1.2, 1.2],
                    [0.8, 1.2],
                ],
                "min_habitat_y_m": 0.1,
                "max_habitat_y_m": 1.0,
            },
        ],
    }


def test_rasterize_is_multilabel_recall_preserving_and_label_only():
    result = rasterize_privileged_semantic_grid(
        _object_table(),
        habitat_category_to_ontology={"door": 3, "chair": 6},
        ontology_names=ONTOLOGY,
        ontology_artifact_sha256="b" * 64,
        map_shape=(2, 2),
        map_origin_xy=(0.0, 0.0),
        map_resolution_m=1.0,
        ground_height_grid=np.zeros((2, 2), dtype=np.float32),
    )

    assert result["schema"] == PRIVILEGED_SEMANTIC_GRID_SCHEMA
    bitmask = result["class_bitmask"]
    assert bitmask.dtype == np.uint16
    assert bitmask.shape == (2, 2)
    assert np.count_nonzero(bitmask & np.uint16(1 << 3)) > 0
    assert np.count_nonzero(bitmask & np.uint16(1 << 6)) > 0
    assert np.count_nonzero(
        ((bitmask & np.uint16(1 << 3)) != 0)
        & ((bitmask & np.uint16(1 << 6)) != 0)
    ) > 0
    provenance = result["provenance"]
    assert provenance["semantic_input_used_for_label"] is False
    assert provenance["privileged_gt_label"] is True
    assert provenance["student_input_allowed"] is False
    assert len(provenance["class_bitmask_sha256"]) == 64
    assert len(result["grid_sha256"]) == 64
    membership = result["semantic_component_membership"]
    assert membership["schema"] == SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA
    assert membership["cell_offsets"].dtype == np.int64
    assert membership["cell_offsets"].shape == (5,)
    assert membership["component_ids"].dtype == np.int32
    assert membership["component_class"].tolist() == [3, 6]
    assert membership["component_area_m2"].dtype == np.float32
    assert membership["component_instance_id"].tolist() == [1, 2]
    assert membership["component_source_index"].tolist() == [0, 0]
    assert int(membership["cell_offsets"][-1]) == int(
        membership["component_ids"].size
    )
    # At least one cell contains both overlapping semantic components.
    widths = np.diff(membership["cell_offsets"])
    assert int(widths.max()) >= 2
    assert len(membership["membership_sha256"]) == 64
    assert membership["provenance"]["student_input_allowed"] is False
    assert provenance["semantic_component_membership_schema"] == (
        SEMANTIC_COMPONENT_MEMBERSHIP_SCHEMA
    )
    assert provenance["semantic_component_membership_sha256"] == (
        membership["membership_sha256"]
    )
    assert provenance["semantic_component_membership_bound_to_grid"] is True


def test_rasterize_rejects_objects_on_a_different_floor_band():
    table = _object_table()
    table["objects"] = [dict(table["objects"][1])]
    table["objects"][0]["min_habitat_y_m"] = 4.0
    table["objects"][0]["max_habitat_y_m"] = 5.0

    result = rasterize_privileged_semantic_grid(
        table,
        habitat_category_to_ontology={"chair": 6},
        ontology_names=ONTOLOGY,
        ontology_artifact_sha256="b" * 64,
        map_shape=(2, 2),
        map_origin_xy=(0.0, 0.0),
        map_resolution_m=1.0,
        ground_height_grid=np.zeros((2, 2), dtype=np.float32),
    )

    assert not np.any(result["class_bitmask"])
    membership = result["semantic_component_membership"]
    assert membership["component_ids"].size == 0
    assert membership["component_class"].size == 0
    assert np.all(membership["cell_offsets"] == 0)
