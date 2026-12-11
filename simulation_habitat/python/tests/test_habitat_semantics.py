"""Lightweight tests for fail-closed Habitat semantic provenance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from simulation_habitat.habitat_semantics import (
    SemanticAssetBundle,
    SemanticValidationError,
    parse_semantic_descriptor,
    resolve_annotated_scene_dataset_config,
    resolve_semantic_asset_bundle,
    semantic_asset_paths,
    semantic_mapping_hash,
    validate_scene_dataset_config_binding,
    validate_semantic_runtime,
)


def _write(path: Path, content: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _make_assets(tmp_path: Path):
    root = tmp_path / "hm3d"
    scene = _write(
        root / "train" / "00001-example" / "example.basis.glb",
        "render-mesh",
    )
    semantic_glb = _write(scene.with_name("example.semantic.glb"), "semantic")
    semantic_txt = _write(
        scene.with_name("example.semantic.txt"),
        "HM3D Semantic Annotations\n"
        '2,object-b,00ff00,"dining chair",0\n'
        '1,object-a,ff0000,"wall",0\n',
    )
    config = root / "hm3d_annotated_basis.scene_dataset_config.json"
    config.write_text(
        json.dumps(
            {
                "stages": {
                    "paths": {
                        ".basis.glb": ["train/*/*.basis.glb"],
                    }
                },
                "semantic_assets": "*.semantic.glb",
            }
        ),
        encoding="utf-8",
    )
    return scene, semantic_glb, semantic_txt, config


def test_explicit_and_unique_ancestor_config_resolution(tmp_path):
    scene, _, _, config = _make_assets(tmp_path)

    assert resolve_annotated_scene_dataset_config(scene, config) == config.resolve()
    assert resolve_annotated_scene_dataset_config(scene) == config.resolve()


def test_config_must_bind_current_scene(tmp_path):
    scene, _, _, config = _make_assets(tmp_path)
    config.write_text(
        json.dumps(
            {"stages": {"paths": {".basis.glb": ["val/*/*.basis.glb"]}}}
        ),
        encoding="utf-8",
    )

    with pytest.raises(SemanticValidationError, match="does not bind scene"):
        validate_scene_dataset_config_binding(scene, config)
    with pytest.raises(SemanticValidationError, match="no unique annotated"):
        resolve_annotated_scene_dataset_config(scene)


def test_suffix_keyed_stage_directory_binds_only_its_subtree(tmp_path):
    scene, _, _, config = _make_assets(tmp_path)
    config.write_text(
        json.dumps({"stages": {"paths": {".basis.glb": ["train"]}}}),
        encoding="utf-8",
    )
    assert validate_scene_dataset_config_binding(scene, config) == config.resolve()

    other = _write(tmp_path / "outside" / "other.basis.glb")
    with pytest.raises(SemanticValidationError, match="does not bind scene"):
        validate_scene_dataset_config_binding(other, config)


def test_ancestor_resolution_rejects_ambiguous_binding_configs(tmp_path):
    scene, _, _, config = _make_assets(tmp_path)
    second = config.with_name("also_annotated.scene_dataset_config.json")
    second.write_text(config.read_text(encoding="utf-8"), encoding="utf-8")

    with pytest.raises(SemanticValidationError, match="multiple annotated"):
        resolve_annotated_scene_dataset_config(scene)


def test_explicit_config_must_be_marked_annotated(tmp_path):
    scene, _, _, config = _make_assets(tmp_path)
    bare = config.with_name("hm3d_basis.scene_dataset_config.json")
    bare.write_text(config.read_text(encoding="utf-8"), encoding="utf-8")

    with pytest.raises(SemanticValidationError, match="not an annotated"):
        resolve_annotated_scene_dataset_config(scene, bare)


def test_descriptor_parser_supports_hm3d_and_named_csv_headers(tmp_path):
    _, _, descriptor, _ = _make_assets(tmp_path)
    assert parse_semantic_descriptor(descriptor) == {
        1: "wall",
        2: "dining chair",
    }

    header_descriptor = _write(
        tmp_path / "named.semantic.txt",
        "category_name,object_id,region\n"
        '"table, dining",7,2\n'
        "sofa,9,2\n",
    )
    assert parse_semantic_descriptor(header_descriptor) == {
        7: "table, dining",
        9: "sofa",
    }


def test_descriptor_parser_supports_official_hm3d_v02_four_column_rows(
    tmp_path,
):
    descriptor = _write(
        tmp_path / "v02.semantic.txt",
        "HM3D Semantic Annotations\n"
        '1,01FAF1,"mirror",1\n'
        '2,F94962,"flower vase",1\n'
        '3,60D2C3,"door frame",0\n',
    )

    assert parse_semantic_descriptor(descriptor) == {
        1: "mirror",
        2: "flower vase",
        3: "door frame",
    }


@pytest.mark.parametrize(
    "content, message",
    [
        ("HM3D Semantic Annotations\n", "no instance mapping"),
        (
            "1,obj,ff0000,wall,0\n1,obj2,00ff00,chair,0\n",
            "duplicate semantic instance ID",
        ),
        ("1,obj,ff0000,,0\n", "category is empty"),
        ("0,obj,ff0000,wall,0\n", "must be positive"),
    ],
)
def test_descriptor_parser_fails_closed(tmp_path, content, message):
    descriptor = _write(tmp_path / "invalid.semantic.txt", content)
    with pytest.raises(SemanticValidationError, match=message):
        parse_semantic_descriptor(descriptor)


def test_mapping_hash_is_order_stable_and_label_sensitive():
    first = semantic_mapping_hash({2: "chair", 1: "wall"})
    second = semantic_mapping_hash({1: "wall", 2: "chair"})
    changed = semantic_mapping_hash({1: "wall", 2: "table"})

    assert len(first) == 64
    assert first == second
    assert first != changed


def test_bundle_resolves_assets_mapping_and_hash(tmp_path):
    scene, semantic_glb, semantic_txt, config = _make_assets(tmp_path)

    bundle = resolve_semantic_asset_bundle(scene)

    assert isinstance(bundle, SemanticAssetBundle)
    assert bundle.scene_glb == scene.resolve()
    assert bundle.scene_dataset_config == config.resolve()
    assert bundle.semantic_glb == semantic_glb.resolve()
    assert bundle.semantic_txt == semantic_txt.resolve()
    assert dict(bundle.instance_to_category) == {1: "wall", 2: "dining chair"}
    assert bundle.mapping_sha256 == semantic_mapping_hash(
        bundle.instance_to_category
    )
    with pytest.raises(TypeError):
        bundle.instance_to_category[3] = "sofa"


def test_bundle_fails_closed_on_missing_or_empty_semantic_asset(tmp_path):
    scene, semantic_glb, _, _ = _make_assets(tmp_path)
    semantic_glb.unlink()
    with pytest.raises(FileNotFoundError, match="example.semantic.glb"):
        resolve_semantic_asset_bundle(scene)

    semantic_glb.touch()
    with pytest.raises(SemanticValidationError, match="semantic mesh is empty"):
        resolve_semantic_asset_bundle(scene)


def test_semantic_asset_paths_replace_basis_suffix_once(tmp_path):
    scene = _write(tmp_path / "office.basis.glb")
    assert semantic_asset_paths(scene) == (
        tmp_path / "office.semantic.glb",
        tmp_path / "office.semantic.txt",
    )

    semantic = _write(tmp_path / "office.semantic.glb")
    with pytest.raises(SemanticValidationError, match="render .glb"):
        semantic_asset_paths(semantic)


def test_runtime_validation_reports_nonzero_semantics():
    frame = np.asarray([[0, 1, 1], [0, 2, 0]], dtype=np.uint32)

    summary = validate_semantic_runtime(
        semantic_objects=[object(), None, object()],
        semantic_frame=frame,
        instance_to_category={1: "wall", 2: "chair"},
    )

    assert summary.semantic_object_count == 2
    assert summary.semantic_pixel_count == 6
    assert summary.semantic_nonzero_count == 3
    assert summary.semantic_nonzero_fraction == pytest.approx(0.5)
    assert summary.visible_instance_ids == (1, 2)


@pytest.mark.parametrize(
    "objects, frame, mapping, message",
    [
        ([], np.asarray([[1]], dtype=np.int32), {1: "wall"}, "table is empty"),
        (1, np.zeros((2, 2), dtype=np.uint32), {1: "wall"}, "only background"),
        (1, np.asarray([[0, 2]], dtype=np.uint32), {1: "wall"}, "unmapped"),
        (1, np.asarray([[0.0, 1.0]]), {1: "wall"}, "integer dtype"),
        (1, np.asarray([[0, -1]], dtype=np.int32), None, "negative IDs"),
    ],
)
def test_runtime_validation_fails_closed(objects, frame, mapping, message):
    with pytest.raises(SemanticValidationError, match=message):
        validate_semantic_runtime(objects, frame, mapping)
