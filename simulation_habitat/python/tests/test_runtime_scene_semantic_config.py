from __future__ import annotations

from pathlib import Path

import pytest

from simulation_habitat.runtime_scene_config import resolve_runtime_scene_config


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_alignment_transmits_scene_dataset_config(tmp_path):
    scene = _write(tmp_path / "scene.basis.glb")
    map_yaml = _write(tmp_path / "map.yaml", "image: map.pgm\n")
    config = _write(tmp_path / "annotated.scene_dataset_config.json", "{}")
    alignment = _write(
        tmp_path / "habitat_alignment.yaml",
        "\n".join(
            [
                f"scene_glb: {scene.name}",
                f"map_yaml: {map_yaml.name}",
                f"scene_dataset_config_file: {config.name}",
            ]
        ),
    )

    resolved = resolve_runtime_scene_config(
        data_path=tmp_path,
        alignment_yaml=alignment,
    )

    assert resolved.scene_dataset_config_file == config.resolve()


def test_explicit_scene_dataset_config_overrides_alignment(tmp_path):
    scene = _write(tmp_path / "scene.basis.glb")
    alignment_config = _write(tmp_path / "alignment.json", "{}")
    explicit_config = _write(tmp_path / "explicit.json", "{}")
    alignment = _write(
        tmp_path / "habitat_alignment.yaml",
        "\n".join(
            [
                f"scene_glb: {scene.name}",
                f"scene_dataset_config_file: {alignment_config.name}",
            ]
        ),
    )

    resolved = resolve_runtime_scene_config(
        data_path=tmp_path,
        alignment_yaml=alignment,
        scene_dataset_config_file=explicit_config,
    )

    assert resolved.scene_dataset_config_file == explicit_config.resolve()


def test_missing_explicit_scene_dataset_config_fails_closed(tmp_path):
    scene = _write(tmp_path / "scene.basis.glb")

    with pytest.raises(FileNotFoundError, match="missing.json"):
        resolve_runtime_scene_config(
            data_path=tmp_path,
            scene_glb=scene,
            scene_dataset_config_file=tmp_path / "missing.json",
        )
