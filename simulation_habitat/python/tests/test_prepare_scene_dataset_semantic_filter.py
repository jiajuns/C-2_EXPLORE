from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
SPEC = importlib.util.spec_from_file_location(
    "prepare_scene_dataset", SCRIPT_DIR / "prepare_scene_dataset.py"
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _scene(root: Path, scene_id: str, *, semantic: bool) -> None:
    token = scene_id.split("-", 1)[1]
    directory = root / "versioned_data" / "hm3d-0.2" / "hm3d" / "train" / scene_id
    directory.mkdir(parents=True)
    (directory / f"{token}.basis.glb").write_bytes(b"glb")
    (directory / f"{token}.basis.navmesh").write_bytes(b"nav")
    if semantic:
        (directory / f"{token}.semantic.glb").write_bytes(b"semantic")
        (directory / f"{token}.semantic.txt").write_text(
            "HM3D Semantic Annotations\n1,ABCDEF,wall,0\n",
            encoding="utf-8",
        )


def test_semantic_train_dataset_excludes_unannotated_hm3d_scenes(tmp_path):
    _scene(tmp_path, "00001-semantic", semantic=True)
    _scene(tmp_path, "00002-plain", semantic=False)

    semantic = MODULE._select_candidates(
        tmp_path, "hm3d-semantic-train", scene_ids=None
    )
    all_train = MODULE._select_candidates(tmp_path, "hm3d-train", scene_ids=None)

    assert [scene.scene_id for scene in semantic] == ["00001-semantic"]
    assert {scene.scene_id for scene in all_train} == {
        "00001-semantic",
        "00002-plain",
    }
