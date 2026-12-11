from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def ensure_habitat_test_scenes(data_path: str | Path) -> Path:
    data_path = Path(data_path)
    data_path.mkdir(parents=True, exist_ok=True)
    scenes_dir = data_path / "versioned_data" / "habitat_test_scenes"
    if scenes_dir.exists():
        return scenes_dir
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "habitat_sim.utils.datasets_download",
            "--uids",
            "habitat_test_scenes",
            "--data-path",
            str(data_path),
        ]
    )
    return scenes_dir


def find_any_scene_glb(test_scenes_dir: str | Path) -> Path:
    test_scenes_dir = Path(test_scenes_dir)
    glbs = sorted(test_scenes_dir.rglob("*.glb"))
    if not glbs:
        raise FileNotFoundError(f"No .glb found under {test_scenes_dir}")
    return glbs[0]
