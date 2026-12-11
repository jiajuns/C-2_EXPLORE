from __future__ import annotations

import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from simulation_habitat.map_conversion_qa import audit_map_bundle
from st_entrygraph_lite.maps import MapMeta, PgmMap, save_ground_height_grid, save_ros_map


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import prepare_scene_dataset as prepare


def _write_bundle(root: Path, scene_glb: Path, *, disconnected: bool = False) -> Path:
    out_dir = root / "hm3d_00001_test_auto"
    grid = np.ones((7, 7), dtype=np.int8)
    grid[1:6, 1:6] = 0
    if disconnected:
        grid[3, :] = 1
    map_data = PgmMap(
        grid=grid,
        meta=MapMeta(
            resolution=0.1,
            origin_xy=(0.0, 0.0),
            occupied_thresh=0.65,
            free_thresh=0.196,
        ),
    )
    save_ros_map(map_data, out_dir)
    save_ground_height_grid(np.zeros_like(grid, dtype=np.float32), out_dir)
    pose = {"x": 0.15, "y": 0.15, "yaw": 0.0, "floor_y_m": 1.25}
    (out_dir / "suggested_init_pose.yaml").write_text(
        yaml.safe_dump(pose, sort_keys=False),
        encoding="utf-8",
    )
    alignment = {
        "world_name": out_dir.name,
        "map_yaml": "map.yaml",
        "scene_glb": str(scene_glb.resolve()),
        "map_to_habitat": {"tx_m": 0.0, "tz_m": 0.0, "yaw_rad": 0.0, "ground_y_m": 1.25},
        "gazebo_robot_poses": {
            "robot_1": {"x": 0.15, "y": 0.15, "z": 0.06, "yaw": 0.0},
        },
        "rl_initial_positions": [[0.15, 0.15]],
    }
    (out_dir / "habitat_alignment.yaml").write_text(
        yaml.safe_dump(alignment, sort_keys=False),
        encoding="utf-8",
    )
    (out_dir / "sim_config.yaml").write_text(
        yaml.safe_dump({"battery": {"battery_capacity_wh": 3.0}, "communication": {"max_range_meters": 10.0}}),
        encoding="utf-8",
    )
    return out_dir


def _write_hm3d_candidate(data_path: Path) -> tuple[Path, Path]:
    scene_dir = data_path / "versioned_data" / "hm3d-0.2" / "hm3d" / "train" / "00001-test"
    scene_dir.mkdir(parents=True)
    scene_glb = scene_dir / "test.basis.glb"
    navmesh = scene_dir / "test.basis.navmesh"
    scene_glb.write_bytes(b"fake glb for artifact-path QA")
    navmesh.write_bytes(b"fake navmesh for discovery")
    return scene_glb, navmesh


def test_map_bundle_qa_recomputes_all_required_checks(tmp_path: Path) -> None:
    scene_glb = tmp_path / "scene.basis.glb"
    scene_glb.write_bytes(b"scene")
    out_dir = _write_bundle(tmp_path, scene_glb)

    result = audit_map_bundle(out_dir, expected_resolution_m=0.1, expected_scene_glb=scene_glb)

    assert result["passed"] is True
    assert all(result["checks"].values())
    assert result["metrics"]["free_component_count_4"] == 1
    assert result["metrics"]["ground_grid_shape"] == [7, 7]
    assert set(result["artifacts"]) == {
        "map.pgm",
        "map.yaml",
        "ground_height_grid.npy",
        "habitat_alignment.yaml",
        "sim_config.yaml",
    }
    assert all(len(row["sha256"]) == 64 for row in result["artifacts"].values())


def test_map_bundle_qa_fails_closed_on_connectivity_ground_and_scene_path(tmp_path: Path) -> None:
    scene_glb = tmp_path / "scene.basis.glb"
    other_scene = tmp_path / "other.basis.glb"
    scene_glb.write_bytes(b"scene")
    other_scene.write_bytes(b"other")
    out_dir = _write_bundle(tmp_path, scene_glb, disconnected=True)
    ground = np.load(out_dir / "ground_height_grid.npy")
    ground[0, 0] = np.nan
    np.save(out_dir / "ground_height_grid.npy", ground)

    result = audit_map_bundle(out_dir, expected_resolution_m=0.1, expected_scene_glb=other_scene)

    assert result["passed"] is False
    assert result["checks"]["free_space_4_connected"] is False
    assert result["checks"]["ground_grid_finite"] is False
    assert result["checks"]["alignment_scene_glb"] is False
    assert any("4-connected" in error for error in result["errors"])


def test_scene_conversion_writes_complete_qa_clean_bundle(tmp_path: Path, monkeypatch) -> None:
    scene_glb = tmp_path / "test.basis.glb"
    navmesh = tmp_path / "test.basis.navmesh"
    scene_glb.write_bytes(b"scene")
    navmesh.write_bytes(b"navmesh")
    grid = np.ones((9, 9), dtype=np.int8)
    grid[1:8, 1:8] = 0
    built_map = PgmMap(
        grid=grid,
        meta=MapMeta(
            resolution=0.1,
            origin_xy=(0.0, 0.0),
            occupied_thresh=0.65,
            free_thresh=0.196,
        ),
    )
    captured_seed = []

    def fake_build(*args, **kwargs):
        del args
        captured_seed.append(kwargs["seed"])
        return SimpleNamespace(
            gt_map=built_map,
            ground_height_grid_m=np.zeros_like(grid, dtype=np.float32),
            suggested_init_pose_xy_yaw=(99.0, 99.0, 0.25),
            floor_y_m=1.5,
        )

    monkeypatch.setattr(prepare, "build_2d_occupancy_from_habitat_scene", fake_build)
    monkeypatch.setattr(prepare, "_validate_lite_map", lambda *args, **kwargs: (3, True, 2))
    scene = prepare.CandidateScene("hm3d", "train", "00001-test", scene_glb, navmesh)

    report = prepare._process_scene_floor(
        scene,
        tmp_path / "maps",
        resolution=0.1,
        min_free_area_m2=0.0,
        skip_existing=False,
        floor_y=1.5,
        floor_levels=1,
        floor_y_span=0.0,
        base_reasons=[],
        floor_suffix=None,
        report_scene_id=scene.scene_id,
    )

    assert report.accepted is True
    assert len(captured_seed) == 1
    qa = audit_map_bundle(report.output_dir, expected_resolution_m=0.1, expected_scene_glb=scene_glb)
    assert qa["passed"] is True
    assert qa["metrics"]["alignment_rl_initial_position_count"] == 5
    assert qa["metrics"]["alignment_rl_initial_positions_on_free_count"] == 5
    assert qa["checks"]["initial_pose_on_free_cell"] is True


def test_prepare_scene_qa_only_writes_jsonl_manifest_and_resumes(tmp_path: Path, monkeypatch) -> None:
    data_path = tmp_path / "data"
    maps_dir = tmp_path / "maps"
    scene_glb, _ = _write_hm3d_candidate(data_path)
    _write_bundle(maps_dir, scene_glb)

    common_args = [
        "prepare_scene_dataset.py",
        "--data-path",
        str(data_path),
        "--out",
        str(maps_dir),
        "--dataset",
        "hm3d-train",
        "--expected-scene-count",
        "1",
        "--skip-existing",
    ]
    monkeypatch.setattr(sys, "argv", common_args + ["--qa-only"])
    assert prepare.main() == 0

    jsonl_path = maps_dir / "scene_map_conversion.jsonl"
    manifest_path = maps_dir / "scene_map_conversion_manifest.json"
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert rows[-1]["disposition"] == "qa_only"
    assert rows[-1]["status"] == "completed"
    assert manifest["completed_scene_count"] == 1
    assert manifest["all_completed"] is True

    monkeypatch.setattr(sys, "argv", common_args + ["--resume"])
    assert prepare.main() == 0
    resumed_rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert resumed_rows[-1]["disposition"] == "resumed_jsonl"
    assert resumed_rows[-1]["qa"][0]["passed"] is True


def test_scene_count_guard_fails_before_writing_outputs(tmp_path: Path, monkeypatch) -> None:
    data_path = tmp_path / "data"
    maps_dir = tmp_path / "maps"
    _write_hm3d_candidate(data_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_scene_dataset.py",
            "--data-path",
            str(data_path),
            "--out",
            str(maps_dir),
            "--dataset",
            "hm3d-train",
            "--expected-scene-count",
            "145",
            "--qa-only",
        ],
    )

    assert prepare.main() == 3
    assert not (maps_dir / "scene_map_conversion.jsonl").exists()


def test_spawn_workers_receive_declared_gpu_devices() -> None:
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=context,
        initializer=prepare._worker_initializer,
        initargs=(("3", "7"),),
    ) as executor:
        rows = [future.result() for future in [executor.submit(prepare._worker_runtime_metadata) for _ in range(4)]]

    assert all(row["worker_pid"] != os.getpid() for row in rows)
    assert {row["gpu_device"] for row in rows}.issubset({"3", "7"})
