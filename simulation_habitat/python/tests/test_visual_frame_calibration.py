from __future__ import annotations

import numpy as np
import pytest

from simulation_habitat.lite_visual_env import (
    DEFAULT_CAMERA_SENSOR_HEIGHT_M,
    LiteVisualEnv,
    MapToHabitat,
    _resolve_map_to_habitat,
    _visual_calibration_from_pose,
)


def test_merged_rgbd_frame_carries_replayable_calibration_and_causal_provenance():
    merged = LiteVisualEnv._merge_obs(
        {
            "pose": np.asarray([1.0, 2.0, 0.5], dtype=np.float32),
            "time_s": 3.0,
            "occupancy": np.zeros((4, 4), dtype=np.int16),
        },
        {
            "rgb": np.zeros((6, 8, 3), dtype=np.uint8),
            "depth": np.ones((6, 8), dtype=np.float32),
        },
    )
    provenance = merged["visual_provenance"]
    assert provenance["source"] == "natural_motion_history"
    assert provenance["branch_phase"] == "pre_decision"
    assert provenance["candidate_triggered"] is False
    assert provenance["contains_branch_after"] is False
    assert provenance["contains_hidden_truth"] is False
    assert np.asarray(provenance["intrinsics"]).shape == (3, 3)
    assert np.asarray(provenance["camera_to_world"]).shape == (4, 4)
    assert tuple(provenance["camera_image_size"]) == (8, 6)
    assert tuple(provenance["robot_pose"]) == (1.0, 2.0, 0.5)
    assert provenance["semantic_source"] == "none"


def test_visual_calibration_uses_the_real_sensor_height_and_ground_offset():
    calibration = _visual_calibration_from_pose(
        (1.0, 2.0, 0.5), width=8, height=6
    )
    assert calibration["camera_to_world"][2, 3] == pytest.approx(
        DEFAULT_CAMERA_SENSOR_HEIGHT_M
    )

    merged = LiteVisualEnv._merge_obs(
        {
            "pose": np.asarray([1.0, 2.0, 0.5], dtype=np.float32),
            "time_s": 3.0,
            "occupancy": np.zeros((4, 4), dtype=np.int16),
        },
        {"depth": np.ones((6, 8), dtype=np.float32)},
        camera_height_m=DEFAULT_CAMERA_SENSOR_HEIGHT_M + 0.4,
    )
    assert merged["visual_provenance"]["camera_to_world"][
        2, 3
    ] == pytest.approx(1.65)


def test_sibling_alignment_is_strict_but_never_overrides_explicit_config(
    tmp_path,
):
    map_yaml = tmp_path / "map.yaml"
    map_yaml.write_text("image: map.pgm\n", encoding="utf-8")
    alignment = tmp_path / "habitat_alignment.yaml"
    alignment.write_text(
        """map_yaml: map.yaml
map_to_habitat:
  tx_m: 1.0
  tz_m: 2.0
  yaw_rad: 0.25
  ground_y_m: 3.5
""",
        encoding="utf-8",
    )

    resolved = _resolve_map_to_habitat(
        map_yaml, None, require_sibling_alignment=True
    )
    assert resolved == MapToHabitat(1.0, 2.0, 0.25, 3.5)

    # An explicit all-zero transform is intentional and authoritative.  The
    # now-invalid sibling must not even be parsed in this branch.
    alignment.write_text("not: the alignment contract\n", encoding="utf-8")
    explicit = MapToHabitat()
    assert (
        _resolve_map_to_habitat(
            map_yaml, explicit, require_sibling_alignment=True
        )
        is explicit
    )


def test_required_sibling_alignment_fails_closed(tmp_path):
    map_yaml = tmp_path / "map.yaml"
    map_yaml.write_text("image: map.pgm\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="habitat_alignment.yaml"):
        _resolve_map_to_habitat(
            map_yaml, None, require_sibling_alignment=True
        )
