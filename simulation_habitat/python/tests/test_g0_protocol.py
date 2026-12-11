from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from simulation_habitat.g0_protocol import (
    build_camera_lidar_gap_from_frames,
    build_camera_lidar_gap_record,
    build_execution_horizon_provenance,
    build_visual_frame_provenance,
    camera_lidar_observation_gap,
    camera_visible_union_from_frames,
    validate_camera_lidar_gap_record,
    validate_execution_horizon_provenance,
    validate_visual_frame_provenance,
)
from simulation_habitat.lite_visual_env import LiteVisualEnv, MultiLiteVisualEnv
from simulation_habitat.rl_explore_adapter import LiteRLExploreEnv


def _calibrated_depth_frame(
    frame_id: str,
    *,
    camera_x: float,
    decision_time_s: float = 3.0,
) -> dict:
    provenance = build_visual_frame_provenance(
        capture_time_s=decision_time_s - 1.0,
        server_arrival_time_s=decision_time_s,
        decision_time_s=decision_time_s,
        frame_id=frame_id,
    )
    provenance.update(
        {
            "robot_id": frame_id.split(":", 1)[0],
            "intrinsics": np.eye(3, dtype=np.float64),
            # Camera z points along world +x; a depth of 2 m therefore ends
            # two audit-grid cells to the right of the camera origin.
            "camera_to_world": np.asarray(
                [
                    [0.0, 0.0, 1.0, camera_x],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, 0.15],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            ),
            "camera_image_size": (1, 1),
            "robot_pose": (camera_x, 0.0, 0.0),
            "server_pose": (camera_x, 0.0, 0.0),
            "semantic_source": "none",
        }
    )
    return {
        "depth": np.asarray([[2.0]], dtype=np.float32),
        "visual_provenance": provenance,
    }


def test_execution_horizon_uses_motion_cap_not_scan_spacing():
    record = build_execution_horizon_provenance(
        per_repeat_motion_budget_m=5.0,
        repeat_count=5,
        declared_execution_horizon_m=25.0,
        scan_spacing_m=1.0,
    )

    assert record["actual_execution_horizon_m"] == 25.0
    assert record["scan_spacing_m"] == 1.0
    assert record["declared_matches_actual"] is True
    assert validate_execution_horizon_provenance(record) == record


def test_historical_five_meter_declaration_fails_closed_against_25m_execution():
    record = build_execution_horizon_provenance(
        per_repeat_motion_budget_m=5.0,
        repeat_count=5,
        declared_execution_horizon_m=5.0,
        scan_spacing_m=1.0,
    )

    assert record["actual_execution_horizon_m"] == 25.0
    assert record["declared_matches_actual"] is False
    with pytest.raises(ValueError, match="does not match"):
        validate_execution_horizon_provenance(record)


def test_visual_provenance_accepts_only_causal_natural_history():
    record = build_visual_frame_provenance(
        capture_time_s=3.0,
        server_arrival_time_s=4.0,
        decision_time_s=5.0,
        frame_id="robot_1:0",
    )

    assert validate_visual_frame_provenance(record) == record


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"server_arrival_time_s": 6.0}, "decision time"),
        ({"branch_phase": "branch_after"}, "pre-decision"),
        ({"candidate_triggered": True}, "candidate-triggered"),
        ({"contains_branch_after": True}, "branch-after"),
        ({"contains_hidden_truth": True}, "hidden ground truth"),
    ],
)
def test_visual_provenance_forbidden_sources_fail_closed(changes, message):
    record = build_visual_frame_provenance(
        capture_time_s=3.0,
        server_arrival_time_s=4.0,
        decision_time_s=5.0,
    )
    invalid = copy.deepcopy(record)
    invalid.update(changes)

    with pytest.raises(ValueError, match=message):
        validate_visual_frame_provenance(invalid)


def test_camera_lidar_gap_is_evidence_only_and_reproducible():
    camera = np.asarray([[1, 1, 0], [1, 0, 1]], dtype=bool)
    lidar = np.asarray([[1, 0, 0], [0, 0, 1]], dtype=bool)
    floor = np.asarray([[1, 1, 1], [1, 0, 0]], dtype=bool)

    record = build_camera_lidar_gap_record(
        scene="unit-scene",
        decision_step=7,
        camera_visible_mask=camera,
        lidar_explored_mask=lidar,
        valid_floor_mask=floor,
        map_resolution_m=0.5,
    )

    assert record["camera_only_cell_count"] == 2
    assert record["camera_only_area_m2"] == 0.5
    assert record["camera_only_fraction_of_camera_visible"] == pytest.approx(2 / 3)
    assert record["camera_only_fraction_of_valid_floor"] == 0.5
    assert record["evidence_only"] is True
    assert validate_camera_lidar_gap_record(record) == record


def test_camera_lidar_gap_empty_denominators_are_explicit_null():
    empty = np.zeros((2, 3), dtype=bool)
    metrics = camera_lidar_observation_gap(
        empty,
        empty,
        valid_floor_mask=empty,
        map_resolution_m=0.1,
    )

    assert metrics["camera_only_fraction_of_camera_visible"] is None
    assert metrics["camera_only_fraction_of_valid_floor"] is None


@pytest.mark.parametrize(
    ("camera", "lidar", "floor"),
    [
        (np.zeros((2, 2, 1)), np.zeros((2, 2)), None),
        (np.zeros((2, 2)), np.zeros((3, 2)), None),
        (np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((4, 1))),
    ],
)
def test_camera_lidar_gap_rejects_shape_or_resolution_mismatch(
    camera, lidar, floor
):
    with pytest.raises(ValueError, match="mask"):
        camera_lidar_observation_gap(
            camera,
            lidar,
            valid_floor_mask=floor,
            map_resolution_m=0.1,
        )


def test_depth_frames_form_replayable_snapshot_union_and_gap_record():
    frames = [
        _calibrated_depth_frame("robot_1:move:0", camera_x=0.0),
        _calibrated_depth_frame("robot_2:decision:3", camera_x=2.0),
    ]
    camera_union, projection = camera_visible_union_from_frames(
        frames,
        map_shape=(1, 5),
        map_origin_xy=(0.0, 0.0),
        map_resolution_m=1.0,
        snapshot_decision_time_s=3.0,
        pixel_stride=1,
    )

    assert camera_union.tolist() == [[True, True, True, True, True]]
    assert projection["frame_ids"] == [
        "robot_1:move:0",
        "robot_2:decision:3",
    ]
    assert len(projection["protocol_sha256"]) == 64

    record = build_camera_lidar_gap_from_frames(
        scene="/maps/unit-scene/map.yaml",
        decision_step=3,
        frames=frames,
        lidar_observed_mask=np.asarray(
            [[True, False, True, False, False]], dtype=bool
        ),
        map_resolution_m=1.0,
        map_origin_xy=(0.0, 0.0),
        snapshot_decision_time_s=3.0,
        pixel_stride=1,
    )

    assert record["camera_visible_cell_count"] == 5
    assert record["lidar_explored_cell_count"] == 2
    assert record["camera_only_cell_count"] == 3
    assert record["camera_only_area_m2"] == 3.0
    assert record["student_input"] is False
    assert record["valid_floor_mask_source"] == "audit_grid_extent"
    json.dumps(record, sort_keys=True, allow_nan=False)
    assert validate_camera_lidar_gap_record(record) == record

    tampered = copy.deepcopy(record)
    tampered["camera_projection"]["pixel_stride"] = 2
    with pytest.raises(ValueError, match="protocol hash"):
        validate_camera_lidar_gap_record(tampered)


def test_camera_union_rejects_duplicate_ids_and_future_or_uncalibrated_frames():
    frame = _calibrated_depth_frame("robot_1:duplicate", camera_x=0.0)
    kwargs = {
        "map_shape": (1, 5),
        "map_origin_xy": (0.0, 0.0),
        "map_resolution_m": 1.0,
        "snapshot_decision_time_s": 3.0,
        "pixel_stride": 1,
    }
    with pytest.raises(ValueError, match="duplicate camera frame_id"):
        camera_visible_union_from_frames([frame, copy.deepcopy(frame)], **kwargs)

    future = copy.deepcopy(frame)
    future["visual_provenance"].update(
        {
            "capture_time_s": 3.5,
            "server_arrival_time_s": 4.0,
            "decision_time_s": 4.0,
            "frame_id": "robot_1:future",
        }
    )
    with pytest.raises(ValueError, match="snapshot decision time|future decision"):
        camera_visible_union_from_frames([future], **kwargs)

    uncalibrated = copy.deepcopy(frame)
    uncalibrated["visual_provenance"].pop("intrinsics")
    with pytest.raises(ValueError, match="replayable calibration"):
        camera_visible_union_from_frames([uncalibrated], **kwargs)

    nonfinite = copy.deepcopy(frame)
    nonfinite["visual_provenance"]["camera_to_world"][0, 0] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        camera_visible_union_from_frames([nonfinite], **kwargs)

    empty_depth = copy.deepcopy(frame)
    empty_depth["depth"][:] = np.nan
    with pytest.raises(ValueError, match="no valid projected cells"):
        camera_visible_union_from_frames([empty_depth], **kwargs)


def test_camera_union_requires_complete_pose_and_semantic_provenance():
    frame = _calibrated_depth_frame("robot_1:strict", camera_x=0.0)
    kwargs = {
        "map_shape": (1, 5),
        "map_origin_xy": (0.0, 0.0),
        "map_resolution_m": 1.0,
        "snapshot_decision_time_s": 3.0,
        "pixel_stride": 1,
    }
    for field in ("robot_pose", "server_pose", "semantic_source"):
        invalid = copy.deepcopy(frame)
        invalid["visual_provenance"].pop(field)
        with pytest.raises(ValueError, match="replayable calibration/provenance"):
            camera_visible_union_from_frames([invalid], **kwargs)

    segformer = copy.deepcopy(frame)
    segformer["visual_provenance"]["semantic_source"] = "segformer"
    with pytest.raises(ValueError, match="ontology_sha256"):
        camera_visible_union_from_frames([segformer], **kwargs)


def test_runtime_gap_record_prefixes_robot_ids_and_uses_server_hard_map():
    env = LiteRLExploreEnv.__new__(LiteRLExploreEnv)
    env.robot_names = ["robot_1", "robot_2"]
    env._step_count = 3
    env.time_seconds = 3.0
    env.server_global_map = np.asarray([[0, -1, 1, -1, -1]], dtype=np.int16)
    env._server_robot_positions = {
        "robot_1": np.asarray([0.0, 0.0, 0.0]),
        "robot_2": np.asarray([2.0, 0.0, 0.0]),
    }
    env.visual_env = type(
        "VisualEnv",
        (),
        {
            "_map_yaml": "/maps/unit-scene/map.yaml",
            "_depth_source": "camera",
            "map_resolution": 1.0,
            "map_origin_xy": (0.0, 0.0),
        },
    )()
    first = _calibrated_depth_frame("decision:3", camera_x=0.0)
    second = _calibrated_depth_frame("decision:3", camera_x=2.0)
    env._last_packet = {
        "agents": {"robot_1": first, "robot_2": second},
        "intermediate_observations": {},
    }

    record = env.get_camera_lidar_gap_record()

    assert record is not None
    assert record["scene"] == "/maps/unit-scene/map.yaml"
    assert record["decision_step"] == 3
    assert record["camera_projection"]["frame_ids"] == [
        "robot_1:decision:3",
        "robot_2:decision:3",
    ]
    assert record["camera_projection"]["frame_provenance"][1][
        "server_pose"
    ] == [2.0, 0.0, 0.0]
    assert record["lidar_observed_source"] == "server_global_map_non_unknown"

    env.visual_env._depth_source = "lidar_projected"
    with pytest.raises(ValueError, match="camera depth"):
        env.get_camera_lidar_gap_record()


def test_runtime_gap_is_default_off_without_frames_but_fails_on_missing_scene():
    env = LiteRLExploreEnv.__new__(LiteRLExploreEnv)
    env.robot_names = ["robot_1"]
    env._step_count = 0
    env.time_seconds = 0.0
    env.server_global_map = np.asarray([[0]], dtype=np.int16)
    env._server_robot_positions = {
        "robot_1": np.asarray([0.0, 0.0, 0.0]),
    }
    env.visual_env = type(
        "VisualEnv",
        (),
        {"_map_yaml": None, "map_resolution": 1.0, "map_origin_xy": (0.0, 0.0)},
    )()
    env._last_packet = {"agents": {"robot_1": {}}, "intermediate_observations": {}}
    assert env.get_camera_lidar_gap_record() is None

    env._last_packet["agents"]["robot_1"] = _calibrated_depth_frame(
        "decision:0", camera_x=0.0, decision_time_s=0.0
    )
    with pytest.raises(ValueError, match="stable.*scene provenance"):
        env.get_camera_lidar_gap_record()


def test_visualization_snapshot_marks_empty_camera_projection_unavailable():
    env = LiteRLExploreEnv.__new__(LiteRLExploreEnv)

    def empty_projection():
        raise ValueError(
            "camera frames produced no valid projected cells; "
            "depth/calibration audit fails closed"
        )

    env.get_camera_lidar_gap_record = empty_projection

    fields = env._camera_lidar_gap_visualization_fields()

    assert fields["camera_lidar_gap"] is None
    assert fields["camera_lidar_gap_unavailable"] == {
        "schema": "g0.camera_lidar_gap_unavailable.v1",
        "reason": "no_valid_projected_cells",
        "detail": (
            "camera frames produced no valid projected cells; "
            "depth/calibration audit fails closed"
        ),
        "student_input": False,
    }


def test_visualization_snapshot_preserves_other_camera_audit_failures():
    env = LiteRLExploreEnv.__new__(LiteRLExploreEnv)

    def invalid_calibration():
        raise ValueError("camera frame provenance lacks replayable calibration")

    env.get_camera_lidar_gap_record = invalid_calibration

    with pytest.raises(ValueError, match="replayable calibration"):
        env._camera_lidar_gap_visualization_fields()


def test_visual_env_exposes_authoritative_horizon():
    env = MultiLiteVisualEnv.__new__(MultiLiteVisualEnv)
    env._lite_envs = [
        type("Lite", (), {"_max_step_distance_m": 5.0})(),
        type("Lite", (), {"_max_step_distance_m": 5.0})(),
    ]

    record = env.execution_horizon_provenance(
        5,
        declared_execution_horizon_m=25.0,
        scan_spacing_m=1.0,
    )

    assert record["actual_execution_horizon_m"] == 25.0

    default_declaration = env.execution_horizon_provenance(
        5,
        scan_spacing_m=1.0,
    )
    assert default_declaration["declared_execution_horizon_m"] == 25.0
    assert default_declaration["declared_matches_actual"] is True


def test_decision_rgbd_packet_has_causal_provenance_without_gt():
    merged = LiteVisualEnv._merge_obs(
        {"time_s": 7.5, "occupancy": np.zeros((1, 1), dtype=np.int16)},
        {
            "rgb": np.zeros((1, 1, 3), dtype=np.uint8),
            "depth": np.ones((1, 1), dtype=np.float32),
            "gt_semantic_diagnostic": np.ones((1, 1), dtype=np.int32),
        },
    )

    assert "gt_semantic_diagnostic" not in merged
    provenance = merged["visual_provenance"]
    assert provenance["capture_time_s"] == 7.5
    assert provenance["server_arrival_time_s"] == 7.5
    assert provenance["decision_time_s"] == 7.5
    assert validate_visual_frame_provenance(provenance) == provenance


def test_decision_packet_exposes_gt_semantic_only_with_explicit_g4_switch():
    semantic = np.ones((1, 1), dtype=np.int32)
    merged = LiteVisualEnv._merge_obs(
        {"time_s": 7.5, "occupancy": np.zeros((1, 1), dtype=np.int16)},
        {
            "rgb": np.zeros((1, 1, 3), dtype=np.uint8),
            "depth": np.ones((1, 1), dtype=np.float32),
            "gt_semantic_diagnostic": semantic,
        },
        include_gt_semantic_diagnostic=True,
    )

    assert np.array_equal(merged["gt_semantic_diagnostic"], semantic)
