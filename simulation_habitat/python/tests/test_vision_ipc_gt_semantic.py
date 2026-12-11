from __future__ import annotations

from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from simulation_habitat.habitat_semantics import (
    SemanticValidationError,
    semantic_mapping_hash,
)
from simulation_habitat.vision_ipc import HabitatVisionServer
from simulation_habitat.lite_visual_env import MultiLiteVisualEnv


class _FakeSim:
    def __init__(self, frame):
        self.frame = np.asarray(frame)
        self.semantic_scene = SimpleNamespace(objects=[object()])

    def step(self, actions):
        del actions
        return {
            0: {
                "rgb": np.zeros((1, 2, 3), dtype=np.uint8),
                "depth": np.ones((1, 2), dtype=np.float32),
                "gt_semantic_diagnostic": self.frame.copy(),
            }
        }


def _server(frame):
    server = HabitatVisionServer.__new__(HabitatVisionServer)
    server.robot_ids = ["robot_1"]
    server._robot_index = {"robot_1": 0}
    server._bird_agent_id = 1
    server._sim = _FakeSim(frame)
    server._agents = []
    server._depth_source = "camera"
    server._camera_depth_max_range_m = 5.0
    server._gt_semantic_diagnostic = True
    server._scene_glb_path = "/sidecar/scene.glb"
    server._map_yaml = "/sidecar/scene.yaml"
    mapping = {1: "chair"}
    server._semantic_asset_bundle = SimpleNamespace(
        scene_dataset_config=Path("annotated.scene_dataset_config.json"),
        semantic_glb=Path("scene.semantic.glb"),
        semantic_txt=Path("scene.semantic.txt"),
        instance_to_category=mapping,
        mapping_sha256=semantic_mapping_hash(mapping),
    )
    server._sync_agent_pose = MethodType(lambda self, index, pose: None, server)
    server._sync_bird_agent_state = MethodType(lambda self: None, server)
    return server


def test_ping_exposes_scene_binding_and_g4_capability():
    response = _server([[0, 1]])._handle_request({"cmd": "ping"})

    assert response["robot_ids"] == ["robot_1"]
    assert response["scene_glb"] == "/sidecar/scene.glb"
    assert response["map_yaml"] == "/sidecar/scene.yaml"
    assert response["gt_semantic_diagnostic_enabled"] is True


def test_normal_render_never_leaks_gt_semantic():
    server = _server([[0, 1]])

    observations = server.render({"robot_1": (0.0, 0.0, 0.0)})

    assert "gt_semantic_diagnostic" not in observations["robot_1"]
    assert "rgb" in observations["robot_1"]


def test_explicit_gt_diagnostic_has_provenance_and_hash():
    server = _server([[0, 1]])

    diagnostic = server.render_gt_semantic_diagnostic(
        {"robot_1": (0.0, 0.0, 0.0)}
    )

    assert diagnostic["availability"] is True
    assert diagnostic["provenance"] == "habitat_gt_diagnostic"
    assert len(diagnostic["mapping_sha256"]) == 64
    assert diagnostic["instance_to_category"] == {"1": "chair"}
    assert diagnostic["semantic_glb"].endswith("scene.semantic.glb")
    assert diagnostic["summaries"]["robot_1"]["visible_instance_ids"] == [1]
    assert np.array_equal(
        diagnostic["observations"]["robot_1"], np.asarray([[0, 1]])
    )


def test_gt_diagnostic_all_zero_frame_fails_closed():
    server = _server([[0, 0]])

    with pytest.raises(SemanticValidationError, match="background|zero"):
        server.render_gt_semantic_diagnostic(
            {"robot_1": (0.0, 0.0, 0.0)}
        )


def test_gt_diagnostic_empty_object_table_fails_closed():
    server = _server([[0, 1]])
    server._sim.semantic_scene.objects = []

    with pytest.raises(SemanticValidationError, match="object"):
        server.render_gt_semantic_diagnostic(
            {"robot_1": (0.0, 0.0, 0.0)}
        )


def test_disabled_diagnostic_request_returns_error_without_observation():
    server = _server([[0, 1]])
    server._gt_semantic_diagnostic = False

    response = server._handle_request(
        {
            "cmd": "render_gt_semantic_diagnostic",
            "poses": {"robot_1": (0.0, 0.0, 0.0)},
        }
    )

    assert response["ok"] is False
    assert "diagnostic" not in response


def test_multilite_ipc_attaches_explicit_g4_frame_and_caches_contract():
    class _Client:
        def render_gt_semantic_diagnostic(self, poses):
            assert set(poses) == {"robot_1"}
            return {
                "availability": True,
                "provenance": "habitat_gt_diagnostic",
                "scene_dataset_config": "/sidecar/annotated.json",
                "semantic_descriptor": "/sidecar/scene.semantic.txt",
                "semantic_glb": "/sidecar/scene.semantic.glb",
                "mapping_sha256": "a" * 64,
                "instance_to_category": {"1": "chair"},
                "observations": {
                    "robot_1": np.asarray([[0, 1]], dtype=np.int32)
                },
                "summaries": {
                    "robot_1": {"semantic_nonzero_count": 1}
                },
            }

    env = MultiLiteVisualEnv.__new__(MultiLiteVisualEnv)
    env._gt_semantic_diagnostic = True
    env._vision_client = _Client()
    observations = {
        "robot_1": {"rgb": np.zeros((1, 2, 3), dtype=np.uint8)}
    }
    result = env._attach_ipc_gt_semantic_diagnostic(
        observations, {"robot_1": (0.0, 0.0, 0.0)}
    )

    assert np.array_equal(
        result["robot_1"]["gt_semantic_diagnostic"],
        np.asarray([[0, 1]], dtype=np.int32),
    )
    assert "observations" not in env._latest_gt_semantic_diagnostic
    assert env._latest_gt_semantic_diagnostic["instance_to_category"] == {
        "1": "chair"
    }
