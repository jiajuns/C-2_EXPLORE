from __future__ import annotations

import copy
from dataclasses import dataclass, field
from types import MethodType

import numpy as np
import pytest

from simulation_habitat.lite_visual_env import (
    DEFAULT_CAMERA_SENSOR_HEIGHT_M,
    MapToHabitat,
    MultiLiteVisualEnv,
    _restore_habitat_agent_states,
)
from simulation_habitat.vision_ipc import HabitatVisionServer


@dataclass
class _FakeState:
    position: np.ndarray
    rotation: np.ndarray
    sensor_states: dict = field(default_factory=dict)


class _FakeAgent:
    def __init__(self, marker: float):
        self.state = _FakeState(
            position=np.asarray([marker, marker + 1.0, marker + 2.0]),
            rotation=np.asarray([marker + 3.0, marker + 4.0]),
            sensor_states={
                "rgb": {
                    "position": np.asarray([marker + 5.0, marker + 6.0]),
                    "rotation": np.asarray([marker + 7.0]),
                }
            },
        )
        self.restore_flags = []

    def get_state(self):
        return copy.deepcopy(self.state)

    def set_state(self, state, *, infer_sensor_states=True):
        self.restore_flags.append(bool(infer_sensor_states))
        self.state = copy.deepcopy(state)


class _FakeSim:
    def __init__(self, agents, *, fail=False):
        self.agents = agents
        self.fail = bool(fail)

    def step(self, actions):
        del actions
        for index, agent in enumerate(self.agents):
            agent.state.position[...] = 1000.0 + index
            agent.state.rotation[...] = 2000.0 + index
            agent.state.sensor_states["rgb"]["position"][...] = 3000.0 + index
            agent.state.sensor_states["rgb"]["rotation"][...] = 4000.0 + index
        if self.fail:
            raise RuntimeError("synthetic render failure")
        return {
            0: {
                "rgb": np.zeros((1, 1, 3), dtype=np.uint8),
                "depth": np.ones((1, 1), dtype=np.float32),
            }
        }


class _FakeLite:
    def __init__(self, value=0):
        self.value = int(value)
        self.pose = (0.0, 0.0, 0.0)

    def snapshot_state(self):
        return {"value": self.value}

    def restore_state(self, state):
        self.value = int(state["value"])


def _state_signature(agent):
    state = agent.get_state()
    return (
        state.position.tobytes(),
        state.rotation.tobytes(),
        state.sensor_states["rgb"]["position"].tobytes(),
        state.sensor_states["rgb"]["rotation"].tobytes(),
    )


def _make_intermediate_env(*, render_fails=False):
    env = MultiLiteVisualEnv.__new__(MultiLiteVisualEnv)
    env._render_mode = "embedded"
    env._vision_client = None
    env._robot_ids = ["robot_1"]
    env._num_agents = 1
    env._agents = [_FakeAgent(1.0), _FakeAgent(10.0)]
    env._bird_agent_id = 1
    env._sim = _FakeSim(env._agents, fail=render_fails)
    env._ground_height_grid = None

    def _sync(self, agent_id, pose):
        self._agents[agent_id].state.position[...] = np.asarray(pose)
        self._agents[self._bird_agent_id].state.position[...] = -999.0

    env._sync_agent_pose = MethodType(_sync, env)
    return env


@pytest.mark.parametrize("render_fails", [False, True])
def test_intermediate_render_restores_every_body_and_sensor_state(render_fails):
    env = _make_intermediate_env(render_fails=render_fails)
    before = [_state_signature(agent) for agent in env._agents]

    render_request = {
        "robot_1": {
            "intermediate_poses": [(4.0, 5.0, 0.25)],
            "intermediate_capture_times_s": [2.0],
            "execution_end_time_s": 3.0,
        }
    }
    if render_fails:
        with pytest.raises(
            RuntimeError,
            match="required embedded intermediate RGB-D frame",
        ):
            env._render_intermediate_observations(render_request)
        result = None
    else:
        result = env._render_intermediate_observations(render_request)

    assert [_state_signature(agent) for agent in env._agents] == before
    assert all(agent.restore_flags[-1] is False for agent in env._agents)
    if result is not None:
        provenance = result["robot_1"][0]["visual_provenance"]
        assert provenance["capture_time_s"] == 2.0
        assert provenance["server_arrival_time_s"] == 3.0
        assert provenance["decision_time_s"] == 3.0
        assert provenance["source"] == "natural_motion_history"
        assert provenance["camera_to_world"][2, 3] == pytest.approx(
            DEFAULT_CAMERA_SENSOR_HEIGHT_M
        )


def test_intermediate_render_fails_closed_when_rgbd_is_incomplete():
    env = _make_intermediate_env()
    env._sim.step = lambda actions: {
        0: {"rgb": np.zeros((1, 1, 3), dtype=np.uint8)}
    }

    with pytest.raises(
        RuntimeError,
        match="required embedded intermediate RGB-D frame",
    ):
        env._render_intermediate_observations(
            {
                "robot_1": {
                    "intermediate_poses": [(4.0, 5.0, 0.25)],
                    "intermediate_capture_times_s": [2.0],
                    "execution_end_time_s": 3.0,
                }
            }
        )


def test_visual_snapshot_restore_preserves_explicit_habitat_sensor_states():
    env = MultiLiteVisualEnv.__new__(MultiLiteVisualEnv)
    env._rng = np.random.default_rng(5)
    env._suggested_reset_poses = [(0.0, 0.0, 0.0)]
    env._last_packet = {"marker": 1}
    env._latest_lidar_observations = {}
    env._lite_envs = [_FakeLite(8)]
    env._agents = [_FakeAgent(2.0), _FakeAgent(20.0)]

    snapshot = env.snapshot_state()
    expected = [_state_signature(agent) for agent in env._agents]
    for agent in env._agents:
        agent.state.position[...] = -1.0
        agent.state.sensor_states["rgb"]["position"][...] = -2.0
    env._lite_envs[0].value = -3

    env.restore_state(snapshot)

    assert [_state_signature(agent) for agent in env._agents] == expected
    assert env._lite_envs[0].value == 8
    assert all(agent.restore_flags[-1] is False for agent in env._agents)


def test_intermediate_frames_never_expose_gt_semantic_diagnostic():
    env = _make_intermediate_env()

    def _step_with_semantic(actions):
        del actions
        return {
            0: {
                "rgb": np.zeros((1, 1, 3), dtype=np.uint8),
                "depth": np.ones((1, 1), dtype=np.float32),
                "gt_semantic_diagnostic": np.ones((1, 1), dtype=np.int32),
            }
        }

    env._sim.step = _step_with_semantic
    result = env._render_intermediate_observations(
        {
            "robot_1": {
                "intermediate_poses": [(4.0, 5.0, 0.25)],
                "intermediate_capture_times_s": [2.0],
                "execution_end_time_s": 3.0,
            }
        }
    )

    assert "gt_semantic_diagnostic" not in result["robot_1"][0]


def test_intermediate_frames_detach_reused_habitat_sensor_buffers():
    env = _make_intermediate_env()
    shared_rgb = np.zeros((1, 1, 3), dtype=np.uint8)
    calls = 0

    def _step_with_reused_buffer(actions):
        nonlocal calls
        del actions
        calls += 1
        shared_rgb[...] = calls
        return {
            0: {
                "rgb": shared_rgb,
                "depth": np.ones((1, 1), dtype=np.float32),
            }
        }

    env._sim.step = _step_with_reused_buffer
    result = env._render_intermediate_observations(
        {
            "robot_1": {
                "intermediate_poses": [
                    (4.0, 5.0, 0.25),
                    (5.0, 5.0, 0.25),
                ],
                "intermediate_capture_times_s": [2.0, 3.0],
                "execution_end_time_s": 4.0,
            }
        }
    )

    first, second = result["robot_1"]
    assert np.array_equal(first["rgb"], np.full((1, 1, 3), 1, np.uint8))
    assert np.array_equal(second["rgb"], np.full((1, 1, 3), 2, np.uint8))
    assert not np.shares_memory(first["rgb"], second["rgb"])


def test_intermediate_visual_history_drops_action_start_duplicate_only():
    env = _make_intermediate_env()

    result = env._render_intermediate_observations(
        {
            "robot_1": {
                "intermediate_poses": [
                    (4.0, 5.0, 0.25),
                    (5.0, 5.0, 0.25),
                    (6.0, 5.0, 0.25),
                ],
                "intermediate_capture_times_s": [1.0, 2.0, 3.0],
                "execution_start_time_s": 1.0,
                "execution_end_time_s": 4.0,
            }
        }
    )

    frames = result["robot_1"]
    assert [tuple(frame["pose"]) for frame in frames] == [
        (5.0, 5.0, 0.25),
        (6.0, 5.0, 0.25),
    ]
    capture_times = [
        frame["visual_provenance"]["capture_time_s"] for frame in frames
    ]
    assert capture_times == [2.0, 3.0]
    assert all(capture_time > 1.0 for capture_time in capture_times)
    assert all(capture_time < 4.0 for capture_time in capture_times)


def test_intermediate_g4_oracle_explicitly_exposes_gt_semantic_diagnostic():
    env = _make_intermediate_env()
    env._gt_semantic_diagnostic = True

    def _step_with_semantic(actions):
        del actions
        return {
            0: {
                "rgb": np.zeros((1, 1, 3), dtype=np.uint8),
                "depth": np.ones((1, 1), dtype=np.float32),
                "gt_semantic_diagnostic": np.ones((1, 1), dtype=np.int32),
            }
        }

    env._sim.step = _step_with_semantic
    result = env._render_intermediate_observations(
        {
            "robot_1": {
                "intermediate_poses": [(4.0, 5.0, 0.25)],
                "intermediate_capture_times_s": [2.0],
                "execution_end_time_s": 3.0,
            }
        }
    )

    assert np.array_equal(
        result["robot_1"][0]["gt_semantic_diagnostic"],
        np.ones((1, 1), dtype=np.int32),
    )


def test_runtime_without_explicit_sensor_state_restore_fails_closed():
    class _LegacyAgent:
        def set_state(self, state):
            self.state = state

    agents = [_LegacyAgent(), _FakeAgent(30.0)]
    states = [_FakeAgent(40.0).get_state(), _FakeAgent(50.0).get_state()]

    with pytest.raises(RuntimeError, match="explicitly restore"):
        _restore_habitat_agent_states(agents, states)

    # Restoration is still attempted for every remaining agent before the
    # unsupported runtime is reported.
    assert agents[1].restore_flags == [False]


def test_intermediate_frame_calibration_includes_local_ground_offset():
    env = _make_intermediate_env()
    env._get_ground_height_offset = MethodType(
        lambda self, pose: 0.4, env
    )

    result = env._render_intermediate_observations(
        {
            "robot_1": {
                "intermediate_poses": [(4.0, 5.0, 0.25)],
                "intermediate_capture_times_s": [2.0],
                "execution_end_time_s": 3.0,
            }
        }
    )

    provenance = result["robot_1"][0]["visual_provenance"]
    assert provenance["camera_to_world"][2, 3] == pytest.approx(1.65)


def test_ipc_pose_stacks_sibling_ground_height_and_reinfers_sensor_state():
    class _Map:
        width = 2
        height = 4
        meta = type(
            "Meta", (), {"origin_xy": (0.0, 0.0), "resolution": 1.0}
        )()

        @staticmethod
        def world_to_grid(x, y):
            del x, y
            return 1, 0

    class _Agent(_FakeAgent):
        def set_state(self, state, *, infer_sensor_states=True):
            super().set_state(
                state, infer_sensor_states=infer_sensor_states
            )
            if infer_sensor_states:
                self.state.sensor_states["rgb"] = {
                    "position": self.state.position
                    + np.asarray(
                        [0.0, DEFAULT_CAMERA_SENSOR_HEIGHT_M, 0.0]
                    ),
                    "rotation": copy.deepcopy(self.state.rotation),
                }

    server = HabitatVisionServer.__new__(HabitatVisionServer)
    server._gt_map = _Map()
    server._ground_height_grid = np.asarray(
        [[0.0, 0.7], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        dtype=np.float32,
    )
    server._map_to_habitat = MapToHabitat(
        tx_m=10.0, tz_m=20.0, yaw_rad=0.0, ground_y_m=3.0
    )
    server._agents = [_Agent(0.0)]
    server._sync_bird_agent_state = lambda: None

    server._sync_agent_pose(0, (1.0, 2.0, 0.0))

    state = server._agents[0].get_state()
    assert state.position == pytest.approx([11.0, 3.7, 22.0])
    assert state.sensor_states["rgb"]["position"] == pytest.approx(
        [11.0, 4.95, 22.0]
    )
    assert server._agents[0].restore_flags[-1] is True


def test_fixed_astar_teleport_packet_preserves_intermediate_frames():
    class _Lite:
        @staticmethod
        def step_to_position(target):
            return (
                {"pose": (float(target[0]), float(target[1]), 0.0)},
                0.0,
                False,
                {
                    "intermediate_poses": [(0.5, 0.5, 0.0)],
                    "intermediate_capture_times_s": [1.0],
                },
            )

    env = MultiLiteVisualEnv.__new__(MultiLiteVisualEnv)
    env._robot_ids = ["robot_1"]
    env._lite_envs = [_Lite()]
    env._enable_intermediate_rgb = True
    env._resolve_target_map = MethodType(
        lambda self, targets: {"robot_1": targets["robot_1"]}, env
    )
    env._sync_agent_pose = MethodType(lambda self, index, pose: None, env)
    captured = {}

    def _render_intermediate(self, infos):
        captured.update(infos)
        return {"robot_1": [{"frame": "path"}]}

    env._render_intermediate_observations = MethodType(
        _render_intermediate, env
    )
    env._render_all = MethodType(lambda self, observations: [{}], env)
    env._maybe_refresh_lidar_observations = MethodType(
        lambda self, observations: None, env
    )
    env._build_packet = MethodType(
        lambda self, lite, visual, active_robot: {"agents": {}}, env
    )

    packet = env.teleport_positions({"robot_1": (2.0, 3.0)})

    assert captured["robot_1"]["intermediate_poses"] == [(0.5, 0.5, 0.0)]
    assert packet["intermediate_observations"] == {
        "robot_1": [{"frame": "path"}]
    }
