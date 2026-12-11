from __future__ import annotations

import sys
import types

import pytest

from simulation_habitat.lite_visual_env import (
    _build_habitat_sim,
    _make_lite_primary_sensor_specs,
    _normalize_agent_sensor_observation,
)


class _SensorType:
    COLOR = "color"
    DEPTH = "depth"
    SEMANTIC = "semantic"


class _CameraSensorSpec:
    pass


def _sensor_bindings():
    return types.SimpleNamespace(
        CameraSensorSpec=_CameraSensorSpec,
    ), types.SimpleNamespace(SensorType=_SensorType)


def test_semantic_diagnostic_sensor_is_explicit_and_default_off():
    habitat_sim, hsim = _sensor_bindings()

    default_specs = _make_lite_primary_sensor_specs(
        habitat_sim, hsim, width=32, height=24
    )
    diagnostic_specs = _make_lite_primary_sensor_specs(
        habitat_sim,
        hsim,
        width=32,
        height=24,
        include_gt_semantic_diagnostic=True,
    )

    assert [spec.uuid for spec in default_specs] == ["rgb", "depth"]
    assert [spec.uuid for spec in diagnostic_specs] == [
        "rgb",
        "depth",
        "gt_semantic_diagnostic",
    ]
    semantic = diagnostic_specs[-1]
    assert semantic.sensor_type == _SensorType.SEMANTIC
    assert semantic.resolution == [24, 32]
    assert semantic.position == diagnostic_specs[0].position
    assert semantic.orientation == diagnostic_specs[0].orientation


def test_multi_agent_sensor_uuids_are_unique_and_public_names_are_restored():
    habitat_sim, hsim = _sensor_bindings()
    first = _make_lite_primary_sensor_specs(
        habitat_sim,
        hsim,
        width=32,
        height=24,
        agent_id=0,
        include_gt_semantic_diagnostic=True,
    )
    second = _make_lite_primary_sensor_specs(
        habitat_sim,
        hsim,
        width=32,
        height=24,
        agent_id=1,
        include_gt_semantic_diagnostic=True,
    )

    first_names = [spec.uuid for spec in first]
    second_names = [spec.uuid for spec in second]
    assert first_names == [
        "agent_0_rgb",
        "agent_0_depth",
        "agent_0_gt_semantic_diagnostic",
    ]
    assert second_names == [
        "agent_1_rgb",
        "agent_1_depth",
        "agent_1_gt_semantic_diagnostic",
    ]
    assert set(first_names).isdisjoint(second_names)
    assert set(
        _normalize_agent_sensor_observation(
            {name: index for index, name in enumerate(first_names)}
        )
    ) == {"rgb", "depth", "gt_semantic_diagnostic"}


def test_scene_dataset_config_survives_gpu_fallback(monkeypatch, tmp_path):
    created_backends = []

    class _Backend:
        pass

    class _AgentConfiguration:
        pass

    class _ActionSpec:
        def __init__(self, name, actuation):
            self.name = name
            self.actuation = actuation

    class _ActuationSpec:
        def __init__(self, amount):
            self.amount = amount

    class _Configuration:
        def __init__(self, backend, agents):
            self.backend = backend
            self.agents = agents

    class _Simulator:
        attempts = 0

        def __init__(self, config):
            type(self).attempts += 1
            created_backends.append(config.backend)
            if type(self).attempts == 1:
                raise RuntimeError("unable to find CUDA device")
            self.config = config

        def initialize_agent(self, index):
            return index

    habitat_sim = types.ModuleType("habitat_sim")
    agent_module = types.ModuleType("habitat_sim.agent")
    habitat_sim.SimulatorConfiguration = _Backend
    habitat_sim.Configuration = _Configuration
    habitat_sim.Simulator = _Simulator
    habitat_sim.agent = agent_module
    habitat_sim.bindings = types.SimpleNamespace()
    agent_module.AgentConfiguration = _AgentConfiguration
    agent_module.ActionSpec = _ActionSpec
    agent_module.ActuationSpec = _ActuationSpec
    monkeypatch.setitem(sys.modules, "habitat_sim", habitat_sim)
    monkeypatch.setitem(sys.modules, "habitat_sim.agent", agent_module)

    config_path = tmp_path / "annotated.scene_dataset_config.json"
    sim, agents = _build_habitat_sim(
        scene_glb_path=tmp_path / "scene.basis.glb",
        width=32,
        height=24,
        gpu_device_id=7,
        num_agents=1,
        scene_dataset_config_file=config_path,
        sensor_specs_builder=lambda *args, **kwargs: [],
    )

    assert agents == [0]
    assert sim.config.backend.gpu_device_id == -1
    assert sim.config.backend.scene_dataset_config_file == str(config_path)
    assert created_backends[0] is created_backends[1]
