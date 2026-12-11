"""Focused regression tests for v7.6 collector P0 fixes:
1. Travel overhead measurability unification (belief_astar_distance_mask + branch_measured_mask).
2. Collector fixed comm impairment (--comm-fixed-latency-ms / --comm-fixed-packet-loss-percent) wiring.
"""
from __future__ import annotations

import pytest
import torch

from graph_scorer.consequence_target_contracts import (
    build_travel_overhead_labels,
    validate_travel_overhead_labels,
)


def _provenance() -> dict:
    return {
        "estimand": "executed_cost_m_minus_decision_time_belief_astar_m",
        "input_timing": "decision_time_server_belief",
        "baseline_source": "belief_astar_distance_m",
        "execution_source": "branch_robot_trajectory_delta_m",
        "branch_target_policy": "candidate_fixed_until_reached",
        "teammate_target_policy": "locked",
        "same_frozen_snapshot": True,
        "after_state_used_as_student_input": False,
        "target_reached_required": True,
        "max_execution_steps": 5,
    }


def test_travel_overhead_allows_empty_when_astar_mask_is_false_even_with_finite_fallback():
    baseline = torch.tensor([[3.5, 4.2]], dtype=torch.float32)  # finite Euclidean fallback
    baseline_mask = torch.tensor([[False, False]], dtype=torch.bool)
    executed = torch.tensor([[3.1, 4.0]], dtype=torch.float32)
    reached = torch.tensor([[True, False]], dtype=torch.bool)
    branch_measured = torch.tensor([[True, True]], dtype=torch.bool)
    label_mask = torch.tensor([[True, True]], dtype=torch.bool)
    measured = label_mask & branch_measured & reached & baseline_mask & torch.isfinite(baseline) & torch.isfinite(executed)
    assert not bool(measured.any())

    payload = build_travel_overhead_labels(
        baseline,
        executed,
        measured,
        reached,
        provenance=_provenance(),
        allow_empty=True,
        branch_measured_mask=branch_measured,
        belief_astar_distance_mask=baseline_mask,
        label_mask=label_mask,
    )
    sample = {
        "valid_mask": label_mask,
        "belief_astar_distance_m": baseline,
        "belief_astar_distance_mask": baseline_mask,
        "future_executed_path_length": executed,
        "travel_cost_labels": payload,
    }
    sup = validate_travel_overhead_labels(sample, allow_empty=True)
    assert not bool(sup.measured_mask.any())


def test_travel_overhead_allows_empty_when_branch_measured_is_false():
    baseline = torch.tensor([[2.0, 3.0]], dtype=torch.float32)
    baseline_mask = torch.tensor([[True, True]], dtype=torch.bool)
    executed = torch.tensor([[2.2, 0.0]], dtype=torch.float32)
    reached = torch.tensor([[True, False]], dtype=torch.bool)
    branch_measured = torch.tensor([[False, False]], dtype=torch.bool)
    label_mask = torch.tensor([[True, True]], dtype=torch.bool)
    measured = label_mask & branch_measured & reached & baseline_mask
    assert not bool(measured.any())

    payload = build_travel_overhead_labels(
        baseline,
        executed,
        measured,
        reached,
        provenance=_provenance(),
        allow_empty=True,
        branch_measured_mask=branch_measured,
        belief_astar_distance_mask=baseline_mask,
        label_mask=label_mask,
    )
    sample = {
        "valid_mask": label_mask,
        "belief_astar_distance_m": baseline,
        "belief_astar_distance_mask": baseline_mask,
        "future_executed_path_length": executed,
        "travel_cost_labels": payload,
    }
    sup = validate_travel_overhead_labels(sample, allow_empty=True)
    assert not bool(sup.measured_mask.any())


def test_travel_overhead_still_rejects_genuinely_measurable_empty_mask():
    baseline = torch.tensor([[2.0, 3.0]], dtype=torch.float32)
    baseline_mask = torch.tensor([[True, True]], dtype=torch.bool)
    executed = torch.tensor([[2.5, 3.1]], dtype=torch.float32)
    reached = torch.tensor([[True, False]], dtype=torch.bool)
    branch_measured = torch.tensor([[True, True]], dtype=torch.bool)
    label_mask = torch.tensor([[True, True]], dtype=torch.bool)
    measured = torch.zeros((1, 2), dtype=torch.bool)

    with pytest.raises(ValueError, match="measurable target_reached=True cells"):
        build_travel_overhead_labels(
            baseline,
            executed,
            measured,
            reached,
            provenance=_provenance(),
            allow_empty=True,
            branch_measured_mask=branch_measured,
            belief_astar_distance_mask=baseline_mask,
            label_mask=label_mask,
        )


def test_travel_overhead_rejects_measured_cell_when_astar_mask_is_false():
    baseline = torch.tensor([[2.0]], dtype=torch.float32)
    baseline_mask = torch.tensor([[False]], dtype=torch.bool)
    executed = torch.tensor([[2.5]], dtype=torch.float32)
    reached = torch.tensor([[True]], dtype=torch.bool)
    branch_measured = torch.tensor([[True]], dtype=torch.bool)
    label_mask = torch.tensor([[True]], dtype=torch.bool)
    measured = torch.tensor([[True]], dtype=torch.bool)

    with pytest.raises(ValueError, match="belief_astar_distance_mask=true"):
        build_travel_overhead_labels(
            baseline,
            executed,
            measured,
            reached,
            provenance=_provenance(),
            allow_empty=True,
            branch_measured_mask=branch_measured,
            belief_astar_distance_mask=baseline_mask,
            label_mask=label_mask,
        )


def _parse_collector_argv(argv: list[str]):
    import importlib.util
    import sys
    from pathlib import Path
    from unittest.mock import patch

    script = Path(__file__).resolve().parents[1] / "scripts" / "collect_one_step_teacher_dataset.py"
    spec = importlib.util.spec_from_file_location("collect_one_step_teacher_dataset_mod", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    with patch.object(sys, "argv", [str(script), *argv]):
        return mod.parse_args()


def test_parse_args_default_comm_with_comm_k_step_sidecar_phase1_pattern():
    args = _parse_collector_argv([
        "--execute-repeat", "5",
        "--label-execute-repeat", "5",
        "--branch-others-policy", "locked",
        "--track-a-keep-switch",
        "--inject-locked-target-candidate",
        "--travel-overhead-sidecar",
        "--communication-k-step-sidecar",
        "--communication-k-steps", "5",
        "--simulate-comm-delivery",
        "--live-resource-belief",
        "--strict-map-delivery",
        "--realism-profile", "guohua_v3_frontier_navmesh",
        "--vision-mode", "none",
    ])
    assert args.communication_k_step_sidecar is True
    assert args.communication_k_steps == 5
    assert args.comm_fixed_latency_ms is None
    assert args.comm_fixed_packet_loss_percent is None


def test_parse_args_fixed_comm_without_comm_sidecar():
    args = _parse_collector_argv([
        "--simulate-comm-delivery",
        "--live-resource-belief",
        "--strict-map-delivery",
        "--comm-fixed-latency-ms", "500",
        "--comm-fixed-packet-loss-percent", "30",
        "--vision-mode", "none",
    ])
    assert args.communication_k_step_sidecar is False
    assert args.communication_k_steps is None
    assert args.comm_fixed_latency_ms == 500.0
    assert args.comm_fixed_packet_loss_percent == 30.0


def test_parse_args_fixed_comm_with_comm_sidecar_phase2_pattern():
    args = _parse_collector_argv([
        "--execute-repeat", "5",
        "--label-execute-repeat", "5",
        "--branch-others-policy", "locked",
        "--track-a-keep-switch",
        "--inject-locked-target-candidate",
        "--travel-overhead-sidecar",
        "--communication-k-step-sidecar",
        "--communication-k-steps", "5",
        "--simulate-comm-delivery",
        "--live-resource-belief",
        "--strict-map-delivery",
        "--comm-fixed-latency-ms", "1000",
        "--comm-fixed-packet-loss-percent", "50",
        "--realism-profile", "guohua_v3_frontier_navmesh",
        "--vision-mode", "none",
    ])
    assert args.communication_k_step_sidecar is True
    assert args.communication_k_steps == 5
    assert args.comm_fixed_latency_ms == 1000.0
    assert args.comm_fixed_packet_loss_percent == 50.0


def test_parse_args_rejects_k_steps_without_sidecar_and_invalid_fixed_comm():
    with pytest.raises(SystemExit):
        _parse_collector_argv(["--communication-k-steps", "5", "--vision-mode", "none"])
    with pytest.raises(SystemExit):
        _parse_collector_argv(["--comm-fixed-latency-ms", "-1", "--simulate-comm-delivery", "--live-resource-belief", "--strict-map-delivery", "--vision-mode", "none"])
    with pytest.raises(SystemExit):
        _parse_collector_argv(["--comm-fixed-packet-loss-percent", "101", "--simulate-comm-delivery", "--live-resource-belief", "--strict-map-delivery", "--vision-mode", "none"])
    with pytest.raises(SystemExit):
        _parse_collector_argv(["--comm-fixed-latency-ms", "500", "--realism-profile", "legacy", "--vision-mode", "none"])


def test_validate_teacher_sample_accepts_legitimately_empty_v1_travel_overhead():
    from graph_scorer.training.teacher_dataset import validate_teacher_sample

    baseline = torch.tensor([[3.5, 4.2]], dtype=torch.float32)
    baseline_mask = torch.tensor([[False, False]], dtype=torch.bool)
    executed = torch.tensor([[3.1, 4.0]], dtype=torch.float32)
    reached = torch.tensor([[False, False]], dtype=torch.bool)
    branch_measured = torch.tensor([[True, True]], dtype=torch.bool)
    label_mask = torch.tensor([[True, True]], dtype=torch.bool)
    measured = torch.zeros((1, 2), dtype=torch.bool)
    payload = build_travel_overhead_labels(
        baseline,
        executed,
        measured,
        reached,
        provenance=_provenance(),
        allow_empty=True,
        branch_measured_mask=branch_measured,
        belief_astar_distance_mask=baseline_mask,
        label_mask=label_mask,
    )
    sample = {
        "teacher_scores": torch.tensor([[1.0, 0.5]], dtype=torch.float32),
        "teacher_assignment": torch.tensor([0], dtype=torch.long),
        "valid_mask": label_mask,
        "belief_astar_distance_m": baseline,
        "belief_astar_distance_mask": baseline_mask,
        "future_executed_path_length": executed,
        "travel_cost_labels": payload,
    }
    validate_teacher_sample(sample, source="<empty_v1_travel>", active_aux_heads=("travel_cost_residual",))


def test_attach_v12_camera_to_exec_history_reuses_sample_and_handles_zero_cam():
    import types
    import collect_one_step_teacher_dataset as collector
    from graph_scorer.model.camera_evidence_v12 import AVAILABLE_KEY, CAMERA_KEY

    class _DummyModel:
        camera_evidence_v12 = object()

    # Case 1: blindspot sample already has CAMERA_KEY -> attached with fp16->fp32 & padded to num_frontiers
    cam = torch.ones((2, 3, 10), dtype=torch.float32) * 0.25
    hist: dict = {}
    collector._attach_v12_camera_to_exec_history(
        hist,
        {CAMERA_KEY: cam},
        _DummyModel(),
        env=types.SimpleNamespace(_blind_spot_install=None),
        robot_names=["robot_1", "robot_2"],
        num_frontiers=5,
    )
    assert CAMERA_KEY in hist
    assert tuple(hist[CAMERA_KEY].shape) == (2, 5, 10)
    assert bool(hist[AVAILABLE_KEY].item()) is True
    assert torch.allclose(hist[CAMERA_KEY][:, :3, :], cam)
    assert torch.allclose(hist[CAMERA_KEY][:, 3:, :], torch.zeros((2, 2, 10)))

    # Case 2: topo_zero_cam (no sample camera & no _blind_spot_install) -> returns empty (no crash)
    hist_zero: dict = {}
    collector._attach_v12_camera_to_exec_history(
        hist_zero,
        {},
        _DummyModel(),
        env=types.SimpleNamespace(_blind_spot_install=None),
        robot_names=["robot_1", "robot_2"],
        num_frontiers=4,
    )
    assert CAMERA_KEY not in hist_zero

    # Case 3: non-v12 model -> no-op
    hist_plain: dict = {}
    collector._attach_v12_camera_to_exec_history(
        hist_plain,
        {CAMERA_KEY: cam},
        types.SimpleNamespace(camera_evidence_v12=None),
        env=types.SimpleNamespace(_blind_spot_install=None),
        robot_names=["robot_1", "robot_2"],
        num_frontiers=3,
    )
    assert CAMERA_KEY not in hist_plain



