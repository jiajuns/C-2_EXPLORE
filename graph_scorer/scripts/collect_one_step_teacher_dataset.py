#!/usr/bin/env python3
"""Collect one-step teacher samples from LiteRLExploreEnv into offline .pt files."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import math
import multiprocessing as mp
import random
import re
import sys as _sys
import os as _os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import yaml

import numpy as np
import torch

# Workers return samples full of tensors through the pool queue; torch's
# default file_descriptor sharing strategy exhausts the fd limit (Errno 24)
# with multiple workers. file_system shares via /dev/shm paths instead.
# Module-level so spawn-started workers pick it up on re-import.
try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass

from graph_scorer.graph.builder import ScorerGraphBuilder
from graph_scorer.inference.decoder import decode_assignment
from graph_scorer.inference.classical_baselines import costutil_assignment
from graph_scorer.monitoring import JsonlMetricLogger
from graph_scorer.path_features import build_path_data
from graph_scorer.runtime_paths import ensure_run_dirs, update_run_metadata, write_run_metadata
from graph_scorer.formal_collection_launch import (
    FormalLaunchContractError,
    attach_formal_launch_provenance,
    validate_formal_launch,
)
from graph_scorer.e1_recovery import attach_recovery_sample_provenance
from graph_scorer.evaluation.realism_profiles import (
    REALISM_PROFILES,
    realism_environment_kwargs,
)
from graph_scorer.teacher.mpc_teacher import FrontierCandidate, MPCOracleTeacher, MPCPlannerConfig
from graph_scorer.teacher.env_branch import EnvBranchConfig, build_branch_env
from graph_scorer.teacher.one_step_labeler import OneStepLabeler
from graph_scorer.teacher.path_auc import (
    execute_path_auc_rollout,
    path_auc_objective_provenance,
)
from graph_scorer.teacher.rollout_noise import (
    ROLLOUT_NOISE_ALPHA,
    ROLLOUT_NOISE_MIN_REPEATS,
    build_rollout_noise_probe,
    derive_rollout_noise_seed_panel,
)
from graph_scorer.teacher.team_choice_sampler import (
    EVALUATION_PANEL_PURPOSE,
    SELECTION_PANEL_PURPOSE,
    TeamChoiceTeacherConfig,
    TeamChoiceTeacherSampler,
)
from graph_scorer.teacher.visible_semantic_oracle import (
    BUNDLE_KEY as VISIBLE_SEMANTIC_ORACLE_KEY,
    build_visible_semantic_role_oracle,
)
from graph_scorer.teacher.utility_teacher import (
    attach_teacher_targets,
    build_teacher_assignment,
    commit_teacher_targets,
    reteacher_sample,
)
from graph_scorer.assignment import solve_assignment
from graph_scorer.training.history import build_lite_history_batch
from graph_scorer.training.teacher_dataset import validate_teacher_sample
from graph_scorer.training.four_head_repair_contract import (
    FOUR_HEAD_REPAIR_KEY,
    MODE_FULL as FOUR_HEAD_REPAIR_FULL_MODE,
    MODE_VISUAL_ONLY as FOUR_HEAD_REPAIR_VISUAL_ONLY_MODE,
    build_four_head_repair_contract,
)
from graph_scorer.consequence_inputs import (
    belief_astar_distance_matrix,
    decision_comm_rule_matrices,
)
from graph_scorer.consequence_features import (
    GAIN_DISCOVERY_LABEL_SOURCE,
    GAIN_PATH_PATCH_ELIGIBLE_CHANNEL,
    GAIN_PATH_PATCH_CHANNELS,
)
from graph_scorer.consequence_target_contracts import (
    COMM_RISK_K_STEP_SCHEMA,
    TRAVEL_COST_OVERHEAD_SCHEMA,
    build_communication_k_step_labels,
    build_travel_overhead_labels,
    validate_communication_k_step_labels,
    validate_travel_overhead_labels,
)
from graph_scorer.consequence_contracts import (
    CAUSAL_MARGINAL_COVERAGE_GAIN_MASK,
    CAUSAL_MARGINAL_COVERAGE_REQUIRED_PROVENANCE,
    CAUSAL_MARGINAL_COVERAGE_GAIN_TARGET,
)
from graph_scorer.physical_switch import (
    PHYSICAL_SWITCH_COMPONENTS,
    build_track_a_keep_switch_schema,
    build_track_a_snapshot_id,
    has_track_a_keep_switch_schema,
    track_a_keep_switch_protocol,
)
from graph_scorer.switch_public_identity import build_public_keep_identity
from graph_scorer.visual_world_belief import (
    FrozenSegFormerEncoder,
    TeamWorldBeliefFuser,
    build_habitat_gt_g4_mapping,
    build_spatial_completion_targets_from_maps,
    habitat_gt_instance_ids_to_probability,
)

try:
    from simulation_habitat import __version__ as SIMULATION_HABITAT_VERSION
    from simulation_habitat import HabitatVisionClient
    from simulation_habitat import make_lite_rl_explore_env
    from simulation_habitat.g0_protocol import (
        validate_camera_lidar_gap_record,
        validate_execution_horizon_provenance,
    )
    from simulation_habitat.lite_visual_env import MultiLiteVisualEnv
    from simulation_habitat.rl_explore_adapter import LiteRLExploreEnv
    from st_entrygraph_lite.fast_astar import (
        belief_free_planning_grid,
        fast_astar_on_grid,
    )
except Exception as exc:  # pragma: no cover
    raise ImportError("simulation_habitat is required for dataset collection") from exc

# LiteLiveWindow is imported lazily inside main() because it pulls in
# matplotlib which segfaults spawned multiprocessing workers (numpy 1.x vs 2.x
# _ARRAY_API incompatibility in system matplotlib).


SAMPLE_STEP_RE = re.compile(r"sample_(\d+)_step_(\d+)\.pt$")
_SEGFORMER_ENCODER_CACHE: dict[tuple[str, str, str], FrozenSegFormerEncoder] = {}
VISUAL_SEMANTIC_SOURCES = ("segformer", "habitat_gt_g4_oracle")
CORRECTED_O3B_EXECUTE_POLICIES = {
    "o1-single-pair-hungarian": "single_pair_o1",
    "corrected-mplus-private": "mplus",
    "corrected-advantage-private": "advantage",
    "corrected-direct-best-private": "direct_best",
}


def _destroy_cv_windows_if_gui_available() -> bool:
    """Release OpenCV GUI windows without importing Qt on headless workers.

    Some OpenCV wheels abort the process inside Qt platform initialization
    when ``destroyAllWindows`` is called without an X11 or Wayland display.
    That native abort happens below Python's exception boundary, so the
    previous try/except could not protect spawned collection workers.  A
    headless collector never creates GUI windows and therefore has nothing to
    release; skip importing cv2 altogether in that case.
    """

    if not (_os.environ.get("DISPLAY") or _os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        import cv2

        cv2.destroyAllWindows()
    except Exception:
        return False
    return True


def _load_visual_encoder(
    checkpoint: str,
    ontology_json: str,
    *,
    device: str,
) -> FrozenSegFormerEncoder:
    key = (
        str(Path(checkpoint).expanduser().resolve()),
        str(Path(ontology_json).expanduser().resolve()),
        str(device),
    )
    cached = _SEGFORMER_ENCODER_CACHE.get(key)
    if cached is not None:
        return cached
    payload = json.loads(Path(ontology_json).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("visual ontology JSON must contain an object")
    common_mapping_sha256 = payload.get("mapping_sha256")
    segformer_mapping_sha256 = payload.get("segformer_mapping_sha256")
    if not isinstance(common_mapping_sha256, str) or len(common_mapping_sha256) != 64:
        raise ValueError("visual ontology JSON requires common mapping_sha256")
    if not isinstance(segformer_mapping_sha256, str) or len(segformer_mapping_sha256) != 64:
        raise ValueError("visual ontology JSON requires segformer_mapping_sha256")
    encoder = FrozenSegFormerEncoder(
        checkpoint,
        ontology_names=payload.get("ontology_names", ()),
        class_to_ontology=payload.get("class_to_ontology", ()),
        common_mapping_sha256=common_mapping_sha256,
        segformer_mapping_sha256=segformer_mapping_sha256,
        device=device,
    )
    _SEGFORMER_ENCODER_CACHE[key] = encoder
    return encoder


def _load_g4_oracle_contract(
    *,
    env: Any,
    ontology_json: str,
    encoder: FrozenSegFormerEncoder,
) -> dict[str, Any]:
    visual_env = getattr(env, "visual_env", None)
    bundle = getattr(visual_env, "_semantic_asset_bundle", None)
    diagnostic = getattr(visual_env, "_latest_gt_semantic_diagnostic", None)
    if bundle is not None:
        for name in ("scene_dataset_config", "semantic_glb", "semantic_txt"):
            path = Path(getattr(bundle, name)).expanduser().resolve()
            if not path.is_file() or path.stat().st_size <= 0:
                raise ValueError(f"G4 oracle semantic asset is missing/empty: {path}")
        instance_to_category = bundle.instance_to_category
        habitat_asset_mapping_sha256 = str(bundle.mapping_sha256)
        scene_dataset_config = str(Path(bundle.scene_dataset_config).resolve())
        semantic_glb = str(Path(bundle.semantic_glb).resolve())
        semantic_descriptor = str(Path(bundle.semantic_txt).resolve())
        asset_source = "embedded_validated_bundle"
    elif isinstance(diagnostic, Mapping):
        if (
            diagnostic.get("availability") is not True
            or str(diagnostic.get("provenance", ""))
            != "habitat_gt_diagnostic"
            or not isinstance(diagnostic.get("instance_to_category"), Mapping)
            or not str(diagnostic.get("scene_dataset_config", ""))
            or not str(diagnostic.get("semantic_descriptor", ""))
            or not str(diagnostic.get("semantic_glb", ""))
        ):
            raise ValueError("G4 IPC diagnostic semantic contract is incomplete")
        instance_to_category = {
            int(instance_id): str(category)
            for instance_id, category in diagnostic[
                "instance_to_category"
            ].items()
        }
        habitat_asset_mapping_sha256 = str(diagnostic.get("mapping_sha256", ""))
        scene_dataset_config = str(diagnostic["scene_dataset_config"])
        semantic_glb = str(diagnostic["semantic_glb"])
        semantic_descriptor = str(diagnostic["semantic_descriptor"])
        asset_source = "ipc_sidecar_validated_bundle"
    else:
        raise ValueError(
            "G4 oracle requires embedded assets or a validated IPC diagnostic contract"
        )
    payload = json.loads(Path(ontology_json).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("G4 ontology JSON must contain an object")
    category_mapping = payload.get("habitat_category_to_ontology")
    if not isinstance(category_mapping, Mapping) or not category_mapping:
        raise ValueError(
            "G4 ontology JSON requires habitat_category_to_ontology mapping"
        )
    contract = build_habitat_gt_g4_mapping(
        ontology_names=payload.get("ontology_names", ()),
        instance_to_category=instance_to_category,
        category_to_ontology=category_mapping,
        habitat_asset_mapping_sha256=habitat_asset_mapping_sha256,
        common_mapping_sha256=str(payload.get("mapping_sha256", "")),
    )
    ontology_names = [str(value) for value in payload.get("ontology_names", ())]
    if "other_object" not in ontology_names:
        raise ValueError("G4 ontology requires explicit other_object fallback")
    contract["unmapped_visible_instance_policy"] = (
        "explicit_other_object_never_background"
    )
    contract["unmapped_visible_instance_ontology_index"] = int(
        ontology_names.index("other_object")
    )
    if contract["ontology_sha256"] != encoder.ontology_sha256:
        raise ValueError("G4 and SegFormer ontology names/hashes differ")
    if contract["mapping_sha256"] != encoder.mapping_sha256:
        raise ValueError("G4 and SegFormer common ontology mapping hashes differ")
    contract.update(
        {
            "scene_dataset_config": scene_dataset_config,
            "semantic_glb": semantic_glb,
            "semantic_descriptor": semantic_descriptor,
            "semantic_asset_source": asset_source,
            "oracle_only": True,
            "deployment_allowed": False,
        }
    )
    return contract


def _load_privileged_semantic_grid(
    *,
    env: Any,
    ontology_json: str,
) -> dict[str, Any]:
    """Build one static HM3DSem grid used only by teacher labels."""

    ontology_path = Path(ontology_json).expanduser().resolve()
    payload = json.loads(ontology_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("privileged semantic ontology JSON must contain an object")
    category_mapping = payload.get("habitat_category_to_ontology")
    ontology_names = payload.get("ontology_names")
    artifact_sha256 = str(payload.get("artifact_sha256", ""))
    if not isinstance(category_mapping, Mapping) or not category_mapping:
        raise ValueError(
            "privileged semantic labels require habitat_category_to_ontology"
        )
    if not isinstance(ontology_names, Sequence) or isinstance(
        ontology_names, (str, bytes)
    ):
        raise ValueError("privileged semantic labels require ontology_names")
    if len(artifact_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in artifact_sha256
    ):
        raise ValueError(
            "privileged semantic labels require ontology artifact_sha256"
        )
    visual_env = getattr(env, "visual_env", None)
    builder = getattr(visual_env, "build_privileged_semantic_grid", None)
    if not callable(builder):
        raise RuntimeError(
            "visual environment does not expose label-only semantic grid construction"
        )
    grid = builder(
        habitat_category_to_ontology={
            str(category): int(index)
            for category, index in category_mapping.items()
        },
        ontology_names=[str(name) for name in ontology_names],
        ontology_artifact_sha256=artifact_sha256,
    )
    if not isinstance(grid, Mapping):
        raise RuntimeError("privileged semantic grid builder returned no contract")
    result = dict(grid)
    provenance = result.get("provenance")
    if not isinstance(provenance, Mapping):
        raise RuntimeError("privileged semantic grid provenance is missing")
    if (
        provenance.get("semantic_input_used_for_label") is not False
        or provenance.get("privileged_gt_label") is not True
        or provenance.get("student_input_allowed") is not False
    ):
        raise RuntimeError("privileged semantic label isolation contract drifted")
    return result


def _attach_privileged_visible_semantic_oracle(
    sample: Dict[str, Any],
    *,
    privileged_semantic_grid: Optional[Mapping[str, Any]],
    patch_size: int,
    patch_resolution_m: float,
) -> Dict[str, Any]:
    """Attach an oracle-only visible GT role sidecar, never a student input."""

    if privileged_semantic_grid is None:
        raise ValueError("visible semantic oracle requires the privileged GT grid")
    if VISIBLE_SEMANTIC_ORACLE_KEY in sample:
        raise ValueError("visible semantic oracle sidecar was already attached")
    bundle = build_visible_semantic_role_oracle(
        sample,
        privileged_semantic_grid,
        patch_size=int(patch_size),
        patch_resolution_m=float(patch_resolution_m),
    )
    sample[VISIBLE_SEMANTIC_ORACLE_KEY] = bundle
    sample.setdefault("meta", {})[VISIBLE_SEMANTIC_ORACLE_KEY] = {
        "schema": str(bundle["schema"]),
        "bundle_sha256": str(bundle["bundle_sha256"]),
        "visibility_source": str(bundle["provenance"]["visibility_source"]),
        "oracle_only": True,
        "deployment_allowed": False,
        "student_input_allowed": False,
        "stored_in_history": False,
    }
    return sample


CAMERA_SEEN_COVERAGE_KEY = "camera_seen_coverage"


def _attach_camera_seen_coverage_schema(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Attach the deployment-legal camera-coverage saturation sidecar.

    Unlike the privileged oracles above, this consumes the UNMODIFIED causal
    ``visual_world_belief`` (server-arrived frames only, fused pre-decision),
    so the resulting [N, M, 4] tensor is a legal student input.  Fails closed
    if the visual belief was not attached first.
    """

    from graph_scorer.consequence_features import (
        CAMERA_SEEN_COVERAGE_COLUMNS,
        CAMERA_SEEN_COVERAGE_SCHEMA,
        camera_seen_coverage_features,
    )

    if CAMERA_SEEN_COVERAGE_KEY in sample:
        raise ValueError("camera_seen_coverage sidecar was already attached")
    features = camera_seen_coverage_features(sample)
    sample[CAMERA_SEEN_COVERAGE_KEY] = features.cpu()
    sample.setdefault("meta", {})[CAMERA_SEEN_COVERAGE_KEY] = {
        "schema": CAMERA_SEEN_COVERAGE_SCHEMA,
        "columns": list(CAMERA_SEEN_COVERAGE_COLUMNS),
        "evidence_source": "visual_world_belief.A_sem_causal_server_frames",
        "oracle_only": False,
        "deployment_allowed": True,
        "student_input_allowed": True,
        "hard_map_modified": False,
    }
    return sample


def _causal_visual_frames(
    snapshot: Mapping[str, Any],
    robot_names: Sequence[str],
    encoder: FrozenSegFormerEncoder,
    *,
    semantic_source: str = "segformer",
    g4_oracle_contract: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    source = str(semantic_source)
    if source not in VISUAL_SEMANTIC_SOURCES:
        raise ValueError(f"unsupported visual semantic source {source!r}")
    if source == "habitat_gt_g4_oracle" and not isinstance(
        g4_oracle_contract, Mapping
    ):
        raise ValueError("G4 semantic source requires a validated oracle contract")
    frames: list[dict[str, Any]] = []
    agents = snapshot.get("agents", {})
    if not isinstance(agents, Mapping):
        raise ValueError("visual snapshot agents must be a mapping")
    for robot_name in robot_names:
        agent = agents.get(robot_name, {})
        if not isinstance(agent, Mapping):
            raise ValueError(f"visual snapshot lacks robot {robot_name!r}")
        intermediate = agent.get("intermediate_visual_frames", []) or []
        if not isinstance(intermediate, (list, tuple)):
            raise ValueError(
                f"intermediate visual frames for {robot_name!r} must be a sequence"
            )
        candidates = list(intermediate)
        candidates.append(agent)
        for frame_index, candidate in enumerate(candidates):
            if not isinstance(candidate, Mapping):
                raise ValueError(
                    f"causal visual frame {robot_name}:{frame_index} must be a mapping"
                )
            rgb = candidate.get("rgb")
            depth = candidate.get("depth")
            provenance_value = candidate.get("visual_provenance")
            if rgb is None or depth is None or not isinstance(provenance_value, Mapping):
                raise ValueError(
                    f"causal visual frame {robot_name}:{frame_index} requires "
                    "RGB, depth, and visual_provenance"
                )
            provenance = dict(provenance_value)
            base_frame_id = str(provenance.get("frame_id", frame_index))
            capture_time_s = float(provenance["capture_time_s"])
            arrival_time_s = float(provenance["server_arrival_time_s"])
            provenance.update(
                {
                    # Intermediate frame indices restart on every environment
                    # step.  Include the causal timestamps so the frozen
                    # encoder cache can never reuse a different physical frame
                    # that happens to have the same step-local index.
                    "frame_id": (
                        f"{robot_name}:{capture_time_s:.9f}:"
                        f"{arrival_time_s:.9f}:{base_frame_id}"
                    ),
                    "robot_id": str(robot_name),
                    "semantic_source": source,
                    "encoder_checkpoint_sha256": encoder.checkpoint_sha256,
                    "ontology_sha256": encoder.ontology_sha256,
                    "mapping_sha256": (
                        encoder.mapping_sha256
                        if source == "segformer"
                        else str(g4_oracle_contract["mapping_sha256"])
                    ),
                }
            )
            # Intermediate frames carry the server pose from their capture /
            # delivery record.  Replacing it with the current decision pose
            # makes the same physical frame acquire different provenance when
            # it is replayed from a later snapshot.  Keep the frame-local
            # value and use the current agent pose only for legacy records
            # that did not provide one.
            provenance.setdefault(
                "server_pose",
                tuple(float(v) for v in agent.get("pose", (0.0, 0.0, 0.0))),
            )
            frame = {
                "rgb": np.asarray(rgb).copy(),
                "depth": np.asarray(depth).copy(),
                "provenance": provenance,
            }
            if source == "habitat_gt_g4_oracle":
                semantic_ids = candidate.get("gt_semantic_diagnostic")
                if semantic_ids is None:
                    raise ValueError(
                        "G4 oracle frame lacks explicit Habitat GT semantic observation"
                    )
                # Habitat-Sim exposes semantic observations as uint32.  Torch
                # 2.1 cannot construct a tensor directly from a NumPy uint32
                # array, so widen the non-negative instance IDs before the
                # frozen ontology conversion.  int64 is lossless for the
                # complete uint32 sensor range.
                semantic_id_array = np.asarray(
                    semantic_ids, dtype=np.int64
                )
                visible_semantic_ids = sorted(
                    int(value)
                    for value in np.unique(semantic_id_array).tolist()
                    if int(value) != 0
                )
                mapped_instance_ids = {
                    int(value)
                    for value in g4_oracle_contract[
                        "instance_to_ontology"
                    ]
                }
                unmapped_visible_ids = [
                    value
                    for value in visible_semantic_ids
                    if value not in mapped_instance_ids
                ]
                fallback_index = g4_oracle_contract.get(
                    "unmapped_visible_instance_ontology_index"
                )
                frame["semantic_probability"] = (
                    habitat_gt_instance_ids_to_probability(
                        torch.as_tensor(semantic_id_array),
                        instance_to_ontology=g4_oracle_contract[
                            "instance_to_ontology"
                        ],
                        semantic_channels=int(encoder.semantic_channels),
                        unmapped_instance_ontology_index=(
                            None
                            if fallback_index is None
                            else int(fallback_index)
                        ),
                    )
                )
                provenance.update(
                    {
                        "g4_oracle_only": True,
                        "deployment_allowed": False,
                        "annotated_config_valid": True,
                        "semantic_descriptor_present": True,
                        "semantic_nonzero_id_count": len(visible_semantic_ids),
                        "visible_semantic_instance_ids": visible_semantic_ids,
                        "visible_unmapped_semantic_instance_ids": (
                            unmapped_visible_ids
                        ),
                        "unmapped_semantic_instance_policy": str(
                            g4_oracle_contract.get(
                                "unmapped_visible_instance_policy", "fail_closed"
                            )
                        ),
                        "unmapped_semantic_instance_ontology_index": (
                            None
                            if fallback_index is None
                            else int(fallback_index)
                        ),
                        "ontology_mapping_hash_match": True,
                        "habitat_scene_dataset_config": str(
                            g4_oracle_contract["scene_dataset_config"]
                        ),
                        "habitat_semantic_descriptor": str(
                            g4_oracle_contract["semantic_descriptor"]
                        ),
                        "habitat_asset_mapping_sha256": str(
                            g4_oracle_contract[
                                "habitat_asset_mapping_sha256"
                            ]
                        ),
                        "habitat_instance_mapping_sha256": str(
                            g4_oracle_contract[
                                "habitat_instance_mapping_sha256"
                            ]
                        ),
                    }
                )
            frames.append(frame)
    return frames


def _extend_causal_visual_history(
    history_by_id: Dict[str, dict[str, Any]],
    *,
    snapshot: Mapping[str, Any],
    robot_names: Sequence[str],
    encoder: FrozenSegFormerEncoder,
    semantic_source: str = "segformer",
    g4_oracle_contract: Optional[Mapping[str, Any]] = None,
) -> None:
    """Accumulate all server-arrived natural frames through the snapshot."""

    if _os.environ.get("MAP_ONLY_BELIEF") == "1":
        return  # camera_off Lite collection: no frame is rendered or delivered
    for frame in _causal_visual_frames(
        snapshot,
        robot_names,
        encoder,
        semantic_source=semantic_source,
        g4_oracle_contract=g4_oracle_contract,
    ):
        frame_id = str(frame["provenance"]["frame_id"])
        history_by_id[frame_id] = frame


def _attach_camera_lidar_gap_schema(
    sample: Dict[str, Any],
    *,
    snapshot: Mapping[str, Any],
    require_record: bool,
) -> Dict[str, Any]:
    """Persist the runtime G0 evidence without changing the hard map.

    The adapter owns mask construction because it has the delivered RGB-D and
    the server-side explored map at the same decision boundary.  The collector
    only validates and serializes that scene-by-step record.
    """

    raw_record = snapshot.get("camera_lidar_gap")
    if raw_record is None:
        if require_record:
            raise ValueError(
                "embedded visual collection requires a camera_lidar_gap "
                "record at every decision step"
            )
        return sample
    if not isinstance(raw_record, Mapping):
        raise ValueError("camera_lidar_gap must be a mapping")
    record = validate_camera_lidar_gap_record(raw_record)
    snapshot_step = int(snapshot.get("step_count", -1))
    if snapshot_step < 0 or int(record["decision_step"]) != snapshot_step:
        raise ValueError(
            "camera_lidar_gap decision_step does not match the frozen snapshot"
        )
    sample["camera_lidar_gap"] = dict(record)
    sample.setdefault("meta", {})["camera_lidar_gap"] = {
        "schema": str(record["schema"]),
        "scene": str(record["scene"]),
        "decision_step": int(record["decision_step"]),
        "evidence_only": True,
        "hard_map_modified": False,
    }
    return sample


def _corrected_o3b_arm_execution_targets(
    sample: Mapping[str, Any],
    *,
    execute_policy: str,
    robot_names: Sequence[str],
    frontier_xys: Sequence[Sequence[float]],
) -> tuple[Dict[str, Optional[Tuple[float, float]]], Dict[str, Dict[str, Any]], torch.Tensor]:
    """Decode one corrected O3b arm into the actual mainline target map."""

    policy = str(execute_policy)
    matrix_kind = CORRECTED_O3B_EXECUTE_POLICIES.get(policy)
    if matrix_kind is None:
        raise ValueError(f"unsupported corrected O3b execution policy: {policy}")
    if sample.get("teacher_label_exact_or_sampled") != "exact":
        raise ValueError("corrected O3b execution requires an exact joint table")
    actions = torch.as_tensor(sample["joint_action_columns"], dtype=torch.long)
    if actions.dim() != 2 or int(actions.shape[1]) != len(robot_names):
        raise ValueError("joint_action_columns does not match the robot panel")
    if matrix_kind == "direct_best":
        action_index = int(sample["canonical_best_action_index"])
    else:
        indices = sample.get("matrix_canonical_action_indices")
        if not isinstance(indices, Mapping) or indices.get(matrix_kind) is None:
            raise ValueError(f"{matrix_kind} has no canonical decodable action")
        action_index = int(indices[matrix_kind])
    if action_index < 0 or action_index >= int(actions.shape[0]):
        raise ValueError("corrected O3b action index is out of range")
    action = actions[action_index].clone()
    active_columns = len(frontier_xys)
    semantics = [
        str(value).upper() for value in sample["private_column_semantic"]
    ]
    if len(semantics) != len(robot_names):
        raise ValueError("private_column_semantic does not match robot count")
    locked_xy = torch.as_tensor(sample["locked_target_xy"], dtype=torch.float64)
    if tuple(locked_xy.shape) != (len(robot_names), 2):
        raise ValueError("locked_target_xy must be [N,2]")

    targets: Dict[str, Optional[Tuple[float, float]]] = {}
    metadata: Dict[str, Dict[str, Any]] = {}
    for robot_index, robot_name in enumerate(robot_names):
        column = int(action[robot_index].item())
        target: Optional[Tuple[float, float]]
        frontier_index = -1
        if column < active_columns:
            xy = frontier_xys[column]
            target = (float(xy[0]), float(xy[1]))
            frontier_index = column
            action_semantic = "ACTIVE"
        else:
            expected_private = active_columns + robot_index
            if column != expected_private:
                raise ValueError("O3b decoder returned a non-owner private column")
            action_semantic = semantics[robot_index]
            if action_semantic == "KEEP":
                if not bool(torch.isfinite(locked_xy[robot_index]).all()):
                    raise ValueError("KEEP action has no finite locked target")
                target = (
                    float(locked_xy[robot_index, 0].item()),
                    float(locked_xy[robot_index, 1].item()),
                )
            elif action_semantic == "NOOP":
                target = None
            else:
                raise ValueError(f"invalid private action semantic: {action_semantic}")
        targets[str(robot_name)] = target
        metadata[str(robot_name)] = {
            "chosen_frontier_index": int(frontier_index),
            "chosen_target_xy": (
                None if target is None else [float(target[0]), float(target[1])]
            ),
            "chosen_action_column": int(column),
            "chosen_action_semantic": action_semantic,
            "candidate_count": int(active_columns),
        }
    return targets, metadata, action


def _ground_truth_path_panel(
    env: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    starts = torch.full((len(robot_names), 2), -1, dtype=torch.long)
    targets = torch.full((num_frontiers, 2), -1, dtype=torch.long)
    lengths = torch.full(
        (len(robot_names), num_frontiers), float("inf"), dtype=torch.float64
    )
    measured = torch.zeros_like(lengths, dtype=torch.bool)
    visual_env = getattr(env, "visual_env", None)
    gt_map = getattr(visual_env, "ground_truth_grid", None)
    resolution = float(getattr(visual_env, "map_resolution", 0.0) or 0.0)
    if visual_env is None or gt_map is None or resolution <= 0.0:
        return starts, targets, lengths, measured
    positions = getattr(env, "_server_robot_positions", {}) or {}
    frontiers = list(getattr(env, "selected_frontiers", []) or [])[:num_frontiers]
    for robot_index, robot_name in enumerate(robot_names):
        position = positions.get(robot_name)
        if position is None:
            continue
        starts[robot_index] = torch.tensor(
            visual_env.world_to_grid(float(position[0]), float(position[1])),
            dtype=torch.long,
        )
    for frontier_index, frontier in enumerate(frontiers):
        xy = _frontier_centroid_xy(frontier)
        targets[frontier_index] = torch.tensor(
            visual_env.world_to_grid(float(xy[0]), float(xy[1])), dtype=torch.long
        )
    for robot_index in range(len(robot_names)):
        for frontier_index in range(num_frontiers):
            if bool((starts[robot_index] < 0).any()) or bool((targets[frontier_index] < 0).any()):
                continue
            measured[robot_index, frontier_index] = True
            try:
                plan = fast_astar_on_grid(
                    np.asarray(gt_map),
                    tuple(int(v) for v in starts[robot_index]),
                    tuple(int(v) for v in targets[frontier_index]),
                    resolution,
                )
            except Exception:
                plan = None
            if plan is not None:
                lengths[robot_index, frontier_index] = float(plan.length_m)
    return starts, targets, lengths, measured


def _attach_visual_world_belief_schema(
    sample: Dict[str, Any],
    *,
    snapshot: Mapping[str, Any],
    env: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
    fuser: TeamWorldBeliefFuser,
    encoder: FrozenSegFormerEncoder,
    sample_seed: int,
    step_idx: int,
    scene: Optional[str],
    belief_astar_distance_m: torch.Tensor,
    belief_astar_distance_mask: torch.Tensor,
    patch_size: int,
    patch_resolution_m: float,
    execution_horizon_m: float,
    causal_frames: Optional[Sequence[Mapping[str, Any]]] = None,
    semantic_source: str = "segformer",
    semantic_mapping_sha256: Optional[str] = None,
    g4_oracle_contract: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    hard_map = snapshot.get("global_map")
    ground_truth_map = snapshot.get("ground_truth_map")
    anchors = sample.get("gain_path_patch_anchor_grid")
    if hard_map is None or ground_truth_map is None or anchors is None:
        raise ValueError("visual schema requires hard/GT maps and path anchors")
    frames = (
        _causal_visual_frames(
            snapshot,
            robot_names,
            encoder,
            semantic_source=semantic_source,
            g4_oracle_contract=g4_oracle_contract,
        )
        if causal_frames is None
        else [dict(frame) for frame in causal_frames]
    )
    if not frames and _os.environ.get("MAP_ONLY_BELIEF") != "1":
        raise ValueError("visual schema enabled but no causal RGB-D frames were delivered")
    snapshot_id = f"{scene or '<none>'}:{sample_seed}:{step_idx}"
    world_belief = fuser.fuse_snapshot(
        snapshot_id=snapshot_id,
        snapshot_time_s=float(snapshot.get("time_seconds", 0.0)),
        hard_map=torch.as_tensor(hard_map),
        frames=frames,
        map_resolution_m=float(snapshot["map_resolution"]),
        map_origin_xy=snapshot["map_origin_xy"],
        ontology_sha256=encoder.ontology_sha256,
        mapping_sha256=(
            encoder.mapping_sha256
            if semantic_mapping_sha256 is None
            else str(semantic_mapping_sha256)
        ),
    )
    starts, targets, truth_lengths, truth_measured = _ground_truth_path_panel(
        env, robot_names, num_frontiers
    )
    pair_measured = (
        torch.as_tensor(belief_astar_distance_mask, dtype=torch.bool)
        & truth_measured
    )
    opened = sample.get("gain_discovery_patch_counts")
    spatial_targets = build_spatial_completion_targets_from_maps(
        hard_map=torch.as_tensor(hard_map),
        hidden_ground_truth_map=torch.as_tensor(ground_truth_map),
        anchors_grid=torch.as_tensor(anchors),
        start_grids=starts,
        target_grids=targets,
        belief_path_length_m=torch.as_tensor(belief_astar_distance_m),
        ground_truth_path_length_m=truth_lengths,
        reachability_measured_mask=pair_measured,
        native_resolution_m=float(snapshot["map_resolution"]),
        patch_size=int(patch_size),
        patch_resolution_m=float(patch_resolution_m),
        discovery_opened_count=(
            None if opened is None else torch.as_tensor(opened)
        ),
        horizon_m=float(execution_horizon_m),
    )
    sample["visual_world_belief"] = world_belief
    # Compatibility name used by the visual/semantic work order.  Both keys
    # reference the same snapshot object; torch serialization memoizes it.
    sample["semantic_belief"] = world_belief
    sample["visual_frame_refs"] = list(world_belief["frame_ids"])
    sample["spatial_patch_anchor_grid"] = torch.as_tensor(anchors).clone()
    sample["spatial_completion_targets"] = spatial_targets
    sample.setdefault("meta", {})["visual_world_belief"] = {
        "schema": world_belief["schema"],
        "snapshot_id": snapshot_id,
        "stored_once_per_snapshot": True,
        "pair_patches_lazy": True,
        "student_hidden_truth": False,
        "encoder_call_count": int(fuser.encoder_call_count),
        "semantic_source": str(semantic_source),
        "g4_oracle_only": str(semantic_source) == "habitat_gt_g4_oracle",
        "deployment_allowed": str(semantic_source) != "habitat_gt_g4_oracle",
    }
    sample["meta"]["semantic_belief"] = {
        "alias_of": "visual_world_belief",
        "schema": world_belief["schema"],
        "snapshot_id": snapshot_id,
    }
    return sample


def _inject_visual_world_belief_into_history(
    history_data: Dict[str, Any], sample: Mapping[str, Any]
) -> Dict[str, Any]:
    """Expose the just-fused causal belief to an on-policy visual student.

    Collection stores the team belief once on the sample.  A model used to
    advance the same episode must consume that exact decision-time object;
    rebuilding it or omitting it would make ``--execute-policy model`` either
    non-causal or silently fall back to the random policy for ``g_map>0``.
    """

    world_belief = sample.get("visual_world_belief")
    anchors = sample.get("spatial_patch_anchor_grid")
    if world_belief is None or anchors is None:
        raise ValueError(
            "visual model execution requires visual_world_belief and "
            "spatial_patch_anchor_grid"
        )
    history_data["visual_world_belief"] = world_belief
    history_data["semantic_belief"] = world_belief
    history_data["spatial_patch_anchor_grid"] = torch.as_tensor(anchors)
    return history_data


def _gain_discovery_label_grid(env: Any) -> np.ndarray | None:
    """Copy the real merged map used by the scalar local-Gain label.

    The model input intentionally uses delayed ``server_global_map``.  Branch
    discovery truth must instead match ``pocket_known_count``, which reads
    ``global_map`` even under strict map delivery.  Mixing the two silently
    invalidates pixel labels whenever communication delays the server belief.
    """

    grid = getattr(env, "global_map", None)
    if grid is None:
        return None
    value = np.asarray(grid)
    if value.ndim != 2:
        return None
    return value.copy()


def _freeze_decision_pocket_cells(
    env: Any,
    target_xy: Sequence[float],
    decision_hard_map: np.ndarray,
) -> np.ndarray:
    """Freeze one candidate pocket on the main decision-time server belief.

    Habitat/IPC collection evaluates labels in replayed Lite branches.  Those
    branches may have a different server map and must not redefine which cells
    were eligible at the original decision boundary.
    """

    hard = np.asarray(decision_hard_map)
    if hard.ndim != 2:
        raise ValueError("decision_hard_map must be a 2-D occupancy grid")
    cells = np.asarray(env.frontier_pocket_cells(target_xy), dtype=np.int64).reshape(
        -1, 2
    )
    if cells.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    cells = np.unique(cells, axis=0)
    in_bounds = (
        (cells[:, 0] >= 0)
        & (cells[:, 0] < hard.shape[1])
        & (cells[:, 1] >= 0)
        & (cells[:, 1] < hard.shape[0])
    )
    if not bool(in_bounds.all()):
        raise ValueError("decision-time frontier pocket contains out-of-map cells")
    hidden = hard[cells[:, 1], cells[:, 0]] < 0
    return cells[hidden].copy()


CAUSAL_MARGINAL_COVERAGE_SEED_SCHEMA = "causal_coverage_pair_rng.v1"


def _supports_causal_marginal_snapshot_branching(env: Any) -> bool:
    """Require an exact frozen state plus an isolated restore mechanism."""

    return callable(getattr(env, "snapshot_state", None)) and (
        callable(getattr(env, "restore_state", None))
        or callable(getattr(env, "fork", None))
    )


def _causal_marginal_coverage_sample_fields(
    *,
    enabled: bool,
    gain: Any = None,
    measured_mask: Any = None,
    provenance: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Return the opt-in sample payload without changing legacy key sets."""

    if not bool(enabled):
        return {}
    if gain is None or measured_mask is None:
        raise ValueError(
            "enabled causal marginal Coverage payload requires target and mask"
        )
    if not isinstance(provenance, Mapping):
        raise ValueError(
            "enabled causal marginal Coverage payload requires provenance"
        )
    for key, expected in (
        CAUSAL_MARGINAL_COVERAGE_REQUIRED_PROVENANCE.items()
    ):
        if provenance.get(key) != expected:
            raise ValueError(
                "causal marginal Coverage payload provenance "
                f"{key}={provenance.get(key)!r}; expected {expected!r}"
            )
    gain_tensor = torch.as_tensor(gain).detach().cpu()
    mask_tensor = torch.as_tensor(
        measured_mask, dtype=torch.bool
    ).detach().cpu()
    if gain_tensor.dim() != 2 or tuple(mask_tensor.shape) != tuple(
        gain_tensor.shape
    ):
        raise ValueError(
            "causal marginal Coverage payload target/mask must align [N,M]"
        )
    return {
        CAUSAL_MARGINAL_COVERAGE_GAIN_TARGET: gain_tensor.clone(),
        CAUSAL_MARGINAL_COVERAGE_GAIN_MASK: mask_tensor.clone(),
        "causal_marginal_coverage_label_enabled": True,
        "causal_marginal_coverage_provenance": dict(provenance),
    }


def _causal_marginal_snapshot_id(
    *,
    scene: str | None,
    sample_seed: int,
    episode_index: int,
    episode_step: int,
    state_signature: Mapping[str, Any],
) -> str:
    """Build a stable identity for one frozen pre-decision state.

    The identifier is label provenance only.  It is deliberately derived from
    decision-time state and is never copied into ``history_data`` or any other
    student input.
    """

    payload = {
        "schema": "causal_coverage_pre_decision_snapshot.v1",
        "scene": "" if scene is None else str(scene),
        "sample_seed": int(sample_seed),
        "episode_index": int(episode_index),
        "episode_step": int(episode_step),
        "state_signature": dict(state_signature),
    }
    return _canonical_sha256(payload)


def _derive_causal_marginal_branch_seed(
    *,
    snapshot_id: str,
    sample_seed: int,
    robot_index: int,
    frontier_index: int,
) -> int:
    """Derive the common-random-number seed shared by a cell's two arms."""

    digest = hashlib.sha256(
        (
            f"{CAUSAL_MARGINAL_COVERAGE_SEED_SCHEMA}|{snapshot_id}|"
            f"{int(sample_seed)}|{int(robot_index)}|{int(frontier_index)}"
        ).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _run_causal_marginal_coverage_arm(
    *,
    env_builder: Any,
    expected_state_signature: Mapping[str, Any],
    robot_names: Sequence[str],
    action: Mapping[str, tuple[float, float] | None],
    pocket_cells: np.ndarray,
    branch_seed: int,
    label_k: int,
    rollout_mode: str,
    rollout_distance_m: float,
    step_seconds: float,
) -> dict[str, Any]:
    """Execute one isolated arm and return only label-side scalar counts.

    Process-global RNG state is seeded *before* branch construction and
    restored afterwards.  Branch-local RNGs are reseeded after the frozen
    snapshot has been restored.  Calling this function twice with the same
    ``branch_seed`` therefore implements common random numbers without
    allowing either arm to advance the other's simulator or RNG state.
    """

    python_rng_state = random.getstate()
    numpy_rng_state = np.random.get_state()
    torch_rng_state = torch.random.get_rng_state().clone()
    branch_env = None
    close_error: Exception | None = None
    try:
        scoped_global_seed = _scoped_branch_seed(
            int(branch_seed), "causal_coverage_process_global"
        )
        random.seed(scoped_global_seed)
        np.random.seed(scoped_global_seed % (2**32))
        torch.manual_seed(scoped_global_seed)

        branch_env = env_builder(())
        if _state_signature(branch_env, robot_names) != dict(
            expected_state_signature
        ):
            raise RuntimeError(
                "causal coverage arm did not restore the frozen snapshot"
            )
        _reseed_branch_random_sources(branch_env, int(branch_seed))
        if _state_signature(branch_env, robot_names) != dict(
            expected_state_signature
        ):
            raise RuntimeError(
                "causal coverage RNG reseed changed the frozen snapshot"
            )

        cells = np.asarray(pocket_cells, dtype=np.int64).reshape(-1, 2)
        known_before = int(branch_env.pocket_known_count(cells))
        if not 0 <= known_before <= int(cells.shape[0]):
            raise ValueError("causal coverage before-count is out of range")

        frozen_action = {
            str(name): (
                None
                if action.get(name) is None
                else (
                    float(action[name][0]),
                    float(action[name][1]),
                )
            )
            for name in robot_names
        }
        for _ in range(int(label_k)):
            _env_step_with_mode(
                branch_env,
                dict(frozen_action),
                mode=str(rollout_mode),
                step_seconds=float(step_seconds),
                rollout_distance_m=float(rollout_distance_m),
            )

        known_after = int(branch_env.pocket_known_count(cells))
        if not known_before <= known_after <= int(cells.shape[0]):
            raise ValueError(
                "causal coverage after-count is non-monotone or out of range"
            )
        cell_area_m2 = float(branch_env.map_cell_area_m2)
        if not np.isfinite(cell_area_m2) or cell_area_m2 <= 0.0:
            raise ValueError("causal coverage cell area must be finite and positive")
        return {
            "known_before": known_before,
            "known_after": known_after,
            "cell_area_m2": cell_area_m2,
        }
    finally:
        if branch_env is not None:
            try:
                close = getattr(branch_env, "close", None)
                if callable(close):
                    close()
            except Exception as exc:  # pragma: no cover - defensive close path
                close_error = exc
        random.setstate(python_rng_state)
        np.random.set_state(numpy_rng_state)
        torch.random.set_rng_state(torch_rng_state)
        if close_error is not None:
            raise RuntimeError("causal coverage branch close failed") from close_error


def _measure_causal_marginal_unknown_to_known_gain(
    *,
    env_builder: Any,
    root_env: Any,
    expected_state_signature: Mapping[str, Any],
    robot_names: Sequence[str],
    candidate_robot: str,
    candidate_target_xy: tuple[float, float],
    locked_targets: Mapping[str, tuple[float, float] | None],
    locked_target_valid: Mapping[str, bool],
    pocket_cells: np.ndarray | None,
    branch_seed: int,
    label_k: int,
    rollout_mode: str,
    rollout_distance_m: float,
    step_seconds: float,
    expected_cell_area_m2: float,
) -> dict[str, Any]:
    """Measure candidate-owned pocket opening with paired counterfactuals.

    Baseline keeps the candidate robot idle; treatment sends it to the
    candidate.  Every teammate receives the exact same decision-time locked
    action in both arms.  Failures are returned as an unmeasured zero so the
    caller can keep them out of training via the companion mask.
    """

    failed = {
        "value_m2": 0.0,
        "measured": False,
        "reason": "unavailable",
    }
    if pocket_cells is None:
        return {**failed, "reason": "decision_pocket_unavailable"}
    if int(label_k) < 1:
        return {**failed, "reason": "invalid_horizon"}
    if candidate_robot not in robot_names:
        return {**failed, "reason": "candidate_robot_unknown"}
    expected_area = float(expected_cell_area_m2)
    if not np.isfinite(expected_area) or expected_area <= 0.0:
        return {**failed, "reason": "invalid_root_cell_area"}

    baseline_action: dict[str, tuple[float, float] | None] = {
        str(name): None for name in robot_names
    }
    for teammate in robot_names:
        if teammate == candidate_robot:
            continue
        if bool(locked_target_valid.get(teammate, False)):
            target = locked_targets.get(teammate)
            if target is not None:
                baseline_action[str(teammate)] = (
                    float(target[0]),
                    float(target[1]),
                )
    treatment_action = dict(baseline_action)
    treatment_action[str(candidate_robot)] = (
        float(candidate_target_xy[0]),
        float(candidate_target_xy[1]),
    )

    root_signature_before = None
    try:
        root_signature_before = _state_signature(root_env, robot_names)
        if root_signature_before != dict(expected_state_signature):
            return {**failed, "reason": "root_snapshot_mismatch_before"}
        cells = np.asarray(pocket_cells, dtype=np.int64).reshape(-1, 2)
        root_known_before = int(root_env.pocket_known_count(cells))
        if not 0 <= root_known_before <= int(cells.shape[0]):
            return {**failed, "reason": "root_before_count_out_of_range"}
        baseline = _run_causal_marginal_coverage_arm(
            env_builder=env_builder,
            expected_state_signature=expected_state_signature,
            robot_names=robot_names,
            action=baseline_action,
            pocket_cells=pocket_cells,
            branch_seed=int(branch_seed),
            label_k=int(label_k),
            rollout_mode=str(rollout_mode),
            rollout_distance_m=float(rollout_distance_m),
            step_seconds=float(step_seconds),
        )
        treatment = _run_causal_marginal_coverage_arm(
            env_builder=env_builder,
            expected_state_signature=expected_state_signature,
            robot_names=robot_names,
            action=treatment_action,
            pocket_cells=pocket_cells,
            branch_seed=int(branch_seed),
            label_k=int(label_k),
            rollout_mode=str(rollout_mode),
            rollout_distance_m=float(rollout_distance_m),
            step_seconds=float(step_seconds),
        )
        if _state_signature(root_env, robot_names) != root_signature_before:
            return {**failed, "reason": "root_mutated_by_branch"}
        if int(baseline["known_before"]) != int(treatment["known_before"]):
            return {**failed, "reason": "arm_before_count_mismatch"}
        if int(baseline["known_before"]) != root_known_before:
            return {**failed, "reason": "branch_root_before_count_mismatch"}
        baseline_area = float(baseline["cell_area_m2"])
        treatment_area = float(treatment["cell_area_m2"])
        if not (
            abs(baseline_area - treatment_area) <= 1.0e-12
            and abs(baseline_area - expected_area) <= 1.0e-12
        ):
            return {**failed, "reason": "arm_cell_area_mismatch"}
        marginal_cells = max(
            0,
            int(treatment["known_after"]) - int(baseline["known_after"]),
        )
        return {
            "value_m2": float(marginal_cells) * expected_area,
            "measured": True,
            "reason": "ok",
        }
    except Exception as exc:
        # A numerical zero is a valid causal outcome only when both arms pass
        # every restore/count/randomness check.  All exceptions stay masked.
        return {
            **failed,
            "reason": f"branch_or_count_failure:{type(exc).__name__}",
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--formal-collection",
        action="store_true",
        help=(
            "Require a frozen formal launch YAML and fail closed before any "
            "run directory or simulator is created."
        ),
    )
    parser.add_argument("--launch-config", default=None)
    parser.add_argument("--launch-workflow", default=None)
    parser.add_argument(
        "--launch-scene-list",
        default=None,
        help=(
            "Frozen full scene-list identity for a per-scene wrapper launch. "
            "Normal multi-scene collection uses --scene-list directly."
        ),
    )
    parser.add_argument(
        "--launch-seed-index",
        type=int,
        default=None,
        help="Global scene index for base_plus_scene_index formal seed derivation.",
    )
    parser.add_argument(
        "--launch-attempt-index",
        type=int,
        default=None,
        help="Attempt index for base_plus_scene_stride_plus_attempt recovery seeds.",
    )
    parser.add_argument("--recovery-scene-index", type=int, default=None)
    parser.add_argument("--recovery-attempt-index", type=int, default=None)
    parser.add_argument("--recovery-protocol-sha256", default=None)
    parser.add_argument(
        "--forbid-sample-overwrite",
        action="store_true",
        help="Fail instead of unlinking an existing sample file.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument(
        "--operational-stop-after-episodes",
        type=int,
        default=None,
        help=(
            "Submit only the frozen sequential episode-plan prefix of this "
            "length, then mark the run checkpoint_paused. This is an "
            "operational pause boundary only: --samples, the full scene list, "
            "formal provenance, seeds, and all scientific parameters remain "
            "unchanged. A later identical launch with a larger boundary resumes "
            "the missing episode indices."
        ),
    )
    parser.add_argument("--robots", type=int, default=2)
    parser.add_argument(
        "--realism-profile",
        choices=REALISM_PROFILES,
        default="legacy",
        help=(
            "Shared simulator contract used by both teacher collection and "
            "efficiency evaluation. legacy adds no overrides."
        ),
    )
    parser.add_argument("--map-yaml", default=None)
    parser.add_argument("--scene-list", default=None, help="Optional text file: one map yaml path per line")
    parser.add_argument("--scene-sampling", choices=["random", "sequential"], default="random")
    parser.add_argument("--samples-per-scene", type=int, default=1, help="Episodes to collect per scene when --scene-sampling sequential")
    parser.add_argument("--step-seconds", type=float, default=5.0)
    parser.add_argument("--rollout-mode", choices=["fixed_step_seconds", "fixed_astar_distance"], default="fixed_step_seconds")
    parser.add_argument(
        "--rollout-distance-m",
        type=float,
        default=1.0,
        help=(
            "Legacy rollout scan-spacing parameter. It is recorded separately "
            "and never used as the per-repeat environment motion cap."
        ),
    )
    parser.add_argument("--match-tolerance", type=float, default=0.5)
    parser.add_argument("--observe-tolerance", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--random-k", type=int, default=3)
    parser.add_argument(
        "--candidate-ranking",
        choices=["index", "utility"],
        default="index",
        help=(
            "How the 'top' part of top-k+random-k candidates is chosen. 'index' "
            "(legacy, bit-exact default) takes the first k valid frontier indices "
            "in index order -- NOT a utility ranking despite the labeling_policy "
            "name. 'utility' ranks valid frontiers per robot by normalized cluster "
            "size minus normalized euclidean distance (pre-branch greedy shape) so "
            "aux labels cover the cells assignment is likely to pick. "
            "Collection-side semantics: only change at a dataset generation boundary."
        ),
    )
    parser.add_argument(
        "--branch-others-policy",
        choices=["none", "locked"],
        default="none",
        help=(
            "What the NON-branched robots do while a candidate (robot, frontier) "
            "is being label-rolled. 'none' (legacy, bit-exact default): others "
            "get target None, so per-cell labels are single-robot counterfactuals "
            "that ignore scan overlap / joint non-additivity (worse as the label "
            "horizon K grows). 'locked': others head to their currently locked "
            "target when still valid, approximating simultaneous execution. "
            "Collection-side semantics: only change at a dataset generation boundary."
        ),
    )
    parser.add_argument(
        "--causal-marginal-coverage-labels",
        action="store_true",
        help=(
            "Opt in to paired same-snapshot Coverage labels. Baseline keeps "
            "the candidate robot idle, treatment executes the candidate, and "
            "both arms give teammates the same locked-target actions and RNG. "
            "Requires --branch-others-policy locked and snapshot restore support."
        ),
    )
    parser.add_argument(
        "--track-a-keep-switch",
        action="store_true",
        help=(
            "Opt in to the §5.2 fixed-teammate Track-A contract. Writes "
            "structural feasibility from action_mask, per-seed KEEP/SWITCH "
            "branch completion, physical branch outcomes, and a reproducible "
            "protocol hash. Requires --branch-others-policy locked and "
            "--inject-locked-target-candidate."
        ),
    )
    parser.add_argument(
        "--consequence-geometry-features",
        action="store_true",
        help=(
            "Store default-off decision-time pocket-shape and radio-path geometry "
            "for consequence heads. Inputs use only the server belief map."
        ),
    )
    parser.add_argument(
        "--gain-path-visibility-features",
        action="store_true",
        help=(
            "Store default-off [N,M,14] belief-A* path visibility evidence "
            "for the Gain residual head. Inputs use only the decision-time "
            "server belief; branch outcomes and the hidden map are excluded."
        ),
    )
    parser.add_argument(
        "--gain-path-patch-features",
        action="store_true",
        help=(
            "Store the default-off causal [N,M,10,80,80] local occupancy "
            "raster plus branch-only per-cell discovery labels for a "
            "PONI/Occupancy-Anticipation-style Gain head."
        ),
    )
    parser.add_argument(
        "--gain-physical-upper-contract",
        action="store_true",
        help=(
            "Alongside Gain patches, persist the explicit anchor-validity and "
            "decision-time pocket upper-bound contract. Invalid A* anchors are "
            "never encoded as zero-capacity rows."
        ),
    )
    parser.add_argument(
        "--gain-patch-eligible-channel",
        type=int,
        default=GAIN_PATH_PATCH_ELIGIBLE_CHANNEL,
        help=(
            "Channel index used to decode the physical eligible-area upper "
            "bound. Persisted in patch provenance and must match the model "
            "opportunity_patch_eligible_channel."
        ),
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--episode-steps", type=int, default=10)
    parser.add_argument("--execute-repeat", type=int, default=3, help="How many consecutive execute steps to apply per decision step")
    parser.add_argument(
        "--label-execute-repeat",
        type=int,
        default=None,
        help=(
            "Branch-side label horizon (env steps per evaluated candidate); defaults to "
            "--execute-repeat. Collection-side semantics: only change at a dataset "
            "generation boundary."
        ),
    )
    parser.add_argument("--random-start", action="store_true")
    parser.add_argument("--visualize-rollout", action="store_true")
    parser.add_argument("--visual-log", default=None, help="Optional JSONL path for rollout logs")
    parser.add_argument("--live-window", action="store_true", help="Show live visualization window during collection")
    parser.add_argument("--live-window-fps", type=float, default=5.0)
    parser.add_argument(
        "--vision-mode", choices=["none", "embedded", "ipc"], default="none"
    )
    parser.add_argument(
        "--vision-address",
        default="/tmp/habitat_vision.sock",
        help="AF_UNIX address of an already-running Habitat vision sidecar",
    )
    parser.add_argument(
        "--enable-intermediate-rgb",
        action="store_true",
        help=(
            "Opt in to causal RGB-D captures at the Lite path's intermediate "
            "scan poses. Default-off preserves legacy endpoint-only datasets."
        ),
    )
    parser.add_argument(
        "--visual-world-belief",
        action="store_true",
        help=(
            "Store one causal team RGB-D/SegFormer world belief per snapshot, "
            "plus lazy-crop anchors and hidden-map labels. Requires embedded "
            "vision and an explicit local SegFormer/ontology contract."
        ),
    )
    parser.add_argument("--segformer-checkpoint", default=None)
    parser.add_argument("--segformer-device", default="cpu")
    parser.add_argument(
        "--visual-semantic-source",
        choices=VISUAL_SEMANTIC_SOURCES,
        default="segformer",
        help=(
            "Semantic source for the visual belief. Habitat GT is a G4-only "
            "oracle and is forbidden from deployment datasets."
        ),
    )
    parser.add_argument(
        "--allow-g4-gt-semantic-oracle",
        action="store_true",
        help=(
            "Required second acknowledgement for habitat_gt_g4_oracle; "
            "enables the isolated annotated Habitat semantic sensor."
        ),
    )
    parser.add_argument(
        "--visual-ontology-json",
        default=None,
        help=(
            "JSON containing ontology_names and class_to_ontology for the "
            "frozen SegFormer checkpoint."
        ),
    )
    parser.add_argument(
        "--initial-pose-yaml",
        default=None,
        help=(
            "Explicit x/y/yaw reset pose for this collection episode. E1 uses "
            "suggested_init_pose_e1.yaml for rescued scenes without overwriting "
            "the original scene pose."
        ),
    )
    parser.add_argument("--spatial-patch-size", type=int, default=80)
    parser.add_argument("--spatial-patch-resolution-m", type=float, default=0.5)
    parser.add_argument("--scene-glb", default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--gpu-device-id", type=int, default=0)
    parser.add_argument("--sampling-strategy", choices=["default", "mpc_rollout", "team_choice_teacher"], default="default")
    parser.add_argument(
        "--four-head-repair-mode",
        choices=["full_four_head", "visual_only", "head_subset"],
        default=None,
        help=(
            "Opt-in unified four-head label contract.  The default keeps the "
            "legacy sample schema.  full_four_head fails closed when any "
            "physical label is unavailable; visual_only records only the "
            "declared visual/coverage heads."
        ),
    )
    parser.add_argument(
        "--four-head-repair-heads",
        default=None,
        help="Comma-separated canonical heads for visual_only/head_subset contract mode.",
    )
    parser.add_argument(
        "--four-head-repair-continuation",
        default="auto",
        help=(
            "Explicit continuation policy recorded in each head estimand. "
            "'auto' resolves to deadline_policy for rollout_path_auc and "
            "fixed_action otherwise."
        ),
    )
    parser.add_argument(
        "--teacher-scoring-mode",
        choices=["utility", "mpc", "rollout_marginal", "rollout_path_auc"],
        default="utility",
        help=(
            "Teacher reward: utility/MPC, legacy deadline final-coverage "
            "rollout_marginal, or deadline team coverage-AUC over true team "
            "path. With team_choice_teacher + team_corrected_exact, "
            "rollout_path_auc scores the complete shortlist joint table with "
            "owner-private KEEP/NOOP."
        ),
    )
    parser.add_argument(
        "--teacher-gain-key",
        default="future_coverage_gain",
        help=(
            "Gain source for the baked utility teacher_scores (labels only; execution "
            "policy is unaffected). target_local_unknown_to_known_gain bakes the pocket "
            "teacher natively; per-sample fallback to future_coverage_gain when unmeasured. "
            "Ignored by the MPC scoring path."
        ),
    )
    parser.add_argument(
        "--teacher-norm-mode",
        choices=("global", "per_row"),
        default="global",
        help=(
            "Teacher continuous-term normalization for the baked utility teacher_scores "
            "(labels only). global = legacy whole-matrix min-max (flattens within-row "
            "contrast -> near-uniform distillation target); per_row = row-contrastive. "
            "Collection-side semantics: switch modes only at a dataset generation boundary."
        ),
    )
    parser.add_argument(
        "--rollout-noise-replay-count",
        type=int,
        default=1,
        help=(
            "Default-off diagnostic repeats for each rollout_marginal cell. "
            "Enabled values must be at least 3. Replays restore the same "
            "decision snapshot and first action, reseed continuation random "
            "sources, and write an independent sidecar without changing "
            "teacher_scores or teacher_assignment."
        ),
    )
    parser.add_argument(
        "--rollout-noise-replay-seed",
        type=int,
        default=None,
        help="Base seed for the snapshot-scoped rollout noise panel.",
    )
    parser.add_argument(
        "--rollout-noise-alpha",
        type=float,
        default=ROLLOUT_NOISE_ALPHA,
        help="Tail probability for empirical pair-gap noise half-widths.",
    )
    parser.add_argument("--planner-horizon", type=int, default=3)
    parser.add_argument("--planner-beam-width", type=int, default=6)
    parser.add_argument("--planner-candidate-limit", type=int, default=4)
    parser.add_argument("--planner-discount", type=float, default=0.9)
    parser.add_argument("--future-better-k", type=int, default=5)
    parser.add_argument("--future-better-margin", type=float, default=0.0)
    parser.add_argument("--future-comm-k", type=int, default=5)
    parser.add_argument("--team-max-root-joint-actions", type=int, default=0)
    parser.add_argument(
        "--team-corrected-exact",
        action="store_true",
        help=(
            "Opt into corrected O3b exact [N,M+N] collection. The legacy "
            "team-choice pair-max/Hungarian path remains the default."
        ),
    )
    parser.add_argument(
        "--team-exact-rank-replay-count",
        type=int,
        default=1,
        help=(
            "Exact joint-branch replay count for formal pair-specific rank-noise "
            "calibration. 1 keeps the historical one-pass path; enabled values "
            "must be at least 3."
        ),
    )
    parser.add_argument(
        "--team-exact-rank-target-matrix",
        choices=("mplus", "mminus", "advantage"),
        default="mplus",
    )
    parser.add_argument(
        "--team-exact-rank-train-return-iqr",
        type=float,
        default=None,
        help="Frozen training-return IQR used only when exact replay is enabled.",
    )
    parser.add_argument(
        "--team-exact-rank-alpha",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--team-exact-rank-replay-seed",
        type=int,
        default=None,
        help="Replay protocol seed; defaults to the sample seed when omitted.",
    )
    parser.add_argument(
        "--transition-pocket-sidecar",
        action="store_true",
        help=(
            "Measure the label-only fraction of each decision-time frozen "
            "unknown pocket opened by its corrected exact Path-AUC branch."
        ),
    )
    parser.add_argument(
        "--require-transition-pocket-sidecar",
        action="store_true",
        help=(
            "Fail closed when any legal exact pair cannot freeze or measure its "
            "transition pocket. Requires --transition-pocket-sidecar."
        ),
    )
    parser.add_argument(
        "--travel-overhead-sidecar",
        "--travel-executed-overhead-sidecar",
        "--four-head-repair-travel-overhead",
        "--four-head-repair-travel-overhead-sidecar",
        dest="travel_overhead_sidecar",
        action="store_true",
        help=(
            "Opt in to the versioned Travel executed-minus-decision-time "
            "belief-A* residual sidecar. The label is measured from the same "
            "frozen Track-A candidate branch and is never inferred from the "
            "legacy path scalar."
        ),
    )
    parser.add_argument(
        "--require-travel-overhead-sidecar",
        dest="require_travel_overhead_sidecar",
        action="store_true",
        help=(
            "Fail closed if any valid Track-A pair lacks a measured Travel "
            "executed-overhead label. Requires --travel-overhead-sidecar."
        ),
    )
    parser.add_argument(
        "--communication-k-step-sidecar",
        "--communication-k-step-trace-sidecar",
        "--four-head-repair-communication-k-step",
        "--four-head-repair-communication-k-step-sidecar",
        dest="communication_k_step_sidecar",
        action="store_true",
        help=(
            "Opt in to the versioned Communication k-step trace sidecar. "
            "Each fixed-candidate Track-A branch stores per-step latency, "
            "packet loss, blackout and freshness before aggregating mean/max."
        ),
    )
    parser.add_argument(
        "--require-communication-k-step-sidecar",
        dest="require_communication_k_step_sidecar",
        action="store_true",
        help=(
            "Fail closed if any valid Track-A pair lacks a complete "
            "Communication k-step trace. Requires "
            "--communication-k-step-sidecar."
        ),
    )
    parser.add_argument(
        "--communication-k-steps",
        "--four-head-repair-communication-k",
        dest="communication_k_steps",
        type=int,
        default=None,
        help=(
            "Number of fixed-action branch steps in the strict Communication "
            "trace. Defaults to the resolved --label-execute-repeat; strict "
            "collection requires this value to equal that branch horizon."
        ),
    )
    parser.add_argument(
        "--privileged-semantic-tiebreak",
        action="store_true",
        help=(
            "Build label-only HM3DSem connected-component support and emit "
            "independent transition/room lexical targets only inside the "
            "Path-AUC replay-noise equivalence contract. Canonical Path-AUC "
            "and deployment inputs remain unchanged."
        ),
    )
    parser.add_argument(
        "--camera-seen-coverage",
        action="store_true",
        help=(
            "Attach the deployment-legal camera_seen_coverage sidecar "
            "([N, M, 4], consequence_features.CAMERA_SEEN_COVERAGE_COLUMNS) "
            "computed from the pre-decision causal visual_world_belief. "
            "Requires the vision env. Default off; legacy datasets unchanged."
        ),
    )
    parser.add_argument("--team-clear-bonus-tiebreak", type=float, default=1.0e-3)
    parser.add_argument("--team-remain-penalty-tiebreak", type=float, default=1.0e-4)
    parser.add_argument("--team-idle-penalty", type=float, default=1.0e-3)
    parser.add_argument("--switch-replan-cost", type=float, default=0.0,
                        help="Teacher-only replan cost subtracted from switch_value when j != locked target")
    parser.add_argument("--switch-margin", type=float, default=0.0,
                        help="Hysteresis margin in switch_regret = max(0, keep + margin - switch)")
    parser.add_argument("--switch-match-tolerance-m", type=float, default=1.5,
                        help="Tolerance (m) for matching a robot's previous goal to a current frontier column as its locked target")
    parser.add_argument(
        "--target-switch-replan-distance-m",
        type=float,
        default=None,
        help="Env-integrated replan cost: meters deducted from per-step movement budget when a robot switches targets",
    )
    parser.add_argument(
        "--legacy-teacher-switch-penalty",
        action="store_true",
        help="Keep teacher-side switch_replan_cost / switch_regret labels for historical smoke comparison",
    )
    parser.add_argument(
        "--simulate-comm-delivery",
        action="store_true",
        help="Route map/status updates through the comm QoS delivery queues (delayed, lossy server belief)",
    )
    parser.add_argument(
        "--live-resource-belief",
        action="store_true",
        help="Enable live resource belief updates in the Lite environment",
    )
    parser.add_argument(
        "--strict-map-delivery",
        action="store_true",
        help="Fixed comm harness: map content honors the latency queue (default keeps legacy bypass)",
    )
    parser.add_argument(
        "--comm-max-range-m",
        type=float,
        default=None,
        help="Override the comm QoS model's max_range_meters (smaller = harsher degradation with distance)",
    )
    parser.add_argument(
        "--comm-fixed-latency-ms",
        type=float,
        default=None,
        help="Override the comm QoS model with a fixed one-way latency in milliseconds (requires --simulate-comm-delivery --live-resource-belief --strict-map-delivery)",
    )
    parser.add_argument(
        "--comm-fixed-packet-loss-percent",
        type=float,
        default=None,
        help="Override the comm QoS model with a fixed packet loss percentage in [0, 100] (requires --simulate-comm-delivery --live-resource-belief --strict-map-delivery)",
    )
    parser.add_argument(
        "--battery-init-soc-range",
        type=str,
        default=None,
        help="Randomize each robot's starting SoC per episode, as 'LO,HI' percent (e.g. 20,90); "
             "default keeps the constant-100%% start (battery channel has no variance otherwise)",
    )
    parser.add_argument(
        "--execute-policy",
        choices=["random", "model", "costutil_b2", "hungarian_rule", *CORRECTED_O3B_EXECUTE_POLICIES],
        default="random",
        help=(
            "How the episode advances between decision steps: random/model keep "
            "the historical behavior; costutil_b2 follows the deployment "
            "baseline on the full valid frontier set; the four corrected O3b "
            "choices execute the corresponding exact-table arm."
        ),
    )
    parser.add_argument(
        "--execute-model-path",
        default=None,
        help="Checkpoint for --execute-policy model (same format as evaluate_rollout_behavior --model-path)",
    )
    parser.add_argument(
        "--execute-model-fail-closed",
        action="store_true",
        help=(
            "Abort the episode if the model policy cannot be evaluated. "
            "Required by formal visual closed-loop gates; legacy DAgger "
            "collection keeps the historical random fallback by default."
        ),
    )
    parser.add_argument(
        "--execute-switch-penalty-alpha",
        type=float,
        default=3.0,
        help="Deployment decoder hysteresis alpha used only by --execute-policy model; set 0 for legacy bare Hungarian",
    )
    parser.add_argument(
        "--execute-switch-penalty-mode",
        choices=["head", "const"],
        default="const",
        help="Deployment decoder switch penalty source for --execute-policy model",
    )
    parser.add_argument("--execute-switch-penalty-const", type=float, default=0.15)
    parser.add_argument("--execute-switch-penalty-warmup-steps", type=int, default=0)
    parser.add_argument(
        "--inject-locked-target-candidate",
        action="store_true",
        help=(
            "Force the previous locked target into each robot's candidate set when it still "
            "matches a valid frontier (spatial match within --switch-match-tolerance-m). "
            "CHANGES candidate-set semantics -- enable only at a generation boundary, never "
            "mid-dataset."
        ),
    )
    parser.add_argument(
        "--teacher-commitment-bonus",
        type=float,
        default=0.0,
        help=(
            "Optional bounded stay bonus added to the teacher score of the current locked "
            "frontier before recomputing Hungarian assignment. Default 0 preserves legacy "
            "labels. For deployment-matched const hysteresis, use execute alpha * const "
            "(for example 3 * 0.15 = 0.45). Requires the locked candidate to be labeled."
        ),
    )
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dashboard-url", default=None, help="Optional dashboard base URL for live event push")
    args = parser.parse_args()
    if args.enable_intermediate_rgb and args.vision_mode not in {
        "embedded",
        "ipc",
    }:
        parser.error(
            "--enable-intermediate-rgb requires --vision-mode embedded or ipc"
        )
    if args.camera_seen_coverage and not args.visual_world_belief:
        parser.error(
            "--camera-seen-coverage requires --visual-world-belief "
            "(the sidecar is computed from the causal belief)"
        )
    if args.gain_physical_upper_contract and not args.gain_path_patch_features:
        parser.error(
            "--gain-physical-upper-contract requires --gain-path-patch-features"
        )
    if not 0 <= args.gain_patch_eligible_channel < len(GAIN_PATH_PATCH_CHANNELS):
        parser.error(
            "--gain-patch-eligible-channel must be within the declared "
            f"Gain patch schema [0,{len(GAIN_PATH_PATCH_CHANNELS) - 1}]"
        )
    if args.visual_world_belief:
        # MAP_ONLY_BELIEF=1: Lite collection with the camera_off belief (hard map
        # fused with no camera frame), matching the camera_off closed-loop eval.
        if args.vision_mode not in {"embedded", "ipc"} and _os.environ.get("MAP_ONLY_BELIEF") != "1":
            parser.error(
                "--visual-world-belief requires --vision-mode embedded or ipc"
            )
        if not args.segformer_checkpoint or not Path(args.segformer_checkpoint).exists():
            parser.error("--visual-world-belief requires an existing --segformer-checkpoint")
        if not args.visual_ontology_json or not Path(args.visual_ontology_json).is_file():
            parser.error("--visual-world-belief requires --visual-ontology-json")
        if args.spatial_patch_size <= 0:
            parser.error("--spatial-patch-size must be positive")
        if args.spatial_patch_resolution_m <= 0.0:
            parser.error("--spatial-patch-resolution-m must be positive")
        # The established path-tube builder supplies the canonical anchor and
        # a branch discovery label on the same bins.  Enabling visual belief
        # therefore materializes that existing causal sidecar automatically.
        args.gain_path_patch_features = True
        if (
            args.four_head_repair_mode == "visual_only"
            and not args.gain_physical_upper_contract
        ):
            parser.error(
                "four-head visual_only collection with visual_world_belief "
                "requires --gain-physical-upper-contract; invalid anchors "
                "must carry an explicit decision-time upper bound"
            )
    if args.visual_semantic_source == "habitat_gt_g4_oracle":
        if not args.visual_world_belief:
            parser.error("G4 GT semantic oracle requires --visual-world-belief")
        if not args.allow_g4_gt_semantic_oracle:
            parser.error(
                "G4 GT semantic oracle requires --allow-g4-gt-semantic-oracle"
            )
    elif args.allow_g4_gt_semantic_oracle:
        parser.error(
            "--allow-g4-gt-semantic-oracle is valid only with "
            "--visual-semantic-source habitat_gt_g4_oracle"
        )
    if args.vision_mode == "ipc" and args.workers != 1:
        parser.error("--vision-mode ipc currently requires --workers 1")
    if args.initial_pose_yaml is not None:
        initial_pose_path = Path(args.initial_pose_yaml).expanduser()
        if not initial_pose_path.is_file():
            parser.error(f"--initial-pose-yaml not found: {initial_pose_path}")
        try:
            _load_initial_pose_yaml(initial_pose_path)
        except ValueError as exc:
            parser.error(str(exc))
    recovery_values = (
        args.recovery_scene_index,
        args.recovery_attempt_index,
        args.recovery_protocol_sha256,
    )
    if any(value is not None for value in recovery_values):
        if not all(value is not None for value in recovery_values):
            parser.error(
                "--recovery-scene-index/--recovery-attempt-index/"
                "--recovery-protocol-sha256 must be supplied together"
            )
        if not args.formal_collection or args.launch_workflow != "e1_visual_recovery":
            parser.error("recovery provenance requires formal e1_visual_recovery")
        if args.launch_seed_index != args.recovery_scene_index:
            parser.error("recovery scene index must match launch seed index")
        if args.launch_attempt_index != args.recovery_attempt_index:
            parser.error("recovery attempt index must match launch attempt index")
        if int(args.recovery_scene_index) < 0 or int(args.recovery_attempt_index) < 0:
            parser.error("recovery scene/attempt indices must be non-negative")
        protocol_sha256 = str(args.recovery_protocol_sha256)
        if len(protocol_sha256) != 64:
            parser.error("recovery protocol identity must be a SHA-256 digest")
        try:
            int(protocol_sha256, 16)
        except ValueError:
            parser.error("recovery protocol identity must be a SHA-256 digest")
        if not args.random_start:
            parser.error("E1 recovery requires --random-start")
        if not args.forbid_sample_overwrite:
            parser.error("E1 recovery requires --forbid-sample-overwrite")
    args.battery_init_soc_range = _parse_soc_range(args.battery_init_soc_range)
    if args.execute_policy == "model":
        if not args.execute_model_path:
            parser.error("--execute-policy model requires --execute-model-path")
        if not Path(args.execute_model_path).is_file():
            parser.error(f"--execute-model-path not found: {args.execute_model_path}")
    if args.execute_policy in CORRECTED_O3B_EXECUTE_POLICIES:
        if args.sampling_strategy != "team_choice_teacher" or not args.team_corrected_exact:
            parser.error(
                "corrected O3b execute policies require "
                "--sampling-strategy team_choice_teacher --team-corrected-exact"
            )
    if args.samples <= 0:
        parser.error("--samples must be positive")
    if args.samples_per_scene <= 0:
        parser.error("--samples-per-scene must be positive")
    if args.episode_steps <= 0:
        parser.error("--episode-steps must be positive")
    if args.robots <= 0:
        parser.error("--robots must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.top_k < 0 or args.random_k < 0:
        parser.error("--top-k and --random-k must be non-negative")
    if args.execute_switch_penalty_alpha < 0.0:
        parser.error("--execute-switch-penalty-alpha must be non-negative")
    if args.execute_switch_penalty_const < 0.0:
        parser.error("--execute-switch-penalty-const must be non-negative")
    if args.teacher_commitment_bonus < 0.0:
        parser.error("--teacher-commitment-bonus must be non-negative")
    if (
        args.teacher_scoring_mode == "rollout_path_auc"
        and float(args.teacher_commitment_bonus) != 0.0
    ):
        parser.error(
            "rollout_path_auc forbids teacher score mutation via "
            "--teacher-commitment-bonus"
        )
    if args.execute_switch_penalty_warmup_steps < 0:
        parser.error("--execute-switch-penalty-warmup-steps must be non-negative")
    if args.live_window and args.workers != 1:
        parser.error("--live-window currently requires --workers 1")
    env_integrated_replan = (
        args.target_switch_replan_distance_m is not None and float(args.target_switch_replan_distance_m) > 0.0
    )
    if env_integrated_replan and float(args.switch_replan_cost) > 0.0:
        parser.error(
            "env-integrated replan (--target-switch-replan-distance-m > 0) cannot be combined with "
            "teacher-side --switch-replan-cost > 0; disable one to avoid double billing"
        )
    # --legacy-teacher-switch-penalty is allowed alongside env-integrated replan
    # when --switch-replan-cost is 0 (guard above): the branch rollouts already
    # pay the physical cost, so the regret labels are keep-vs-switch advantages
    # under real replan physics with no double billing.
    if args.sampling_strategy == "team_choice_teacher" and args.teacher_scoring_mode == "mpc":
        parser.error(
            "--teacher-scoring-mode mpc is incompatible with --sampling-strategy team_choice_teacher; "
            "team_choice_teacher already emits its own team-aware teacher scores"
        )
    if (
        args.sampling_strategy == "team_choice_teacher"
        and args.teacher_scoring_mode == "rollout_marginal"
    ):
        parser.error(
            "rollout_marginal is the conditional-pair collector path and "
            "cannot be combined with team_choice_teacher; use "
            "rollout_path_auc for the deadline joint objective"
        )
    if args.team_corrected_exact and args.sampling_strategy != "team_choice_teacher":
        parser.error("--team-corrected-exact requires --sampling-strategy team_choice_teacher")
    if args.team_corrected_exact and int(args.team_max_root_joint_actions) != 0:
        parser.error("corrected exact collection forbids --team-max-root-joint-actions truncation")
    if args.team_corrected_exact and bool(args.legacy_teacher_switch_penalty):
        parser.error(
            "corrected exact collection uses explicit private KEEP/NOOP; "
            "legacy joint-max switch labels must be collected on Track A instead"
        )
    if args.team_corrected_exact and float(args.teacher_commitment_bonus) != 0.0:
        parser.error(
            "corrected exact collection forbids legacy teacher commitment score mutation"
        )
    rank_replay_count = int(args.team_exact_rank_replay_count)
    if rank_replay_count < 1 or rank_replay_count == 2:
        parser.error(
            "--team-exact-rank-replay-count must be 1 (disabled) or at least 3"
        )
    if not 0.0 < float(args.team_exact_rank_alpha) < 1.0:
        parser.error("--team-exact-rank-alpha must be strictly between 0 and 1")
    if (
        args.team_exact_rank_train_return_iqr is not None
        and (
            not np.isfinite(float(args.team_exact_rank_train_return_iqr))
            or float(args.team_exact_rank_train_return_iqr) < 0.0
        )
    ):
        parser.error(
            "--team-exact-rank-train-return-iqr must be finite and non-negative"
        )
    if rank_replay_count > 1:
        if not args.team_corrected_exact:
            parser.error(
                "exact rank replay requires --team-corrected-exact"
            )
        if args.team_exact_rank_train_return_iqr is None:
            parser.error(
                "exact rank replay requires --team-exact-rank-train-return-iqr"
            )
    if args.require_transition_pocket_sidecar and not args.transition_pocket_sidecar:
        parser.error(
            "--require-transition-pocket-sidecar requires --transition-pocket-sidecar"
        )
    if args.transition_pocket_sidecar:
        if args.sampling_strategy != "team_choice_teacher":
            parser.error(
                "--transition-pocket-sidecar requires --sampling-strategy "
                "team_choice_teacher"
            )
        if not args.team_corrected_exact:
            parser.error(
                "--transition-pocket-sidecar requires --team-corrected-exact"
            )
        if args.teacher_scoring_mode != "rollout_path_auc":
            parser.error(
                "--transition-pocket-sidecar requires --teacher-scoring-mode "
                "rollout_path_auc"
            )
    if args.require_travel_overhead_sidecar and not args.travel_overhead_sidecar:
        parser.error(
            "--require-travel-overhead-sidecar requires "
            "--travel-overhead-sidecar"
        )
    if (
        args.require_communication_k_step_sidecar
        and not args.communication_k_step_sidecar
    ):
        parser.error(
            "--require-communication-k-step-sidecar requires "
            "--communication-k-step-sidecar"
        )
    strict_physical_sidecars = bool(
        args.travel_overhead_sidecar or args.communication_k_step_sidecar
    )
    resolved_label_horizon = int(
        args.label_execute_repeat
        if args.label_execute_repeat is not None
        else args.execute_repeat
    )
    if strict_physical_sidecars:
        # The new estimands are defined on the same frozen Track-A branch.  A
        # legacy top-k branch (or an unlocked teammate) cannot be relabeled as
        # a strict physical outcome without silently changing the estimand.
        if not args.track_a_keep_switch:
            parser.error(
                "strict Travel/Communication sidecars require "
                "--track-a-keep-switch"
            )
        if args.branch_others_policy != "locked":
            parser.error(
                "strict Travel/Communication sidecars require "
                "--branch-others-policy locked"
            )
        if not args.inject_locked_target_candidate:
            parser.error(
                "strict Travel/Communication sidecars require "
                "--inject-locked-target-candidate"
            )
    if args.communication_k_step_sidecar:
        if (
            str(args.realism_profile).strip().lower() == "legacy"
            and (not args.simulate_comm_delivery or not args.live_resource_belief)
        ):
            parser.error(
                "strict Communication sidecar requires --simulate-comm-delivery "
                "and --live-resource-belief (or a realism profile that enables both)"
            )
        if args.communication_k_steps is None:
            args.communication_k_steps = int(resolved_label_horizon)
        if int(args.communication_k_steps) < 2:
            parser.error(
                "--communication-k-steps must be at least 2 for a k-step "
                "Communication sidecar"
            )
        if int(args.communication_k_steps) != int(resolved_label_horizon):
            parser.error(
                "strict Communication sidecar horizon must equal the resolved "
                "--label-execute-repeat/--execute-repeat branch horizon"
            )
    elif args.communication_k_steps is not None:
        parser.error(
            "--communication-k-steps requires --communication-k-step-sidecar"
        )
    if args.comm_fixed_latency_ms is not None and (
        not math.isfinite(float(args.comm_fixed_latency_ms))
        or float(args.comm_fixed_latency_ms) < 0.0
    ):
        parser.error("--comm-fixed-latency-ms must be finite and nonnegative")
    if args.comm_fixed_packet_loss_percent is not None and (
        not math.isfinite(float(args.comm_fixed_packet_loss_percent))
        or not 0.0 <= float(args.comm_fixed_packet_loss_percent) <= 100.0
    ):
        parser.error("--comm-fixed-packet-loss-percent must be finite and within [0, 100]")
    if (
        args.comm_fixed_latency_ms is not None
        or args.comm_fixed_packet_loss_percent is not None
    ):
        _p_kw = realism_environment_kwargs(str(args.realism_profile).strip().lower())
        _eff_sim = bool(_p_kw.get("simulate_comm_delivery", args.simulate_comm_delivery))
        _eff_live = bool(_p_kw.get("live_resource_belief", args.live_resource_belief))
        _eff_map = bool(_p_kw.get("strict_map_delivery", args.strict_map_delivery))
        if not (_eff_sim and _eff_live and _eff_map):
            parser.error(
                "--comm-fixed-latency-ms / --comm-fixed-packet-loss-percent require "
                "effective simulate_comm_delivery, live_resource_belief, and strict_map_delivery"
            )
    if args.four_head_repair_mode == "full_four_head":
        if not args.travel_overhead_sidecar:
            parser.error(
                "full_four_head collection requires the explicit "
                "--travel-overhead-sidecar opt-in"
            )
        if not args.communication_k_step_sidecar:
            parser.error(
                "full_four_head collection requires the explicit "
                "--communication-k-step-sidecar opt-in"
            )
        if not args.track_a_keep_switch:
            parser.error(
                "full_four_head collection requires Track-A paired branches"
            )
    if args.privileged_semantic_tiebreak:
        if not args.require_transition_pocket_sidecar:
            parser.error(
                "--privileged-semantic-tiebreak requires "
                "--require-transition-pocket-sidecar"
            )
        if rank_replay_count < 3:
            parser.error(
                "--privileged-semantic-tiebreak requires at least three "
                "--team-exact-rank-replay-count"
            )
        if args.vision_mode not in {"embedded", "ipc"}:
            parser.error(
                "--privileged-semantic-tiebreak requires embedded or IPC Habitat"
            )
        if not args.visual_ontology_json or not Path(
            args.visual_ontology_json
        ).is_file():
            parser.error(
                "--privileged-semantic-tiebreak requires --visual-ontology-json"
            )
    rollout_noise_replay_count = int(args.rollout_noise_replay_count)
    if rollout_noise_replay_count < 1 or rollout_noise_replay_count == 2:
        parser.error(
            "--rollout-noise-replay-count must be 1 (disabled) or at least 3"
        )
    if not 0.0 < float(args.rollout_noise_alpha) < 1.0:
        parser.error("--rollout-noise-alpha must be strictly between 0 and 1")
    if rollout_noise_replay_count > 1:
        if args.teacher_scoring_mode != "rollout_marginal":
            parser.error(
                "rollout noise replay currently requires "
                "--teacher-scoring-mode rollout_marginal"
            )
        if args.sampling_strategy == "team_choice_teacher":
            parser.error(
                "rollout noise replay targets the conditional-marginal path, "
                "not team_choice_teacher"
            )
    if (
        args.causal_marginal_coverage_labels
        and args.branch_others_policy != "locked"
    ):
        parser.error(
            "--causal-marginal-coverage-labels requires "
            "--branch-others-policy locked"
        )
    if args.track_a_keep_switch:
        if (
            args.sampling_strategy == "team_choice_teacher"
            and not args.team_corrected_exact
        ):
            parser.error(
                "combined Track A + Track B collection requires "
                "--team-corrected-exact"
            )
        if args.branch_others_policy != "locked":
            parser.error(
                "--track-a-keep-switch requires --branch-others-policy locked"
            )
        if not args.inject_locked_target_candidate:
            parser.error(
                "--track-a-keep-switch requires --inject-locked-target-candidate"
            )
        if args.legacy_teacher_switch_penalty:
            parser.error(
                "--track-a-keep-switch forbids legacy score-derived switch labels"
            )
        if float(args.teacher_commitment_bonus) != 0.0:
            parser.error(
                "--track-a-keep-switch forbids legacy teacher commitment score mutation"
            )
        if (
            args.sampling_strategy == "team_choice_teacher"
            and args.label_execute_repeat is not None
            and int(args.label_execute_repeat) != int(args.execute_repeat)
        ):
            parser.error(
                "combined Track A + Track B collection requires identical "
                "--label-execute-repeat and --execute-repeat horizons"
            )
    if args.teacher_scoring_mode == "mpc" and int(args.planner_horizon) <= 0:
        parser.error("--planner-horizon must be positive when --teacher-scoring-mode mpc")
    if args.four_head_repair_mode is not None:
        if not str(args.four_head_repair_continuation).strip():
            parser.error("--four-head-repair-continuation must be non-empty")
        if (
            args.four_head_repair_mode == "head_subset"
            and not str(args.four_head_repair_heads or "").strip()
        ):
            parser.error(
                "--four-head-repair-mode head_subset requires "
                "--four-head-repair-heads"
            )
    return args


def _parse_soc_range(spec) -> tuple[float, float] | None:
    """Parse a '--battery-init-soc-range LO,HI' spec into a validated (lo, hi) tuple.

    Returns None for a None/empty spec (keeps the constant-100% start). Accepts a
    'LO,HI' string or an already-parsed (lo, hi) sequence. Raises ValueError on a
    malformed range or one outside 0<=LO<=HI<=100.
    """
    if spec is None:
        return None
    if isinstance(spec, (tuple, list)):
        if len(spec) != 2:
            raise ValueError(f"battery init soc range expects 2 values, got {spec!r}")
        lo, hi = float(spec[0]), float(spec[1])
    else:
        text = str(spec).strip()
        if not text:
            return None
        parts = text.split(",")
        if len(parts) != 2:
            raise ValueError(f"--battery-init-soc-range expects 'LO,HI', got {spec!r}")
        lo, hi = float(parts[0]), float(parts[1])
    if not (0.0 <= lo <= hi <= 100.0):
        raise ValueError(f"--battery-init-soc-range must satisfy 0<=LO<=HI<=100, got {spec!r}")
    return (lo, hi)


def _load_scene_paths(map_yaml: str | None, scene_list: str | None) -> list[str | None]:
    scenes: list[str | None] = []
    if scene_list:
        lines = Path(scene_list).read_text(encoding="utf-8").splitlines()
        scenes.extend([line.strip() for line in lines if line.strip()])
    if map_yaml:
        scenes.append(map_yaml)
    if not scenes:
        scenes = [None]
    return scenes


def _load_initial_pose_yaml(path: str | Path) -> tuple[float, float, float]:
    """Load one explicitly selected reset pose without mutating scene assets."""

    pose_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(pose_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise ValueError(f"initial pose YAML must contain a mapping: {pose_path}")
    try:
        pose = tuple(float(payload[key]) for key in ("x", "y", "yaw"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"initial pose YAML requires finite x/y/yaw values: {pose_path}"
        ) from exc
    if len(pose) != 3 or not all(np.isfinite(value) for value in pose):
        raise ValueError(f"initial pose YAML requires finite x/y/yaw values: {pose_path}")
    return pose


def _valid_mask_from_env(env, robot_names, num_frontiers) -> torch.Tensor:
    mask = torch.ones((len(robot_names), num_frontiers), dtype=torch.bool)
    env_masks = env.get_action_masks()
    if env_masks is None:
        return mask
    for ridx, rname in enumerate(robot_names):
        row = env_masks.get(rname)
        if row is None:
            continue
        row_t = row if isinstance(row, torch.Tensor) else torch.as_tensor(row)
        width = min(num_frontiers, row_t.numel())
        mask[ridx, :width] = row_t[:width].to(dtype=torch.bool)
        if width < num_frontiers:
            mask[ridx, width:] = False
    return mask


def _has_any_valid_action(valid_mask: torch.Tensor) -> bool:
    """Return whether a decision state has any executable public action."""

    mask = torch.as_tensor(valid_mask, dtype=torch.bool)
    if mask.dim() != 2:
        raise ValueError(
            f"valid action mask must be [N, M], got {tuple(mask.shape)}"
        )
    return bool(mask.any().item())


def _utility_rank_scores(env, robot_name: str, num_frontiers: int) -> list[float] | None:
    """Pre-branch greedy-shaped utility per frontier for one robot.

    normalized cluster size - normalized euclidean distance. Deterministic and
    label-free (labels do not exist yet at candidate-selection time). Returns
    None when the env lacks the needed state so callers fall back to index order.
    """
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    robot_pos = getattr(env, "robot_positions_dict", {}).get(robot_name)
    if not frontiers or robot_pos is None:
        return None
    robot_xy = np.asarray(robot_pos[:2], dtype=np.float32)
    sizes = np.asarray([float(getattr(f, "size", 0.0)) for f in frontiers], dtype=np.float32)
    dists = np.asarray(
        [float(np.linalg.norm(robot_xy - np.asarray([f.centroid.x, f.centroid.y], dtype=np.float32))) for f in frontiers],
        dtype=np.float32,
    )
    size_norm = sizes / max(float(sizes.max()), 1e-6)
    dist_norm = dists / max(float(dists.max()), 1e-6)
    scores = (size_norm - dist_norm).tolist()
    # Pad in case the mask is wider than the current frontier list.
    if len(scores) < num_frontiers:
        scores = scores + [-float("inf")] * (num_frontiers - len(scores))
    return scores


def _select_frontier_indices(
    valid_row: torch.Tensor,
    top_k: int,
    random_k: int,
    rng: random.Random,
    rank_scores: list[float] | None = None,
    *,
    exhaustive: bool = False,
) -> list[int]:
    valid_indices = torch.where(valid_row)[0].tolist()
    if not valid_indices:
        return []
    # Track-A's denominator is the complete deployment action mask.  Sampling
    # only top-k/random-k cells therefore creates structurally missing SWITCH
    # outcomes and makes C_cell_given_lock fail even when every sampled branch
    # succeeds.  The explicit Track-A protocol must enumerate every feasible
    # candidate; ordinary teacher collection retains the historical sampler.
    if exhaustive:
        return sorted(int(index) for index in valid_indices)
    if rank_scores is not None:
        # Highest utility first; stable on ties via the original index order.
        valid_indices = sorted(valid_indices, key=lambda idx: (-rank_scores[idx] if idx < len(rank_scores) else float("inf"), idx))
    top_part = valid_indices[: max(0, int(top_k))]
    remaining = [idx for idx in valid_indices if idx not in top_part]
    if not remaining or random_k <= 0:
        return sorted(set(top_part))
    rand_count = min(int(random_k), len(remaining))
    rand_part = rng.sample(remaining, rand_count)
    return sorted(set(top_part + rand_part))


def _ensure_greedy_nearest(
    indices: list[int],
    env,
    robot_name: str,
    valid_row: torch.Tensor,
) -> list[int]:
    """Force the nearest executable frontier into the candidate list."""
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    if not frontiers:
        return indices
    valid = torch.as_tensor(valid_row, dtype=torch.bool).reshape(-1)
    robot_pos = env.robot_positions_dict.get(robot_name)
    if robot_pos is None:
        return indices
    robot_xy = np.asarray(robot_pos[:2], dtype=np.float32)
    best_idx = -1
    best_d = float("inf")
    for fi, f in enumerate(frontiers):
        if fi >= int(valid.numel()) or not bool(valid[fi].item()):
            continue
        d = float(np.linalg.norm(robot_xy - np.asarray([f.centroid.x, f.centroid.y], dtype=np.float32)))
        if d < best_d:
            best_d = d
            best_idx = fi
    if best_idx >= 0 and best_idx not in indices:
        indices = sorted(set(indices + [best_idx]))
    return indices


def _inject_costutil_base_candidates(
    *,
    env,
    robot_names: Sequence[str],
    valid_mask: torch.Tensor,
    selected_mask: torch.Tensor,
    selected_targets: MutableMapping[
        str, list[tuple[int, tuple[float, float]]]
    ],
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Ensure a costutil-anchored rollout is representable in the label matrix.

    Both rollout teachers compare their projected joint action against the
    costutil_b2 base action.  The base frontier therefore has to be part of
    every active robot row's supervised shortlist; otherwise an anchor win can
    only be encoded as a spurious ``-1`` assignment.
    """

    base_action, _ = _costutil_b2_execution_targets(env, list(robot_names))
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    injected = {str(name): False for name in robot_names}
    for robot_idx, robot_name in enumerate(robot_names):
        target = base_action.get(robot_name)
        if target is None:
            continue
        matched = None
        for frontier_idx, frontier in enumerate(frontiers):
            target_xy = _frontier_centroid_xy(frontier)
            if (
                abs(float(target_xy[0]) - float(target[0])) < 1.0e-6
                and abs(float(target_xy[1]) - float(target[1])) < 1.0e-6
            ):
                matched = (int(frontier_idx), target_xy)
                break
        if matched is None:
            raise RuntimeError(
                f"costutil_b2 target for {robot_name} has no frontier binding"
            )
        frontier_idx, target_xy = matched
        if (
            frontier_idx >= int(valid_mask.shape[1])
            or not bool(valid_mask[robot_idx, frontier_idx])
        ):
            raise RuntimeError(
                f"costutil_b2 target for {robot_name} violates action_mask"
            )
        existing = {
            int(index) for index, _ in selected_targets.get(robot_name, [])
        }
        if frontier_idx not in existing:
            selected_targets.setdefault(robot_name, []).append(
                (frontier_idx, (float(target_xy[0]), float(target_xy[1])))
            )
            selected_targets[robot_name].sort(key=lambda item: int(item[0]))
            injected[str(robot_name)] = True
        selected_mask[robot_idx, frontier_idx] = True
    return base_action, injected


def _audit_exact_path_auc_base_action(
    *,
    corrected_fields: Mapping[str, Any],
    robot_names: Sequence[str],
    selected_targets: Mapping[
        str, Sequence[tuple[int, tuple[float, float]]]
    ],
    locked_targets: Mapping[str, Optional[tuple[float, float]]],
    base_action: Mapping[str, Optional[tuple[float, float]]],
) -> dict[str, Any]:
    """Anchor exact path-AUC search to a label-free feasible baseline.

    ``costutil_b2`` returns ``None`` for an unassigned robot.  The corrected
    exact table, however, gives a robot with an incumbent target a private
    ``KEEP`` cell rather than a private ``NOOP`` cell.  Consequently the raw
    row-wise costutil action is not always a member of the legal joint table.

    Preserve the raw action when it is representable.  Otherwise project it
    into the complete legal action table using only frozen physical-target
    identities, target coordinates and a deterministic column tie-break.  In
    particular, an unassigned costutil row with an incumbent target uses that
    row's KEEP target as its projection reference.  Rollout returns and
    semantic outcomes are deliberately unavailable to the projection key.
    """

    score_valid = torch.as_tensor(
        corrected_fields["score_valid_mask"], dtype=torch.bool
    )
    actions = torch.as_tensor(
        corrected_fields["joint_action_columns"], dtype=torch.long
    )
    returns = torch.as_tensor(
        corrected_fields["joint_returns"], dtype=torch.float64
    )
    components = torch.as_tensor(
        corrected_fields["joint_return_components"], dtype=torch.float64
    )
    component_names = [
        str(value)
        for value in corrected_fields["joint_return_component_names"]
    ]
    active_columns = int(corrected_fields["pair_label_mask"].shape[1])
    semantics = [
        str(value).upper()
        for value in corrected_fields["private_column_semantic"]
    ]
    physical_target_ids = list(
        corrected_fields.get("physical_target_id") or ()
    )
    num_robots = len(robot_names)
    total_columns = int(score_valid.shape[1])
    if tuple(score_valid.shape) != (
        num_robots,
        active_columns + num_robots,
    ):
        raise RuntimeError("exact path-AUC base audit shape contract drifted")
    if actions.dim() != 2 or tuple(actions.shape[1:]) != (num_robots,):
        raise RuntimeError("exact path-AUC action table shape contract drifted")
    if len(semantics) != num_robots or len(physical_target_ids) != total_columns:
        raise RuntimeError("exact path-AUC physical-target contract is incomplete")

    coordinate_tolerance = 1.0e-6

    def _normalize_xy(value: Any, *, label: str) -> tuple[float, float]:
        try:
            xy = (float(value[0]), float(value[1]))
        except (IndexError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{label} must be a finite xy target") from exc
        if not bool(np.isfinite(np.asarray(xy, dtype=np.float64)).all()):
            raise RuntimeError(f"{label} must be a finite xy target")
        return xy

    def _distance(
        left: tuple[float, float], right: tuple[float, float]
    ) -> float:
        return float(np.hypot(left[0] - right[0], left[1] - right[1]))

    # Active columns are shared physical targets.  Reconstruct one coordinate
    # per column from all row-local candidate bindings and fail closed if the
    # supposedly shared column has inconsistent coordinates.
    active_xy_observations: list[list[tuple[float, float]]] = [
        [] for _ in range(active_columns)
    ]
    for robot_name in robot_names:
        for raw_column, raw_xy in selected_targets.get(robot_name, ()):
            column = int(raw_column)
            if not (0 <= column < active_columns):
                raise RuntimeError(
                    "exact path-AUC selected target column is out of range"
                )
            active_xy_observations[column].append(
                _normalize_xy(
                    raw_xy,
                    label=f"selected target {robot_name}/{column}",
                )
            )
    column_xy: list[Optional[tuple[float, float]]] = [None] * total_columns
    for column, observations in enumerate(active_xy_observations):
        if not observations:
            continue
        reference = observations[0]
        if any(
            _distance(reference, observation) > coordinate_tolerance
            for observation in observations[1:]
        ):
            raise RuntimeError(
                "shared exact path-AUC active column has inconsistent coordinates"
            )
        column_xy[column] = reference
    for robot_idx, robot_name in enumerate(robot_names):
        private_column = active_columns + robot_idx
        if semantics[robot_idx] == "KEEP":
            locked = locked_targets.get(robot_name)
            if locked is None:
                raise RuntimeError("KEEP base-audit row has no locked target")
            column_xy[private_column] = _normalize_xy(
                locked,
                label=f"locked target {robot_name}",
            )
        elif semantics[robot_idx] != "NOOP":
            raise RuntimeError("private exact path-AUC semantic must be KEEP|NOOP")

    requested_xy: list[Optional[tuple[float, float]]] = []
    reference_xy: list[Optional[tuple[float, float]]] = []
    reference_ids: list[Optional[str]] = []
    projection_reasons: list[str] = []
    for robot_idx, robot_name in enumerate(robot_names):
        target = base_action.get(robot_name)
        private_column = active_columns + robot_idx
        if target is None:
            requested_xy.append(None)
            if semantics[robot_idx] == "NOOP":
                reference_xy.append(None)
                reference_ids.append(None)
            else:
                # A coordinated assignment leaves surplus robots unassigned,
                # whereas the exact decision state has frozen KEEP semantics.
                # KEEP is the nearest legal continuation reference; selecting
                # it here does not inspect any branch result.
                reference_xy.append(column_xy[private_column])
                private_id = physical_target_ids[private_column]
                if private_id is None:
                    raise RuntimeError("KEEP projection reference has no physical ID")
                reference_ids.append(str(private_id))
                projection_reasons.append(
                    "COSTUTIL_UNASSIGNED_ROW_HAS_KEEP_ONLY"
                )
            continue

        target_xy = _normalize_xy(
            target,
            label=f"costutil base target {robot_name}",
        )
        requested_xy.append(target_xy)
        matching_columns = [
            column
            for column, candidate_xy in enumerate(column_xy)
            if candidate_xy is not None
            and _distance(candidate_xy, target_xy) <= coordinate_tolerance
            and physical_target_ids[column] is not None
        ]
        matching_ids = {
            str(physical_target_ids[column]) for column in matching_columns
        }
        if not matching_ids:
            raise RuntimeError(
                f"costutil base target for {robot_name} has no physical binding"
            )
        if len(matching_ids) != 1:
            raise RuntimeError(
                f"costutil base target for {robot_name} has ambiguous physical binding"
            )
        reference_xy.append(target_xy)
        reference_ids.append(next(iter(matching_ids)))

    nonnull_reference_ids = [
        value for value in reference_ids if value is not None
    ]
    if len(nonnull_reference_ids) != len(set(nonnull_reference_ids)):
        projection_reasons.append("REFERENCE_PHYSICAL_TARGET_CONFLICT")

    def _action_projection_key(
        action: Sequence[int],
    ) -> tuple[int, int, float, tuple[int, ...]]:
        identity_mismatches = 0
        missing_coordinate_count = 0
        coordinate_distance_m = 0.0
        for robot_idx, raw_column in enumerate(action):
            column = int(raw_column)
            selected_id = physical_target_ids[column]
            selected_id = None if selected_id is None else str(selected_id)
            if selected_id != reference_ids[robot_idx]:
                identity_mismatches += 1
            desired_xy = reference_xy[robot_idx]
            selected_xy = column_xy[column]
            if desired_xy is None and selected_xy is None:
                continue
            if desired_xy is None or selected_xy is None:
                missing_coordinate_count += 1
                continue
            coordinate_distance_m += _distance(desired_xy, selected_xy)
        return (
            int(identity_mismatches),
            int(missing_coordinate_count),
            float(coordinate_distance_m),
            tuple(int(value) for value in action),
        )

    exact_reference_support = [
        action_index
        for action_index, action in enumerate(actions.tolist())
        # Frozen physical identity is the exact equivalence authority.  A
        # public frontier centroid may drift relative to an owner-private KEEP
        # coordinate while both columns still denote the same target.
        if _action_projection_key(action)[0] == 0
    ]
    projection_applied = bool(projection_reasons)
    if not projection_applied:
        if len(exact_reference_support) != 1:
            raise RuntimeError(
                "exact path-AUC table must contain the costutil base exactly once"
            )
        base_index = int(exact_reference_support[0])
    else:
        if (
            not exact_reference_support
            and "REFERENCE_PHYSICAL_TARGET_CONFLICT" not in projection_reasons
        ):
            raise RuntimeError(
                "costutil base infeasibility is not explained by the frozen "
                "KEEP/unique-target projection contract"
            )
        base_index = min(
            range(int(actions.shape[0])),
            key=lambda action_index: _action_projection_key(
                actions[action_index].tolist()
            ),
        )

    columns = [int(value) for value in actions[base_index].tolist()]
    base_columns = torch.tensor(columns, dtype=torch.long)
    support = torch.nonzero(
        (actions == base_columns.view(1, -1)).all(dim=1), as_tuple=False
    ).flatten()
    if support.numel() != 1 or int(support[0].item()) != base_index:
        raise RuntimeError(
            "exact path-AUC projected base must occur exactly once"
        )

    row_resolution: list[dict[str, Any]] = []
    projection_rows: list[dict[str, Any]] = []
    for robot_idx, robot_name in enumerate(robot_names):
        column = columns[robot_idx]
        target = requested_xy[robot_idx]
        selected_id_value = physical_target_ids[column]
        selected_id = (
            None if selected_id_value is None else str(selected_id_value)
        )
        selected_xy = column_xy[column]
        private_column = active_columns + robot_idx
        if (
            projection_applied
            and target is None
            and semantics[robot_idx] == "KEEP"
            and column == private_column
        ):
            resolution = "PROJECTED_UNASSIGNED_TO_KEEP"
        elif column < active_columns:
            resolution = (
                "ACTIVE_EXACT_COORDINATE"
                if target is not None
                and selected_xy is not None
                and _distance(target, selected_xy) <= coordinate_tolerance
                else "PROJECTED_TO_NEAREST_UNIQUE_ACTIVE"
            )
        elif semantics[robot_idx] == "NOOP":
            resolution = "NOOP" if target is None else "PROJECTED_TO_NOOP"
        elif (
            target is not None
            and selected_xy is not None
            and _distance(target, selected_xy) <= coordinate_tolerance
        ):
            resolution = "KEEP_EXACT_COORDINATE"
        elif selected_id == reference_ids[robot_idx]:
            resolution = "KEEP_EQUIVALENT_PHYSICAL_TARGET"
        else:
            resolution = "PROJECTED_TO_KEEP"
        row_resolution.append(
            {
                "robot_name": str(robot_name),
                "column": int(column),
                "resolution": resolution,
            }
        )
        projection_rows.append(
            {
                "robot_name": str(robot_name),
                "requested_target_xy": (
                    None if target is None else [float(target[0]), float(target[1])]
                ),
                "reference_target_xy": (
                    None
                    if reference_xy[robot_idx] is None
                    else [
                        float(reference_xy[robot_idx][0]),
                        float(reference_xy[robot_idx][1]),
                    ]
                ),
                "reference_physical_target_id": reference_ids[robot_idx],
                "projected_column": int(column),
                "projected_target_xy": (
                    None
                    if selected_xy is None
                    else [float(selected_xy[0]), float(selected_xy[1])]
                ),
                "projected_physical_target_id": selected_id,
                "physical_id_match": bool(
                    selected_id == reference_ids[robot_idx]
                ),
            }
        )

    projection_key = _action_projection_key(columns)
    best_index = int(corrected_fields["canonical_best_action_index"])
    if float(returns[best_index]) + 1.0e-9 < float(returns[base_index]):
        raise RuntimeError("exact path-AUC best return is below its base action")
    component_index = {
        name: index for index, name in enumerate(component_names)
    }
    return {
        "base_action_columns": columns,
        "base_action_index": base_index,
        "best_action_index": best_index,
        "base_score": float(returns[base_index]),
        "best_score": float(returns[best_index]),
        "base_path_m": float(
            components[base_index, component_index["team_path_m"]]
        ),
        "best_path_m": float(
            components[best_index, component_index["team_path_m"]]
        ),
        "base_final_coverage": float(
            components[
                base_index, component_index["final_union_coverage"]
            ]
        ),
        "best_final_coverage": float(
            components[
                best_index, component_index["final_union_coverage"]
            ]
        ),
        "base_action_row_resolution": row_resolution,
        "base_action_equivalence_contract": (
            "exact_coordinate_or_frozen_physical_target_id_or_"
            "feasible_unique_target_projection_v1"
        ),
        "base_action_resolution": (
            "FEASIBLE_UNIQUE_TARGET_PROJECTION"
            if projection_applied
            else "EXACT_COSTUTIL_B2_ACTION"
        ),
        "base_action_projection_applied": bool(projection_applied),
        "base_action_projection_provenance": (
            {
                "schema": "feasible_unique_target_projection.v1",
                "trigger_reasons": sorted(set(projection_reasons)),
                "candidate_scope": "complete_legal_exact_joint_action_table",
                "objective_order": [
                    "physical_target_identity_mismatch_count",
                    "missing_target_coordinate_count",
                    "summed_target_coordinate_distance_m",
                    "lexicographic_action_columns",
                ],
                "selected_objective": {
                    "physical_target_identity_mismatch_count": int(
                        projection_key[0]
                    ),
                    "missing_target_coordinate_count": int(projection_key[1]),
                    "summed_target_coordinate_distance_m": float(
                        projection_key[2]
                    ),
                },
                "rows": projection_rows,
                "projected_action_columns": columns,
                "projected_physical_target_ids": [
                    physical_target_ids[column] for column in columns
                ],
                "rollout_return_used": False,
                "semantic_outcome_used": False,
                "deterministic_tie_break": "lexicographic_action_columns",
            }
            if projection_applied
            else None
        ),
        "anchored_to_base": bool(base_index == best_index),
        "guarantee": (
            "exact_best_score_greater_equal_projected_feasible_"
            "costutil_b2_base"
            if projection_applied
            else "exact_best_score_greater_equal_costutil_b2_base"
        ),
    }


def _random_poses(env, rng: random.Random) -> list[tuple[float, float, float]]:
    """Sample random poses within the largest connected component, clustered together."""
    from collections import deque

    gt_map = getattr(env, 'gt_map', None) or getattr(getattr(env, 'visual_env', None), '_gt_map', None)
    if gt_map is None:
        raise AttributeError("Cannot find gt_map on env. Tried env.gt_map and env.visual_env._gt_map")
    grid = np.asarray(gt_map.grid)
    visual_env = getattr(env, "visual_env", None)
    if (
        str(getattr(visual_env, "planner_map_source", "ground_truth"))
        .strip()
        .lower()
        == "belief_free"
    ):
        grid = belief_free_planning_grid(
            grid,
            resolution=float(gt_map.meta.resolution),
            inflation_radius_m=float(
                getattr(visual_env, "planner_inflation_radius_m", 0.0)
            ),
            ground_truth_grid=grid,
        )

    # Find largest connected component of free cells
    h, w = grid.shape
    visited = np.zeros((h, w), dtype=bool)
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    best_component = None
    best_size = 0

    for gy in range(h):
        for gx in range(w):
            if grid[gy, gx] != 0 or visited[gy, gx]:
                continue
            component = []
            queue = deque([(gy, gx)])
            visited[gy, gx] = True
            while queue:
                cy, cx = queue.popleft()
                component.append((cy, cx))
                for dy, dx in directions:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and grid[ny, nx] == 0:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
            if len(component) > best_size:
                best_size = len(component)
                best_component = component

    if best_component is None:
        # Fallback to original random sampling
        poses: list[tuple[float, float, float]] = []
        for _ in env.robot_names:
            x = rng.uniform(env.x_min, env.x_max)
            y = rng.uniform(env.y_min, env.y_max)
            yaw = rng.uniform(-3.1415926, 3.1415926)
            poses.append((x, y, yaw))
        return poses

    # Sample clustered poses within the largest component
    component_arr = np.array(best_component)
    # Pick a random center from the component
    # (stdlib random.randint is inclusive of the upper bound -> randrange)
    center_idx = rng.randrange(len(component_arr))
    center_gy, center_gx = component_arr[center_idx]
    center_x, center_y = gt_map.grid_to_world(int(center_gx), int(center_gy))

    # Sample poses near the center
    cluster_radius = 3.0  # meters
    min_spacing = 0.5  # meters
    poses: list[tuple[float, float, float]] = []

    for _ in env.robot_names:
        for _attempt in range(100):
            # Random offset within cluster radius
            angle = rng.uniform(-3.1415926, 3.1415926)
            dist = rng.uniform(0, cluster_radius)
            x = center_x + dist * np.cos(angle)
            y = center_y + dist * np.sin(angle)
            yaw = rng.uniform(-3.1415926, 3.1415926)

            # Check if pose is on a free cell in the largest component
            gx, gy = gt_map.world_to_grid(x, y)
            if 0 <= gx < w and 0 <= gy < h and grid[gy, gx] == 0:
                # Check distance from other poses
                too_close = False
                for px, py, _ in poses:
                    if np.sqrt((x - px)**2 + (y - py)**2) < min_spacing:
                        too_close = True
                        break
                if not too_close:
                    poses.append((x, y, yaw))
                    break
        else:
            # Fallback: just add the center
            poses.append((center_x, center_y, rng.uniform(-3.1415926, 3.1415926)))

    return poses


def _costutil_b2_execution_targets(
    env: Any,
    robot_names: Sequence[str],
) -> tuple[
    Dict[str, Optional[Tuple[float, float]]],
    Dict[str, Dict[str, Any]],
]:
    """Advance collection on the exact non-privileged costutil_b2 policy."""

    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    target_map: Dict[str, Optional[Tuple[float, float]]] = {
        str(name): None for name in robot_names
    }
    metadata: Dict[str, Dict[str, Any]] = {}
    if not frontiers:
        return target_map, metadata

    num_robots = len(robot_names)
    num_frontiers = len(frontiers)
    valid = np.ones((num_robots, num_frontiers), dtype=bool)
    action_masks = env.get_action_masks()
    if action_masks:
        for robot_index, robot_name in enumerate(robot_names):
            row = action_masks.get(robot_name)
            if row is None:
                continue
            values = np.asarray(
                row.detach().cpu() if hasattr(row, "detach") else row,
                dtype=bool,
            ).reshape(-1)
            width = min(num_frontiers, int(values.size))
            valid[robot_index, :width] = values[:width]
            if width < num_frontiers:
                valid[robot_index, width:] = False

    robot_xy = np.asarray(
        [
            np.asarray(env.robot_positions_dict[name], dtype=np.float64)[:2]
            for name in robot_names
        ],
        dtype=np.float64,
    )
    frontier_xy = np.asarray(
        [
            [float(frontier.centroid.x), float(frontier.centroid.y)]
            for frontier in frontiers
        ],
        dtype=np.float64,
    )
    sizes = np.asarray(
        [max(float(getattr(frontier, "size", 0.0)), 0.0) for frontier in frontiers],
        dtype=np.float64,
    )
    frontier_utility = (
        sizes / float(sizes.max())
        if sizes.size and float(sizes.max()) > 0.0
        else np.ones(num_frontiers, dtype=np.float64)
    )
    raw_distances = np.linalg.norm(
        robot_xy[:, None, :] - frontier_xy[None, :, :], axis=2
    )
    normalized_distances = np.asarray(
        [
            [env.normalize_distance(float(value)) for value in row]
            for row in raw_distances
        ],
        dtype=np.float64,
    )
    assignment = costutil_assignment(
        robot_xy,
        frontier_xy,
        frontier_utility,
        valid,
        beta=2.0,
        visibility_radius_m=3.0,
        distance_matrix=normalized_distances,
    )
    for robot_index, robot_name in enumerate(robot_names):
        frontier_index = assignment.get(robot_index)
        if frontier_index is not None:
            target_map[str(robot_name)] = tuple(
                float(value) for value in frontier_xy[int(frontier_index)]
            )
        metadata[str(robot_name)] = {
            "chosen_frontier_index": (
                -1 if frontier_index is None else int(frontier_index)
            ),
            "chosen_target_xy": (
                None
                if frontier_index is None
                else [float(value) for value in frontier_xy[int(frontier_index)]]
            ),
            "candidate_count": int(valid[robot_index].sum()),
            "policy": "costutil_b2",
            "beta": 2.0,
            "visibility_radius_m": 3.0,
            "ground_truth_used": False,
        }
    return target_map, metadata


def _hungarian_rule_execution_targets(env: Any, robot_names: Sequence[str]):
    """vis_v1 driver: the deployment hungarian_rule baseline (utility - 1.0 * distance,
    centralized Hungarian; same inputs as costutil_b2, no ground truth)."""
    from scipy.optimize import linear_sum_assignment as _lsa
    from graph_scorer.inference.classical_baselines import hungarian_rule_scores

    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    target_map: Dict[str, Optional[Tuple[float, float]]] = {str(n): None for n in robot_names}
    metadata: Dict[str, Dict[str, Any]] = {}
    if not frontiers:
        return target_map, metadata
    n, m = len(robot_names), len(frontiers)
    valid = np.ones((n, m), dtype=bool)
    masks = env.get_action_masks()
    if masks:
        for i, name in enumerate(robot_names):
            row = masks.get(name)
            if row is None:
                continue
            vals = np.asarray(row.detach().cpu() if hasattr(row, "detach") else row, dtype=bool).reshape(-1)
            k = min(m, int(vals.size)); valid[i, :k] = vals[:k]; valid[i, k:] = False
    rxy = np.asarray([np.asarray(env.robot_positions_dict[nm], float)[:2] for nm in robot_names])
    fxy = np.asarray([[float(f.centroid.x), float(f.centroid.y)] for f in frontiers])
    sizes = np.asarray([max(float(getattr(f, "size", 0.0)), 0.0) for f in frontiers])
    util = sizes / float(sizes.max()) if sizes.size and float(sizes.max()) > 0 else np.ones(m)
    dist = np.asarray([[env.normalize_distance(float(v)) for v in row] for row in np.linalg.norm(rxy[:, None] - fxy[None], axis=2)])
    scores = np.asarray(hungarian_rule_scores(rxy, fxy, util, valid, beta=1.0, distance_matrix=dist), float)
    cost = np.where(valid, -scores, 1e9)
    rows, cols = _lsa(cost)
    choice = {int(r): int(c) for r, c in zip(rows, cols) if valid[r, c]}
    for i in range(n):
        if i not in choice and valid[i].any():
            choice[i] = int(np.argmax(np.where(valid[i], scores[i], -np.inf)))
    for i, name in enumerate(robot_names):
        j = choice.get(i)
        if j is not None:
            target_map[str(name)] = (float(fxy[j, 0]), float(fxy[j, 1]))
        metadata[str(name)] = {"chosen_frontier_index": -1 if j is None else int(j), "policy": "hungarian_rule",
                               "beta": 1.0, "ground_truth_used": False}
    return target_map, metadata


def _env_step_with_mode(env, target_map: Dict[str, Any], mode: str, step_seconds: float, rollout_distance_m: float):
    if mode == "fixed_astar_distance":
        packet = env.teleport_targets(target_map)
        return packet
    _ = step_seconds
    _ = rollout_distance_m
    return env.step_targets(target_map)


def _resolve_scene_glb_from_map(map_yaml: str | None, cli_scene_glb: str | None, data_path: str | None) -> str | None:
    if not map_yaml:
        return cli_scene_glb

    sim_cfg_path = Path(map_yaml).parent / "sim_config.yaml"
    resolved: str | None = None
    if sim_cfg_path.exists():
        try:
            payload = yaml.safe_load(sim_cfg_path.read_text(encoding="utf-8")) or {}
        except Exception:
            payload = {}
        for key in ("scene_glb", "scene", "scene_path", "glb_path"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                resolved = value.strip()
                break

    # Map bundles are routinely copied between machines while sim_config.yaml
    # keeps the creator's absolute path.  Never hand that stale path to
    # Habitat.  Re-resolve the same scene tag under the explicitly supplied
    # dataset root, preferring the renderable basis mesh over semantic assets.
    resolved_path = None if resolved is None else Path(resolved).expanduser()
    if resolved_path is not None and not resolved_path.is_file():
        resolved_path = None
    if resolved_path is None:
        map_name = Path(map_yaml).parent.name
        hm3d_tag = map_name.split("_")[-2] if "_" in map_name else map_name
        root = Path(data_path).expanduser() if data_path else Path("data")
        candidates = [
            path
            for path in sorted(root.glob(f"**/*{hm3d_tag}*/*.glb"))
            if path.is_file() and not path.name.endswith(".semantic.glb")
        ]
        basis = [path for path in candidates if path.name.endswith(".basis.glb")]
        if basis:
            resolved_path = basis[0]
        elif candidates:
            resolved_path = candidates[0]

    cli_path = None if cli_scene_glb is None else Path(cli_scene_glb).expanduser()
    if cli_path is not None and not cli_path.is_file():
        raise FileNotFoundError(f"explicit scene_glb does not exist: {cli_path}")
    if (
        cli_path is not None
        and resolved_path is not None
        and cli_path.resolve() != resolved_path.resolve()
    ):
        raise ValueError(
            f"scene_glb mismatch with map source: map={map_yaml}, cli_scene_glb={cli_scene_glb}, resolved_scene_glb={resolved}"
        )
    selected = cli_path or resolved_path
    if selected is None:
        raise FileNotFoundError(
            "could not resolve the Habitat scene for map bundle "
            f"{map_yaml!r} beneath data_path={data_path!r}"
        )
    return str(selected.resolve())


def _world_to_grid(xy, ox, oy, res, scale):
    gx = int((float(xy[0]) - ox) / res) * scale
    gy = int((float(xy[1]) - oy) / res) * scale
    return gx, gy


def _draw_eval_frame(snapshot: dict, robot_names: list, target_xy: tuple, eval_robot: str, phase: str, meta_str: str = ""):
    """Draw map with robot positions, A* path, target, and frontiers."""
    if not (_os.environ.get("DISPLAY") or _os.environ.get("WAYLAND_DISPLAY")):
        return
    try:
        import cv2
    except ImportError:
        return
    occ = snapshot.get("global_map")
    if occ is None:
        return
    ox = float(snapshot.get("_ox", -20))
    oy = float(snapshot.get("_oy", -20))
    res = float(snapshot.get("_res", 0.05))
    scale = 4

    # Resize occ to expected shape if needed
    if occ.ndim == 2:
        h, w = occ.shape
    else:
        return
    base_img = np.zeros((h, w, 3), dtype=np.uint8)
    base_img[occ == 0] = [255, 255, 255]
    base_img[occ == 1] = [100, 100, 100]
    base_img[occ == -1] = [0, 0, 0]
    img = np.repeat(np.repeat(base_img, scale, axis=0), scale, axis=1)
    img_h, img_w = img.shape[:2]

    # Draw all frontiers as small blue circles
    frontiers = snapshot.get("selected_frontiers", [])
    for f in frontiers:
        fc = f.get("centroid", (0, 0, 0))
        px, py = _world_to_grid(fc, ox, oy, res, scale)
        if 0 <= px < img_w and 0 <= py < img_h:
            cv2.circle(img, (px, py), 4, (255, 100, 0), -1)

    # Draw A* planned paths
    plans = snapshot.get("robot_last_plans", {})
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
    for idx, name in enumerate(robot_names):
        plan = plans.get(name)
        if plan is not None and len(plan) >= 2:
            color = colors[idx % len(colors)]
            pts = [_world_to_grid(p, ox, oy, res, scale) for p in plan]
            for k in range(len(pts) - 1):
                cv2.line(img, pts[k], pts[k + 1], color, 2)

    # Draw robot positions
    robot_pos = snapshot.get("robot_positions", {})
    for idx, name in enumerate(robot_names):
        pos = robot_pos.get(name)
        if pos is None:
            continue
        px, py = _world_to_grid(pos, ox, oy, res, scale)
        if 0 <= px < img_w and 0 <= py < img_h:
            color = colors[idx % len(colors)]
            radius = 10 if name == eval_robot else 6
            cv2.circle(img, (px, py), radius, color, -1)
            cv2.putText(img, name[-1:], (px + 8, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Draw target frontier as yellow star
    if target_xy:
        tx, ty = _world_to_grid(target_xy, ox, oy, res, scale)
        if 0 <= tx < img_w and 0 <= ty < img_h:
            cv2.drawMarker(img, (tx, ty), (0, 255, 255), cv2.MARKER_STAR, 24, 3)

    # Draw meta text
    cv2.putText(img, f"{phase} | {meta_str}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    try:
        cv2.imshow("Candidate Evaluation", img)
        cv2.waitKey(1)
    except cv2.error:
        return


def _to_jsonable(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.float32, np.float64)):
        return float(value)
    if isinstance(value, (np.int32, np.int64)):
        return int(value)
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def _state_signature(env, robot_names: Sequence[str]) -> dict[str, Any]:
    snap = env.get_visualization_state()
    selected = list(getattr(env, "selected_frontiers", []))
    delayed = getattr(env, "_delayed_frontiers", {}) or {}
    short_term = getattr(env, "short_term_memories", {}) or {}
    server_map = getattr(env, "server_global_map", None)
    return {
        "coverage": round(float(snap.get("coverage_rate", 0.0)), 6),
        "frontier_count": int(len(selected)),
        "frontier_ids": [int(getattr(f, "id", -1)) for f in selected[:8]],
        "frontier_xy": [
            [round(float(getattr(f.centroid, "x", 0.0)), 3), round(float(getattr(f.centroid, "y", 0.0)), 3)]
            for f in selected[:4]
        ],
        "robot_xy": {
            name: None
            if snap.get("robot_positions", {}).get(name) is None
            else [
                round(float(snap["robot_positions"][name][0]), 3),
                round(float(snap["robot_positions"][name][1]), 3),
            ]
            for name in robot_names
        },
        "last_goals": {
            name: None
            if getattr(env, "last_goal_positions", {}).get(name) is None
            else [
                round(float(getattr(env, "last_goal_positions")[name][0]), 3),
                round(float(getattr(env, "last_goal_positions")[name][1]), 3),
            ]
            for name in robot_names
        },
        "short_mem_len": {
            name: int(len(short_term[name].get_memory()[0])) if name in short_term else 0
            for name in robot_names
        },
        "delayed_frontier_count": {
            name: int(len(delayed.get(name, [])))
            for name in robot_names
        },
        "server_known_cells": None
        if server_map is None
        else int((np.asarray(server_map) != -1).sum()),
    }


def _snapshot_with_eval_target(snapshot: dict, robot_names: list[str], robot_name: str, target_xy: tuple[float, float]) -> dict:
    """Return a live-window snapshot with the evaluated target drawn as that robot's goal."""
    augmented = dict(snapshot)
    augmented["robot_names"] = list(augmented.get("robot_names") or robot_names)
    last_goal_positions = dict(augmented.get("last_goal_positions", {}) or {})
    last_goal_positions[str(robot_name)] = [float(target_xy[0]), float(target_xy[1])]
    augmented["last_goal_positions"] = last_goal_positions
    return augmented


def _make_astar_distance_fn(env):
    """Create an A* distance function from the env's ground truth map."""
    gt_map = getattr(env, 'visual_env', None)
    if gt_map is None:
        return None
    gt = getattr(gt_map, '_gt_map', None)
    if gt is None:
        return None
    grid = getattr(gt, 'grid', None)
    resolution = float(getattr(gt, 'meta', None).resolution if getattr(gt, 'meta', None) else 0.05)
    if grid is None:
        return None

    def astar_distance(from_xy: Tuple[float, float], to_xy: Tuple[float, float]) -> Optional[float]:
        try:
            gx0, gy0 = gt_map.world_to_grid(float(from_xy[0]), float(from_xy[1]))
            gx1, gy1 = gt_map.world_to_grid(float(to_xy[0]), float(to_xy[1]))
            result = fast_astar_on_grid(grid, (gx0, gy0), (gx1, gy1), resolution)
            if result is not None:
                return float(result.length_m)
        except Exception:
            pass
        return None

    return astar_distance


def _belief_astar_distance_matrix(
    env,
    robot_names: Sequence[str],
    num_frontiers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decision-time A* distances on the server-belief occupancy grid.

    This is the authoritative non-learning travel-cost prediction.  It uses
    delivered server poses/map content only; branch true maps and after-state
    execution outcomes are intentionally inaccessible.  Failed plans receive
    an Euclidean fallback value but a false measurement mask, so Gate A cannot
    silently grade the fallback as belief A*.
    """

    return belief_astar_distance_matrix(env, robot_names, num_frontiers)


def _decision_comm_rule_matrices(
    env,
    robot_names: Sequence[str],
    num_frontiers: int,
    belief_astar_distance_m: torch.Tensor,
    *,
    execution_horizon_m: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Candidate post-action distance-to-base and analytic comm risk.

    The QoS model uses ``0.5 * distance_factor + 0.5 * obstacle_factor``.
    Decision-time delivered QoS supplies the current combined risk; current
    server-pose distance lets the rule infer the latent obstacle factor.  The
    candidate endpoint is a conservative straight-line projection whose
    progress fraction is determined by belief A* distance and the fixed
    execution budget.  All inputs are available before branch execution.
    """

    return decision_comm_rule_matrices(
        env,
        robot_names,
        num_frontiers,
        belief_astar_distance_m,
        execution_horizon_m=execution_horizon_m,
    )


def _frontier_centroid_xy(frontier: Any) -> tuple[float, float]:
    centroid = frontier.get("centroid", (0.0, 0.0, 0.0)) if isinstance(frontier, dict) else getattr(frontier, "centroid", (0.0, 0.0, 0.0))
    x = getattr(centroid, "x", None)
    y = getattr(centroid, "y", None)
    if x is not None and y is not None:
        return float(x), float(y)
    return float(centroid[0]), float(centroid[1])


def _frontier_info_gain(frontier: Any) -> float:
    if isinstance(frontier, dict):
        return float(frontier.get("info_gain", 0.0) or 0.0)
    return float(getattr(frontier, "info_gain", 0.0) or 0.0)


def _centroid_matches(xy: tuple[float, float], others: Sequence[tuple[float, float]], tolerance: float) -> bool:
    tol = float(max(tolerance, 1.0e-6))
    for ox, oy in others:
        if ((float(xy[0]) - float(ox)) ** 2 + (float(xy[1]) - float(oy)) ** 2) ** 0.5 <= tol:
            return True
    return False


def _pairwise_frontier_utility(snapshot: Dict[str, Any], robot_name: str, frontier_xy: tuple[float, float], frontier_info_gain: float, astar_distance_fn=None) -> float:
    robot_pos = snapshot.get("robot_positions", {}).get(robot_name)
    if robot_pos is None:
        return 0.0
    if astar_distance_fn is not None:
        dist = astar_distance_fn((float(robot_pos[0]), float(robot_pos[1])), frontier_xy)
    else:
        dist = None
    if dist is None:
        dist = ((float(robot_pos[0]) - float(frontier_xy[0])) ** 2 + (float(robot_pos[1]) - float(frontier_xy[1])) ** 2) ** 0.5
    return float(frontier_info_gain) / float(1.0 + max(float(dist), 0.0))


def _history_locked_targets(
    history_data: dict[str, Any],
    robot_names: Sequence[str],
) -> tuple[dict[str, tuple[float, float] | None], dict[str, int], dict[str, bool]]:
    target_xy = history_data.get("history_target_xy")
    target_present = history_data.get("history_target_present")
    target_changed = history_data.get("history_target_changed")
    history_mask = history_data.get("history_mask")
    locked_targets: dict[str, tuple[float, float] | None] = {}
    steps_since_last_switch: dict[str, int] = {}
    locked_target_valid: dict[str, bool] = {}
    if target_xy is None or target_present is None or history_mask is None:
        for robot_name in robot_names:
            locked_targets[robot_name] = None
            steps_since_last_switch[robot_name] = 0
            locked_target_valid[robot_name] = False
        return locked_targets, steps_since_last_switch, locked_target_valid

    target_xy = torch.as_tensor(target_xy)
    target_present = torch.as_tensor(target_present).to(dtype=torch.bool)
    history_mask = torch.as_tensor(history_mask).to(dtype=torch.bool)
    target_changed = None if target_changed is None else torch.as_tensor(target_changed).to(dtype=torch.bool)

    for robot_idx, robot_name in enumerate(robot_names):
        valid_steps = torch.where(history_mask[robot_idx])[0]
        if valid_steps.numel() == 0:
            locked_targets[robot_name] = None
            steps_since_last_switch[robot_name] = 0
            locked_target_valid[robot_name] = False
            continue
        last_idx = int(valid_steps[-1].item())
        present = bool(target_present[robot_idx, last_idx].item())
        xy = target_xy[robot_idx, last_idx].tolist()
        locked_targets[robot_name] = (float(xy[0]), float(xy[1])) if present else None
        locked_target_valid[robot_name] = present
        since = 0
        if target_changed is not None:
            switched_positions = torch.where(target_changed[robot_idx, valid_steps])[0]
            if switched_positions.numel() > 0:
                last_switch_pos = int(switched_positions[-1].item())
                since = int(valid_steps.numel() - 1 - last_switch_pos)
            else:
                since = int(valid_steps.numel() - 1)
        steps_since_last_switch[robot_name] = max(0, since)
    return locked_targets, steps_since_last_switch, locked_target_valid


def _match_locked_frontier_index(
    locked_xy: tuple[float, float] | None,
    candidates: Sequence[tuple[int, tuple[float, float]]],
    *,
    tol: float,
) -> int | None:
    if locked_xy is None:
        return None
    lx, ly = float(locked_xy[0]), float(locked_xy[1])
    best_idx: int | None = None
    best_d: float | None = None
    for frontier_idx, target_xy in candidates:
        cx, cy = float(target_xy[0]), float(target_xy[1])
        d = ((lx - cx) ** 2 + (ly - cy) ** 2) ** 0.5
        if d <= tol and (best_d is None or d < best_d):
            best_d = d
            best_idx = int(frontier_idx)
    return best_idx


def _bind_locked_physical_target_ids(
    *,
    robot_names: Sequence[str],
    locked_targets: Mapping[str, tuple[float, float] | None],
    active_target_xys: Sequence[tuple[float, float]],
    active_physical_target_ids: Sequence[str],
    tol: float,
) -> dict[str, Optional[str]]:
    """Bind historical locks to current frontier IDs without many-to-one aliases.

    Frontier reclustering can put two distinct historical lock coordinates
    within ``tol`` of the same current centroid.  Matching each lock
    independently then aliases two private KEEP columns to one physical ID,
    which violates the corrected exact-action contract.  A global bipartite
    assignment maximizes the number of legal lock/frontier matches before
    minimizing their total distance.  Locks left unmatched retain their
    canonical coordinate ID and therefore remain distinct when the historical
    physical targets are distinct.
    """

    names = [str(name) for name in robot_names]
    if len(names) != len(set(names)):
        raise ValueError("robot_names must be unique for locked-target binding")
    target_xys = [
        (float(target_xy[0]), float(target_xy[1]))
        for target_xy in active_target_xys
    ]
    target_ids = [str(value) for value in active_physical_target_ids]
    if len(target_xys) != len(target_ids):
        raise ValueError(
            "active_target_xys and active_physical_target_ids must have equal length"
        )
    tolerance = float(tol)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("locked-target binding tolerance must be finite and >= 0")
    if target_xys and not np.isfinite(np.asarray(target_xys)).all():
        raise ValueError("active target coordinates must be finite")

    distances = np.zeros((len(names), len(target_xys)), dtype=np.float64)
    valid = np.zeros_like(distances, dtype=bool)
    canonical_lock_ids: dict[str, Optional[str]] = {}
    for robot_idx, robot_name in enumerate(names):
        locked_xy = locked_targets.get(robot_name)
        if locked_xy is None:
            canonical_lock_ids[robot_name] = None
            continue
        lx, ly = float(locked_xy[0]), float(locked_xy[1])
        if not np.isfinite([lx, ly]).all():
            raise ValueError("locked target coordinates must be finite")
        canonical_lock_ids[robot_name] = f"xy:{lx:.6f}:{ly:.6f}"
        for column, (cx, cy) in enumerate(target_xys):
            distance = float(((lx - cx) ** 2 + (ly - cy) ** 2) ** 0.5)
            distances[robot_idx, column] = distance
            valid[robot_idx, column] = distance <= tolerance

    # Corrected exact collection is a small-N path (the frozen formal contract
    # is 2R), so enumerate partial injections directly.  This makes all three
    # objectives explicit and version-independent: maximum cardinality, then
    # minimum total distance at a 1e-12 key, then the lexicographically smallest
    # column vector in frozen robot order (unmatched uses sentinel M).
    column_count = len(target_xys)
    assignment_vector = [column_count] * len(names)
    best_key: Optional[tuple[int, float, tuple[int, ...]]] = None
    best_vector: Optional[tuple[int, ...]] = None

    def visit(robot_idx: int, used_columns: set[int], total_distance: float) -> None:
        nonlocal best_key, best_vector
        if robot_idx == len(names):
            vector = tuple(int(value) for value in assignment_vector)
            matched_count = sum(value < column_count for value in vector)
            key = (-matched_count, round(float(total_distance), 12), vector)
            if best_key is None or key < best_key:
                best_key = key
                best_vector = vector
            return

        # Try real columns in index order; the final key, not traversal order,
        # remains the authority for ties.
        for column in range(column_count):
            if column in used_columns or not bool(valid[robot_idx, column]):
                continue
            assignment_vector[robot_idx] = column
            used_columns.add(column)
            visit(
                robot_idx + 1,
                used_columns,
                total_distance + float(distances[robot_idx, column]),
            )
            used_columns.remove(column)
        assignment_vector[robot_idx] = column_count
        visit(robot_idx + 1, used_columns, total_distance)

    visit(0, set(), 0.0)
    assert best_vector is not None
    assignments = {
        robot_idx: column
        for robot_idx, column in enumerate(best_vector)
        if column < column_count
    }
    return {
        robot_name: (
            target_ids[int(assignments[robot_idx])]
            if robot_idx in assignments
            else canonical_lock_ids[robot_name]
        )
        for robot_idx, robot_name in enumerate(names)
    }


def _ensure_locked_target_candidate(
    *,
    robot_name: str,
    selected_targets: dict[str, list[tuple[int, tuple[float, float]]]],
    selected_mask: torch.Tensor,
    valid_row: torch.Tensor,
    locked_targets: Mapping[str, tuple[float, float] | None],
    frontier_candidates: Sequence[Any],
    robot_idx: int,
    tol: float,
) -> bool:
    locked_xy = locked_targets.get(robot_name)
    if locked_xy is None:
        return False
    existing = selected_targets.get(robot_name, [])
    if _match_locked_frontier_index(locked_xy, existing, tol=tol) is not None:
        return False
    best_idx: int | None = None
    best_xy: tuple[float, float] | None = None
    best_d: float | None = None
    lx, ly = float(locked_xy[0]), float(locked_xy[1])
    for frontier_idx, frontier in enumerate(frontier_candidates):
        if frontier_idx >= int(valid_row.numel()) or not bool(valid_row[frontier_idx].item()):
            continue
        target_xy = _frontier_centroid_xy(frontier)
        d = ((lx - target_xy[0]) ** 2 + (ly - target_xy[1]) ** 2) ** 0.5
        if d <= tol and (best_d is None or d < best_d):
            best_d = d
            best_idx = int(frontier_idx)
            best_xy = target_xy
    if best_idx is None or best_xy is None:
        return False
    selected_mask[robot_idx, best_idx] = True
    selected_targets.setdefault(robot_name, []).append((best_idx, best_xy))
    selected_targets[robot_name].sort(key=lambda item: item[0])
    return True


def _locked_target_candidate_status(
    *,
    robot_name: str,
    selected_targets: Mapping[str, Sequence[tuple[int, tuple[float, float]]]],
    valid_row: torch.Tensor,
    locked_targets: Mapping[str, tuple[float, float] | None],
    frontier_candidates: Sequence[Any],
    tol: float,
) -> tuple[bool, bool]:
    """Return whether a current lock is available and present in labels.

    A historical target can legitimately disappear after its frontier is
    explored or reclustered.  That state is not an injection failure.  The
    candidate gate must therefore measure selected/available, not
    available/all historical locks.
    """

    locked_xy = locked_targets.get(robot_name)
    if locked_xy is None:
        return False, False
    valid_candidates: list[tuple[int, tuple[float, float]]] = []
    for frontier_idx, frontier in enumerate(frontier_candidates):
        if frontier_idx >= int(valid_row.numel()) or not bool(valid_row[frontier_idx].item()):
            continue
        valid_candidates.append((frontier_idx, _frontier_centroid_xy(frontier)))
    available = _match_locked_frontier_index(locked_xy, valid_candidates, tol=tol) is not None
    selected = (
        _match_locked_frontier_index(
            locked_xy,
            selected_targets.get(robot_name, []),
            tol=tol,
        )
        is not None
    )
    return available, selected


def _build_switch_regret_labels_from_scores(
    *,
    teacher_scores: torch.Tensor,
    label_mask: torch.Tensor,
    robot_names: Sequence[str],
    selected_targets: Mapping[str, Sequence[tuple[int, tuple[float, float]]]],
    locked_targets: Mapping[str, tuple[float, float] | None],
    switch_replan_cost: float,
    switch_margin: float,
    switch_match_tolerance_m: float,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    num_robots, num_frontiers = teacher_scores.shape
    same = torch.zeros((num_robots, num_frontiers), dtype=torch.float32)
    required = torch.zeros((num_robots, num_frontiers), dtype=torch.float32)
    switch_value = torch.zeros((num_robots, num_frontiers), dtype=torch.float32)
    switch_regret = torch.zeros((num_robots, num_frontiers), dtype=torch.float32)
    keep_value_i = torch.zeros((num_robots,), dtype=torch.float32)
    locked_valid_i = torch.zeros((num_robots,), dtype=torch.bool)
    usable_mask = torch.zeros((num_robots, num_frontiers), dtype=torch.bool)

    for robot_idx, robot_name in enumerate(robot_names):
        locked_col = _match_locked_frontier_index(
            locked_targets.get(robot_name),
            selected_targets.get(robot_name, []),
            tol=float(switch_match_tolerance_m),
        )
        valid = (
            locked_col is not None
            and 0 <= int(locked_col) < num_frontiers
            and bool(label_mask[robot_idx, int(locked_col)])
            and float(teacher_scores[robot_idx, int(locked_col)].item()) > -1e8
        )
        locked_valid_i[robot_idx] = bool(valid)
        if not valid:
            continue
        keep = float(teacher_scores[robot_idx, int(locked_col)].item())
        keep_value_i[robot_idx] = keep
        for frontier_idx in range(num_frontiers):
            if not bool(label_mask[robot_idx, frontier_idx]):
                continue
            score_ij = float(teacher_scores[robot_idx, frontier_idx].item())
            if score_ij <= -1e8:
                continue
            is_same = frontier_idx == int(locked_col)
            same[robot_idx, frontier_idx] = 1.0 if is_same else 0.0
            required[robot_idx, frontier_idx] = 0.0 if is_same else 1.0
            sv = score_ij - (0.0 if is_same else float(switch_replan_cost))
            switch_value[robot_idx, frontier_idx] = sv
            switch_regret[robot_idx, frontier_idx] = max(0.0, keep + float(switch_margin) - sv)
            usable_mask[robot_idx, frontier_idx] = True

    return {
        "same_as_locked_target_ij": same,
        "switch_required_ij": required,
        "switch_value_ij": switch_value,
        "switch_regret_ij": switch_regret,
        "keep_value_i": keep_value_i,
        "locked_target_valid_i": locked_valid_i,
    }, usable_mask


def _comm_quality_from_agent(agent: Dict[str, Any]) -> float:
    """Communication quality in [0, 1] using the label-side severity formula.

    quality = 1 - max(latency_norm, packet_loss / max_packet_loss, blackout_ratio)
    """
    return float(np.clip(1.0 - _comm_risk_from_agent(agent), 0.0, 1.0))


try:
    from resource_sim.core.comm_qos_model import CommQoSModel as _CommQoSDefaults

    _COMM_BASE_LATENCY_MS = float(_CommQoSDefaults.base_latency_ms)
    _COMM_MAX_LATENCY_MS = float(_CommQoSDefaults.max_latency_ms)
    _COMM_MAX_PACKET_LOSS = float(_CommQoSDefaults.max_packet_loss_rate)
except Exception:  # pragma: no cover - resource_sim always ships with simulation_habitat
    _COMM_BASE_LATENCY_MS, _COMM_MAX_LATENCY_MS, _COMM_MAX_PACKET_LOSS = 8.0, 400.0, 0.45


def _packet_loss_from_agent(agent: Dict[str, Any]) -> float:
    packet_loss = agent.get("comm_packet_loss_rate", None)
    if packet_loss is None:
        packet_loss = float(agent.get("comm_packet_loss", 0.0) or 0.0) / 100.0
    return float(np.clip(float(packet_loss), 0.0, 1.0))


def _strict_comm_observation(agent: Mapping[str, Any], *, source: str) -> tuple[float, float, float, float]:
    """Read one measured QoS observation, rejecting legacy default stubs."""

    latency_key = next(
        (
            key
            for key in ("comm_latency_mean", "comm_latency_ms")
            if key in agent
        ),
        None,
    )
    packet_key = next(
        (
            key
            for key in ("comm_packet_loss_rate", "comm_packet_loss")
            if key in agent
        ),
        None,
    )
    required = {
        "latency": latency_key,
        "packet_loss": packet_key,
        "blackout": "comm_blackout_ratio" if "comm_blackout_ratio" in agent else None,
        "status_freshness": "pose_stale" if "pose_stale" in agent else None,
    }
    missing = [name for name, key in required.items() if key is None]
    if missing:
        raise RuntimeError(
            f"strict Communication observation {source} is missing "
            + ", ".join(missing)
        )
    assert latency_key is not None and packet_key is not None
    latency = float(agent.get(latency_key) or 0.0)
    if not np.isfinite(latency):
        latency = float(_COMM_MAX_LATENCY_MS)
    if packet_key == "comm_packet_loss":
        packet = float(agent.get(packet_key) or 0.0) / 100.0
    else:
        packet = float(agent.get(packet_key) or 0.0)
    blackout = float(agent.get("comm_blackout_ratio") or 0.0)
    fresh = 0.0 if bool(agent.get("pose_stale")) else 1.0
    return (
        float(latency),
        float(np.clip(packet, 0.0, 1.0)),
        float(np.clip(blackout, 0.0, 1.0)),
        float(fresh),
    )


def _comm_risk_from_agent(agent: Dict[str, Any]) -> float:
    """Link severity in [0, 1] after one step.

    Uses latency/loss/blackout instead of bandwidth: CommQoSModel hard-zeroes
    bandwidth beyond max_range_meters, which would collapse the label to a
    constant exactly in the comm-degraded regimes the comm head must rank.
    """
    latency = float(agent.get("comm_latency_mean", 0.0) or 0.0)
    if not np.isfinite(latency):
        return 1.0
    latency_norm = (latency - _COMM_BASE_LATENCY_MS) / max(
        _COMM_MAX_LATENCY_MS - _COMM_BASE_LATENCY_MS, 1.0e-6
    )
    loss_norm = _packet_loss_from_agent(agent) / max(_COMM_MAX_PACKET_LOSS, 1.0e-6)
    blackout = float(np.clip(float(agent.get("comm_blackout_ratio", 0.0) or 0.0), 0.0, 1.0))
    return float(np.clip(max(latency_norm, loss_norm, blackout), 0.0, 1.0))


def _compute_k_step_comm_labels(
    env_pair,
    *,
    robot_name: str,
    target_xy: tuple[float, float],
    before_snapshot: Dict[str, Any],
    labeler: OneStepLabeler,
    rollout_mode: str,
    rollout_distance_m: float,
    future_comm_k: int,
) -> Dict[str, float]:
    target_map = {name: None for name in env_pair.robot_names}
    target_map[robot_name] = (float(target_xy[0]), float(target_xy[1]))
    before_agent = (before_snapshot.get("agents") or {}).get(robot_name, {})
    current_comm_quality = _comm_quality_from_agent(before_agent)
    future_qualities = []
    future_packet_losses = []
    for _ in range(max(1, int(future_comm_k))):
        _env_step_with_mode(
            env_pair,
            target_map,
            mode=rollout_mode,
            step_seconds=labeler.step_seconds,
            rollout_distance_m=rollout_distance_m,
        )
        snapshot = env_pair.get_visualization_state()
        after_agent = (snapshot.get("agents") or {}).get(robot_name, {})
        future_qualities.append(_comm_quality_from_agent(after_agent))
        packet_loss = after_agent.get("comm_packet_loss_rate", None)
        if packet_loss is None:
            packet_loss = float(after_agent.get("comm_packet_loss", 0.0) or 0.0) / 100.0
        future_packet_losses.append(float(np.clip(float(packet_loss), 0.0, 1.0)))
    mean_future_comm_quality = float(np.mean(future_qualities)) if future_qualities else current_comm_quality
    min_future_comm_quality = float(np.min(future_qualities)) if future_qualities else current_comm_quality
    mean_future_packet_loss = float(np.mean(future_packet_losses)) if future_packet_losses else 0.0
    return {
        "current_comm_quality": float(current_comm_quality),
        "future_comm_quality_mean_k": float(mean_future_comm_quality),
        "future_comm_quality_min_k": float(min_future_comm_quality),
        "future_comm_packet_loss_rate_k": float(mean_future_packet_loss),
    }


def _compute_k_step_better_frontier_labels(
    env_pair,
    *,
    robot_name: str,
    target_xy: tuple[float, float],
    original_snapshot: Dict[str, Any],
    labeler: OneStepLabeler,
    rollout_mode: str,
    rollout_distance_m: float,
    future_better_k: int,
    future_better_margin: float,
    astar_distance_fn=None,
) -> Dict[str, float]:
    original_frontier_centers = [_frontier_centroid_xy(frontier) for frontier in list(original_snapshot.get("selected_frontiers", []) or [])]
    arrived_seen = False
    arrived_within_k = 0.0
    before_margin = 0.0
    after_margin = 0.0
    active_target_xy: tuple[float, float] | None = (float(target_xy[0]), float(target_xy[1]))

    for step_idx in range(max(1, int(future_better_k))):
        if step_idx > 0:
            target_map = {name: None for name in env_pair.robot_names}
            target_map[robot_name] = active_target_xy
            _env_step_with_mode(
                env_pair,
                target_map,
                mode=rollout_mode,
                step_seconds=labeler.step_seconds,
                rollout_distance_m=rollout_distance_m,
            )
        snapshot = env_pair.get_visualization_state()
        current_arrived = bool(labeler._observed_target(snapshot.get("robot_positions", {}).get(robot_name), target_xy))
        if current_arrived:
            arrived_within_k = 1.0
        phase_is_after = bool(arrived_seen or current_arrived)

        target_utility = 0.0
        for frontier in list(snapshot.get("selected_frontiers", []) or []):
            frontier_xy = _frontier_centroid_xy(frontier)
            if _centroid_matches(frontier_xy, [target_xy], labeler.match_tolerance_m):
                target_utility = _pairwise_frontier_utility(snapshot, robot_name, frontier_xy, _frontier_info_gain(frontier), astar_distance_fn=astar_distance_fn)
                break

        best_new_utility = None
        best_new_xy = None
        for frontier in list(snapshot.get("selected_frontiers", []) or []):
            frontier_xy = _frontier_centroid_xy(frontier)
            if _centroid_matches(frontier_xy, original_frontier_centers, labeler.match_tolerance_m):
                continue
            utility = _pairwise_frontier_utility(snapshot, robot_name, frontier_xy, _frontier_info_gain(frontier), astar_distance_fn=astar_distance_fn)
            if best_new_utility is None or utility > best_new_utility:
                best_new_utility = utility
                best_new_xy = frontier_xy
        margin = 0.0
        if best_new_utility is not None:
            margin = max(0.0, float(best_new_utility) - float(target_utility) - float(future_better_margin))
        if phase_is_after:
            after_margin = max(after_margin, margin)
            active_target_xy = best_new_xy if best_new_xy is not None else active_target_xy
        else:
            before_margin = max(before_margin, margin)
        arrived_seen = bool(phase_is_after)

    if arrived_within_k <= 0.0:
        after_margin = 0.0
    return {
        "arrived_within_k": float(arrived_within_k),
        "better_frontier_before_arrival_margin_k": float(before_margin),
        "better_frontier_after_arrival_margin_k": float(after_margin),
    }


def _vis_v1_install_blind_spots(env: Any, env_kwargs: Dict[str, Any]) -> Any:
    """vis_v1 (env-gated, default off): attach the lidar blind-spot protocol.

    BLIND_SPOT_FOOTPRINTS_DIR enables it; BLIND_SPOT_KINDS (default all) picks the
    blind spots, BLIND_SPOT_CAMERA_FEATURES=1 keeps the realistic camera-seen mask on
    the live robots, BLIND_SPOT_CORRECTION (default none) optionally hard-marks camera
    hazards in the belief.  Every env built here (live and fallback branches) gets it;
    forked branches inherit it through EntryGraphLiteEnv.fork.
    """
    fp_dir = _os.environ.get("BLIND_SPOT_FOOTPRINTS_DIR")
    if not fp_dir or env_kwargs.get("map_yaml") is None:
        return env
    from st_entrygraph_lite.blind_spots import install_blind_spots, parse_kinds

    env._blind_spot_install = install_blind_spots(
        env.visual_env,
        footprints_dir=Path(fp_dir),
        map_yaml=str(env_kwargs["map_yaml"]),
        kinds=parse_kinds(_os.environ.get("BLIND_SPOT_KINDS", "all")),
        correction=_os.environ.get("BLIND_SPOT_CORRECTION", "none"),
        risk_memory_mode=_os.environ.get("BLIND_SPOT_RISK_MEMORY", "auto"),
        camera_range_m=float(_os.environ.get("BLIND_SPOT_CAMERA_RANGE_M", "4.0")),
        segformer_cache_dir=_os.environ.get("BLIND_SPOT_SEGCACHE_FT"),
        segformer_rule=_os.environ.get("BLIND_SPOT_SEGFORMER_RULE", "argmax"),
        camera_features=_os.environ.get("BLIND_SPOT_CAMERA_FEATURES") == "1",
        **(
            {"hazard_dynamics": "realistic",
             "drop_mode": _os.environ.get("BLIND_SPOT_DROP_MODE", "disable"),
             "drop_stop_s": float(_os.environ.get("BLIND_SPOT_DROP_STOP_S", "60")),
             "collision_stop_s": float(_os.environ.get("BLIND_SPOT_COLLISION_STOP_S", "5")),
             "backoff_m": float(_os.environ.get("BLIND_SPOT_BACKOFF_M", "0.3"))}
            if _os.environ.get("BLIND_SPOT_HAZARD_DYNAMICS") == "realistic" else {}
        ),
    )
    if _os.environ.get("V13_REQUIRE_GEODESIC_BELIEF", "0") == "1":
        bs0 = getattr(env.visual_env._lite_envs[0], "_blind_spots", None) if getattr(env.visual_env, "_lite_envs", None) else None
        if bs0 is None or getattr(bs0.static, "ttt_memory", None) is None:
            raise RuntimeError(
                "V13_REQUIRE_GEODESIC_BELIEF=1 requires risk memory to be initialized "
                "(set BLIND_SPOT_RISK_MEMORY=learned_soft_v2 or BLIND_SPOT_CORRECTION=learned_soft_v2)"
            )
    if hasattr(env, "_ensure_server_blind_spot_state"):
        env._ensure_server_blind_spot_state(force=True)
    return env


def _vis_v1_attach_camera_features(sample: Dict[str, Any], env: Any, robot_names: Sequence[str]) -> None:
    """vis_v1: camera evidence (inputs) + aux_blindspot_* privileged targets."""
    if _os.environ.get("BLIND_SPOT_CAMERA_FEATURES") != "1" or getattr(env, "_blind_spot_install", None) is None:
        return
    from st_entrygraph_lite.blind_spots import camera_features_for_sample, load_camera_caches, collect_metrics

    scene = Path(str(env._blind_spot_install["footprint_file"])).stem
    cache_key = ("_vis_v1_caches", scene)
    caches = _VIS_V1_CACHE.get(cache_key)
    if caches is None:
        caches = load_camera_caches(scene, _os.environ.get("BLIND_SPOT_SEGCACHE_FT"), _os.environ.get("BLIND_SPOT_SEGCACHE_B0"))
        _VIS_V1_CACHE.clear()
        _VIS_V1_CACHE[cache_key] = caches
    num_frontiers = int(sample["action_mask"].shape[1])
    frontiers = list(getattr(env, "selected_frontiers", []) or [])[:num_frontiers]
    fxy = [(float(f.centroid.x), float(f.centroid.y)) for f in frontiers]
    fxy += [(float("nan"), float("nan"))] * (num_frontiers - len(fxy))
    if hasattr(env, "get_central_robot_pose"):
        rxy = [tuple(float(v) for v in np.asarray(env.get_central_robot_pose(n), float)[:2]) for n in robot_names]
    else:
        rxy = [tuple(float(v) for v in np.asarray(env.robot_positions_dict[n], float)[:2]) for n in robot_names]
    valid_f = [xy for xy in fxy if np.isfinite(xy[0])]
    delivered_seen = env.get_delivered_camera_seen() if hasattr(env, "get_delivered_camera_seen") else None
    feats = camera_features_for_sample(
        env.visual_env,
        caches,
        rxy,
        valid_f,
        camera_seen_override=delivered_seen,
        server_ttt_memory=getattr(env, "_server_ttt_memory", None),
        server_global_map=getattr(env, "server_global_map", None),
    )
    cam_path_source = str(feats.pop("camera_path_source", "unknown"))
    cam_risk_source = str(feats.pop("camera_risk_source", "unknown"))
    cam_geo_count = int(feats.pop("camera_geodesic_pair_count", 0))
    cam_geo_coarse = int(feats.pop("camera_geodesic_coarse_count", 0))
    cam_geo_fine = int(feats.pop("camera_geodesic_fine_count", 0))
    cam_geo_unreach = int(feats.pop("camera_geodesic_unreachable_count", 0))
    cam_straight_fb = int(feats.pop("camera_straight_line_fallback_count", 0))
    if len(valid_f) < num_frontiers:
        import torch as _t
        pad = num_frontiers - len(valid_f)
        for key in ("camera_hazard_pair", "aux_blindspot_pair", "camera_mech_pair", "aux_blindspot_pair_mech"):
            if key in feats:
                v = feats[key]
                feats[key] = _t.cat([v, _t.zeros((v.shape[0], pad, v.shape[2]), dtype=v.dtype)], dim=1)
        if "camera_pair_path_type" in feats:
            pt = feats["camera_pair_path_type"]
            feats["camera_pair_path_type"] = _t.cat([pt, _t.zeros((pt.shape[0], pad), dtype=pt.dtype)], dim=1)
    sample.update(feats)
    meta = sample.setdefault("meta", {})
    meta["blind_spot_protocol"] = dict(env._blind_spot_install)
    meta["blind_spot_metrics_so_far"] = collect_metrics(env.visual_env)["total"]
    meta["camera_path_source"] = cam_path_source
    meta["camera_risk_source"] = cam_risk_source
    meta["camera_geodesic_pair_count"] = cam_geo_count
    meta["camera_geodesic_coarse_count"] = cam_geo_coarse
    meta["camera_geodesic_fine_count"] = cam_geo_fine
    meta["camera_geodesic_unreachable_count"] = cam_geo_unreach
    meta["camera_straight_line_fallback_count"] = cam_straight_fb
    meta["camera_model"] = {"hfov_deg": 90.0, "range_m": float(_os.environ.get("BLIND_SPOT_CAMERA_RANGE_M", "4.0")),
                            "height_m": 1.25, "image": "320x240",
                            "team_union_no_comm_delay": bool(delivered_seen is None),
                            "path_source": cam_path_source, "risk_source": cam_risk_source}
    meta["vis_v1_driver"] = _os.environ.get("VIS_V1_DRIVER", "unknown")


def _attach_v12_camera_to_exec_history(
    exec_hist: Dict[str, Any],
    sample: Dict[str, Any],
    execute_model: Any,
    env: Any,
    robot_names: Sequence[str],
    num_frontiers: int,
) -> Dict[str, Any]:
    """Attach v12/v13 camera evidence to DAgger execution history (matching evaluate_rollout_behavior)."""
    if (
        getattr(execute_model, "camera_evidence_v12", None) is None
        or _os.environ.get("V12_EVAL_CAMERA", "on") == "off"
    ):
        return exec_hist
    from graph_scorer.model.camera_evidence_v12 import AVAILABLE_KEY, CAMERA_KEY

    sample_cam = sample.get(CAMERA_KEY)
    if sample_cam is not None:
        cam_t = torch.as_tensor(sample_cam).to(torch.float16).to(torch.float32)
        if cam_t.dim() == 3 and cam_t.shape[0] == len(robot_names):
            if cam_t.shape[1] < num_frontiers:
                pad = torch.zeros(
                    (cam_t.shape[0], num_frontiers - cam_t.shape[1], cam_t.shape[2]),
                    dtype=cam_t.dtype,
                )
                cam_t = torch.cat([cam_t, pad], dim=1)
            elif cam_t.shape[1] > num_frontiers:
                cam_t = cam_t[:, :num_frontiers, :]
            exec_hist[CAMERA_KEY] = cam_t
            exec_hist[AVAILABLE_KEY] = torch.tensor(True)
            return exec_hist
    from graph_scorer.v12_camera_runtime import camera_history_for_decision

    exec_hist.update(camera_history_for_decision(env, robot_names, int(num_frontiers)))
    return exec_hist


_VIS_V1_CACHE: Dict[Any, Any] = {}


def _make_env(env_kwargs: Dict[str, Any], with_vision: bool):
    return _vis_v1_install_blind_spots(_make_env_inner(env_kwargs, with_vision), env_kwargs)


def _make_env_inner(env_kwargs: Dict[str, Any], with_vision: bool):
    profile_kwargs = realism_environment_kwargs(
        str(env_kwargs.get("realism_profile", "legacy"))
    )
    adapter_keys = {
        "simulate_comm_delivery",
        "live_resource_belief",
        "strict_map_delivery",
        "team_belief_planning",
        "frontier_failure_cooldown_updates",
        "frontier_failure_cooldown_radius_m",
    }
    replan_kwargs = {
        "target_switch_replan_distance_m": env_kwargs.get("target_switch_replan_distance_m"),
        "target_match_tolerance_m": float(env_kwargs.get("target_match_tolerance_m", 1.5)),
        "simulate_comm_delivery": bool(env_kwargs.get("simulate_comm_delivery", False)),
        "live_resource_belief": bool(env_kwargs.get("live_resource_belief", False)),
        "comm_max_range_m": env_kwargs.get("comm_max_range_m"),
        "comm_fixed_latency_ms": env_kwargs.get("comm_fixed_latency_ms"),
        "comm_fixed_packet_loss_percent": env_kwargs.get("comm_fixed_packet_loss_percent"),
        "battery_init_soc_range": env_kwargs.get("battery_init_soc_range"),
        "strict_map_delivery": bool(env_kwargs.get("strict_map_delivery", False)),
        "team_belief_planning": bool(
            env_kwargs.get("team_belief_planning", False)
        ),
        "frontier_failure_cooldown_updates": int(
            env_kwargs.get("frontier_failure_cooldown_updates", 0)
        ),
        "frontier_failure_cooldown_radius_m": float(
            env_kwargs.get("frontier_failure_cooldown_radius_m", 1.0)
        ),
        "rng_seed": env_kwargs.get("rng_seed"),
    }
    for key in adapter_keys:
        if key in profile_kwargs:
            replan_kwargs[key] = profile_kwargs[key]
    if not bool(replan_kwargs.get("team_belief_planning", False)):
        # Do not pass a disabled opt-in through branch environments: older
        # simulator adapters predate this keyword but are behaviorally
        # equivalent when the feature is false.
        replan_kwargs.pop("team_belief_planning", None)
    visual_profile_kwargs = {
        key: value
        for key, value in profile_kwargs.items()
        if key not in adapter_keys
    }
    if not with_vision:
        lite_kwargs = {"num_agents": int(env_kwargs.get("num_agents", 2))}
        lite_kwargs.update(visual_profile_kwargs)
        if env_kwargs.get("map_yaml") is not None:
            lite_kwargs["map_yaml"] = env_kwargs.get("map_yaml")
        if env_kwargs.get("rng_seed") is not None:
            lite_kwargs["seed"] = int(env_kwargs["rng_seed"])
        if env_kwargs.get("initial_pose_xy_yaw") is not None:
            lite_kwargs["initial_pose_xy_yaw"] = env_kwargs[
                "initial_pose_xy_yaw"
            ]
        return make_lite_rl_explore_env(**lite_kwargs, **replan_kwargs)
    vision_mode = str(env_kwargs.get("vision_mode", "embedded"))
    if vision_mode not in {"embedded", "ipc"}:
        raise ValueError(f"unsupported collector vision mode {vision_mode!r}")
    visual_env_kwargs = dict(
        num_agents=int(env_kwargs.get("num_agents", 2)),
        map_yaml=env_kwargs.get("map_yaml"),
        scene_glb=env_kwargs.get("scene_glb"),
        data_path=env_kwargs.get("data_path") or "data",
        width=int(env_kwargs.get("width", 320)),
        height=int(env_kwargs.get("height", 240)),
        gpu_device_id=int(env_kwargs.get("gpu_device_id", 0)),
        initial_pose_xy_yaw=env_kwargs.get("initial_pose_xy_yaw"),
        render_mode=vision_mode,
        require_sibling_alignment=bool(env_kwargs.get("map_yaml") is not None),
        enable_intermediate_rgb=bool(
            env_kwargs.get("enable_intermediate_rgb", False)
        ),
        gt_semantic_diagnostic=bool(
            env_kwargs.get("gt_semantic_diagnostic", False)
        ),
        privileged_semantic_labels=bool(
            env_kwargs.get("privileged_semantic_labels", False)
        ),
    )
    visual_env_kwargs.update(visual_profile_kwargs)
    if vision_mode == "ipc":
        client = HabitatVisionClient(
            address=str(
                env_kwargs.get("vision_address", "/tmp/habitat_vision.sock")
            )
        )
        ping = client.ping()
        expected_robot_ids = {
            f"robot_{index + 1}"
            for index in range(int(env_kwargs.get("num_agents", 2)))
        }
        actual_robot_ids = set(str(value) for value in ping.get("robot_ids", ()))
        if actual_robot_ids != expected_robot_ids:
            client.close()
            raise RuntimeError(
                "Habitat vision sidecar robot IDs do not match collector: "
                f"{sorted(actual_robot_ids)} != {sorted(expected_robot_ids)}"
            )
        expected_map_yaml = env_kwargs.get("map_yaml")
        sidecar_map_yaml = ping.get("map_yaml")
        if expected_map_yaml is not None:
            if sidecar_map_yaml is None or (
                Path(str(sidecar_map_yaml)).expanduser().resolve()
                != Path(str(expected_map_yaml)).expanduser().resolve()
            ):
                client.close()
                raise RuntimeError(
                    "Habitat vision sidecar map does not match collector scene: "
                    f"{sidecar_map_yaml!r} != {expected_map_yaml!r}"
                )
        if bool(env_kwargs.get("gt_semantic_diagnostic", False)) and ping.get(
            "gt_semantic_diagnostic_enabled"
        ) is not True:
            client.close()
            raise RuntimeError(
                "G4 collection requires an IPC sidecar started with GT semantic diagnostic"
            )
        if bool(env_kwargs.get("privileged_semantic_labels", False)) and ping.get(
            "privileged_semantic_labels_enabled"
        ) is not True:
            client.close()
            raise RuntimeError(
                "privileged semantic labels require an IPC sidecar started "
                "with the label-only semantic contract"
            )
        visual_env_kwargs["vision_client"] = client
    # Older, otherwise protocol-compatible simulator snapshots predate the
    # label-only privileged-semantic switch.  False means the feature is not
    # requested, so omit that unsupported optional keyword; a true request
    # remains fail-closed instead of silently weakening its contract.
    constructor_parameters = inspect.signature(
        MultiLiteVisualEnv.__init__
    ).parameters
    if "privileged_semantic_labels" not in constructor_parameters:
        if bool(visual_env_kwargs.get("privileged_semantic_labels", False)):
            raise RuntimeError(
                "this MultiLiteVisualEnv cannot provide requested privileged "
                "semantic labels"
            )
        visual_env_kwargs.pop("privileged_semantic_labels", None)
    visual_env = MultiLiteVisualEnv(**visual_env_kwargs)
    adapter_parameters = inspect.signature(LiteRLExploreEnv.__init__).parameters
    if "team_belief_planning" not in adapter_parameters:
        if bool(replan_kwargs.get("team_belief_planning", False)):
            visual_env.close()
            raise RuntimeError(
                "this LiteRLExploreEnv cannot provide requested team-belief "
                "planning"
            )
        replan_kwargs.pop("team_belief_planning", None)
    return LiteRLExploreEnv(visual_env=visual_env, **replan_kwargs)


def _normalize_planner_action_prefix(
    action_prefix: Sequence[Mapping[str, Any]],
) -> list[dict[str, tuple[float, float] | None]]:
    """Convert MPC joint-action history (FrontierCandidate values) into env target maps."""
    normalized: list[dict[str, tuple[float, float] | None]] = []
    for joint_action in action_prefix:
        target_map: dict[str, tuple[float, float] | None] = {}
        for robot_name, value in joint_action.items():
            if value is None:
                target_map[str(robot_name)] = None
            elif hasattr(value, "target_xy"):
                xy = value.target_xy
                target_map[str(robot_name)] = (float(xy[0]), float(xy[1]))
            else:
                target_map[str(robot_name)] = value
        normalized.append(target_map)
    return normalized


_EXECUTE_MODEL_CACHE: Dict[str, Any] = {}


def _load_execute_model(model_path: str):
    """Lazy per-process checkpoint loader for DAgger-style on-policy execution."""
    cached = _EXECUTE_MODEL_CACHE.get(model_path)
    if cached is not None:
        return cached
    from graph_scorer.model.scorer import CollaborativeScorer

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = CollaborativeScorer(config=checkpoint.get("config"))
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()
    _EXECUTE_MODEL_CACHE[model_path] = model
    return model


def _model_execution_targets(
    scores,
    valid_mask,
    frontier_xys,
    robot_names,
    *,
    history_data: Mapping[str, Any] | None = None,
    aux_predictions: Mapping[str, Any] | None = None,
    private_scores: torch.Tensor | None = None,
    private_column_semantic: Sequence[str] | None = None,
    switch_penalty_alpha: float = 0.0,
    switch_penalty_warmup_steps: int = 0,
    switch_penalty_mode: str = "const",
    switch_penalty_const: float = 0.15,
    switch_match_tolerance_m: float = 1.5,
):
    """Pick per-robot execution targets from model scores via the assignment solver.

    DAgger execution policy: the episode advances along the student's own
    decisions (full valid mask, deployment decoder) while candidate labeling
    stays teacher-counterfactual and untouched.
    """
    if (
        float(switch_penalty_alpha) > 0.0
        and str(switch_penalty_mode) == "head"
        and (aux_predictions or {}).get("switch_regret") is None
        and not getattr(_model_execution_targets, "_warned_missing_switch_head", False)
    ):
        print(
            "[dagger] execute-switch-penalty-mode=head but the model emits no switch_regret head; "
            "executing WITHOUT hysteresis (use mode=const for head-less checkpoints)"
        )
        _model_execution_targets._warned_missing_switch_head = True
    decoded = decode_assignment(
        scores,
        valid_mask,
        robot_names=robot_names,
        frontier_xys=frontier_xys,
        history=history_data,
        aux_predictions=aux_predictions or {},
        switch_penalty_alpha=float(switch_penalty_alpha),
        switch_penalty_warmup_steps=int(switch_penalty_warmup_steps),
        switch_penalty_mode=str(switch_penalty_mode),
        switch_penalty_const=float(switch_penalty_const),
        switch_match_tolerance_m=float(switch_match_tolerance_m),
        private_scores=private_scores,
        private_column_semantic=private_column_semantic,
    )
    assignments = decoded["assignments"]
    execution_targets = decoded.get("execution_targets") or {}
    private_assignments = decoded.get("private_assignments") or {}
    target_map: dict[str, tuple[float, float] | None] = {name: None for name in robot_names}
    meta: dict[str, Any] = {}
    for ridx, name in enumerate(robot_names):
        j = int(assignments.get(ridx, -1))
        if j < 0:
            continue
        decoded_target = execution_targets.get(name)
        if decoded_target is None and j < len(frontier_xys):
            decoded_target = frontier_xys[j]
        if decoded_target is not None:
            target_map[name] = (
                float(decoded_target[0]),
                float(decoded_target[1]),
            )
        meta[name] = {
            "chosen_frontier_index": j if j < len(frontier_xys) else -1,
            "chosen_decision_column": j,
            "chosen_target_xy": (
                None
                if decoded_target is None
                else [float(decoded_target[0]), float(decoded_target[1])]
            ),
            "private_semantic": private_assignments.get(ridx),
            "candidate_count": -1,
            "execute_policy": "model",
            "execute_switch_penalty_alpha": float(switch_penalty_alpha),
            "execute_switch_penalty_mode": str(switch_penalty_mode),
            "execute_score": float(decoded["effective_scores"][ridx, j].item()),
        }
    return target_map, meta


def _planner_step_fn(branch_env, target_map, mode, step_seconds_value, rollout_distance_m_value):
    """Module-level step function for MPC planner branches (must be pickle-able)."""
    return _env_step_with_mode(
        branch_env,
        target_map,
        mode=mode,
        step_seconds=step_seconds_value,
        rollout_distance_m=rollout_distance_m_value,
    )


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        _to_jsonable(value),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _derive_exact_seed_panel(
    *,
    snapshot_id: str,
    base_seed: int,
    purpose: str,
    count: int,
) -> list[int]:
    if int(count) < 1:
        raise ValueError("exact seed panel count must be positive")
    panel: list[int] = []
    for index in range(int(count)):
        digest = hashlib.sha256(
            (
                f"corrected_exact_2r_v1|{snapshot_id}|{int(base_seed)}|"
                f"{purpose}|{index}"
            ).encode("utf-8")
        ).digest()
        panel.append(int.from_bytes(digest[:8], "big") & ((1 << 63) - 1))
    if len(panel) != len(set(panel)):
        raise RuntimeError("derived exact seed panel contains a collision")
    return panel


def _scoped_branch_seed(branch_seed: int, scope: str, index: int = 0) -> int:
    digest = hashlib.sha256(
        f"branch_rng_v1|{int(branch_seed)}|{scope}|{int(index)}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _reseed_branch_random_sources(branch_env: Any, branch_seed: int) -> None:
    """Apply one branch seed after restore without changing physical state."""

    branch_seed = int(branch_seed)
    if hasattr(branch_env, "_rng"):
        branch_env._rng = np.random.default_rng(
            _scoped_branch_seed(branch_seed, "adapter")
        )
    visual_env = getattr(branch_env, "visual_env", None)
    if visual_env is not None and hasattr(visual_env, "_rng"):
        visual_env._rng = np.random.default_rng(
            _scoped_branch_seed(branch_seed, "visual")
        )
    for robot_idx, lite_env in enumerate(
        list(getattr(visual_env, "_lite_envs", ()) or ())
    ):
        if hasattr(lite_env, "_rng"):
            lite_env._rng = np.random.default_rng(
                _scoped_branch_seed(branch_seed, "lite_robot", robot_idx)
            )
    for robot_idx, engine in enumerate(
        list((getattr(branch_env, "_resource_engines", {}) or {}).values())
    ):
        transport = getattr(engine, "transport_model", None)
        if transport is not None and hasattr(transport, "_rng"):
            transport._rng = random.Random(
                _scoped_branch_seed(branch_seed, "transport", robot_idx)
            )
    branch_env._exact_branch_seed = branch_seed


class _SeededPlannerBranch:
    """Delegate branch calls while isolating process-global RNG state."""

    def __init__(self, branch_env: Any, branch_seed: int):
        self._branch_env = branch_env
        self._closed = False
        self._python_rng_state = random.getstate()
        self._numpy_rng_state = np.random.get_state()
        self._torch_rng_state = torch.random.get_rng_state()
        scoped_global_seed = _scoped_branch_seed(branch_seed, "process_global")
        try:
            random.seed(scoped_global_seed)
            np.random.seed(scoped_global_seed % (2**32))
            torch.manual_seed(scoped_global_seed)
            _reseed_branch_random_sources(branch_env, int(branch_seed))
        except Exception:
            random.setstate(self._python_rng_state)
            np.random.set_state(self._numpy_rng_state)
            torch.random.set_rng_state(self._torch_rng_state)
            raise

    def __getattr__(self, name: str) -> Any:
        return getattr(self._branch_env, name)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            close = getattr(self._branch_env, "close", None)
            if callable(close):
                close()
        finally:
            random.setstate(self._python_rng_state)
            np.random.set_state(self._numpy_rng_state)
            torch.random.set_rng_state(self._torch_rng_state)


def _build_seeded_planner_env_builder(
    branch_cfg: EnvBranchConfig,
    *,
    executed_targets: list[dict[str, tuple[float, float] | None]],
    state_snapshot: dict[str, Any] | None,
    expected_state_signature: Mapping[str, Any],
    root_env: Any = None,
):
    base_builder = _build_planner_env_builder(
        branch_cfg,
        executed_targets=executed_targets,
        state_snapshot=state_snapshot,
        root_env=root_env,
    )

    def builder(action_prefix: Sequence[Dict[str, Any]], branch_seed: int):
        branch_env = base_builder(action_prefix)
        wrapped = None
        try:
            restored_signature = _state_signature(
                branch_env, branch_cfg.robot_names
            )
            if restored_signature != dict(expected_state_signature):
                raise RuntimeError(
                    "seeded exact branch did not restore the frozen decision snapshot"
                )
            wrapped = _SeededPlannerBranch(branch_env, int(branch_seed))
            reseeded_signature = _state_signature(
                wrapped, branch_cfg.robot_names
            )
            if reseeded_signature != dict(expected_state_signature):
                wrapped.close()
                raise RuntimeError(
                    "branch RNG reseed changed the frozen decision snapshot"
                )
            return wrapped
        except Exception:
            if wrapped is not None:
                wrapped.close()
            else:
                close = getattr(branch_env, "close", None)
                if callable(close):
                    close()
            raise

    return builder


def _build_corrected_exact_sample_provenance(
    *,
    scene: str,
    episode: int,
    step: int,
    sample_seed: int,
    rank_replay_seed: int,
    replay_count: int,
    state_signature: Mapping[str, Any],
    active_physical_target_ids: Sequence[str],
    locked_physical_target_ids: Mapping[str, Optional[str]],
    rollout_mode: str,
    rollout_distance_m: float,
    execute_repeat: int,
    return_formula_weights: Mapping[str, float],
    joint_return_formula_id: str = "o1_matched_one_step_v1",
    objective_provenance: Mapping[str, Any] | None = None,
    execution_horizon_provenance: Mapping[str, Any],
    environment_source: str,
) -> Dict[str, Any]:
    scene_id = str(scene).strip()
    if not scene_id:
        raise ValueError("corrected exact provenance requires a non-empty scene")
    if int(episode) < 0 or int(step) < 0:
        raise ValueError("corrected exact episode/step must be non-negative")
    snapshot_payload = {
        "schema": "corrected_exact_2r_snapshot_v1",
        "scene": scene_id,
        "episode": int(episode),
        "step": int(step),
        "sample_seed": int(sample_seed),
        "rank_replay_seed": int(rank_replay_seed),
        "rank_replay_count": int(replay_count),
        "state_signature": dict(state_signature),
        "active_physical_target_ids": list(active_physical_target_ids),
        "locked_physical_target_ids": dict(locked_physical_target_ids),
    }
    snapshot_id = _canonical_sha256(snapshot_payload)
    selection_panel = _derive_exact_seed_panel(
        snapshot_id=snapshot_id,
        base_seed=int(rank_replay_seed),
        purpose=SELECTION_PANEL_PURPOSE,
        count=int(replay_count),
    )
    evaluation_panel = _derive_exact_seed_panel(
        snapshot_id=snapshot_id,
        base_seed=int(rank_replay_seed),
        purpose=EVALUATION_PANEL_PURPOSE,
        count=int(replay_count),
    )
    if set(selection_panel).intersection(evaluation_panel):
        raise RuntimeError("derived selection/evaluation seed panels overlap")
    selection_hash = _canonical_sha256(selection_panel)
    evaluation_hash = _canonical_sha256(evaluation_panel)
    input_protocol = {
        "schema": "corrected_exact_input_v1",
        "snapshot_id": snapshot_id,
        "snapshot_payload": snapshot_payload,
        "snapshot_payload_sha256": _canonical_sha256(snapshot_payload),
        "branch_after_forbidden": True,
        "student_input_source": "pre_decision_server_belief",
    }
    label_protocol = {
        "schema": "corrected_exact_label_v1",
        "source": "fresh_seeded_branch_execution",
        "seed_derivation_schema": "corrected_exact_2r_v1",
        "rank_replay_seed": int(rank_replay_seed),
        "selection_seed_panel_purpose": SELECTION_PANEL_PURPOSE,
        "selection_seed_panel_sha256": selection_hash,
        "evaluation_seed_panel_purpose": EVALUATION_PANEL_PURPOSE,
        "evaluation_seed_panel_sha256": evaluation_hash,
        "rollout_mode": str(rollout_mode),
        "rollout_distance_m": float(rollout_distance_m),
        "execute_repeat": int(execute_repeat),
        "joint_return_formula_id": str(joint_return_formula_id),
        "joint_return_formula_weights": {
            key: float(value) for key, value in return_formula_weights.items()
        },
    }
    if objective_provenance is not None:
        label_protocol["objective_provenance"] = dict(objective_provenance)
    environment_protocol = {
        "schema": "corrected_exact_environment_v1",
        "environment_source": str(environment_source),
        "environment_version": str(SIMULATION_HABITAT_VERSION),
        "restore": "snapshot_state_restore_state",
        "branch_isolation": "fresh_env_same_frozen_snapshot",
        "branch_rng": "post_restore_scoped_reseed_v1",
        "rng_sources": [
            "python_global",
            "numpy_global",
            "torch_cpu_global",
            "adapter_numpy_generator",
            "visual_numpy_generator",
            "lite_robot_numpy_generators",
            "resource_transport_random_generators",
        ],
    }
    return {
        "sample_provenance_schema": "corrected_exact_2r_provenance_v1",
        "snapshot_id": snapshot_id,
        "scene": scene_id,
        "episode": int(episode),
        "step": int(step),
        "branch_seed": int(sample_seed),
        "selection_seed_panel": selection_panel,
        "selection_seed_panel_purpose": SELECTION_PANEL_PURPOSE,
        "selection_seed_panel_sha256": selection_hash,
        "evaluation_seed_panel": evaluation_panel,
        "evaluation_seed_panel_purpose": EVALUATION_PANEL_PURPOSE,
        "evaluation_seed_panel_sha256": evaluation_hash,
        "input_provenance": {
            "source": "pre_decision_server_belief",
            "protocol": input_protocol,
            "protocol_hash": _canonical_sha256(input_protocol),
        },
        "label_provenance": {
            "source": "fresh_seeded_branch_execution",
            "protocol": label_protocol,
            "protocol_hash": _canonical_sha256(label_protocol),
        },
        "environment_provenance": {
            "source": str(environment_source),
            "version": str(SIMULATION_HABITAT_VERSION),
            "protocol": environment_protocol,
            "protocol_hash": _canonical_sha256(environment_protocol),
        },
        "execution_horizon_provenance": dict(
            execution_horizon_provenance
        ),
    }


def _build_planner_env_builder(
    branch_cfg: EnvBranchConfig,
    *,
    executed_targets: list[dict[str, tuple[float, float] | None]],
    state_snapshot: dict[str, Any] | None,
    root_env: Any = None,
):
    """Return a callable that builds branch envs for MPC tree search.

    When ``root_env`` is provided, branches are created via fork() which
    is much faster than make_env_fn + restore_state + replay history.
    """
    def builder(action_prefix: Sequence[Dict[str, Any]]):
        env = build_branch_env(
            branch_cfg,
            make_env_fn=_make_env,
            step_fn=_planner_step_fn,
            executed_targets=executed_targets,
            action_prefix=_normalize_planner_action_prefix(action_prefix),
            state_snapshot=state_snapshot,
            root_env=root_env,
        )
        return env
    return builder


def _select_future_candidates(env, robot_names: Sequence[str], candidate_limit: int) -> Dict[str, List[FrontierCandidate]]:
    frontiers = list(getattr(env, "selected_frontiers", []))
    num_frontiers = len(frontiers)
    valid_mask = _valid_mask_from_env(env, robot_names, num_frontiers)
    candidate_map: Dict[str, List[FrontierCandidate]] = {}
    for ridx, robot_name in enumerate(robot_names):
        chosen = _select_frontier_indices(valid_mask[ridx], top_k=candidate_limit, random_k=0, rng=random.Random(0))
        chosen = _ensure_greedy_nearest(
            chosen,
            env,
            robot_name,
            valid_mask[ridx],
        )
        items: List[FrontierCandidate] = []
        for frontier_idx in chosen:
            if frontier_idx >= num_frontiers:
                continue
            frontier = frontiers[frontier_idx]
            items.append(
                FrontierCandidate(
                    frontier_index=int(frontier_idx),
                    target_xy=(float(frontier.centroid.x), float(frontier.centroid.y)),
                )
            )
        candidate_map[robot_name] = items
    return candidate_map


def _run_mpc_teacher_planning(
    *,
    robot_names: Sequence[str],
    labeler: OneStepLabeler,
    branch_cfg: EnvBranchConfig,
    executed_targets: list[dict[str, tuple[float, float] | None]],
    step_state_snapshot: dict[str, Any] | None,
    selected_targets: Mapping[str, Sequence[tuple[int, tuple[float, float]]]],
    loss_mask: torch.Tensor,
    rollout_mode: str,
    rollout_distance_m: float,
    execute_repeat: int,
    planner_horizon: int,
    planner_beam_width: int,
    planner_candidate_limit: int,
    planner_discount: float,
    root_env: Any = None,
):
    planner_candidates = {
        robot_name: [FrontierCandidate(frontier_index=int(idx), target_xy=xy) for idx, xy in selected_targets.get(robot_name, [])]
        for robot_name in robot_names
    }
    planner = MPCOracleTeacher(
        robot_names=robot_names,
        labeler=labeler,
        env_builder=_build_planner_env_builder(
            branch_cfg,
            executed_targets=executed_targets,
            state_snapshot=step_state_snapshot,
            root_env=root_env,
        ),
        step_fn=lambda planner_env, target_map: _env_step_with_mode(
            planner_env,
            target_map,
            mode=rollout_mode,
            step_seconds=labeler.step_seconds,
            rollout_distance_m=rollout_distance_m,
        ),
        future_candidate_selector=_select_future_candidates,
        execute_repeat=execute_repeat,
        config=MPCPlannerConfig(
            horizon_steps=int(planner_horizon),
            beam_width=int(planner_beam_width),
            candidate_limit=int(planner_candidate_limit),
            discount=float(planner_discount),
            enforce_unique_frontiers=True,
            prune_threshold=0.5,
        ),
    )
    return planner.plan(valid_mask=loss_mask, current_candidates=planner_candidates)


def _deadline_costutil_targets(env) -> dict[str, Any] | None:
    """Return the exact deployment costutil_b2 continuation action."""

    target_map, _ = _costutil_b2_execution_targets(
        env, list(env.robot_names)
    )
    return target_map if any(value is not None for value in target_map.values()) else None


def _team_union_coverage(env) -> float:
    """Evaluator-only union of GT-traversable cells observed by the team."""

    gt = np.asarray(env.visual_env._gt_map.grid)
    gt_free = gt == 0
    sensed = np.zeros_like(gt, dtype=bool)
    for robot_name in env.robot_names:
        local = env.robot_local_maps.get(robot_name)
        if local is not None:
            sensed |= (np.asarray(local) == 0) & gt_free
    return float(sensed.sum() / max(int(gt_free.sum()), 1))


def _current_robot_gt_free_observation_masks(env) -> dict[str, np.ndarray]:
    gt = np.asarray(env.visual_env._gt_map.grid)
    gt_free = gt == 0
    masks: dict[str, np.ndarray] = {}
    for robot_name in env.robot_names:
        local = env.robot_local_maps.get(robot_name)
        masks[str(robot_name)] = (
            np.zeros_like(gt_free, dtype=bool)
            if local is None
            else (np.asarray(local) == 0) & gt_free
        )
    return masks


def _update_cumulative_robot_coverage_masks(
    env,
    cumulative_masks: MutableMapping[str, np.ndarray],
) -> None:
    current = _current_robot_gt_free_observation_masks(env)
    unexpected = sorted(set(cumulative_masks) - set(current))
    if unexpected:
        raise RuntimeError(
            "cumulative coverage contains unknown robots: "
            + ", ".join(unexpected)
        )
    for robot_name, observed in current.items():
        previous = cumulative_masks.get(robot_name)
        if previous is None:
            cumulative_masks[robot_name] = observed.copy()
            continue
        if np.asarray(previous).shape != observed.shape:
            raise RuntimeError(
                f"cumulative coverage grid changed shape for {robot_name}"
            )
        np.logical_or(previous, observed, out=previous)


def _make_path_auc_team_metric(
    initial_cumulative_masks: Mapping[str, np.ndarray] | None,
):
    """Build the same episode-cumulative Actual Coverage ledger as evaluation."""

    cumulative = {
        str(name): np.asarray(mask, dtype=bool).copy()
        for name, mask in (initial_cumulative_masks or {}).items()
    }

    def metric(env) -> tuple[float, float]:
        _update_cumulative_robot_coverage_masks(env, cumulative)
        gt = np.asarray(env.visual_env._gt_map.grid)
        gt_free = gt == 0
        union = np.zeros_like(gt_free, dtype=bool)
        for mask in cumulative.values():
            if np.asarray(mask).shape != gt_free.shape:
                raise RuntimeError("cumulative coverage/grid shape mismatch")
            union |= np.asarray(mask, dtype=bool) & gt_free
        coverage = float(union.sum() / max(int(gt_free.sum()), 1))
        return coverage, _cumulative_team_path_m(env)

    return metric


def _cumulative_team_path_m(env) -> float:
    value = getattr(env, "path_length_meters", None)
    if value is None:
        snapshot = env.get_visualization_state()
        value = snapshot.get("path_length_meters", 0.0)
    return float(value)


def _path_auc_team_metric(env) -> tuple[float, float]:
    # Compatibility helper for isolated unit callers. Production collection
    # uses ``_make_path_auc_team_metric`` so overwritten local-map cells remain
    # in the episode-wide Actual Coverage ledger exactly as in evaluation.
    return _team_union_coverage(env), _cumulative_team_path_m(env)


def _run_rollout_marginal_planning(
    *,
    robot_names,
    branch_cfg,
    executed_targets,
    step_state_snapshot,
    selected_targets,
    loss_mask,
    deadline_steps_left: int,
    rollout_mode: str,
    rollout_distance_m: float,
    step_seconds: float,
    root_env=None,
):
    """Deadline rollout-improvement marginal teacher (2026-07-25 gate winner).

    Per (robot i, candidate j): fork the env, execute {i: j, teammates:
    costutil_b2 base choice}, then roll to the episode deadline with
    costutil_b2 (beta=2, visibility discount) as the continuation policy;
    teacher_scores[i][j] = FINAL union coverage of that branch. The gate
    measured this construction at +2.07pp paired coverage over live
    costutil_b2 with a 21/0 win/loss record (never loses: the base policy's
    own action is the teammate anchor), versus -5.74pp for measured-label
    h2-MPC — deadline simulation is the cure for gain-horizon collapse.
    Labels only: the collection behavior policy is unchanged.
    """
    import numpy as _np

    def _costutil_targets(env2):
        # EXACT deployment/live-gate policy: reuse the built-in execute-policy
        # helper (action masks, visibility_radius_m=3.0, normalized distances)
        # so labels, gate and execution share one costutil_b2 implementation.
        tm, _meta = _costutil_b2_execution_targets(env2, list(env2.robot_names))
        return tm if any(v is not None for v in tm.values()) else None

    def _union_cov(env2):
        gt = _np.asarray(env2.visual_env._gt_map.grid)
        gt_free = gt == 0
        sensed = _np.zeros_like(gt, dtype=bool)
        for n in env2.robot_names:
            local = env2.robot_local_maps.get(n)
            if local is not None:
                sensed |= (_np.asarray(local) == 0) & gt_free
        return float(sensed.sum() / max(int(gt_free.sum()), 1))

    builder = _build_planner_env_builder(
        branch_cfg,
        executed_targets=executed_targets,
        state_snapshot=step_state_snapshot,
        root_env=root_env,
    )

    def _rollout(first_action):
        """Return (final union coverage, team path metres spent by the branch).

        The path channel is recorded so the teacher can later be re-priced as
        ``coverage - lambda * path`` without another collection: the score
        itself stays coverage-only here, and the trade-off weight stays a
        training-time knob (see
        ``graph_scorer.training.teacher_dataset.apply_path_cost_aware_teacher_scores``).
        """
        env2 = builder([])
        try:
            path0 = float(getattr(env2, "path_length_meters", 0.0))
            env2.step_targets(first_action)
            for _ in range(max(int(deadline_steps_left) - 1, 0)):
                nxt = _costutil_targets(env2)
                if nxt is None:
                    break
                env2.step_targets(nxt)
            path_m = float(getattr(env2, "path_length_meters", path0)) - path0
            return _union_cov(env2), max(path_m, 0.0)
        finally:
            close = getattr(env2, "close", None)
            if callable(close):
                close()

    base_env = builder([])
    try:
        base_action = _costutil_targets(base_env) or {n: None for n in robot_names}
    finally:
        close = getattr(base_env, "close", None)
        if callable(close):
            close()

    num_frontiers = int(loss_mask.shape[1])
    scores = torch.full((len(robot_names), num_frontiers), -1e9)
    branch_path_m = torch.zeros((len(robot_names), num_frontiers))
    evaluated = torch.zeros_like(loss_mask, dtype=torch.bool)
    for ridx, robot_name in enumerate(robot_names):
        for fidx, target_xy in selected_targets.get(robot_name, []):
            if fidx < 0 or fidx >= num_frontiers or not bool(loss_mask[ridx, fidx]):
                continue
            action = dict(base_action)
            action[robot_name] = (float(target_xy[0]), float(target_xy[1]))
            scores[ridx, fidx], branch_path_m[ridx, fidx] = _rollout(action)
            evaluated[ridx, fidx] = True
    assignment = build_teacher_assignment(scores, evaluated)

    # Joint verification anchor: the Hungarian solution over MARGINAL cells is
    # a joint action never rolled out as such; evaluate it for real, against
    # the base action, and keep the better one as teacher_assignment. This
    # restores the label-level >=costutil_b2 guarantee that the marginal
    # factorization alone cannot provide.
    frontier_xy_by_idx = {}
    for cands in selected_targets.values():
        for fidx, xy in cands:
            frontier_xy_by_idx[int(fidx)] = (float(xy[0]), float(xy[1]))
    joint_action = dict(base_action)
    for ridx, robot_name in enumerate(robot_names):
        col = int(assignment[ridx])
        if col >= 0 and col in frontier_xy_by_idx:
            joint_action[robot_name] = frontier_xy_by_idx[col]
    joint_score, joint_path_m = _rollout(joint_action)
    base_score, base_path_m = _rollout(base_action)
    anchor = {
        "joint_score": float(joint_score),
        "base_score": float(base_score),
        "joint_path_m": float(joint_path_m),
        "base_path_m": float(base_path_m),
        "anchored_to_base": False,
    }
    base_assign = torch.full_like(assignment, -1)
    base_representable = True
    for ridx, robot_name in enumerate(robot_names):
        tgt = base_action.get(robot_name)
        if tgt is None:
            continue
        matched_column = None
        # Resolve against this robot's own shortlist.  Looking in the union of
        # all rows can bind a teammate-only frontier and silently turn a base
        # anchor into a partial ``-1`` assignment, especially for N >= 3.
        for fidx, xy in selected_targets.get(robot_name, []):
            if abs(xy[0] - tgt[0]) < 1e-6 and abs(xy[1] - tgt[1]) < 1e-6:
                matched_column = int(fidx)
                break
        if (
            matched_column is None
            or not 0 <= matched_column < num_frontiers
            or not bool(loss_mask[ridx, matched_column])
            or not bool(evaluated[ridx, matched_column])
        ):
            base_representable = False
            break
        base_assign[ridx] = matched_column
    anchor["base_assignment_representable"] = bool(base_representable)
    if base_score > joint_score + 1e-9:
        if not base_representable:
            raise RuntimeError(
                "costutil_b2 anchor won but is absent from the supervised "
                "candidate set; rollout_marginal collection refuses a partial "
                "base assignment"
            )
        anchor["anchored_to_base"] = True
        assignment = base_assign
    return scores, assignment, evaluated, base_action, anchor, branch_path_m


def _run_rollout_marginal_continuation_noise_probe(
    *,
    robot_names: Sequence[str],
    branch_cfg: EnvBranchConfig,
    executed_targets: list[dict[str, tuple[float, float] | None]],
    step_state_snapshot: dict[str, Any],
    expected_state_signature: Mapping[str, Any],
    selected_targets: Mapping[
        str, Sequence[tuple[int, tuple[float, float]]]
    ],
    evaluated_mask: torch.Tensor,
    canonical_base_action: Mapping[str, tuple[float, float] | None],
    deadline_steps_left: int,
    seed_panel: Sequence[int],
    snapshot_id: str,
    alpha: float = ROLLOUT_NOISE_ALPHA,
    root_env: Any = None,
) -> dict[str, Any]:
    """Replay canonical marginal cells without touching canonical labels.

    Every replay restores the same snapshot, applies the same first action and
    reseeds only continuation random sources.  The raw results are supplemental
    evidence; neither their mean nor their ordering is fed back into the
    historical teacher score, assignment, anchor, or execution policy.
    """

    seeds = [int(seed) for seed in seed_panel]
    if len(seeds) < ROLLOUT_NOISE_MIN_REPEATS:
        raise ValueError("rollout noise probe requires at least 3 seeds")
    if len(seeds) != len(set(seeds)):
        raise ValueError("rollout noise seed panel must contain unique seeds")
    if step_state_snapshot is None:
        raise RuntimeError("rollout noise probe requires a frozen snapshot")

    expected_signature = dict(expected_state_signature)
    root_signature_before = None
    if root_env is not None:
        root_signature_before = _state_signature(root_env, robot_names)
        if root_signature_before != expected_signature:
            raise RuntimeError(
                "rollout noise root does not match the frozen decision snapshot"
            )
    builder = _build_seeded_planner_env_builder(
        branch_cfg,
        executed_targets=executed_targets,
        state_snapshot=step_state_snapshot,
        expected_state_signature=expected_signature,
        root_env=root_env,
    )

    measured = torch.as_tensor(evaluated_mask, dtype=torch.bool).detach().cpu()
    replay_scores = torch.full(
        (len(seeds), *measured.shape),
        float("nan"),
        dtype=torch.float64,
    )
    replay_paths = torch.full_like(replay_scores, float("nan"))

    def replay(first_action: Mapping[str, Any], branch_seed: int):
        branch_env = builder([], int(branch_seed))
        try:
            path0 = float(getattr(branch_env, "path_length_meters", 0.0))
            branch_env.step_targets(dict(first_action))
            for _ in range(max(int(deadline_steps_left) - 1, 0)):
                continuation = _deadline_costutil_targets(branch_env)
                if continuation is None:
                    break
                branch_env.step_targets(continuation)
            path_m = (
                float(getattr(branch_env, "path_length_meters", path0)) - path0
            )
            return _team_union_coverage(branch_env), max(path_m, 0.0)
        finally:
            branch_env.close()

    for robot_idx, robot_name in enumerate(robot_names):
        for frontier_idx, target_xy in selected_targets.get(robot_name, ()):
            if (
                frontier_idx < 0
                or frontier_idx >= int(measured.shape[1])
                or not bool(measured[robot_idx, frontier_idx])
            ):
                continue
            first_action = dict(canonical_base_action)
            first_action[str(robot_name)] = (
                float(target_xy[0]),
                float(target_xy[1]),
            )
            for replay_idx, branch_seed in enumerate(seeds):
                score, path_m = replay(first_action, branch_seed)
                replay_scores[replay_idx, robot_idx, frontier_idx] = score
                replay_paths[replay_idx, robot_idx, frontier_idx] = path_m

    if root_env is not None:
        root_signature_after = _state_signature(root_env, robot_names)
        if root_signature_after != root_signature_before:
            raise RuntimeError("rollout noise probe mutated the frozen root state")

    result = build_rollout_noise_probe(
        replay_scores,
        measured_mask=measured,
        seed_panel=seeds,
        snapshot_id=str(snapshot_id),
        objective="deadline_final_union_coverage_fraction",
        alpha=float(alpha),
        path_m_by_seed=replay_paths,
        protocol_extra={
            "canonical_base_action_sha256": _canonical_sha256(
                canonical_base_action
            ),
            "root_lightweight_branch": bool(
                getattr(root_env, "_lightweight_branch", False)
            ),
        },
    )
    return result


def _run_rollout_path_auc_planning(
    *,
    robot_names,
    branch_cfg,
    executed_targets,
    step_state_snapshot,
    selected_targets,
    loss_mask,
    deadline_steps_left: int,
    rollout_mode: str,
    rollout_distance_m: float,
    step_seconds: float,
    execute_repeat: int,
    initial_cumulative_coverage_masks: Mapping[str, np.ndarray] | None = None,
    root_env=None,
) -> dict[str, Any]:
    """Deadline conditional-marginal teacher scored by team path AUC.

    This is the solver-compatible, lower-cost variant.  Every cell uses the
    same frozen snapshot, the same costutil_b2 continuation and the same
    path-AUC objective.  The Hungarian joint action and the costutil base are
    then rolled out for real and compared by that identical objective.
    """

    builder = _build_planner_env_builder(
        branch_cfg,
        executed_targets=executed_targets,
        state_snapshot=step_state_snapshot,
        root_env=root_env,
    )

    def _step(env2, action):
        return _env_step_with_mode(
            env2,
            action,
            mode=rollout_mode,
            step_seconds=float(step_seconds),
            rollout_distance_m=float(rollout_distance_m),
        )

    def _rollout(first_action):
        env2 = builder([])
        try:
            return execute_path_auc_rollout(
                env2,
                first_action,
                deadline_steps=int(deadline_steps_left),
                action_repeat=max(1, int(execute_repeat)),
                step_seconds=float(step_seconds),
                step_fn=_step,
                continuation_fn=_deadline_costutil_targets,
                metric_fn=_make_path_auc_team_metric(
                    initial_cumulative_coverage_masks
                ),
            )
        finally:
            close = getattr(env2, "close", None)
            if callable(close):
                close()

    base_env = builder([])
    try:
        base_action = _deadline_costutil_targets(base_env) or {
            name: None for name in robot_names
        }
    finally:
        close = getattr(base_env, "close", None)
        if callable(close):
            close()

    num_frontiers = int(loss_mask.shape[1])
    scores = torch.full((len(robot_names), num_frontiers), -1e9)
    branch_path_m = torch.zeros((len(robot_names), num_frontiers))
    branch_final_coverage = torch.zeros_like(branch_path_m)
    branch_executed_steps = torch.zeros_like(branch_path_m, dtype=torch.long)
    evaluated = torch.zeros_like(loss_mask, dtype=torch.bool)
    for robot_idx, robot_name in enumerate(robot_names):
        for frontier_idx, target_xy in selected_targets.get(robot_name, []):
            if (
                frontier_idx < 0
                or frontier_idx >= num_frontiers
                or not bool(loss_mask[robot_idx, frontier_idx])
            ):
                continue
            action = dict(base_action)
            action[robot_name] = (
                float(target_xy[0]),
                float(target_xy[1]),
            )
            rollout = _rollout(action)
            scores[robot_idx, frontier_idx] = float(rollout.score_pp)
            branch_path_m[robot_idx, frontier_idx] = float(rollout.path_m)
            branch_final_coverage[robot_idx, frontier_idx] = float(
                rollout.final_union_coverage
            )
            branch_executed_steps[robot_idx, frontier_idx] = int(
                rollout.executed_steps
            )
            evaluated[robot_idx, frontier_idx] = True

    assignment = build_teacher_assignment(scores, evaluated)
    frontier_xy_by_idx: dict[int, tuple[float, float]] = {}
    for candidates in selected_targets.values():
        for frontier_idx, target_xy in candidates:
            frontier_xy_by_idx[int(frontier_idx)] = (
                float(target_xy[0]),
                float(target_xy[1]),
            )
    joint_action = dict(base_action)
    for robot_idx, robot_name in enumerate(robot_names):
        column = int(assignment[robot_idx])
        if column >= 0 and column in frontier_xy_by_idx:
            joint_action[robot_name] = frontier_xy_by_idx[column]

    joint_rollout = _rollout(joint_action)
    base_rollout = _rollout(base_action)

    def _base_is_better() -> bool:
        tolerance = 1.0e-9
        if base_rollout.score_pp > joint_rollout.score_pp + tolerance:
            return True
        if joint_rollout.score_pp > base_rollout.score_pp + tolerance:
            return False
        if (
            base_rollout.final_union_coverage
            > joint_rollout.final_union_coverage + tolerance
        ):
            return True
        if (
            joint_rollout.final_union_coverage
            > base_rollout.final_union_coverage + tolerance
        ):
            return False
        return base_rollout.path_m + tolerance < joint_rollout.path_m

    anchor = {
        "joint_score": float(joint_rollout.score_pp),
        "base_score": float(base_rollout.score_pp),
        "joint_path_m": float(joint_rollout.path_m),
        "base_path_m": float(base_rollout.path_m),
        "joint_final_coverage": float(joint_rollout.final_union_coverage),
        "base_final_coverage": float(base_rollout.final_union_coverage),
        "joint_executed_steps": int(joint_rollout.executed_steps),
        "base_executed_steps": int(base_rollout.executed_steps),
        "selection_rule": (
            "max_auc_pp_then_final_union_coverage_then_min_team_path"
        ),
        "anchored_to_base": False,
    }
    if _base_is_better():
        base_assignment = torch.full_like(assignment, -1)
        representable = True
        for robot_idx, robot_name in enumerate(robot_names):
            target = base_action.get(robot_name)
            if target is None:
                continue
            matched_column = None
            for frontier_idx, target_xy in selected_targets.get(robot_name, []):
                if (
                    abs(float(target_xy[0]) - float(target[0])) < 1.0e-6
                    and abs(float(target_xy[1]) - float(target[1])) < 1.0e-6
                ):
                    matched_column = int(frontier_idx)
                    break
            if (
                matched_column is None
                or not 0 <= matched_column < num_frontiers
                or not bool(evaluated[robot_idx, matched_column])
            ):
                representable = False
                break
            base_assignment[robot_idx] = matched_column
        if not representable:
            raise RuntimeError(
                "costutil_b2 anchor won but is absent from the supervised "
                "candidate set; path-AUC collection refuses a false guarantee"
            )
        assignment = base_assignment
        anchor["anchored_to_base"] = True
    anchor["base_assignment_representable"] = True

    return {
        "teacher_scores": scores,
        "teacher_assignment": assignment,
        "teacher_rollout_evaluated_mask": evaluated,
        "teacher_branch_path_m": branch_path_m,
        "teacher_branch_final_union_coverage": branch_final_coverage,
        "teacher_branch_coverage_auc_path_pp": scores.clone(),
        "teacher_branch_executed_steps": branch_executed_steps,
        "base_action": base_action,
        "anchor": anchor,
        "objective_provenance": path_auc_objective_provenance(
            deadline_steps=int(deadline_steps_left),
            action_repeat=max(1, int(execute_repeat)),
        ),
    }


def _attach_mpc_teacher_targets(
    sample: Dict[str, Any],
    planner_result,
    *,
    planner_horizon: int,
) -> Dict[str, Any]:
    sample = dict(sample)
    mpc_scores = planner_result.teacher_scores.cpu()
    utility_sample = attach_teacher_targets(dict(sample))
    utility_scores = utility_sample["teacher_scores"].cpu()
    mpc_better = (mpc_scores > utility_scores + 1e-6).sum().item()
    utility_better = (utility_scores > mpc_scores + 1e-6).sum().item()
    fused = torch.max(mpc_scores, utility_scores)
    fused_valid = fused > -1e8
    fus_ass = solve_assignment(fused, valid_mask=fused_valid, maximize=True)["assignments"]
    sample["teacher_scores"] = fused
    num_robots = fused.shape[0]
    if isinstance(fus_ass, dict):
        ta = torch.full((num_robots,), -1, dtype=torch.long)
        for ridx, fi in fus_ass.items():
            ta[int(ridx)] = int(fi)
        sample["teacher_assignment"] = ta
    else:
        sample["teacher_assignment"] = fus_ass
    meta = dict(sample.get("meta") or {})
    meta["teacher_scoring_mode"] = "mpc_fused_greedy"
    meta["mpc_horizon_steps"] = int(planner_horizon)
    meta["mpc_teacher_debug"] = _to_jsonable(planner_result.debug)
    meta["mpc_better_pairs"] = int(mpc_better)
    meta["utility_better_pairs"] = int(utility_better)
    meta["fused_tie_pairs"] = int(mpc_scores.numel()) - mpc_better - utility_better
    sample["meta"] = meta
    return sample


def _resolve_label_k(label_execute_repeat: int | None, execute_repeat: int) -> int:
    """Resolve the branch-side label horizon (env steps per evaluated candidate).

    Defaults to execute_repeat when --label-execute-repeat is not given, so the
    flag is behavior-identical when absent.
    """
    return max(1, int(label_execute_repeat if label_execute_repeat is not None else execute_repeat))


def _build_frozen_track_a_branch(
    *,
    branch_cfg: EnvBranchConfig,
    executed_targets: Sequence[Mapping[str, tuple[float, float] | None]],
    state_snapshot: dict[str, Any] | None,
):
    """Restore every Track-A label branch from the exact decision snapshot."""

    if state_snapshot is None:
        raise RuntimeError("Track-A requires a frozen pre-decision snapshot")
    return build_branch_env(
        branch_cfg,
        make_env_fn=_make_env,
        step_fn=_env_step_with_mode,
        executed_targets=executed_targets,
        action_prefix=(),
        state_snapshot=state_snapshot,
        root_env=None,
    )


def _stack_track_a_branch_outcomes(
    labels: Mapping[str, Any],
    *,
    comm_risk: torch.Tensor,
    evaluated_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve Track-A outcomes independently of exact Track-B pair labels."""

    outcomes = torch.stack(
        (
            torch.as_tensor(labels["target_local_unknown_to_known_gain"]),
            torch.as_tensor(labels["future_executed_path_length"]),
            torch.as_tensor(comm_risk),
            torch.as_tensor(labels["future_progress_rate"]),
            torch.as_tensor(labels["remaining_distance"]),
        ),
        dim=-1,
    ).to(dtype=torch.float32)
    measured = torch.as_tensor(evaluated_mask, dtype=torch.bool)[..., None].expand_as(
        outcomes
    ).clone()
    gain_measured = torch.as_tensor(
        labels["target_local_unknown_to_known_gain_mask"], dtype=torch.bool
    )
    if tuple(gain_measured.shape) != tuple(evaluated_mask.shape):
        raise ValueError("Track-A local-gain mask must match evaluated_mask")
    measured[..., 0] &= gain_measured
    return outcomes, measured


def _select_team_choice_top_level_labels(
    *,
    planner_labels: Mapping[str, Any],
    track_a_labels: Mapping[str, Any] | None,
    corrected_exact: bool,
) -> Mapping[str, Any]:
    """Keep exact joint-table labels canonical while retaining Track-A separately."""

    if corrected_exact or track_a_labels is None:
        return planner_labels
    return track_a_labels


def _evaluate_track_a_keep_branch(
    *,
    branch_cfg: EnvBranchConfig,
    executed_targets: Sequence[Mapping[str, tuple[float, float] | None]],
    robot_names: Sequence[str],
    robot_name: str,
    locked_target: tuple[float, float],
    locked_targets: Mapping[str, tuple[float, float] | None],
    locked_target_valid: Mapping[str, bool],
    labeler: OneStepLabeler,
    label_k: int,
    rollout_mode: str,
    rollout_distance_m: float,
    astar_fn: Any,
    expected_state_signature: Mapping[str, Any],
    state_snapshot: dict[str, Any] | None,
    communication_k_step_sidecar: bool = False,
    communication_k_steps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one private KEEP branch from the frozen Track-A snapshot."""

    env_keep = _build_frozen_track_a_branch(
        branch_cfg=branch_cfg,
        executed_targets=executed_targets,
        state_snapshot=state_snapshot,
    )
    try:
        if _state_signature(env_keep, robot_names) != dict(expected_state_signature):
            raise RuntimeError(
                "Track-A KEEP branch did not start from the frozen snapshot"
            )
        before = env_keep.get_visualization_state()
        target_map = {name: None for name in robot_names}
        for name in robot_names:
            if name == robot_name:
                continue
            if bool(locked_target_valid.get(name, False)):
                other_target = locked_targets.get(name)
                if other_target is not None:
                    target_map[name] = (
                        float(other_target[0]),
                        float(other_target[1]),
                    )
        target_map[robot_name] = (
            float(locked_target[0]),
            float(locked_target[1]),
        )
        keep_comm_trace: list[float] = []
        pocket_cells = None
        pocket_known_before = 0
        try:
            pocket_cells = env_keep.frontier_pocket_cells(locked_target)
            if pocket_cells is not None:
                pocket_known_before = env_keep.pocket_known_count(pocket_cells)
        except Exception:
            pocket_cells = None
        for _ in range(int(label_k)):
            _env_step_with_mode(
                env_keep,
                target_map,
                mode=rollout_mode,
                step_seconds=labeler.step_seconds,
                rollout_distance_m=rollout_distance_m,
            )
            if communication_k_step_sidecar:
                step_snapshot = env_keep.get_visualization_state()
                step_agent = (step_snapshot.get("agents") or {}).get(
                    robot_name, {}
                )
                (
                    keep_latency,
                    keep_packet_loss,
                    keep_blackout,
                    _keep_status_fresh,
                ) = _strict_comm_observation(
                    step_agent,
                    source=f"Track-A KEEP robot={robot_name}",
                )
                keep_latency_norm = (
                    keep_latency - float(_COMM_BASE_LATENCY_MS)
                ) / max(
                    float(_COMM_MAX_LATENCY_MS - _COMM_BASE_LATENCY_MS),
                    1.0e-6,
                )
                keep_packet_norm = keep_packet_loss / max(
                    float(_COMM_MAX_PACKET_LOSS), 1.0e-6
                )
                keep_comm_trace.append(
                    float(
                        np.clip(
                            max(keep_latency_norm, keep_packet_norm, keep_blackout),
                            0.0,
                            1.0,
                        )
                    )
                )
        after = env_keep.get_visualization_state()
        pair = labeler.label_pair_from_snapshots(
            before,
            after,
            robot_name,
            locked_target,
            astar_distance_fn=astar_fn,
        )
        gain_measured = False
        local_gain = 0.0
        if pocket_cells is not None:
            opened = max(
                0,
                env_keep.pocket_known_count(pocket_cells) - pocket_known_before,
            )
            local_gain = float(opened) * float(env_keep.map_cell_area_m2)
            gain_measured = True
        after_agent = (after.get("agents") or {}).get(robot_name, {})
        keep_comm_risk = float(_comm_risk_from_agent(after_agent))
        if communication_k_step_sidecar:
            expected_k = int(
                label_k
                if communication_k_steps is None
                else communication_k_steps
            )
            if len(keep_comm_trace) != expected_k:
                raise RuntimeError(
                    "Track-A KEEP Communication trace length does not match "
                    "communication_k_steps"
                )
            keep_comm_risk = float(np.mean(keep_comm_trace))
        outcome = torch.tensor(
            [
                local_gain,
                float(pair["future_executed_path_length"]),
                keep_comm_risk,
                float(pair["future_progress_rate"]),
                float(pair["remaining_distance"]),
            ],
            dtype=torch.float32,
        )
        channel_measured = torch.tensor(
            [gain_measured, True, True, True, True], dtype=torch.bool
        )
        if outcome.numel() != len(PHYSICAL_SWITCH_COMPONENTS):
            raise AssertionError("Track-A KEEP outcome component count drifted")
        return outcome, channel_measured
    finally:
        try:
            env_keep.close()
        except Exception:
            pass


def _collector_execution_horizon_provenance(
    env: Any,
    *,
    label_k: int,
    scan_spacing_m: float,
) -> Dict[str, Any]:
    """Read and validate the simulator's authoritative branch motion horizon."""
    resolver = getattr(env, "execution_horizon_provenance", None)
    if not callable(resolver):
        raise RuntimeError(
            "collector environment does not expose execution_horizon_provenance"
        )
    record = resolver(
        int(label_k),
        scan_spacing_m=float(scan_spacing_m),
    )
    if not isinstance(record, Mapping):
        raise ValueError("execution horizon provenance must be a mapping")
    validated = validate_execution_horizon_provenance(
        record,
        require_declared_match=True,
    )
    if int(validated["repeat_count"]) != int(label_k):
        raise ValueError("execution horizon repeat_count does not match label_k")
    return dict(validated)


def _attach_execution_horizon_provenance(
    sample: Dict[str, Any],
    record: Mapping[str, Any],
) -> Dict[str, Any]:
    """Persist one validated horizon contract at sample and meta level."""
    validated = validate_execution_horizon_provenance(
        record,
        require_declared_match=True,
    )
    payload = dict(validated)
    sample["execution_horizon_provenance"] = payload
    meta = sample.setdefault("meta", {})
    meta["execution_horizon_provenance"] = dict(payload)
    meta["execution_horizon_m"] = float(
        payload["actual_execution_horizon_m"]
    )
    meta["declared_execution_horizon_m"] = float(
        payload["declared_execution_horizon_m"]
    )
    meta["per_repeat_motion_budget_m"] = float(
        payload["per_repeat_motion_budget_m"]
    )
    meta["execution_horizon_repeat_count"] = int(payload["repeat_count"])
    meta["scan_spacing_m"] = (
        None
        if payload.get("scan_spacing_m") is None
        else float(payload["scan_spacing_m"])
    )
    return sample


def _assert_formal_execution_horizon(
    record: Mapping[str, Any],
    formal_launch_provenance: Mapping[str, Any] | None,
) -> None:
    """Bind the simulator-reported cap to the frozen formal launch horizon."""

    if formal_launch_provenance is None:
        return
    expected = formal_launch_provenance.get("execution_horizon")
    if not isinstance(expected, Mapping):
        raise FormalLaunchContractError(
            "formal launch provenance lacks execution_horizon"
        )
    checks = (
        ("actual_execution_horizon_m", "total_m", float),
        ("per_repeat_motion_budget_m", "per_repeat_motion_budget_m", float),
        ("repeat_count", "label_repeat_count", int),
    )
    for actual_key, expected_key, caster in checks:
        actual_value = caster(record[actual_key])
        expected_value = caster(expected[expected_key])
        if isinstance(actual_value, float):
            matches = abs(actual_value - expected_value) <= 1.0e-9
        else:
            matches = actual_value == expected_value
        if not matches:
            raise FormalLaunchContractError(
                f"simulator {actual_key}={actual_value!r} disagrees with "
                f"frozen execution horizon {expected_key}={expected_value!r}"
            )


def _collect_single_sample(
    scenes: Sequence[str | None],
    robots: int,
    labeler: OneStepLabeler,
    sample_seed: int,
    top_k: int,
    random_k: int,
    random_start: bool,
    rollout_mode: str,
    rollout_distance_m: float,
    visualize_rollout: bool,
    use_vision_env: bool,
    vision_mode: str,
    vision_address: str,
    scene_glb: str | None,
    data_path: str | None,
    width: int,
    height: int,
    gpu_device_id: int,
    episode_steps: int,
    execute_repeat: int,
    sampling_strategy: str,
    future_better_k: int,
    future_better_margin: float,
    future_comm_k: int,
    planner_horizon: int,
    planner_beam_width: int,
    planner_candidate_limit: int,
    planner_discount: float,
    team_max_root_joint_actions: int,
    team_corrected_exact: bool,
    team_clear_bonus_tiebreak: float,
    team_remain_penalty_tiebreak: float,
    team_idle_penalty: float,
    team_exact_rank_replay_count: int = 1,
    team_exact_rank_target_matrix: str = "mplus",
    team_exact_rank_train_return_iqr: float | None = None,
    team_exact_rank_alpha: float = 0.05,
    team_exact_rank_replay_seed: int | None = None,
    transition_pocket_sidecar: bool = False,
    require_transition_pocket_sidecar: bool = False,
    privileged_semantic_tiebreak: bool = False,
    camera_seen_coverage: bool = False,
    switch_replan_cost: float = 0.0,
    switch_margin: float = 0.0,
    switch_match_tolerance_m: float = 1.5,
    target_switch_replan_distance_m: float | None = None,
    legacy_teacher_switch_penalty: bool = False,
    teacher_scoring_mode: str = "utility",
    teacher_gain_key: str = "future_coverage_gain",
    teacher_norm_mode: str = "global",
    rollout_noise_replay_count: int = 1,
    rollout_noise_replay_seed: int | None = None,
    rollout_noise_alpha: float = ROLLOUT_NOISE_ALPHA,
    label_execute_repeat: int | None = None,
    candidate_ranking: str = "index",
    branch_others_policy: str = "none",
    causal_marginal_coverage_labels: bool = False,
    consequence_geometry_features: bool = False,
    gain_path_visibility_features: bool = False,
    gain_path_patch_features: bool = False,
    gain_physical_upper_contract: bool = False,
    enable_intermediate_rgb: bool = False,
    visual_world_belief: bool = False,
    segformer_checkpoint: str | None = None,
    segformer_device: str = "cpu",
    visual_ontology_json: str | None = None,
    initial_pose_yaml: str | None = None,
    visual_semantic_source: str = "segformer",
    allow_g4_gt_semantic_oracle: bool = False,
    spatial_patch_size: int = 80,
    spatial_patch_resolution_m: float = 0.5,
    gain_patch_eligible_channel: int = GAIN_PATH_PATCH_ELIGIBLE_CHANNEL,
    simulate_comm_delivery: bool = False,
    live_resource_belief: bool = False,
    comm_max_range_m: float | None = None,
    comm_fixed_latency_ms: float | None = None,
    comm_fixed_packet_loss_percent: float | None = None,
    battery_init_soc_range: tuple[float, float] | None = None,
    strict_map_delivery: bool = False,
    realism_profile: str = "legacy",
    execute_policy: str = "random",
    execute_model_path: str | None = None,
    execute_model_fail_closed: bool = False,
    execute_switch_penalty_alpha: float = 3.0,
    execute_switch_penalty_warmup_steps: int = 0,
    execute_switch_penalty_mode: str = "const",
    execute_switch_penalty_const: float = 0.15,
    inject_locked_target_candidate: bool = False,
    teacher_commitment_bonus: float = 0.0,
    track_a_keep_switch: bool = False,
    travel_overhead_sidecar: bool = False,
    require_travel_overhead_sidecar: bool = False,
    communication_k_step_sidecar: bool = False,
    require_communication_k_step_sidecar: bool = False,
    communication_k_steps: int | None = None,
    live_window=None,
    slot_index: int = 0,
    forced_scene: str | None = None,
    episode_index: int = 0,
    formal_launch_provenance: Mapping[str, Any] | None = None,
    recovery_scene_index: int | None = None,
    recovery_attempt_index: int | None = None,
    recovery_protocol_sha256: str | None = None,
) -> tuple[list[Dict[str, Any]], list[dict[str, Any]]]:
    logger = logging.getLogger("graph_scorer.collector")
    if bool(causal_marginal_coverage_labels) and str(
        branch_others_policy
    ) != "locked":
        raise ValueError(
            "causal marginal Coverage labels require locked teammate actions"
        )
    random.seed(sample_seed)
    np.random.seed(sample_seed)
    torch.manual_seed(sample_seed)
    rng = random.Random(sample_seed)

    realism_profile = str(realism_profile).strip().lower()
    realism_kwargs = realism_environment_kwargs(realism_profile)
    simulate_comm_delivery = bool(
        realism_kwargs.get("simulate_comm_delivery", simulate_comm_delivery)
    )
    live_resource_belief = bool(
        realism_kwargs.get("live_resource_belief", live_resource_belief)
    )
    strict_map_delivery = bool(
        realism_kwargs.get("strict_map_delivery", strict_map_delivery)
    )
    if comm_fixed_latency_ms is not None and (
        not math.isfinite(float(comm_fixed_latency_ms))
        or float(comm_fixed_latency_ms) < 0.0
    ):
        raise ValueError("comm_fixed_latency_ms must be finite and nonnegative")
    if comm_fixed_packet_loss_percent is not None and (
        not math.isfinite(float(comm_fixed_packet_loss_percent))
        or not 0.0 <= float(comm_fixed_packet_loss_percent) <= 100.0
    ):
        raise ValueError(
            "comm_fixed_packet_loss_percent must be finite and within [0, 100]"
        )
    if (
        comm_fixed_latency_ms is not None
        or comm_fixed_packet_loss_percent is not None
    ) and not (
        simulate_comm_delivery
        and live_resource_belief
        and strict_map_delivery
    ):
        raise ValueError(
            "fixed communication impairment requires simulate_comm_delivery, "
            "live_resource_belief, and strict_map_delivery"
        )
    if communication_k_step_sidecar and (
        not simulate_comm_delivery or not live_resource_belief
    ):
        raise ValueError(
            "strict Communication k-step labels require effective "
            "simulate_comm_delivery=true and live_resource_belief=true"
        )

    # Branch-side label horizon: decoupled from the mainline advance so the label
    # window can be lengthened without shifting the decision-state distribution.
    label_k = _resolve_label_k(label_execute_repeat, execute_repeat)
    travel_overhead_sidecar = bool(travel_overhead_sidecar)
    require_travel_overhead_sidecar = bool(require_travel_overhead_sidecar)
    communication_k_step_sidecar = bool(communication_k_step_sidecar)
    require_communication_k_step_sidecar = bool(
        require_communication_k_step_sidecar
    )
    if require_travel_overhead_sidecar and not travel_overhead_sidecar:
        raise ValueError(
            "require_travel_overhead_sidecar requires travel_overhead_sidecar"
        )
    if require_communication_k_step_sidecar and not communication_k_step_sidecar:
        raise ValueError(
            "require_communication_k_step_sidecar requires "
            "communication_k_step_sidecar"
        )
    strict_physical_sidecars = bool(
        travel_overhead_sidecar or communication_k_step_sidecar
    )
    if strict_physical_sidecars:
        if not track_a_keep_switch:
            raise ValueError(
                "strict Travel/Communication sidecars require Track-A branches"
            )
        if str(branch_others_policy) != "locked":
            raise ValueError(
                "strict Travel/Communication sidecars require locked teammates"
            )
        if not inject_locked_target_candidate:
            raise ValueError(
                "strict Travel/Communication sidecars require an injected "
                "locked target candidate"
            )
    strict_comm_k = (
        label_k if communication_k_steps is None else int(communication_k_steps)
    )
    if communication_k_step_sidecar:
        if strict_comm_k < 2:
            raise ValueError(
                "communication_k_steps must be at least 2 for strict labels"
            )
        if strict_comm_k != label_k:
            raise ValueError(
                "communication_k_steps must equal the resolved label horizon"
            )
    rollout_noise_replay_count = int(rollout_noise_replay_count)
    if (
        rollout_noise_replay_count < 1
        or rollout_noise_replay_count == 2
    ):
        raise ValueError(
            "rollout_noise_replay_count must be 1 (disabled) or at least 3"
        )
    rollout_noise_enabled = rollout_noise_replay_count > 1
    if rollout_noise_enabled and teacher_scoring_mode != "rollout_marginal":
        raise ValueError(
            "rollout noise replay requires teacher_scoring_mode=rollout_marginal"
        )

    scene = forced_scene if forced_scene is not None else scenes[rng.randrange(0, len(scenes))]
    # A pure 2-D Lite rollout does not instantiate Habitat rendering and must
    # remain usable with map-only fixtures.  Resolve (and therefore require)
    # the source mesh only when a visual runtime or an explicit mesh/dataset
    # root was requested.  Visual-world collection still fails closed below.
    needs_scene_mesh = bool(
        use_vision_env
        or (visual_world_belief and _os.environ.get("MAP_ONLY_BELIEF") != "1")
        or vision_mode != "none"
        or scene_glb is not None
        or data_path is not None
    )
    resolved_scene_glb = (
        _resolve_scene_glb_from_map(scene, scene_glb, data_path)
        if needs_scene_mesh
        else None
    )
    if vision_mode == "embedded" and scene is not None and not resolved_scene_glb:
        raise ValueError(f"embedded vision mode requires a same-source scene_glb for map: {scene}")

    env_integrated_replan = (
        target_switch_replan_distance_m is not None and float(target_switch_replan_distance_m) > 0.0
    )
    # Teacher-side regret labels double-count the switch cost only when BOTH the
    # env-integrated replan budget and a nonzero teacher-side switch_replan_cost
    # are active. With switch_replan_cost == 0 the branch rollouts already paid
    # the physical cost, so the labels are pure keep-vs-switch advantages under
    # real replan physics - the exact target the switch-advantage head needs.
    teacher_cost_double_counts = env_integrated_replan and float(switch_replan_cost) > 0.0
    use_teacher_switch_penalty = bool(legacy_teacher_switch_penalty) and not teacher_cost_double_counts
    if bool(legacy_teacher_switch_penalty) and teacher_cost_double_counts:
        logger.warning(
            "teacher switch labels disabled: env-integrated replan + nonzero switch_replan_cost would double-count"
        )
    if use_teacher_switch_penalty and env_integrated_replan:
        logger.info(
            "teacher switch labels enabled under env-integrated replan (switch_replan_cost=0: no double count)"
        )
    if use_teacher_switch_penalty and not env_integrated_replan and float(switch_replan_cost) <= 0.0 and float(switch_margin) <= 0.0:
        logger.warning(
            "legacy teacher switch penalty enabled but switch_replan_cost and switch_margin are both zero"
        )

    env_kwargs: Dict[str, Any] = {
        "num_agents": robots,
        "scene_glb": resolved_scene_glb,
        "data_path": data_path,
        "width": int(width),
        "height": int(height),
        "gpu_device_id": int(gpu_device_id),
        "target_switch_replan_distance_m": target_switch_replan_distance_m,
        "target_match_tolerance_m": float(switch_match_tolerance_m),
        "simulate_comm_delivery": bool(simulate_comm_delivery),
        "live_resource_belief": bool(live_resource_belief),
        "comm_max_range_m": comm_max_range_m,
        "comm_fixed_latency_ms": None if comm_fixed_latency_ms is None else float(comm_fixed_latency_ms),
        "comm_fixed_packet_loss_percent": None if comm_fixed_packet_loss_percent is None else float(comm_fixed_packet_loss_percent),
        "battery_init_soc_range": battery_init_soc_range,
        "strict_map_delivery": bool(strict_map_delivery),
        "realism_profile": realism_profile,
        "gt_semantic_diagnostic": bool(
            visual_world_belief
            and visual_semantic_source == "habitat_gt_g4_oracle"
            and allow_g4_gt_semantic_oracle
        ),
        "privileged_semantic_labels": bool(privileged_semantic_tiebreak),
        "vision_mode": str(vision_mode),
        "vision_address": str(vision_address),
        "enable_intermediate_rgb": bool(enable_intermediate_rgb),
        # Same seed for the main env and every fresh branch env: battery-init
        # draws, comm loss rolls and reset pose sampling must replay identically
        # or branch labels decohere from the recorded model inputs.
        "rng_seed": int(sample_seed),
    }
    if scene is not None:
        env_kwargs["map_yaml"] = scene
    if initial_pose_yaml is not None:
        env_kwargs["initial_pose_xy_yaw"] = _load_initial_pose_yaml(
            initial_pose_yaml
        )
    env = _make_env(env_kwargs, with_vision=use_vision_env)
    if random_start:
        initial_poses = _random_poses(env, rng)
        env.reset(poses_xy_yaw=initial_poses)
    else:
        initial_poses = None
        env.reset()
    if causal_marginal_coverage_labels:
        if not _supports_causal_marginal_snapshot_branching(env):
            raise RuntimeError(
                "causal marginal Coverage labels require snapshot_state plus "
                "restore_state or fork support"
            )
        try:
            causal_marginal_cell_area_m2 = float(env.map_cell_area_m2)
        except (AttributeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "causal marginal Coverage labels require a finite positive "
                "root map_cell_area_m2"
            ) from exc
        if (
            not np.isfinite(causal_marginal_cell_area_m2)
            or causal_marginal_cell_area_m2 <= 0.0
        ):
            raise RuntimeError(
                "causal marginal Coverage labels require a finite positive "
                "root map_cell_area_m2"
            )
    else:
        # The value is provenance-only and must not make legacy collection
        # depend on a map-cell-area attribute that it never consumed.
        causal_marginal_cell_area_m2 = float("nan")
    privileged_semantic_grid = None
    if privileged_semantic_tiebreak:
        if visual_ontology_json is None:
            raise ValueError(
                "privileged semantic tie-break requires visual_ontology_json"
            )
        privileged_semantic_grid = _load_privileged_semantic_grid(
            env=env,
            ontology_json=visual_ontology_json,
        )
    recovery_values = (
        recovery_scene_index,
        recovery_attempt_index,
        recovery_protocol_sha256,
    )
    recovery_enabled = any(value is not None for value in recovery_values)
    if recovery_enabled:
        if not all(value is not None for value in recovery_values):
            raise ValueError("E1 recovery provenance arguments must be supplied together")
        if not random_start or initial_poses is None:
            raise ValueError("E1 recovery requires a deterministic random start")
        realized_initial_poses = [
            tuple(
                float(value)
                for value in np.asarray(env.robot_positions_dict[name]).reshape(-1)[:3]
            )
            for name in env.robot_names
        ]
    else:
        realized_initial_poses = []
    execution_horizon_provenance = _collector_execution_horizon_provenance(
        env,
        label_k=label_k,
        scan_spacing_m=float(rollout_distance_m),
    )
    _assert_formal_execution_horizon(
        execution_horizon_provenance,
        formal_launch_provenance,
    )
    execution_horizon_m = float(
        execution_horizon_provenance["actual_execution_horizon_m"]
    )

    # Extract map metadata for visualization
    _ox, _oy = float(env.visual_env.map_origin_xy[0]), float(env.visual_env.map_origin_xy[1])
    _res = float(env.visual_env.map_resolution)

    def _augment_snap(snap: dict) -> dict:
        snap["_ox"] = _ox
        snap["_oy"] = _oy
        snap["_res"] = _res
        return snap

    reset_state = _augment_snap(env.get_visualization_state())
    reset_coverage = float(reset_state.get("coverage_rate", 0.0))

    graph_builder = ScorerGraphBuilder(env)
    robot_names = list(env.robot_names)
    episode_cumulative_robot_coverage_masks: dict[str, np.ndarray] = {}
    _update_cumulative_robot_coverage_masks(
        env, episode_cumulative_robot_coverage_masks
    )

    def _attach_recovery(sample: MutableMapping[str, Any]) -> None:
        if not recovery_enabled:
            return
        assert initial_poses is not None
        assert recovery_scene_index is not None
        assert recovery_attempt_index is not None
        assert recovery_protocol_sha256 is not None
        attach_recovery_sample_provenance(
            sample,
            scene_index=int(recovery_scene_index),
            attempt_index=int(recovery_attempt_index),
            episode_seed=int(sample_seed),
            requested_initial_poses=initial_poses,
            realized_initial_poses=realized_initial_poses,
            robot_names=robot_names,
            recovery_protocol_sha256=str(recovery_protocol_sha256),
        )
    branch_cfg = EnvBranchConfig(
        env_kwargs=dict(env_kwargs),
        # Counterfactual branches must never open a second IPC client or
        # render candidate-conditioned RGB-D.  They restore/replay only the
        # Lite state; the one causal visual history belongs to the frozen
        # decision snapshot in the root environment.
        with_vision=False,
        robot_names=tuple(robot_names),
        rollout_mode=rollout_mode,
        step_seconds=labeler.step_seconds,
        rollout_distance_m=float(rollout_distance_m),
        initial_poses=initial_poses,
        # Capture the real post-reset comm state: build_branch_env overwrites
        # the branch env with these, so the dataclass defaults ((0,0)/0.0)
        # must never reach a branch or every comm/QoS label is measured
        # against a base station at the world origin.
        last_update_time=float(getattr(env, "_last_update_time", 0.0) or 0.0),
        base_station_xy=tuple(float(v) for v in getattr(env, "_base_station_xy", (0.0, 0.0))),
    )
    rollout_logs: list[dict[str, Any]] = []
    samples: list[Dict[str, Any]] = []
    executed_targets: list[dict[str, tuple[float, float] | None]] = []
    astar_fn = _make_astar_distance_fn(env)
    visual_encoder = None
    visual_fuser = None
    g4_oracle_contract = None
    visual_frame_history: Dict[str, dict[str, Any]] = {}
    if visual_world_belief:
        if not segformer_checkpoint or not visual_ontology_json:
            raise ValueError(
                "visual_world_belief requires SegFormer checkpoint and ontology"
            )
        visual_encoder = _load_visual_encoder(
            segformer_checkpoint,
            visual_ontology_json,
            device=str(segformer_device),
        )
        if visual_semantic_source == "habitat_gt_g4_oracle":
            if not allow_g4_gt_semantic_oracle:
                raise ValueError("G4 GT semantic oracle was not explicitly acknowledged")
            g4_oracle_contract = _load_g4_oracle_contract(
                env=env,
                ontology_json=visual_ontology_json,
                encoder=visual_encoder,
            )
        elif visual_semantic_source != "segformer":
            raise ValueError(
                f"unsupported visual semantic source {visual_semantic_source!r}"
            )
        visual_fuser = TeamWorldBeliefFuser(
            feature_channels=int(visual_encoder.feature_channels),
            semantic_channels=int(visual_encoder.semantic_channels),
            encoder=visual_encoder,
            allow_gt_g4_oracle=g4_oracle_contract is not None,
        )
        _extend_causal_visual_history(
            visual_frame_history,
            snapshot=reset_state,
            robot_names=robot_names,
            encoder=visual_encoder,
            semantic_source=visual_semantic_source,
            g4_oracle_contract=g4_oracle_contract,
        )

    for step_idx in range(max(1, int(episode_steps))):
        _update_cumulative_robot_coverage_masks(
            env, episode_cumulative_robot_coverage_masks
        )
        logger.info("step_begin seed=%d step=%d main=%s", int(sample_seed), int(step_idx), json.dumps(_to_jsonable(_state_signature(env, robot_names)), ensure_ascii=False))
        graph_data = graph_builder.build_graph(env)
        num_frontiers = int(graph_data["frontier"].x.size(0))
        if num_frontiers <= 0:
            break

        valid_mask = _valid_mask_from_env(env, robot_names, num_frontiers)
        if not _has_any_valid_action(valid_mask):
            logger.info(
                "episode_stop_no_valid_action seed=%d step=%d",
                int(sample_seed),
                int(step_idx),
            )
            break
        # Freeze the deployment active mask before either teacher path sees it.
        # Corrected Track B derives a separate de-duplicated [N,M+N]
        # score_valid_mask, while Track A must retain this original [N,M]
        # denominator even when a public active target overlaps private KEEP.
        deployment_action_mask = valid_mask.detach().cpu().clone()
        belief_astar_distance_m, belief_astar_distance_mask = _belief_astar_distance_matrix(
            env,
            robot_names,
            num_frontiers,
        )
        frontier_distance_to_base_norm, decision_comm_rule_risk = _decision_comm_rule_matrices(
            env,
            robot_names,
            num_frontiers,
            belief_astar_distance_m,
            execution_horizon_m=execution_horizon_m,
        )

        with torch.no_grad():
            modelless_robot_emb = torch.zeros((len(robot_names), 128), dtype=torch.float32)
            modelless_frontier_emb = torch.zeros((num_frontiers, 64), dtype=torch.float32)
            history_data = build_lite_history_batch(
                env,
                robot_names,
                modelless_robot_emb,
                modelless_frontier_emb,
                use_richer_history=True,
                include_consequence_geometry=bool(consequence_geometry_features),
                include_gain_path_visibility=bool(gain_path_visibility_features),
                include_gain_path_patch=bool(gain_path_patch_features),
                include_gain_physical_contract=bool(gain_physical_upper_contract),
                belief_astar_distance_m=belief_astar_distance_m,
                consequence_execution_horizon_m=execution_horizon_m,
                consequence_scan_spacing_m=float(rollout_distance_m),
                gain_path_patch_size=int(spatial_patch_size),
                gain_path_patch_resolution_m=float(spatial_patch_resolution_m),
                gain_patch_eligible_channel=int(gain_patch_eligible_channel),
            )
        gain_visibility_provenance = None
        if gain_path_visibility_features:
            from graph_scorer.consequence_features import (
                gain_path_visibility_provenance as build_gain_visibility_provenance,
            )

            gain_visibility_provenance = build_gain_visibility_provenance(
                env,
                execution_horizon_m=execution_horizon_m,
                scan_spacing_m=float(rollout_distance_m),
            )
        gain_patch_provenance = None
        if gain_path_patch_features:
            from graph_scorer.consequence_features import (
                gain_path_patch_provenance as build_gain_patch_provenance,
            )

            gain_patch_provenance = build_gain_patch_provenance(
                env,
                execution_horizon_m=execution_horizon_m,
                scan_spacing_m=float(rollout_distance_m),
                patch_size=int(spatial_patch_size),
                patch_resolution_m=float(spatial_patch_resolution_m),
                eligible_channel=int(gain_patch_eligible_channel),
            )
            if gain_physical_upper_contract:
                if not isinstance(gain_patch_provenance, Mapping):
                    raise ValueError(
                        "Gain physical-upper collection requires patch provenance"
                    )
                history_provenance = history_data.get(
                    "gain_path_patch_provenance"
                )
                if history_provenance != gain_patch_provenance:
                    raise ValueError(
                        "history and serialized Gain patch provenance disagree"
                    )
        locked_targets, steps_since_last_switch, locked_target_valid = _history_locked_targets(history_data, robot_names)

        labels = labeler.init_label_tensors(len(robot_names), num_frontiers)
        selected_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        # Cells whose one-step consequence was actually branch-evaluated.
        # Training must never see a selected-but-unevaluated cell (zero-stub labels).
        evaluated_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        # Independent causal Coverage target.  This never replaces the legacy
        # treatment-only local-gain label above/below; its own mask is true
        # only after a paired idle-vs-candidate branch passes all checks.
        causal_marginal_coverage_gain = torch.zeros_like(
            valid_mask, dtype=torch.float32
        )
        causal_marginal_coverage_mask = torch.zeros_like(
            valid_mask, dtype=torch.bool
        )
        causal_marginal_failure_counts: dict[str, int] = {}
        causal_marginal_attempted_cells = 0
        causal_marginal_branch_seed_records: list[dict[str, int]] = []
        causal_marginal_snapshot_id: str | None = None
        track_a_locked_feasible = torch.tensor(
            [
                bool(locked_target_valid.get(name, False))
                and locked_targets.get(name) is not None
                for name in robot_names
            ],
            dtype=torch.bool,
        )
        track_a_same_as_locked = torch.zeros_like(valid_mask, dtype=torch.bool)
        track_a_keep_frontier_index = torch.full(
            (len(robot_names),), -1, dtype=torch.long
        )
        track_a_keep_measured = torch.zeros(
            (len(robot_names),), dtype=torch.bool
        )
        track_a_keep_outcomes = torch.zeros(
            (len(robot_names), len(PHYSICAL_SWITCH_COMPONENTS)),
            dtype=torch.float32,
        )
        track_a_keep_outcome_measured = torch.zeros_like(
            track_a_keep_outcomes, dtype=torch.bool
        )
        public_keep_identity = None
        if track_a_keep_switch:
            active_targets = [
                (index, _frontier_centroid_xy(frontier))
                for index, frontier in enumerate(
                    list(getattr(env, "selected_frontiers", []) or [])[
                        :num_frontiers
                    ]
                )
            ]
            if len(active_targets) != num_frontiers:
                raise RuntimeError(
                    "Track-A public frontier list does not match graph column count"
                )
            locked_xy_tensor = torch.zeros(
                (len(robot_names), 2), dtype=torch.float64
            )
            for robot_idx, robot_name in enumerate(robot_names):
                locked_xy = locked_targets.get(robot_name)
                if locked_xy is not None:
                    locked_xy_tensor[robot_idx] = torch.tensor(
                        [float(locked_xy[0]), float(locked_xy[1])],
                        dtype=torch.float64,
                    )
            public_keep_identity = build_public_keep_identity(
                [xy for _, xy in active_targets],
                deployment_action_mask,
                locked_xy_tensor,
                track_a_locked_feasible,
                tolerance_m=float(switch_match_tolerance_m),
                provenance={
                    "source": "collector_pre_decision_public_frontier_order",
                    "teacher_labels_used": False,
                    "after_state_used": False,
                },
            )
            track_a_same_as_locked = public_keep_identity.public_same_mask.clone()
            track_a_keep_frontier_index = (
                public_keep_identity.public_keep_index.clone()
            )
        gain_discovery_patch_counts_tensor = None
        gain_discovery_patch_mask = None
        gain_discovery_patch_total_opened = None
        if gain_path_patch_features:
            patch = history_data["gain_path_patch"]
            gain_discovery_patch_counts_tensor = torch.zeros(
                (*valid_mask.shape, int(patch.shape[-2]), int(patch.shape[-1])),
                dtype=torch.uint8,
            )
            gain_discovery_patch_mask = torch.zeros_like(
                valid_mask,
                dtype=torch.bool,
            )
            gain_discovery_patch_total_opened = torch.zeros_like(
                valid_mask,
                dtype=torch.int32,
            )
        selected_targets: dict[str, list[tuple[int, tuple[float, float]]]] = {name: [] for name in robot_names}
        battery_drain = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        motion_energy_wh = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        nominal_motion_energy_wh = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        compute_cost = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        comm_quality = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        comm_risk = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        # This is computed strictly from the decision-time server-belief graph.
        # Branch after-state QoS must never enter the analytic baseline.
        comm_rule_risk = decision_comm_rule_risk
        future_comm_latency_ms = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        future_comm_quality_mean_k = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        future_comm_quality_min_k = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        future_comm_packet_loss_rate_k = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        future_comm_blackout_ratio = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        future_comm_status_fresh = torch.zeros(len(robot_names), num_frontiers, dtype=torch.float32)
        # Strict physical-label panels are opt-in.  Keep their tensors out of
        # legacy collections so the old schema/bytes remain unchanged.  The
        # masks below distinguish an actually replayed branch from an
        # unmeasured or unreachable candidate; zeros are never promoted to
        # supervision by the sidecar builder.
        strict_travel_executed_cost_m = (
            torch.zeros_like(valid_mask, dtype=torch.float32)
            if travel_overhead_sidecar
            else None
        )
        strict_travel_target_reached = (
            torch.zeros_like(valid_mask, dtype=torch.bool)
            if travel_overhead_sidecar
            else None
        )
        strict_travel_branch_measured = (
            torch.zeros_like(valid_mask, dtype=torch.bool)
            if travel_overhead_sidecar
            else None
        )
        strict_comm_latency_by_step = (
            torch.zeros(
                len(robot_names), num_frontiers, int(strict_comm_k), dtype=torch.float32
            )
            if communication_k_step_sidecar
            else None
        )
        strict_comm_packet_loss_by_step = (
            torch.zeros_like(strict_comm_latency_by_step)
            if strict_comm_latency_by_step is not None
            else None
        )
        strict_comm_blackout_by_step = (
            torch.zeros_like(strict_comm_latency_by_step)
            if strict_comm_latency_by_step is not None
            else None
        )
        strict_comm_status_fresh_by_step = (
            torch.zeros_like(strict_comm_latency_by_step)
            if strict_comm_latency_by_step is not None
            else None
        )
        strict_comm_branch_measured = (
            torch.zeros_like(valid_mask, dtype=torch.bool)
            if communication_k_step_sidecar
            else None
        )

        before_step = env.get_visualization_state()
        decision_hard_value = before_step.get("global_map")
        decision_hard_map = (
            None
            if decision_hard_value is None
            else np.asarray(decision_hard_value).copy()
        )
        if visual_world_belief:
            assert visual_encoder is not None
            _extend_causal_visual_history(
                visual_frame_history,
                snapshot=before_step,
                robot_names=robot_names,
                encoder=visual_encoder,
                semantic_source=visual_semantic_source,
                g4_oracle_contract=g4_oracle_contract,
            )
        step_state_snapshot = env.snapshot_state() if hasattr(env, "snapshot_state") else None
        causal_marginal_state_signature = (
            None
            if not bool(causal_marginal_coverage_labels)
            or step_state_snapshot is None
            else _state_signature(env, robot_names)
        )
        if bool(causal_marginal_coverage_labels) and step_state_snapshot is None:
            raise RuntimeError(
                "causal marginal Coverage labels require snapshot_state/restore_state"
            )
        if causal_marginal_state_signature is not None:
            causal_marginal_snapshot_id = _causal_marginal_snapshot_id(
                scene=(
                    str(scene)
                    if scene is not None
                    else (
                        None
                        if resolved_scene_glb is None
                        else str(resolved_scene_glb)
                    )
                ),
                sample_seed=int(sample_seed),
                episode_index=int(episode_index),
                episode_step=int(step_idx),
                state_signature=causal_marginal_state_signature,
            )
        formal_exact_2r = bool(
            sampling_strategy == "team_choice_teacher"
            and team_corrected_exact
            and len(robot_names) == 2
        )
        if formal_exact_2r and step_state_snapshot is None:
            raise RuntimeError(
                "corrected exact 2R requires snapshot_state/restore_state support"
            )
        if track_a_keep_switch and step_state_snapshot is None:
            raise RuntimeError(
                "Track-A requires snapshot_state/restore_state support"
            )
        if rollout_noise_enabled and step_state_snapshot is None:
            raise RuntimeError(
                "rollout noise replay requires snapshot_state/restore_state support"
            )
        decision_state_signature = (
            _state_signature(env, robot_names)
            if track_a_keep_switch or formal_exact_2r or rollout_noise_enabled
            else None
        )
        track_a_state_signature = (
            decision_state_signature if track_a_keep_switch else None
        )
        locked_candidate_injections: dict[str, bool] = {name: False for name in robot_names}
        locked_candidate_available: dict[str, bool] = {name: False for name in robot_names}
        locked_candidate_selected: dict[str, bool] = {name: False for name in robot_names}

        for i, robot_name in enumerate(robot_names):
            rank_scores = (
                _utility_rank_scores(env, robot_name, int(valid_mask.shape[1]))
                if candidate_ranking == "utility"
                else None
            )
            selected_indices = _select_frontier_indices(
                valid_mask[i],
                top_k=top_k,
                random_k=random_k,
                rng=rng,
                rank_scores=rank_scores,
                exhaustive=bool(track_a_keep_switch),
            )
            selected_indices = _ensure_greedy_nearest(
                selected_indices,
                env,
                robot_name,
                valid_mask[i],
            )
            for j in selected_indices:
                selected_mask[i, j] = True
                pair_frontiers = env.selected_frontiers
                if j >= len(pair_frontiers):
                    continue
                frontier = pair_frontiers[j]
                target_xy = (float(frontier.centroid.x), float(frontier.centroid.y))
                selected_targets[robot_name].append((int(j), target_xy))
            if inject_locked_target_candidate:
                locked_candidate_injections[robot_name] = _ensure_locked_target_candidate(
                    robot_name=robot_name,
                    selected_targets=selected_targets,
                    selected_mask=selected_mask,
                    valid_row=valid_mask[i],
                    locked_targets=locked_targets,
                    frontier_candidates=list(getattr(env, "selected_frontiers", []) or []),
                    robot_idx=i,
                    tol=float(switch_match_tolerance_m),
                )
            available, selected = _locked_target_candidate_status(
                robot_name=robot_name,
                selected_targets=selected_targets,
                valid_row=valid_mask[i],
                locked_targets=locked_targets,
                frontier_candidates=list(getattr(env, "selected_frontiers", []) or []),
                tol=float(switch_match_tolerance_m),
            )
            locked_candidate_available[robot_name] = available
            locked_candidate_selected[robot_name] = selected

        rollout_base_action = None
        rollout_base_candidate_injected = {
            name: False for name in robot_names
        }
        if teacher_scoring_mode in {"rollout_marginal", "rollout_path_auc"}:
            (
                rollout_base_action,
                rollout_base_candidate_injected,
            ) = _inject_costutil_base_candidates(
                env=env,
                robot_names=robot_names,
                valid_mask=valid_mask,
                selected_mask=selected_mask,
                selected_targets=selected_targets,
            )

        decision_pocket_cells: dict[tuple[int, int], np.ndarray] = {}
        if require_transition_pocket_sidecar and decision_hard_map is None:
            raise RuntimeError(
                "required transition pocket sidecar has no decision-time hard map"
            )
        if decision_hard_map is not None:
            for robot_index, robot_name in enumerate(robot_names):
                for frontier_index, target_xy in selected_targets.get(
                    robot_name, []
                ):
                    try:
                        decision_pocket_cells[(robot_index, int(frontier_index))] = (
                            _freeze_decision_pocket_cells(
                                env,
                                target_xy,
                                decision_hard_map,
                            )
                        )
                    except Exception:
                        if require_transition_pocket_sidecar:
                            raise RuntimeError(
                                "required decision-time frontier pocket freeze failed "
                                f"for seed={int(sample_seed)} step={int(step_idx)} "
                                f"robot={robot_name} frontier={int(frontier_index)}"
                            )
                        logger.warning(
                            "decision-time frontier pocket freeze failed "
                            "seed=%d step=%d robot=%s frontier=%d",
                            int(sample_seed),
                            int(step_idx),
                            str(robot_name),
                            int(frontier_index),
                            exc_info=True,
                        )

        if (
            step_state_snapshot is not None
            and causal_marginal_state_signature is not None
            and causal_marginal_snapshot_id is not None
        ):
            causal_marginal_env_builder = _build_planner_env_builder(
                branch_cfg,
                executed_targets=executed_targets,
                state_snapshot=step_state_snapshot,
                root_env=env,
            )
            for robot_index, robot_name in enumerate(robot_names):
                for frontier_index, target_xy in selected_targets.get(
                    robot_name, []
                ):
                    causal_marginal_attempted_cells += 1
                    branch_seed = _derive_causal_marginal_branch_seed(
                        snapshot_id=causal_marginal_snapshot_id,
                        sample_seed=int(sample_seed),
                        robot_index=int(robot_index),
                        frontier_index=int(frontier_index),
                    )
                    causal_marginal_branch_seed_records.append(
                        {
                            "robot_index": int(robot_index),
                            "frontier_index": int(frontier_index),
                            "branch_seed": int(branch_seed),
                        }
                    )
                    measured = (
                        _measure_causal_marginal_unknown_to_known_gain(
                            env_builder=causal_marginal_env_builder,
                            root_env=env,
                            expected_state_signature=(
                                causal_marginal_state_signature
                            ),
                            robot_names=robot_names,
                            candidate_robot=robot_name,
                            candidate_target_xy=(
                                float(target_xy[0]),
                                float(target_xy[1]),
                            ),
                            locked_targets=locked_targets,
                            locked_target_valid=locked_target_valid,
                            pocket_cells=decision_pocket_cells.get(
                                (robot_index, int(frontier_index))
                            ),
                            branch_seed=int(branch_seed),
                            label_k=int(label_k),
                            rollout_mode=str(rollout_mode),
                            rollout_distance_m=float(rollout_distance_m),
                            step_seconds=float(labeler.step_seconds),
                            expected_cell_area_m2=(
                                causal_marginal_cell_area_m2
                            ),
                        )
                    )
                    if bool(measured["measured"]):
                        causal_marginal_coverage_gain[
                            robot_index, int(frontier_index)
                        ] = float(measured["value_m2"])
                        causal_marginal_coverage_mask[
                            robot_index, int(frontier_index)
                        ] = True
                    else:
                        reason = str(measured["reason"])
                        causal_marginal_failure_counts[reason] = (
                            causal_marginal_failure_counts.get(reason, 0) + 1
                        )
        elif bool(causal_marginal_coverage_labels):
            causal_marginal_attempted_cells = sum(
                len(selected_targets.get(name, ())) for name in robot_names
            )
            if causal_marginal_attempted_cells:
                causal_marginal_failure_counts["snapshot_unavailable"] = int(
                    causal_marginal_attempted_cells
                )

        causal_marginal_coverage_provenance = {
            **CAUSAL_MARGINAL_COVERAGE_REQUIRED_PROVENANCE,
            "formula": (
                "max(0,treatment_pocket_known_after-"
                "baseline_pocket_known_after)*map_cell_area_m2"
            ),
            "snapshot_id": causal_marginal_snapshot_id,
            "snapshot_source": "frozen_pre_decision_snapshot_state",
            "branch_isolation": "independent_env_same_frozen_snapshot_per_arm",
            "branch_constructor": "root_fork_or_fresh_env_snapshot_restore",
            "teammate_action_source": "decision_time_history_locked_targets",
            "pocket_source": "same_decision_time_frozen_unknown_cell_set",
            "common_random_numbers": True,
            "branch_seed_schema": CAUSAL_MARGINAL_COVERAGE_SEED_SCHEMA,
            "branch_seed_records_sha256": _canonical_sha256(
                causal_marginal_branch_seed_records
            ),
            "horizon_repeat_count": int(label_k),
            "execution_horizon_m": float(execution_horizon_m),
            "rollout_mode": str(rollout_mode),
            "rollout_distance_m": float(rollout_distance_m),
            "step_seconds": float(labeler.step_seconds),
            "map_cell_area_m2": (
                None
                if not np.isfinite(causal_marginal_cell_area_m2)
                else float(causal_marginal_cell_area_m2)
            ),
            "attempted_cells": int(causal_marginal_attempted_cells),
            "measured_cells": int(causal_marginal_coverage_mask.sum().item()),
            "failure_counts": dict(sorted(causal_marginal_failure_counts.items())),
        }

        if sampling_strategy != "team_choice_teacher" or track_a_keep_switch:
            # Phase A optimization: create one root env for this step, fork it
            # for each candidate instead of creating env + replaying history.
            _fork_root = build_branch_env(
                branch_cfg,
                make_env_fn=_make_env,
                step_fn=_env_step_with_mode,
                executed_targets=executed_targets,
                action_prefix=(),
                state_snapshot=step_state_snapshot,
            )
            try:
                for i, robot_name in enumerate(robot_names):
                    for j, target_xy in selected_targets.get(robot_name, []):
                        if track_a_keep_switch:
                            env_pair = _build_frozen_track_a_branch(
                                branch_cfg=branch_cfg,
                                executed_targets=executed_targets,
                                state_snapshot=step_state_snapshot,
                            )
                        else:
                            env_pair = build_branch_env(
                                branch_cfg,
                                make_env_fn=_make_env,
                                step_fn=_env_step_with_mode,
                                executed_targets=executed_targets,
                                action_prefix=(),
                                state_snapshot=None,
                                root_env=None,
                            )
                        try:
                            logger.info("eval_replay_built seed=%d step=%d robot=%s frontier=%d branch=%s", int(sample_seed), int(step_idx), str(robot_name), int(j), json.dumps(_to_jsonable(_state_signature(env_pair, robot_names)), ensure_ascii=False))
                            before_pair = _augment_snap(env_pair.get_visualization_state())
                            if track_a_keep_switch:
                                branch_signature = _state_signature(env_pair, robot_names)
                                if branch_signature != track_a_state_signature:
                                    raise RuntimeError(
                                        "Track-A branch did not start from the frozen "
                                        "pre-decision snapshot"
                                    )
                            target_map = {name: None for name in robot_names}
                            if branch_others_policy == "locked":
                                # Interaction-aware labels: teammates keep heading to
                                # their locked targets during the branch instead of
                                # freezing, so the candidate's one-step consequence is
                                # measured under (approximate) simultaneous execution.
                                for other_name in robot_names:
                                    if other_name == robot_name:
                                        continue
                                    if locked_target_valid.get(other_name) and locked_targets.get(other_name) is not None:
                                        other_xy = locked_targets[other_name]
                                        target_map[other_name] = (float(other_xy[0]), float(other_xy[1]))
                            target_map[robot_name] = target_xy
                            logger.info("eval_step_before seed=%d step=%d robot=%s frontier=%d target=%s", int(sample_seed), int(step_idx), str(robot_name), int(j), json.dumps(_to_jsonable(target_map), ensure_ascii=False))
                            # Local-gain label: capture THIS frontier's unknown pocket
                            # (belief map, pre-execution) so we can count how much of
                            # it the rollout actually opens on the real merged map.
                            # Whole-map coverage_gain credits en-route scanning; this
                            # isolates the frontier's own exploration value.
                            pocket_cells = decision_pocket_cells.get((i, int(j)))
                            pocket_known_before = 0
                            gain_patch_before_grid = None
                            if gain_path_patch_features:
                                gain_patch_before_grid = _gain_discovery_label_grid(
                                    env_pair
                                )
                            if pocket_cells is not None:
                                try:
                                    pocket_known_before = env_pair.pocket_known_count(
                                        pocket_cells
                                    )
                                except Exception:
                                    logger.warning(
                                        "decision-time pocket count failed "
                                        "seed=%d step=%d robot=%s frontier=%d",
                                        int(sample_seed),
                                        int(step_idx),
                                        str(robot_name),
                                        int(j),
                                        exc_info=True,
                                    )
                                    pocket_cells = None
                            # Strict Communication keeps the complete QoS
                            # trace instead of only the endpoint.  The trace
                            # is sampled after each fixed-target environment
                            # step from the branch's server-facing state; no
                            # continuation policy or post-branch state is fed
                            # back into the student input.
                            branch_comm_latency: list[float] = []
                            branch_comm_packet_loss: list[float] = []
                            branch_comm_blackout: list[float] = []
                            branch_comm_status_fresh: list[float] = []
                            for branch_step in range(label_k):
                                _env_step_with_mode(
                                    env_pair,
                                    target_map,
                                    mode=rollout_mode,
                                    step_seconds=labeler.step_seconds,
                                    rollout_distance_m=rollout_distance_m,
                                )
                                if communication_k_step_sidecar:
                                    step_snapshot = env_pair.get_visualization_state()
                                    step_agent = (
                                        step_snapshot.get("agents", {})
                                    ).get(robot_name, {})
                                    (
                                        step_latency,
                                        step_packet_loss,
                                        step_blackout,
                                        step_status_fresh,
                                    ) = _strict_comm_observation(
                                        step_agent,
                                        source=(
                                            f"seed={int(sample_seed)} step={int(step_idx)} "
                                            f"robot={robot_name} frontier={int(j)} "
                                            f"branch_step={int(branch_step)}"
                                        ),
                                    )
                                    branch_comm_latency.append(step_latency)
                                    branch_comm_packet_loss.append(step_packet_loss)
                                    branch_comm_blackout.append(step_blackout)
                                    branch_comm_status_fresh.append(step_status_fresh)
                            after_pair = _augment_snap(env_pair.get_visualization_state())
                            logger.info("eval_step_after seed=%d step=%d robot=%s frontier=%d branch=%s", int(sample_seed), int(step_idx), str(robot_name), int(j), json.dumps(_to_jsonable(_state_signature(env_pair, robot_names)), ensure_ascii=False))

                            pair = labeler.label_pair_from_snapshots(before_pair, after_pair, robot_name, target_xy, astar_distance_fn=astar_fn)
                            if travel_overhead_sidecar:
                                assert strict_travel_executed_cost_m is not None
                                assert strict_travel_target_reached is not None
                                assert strict_travel_branch_measured is not None
                                strict_travel_executed_cost_m[i, j] = float(
                                    pair["future_executed_path_length"]
                                )
                                strict_travel_target_reached[i, j] = _strict_branch_target_reached(
                                    after_pair,
                                    robot_name,
                                    target_xy,
                                    tolerance_m=float(labeler.observe_tolerance_m),
                                )
                                strict_travel_branch_measured[i, j] = True
                            if communication_k_step_sidecar:
                                assert strict_comm_latency_by_step is not None
                                assert strict_comm_packet_loss_by_step is not None
                                assert strict_comm_blackout_by_step is not None
                                assert strict_comm_status_fresh_by_step is not None
                                assert strict_comm_branch_measured is not None
                                if len(branch_comm_latency) != int(strict_comm_k):
                                    raise RuntimeError(
                                        "strict Communication branch trace length "
                                        "does not match communication_k_steps"
                                    )
                                strict_comm_latency_by_step[i, j] = torch.as_tensor(
                                    branch_comm_latency, dtype=torch.float32
                                )
                                strict_comm_packet_loss_by_step[i, j] = torch.as_tensor(
                                    branch_comm_packet_loss, dtype=torch.float32
                                )
                                strict_comm_blackout_by_step[i, j] = torch.as_tensor(
                                    branch_comm_blackout, dtype=torch.float32
                                )
                                strict_comm_status_fresh_by_step[i, j] = torch.as_tensor(
                                    branch_comm_status_fresh, dtype=torch.float32
                                )
                                strict_comm_branch_measured[i, j] = True
                            if pocket_cells is not None:
                                cell_area = float(env_pair.map_cell_area_m2)
                                opened_cells = max(0, env_pair.pocket_known_count(pocket_cells) - pocket_known_before)
                                pair["target_local_unknown_to_known_gain"] = float(opened_cells) * cell_area
                                pair["target_local_pocket_area_m2"] = float(pocket_cells.shape[0]) * cell_area
                                pair["target_local_unknown_to_known_gain_mask"] = True
                                if (
                                    gain_path_patch_features
                                    and gain_patch_before_grid is not None
                                ):
                                    from graph_scorer.consequence_features import (
                                        gain_discovery_patch_counts,
                                    )

                                    anchor = history_data[
                                        "gain_path_patch_anchor_grid"
                                    ][i, j].detach().cpu()
                                    after_grid = _gain_discovery_label_grid(env_pair)
                                    if after_grid is not None and bool(
                                        (anchor >= 0).all()
                                    ):
                                        counts, captured, total_opened = (
                                            gain_discovery_patch_counts(
                                                gain_patch_before_grid,
                                                after_grid,
                                                np.asarray(pocket_cells),
                                                anchor.tolist(),
                                                native_resolution_m=float(
                                                    np.sqrt(cell_area)
                                                ),
                                                patch_size=int(spatial_patch_size),
                                                patch_resolution_m=float(
                                                    spatial_patch_resolution_m
                                                ),
                                                decision_hidden_grid=decision_hard_map,
                                            )
                                        )
                                        assert gain_discovery_patch_counts_tensor is not None
                                        assert gain_discovery_patch_mask is not None
                                        assert gain_discovery_patch_total_opened is not None
                                        gain_discovery_patch_counts_tensor[i, j] = counts
                                        gain_discovery_patch_total_opened[i, j] = int(
                                            total_opened
                                        )
                                        # Pixel supervision is valid only when the
                                        # fixed raster contains every opened pocket
                                        # cell and exactly conserves the scalar label.
                                        gain_discovery_patch_mask[i, j] = bool(
                                            captured == total_opened
                                            and total_opened == int(opened_cells)
                                        )
                            else:
                                # Unmeasured, NOT zero: fabricated zeros are exactly the
                                # label-pollution failure mode; the mask keeps them out.
                                pair["target_local_unknown_to_known_gain_mask"] = False
                            # Phase B: skip future_k/comm rollout — one-step only.
                        finally:
                            try:
                                env_pair.close()
                            except Exception:
                                pass
                            if live_window is not None:
                                before_cov = float(before_pair.get("coverage_rate", 0.0))
                                after_cov = float(after_pair.get("coverage_rate", 0.0))
                                eval_gain = float(pair["future_coverage_gain"])
                                if robot_name in robot_names:
                                    live_window._selected_robot_index = robot_names.index(robot_name)
                                before_aug = _snapshot_with_eval_target(before_pair, robot_names, robot_name, target_xy)
                                live_window.update_slot(
                                    slot_index=int(slot_index),
                                    snapshot=before_aug,
                                    meta={
                                        "phase": "eval_before",
                                        "robot": str(robot_name),
                                        "frontier": int(j),
                                        "target": f"({target_xy[0]:.1f},{target_xy[1]:.1f})",
                                        "cov": round(before_cov, 4),
                                    },
                                    force_draw=True,
                                )
                                live_window.pump_events(0.5)
                                after_aug = _snapshot_with_eval_target(after_pair, robot_names, robot_name, target_xy)
                                live_window.update_slot(
                                    slot_index=int(slot_index),
                                    snapshot=after_aug,
                                    meta={
                                        "phase": "eval_after",
                                        "robot": str(robot_name),
                                        "frontier": int(j),
                                        "target": f"({target_xy[0]:.1f},{target_xy[1]:.1f})",
                                        "cov": round(after_cov, 4),
                                        "gain": round(eval_gain, 4),
                                    },
                                    force_draw=True,
                                )
                                live_window.pump_events(0.5)
                                main_snap = env.get_visualization_state()
                                live_window.update_slot(
                                    slot_index=int(slot_index),
                                    snapshot=main_snap,
                                    meta={
                                        "phase": "restore",
                                        "step": int(step_idx),
                                        "cov": round(float(main_snap.get("coverage_rate", 0.0)), 4),
                                    },
                                    force_draw=True,
                                )
                                live_window.pump_events(0.2)
                        labels["future_coverage_gain"][i, j] = float(pair["future_coverage_gain"])
                        labels["future_frontier_cluster_count_delta"][i, j] = float(pair["future_frontier_cluster_count_delta"])
                        labels["future_frontier_cluster_count_delta_ratio"][i, j] = float(pair["future_frontier_cluster_count_delta_ratio"])
                        labels["future_frontier_cluster_count_delta_abs"][i, j] = float(pair["future_frontier_cluster_count_delta_abs"])
                        labels["future_frontier_cluster_count_delta_abs_ratio"][i, j] = float(pair["future_frontier_cluster_count_delta_abs_ratio"])
                        labels["future_frontier_activity_count"][i, j] = float(pair["future_frontier_activity_count"])
                        labels["future_frontier_cleared_count"][i, j] = float(pair["future_frontier_cleared_count"])
                        labels["future_frontier_discovered_count"][i, j] = float(pair["future_frontier_discovered_count"])
                        labels["future_visited_region_delta"][i, j] = float(pair["future_visited_region_delta"])
                        labels["future_executed_path_length"][i, j] = float(pair["future_executed_path_length"])
                        labels["future_progress_rate"][i, j] = float(pair["future_progress_rate"])
                        labels["remaining_distance"][i, j] = float(pair["remaining_distance"])
                        labels["target_region_outcome"][i, j] = int(pair["target_region_outcome"])
                        labels["arrived_within_k"][i, j] = 0.0
                        labels["better_frontier_before_arrival_margin_k"][i, j] = 0.0
                        labels["better_frontier_after_arrival_margin_k"][i, j] = 0.0
                        labels["target_local_unknown_to_known_gain"][i, j] = float(pair.get("target_local_unknown_to_known_gain", 0.0))
                        labels["target_local_pocket_area_m2"][i, j] = float(pair.get("target_local_pocket_area_m2", 0.0))
                        labels["target_local_unknown_to_known_gain_mask"][i, j] = bool(pair.get("target_local_unknown_to_known_gain_mask", False))
                        before_agents = before_pair.get("agents", {})
                        after_agents = after_pair.get("agents", {})
                        b_agent = before_agents.get(robot_name, {})
                        a_agent = after_agents.get(robot_name, {})
                        b_bat = float(b_agent.get("battery_soc", 100.0) or 100.0)
                        a_bat = float(a_agent.get("battery_soc", 100.0) or 100.0)
                        b_cpu = float(b_agent.get("cpu_usage_percent", 0.0) or 0.0)
                        a_cpu = float(a_agent.get("cpu_usage_percent", 0.0) or 0.0)
                        battery_drain[i, j] = max(0.0, b_bat - a_bat)
                        dt_pair = max(float(after_pair.get("time_seconds", 0.0)) - float(before_pair.get("time_seconds", 0.0)), 1.0e-3)
                        before_resource = before_pair.get("resource_outputs", {}).get(robot_name, {})
                        after_resource = after_pair.get("resource_outputs", {}).get(robot_name, {})
                        before_motion_power = float(before_resource.get("motion_power_w", 0.0) or 0.0)
                        after_motion_power = float(after_resource.get("motion_power_w", before_motion_power) or before_motion_power)
                        mean_motion_power = 0.5 * (before_motion_power + after_motion_power)
                        path_length = max(float(pair["future_executed_path_length"]), 0.0)
                        nominal_motion_energy_wh[i, j] = path_length
                        if mean_motion_power <= 0.0:
                            mean_motion_power = max(path_length * 10.0, 0.0)
                        motion_energy_wh[i, j] = max(0.0, mean_motion_power * dt_pair / 3600.0)
                        compute_cost[i, j] = max(0.0, a_cpu - b_cpu)
                        a_risk = _comm_risk_from_agent(a_agent)
                        comm_quality[i, j] = 1.0 - a_risk
                        comm_risk[i, j] = a_risk
                        latency = float(a_agent.get("comm_latency_mean", a_agent.get("comm_latency_ms", 0.0)) or 0.0)
                        future_comm_latency_ms[i, j] = latency if np.isfinite(latency) else _COMM_MAX_LATENCY_MS
                        # NOTE: despite the _k suffix these are ONE-STEP after-state
                        # values, not k-step aggregates (the future-k comm rollout is
                        # deliberately skipped in Phase B). Keep experiment write-ups
                        # honest about this.
                        future_comm_quality_mean_k[i, j] = 1.0 - a_risk
                        future_comm_quality_min_k[i, j] = 1.0 - a_risk
                        future_comm_packet_loss_rate_k[i, j] = _packet_loss_from_agent(a_agent)
                        future_comm_blackout_ratio[i, j] = float(
                            np.clip(float(a_agent.get("comm_blackout_ratio", 0.0) or 0.0), 0.0, 1.0)
                        )
                        # ``pose_stale`` is an observed delivery consequence: the
                        # server status at branch end either reflects the robot's
                        # true post-action pose or remains stale.  It is stored
                        # separately and is not folded back into the QoS formula.
                        future_comm_status_fresh[i, j] = 0.0 if bool(a_agent.get("pose_stale", False)) else 1.0
                        evaluated_mask[i, j] = True

                        if visualize_rollout:
                            before_cov = float(before_pair.get("coverage_rate", 0.0))
                            after_cov = float(after_pair.get("coverage_rate", 0.0))
                            rollout_logs.append(
                                {
                                    "sample_seed": sample_seed,
                                    "scene": scene,
                                    "episode_step": int(step_idx),
                                    "robot": robot_name,
                                    "frontier_index": int(j),
                                    "target_xy": [float(target_xy[0]), float(target_xy[1])],
                                    "rollout_mode": rollout_mode,
                                    "step_seconds": labeler.step_seconds,
                                    "rollout_distance_m": float(rollout_distance_m),
                                    "reset_coverage": float(reset_coverage),
                                    "before_coverage": before_cov,
                                    "after_coverage": after_cov,
                                    "coverage_delta": float(after_cov - before_cov),
                                    "label": _to_jsonable(pair),
                                    "before_robot_positions": _to_jsonable(before_pair.get("robot_positions", {})),
                                    "after_robot_positions": _to_jsonable(after_pair.get("robot_positions", {})),
                                    "before_selected_frontiers": _to_jsonable(before_pair.get("selected_frontiers", [])),
                                    "after_selected_frontiers": _to_jsonable(after_pair.get("selected_frontiers", [])),
                                    "restored_coverage": float(before_step.get("coverage_rate", 0.0)),
                                }
                            )
            finally:
                try:
                    _fork_root.close()
                except Exception:
                    pass

            if track_a_keep_switch:
                assert track_a_state_signature is not None
                for robot_idx, robot_name in enumerate(robot_names):
                    if not bool(track_a_locked_feasible[robot_idx]):
                        continue
                    keep_col = int(track_a_keep_frontier_index[robot_idx])
                    if keep_col >= 0 and bool(evaluated_mask[robot_idx, keep_col]):
                        track_a_keep_measured[robot_idx] = True
                        track_a_keep_outcomes[robot_idx] = torch.tensor(
                            [
                                float(
                                    labels[
                                        "target_local_unknown_to_known_gain"
                                    ][robot_idx, keep_col]
                                ),
                                float(
                                    labels["future_executed_path_length"][
                                        robot_idx, keep_col
                                    ]
                                ),
                                float(comm_risk[robot_idx, keep_col]),
                                float(
                                    labels["future_progress_rate"][
                                        robot_idx, keep_col
                                    ]
                                ),
                                float(
                                    labels["remaining_distance"][
                                        robot_idx, keep_col
                                    ]
                                ),
                            ],
                            dtype=torch.float32,
                        )
                        track_a_keep_outcome_measured[robot_idx] = torch.tensor(
                            [
                                bool(
                                    labels[
                                        "target_local_unknown_to_known_gain_mask"
                                    ][robot_idx, keep_col]
                                ),
                                True,
                                True,
                                True,
                                True,
                            ],
                            dtype=torch.bool,
                        )
                        continue
                    locked_xy = locked_targets.get(robot_name)
                    if locked_xy is None:
                        continue
                    try:
                        keep_outcome, keep_channel_mask = (
                            _evaluate_track_a_keep_branch(
                                branch_cfg=branch_cfg,
                                executed_targets=executed_targets,
                                robot_names=robot_names,
                                robot_name=robot_name,
                                locked_target=(
                                    float(locked_xy[0]),
                                    float(locked_xy[1]),
                                ),
                                locked_targets=locked_targets,
                                locked_target_valid=locked_target_valid,
                                labeler=labeler,
                                label_k=int(label_k),
                                rollout_mode=str(rollout_mode),
                                rollout_distance_m=float(rollout_distance_m),
                                astar_fn=astar_fn,
                                expected_state_signature=track_a_state_signature,
                                state_snapshot=step_state_snapshot,
                                communication_k_step_sidecar=bool(
                                    communication_k_step_sidecar
                                ),
                                communication_k_steps=int(strict_comm_k),
                            )
                        )
                    except Exception:
                        logger.warning(
                            "Track-A KEEP branch failed seed=%d step=%d robot=%s",
                            int(sample_seed),
                            int(step_idx),
                            str(robot_name),
                            exc_info=True,
                        )
                        continue
                    track_a_keep_measured[robot_idx] = True
                    track_a_keep_outcomes[robot_idx] = keep_outcome
                    track_a_keep_outcome_measured[robot_idx] = keep_channel_mask

            if sampling_strategy != "team_choice_teacher":
                # Create a separate lightweight root for MPC tree search.
                # Eval loop branches need full resource simulation (battery,
                # comm) to compute training labels; MPC internal branches do
                # not. Corrected exact Track B has its own branch builder.
                _mpc_root = build_branch_env(
                    branch_cfg,
                    make_env_fn=_make_env,
                    step_fn=_env_step_with_mode,
                    executed_targets=executed_targets,
                    action_prefix=(),
                    state_snapshot=step_state_snapshot,
                )
                _mpc_root._lightweight_branch = True

        # In strict mode the Communication component consumed by Track-A is
        # the same declared k-step mean as the standalone sidecar.  Legacy
        # collections retain their endpoint values and never allocate this
        # branch trace.
        if communication_k_step_sidecar:
            assert strict_comm_latency_by_step is not None
            assert strict_comm_packet_loss_by_step is not None
            assert strict_comm_blackout_by_step is not None
            assert strict_comm_status_fresh_by_step is not None
            strict_comm_mean_risk = torch.maximum(
                torch.maximum(
                    (
                        strict_comm_latency_by_step - float(_COMM_BASE_LATENCY_MS)
                    )
                    / max(
                        float(_COMM_MAX_LATENCY_MS - _COMM_BASE_LATENCY_MS),
                        1.0e-6,
                    ),
                    strict_comm_packet_loss_by_step
                    / max(float(_COMM_MAX_PACKET_LOSS), 1.0e-6),
                ),
                strict_comm_blackout_by_step,
            ).clamp(0.0, 1.0).mean(dim=-1)
            comm_risk = strict_comm_mean_risk
            comm_quality = (1.0 - strict_comm_mean_risk).clamp(0.0, 1.0)
            future_comm_quality_mean_k = comm_quality.clone()
            future_comm_quality_min_k = (
                1.0
                - torch.maximum(
                    torch.maximum(
                        (
                            strict_comm_latency_by_step
                            - float(_COMM_BASE_LATENCY_MS)
                        )
                        / max(
                            float(_COMM_MAX_LATENCY_MS - _COMM_BASE_LATENCY_MS),
                            1.0e-6,
                        ),
                        strict_comm_packet_loss_by_step
                        / max(float(_COMM_MAX_PACKET_LOSS), 1.0e-6),
                    ),
                    strict_comm_blackout_by_step,
                ).clamp(0.0, 1.0).max(dim=-1).values
            ).clamp(0.0, 1.0)
            future_comm_latency_ms = strict_comm_latency_by_step.mean(dim=-1)
            future_comm_packet_loss_rate_k = (
                strict_comm_packet_loss_by_step.mean(dim=-1)
            )
            future_comm_blackout_ratio = strict_comm_blackout_by_step.mean(dim=-1)
            future_comm_status_fresh = strict_comm_status_fresh_by_step.mean(dim=-1)
            # A KEEP candidate may have been evaluated by the ordinary
            # Track-A branch loop.  Replace only its communication component
            # with the same k-step mean used for candidate rows; fallback KEEP
            # branches already return this value directly.
            if strict_comm_branch_measured is not None:
                for _robot_idx in range(len(robot_names)):
                    _keep_col = int(track_a_keep_frontier_index[_robot_idx])
                    if (
                        bool(track_a_keep_measured[_robot_idx])
                        and 0 <= _keep_col < num_frontiers
                        and bool(strict_comm_branch_measured[_robot_idx, _keep_col])
                    ):
                        track_a_keep_outcomes[_robot_idx, 2] = comm_risk[
                            _robot_idx, _keep_col
                        ]
            if strict_travel_branch_measured is not None:
                # Keep the raw path field aligned with the physical branch for
                # Track-A's absolute outcome matrix.  The strict Travel mask
                # below still excludes unreachable/invalid A* cells.
                labels["future_executed_path_length"] = torch.where(
                    strict_travel_branch_measured,
                    strict_travel_executed_cost_m,
                    labels["future_executed_path_length"],
                )
        if travel_overhead_sidecar:
            assert strict_travel_branch_measured is not None
            assert strict_travel_executed_cost_m is not None
            labels["future_executed_path_length"] = torch.where(
                strict_travel_branch_measured,
                strict_travel_executed_cost_m,
                labels["future_executed_path_length"],
            )

        comm_labels = {
            "comm_quality": comm_quality,
            "comm_risk": comm_risk,
            "comm_rule_risk": comm_rule_risk,
            "future_comm_latency_ms": future_comm_latency_ms,
            "future_comm_quality_mean_k": future_comm_quality_mean_k,
            "future_comm_quality_min_k": future_comm_quality_min_k,
            "future_comm_packet_loss_rate_k": future_comm_packet_loss_rate_k,
            "future_comm_blackout_ratio": future_comm_blackout_ratio,
            "future_comm_status_fresh": future_comm_status_fresh,
        }
        track_a_pair_labels = labels if track_a_keep_switch else None
        if track_a_pair_labels is None:
            track_a_branch_outcomes = None
            track_a_branch_outcome_measured = None
        else:
            (
                track_a_branch_outcomes,
                track_a_branch_outcome_measured,
            ) = _stack_track_a_branch_outcomes(
                track_a_pair_labels,
                comm_risk=comm_risk,
                evaluated_mask=evaluated_mask,
            )

        switch_regret_labels = None
        switch_regret_mask = None
        switch_risk_ij = None  # computed offline via post_process_switch_labels.py

        execute_target_map = {name: None for name in robot_names}
        execute_meta: dict[str, Any] = {}

        if sampling_strategy == "team_choice_teacher":
            planner_candidates = {
                robot_name: [FrontierCandidate(frontier_index=int(idx), target_xy=xy) for idx, xy in selected_targets.get(robot_name, [])]
                for robot_name in robot_names
            }
            locked_targets = (
                executed_targets[-1] if executed_targets else {name: None for name in robot_names}
            )
            active_target_xys = [
                _frontier_centroid_xy(frontier)
                for frontier in list(getattr(env, "selected_frontiers", []) or [])[
                    :num_frontiers
                ]
            ]
            active_physical_target_ids = [
                f"xy:{float(xy[0]):.6f}:{float(xy[1]):.6f}"
                for xy in active_target_xys
            ]
            locked_physical_target_ids = _bind_locked_physical_target_ids(
                robot_names=robot_names,
                locked_targets=locked_targets,
                active_target_xys=active_target_xys,
                active_physical_target_ids=active_physical_target_ids,
                tol=float(switch_match_tolerance_m),
            )
            planner_env_builder = _build_planner_env_builder(
                branch_cfg,
                executed_targets=executed_targets,
                state_snapshot=step_state_snapshot,
            )
            seeded_planner_env_builder = None
            exact_sample_provenance = None
            team_return_objective = (
                "rollout_path_auc"
                if teacher_scoring_mode == "rollout_path_auc"
                else "one_step"
            )
            team_path_auc_provenance = (
                path_auc_objective_provenance(
                    deadline_steps=int(episode_steps) - int(step_idx),
                    action_repeat=max(1, int(label_k)),
                )
                if team_return_objective == "rollout_path_auc"
                else None
            )
            if formal_exact_2r:
                assert decision_state_signature is not None
                raw_gap = before_step.get("camera_lidar_gap")
                gap_scene = (
                    str(raw_gap.get("scene", "")).strip()
                    if isinstance(raw_gap, Mapping)
                    else ""
                )
                scene_identity = (
                    gap_scene
                    or ("" if scene is None else str(scene).strip())
                    or (
                        ""
                        if resolved_scene_glb is None
                        else str(resolved_scene_glb).strip()
                    )
                    or "default-lite-scene"
                )
                exact_rank_seed = int(
                    sample_seed
                    if team_exact_rank_replay_seed is None
                    else team_exact_rank_replay_seed
                )
                exact_sample_provenance = (
                    _build_corrected_exact_sample_provenance(
                        scene=scene_identity,
                        episode=int(episode_index),
                        step=int(step_idx),
                        sample_seed=int(sample_seed),
                        rank_replay_seed=exact_rank_seed,
                        replay_count=int(team_exact_rank_replay_count),
                        state_signature=decision_state_signature,
                        active_physical_target_ids=active_physical_target_ids,
                        locked_physical_target_ids=locked_physical_target_ids,
                        rollout_mode=str(rollout_mode),
                        rollout_distance_m=float(rollout_distance_m),
                        execute_repeat=int(label_k),
                        return_formula_weights=(
                            {"coverage_auc_path_pp": 1.0}
                            if team_return_objective == "rollout_path_auc"
                            else {
                                "coverage_gain": 1.0,
                                "cleared_count": float(
                                    team_clear_bonus_tiebreak
                                ),
                                "remaining_distance_sum": -float(
                                    team_remain_penalty_tiebreak
                                ),
                                "all_private_idle_indicator": -float(
                                    team_idle_penalty
                                ),
                            }
                        ),
                        joint_return_formula_id=(
                            "deadline_team_union_coverage_auc_path_v1"
                            if team_return_objective == "rollout_path_auc"
                            else "o1_matched_one_step_v1"
                        ),
                        objective_provenance=team_path_auc_provenance,
                        execution_horizon_provenance=(
                            execution_horizon_provenance
                        ),
                        environment_source=(
                            f"{type(env).__module__}.{type(env).__qualname__}"
                        ),
                    )
                )
                seeded_planner_env_builder = (
                    _build_seeded_planner_env_builder(
                        branch_cfg,
                        executed_targets=executed_targets,
                        state_snapshot=step_state_snapshot,
                        expected_state_signature=decision_state_signature,
                    )
                )
            sampler = TeamChoiceTeacherSampler(
                robot_names=robot_names,
                labeler=labeler,
                env_builder=planner_env_builder,
                seeded_env_builder=seeded_planner_env_builder,
                step_fn=lambda planner_env, target_map: _env_step_with_mode(
                    planner_env,
                    target_map,
                    mode=rollout_mode,
                    step_seconds=labeler.step_seconds,
                    rollout_distance_m=rollout_distance_m,
                ),
                continuation_fn=(
                    _deadline_costutil_targets
                    if team_return_objective == "rollout_path_auc"
                    else None
                ),
                rollout_metric_fn=None,
                rollout_metric_factory=(
                    (
                        lambda _branch_env: _make_path_auc_team_metric(
                            episode_cumulative_robot_coverage_masks
                        )
                    )
                    if team_return_objective == "rollout_path_auc"
                    else None
                ),
                privileged_semantic_grid=privileged_semantic_grid,
                config=TeamChoiceTeacherConfig(
                    execute_repeat=int(label_k),
                    enforce_unique_frontiers=True,
                    max_root_joint_actions=int(team_max_root_joint_actions),
                    random_seed=int(sample_seed),
                    clear_bonus_tiebreak=float(team_clear_bonus_tiebreak),
                    remain_penalty_tiebreak=float(team_remain_penalty_tiebreak),
                    idle_penalty=float(team_idle_penalty),
                    switch_replan_cost=float(
                        switch_replan_cost if use_teacher_switch_penalty else 0.0
                    ),
                    switch_margin=float(
                        switch_margin if use_teacher_switch_penalty else 0.0
                    ),
                    switch_match_tolerance_m=float(switch_match_tolerance_m),
                    corrected_exact=bool(team_corrected_exact),
                    exact_rank_replay_count=int(team_exact_rank_replay_count),
                    exact_rank_target_matrix=str(team_exact_rank_target_matrix),
                    exact_rank_train_return_iqr=team_exact_rank_train_return_iqr,
                    exact_rank_alpha=float(team_exact_rank_alpha),
                    exact_rank_replay_seed=team_exact_rank_replay_seed,
                    return_objective=team_return_objective,
                    rollout_deadline_steps=(
                        int(episode_steps) - int(step_idx)
                    ),
                    rollout_step_seconds=float(labeler.step_seconds),
                    transition_pocket_sidecar_enabled=bool(
                        transition_pocket_sidecar
                    ),
                    transition_pocket_sidecar_required=bool(
                        require_transition_pocket_sidecar
                    ),
                    privileged_semantic_tiebreak_enabled=bool(
                        privileged_semantic_tiebreak
                    ),
                ),
            )
            planner_result = sampler.plan(
                valid_mask=valid_mask,
                current_candidates=planner_candidates,
                astar_distance_fn=astar_fn,
                locked_targets=locked_targets,
                active_physical_target_ids=(
                    active_physical_target_ids if team_corrected_exact else None
                ),
                locked_physical_target_ids=(
                    locked_physical_target_ids if team_corrected_exact else None
                ),
                sample_provenance=exact_sample_provenance,
                decision_pocket_cells=(
                    decision_pocket_cells
                    if transition_pocket_sidecar
                    else None
                ),
            )
            labels = planner_result.labels
            sample_labels = _select_team_choice_top_level_labels(
                planner_labels=labels,
                track_a_labels=track_a_pair_labels,
                corrected_exact=bool(team_corrected_exact),
            )
            loss_mask = planner_result.label_mask & valid_mask
            execute_target_map = planner_result.execution_targets
            execute_meta = {
                robot_name: {
                    "chosen_frontier_index": int(planner_result.execution_frontier_indices.get(robot_name, -1)),
                    "chosen_target_xy": None if execute_target_map.get(robot_name) is None else [
                        float(execute_target_map[robot_name][0]),
                        float(execute_target_map[robot_name][1]),
                    ],
                    "candidate_count": int(len(selected_targets.get(robot_name, []))),
                }
                for robot_name in robot_names
            }
            sample: Dict[str, Any] = {
                "graph_data": graph_data,
                "history_states": history_data["history_states"].cpu(),
                "history_mask": history_data["history_mask"].cpu(),
                "history_target_xy": history_data["history_target_xy"].cpu(),
                "history_target_changed": history_data["history_target_changed"].cpu(),
                "history_target_present": history_data["history_target_present"].cpu(),
                "map_bounds_xy": history_data.get("map_bounds_xy"),
                "valid_mask": loss_mask,
                "action_mask": (
                    deployment_action_mask
                    if track_a_keep_switch
                    else planner_result.action_mask.cpu()
                ),
                "label_mask": planner_result.label_mask.cpu(),
                "teacher_scores": planner_result.teacher_scores.cpu(),
                "teacher_assignment": planner_result.teacher_assignment.cpu(),
                "future_coverage_gain": sample_labels["future_coverage_gain"],
                "future_frontier_cluster_count_delta": sample_labels["future_frontier_cluster_count_delta"],
                "future_frontier_cluster_count_delta_ratio": sample_labels["future_frontier_cluster_count_delta_ratio"],
                "future_frontier_cluster_count_delta_abs": sample_labels["future_frontier_cluster_count_delta_abs"],
                "future_frontier_cluster_count_delta_abs_ratio": sample_labels["future_frontier_cluster_count_delta_abs_ratio"],
                "future_frontier_activity_count": sample_labels["future_frontier_activity_count"],
                "future_frontier_cleared_count": sample_labels["future_frontier_cleared_count"],
                "future_frontier_discovered_count": sample_labels["future_frontier_discovered_count"],
                "future_visited_region_delta": sample_labels["future_visited_region_delta"],
                "future_executed_path_length": sample_labels["future_executed_path_length"],
                "future_progress_rate": sample_labels["future_progress_rate"],
                "remaining_distance": sample_labels["remaining_distance"],
                "target_region_outcome": sample_labels["target_region_outcome"],
                "arrived_within_k": sample_labels["arrived_within_k"],
                "better_frontier_before_arrival_margin_k": sample_labels["better_frontier_before_arrival_margin_k"],
                "better_frontier_after_arrival_margin_k": sample_labels["better_frontier_after_arrival_margin_k"],
                # Exact Path-AUC can optionally branch-measure a decision-time
                # frozen pocket.  Companion masks distinguish real zero opening
                # from an unavailable/empty pocket.
                "target_local_unknown_to_known_gain": sample_labels["target_local_unknown_to_known_gain"],
                "target_local_pocket_area_m2": sample_labels["target_local_pocket_area_m2"],
                "target_local_unknown_to_known_gain_mask": sample_labels["target_local_unknown_to_known_gain_mask"],
                **_causal_marginal_coverage_sample_fields(
                    enabled=bool(causal_marginal_coverage_labels),
                    gain=causal_marginal_coverage_gain,
                    measured_mask=causal_marginal_coverage_mask,
                    provenance=causal_marginal_coverage_provenance,
                ),
                "target_transition_pocket_open_fraction": sample_labels["target_transition_pocket_open_fraction"],
                "target_transition_pocket_open_fraction_mask": sample_labels["target_transition_pocket_open_fraction_mask"],
                "belief_astar_distance_m": belief_astar_distance_m,
                "belief_astar_distance_mask": belief_astar_distance_mask,
                "frontier_distance_to_base_norm": frontier_distance_to_base_norm,
                "switch_regret_labels": (
                    None
                    if not use_teacher_switch_penalty
                    else {k: v.cpu() for k, v in planner_result.switch_regret_labels.items()}
                ),
                "switch_regret_mask": None if not use_teacher_switch_penalty else planner_result.switch_regret_mask.cpu(),
                "path_data": build_path_data(before_step),
                # team-choice planning does not branch-evaluate per-pair resource or
                # comm consequences; storing the zero-initialized tensors would train
                # those heads on fake zeros. None -> trainer skips supervision.
                "comm_labels": comm_labels if track_a_keep_switch else None,
                "resource_labels": (
                    {
                        "battery_drain": battery_drain,
                        "motion_energy_wh": motion_energy_wh,
                        "nominal_motion_energy_wh": nominal_motion_energy_wh,
                        "compute_cost": compute_cost,
                    }
                    if track_a_keep_switch
                    else None
                ),
                "meta": {
                    "scene": scene,
                    "scene_glb": resolved_scene_glb,
                    "step_seconds": labeler.step_seconds,
                    "horizon_steps": 1,
                    "robot_names": robot_names,
                    "frontier_count": num_frontiers,
                    "frontier_match_tolerance": labeler.match_tolerance_m,
                    "sample_seed": int(sample_seed),
                    "episode_index": int(episode_index),
                    "episode_step": int(step_idx),
                    "labeling_policy": f"{'utility-top' if candidate_ranking == 'utility' else 'top'}-{int(top_k)}+random-{int(random_k)}",
                    "selected_pairs": int(loss_mask.sum().item()),
                    "rollout_mode": rollout_mode,
                    "rollout_distance_m": float(rollout_distance_m),
                    "random_start": bool(random_start),
                    "sampling_strategy": str(sampling_strategy),
                    "coverage_rate": float(before_step.get("coverage_rate", 0.0)),
                    "switch_replan_cost": float(switch_replan_cost if use_teacher_switch_penalty else 0.0),
                    "target_switch_replan_distance_m": (
                        None if target_switch_replan_distance_m is None else float(target_switch_replan_distance_m)
                    ),
                    "env_integrated_replan": bool(env_integrated_replan),
                    "switch_margin": float(switch_margin if use_teacher_switch_penalty else 0.0),
                    "switch_locked_pairs": (
                        0
                        if not use_teacher_switch_penalty
                        else int(planner_result.switch_regret_mask.sum().item())
                    ),
                    "history_locked_target_valid": {name: bool(locked_target_valid.get(name, False)) for name in robot_names},
                    "history_steps_since_last_switch": {name: int(steps_since_last_switch.get(name, 0)) for name in robot_names},
                    "locked_target_candidate_injected": {name: bool(locked_candidate_injections.get(name, False)) for name in robot_names},
                    "locked_target_candidate_available": {name: bool(locked_candidate_available.get(name, False)) for name in robot_names},
                    "locked_target_candidate_selected": {name: bool(locked_candidate_selected.get(name, False)) for name in robot_names},
                    "inject_locked_target_candidate": bool(inject_locked_target_candidate),
                    "team_choice_debug": _to_jsonable(planner_result.debug),
                    "teacher_scoring_mode": (
                        "rollout_path_auc"
                        if team_return_objective == "rollout_path_auc"
                        else "utility"
                    ),
                    "teacher_factorization": (
                        "exact_joint_owner_private"
                        if team_corrected_exact
                        else "joint_table_pair_max_projection"
                    ),
                    "path_auc_base_candidate_injected": dict(
                        rollout_base_candidate_injected
                    ),
                    "transition_pocket_sidecar_enabled": bool(
                        transition_pocket_sidecar
                    ),
                    "transition_pocket_sidecar_required": bool(
                        require_transition_pocket_sidecar
                    ),
                    **(
                        {
                            "causal_marginal_coverage_label_enabled": True,
                            "causal_marginal_coverage_label": dict(
                                causal_marginal_coverage_provenance
                            ),
                            "causal_marginal_coverage_provenance": dict(
                                causal_marginal_coverage_provenance
                            ),
                        }
                        if causal_marginal_coverage_labels
                        else {}
                    ),
                    "privileged_semantic_tiebreak_enabled": bool(
                        privileged_semantic_tiebreak
                    ),
                },
            }
            if team_path_auc_provenance is not None:
                sample["teacher_objective_provenance"] = dict(
                    team_path_auc_provenance
                )
                sample["meta"].update(team_path_auc_provenance)
            if planner_result.corrected_fields is not None:
                corrected_fields = dict(planner_result.corrected_fields)
                sample.update(corrected_fields)
                sample["teacher_scores"] = torch.as_tensor(
                    corrected_fields["teacher_matrix_mplus"], dtype=torch.float32
                )
                sample["teacher_assignment"] = torch.as_tensor(
                    corrected_fields["canonical_best_assignment"], dtype=torch.long
                )
                sample["pair_label_mask"] = planner_result.label_mask.cpu()
                sample["label_mask"] = planner_result.label_mask.cpu()
                sample["valid_mask"] = planner_result.label_mask.cpu()
                sample["meta"]["team_corrected_exact"] = True
                sample["meta"]["joint_protocol_hash"] = str(
                    corrected_fields["joint_protocol_hash"]
                )
                if team_return_objective == "rollout_path_auc":
                    if rollout_base_action is None:
                        raise RuntimeError(
                            "path-AUC exact collection lost its costutil base"
                        )
                    exact_base_anchor = _audit_exact_path_auc_base_action(
                        corrected_fields=corrected_fields,
                        robot_names=robot_names,
                        selected_targets=selected_targets,
                        locked_targets=locked_targets,
                        base_action=rollout_base_action,
                    )
                    sample["rollout_path_auc_base_anchor"] = exact_base_anchor
                    sample["meta"]["rollout_path_auc_base_action"] = (
                        _to_jsonable(rollout_base_action)
                    )
                    sample["meta"]["rollout_path_auc_base_anchor"] = (
                        exact_base_anchor
                    )
            if float(teacher_commitment_bonus) > 0.0:
                sample, commitment_info = commit_teacher_targets(
                    sample,
                    bonus=float(teacher_commitment_bonus),
                    tolerance_m=float(switch_match_tolerance_m),
                )
                sample["meta"]["teacher_commitment_info"] = commitment_info
            sample["meta"]["teacher_commitment_bonus"] = float(teacher_commitment_bonus)
            if consequence_geometry_features:
                sample["frontier_gain_geometry"] = history_data[
                    "frontier_gain_geometry"
                ].cpu()
                sample["comm_path_geometry"] = history_data[
                    "comm_path_geometry"
                ].cpu()
                sample["meta"]["consequence_geometry_features"] = True
            if gain_path_visibility_features:
                sample["gain_path_visibility"] = history_data[
                    "gain_path_visibility"
                ].cpu()
                sample["meta"]["gain_path_visibility_features"] = True
                sample["meta"]["gain_path_visibility_provenance"] = dict(
                    gain_visibility_provenance or {}
                )
            if gain_path_patch_features:
                sample["gain_path_patch"] = history_data[
                    "gain_path_patch"
                ].cpu()
                sample["gain_path_patch_anchor_grid"] = history_data[
                    "gain_path_patch_anchor_grid"
                ].cpu()
                sample["gain_discovery_patch_counts"] = (
                    gain_discovery_patch_counts_tensor
                )
                sample["gain_discovery_patch_mask"] = gain_discovery_patch_mask
                sample["gain_discovery_patch_total_opened"] = (
                    gain_discovery_patch_total_opened
                )
                sample["meta"]["gain_path_patch_features"] = True
                sample["meta"]["gain_path_patch_provenance"] = dict(
                    gain_patch_provenance or {}
                )
                sample["meta"]["gain_discovery_patch_label_semantics"] = {
                    "source": GAIN_DISCOVERY_LABEL_SOURCE,
                    "scope": "target_frontier_unknown_pocket",
                    "encoding": "uint8_native_cell_count_per_patch_bin",
                    "used_as_model_input": False,
                }
                if gain_physical_upper_contract:
                    sample["gain_patch_input_valid"] = history_data[
                        "gain_patch_input_valid"
                    ].cpu()
                    sample["gain_physical_upper_bound_m2"] = history_data[
                        "gain_physical_upper_bound_m2"
                    ].cpu()
                    sample["frontier_gain_geometry"] = history_data[
                        "frontier_gain_geometry"
                    ].cpu()
                    sample["meta"]["gain_physical_upper_contract"] = {
                        "schema": "gain_physical_upper_bound.v1",
                        "input_timing": "decision_time_server_belief",
                        "invalid_anchor_fallback": "full_decision_time_pocket_area",
                        "channels": list(
                            (gain_patch_provenance or {}).get(
                                "channels", GAIN_PATH_PATCH_CHANNELS
                            )
                        ),
                        "eligible_channel": int(
                            (gain_patch_provenance or {}).get(
                                "eligible_channel", gain_patch_eligible_channel
                            )
                        ),
                        "eligible_channel_name": str(
                            (gain_patch_provenance or {}).get(
                                "eligible_channel_name",
                                GAIN_PATH_PATCH_CHANNELS[
                                    int(gain_patch_eligible_channel)
                                ],
                            )
                        ),
                        "branch_after_state_used": False,
                    }
            sample = _attach_execution_horizon_provenance(
                sample,
                execution_horizon_provenance,
            )
            sample = _attach_camera_lidar_gap_schema(
                sample,
                snapshot=before_step,
                require_record=bool(use_vision_env),
            )
            if travel_overhead_sidecar or communication_k_step_sidecar:
                assert track_a_state_signature is not None
                strict_snapshot_id = build_track_a_snapshot_id(
                    scene="" if scene is None else str(scene),
                    sample_seed=int(sample_seed),
                    episode_step=int(step_idx),
                    state_signature=track_a_state_signature,
                )
                sample = _attach_strict_physical_sidecars(
                    sample,
                    travel_overhead_sidecar=bool(travel_overhead_sidecar),
                    require_travel_overhead_sidecar=bool(
                        require_travel_overhead_sidecar
                    ),
                    travel_executed_cost_m=strict_travel_executed_cost_m,
                    travel_target_reached=strict_travel_target_reached,
                    travel_branch_measured=strict_travel_branch_measured,
                    communication_k_step_sidecar=bool(
                        communication_k_step_sidecar
                    ),
                    require_communication_k_step_sidecar=bool(
                        require_communication_k_step_sidecar
                    ),
                    communication_k_steps=int(strict_comm_k),
                    communication_latency_by_step=strict_comm_latency_by_step,
                    communication_packet_loss_by_step=(
                        strict_comm_packet_loss_by_step
                    ),
                    communication_blackout_by_step=strict_comm_blackout_by_step,
                    communication_status_fresh_by_step=(
                        strict_comm_status_fresh_by_step
                    ),
                    communication_branch_measured=strict_comm_branch_measured,
                    communication_rule_risk=comm_rule_risk,
                    label_horizon_steps=int(label_k),
                    snapshot_id=str(strict_snapshot_id),
                    execution_horizon_provenance=execution_horizon_provenance,
                    rollout_mode=str(rollout_mode),
                    step_seconds=float(labeler.step_seconds),
                    source=(
                        f"seed={int(sample_seed)} step={int(step_idx)} "
                        "<team-choice>"
                    ),
                )
            if track_a_keep_switch:
                if public_keep_identity is None:
                    raise RuntimeError(
                        "Track-A collection did not construct public KEEP identity"
                    )
                sample["public_keep_identity"] = public_keep_identity.as_dict()
                sample["public_keep_index"] = (
                    public_keep_identity.public_keep_index.clone()
                )
                sample["public_same_mask"] = (
                    public_keep_identity.public_same_mask.clone()
                )
                sample["locked_target_present"] = (
                    public_keep_identity.locked_target_present.clone()
                )
                sample["physical_switch_action_mask"] = (
                    public_keep_identity.action_mask.clone()
                )
                sample["public_keep_nearest_index"] = (
                    public_keep_identity.nearest_index.clone()
                )
                assert track_a_state_signature is not None
                snapshot_id = str(
                    sample.get("snapshot_id")
                    or build_track_a_snapshot_id(
                        scene="" if scene is None else str(scene),
                        sample_seed=int(sample_seed),
                        episode_step=int(step_idx),
                        state_signature=track_a_state_signature,
                    )
                )
                protocol = track_a_keep_switch_protocol(
                    rollout_mode=str(rollout_mode),
                    label_execute_repeat=int(label_k),
                    execution_horizon_provenance=execution_horizon_provenance,
                    branch_seed_count=1,
                )
                sample.update(
                    build_track_a_keep_switch_schema(
                        sample,
                        branch_measured_by_seed=evaluated_mask.unsqueeze(0),
                        branch_seed_panel=[int(sample_seed)],
                        protocol=protocol,
                        snapshot_id=snapshot_id,
                        keep_frontier_index_i=track_a_keep_frontier_index,
                        locked_target_feasible_i=track_a_locked_feasible,
                        same_as_locked_target_ij=track_a_same_as_locked,
                        keep_branch_measured_by_seed=(
                            track_a_keep_measured.unsqueeze(0)
                        ),
                        keep_branch_outcomes_by_seed=(
                            track_a_keep_outcomes.unsqueeze(0)
                        ),
                        keep_branch_outcome_measured_by_seed=(
                            track_a_keep_outcome_measured.unsqueeze(0)
                        ),
                        branch_outcomes_by_seed=(
                            None
                            if track_a_branch_outcomes is None
                            else track_a_branch_outcomes.unsqueeze(0)
                        ),
                        branch_outcome_measured_by_seed=(
                            None
                            if track_a_branch_outcome_measured is None
                            else track_a_branch_outcome_measured.unsqueeze(0)
                        ),
                        lock_match_tolerance_m=float(
                            switch_match_tolerance_m
                        ),
                    )
                )
                sample["meta"]["track_a_keep_switch"] = True
                sample["meta"]["dual_track_same_snapshot"] = True
            if visual_world_belief:
                assert visual_fuser is not None and visual_encoder is not None
                sample = _attach_visual_world_belief_schema(
                    sample,
                    snapshot=before_step,
                    env=env,
                    robot_names=robot_names,
                    num_frontiers=num_frontiers,
                    fuser=visual_fuser,
                    encoder=visual_encoder,
                    sample_seed=int(sample_seed),
                    step_idx=int(step_idx),
                    scene=scene,
                    belief_astar_distance_m=belief_astar_distance_m,
                    belief_astar_distance_mask=belief_astar_distance_mask,
                    patch_size=int(spatial_patch_size),
                    patch_resolution_m=float(spatial_patch_resolution_m),
                    execution_horizon_m=execution_horizon_m,
                    causal_frames=list(visual_frame_history.values()),
                    semantic_source=visual_semantic_source,
                    semantic_mapping_sha256=(
                        None
                        if g4_oracle_contract is None
                        else str(g4_oracle_contract["mapping_sha256"])
                    ),
                    g4_oracle_contract=g4_oracle_contract,
                )
                if privileged_semantic_tiebreak:
                    sample = _attach_privileged_visible_semantic_oracle(
                        sample,
                        privileged_semantic_grid=privileged_semantic_grid,
                        patch_size=int(spatial_patch_size),
                        patch_resolution_m=float(
                            spatial_patch_resolution_m
                        ),
                    )
                if camera_seen_coverage:
                    sample = _attach_camera_seen_coverage_schema(sample)
                history_data = _inject_visual_world_belief_into_history(
                    history_data, sample
                )
            _vis_v1_attach_camera_features(sample, env, robot_names)
            if _os.environ.get("BR_SIDECAR") == "1" and locals().get("_mpc_root") is not None:
                from graph_scorer.teacher.best_response import attach_best_response_sidecar
                _br_ctx = attach_best_response_sidecar(
                    sample,
                    builder=_build_planner_env_builder(
                        branch_cfg, executed_targets=executed_targets,
                        state_snapshot=step_state_snapshot, root_env=_mpc_root,
                    ),
                    robot_names=robot_names, selected_targets=selected_targets,
                    num_frontiers=int(sample["action_mask"].shape[1]),
                    horizon=int(_os.environ.get("BR_HORIZON", "3")),
                    passes=int(_os.environ.get("BR_PASSES", "2")),
                )
            _attach_recovery(sample)
            samples.append(sample)
        else:
            unevaluated = valid_mask & selected_mask & ~evaluated_mask
            if bool(unevaluated.any()):
                logger.warning(
                    "label integrity: %d selected cells were never branch-evaluated; excluding from loss_mask",
                    int(unevaluated.sum().item()),
                )
            loss_mask = valid_mask & selected_mask & evaluated_mask
            sample = {
                "graph_data": graph_data,
                "history_states": history_data["history_states"].cpu(),
                "history_mask": history_data["history_mask"].cpu(),
                "history_target_xy": history_data["history_target_xy"].cpu(),
                "history_target_changed": history_data["history_target_changed"].cpu(),
                "history_target_present": history_data["history_target_present"].cpu(),
                "map_bounds_xy": history_data.get("map_bounds_xy"),
                "valid_mask": loss_mask,
                "action_mask": valid_mask,
                "future_coverage_gain": labels["future_coverage_gain"],
                "future_frontier_cluster_count_delta": labels["future_frontier_cluster_count_delta"],
                "future_frontier_cluster_count_delta_ratio": labels["future_frontier_cluster_count_delta_ratio"],
                "future_frontier_cluster_count_delta_abs": labels["future_frontier_cluster_count_delta_abs"],
                "future_frontier_cluster_count_delta_abs_ratio": labels["future_frontier_cluster_count_delta_abs_ratio"],
                "future_frontier_activity_count": labels["future_frontier_activity_count"],
                "future_frontier_cleared_count": labels["future_frontier_cleared_count"],
                "future_frontier_discovered_count": labels["future_frontier_discovered_count"],
                "future_visited_region_delta": labels["future_visited_region_delta"],
                "future_executed_path_length": labels["future_executed_path_length"],
                "future_progress_rate": labels["future_progress_rate"],
                "remaining_distance": labels["remaining_distance"],
                "target_region_outcome": labels["target_region_outcome"],
                "arrived_within_k": labels["arrived_within_k"],
                "better_frontier_before_arrival_margin_k": labels["better_frontier_before_arrival_margin_k"],
                "better_frontier_after_arrival_margin_k": labels["better_frontier_after_arrival_margin_k"],
                "target_local_unknown_to_known_gain": labels["target_local_unknown_to_known_gain"],
                "target_local_pocket_area_m2": labels["target_local_pocket_area_m2"],
                "target_local_unknown_to_known_gain_mask": labels["target_local_unknown_to_known_gain_mask"],
                **_causal_marginal_coverage_sample_fields(
                    enabled=bool(causal_marginal_coverage_labels),
                    gain=causal_marginal_coverage_gain,
                    measured_mask=causal_marginal_coverage_mask,
                    provenance=causal_marginal_coverage_provenance,
                ),
                "belief_astar_distance_m": belief_astar_distance_m,
                "belief_astar_distance_mask": belief_astar_distance_mask,
                "frontier_distance_to_base_norm": frontier_distance_to_base_norm,
                "switch_regret_labels": None,
                "switch_regret_mask": None,
                "switch_risk_ij": None,
                "path_data": build_path_data(before_step),
                "comm_labels": comm_labels,
                "resource_labels": {
                    "battery_drain": battery_drain,
                    "motion_energy_wh": motion_energy_wh,
                    "nominal_motion_energy_wh": nominal_motion_energy_wh,
                    "compute_cost": compute_cost,
                },
                "meta": {
                    "scene": scene,
                    "scene_glb": resolved_scene_glb,
                    "step_seconds": labeler.step_seconds,
                    "horizon_steps": 1,
                    "robot_names": robot_names,
                    "frontier_count": num_frontiers,
                    "frontier_match_tolerance": labeler.match_tolerance_m,
                    "sample_seed": int(sample_seed),
                    "episode_step": int(step_idx),
                    "labeling_policy": f"{'utility-top' if candidate_ranking == 'utility' else 'top'}-{int(top_k)}+random-{int(random_k)}",
                    "selected_pairs": int(loss_mask.sum().item()),
                    "rollout_mode": rollout_mode,
                    "rollout_distance_m": float(rollout_distance_m),
                    "random_start": bool(random_start),
                    "sampling_strategy": str(sampling_strategy),
                    "coverage_rate": float(before_step.get("coverage_rate", 0.0)),
                    **(
                        {
                            "causal_marginal_coverage_label_enabled": True,
                            "causal_marginal_coverage_label": dict(
                                causal_marginal_coverage_provenance
                            ),
                            "causal_marginal_coverage_provenance": dict(
                                causal_marginal_coverage_provenance
                            ),
                        }
                        if causal_marginal_coverage_labels
                        else {}
                    ),
                },
            }
            mpc_planner_result = None
            if teacher_scoring_mode == "mpc":
                mpc_planner_result = _run_mpc_teacher_planning(
                    robot_names=robot_names,
                    labeler=labeler,
                    branch_cfg=branch_cfg,
                    executed_targets=executed_targets,
                    step_state_snapshot=step_state_snapshot,
                    selected_targets=selected_targets,
                    loss_mask=loss_mask,
                    root_env=_mpc_root,
                    rollout_mode=rollout_mode,
                    rollout_distance_m=rollout_distance_m,
                    execute_repeat=execute_repeat,
                    planner_horizon=planner_horizon,
                    planner_beam_width=planner_beam_width,
                    planner_candidate_limit=planner_candidate_limit,
                    planner_discount=planner_discount,
                )
                sample = _attach_mpc_teacher_targets(
                    sample,
                    mpc_planner_result,
                    planner_horizon=planner_horizon,
                )
            elif teacher_scoring_mode == "rollout_marginal":
                _rm_noise: dict[str, Any] = {}
                _rm_snapshot_id = (
                    f"{str(scene or resolved_scene_glb or 'default-lite-scene')}"
                    f"::seed={int(sample_seed)}::step={int(step_idx)}"
                )
                _rm_noise_seeds = (
                    derive_rollout_noise_seed_panel(
                        snapshot_id=_rm_snapshot_id,
                        base_seed=int(
                            sample_seed
                            if rollout_noise_replay_seed is None
                            else rollout_noise_replay_seed
                        ),
                        count=int(rollout_noise_replay_count),
                    )
                    if rollout_noise_enabled
                    else None
                )
                (
                    _rm_scores,
                    _rm_assign,
                    _rm_eval,
                    _rm_base,
                    _rm_anchor,
                    _rm_branch_path_m,
                ) = _run_rollout_marginal_planning(
                    robot_names=robot_names,
                    branch_cfg=branch_cfg,
                    executed_targets=executed_targets,
                    step_state_snapshot=step_state_snapshot,
                    selected_targets=selected_targets,
                    loss_mask=loss_mask,
                    deadline_steps_left=int(episode_steps) - int(step_idx),
                    rollout_mode=rollout_mode,
                    rollout_distance_m=rollout_distance_m,
                    step_seconds=labeler.step_seconds,
                    root_env=_mpc_root,
                )
                if rollout_noise_enabled:
                    assert _rm_noise_seeds is not None
                    assert decision_state_signature is not None
                    if _mpc_root is None:
                        raise RuntimeError(
                            "rollout noise probe lost its frozen planner root"
                        )
                    _canonical_scores = _rm_scores.clone()
                    _canonical_assignment = _rm_assign.clone()
                    _canonical_evaluated = _rm_eval.clone()
                    _canonical_paths = _rm_branch_path_m.clone()
                    _canonical_anchor_hash = _canonical_sha256(_rm_anchor)
                    _canonical_base_hash = _canonical_sha256(_rm_base)
                    _rm_noise = (
                        _run_rollout_marginal_continuation_noise_probe(
                            robot_names=robot_names,
                            branch_cfg=branch_cfg,
                            executed_targets=executed_targets,
                            step_state_snapshot=step_state_snapshot,
                            expected_state_signature=decision_state_signature,
                            selected_targets=selected_targets,
                            evaluated_mask=_rm_eval,
                            canonical_base_action=_rm_base,
                            deadline_steps_left=(
                                int(episode_steps) - int(step_idx)
                            ),
                            seed_panel=_rm_noise_seeds,
                            snapshot_id=_rm_snapshot_id,
                            alpha=float(rollout_noise_alpha),
                            root_env=_mpc_root,
                        )
                    )
                    if not (
                        torch.equal(_rm_scores, _canonical_scores)
                        and torch.equal(_rm_assign, _canonical_assignment)
                        and torch.equal(_rm_eval, _canonical_evaluated)
                        and torch.equal(_rm_branch_path_m, _canonical_paths)
                        and _canonical_sha256(_rm_anchor)
                        == _canonical_anchor_hash
                        and _canonical_sha256(_rm_base) == _canonical_base_hash
                    ):
                        raise RuntimeError(
                            "rollout noise probe mutated canonical teacher fields"
                        )
                    if _state_signature(env, robot_names) != dict(
                        decision_state_signature
                    ):
                        raise RuntimeError(
                            "rollout noise probe mutated the live decision state"
                        )
                sample["teacher_scores"] = _rm_scores
                sample["teacher_assignment"] = _rm_assign
                sample["teacher_rollout_evaluated_mask"] = _rm_eval
                sample["teacher_branch_path_m"] = _rm_branch_path_m
                sample["teacher_branch_final_union_coverage"] = torch.where(
                    _rm_eval, _rm_scores, torch.zeros_like(_rm_scores)
                )
                if rollout_noise_enabled:
                    sample.update(_rm_noise)
                sample.setdefault("meta", {})["teacher_scoring_mode"] = "rollout_marginal"
                sample["meta"]["rollout_marginal_base_action"] = _to_jsonable(_rm_base)
                sample["meta"]["rollout_marginal_deadline_steps_left"] = int(episode_steps) - int(step_idx)
                sample["meta"]["rollout_marginal_anchor"] = _rm_anchor
                sample["meta"]["rollout_marginal_base_candidate_injected"] = dict(
                    rollout_base_candidate_injected
                )
            elif teacher_scoring_mode == "rollout_path_auc":
                path_auc_result = _run_rollout_path_auc_planning(
                    robot_names=robot_names,
                    branch_cfg=branch_cfg,
                    executed_targets=executed_targets,
                    step_state_snapshot=step_state_snapshot,
                    selected_targets=selected_targets,
                    loss_mask=loss_mask,
                    deadline_steps_left=int(episode_steps) - int(step_idx),
                    rollout_mode=rollout_mode,
                    rollout_distance_m=rollout_distance_m,
                    step_seconds=labeler.step_seconds,
                    execute_repeat=int(label_k),
                    initial_cumulative_coverage_masks=(
                        episode_cumulative_robot_coverage_masks
                    ),
                    root_env=_mpc_root,
                )
                for key in (
                    "teacher_scores",
                    "teacher_assignment",
                    "teacher_rollout_evaluated_mask",
                    "teacher_branch_path_m",
                    "teacher_branch_final_union_coverage",
                    "teacher_branch_coverage_auc_path_pp",
                    "teacher_branch_executed_steps",
                ):
                    sample[key] = path_auc_result[key]
                objective = dict(path_auc_result["objective_provenance"])
                sample["teacher_objective_provenance"] = objective
                sample.setdefault("meta", {})["teacher_scoring_mode"] = (
                    "rollout_path_auc"
                )
                sample["meta"]["teacher_factorization"] = (
                    "conditional_marginal_then_hungarian_joint_verification"
                )
                sample["meta"]["rollout_path_auc_base_action"] = _to_jsonable(
                    path_auc_result["base_action"]
                )
                sample["meta"]["rollout_path_auc_anchor"] = path_auc_result[
                    "anchor"
                ]
                sample["meta"]["path_auc_base_candidate_injected"] = dict(
                    rollout_base_candidate_injected
                )
                sample["meta"].update(objective)
            else:
                # reteacher_sample = attach_teacher_targets + per-sample fallback to
                # future_coverage_gain when the requested gain has no measured cell
                # (never bake scores from fabricated zeros). Labels only: the
                # execution policy below does not read teacher_scores.
                sample, used_gain_key = reteacher_sample(sample, teacher_gain_key, norm_mode=teacher_norm_mode)
                sample.setdefault("meta", {})["teacher_scoring_mode"] = "utility"
                sample["meta"]["teacher_gain_key"] = used_gain_key
                sample["meta"]["teacher_norm_mode"] = teacher_norm_mode
            if float(teacher_commitment_bonus) > 0.0:
                sample, commitment_info = commit_teacher_targets(
                    sample,
                    bonus=float(teacher_commitment_bonus),
                    tolerance_m=float(switch_match_tolerance_m),
                )
                sample.setdefault("meta", {})["teacher_commitment_info"] = commitment_info
            sample.setdefault("meta", {})["teacher_commitment_bonus"] = float(teacher_commitment_bonus)
            if use_teacher_switch_penalty:
                switch_regret_labels, switch_regret_mask = _build_switch_regret_labels_from_scores(
                    teacher_scores=sample["teacher_scores"],
                    label_mask=loss_mask,
                    robot_names=robot_names,
                    selected_targets=selected_targets,
                    locked_targets=locked_targets,
                    switch_replan_cost=float(switch_replan_cost),
                    switch_margin=float(switch_margin),
                    switch_match_tolerance_m=float(switch_match_tolerance_m),
                )
                sample["switch_regret_labels"] = {k: v.cpu() for k, v in switch_regret_labels.items()}
                sample["switch_regret_mask"] = switch_regret_mask.cpu()
                sample["meta"]["switch_replan_cost"] = float(switch_replan_cost)
                sample["meta"]["switch_margin"] = float(switch_margin)
                sample["meta"]["switch_locked_pairs"] = int(switch_regret_mask.sum().item())
            else:
                sample["switch_regret_labels"] = None
                sample["switch_regret_mask"] = None
                sample["meta"]["switch_replan_cost"] = 0.0
                sample["meta"]["switch_margin"] = 0.0
                sample["meta"]["switch_locked_pairs"] = 0
            sample["meta"]["target_switch_replan_distance_m"] = (
                None if target_switch_replan_distance_m is None else float(target_switch_replan_distance_m)
            )
            sample["meta"]["env_integrated_replan"] = bool(env_integrated_replan)
            sample["meta"]["simulate_comm_delivery"] = bool(simulate_comm_delivery)
            if realism_profile != "legacy":
                sample["meta"]["realism_profile"] = realism_profile
                sample["meta"]["realism_environment_kwargs"] = dict(realism_kwargs)
            sample["meta"]["comm_max_range_m"] = None if comm_max_range_m is None else float(comm_max_range_m)
            if comm_fixed_latency_ms is not None or comm_fixed_packet_loss_percent is not None:
                sample["meta"]["comm_fixed_latency_ms"] = (
                    None if comm_fixed_latency_ms is None else float(comm_fixed_latency_ms)
                )
                sample["meta"]["comm_fixed_packet_loss_percent"] = (
                    None if comm_fixed_packet_loss_percent is None else float(comm_fixed_packet_loss_percent)
                )
            sample["meta"]["comm_label_semantics"] = {
                "rule": "decision-time delivered QoS plus belief-budget projected distance to base",
                "truth": "branch after-state latency/loss/blackout severity",
                "delivery": "branch-end server status freshness; excluded from severity formula",
            }
            sample["meta"]["execute_policy"] = str(execute_policy)
            # Only recorded when the label horizon is explicitly decoupled, so
            # default collections keep a byte-identical meta payload.
            if label_execute_repeat is not None:
                sample["meta"]["execute_repeat"] = int(execute_repeat)
                sample["meta"]["label_execute_repeat"] = int(label_k)
            # Same guard rationale: only non-default ranking is recorded.
            if candidate_ranking != "index":
                sample["meta"]["candidate_ranking"] = str(candidate_ranking)
            if branch_others_policy != "none":
                sample["meta"]["branch_others_policy"] = str(branch_others_policy)
            sample["meta"]["execute_model_path"] = None if execute_model_path is None else str(execute_model_path)
            sample["meta"]["execute_model_fail_closed"] = bool(
                execute_model_fail_closed
            )
            sample["meta"]["execute_switch_penalty_alpha"] = float(execute_switch_penalty_alpha)
            sample["meta"]["execute_switch_penalty_mode"] = str(execute_switch_penalty_mode)
            sample["meta"]["execute_switch_penalty_const"] = float(execute_switch_penalty_const)
            sample["meta"]["execute_switch_penalty_warmup_steps"] = int(execute_switch_penalty_warmup_steps)
            sample["meta"]["inject_locked_target_candidate"] = bool(inject_locked_target_candidate)
            sample["meta"]["history_locked_target_valid"] = {name: bool(locked_target_valid.get(name, False)) for name in robot_names}
            sample["meta"]["history_steps_since_last_switch"] = {name: int(steps_since_last_switch.get(name, 0)) for name in robot_names}
            sample["meta"]["locked_target_candidate_injected"] = {name: bool(locked_candidate_injections.get(name, False)) for name in robot_names}
            sample["meta"]["locked_target_candidate_available"] = {name: bool(locked_candidate_available.get(name, False)) for name in robot_names}
            sample["meta"]["locked_target_candidate_selected"] = {name: bool(locked_candidate_selected.get(name, False)) for name in robot_names}
            if consequence_geometry_features:
                sample["frontier_gain_geometry"] = history_data[
                    "frontier_gain_geometry"
                ].cpu()
                sample["comm_path_geometry"] = history_data[
                    "comm_path_geometry"
                ].cpu()
                sample["meta"]["consequence_geometry_features"] = True
            if gain_path_visibility_features:
                sample["gain_path_visibility"] = history_data[
                    "gain_path_visibility"
                ].cpu()
                sample["meta"]["gain_path_visibility_features"] = True
                sample["meta"]["gain_path_visibility_provenance"] = dict(
                    gain_visibility_provenance or {}
                )
            if gain_path_patch_features:
                sample["gain_path_patch"] = history_data[
                    "gain_path_patch"
                ].cpu()
                sample["gain_path_patch_anchor_grid"] = history_data[
                    "gain_path_patch_anchor_grid"
                ].cpu()
                sample["gain_discovery_patch_counts"] = (
                    gain_discovery_patch_counts_tensor
                )
                sample["gain_discovery_patch_mask"] = gain_discovery_patch_mask
                sample["gain_discovery_patch_total_opened"] = (
                    gain_discovery_patch_total_opened
                )
                sample["meta"]["gain_path_patch_features"] = True
                sample["meta"]["gain_path_patch_provenance"] = dict(
                    gain_patch_provenance or {}
                )
                sample["meta"]["gain_discovery_patch_label_semantics"] = {
                    "source": GAIN_DISCOVERY_LABEL_SOURCE,
                    "scope": "target_frontier_unknown_pocket",
                    "encoding": "uint8_native_cell_count_per_patch_bin",
                    "used_as_model_input": False,
                }
                if gain_physical_upper_contract:
                    sample["gain_patch_input_valid"] = history_data[
                        "gain_patch_input_valid"
                    ].cpu()
                    sample["gain_physical_upper_bound_m2"] = history_data[
                        "gain_physical_upper_bound_m2"
                    ].cpu()
                    sample["frontier_gain_geometry"] = history_data[
                        "frontier_gain_geometry"
                    ].cpu()
                    sample["meta"]["gain_physical_upper_contract"] = {
                        "schema": "gain_physical_upper_bound.v1",
                        "input_timing": "decision_time_server_belief",
                        "invalid_anchor_fallback": "full_decision_time_pocket_area",
                        "channels": list(
                            (gain_patch_provenance or {}).get(
                                "channels", GAIN_PATH_PATCH_CHANNELS
                            )
                        ),
                        "eligible_channel": int(
                            (gain_patch_provenance or {}).get(
                                "eligible_channel", gain_patch_eligible_channel
                            )
                        ),
                        "eligible_channel_name": str(
                            (gain_patch_provenance or {}).get(
                                "eligible_channel_name",
                                GAIN_PATH_PATCH_CHANNELS[
                                    int(gain_patch_eligible_channel)
                                ],
                            )
                        ),
                        "branch_after_state_used": False,
                    }
            sample = _attach_execution_horizon_provenance(
                sample,
                execution_horizon_provenance,
            )
            sample = _attach_camera_lidar_gap_schema(
                sample,
                snapshot=before_step,
                require_record=bool(use_vision_env),
            )
            if travel_overhead_sidecar or communication_k_step_sidecar:
                assert track_a_state_signature is not None
                strict_snapshot_id = build_track_a_snapshot_id(
                    scene="" if scene is None else str(scene),
                    sample_seed=int(sample_seed),
                    episode_step=int(step_idx),
                    state_signature=track_a_state_signature,
                )
                sample = _attach_strict_physical_sidecars(
                    sample,
                    travel_overhead_sidecar=bool(travel_overhead_sidecar),
                    require_travel_overhead_sidecar=bool(
                        require_travel_overhead_sidecar
                    ),
                    travel_executed_cost_m=strict_travel_executed_cost_m,
                    travel_target_reached=strict_travel_target_reached,
                    travel_branch_measured=strict_travel_branch_measured,
                    communication_k_step_sidecar=bool(
                        communication_k_step_sidecar
                    ),
                    require_communication_k_step_sidecar=bool(
                        require_communication_k_step_sidecar
                    ),
                    communication_k_steps=int(strict_comm_k),
                    communication_latency_by_step=strict_comm_latency_by_step,
                    communication_packet_loss_by_step=(
                        strict_comm_packet_loss_by_step
                    ),
                    communication_blackout_by_step=strict_comm_blackout_by_step,
                    communication_status_fresh_by_step=(
                        strict_comm_status_fresh_by_step
                    ),
                    communication_branch_measured=strict_comm_branch_measured,
                    communication_rule_risk=comm_rule_risk,
                    label_horizon_steps=int(label_k),
                    snapshot_id=str(strict_snapshot_id),
                    execution_horizon_provenance=execution_horizon_provenance,
                    rollout_mode=str(rollout_mode),
                    step_seconds=float(labeler.step_seconds),
                    source=(
                        f"seed={int(sample_seed)} step={int(step_idx)} "
                        "<legacy-branch>"
                    ),
                )
            if track_a_keep_switch:
                if public_keep_identity is None:
                    raise RuntimeError(
                        "Track-A collection did not construct public KEEP identity"
                    )
                sample["public_keep_identity"] = public_keep_identity.as_dict()
                sample["public_keep_index"] = (
                    public_keep_identity.public_keep_index.clone()
                )
                sample["public_same_mask"] = (
                    public_keep_identity.public_same_mask.clone()
                )
                sample["locked_target_present"] = (
                    public_keep_identity.locked_target_present.clone()
                )
                sample["physical_switch_action_mask"] = (
                    public_keep_identity.action_mask.clone()
                )
                sample["public_keep_nearest_index"] = (
                    public_keep_identity.nearest_index.clone()
                )
                assert track_a_state_signature is not None
                snapshot_id = build_track_a_snapshot_id(
                    scene="" if scene is None else str(scene),
                    sample_seed=int(sample_seed),
                    episode_step=int(step_idx),
                    state_signature=track_a_state_signature,
                )
                protocol = track_a_keep_switch_protocol(
                    rollout_mode=str(rollout_mode),
                    label_execute_repeat=int(label_k),
                    execution_horizon_provenance=execution_horizon_provenance,
                    branch_seed_count=1,
                )
                sample.update(
                    build_track_a_keep_switch_schema(
                        sample,
                        branch_measured_by_seed=evaluated_mask.unsqueeze(0),
                        branch_seed_panel=[int(sample_seed)],
                        protocol=protocol,
                        snapshot_id=snapshot_id,
                        keep_frontier_index_i=track_a_keep_frontier_index,
                        locked_target_feasible_i=track_a_locked_feasible,
                        same_as_locked_target_ij=track_a_same_as_locked,
                        keep_branch_measured_by_seed=(
                            track_a_keep_measured.unsqueeze(0)
                        ),
                        keep_branch_outcomes_by_seed=(
                            track_a_keep_outcomes.unsqueeze(0)
                        ),
                        keep_branch_outcome_measured_by_seed=(
                            track_a_keep_outcome_measured.unsqueeze(0)
                        ),
                        lock_match_tolerance_m=float(
                            switch_match_tolerance_m
                        ),
                    )
                )
                sample["meta"]["track_a_keep_switch"] = True
            if visual_world_belief:
                assert visual_fuser is not None and visual_encoder is not None
                sample = _attach_visual_world_belief_schema(
                    sample,
                    snapshot=before_step,
                    env=env,
                    robot_names=robot_names,
                    num_frontiers=num_frontiers,
                    fuser=visual_fuser,
                    encoder=visual_encoder,
                    sample_seed=int(sample_seed),
                    step_idx=int(step_idx),
                    scene=scene,
                    belief_astar_distance_m=belief_astar_distance_m,
                    belief_astar_distance_mask=belief_astar_distance_mask,
                    patch_size=int(spatial_patch_size),
                    patch_resolution_m=float(spatial_patch_resolution_m),
                    execution_horizon_m=execution_horizon_m,
                    causal_frames=list(visual_frame_history.values()),
                    semantic_source=visual_semantic_source,
                    semantic_mapping_sha256=(
                        None
                        if g4_oracle_contract is None
                        else str(g4_oracle_contract["mapping_sha256"])
                    ),
                    g4_oracle_contract=g4_oracle_contract,
                )
                if privileged_semantic_tiebreak:
                    sample = _attach_privileged_visible_semantic_oracle(
                        sample,
                        privileged_semantic_grid=privileged_semantic_grid,
                        patch_size=int(spatial_patch_size),
                        patch_resolution_m=float(
                            spatial_patch_resolution_m
                        ),
                    )
                if camera_seen_coverage:
                    sample = _attach_camera_seen_coverage_schema(sample)
                history_data = _inject_visual_world_belief_into_history(
                    history_data, sample
                )
            _vis_v1_attach_camera_features(sample, env, robot_names)
            if _os.environ.get("BR_SIDECAR") == "1" and locals().get("_mpc_root") is not None:
                from graph_scorer.teacher.best_response import attach_best_response_sidecar
                _br_ctx = attach_best_response_sidecar(
                    sample,
                    builder=_build_planner_env_builder(
                        branch_cfg, executed_targets=executed_targets,
                        state_snapshot=step_state_snapshot, root_env=_mpc_root,
                    ),
                    robot_names=robot_names, selected_targets=selected_targets,
                    num_frontiers=int(sample["action_mask"].shape[1]),
                    horizon=int(_os.environ.get("BR_HORIZON", "3")),
                    passes=int(_os.environ.get("BR_PASSES", "2")),
                )
            _attach_recovery(sample)
            samples.append(sample)

            if sampling_strategy == "mpc_rollout":
                planner_result = mpc_planner_result
                if planner_result is None:
                    planner_result = _run_mpc_teacher_planning(
                        robot_names=robot_names,
                        labeler=labeler,
                        branch_cfg=branch_cfg,
                        executed_targets=executed_targets,
                        step_state_snapshot=step_state_snapshot,
                        selected_targets=selected_targets,
                        loss_mask=loss_mask,
                        rollout_mode=rollout_mode,
                        rollout_distance_m=rollout_distance_m,
                        execute_repeat=execute_repeat,
                        planner_horizon=planner_horizon,
                        planner_beam_width=planner_beam_width,
                        planner_candidate_limit=planner_candidate_limit,
                        planner_discount=planner_discount,
                    )
                execute_target_map = planner_result.execution_targets
                execute_meta = {
                    robot_name: {
                        "chosen_frontier_index": int(planner_result.execution_frontier_indices.get(robot_name, -1)),
                        "chosen_target_xy": None if execute_target_map.get(robot_name) is None else [
                            float(execute_target_map[robot_name][0]),
                            float(execute_target_map[robot_name][1]),
                        ],
                        "candidate_count": int(len(selected_targets.get(robot_name, []))),
                    }
                    for robot_name in robot_names
                }
            else:
                model_targets = None
                if execute_policy == "hungarian_rule":
                    model_targets, model_meta = _hungarian_rule_execution_targets(
                        env,
                        robot_names,
                    )
                    sample["meta"]["hungarian_rule_execution"] = {"beta": 1.0, "ground_truth_used": False}
                if execute_policy == "costutil_b2":
                    model_targets, model_meta = _costutil_b2_execution_targets(
                        env,
                        robot_names,
                    )
                    sample["meta"]["costutil_b2_execution"] = {
                        "beta": 2.0,
                        "visibility_radius_m": 3.0,
                        "candidate_scope": "full_valid_frontier_set",
                        "ground_truth_used": False,
                    }
                if execute_policy in CORRECTED_O3B_EXECUTE_POLICIES:
                    frontier_xys = [
                        _frontier_centroid_xy(frontier)
                        for frontier in list(
                            getattr(env, "selected_frontiers", []) or []
                        )[:num_frontiers]
                    ]
                    model_targets, model_meta, arm_action = (
                        _corrected_o3b_arm_execution_targets(
                            sample,
                            execute_policy=execute_policy,
                            robot_names=robot_names,
                            frontier_xys=frontier_xys,
                        )
                    )
                    sample["rollout_arm"] = str(execute_policy)
                    sample["rollout_arm_declared_action_columns"] = (
                        arm_action.clone()
                    )
                    sample["rollout_arm_executed_action_columns"] = (
                        arm_action.clone()
                    )
                    sample["rollout_arm_execution_targets"] = dict(
                        model_targets
                    )
                    sample["meta"]["rollout_arm_joint_table_hash"] = str(
                        sample["joint_action_hash"]
                    )
                if execute_policy == "model" and execute_model_path:
                    # DAgger: advance the episode along the student's own decisions
                    # (full valid mask, deployment solver); labels stay teacher-side.
                    try:
                        execute_model = _load_execute_model(execute_model_path)
                        if _os.environ.get("EXEC_CAMERA_OFF") == "1" and not getattr(execute_model, "_camera_off_applied", False):
                            # same intervention as the camera_off closed-loop evaluation
                            import evaluate_rollout_behavior as _erb
                            _erb._apply_spatial_completion_intervention(execute_model, "camera_off")
                            execute_model._camera_off_applied = True
                        _exec_kw = {}
                        _pki = locals().get("public_keep_identity")
                        if _pki is not None and bool(getattr(execute_model, "physical_switch_explicit_public_keep_identity", False)):
                            _exec_kw = {"public_keep_identity": _pki, "physical_switch_action_mask": _pki.action_mask}
                        # the same decision-time consequence inputs the closed-loop evaluator adds
                        import evaluate_rollout_behavior as _erb2
                        _ai = _erb2.build_decision_consequence_inputs(
                            env, robot_names, int(valid_mask.shape[1]),
                            execution_horizon_m=float(_erb2.DEFAULT_CONSEQUENCE_INPUT_HORIZON_M),
                        )
                        _exec_hist = dict(history_data)
                        _exec_hist.update({
                            _erb2.TRAVEL_COST_ASTAR_HISTORY_KEY: _ai[_erb2.TRAVEL_COST_ASTAR_HISTORY_KEY],
                            "distance_to_base_norm": _ai["distance_to_base_norm"],
                            "comm_rule_risk": _ai["comm_rule_risk"],
                            "path_data": _erb2.build_path_data(env.get_visualization_state()),
                        })
                        _attach_v12_camera_to_exec_history(
                            _exec_hist,
                            sample,
                            execute_model,
                            env,
                            robot_names,
                            int(valid_mask.shape[1]),
                        )
                        with torch.no_grad():
                            model_out = execute_model(
                                graph_data, history_data=_exec_hist, frontier_mask=valid_mask, **_exec_kw
                            )
                        frontier_xys = [
                            _frontier_centroid_xy(frontier)
                            for frontier in list(before_step.get("selected_frontiers", []) or [])
                        ]
                        model_targets, model_meta = _model_execution_targets(
                            model_out["scores"].detach().cpu(),
                            valid_mask,
                            frontier_xys,
                            robot_names,
                            history_data=history_data,
                            aux_predictions=model_out.get("aux_predictions") or {},
                            private_scores=(
                                None
                                if model_out.get("private_scores") is None
                                else model_out["private_scores"].detach().cpu()
                            ),
                            private_column_semantic=sample.get(
                                "private_column_semantic"
                            ),
                            switch_penalty_alpha=float(execute_switch_penalty_alpha),
                            switch_penalty_warmup_steps=int(execute_switch_penalty_warmup_steps),
                            switch_penalty_mode=str(execute_switch_penalty_mode),
                            switch_penalty_const=float(execute_switch_penalty_const),
                            switch_match_tolerance_m=float(switch_match_tolerance_m),
                        )
                        sample["meta"]["model_execution_fallback_used"] = False
                    except Exception as exc:
                        if execute_model_fail_closed:
                            raise RuntimeError(
                                "formal model execution failed"
                            ) from exc
                        print(f"[dagger] model execution failed at step {step_idx}: {exc}; falling back to random")
                        model_targets = None
                        sample["meta"]["model_execution_fallback_used"] = True
                if model_targets is not None:
                    execute_target_map = model_targets
                    execute_meta = model_meta
                else:
                    assigned_frontiers: set[int] = set()
                    shuffled_robots = list(robot_names)
                    rng.shuffle(shuffled_robots)
                    for robot_name in shuffled_robots:
                        candidates = selected_targets.get(robot_name, [])
                        if not candidates:
                            continue
                        available = [(idx, xy) for idx, xy in candidates if idx not in assigned_frontiers]
                        if not available:
                            continue
                        chosen_idx, chosen_xy = available[rng.randrange(0, len(available))]
                        assigned_frontiers.add(chosen_idx)
                        execute_target_map[robot_name] = chosen_xy
                        execute_meta[robot_name] = {
                            "chosen_frontier_index": int(chosen_idx),
                            "chosen_target_xy": [float(chosen_xy[0]), float(chosen_xy[1])],
                            "candidate_count": int(len(candidates)),
                        }

            try:
                _mpc_root.close()
            except Exception:
                pass

        if (
            all(v is None for v in execute_target_map.values())
            and execute_policy not in CORRECTED_O3B_EXECUTE_POLICIES
            and execute_policy != "model"
        ):
            break

        for robot_idx, robot_name in enumerate(robot_names):
            chosen_xy = execute_target_map.get(robot_name)
            if chosen_xy is None:
                continue
            chosen_frontier_idx = int(execute_meta.get(robot_name, {}).get("chosen_frontier_index", -1))
            if chosen_frontier_idx < 0 or chosen_frontier_idx >= num_frontiers:
                continue
            labels["future_executed_path_length"][robot_idx, chosen_frontier_idx] = max(
                float(labels["future_executed_path_length"][robot_idx, chosen_frontier_idx].item()),
                0.0,
            )
            nominal_motion_energy_wh[robot_idx, chosen_frontier_idx] = float(labels["future_executed_path_length"][robot_idx, chosen_frontier_idx].item())

        execute_repeat = max(1, int(execute_repeat))
        execute_before = env.get_visualization_state()
        logger.info("main_execute_before seed=%d step=%d targets=%s", int(sample_seed), int(step_idx), json.dumps(_to_jsonable(execute_target_map), ensure_ascii=False))
        for rep_idx in range(execute_repeat):
            _env_step_with_mode(
                env,
                execute_target_map,
                mode=rollout_mode,
                step_seconds=labeler.step_seconds,
                rollout_distance_m=rollout_distance_m,
            )
            # Preserve the same per-env-step Actual Coverage ledger used by
            # path-AUC branches and formal rollout evaluation.  Waiting until
            # the next decision boundary can lose a free cell when a later
            # repeat overwrites the robot-local map.
            _update_cumulative_robot_coverage_masks(
                env, episode_cumulative_robot_coverage_masks
            )
            executed_targets.append({name: execute_target_map.get(name) for name in robot_names})
            current_visual_snapshot = None
            if visual_world_belief:
                assert visual_encoder is not None
                current_visual_snapshot = _augment_snap(
                    env.get_visualization_state()
                )
                _extend_causal_visual_history(
                    visual_frame_history,
                    snapshot=current_visual_snapshot,
                    robot_names=robot_names,
                    encoder=visual_encoder,
                    semantic_source=visual_semantic_source,
                    g4_oracle_contract=g4_oracle_contract,
                )
            if use_vision_env:
                if current_visual_snapshot is None:
                    current_visual_snapshot = _augment_snap(
                        env.get_visualization_state()
                    )
                _draw_eval_frame(current_visual_snapshot, robot_names, None, "",
                                 "execute", f"step={step_idx} rep={rep_idx+1}")
            if live_window is not None:
                snap = (
                    env.get_visualization_state()
                    if current_visual_snapshot is None
                    else current_visual_snapshot
                )
                cov = float(snap.get("coverage_rate", 0.0))
                live_window.update_slot(
                    slot_index=int(slot_index),
                    snapshot=snap,
                    meta={
                        "phase": "execute",
                        "step": int(step_idx),
                        "rep": int(rep_idx + 1),
                        "cov": round(cov, 4),
                    },
                    force_draw=True,
                )
                live_window.pump_events(0.02)
        after_step = env.get_visualization_state()
        logger.info("main_execute_after seed=%d step=%d main=%s", int(sample_seed), int(step_idx), json.dumps(_to_jsonable(_state_signature(env, robot_names)), ensure_ascii=False))
        if execute_policy in {
            *CORRECTED_O3B_EXECUTE_POLICIES,
            "model",
            "costutil_b2",
            "hungarian_rule",
        }:
            before_coverage = float(execute_before.get("coverage_rate", 0.0))
            after_coverage = float(after_step.get("coverage_rate", 0.0))
            before_path = float(execute_before.get("path_length_meters", 0.0))
            after_path = float(after_step.get("path_length_meters", 0.0))
            realized_outcome = {
                "coverage_before": before_coverage,
                "coverage_after": after_coverage,
                "coverage_gain": float(after_coverage - before_coverage),
                "path_length_before_m": before_path,
                "path_length_after_m": after_path,
                "path_length_delta_m": float(after_path - before_path),
                "execute_repeat": int(execute_repeat),
                "execution_horizon_m": float(execution_horizon_m),
            }
            sample["execution_policy_realized_outcome"] = realized_outcome
            if execute_policy in CORRECTED_O3B_EXECUTE_POLICIES:
                sample["rollout_arm_realized_outcome"] = dict(
                    realized_outcome
                )
            else:
                prefix = (
                    "model" if execute_policy == "model"
                    else "hungarian_rule" if execute_policy == "hungarian_rule"
                    else "costutil_b2"
                )
                sample[f"{prefix}_execution_targets"] = _to_jsonable(
                    execute_target_map
                )
                sample[f"{prefix}_execution_metadata"] = _to_jsonable(execute_meta)
                if _os.environ.get("BR_SIDECAR") == "1" and locals().get("_br_ctx") is not None:
                    from graph_scorer.teacher.best_response import evaluate_executed_joint
                    evaluate_executed_joint(sample, locals()["_br_ctx"], execute_target_map, execute_meta)

        if visualize_rollout:
            before_cov = float(execute_before.get("coverage_rate", 0.0))
            after_cov = float(after_step.get("coverage_rate", 0.0))
            rollout_logs.append(
                {
                    "sample_seed": sample_seed,
                    "scene": scene,
                    "episode_step": int(step_idx),
                    "phase": (
                        "execute_team_choice_teacher"
                        if sampling_strategy == "team_choice_teacher"
                        else "execute_teacher_rollout"
                        if sampling_strategy == "mpc_rollout"
                        else "execute_costutil_b2"
                        if execute_policy == "costutil_b2"
                        else "execute_random_candidate"
                    ),
                    "execute_repeat": int(execute_repeat),
                    "execute_target_map": _to_jsonable(execute_target_map),
                    "execute_meta": _to_jsonable(execute_meta),
                    "reset_coverage": float(reset_coverage),
                    "before_coverage": before_cov,
                    "after_coverage": after_cov,
                    "coverage_delta": float(after_cov - before_cov),
                }
            )

    try:
        return samples, rollout_logs
    finally:
        _destroy_cv_windows_if_gui_available()
        try:
            env.close()
        except Exception:
            pass


def _expand_episode_plan(
    scenes: Sequence[str | None],
    *,
    total_samples: int,
    scene_sampling: str,
    samples_per_scene: int,
    seed: int,
) -> list[tuple[int, int, str | None]]:
    if scene_sampling == "sequential":
        explicit_scenes = [scene for scene in scenes if scene is not None]
        if not explicit_scenes:
            raise ValueError("--scene-sampling sequential requires a non-empty --scene-list or --map-yaml")
        plan: list[tuple[int, int, str | None]] = []
        episode_index = 0
        for scene in explicit_scenes:
            for _ in range(int(samples_per_scene)):
                plan.append((episode_index, int(seed) + episode_index, scene))
                episode_index += 1
        return plan
    return [(idx, int(seed) + idx, None) for idx in range(int(total_samples))]


def _apply_operational_episode_limit(
    episode_plan: Sequence[tuple[int, int, str | None]],
    *,
    scene_sampling: str,
    stop_after_episodes: int | None,
) -> list[tuple[int, int, str | None]]:
    """Return an execution prefix without changing the frozen episode plan.

    C1 uses this strictly as a scheduling barrier at scene 30.  Requiring
    sequential sampling makes the boundary auditable as an exact frozen-scene
    prefix rather than a timing-dependent subset selected by worker completion.
    """

    plan = list(episode_plan)
    if stop_after_episodes is None:
        return plan
    if str(scene_sampling) != "sequential":
        raise ValueError(
            "--operational-stop-after-episodes requires sequential scene sampling"
        )
    if isinstance(stop_after_episodes, bool):
        raise ValueError("operational episode boundary must be an integer")
    boundary = int(stop_after_episodes)
    if boundary < 1 or boundary > len(plan):
        raise ValueError(
            "operational episode boundary must satisfy "
            f"1 <= boundary <= frozen plan size ({len(plan)})"
        )
    return plan[:boundary]


def _strict_branch_target_reached(
    snapshot: Mapping[str, Any],
    robot_name: str,
    target_xy: Sequence[float],
    *,
    tolerance_m: float,
) -> bool:
    """Determine physical arrival without reading the delayed server pose.

    ``get_visualization_state()['robot_positions']`` is intentionally the
    server belief.  Under communication delay it can remain at the pre-branch
    pose even after the robot has physically reached the candidate.  Strict
    Travel's ``target_reached`` bit is an execution-side condition, so use the
    explicit ``agents[name].true_pose`` emitted by the simulator and fall back
    to the endpoint of the actual trajectory.  If neither execution witness is
    available, fail closed rather than treating a stale belief pose as an
    arrival.
    """

    try:
        tx = float(target_xy[0])
        ty = float(target_xy[1])
        tolerance = float(tolerance_m)
    except (TypeError, ValueError, IndexError):
        return False
    if not (np.isfinite(tx) and np.isfinite(ty) and np.isfinite(tolerance)):
        return False
    if tolerance < 0.0:
        return False

    agents = snapshot.get("agents")
    if isinstance(agents, Mapping):
        agent = agents.get(str(robot_name))
        if isinstance(agent, Mapping):
            true_pose = agent.get("true_pose")
            if true_pose is not None:
                try:
                    x = float(true_pose[0])
                    y = float(true_pose[1])
                except (TypeError, ValueError, IndexError):
                    x = y = float("nan")
                if np.isfinite(x) and np.isfinite(y):
                    return bool(math.hypot(x - tx, y - ty) <= tolerance)

    trajectories = snapshot.get("robot_trajectories")
    if isinstance(trajectories, Mapping):
        trajectory = trajectories.get(str(robot_name))
        try:
            points = np.asarray(trajectory, dtype=np.float64)
            if points.ndim >= 2 and points.shape[0] > 0 and points.shape[1] >= 2:
                x, y = float(points[-1, 0]), float(points[-1, 1])
                if np.isfinite(x) and np.isfinite(y):
                    return bool(math.hypot(x - tx, y - ty) <= tolerance)
        except (TypeError, ValueError, IndexError):
            pass
    return False


def _attach_strict_physical_sidecars(
    sample: Dict[str, Any],
    *,
    travel_overhead_sidecar: bool,
    require_travel_overhead_sidecar: bool,
    travel_executed_cost_m: torch.Tensor | None,
    travel_target_reached: torch.Tensor | None,
    travel_branch_measured: torch.Tensor | None,
    communication_k_step_sidecar: bool,
    require_communication_k_step_sidecar: bool,
    communication_k_steps: int,
    communication_latency_by_step: torch.Tensor | None,
    communication_packet_loss_by_step: torch.Tensor | None,
    communication_blackout_by_step: torch.Tensor | None,
    communication_status_fresh_by_step: torch.Tensor | None,
    communication_branch_measured: torch.Tensor | None,
    communication_rule_risk: torch.Tensor,
    label_horizon_steps: int,
    snapshot_id: str | None,
    execution_horizon_provenance: Mapping[str, Any],
    rollout_mode: str,
    step_seconds: float,
    source: str = "<collector>",
) -> Dict[str, Any]:
    """Attach opt-in Travel/Communication physical sidecars.

    The branch tensors are deliberately passed in from the Track-A replay
    loop.  This helper never reconstructs labels from legacy endpoint/path
    fields, and never turns an unmeasured zero into a measured cell.  It is
    called before the unified contract builder and therefore makes
    ``full_four_head`` fail closed at the worker/save boundary when a strict
    sidecar is absent or empty.
    """

    if not (travel_overhead_sidecar or communication_k_step_sidecar):
        return sample
    result = dict(sample)
    raw_meta = result.get("meta")
    meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    result["meta"] = meta
    label_mask_raw = result.get("label_mask")
    if label_mask_raw is None:
        label_mask_raw = result.get("valid_mask")
    if label_mask_raw is None:
        raise ValueError(f"{source} strict sidecars require label_mask/valid_mask")
    label_mask = torch.as_tensor(label_mask_raw, dtype=torch.bool).detach().cpu()
    if label_mask.dim() != 2:
        raise ValueError(f"{source} strict sidecar label mask must be [N,M]")
    horizon = int(label_horizon_steps)
    if horizon < 1:
        raise ValueError(f"{source} strict sidecar label horizon must be positive")
    resolved_snapshot_id = str(
        snapshot_id
        or result.get("snapshot_id")
        or (meta.get("snapshot_id") if isinstance(meta, Mapping) else "")
        or f"collector:{meta.get('sample_seed', 0)}:{meta.get('episode_step', 0)}"
    )
    raw_strict_meta = meta.get("four_head_repair_sidecars")
    strict_meta = (
        dict(raw_strict_meta)
        if isinstance(raw_strict_meta, Mapping)
        else {}
    )
    meta["four_head_repair_sidecars"] = strict_meta

    if travel_overhead_sidecar:
        if (
            travel_executed_cost_m is None
            or travel_target_reached is None
            or travel_branch_measured is None
        ):
            raise ValueError(f"{source} Travel sidecar branch tensors are missing")
        executed = torch.as_tensor(
            travel_executed_cost_m, dtype=torch.float32
        ).detach().cpu()
        reached = torch.as_tensor(
            travel_target_reached, dtype=torch.bool
        ).detach().cpu()
        branch_measured = torch.as_tensor(
            travel_branch_measured, dtype=torch.bool
        ).detach().cpu()
        baseline = torch.as_tensor(
            result.get("belief_astar_distance_m"), dtype=torch.float32
        ).detach().cpu()
        baseline_mask = torch.as_tensor(
            result.get("belief_astar_distance_mask", torch.isfinite(baseline)),
            dtype=torch.bool,
        ).detach().cpu()
        if any(
            tuple(value.shape) != tuple(label_mask.shape)
            for value in (executed, reached, branch_measured, baseline, baseline_mask)
        ):
            raise ValueError(f"{source} Travel sidecar tensors disagree with label mask")
        # The sidecar's measured cells are both branch-observed and reachable;
        # an invalid A* anchor is explicitly unmeasured, never zero capacity.
        measured = (
            label_mask
            & branch_measured
            & reached
            & baseline_mask
            & torch.isfinite(baseline)
            & torch.isfinite(executed)
        )
        if require_travel_overhead_sidecar and bool((label_mask & ~measured).any()):
            missing = int((label_mask & ~measured).sum().item())
            raise ValueError(
                f"{source} required Travel sidecar has {missing} unmeasured/"
                "unreached valid cells"
            )
        # Keep the legacy scalar internally consistent on measured cells so
        # Track-A's absolute outcome matrix and the strict sidecar cannot
        # accidentally carry two path estimands.
        legacy_path = result.get("future_executed_path_length")
        if legacy_path is None:
            legacy_path = torch.zeros_like(executed)
        legacy_path = torch.as_tensor(legacy_path, dtype=torch.float32).detach().cpu()
        if tuple(legacy_path.shape) != tuple(executed.shape):
            raise ValueError(f"{source} legacy path shape disagrees with Travel sidecar")
        result["future_executed_path_length"] = torch.where(
            branch_measured, executed, legacy_path
        )
        travel_provenance = {
            "estimand": "executed_cost_m_minus_decision_time_belief_astar_m",
            "input_timing": "decision_time_server_belief",
            "baseline_source": "belief_astar_distance_m",
            "execution_source": "branch_robot_trajectory_delta_m",
            "branch_target_policy": "candidate_fixed_until_reached",
            "teammate_target_policy": "locked",
            "same_frozen_snapshot": True,
            "common_random_numbers": True,
            "after_state_used_as_student_input": False,
            "target_reached_required": True,
            "max_execution_steps": horizon,
            "snapshot_id": resolved_snapshot_id,
            "branch_seed": int(meta.get("sample_seed", 0) or 0),
            "rollout_mode": str(rollout_mode),
            "step_seconds": float(step_seconds),
            "execution_horizon_provenance": dict(execution_horizon_provenance),
        }
        result["travel_cost_labels"] = build_travel_overhead_labels(
            baseline,
            executed,
            measured,
            reached,
            provenance=travel_provenance,
            source=source,
            # A first decision snapshot may have no reachable public KEEP/
            # candidate yet.  Preserve that sample as an explicitly
            # unmeasured sidecar so a later offline filter can quarantine it;
            # the four-head contract still rejects an empty mask when the
            # Travel descriptor is advertised.
            allow_empty=True,
            branch_measured_mask=branch_measured,
            belief_astar_distance_mask=baseline_mask,
            label_mask=label_mask,
        )
        strict_meta["travel"] = {
            "schema": TRAVEL_COST_OVERHEAD_SCHEMA,
            "snapshot_id": resolved_snapshot_id,
            "measured_cells": int(measured.sum().item()),
            "branch_cells": int(branch_measured.sum().item()),
            "target_reached_cells": int((branch_measured & reached).sum().item()),
        }

    if communication_k_step_sidecar:
        if any(
            value is None
            for value in (
                communication_latency_by_step,
                communication_packet_loss_by_step,
                communication_blackout_by_step,
                communication_status_fresh_by_step,
                communication_branch_measured,
            )
        ):
            raise ValueError(f"{source} Communication sidecar branch tensors are missing")
        latency = torch.as_tensor(
            communication_latency_by_step, dtype=torch.float32
        ).detach().cpu()
        packet = torch.as_tensor(
            communication_packet_loss_by_step, dtype=torch.float32
        ).detach().cpu()
        blackout = torch.as_tensor(
            communication_blackout_by_step, dtype=torch.float32
        ).detach().cpu()
        fresh = torch.as_tensor(
            communication_status_fresh_by_step, dtype=torch.float32
        ).detach().cpu()
        branch_measured = torch.as_tensor(
            communication_branch_measured, dtype=torch.bool
        ).detach().cpu()
        expected_shape = (*label_mask.shape, int(communication_k_steps))
        if any(tuple(value.shape) != expected_shape for value in (latency, packet, blackout, fresh)):
            raise ValueError(
                f"{source} Communication traces must have shape {expected_shape}"
            )
        if tuple(branch_measured.shape) != tuple(label_mask.shape):
            raise ValueError(
                f"{source} Communication branch mask disagrees with label mask"
            )
        measured = label_mask & branch_measured
        if require_communication_k_step_sidecar and bool((label_mask & ~measured).any()):
            missing = int((label_mask & ~measured).sum().item())
            raise ValueError(
                f"{source} required Communication sidecar has {missing} "
                "valid cells without a complete k-step trace"
            )
        rule_risk = torch.as_tensor(
            communication_rule_risk, dtype=torch.float32
        ).detach().cpu()
        if tuple(rule_risk.shape) != tuple(label_mask.shape):
            raise ValueError(f"{source} Communication rule risk shape disagrees with label mask")
        comm_provenance = {
            "estimand": "mean_per_step_link_severity_over_fixed_candidate_branch",
            "aggregation": "arithmetic_mean_of_per_step_severity",
            "risk_formula": "max(normalized_latency,normalized_packet_loss,blackout_ratio)",
            "input_timing": "decision_time_server_belief",
            "branch_target_policy": "candidate_fixed",
            "teammate_target_policy": "locked",
            "same_frozen_snapshot": True,
            "common_random_numbers": True,
            "after_state_used_as_student_input": False,
            "endpoint_only": False,
            "horizon_steps": int(communication_k_steps),
            "base_latency_ms": float(_COMM_BASE_LATENCY_MS),
            "max_latency_ms": float(_COMM_MAX_LATENCY_MS),
            "max_packet_loss_rate": float(_COMM_MAX_PACKET_LOSS),
            "snapshot_id": resolved_snapshot_id,
            "branch_seed": int(meta.get("sample_seed", 0) or 0),
            "rollout_mode": str(rollout_mode),
            "step_seconds": float(step_seconds),
            "execution_horizon_provenance": dict(execution_horizon_provenance),
        }
        strict_payload = build_communication_k_step_labels(
            latency,
            packet,
            blackout,
            fresh,
            rule_risk,
            measured,
            provenance=comm_provenance,
            source=source,
            allow_empty=True,
        )
        legacy_comm = result.get("comm_labels")
        merged_comm = dict(legacy_comm) if isinstance(legacy_comm, Mapping) else {}
        merged_comm.update(strict_payload)
        result["comm_labels"] = merged_comm
        strict_meta["communication"] = {
            "schema": COMM_RISK_K_STEP_SCHEMA,
            "snapshot_id": resolved_snapshot_id,
            "horizon_steps": int(communication_k_steps),
            "measured_cells": int(measured.sum().item()),
            "trace_shape": [int(v) for v in latency.shape],
        }

    meta["four_head_repair_sidecars"] = strict_meta
    sample.update(result)
    return result


def _attach_four_head_repair_contract(
    sample: Dict[str, Any],
    *,
    mode: str,
    heads_spec: str | None,
    continuation: str,
    horizon_steps: int,
) -> Dict[str, Any]:
    """Attach the opt-in unified head contract without inventing labels.

    The collector has several historical label layouts.  We only advertise a
    head when an explicit, measured target *and* mask are present.  In
    particular, ``comm_labels=None`` and zero-initialized resource arrays from
    ``team_choice_teacher`` are never converted to physical supervision.
    ``full_four_head`` consequently fails at collection time until the proper
    Track-A/overhead/k-step labels are available.
    """

    mode = str(mode or "").strip().lower()
    requested = None
    if heads_spec is not None and str(heads_spec).strip():
        requested = tuple(
            item.strip() for item in str(heads_spec).split(",") if item.strip()
        )
    descriptors: Dict[str, Dict[str, Any]] = {}

    def _has(path: str) -> bool:
        current: Any = sample
        for part in path.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return False
            current = current[part]
        return current is not None

    # Coverage: prefer the causal/local branch target; a visual collection may
    # instead expose future_coverage_gain with an explicit validity mask.
    if _has("target_local_unknown_to_known_gain") and _has(
        "target_local_unknown_to_known_gain_mask"
    ):
        descriptors["coverage"] = {
            "target": "target_local_unknown_to_known_gain",
            "mask": "target_local_unknown_to_known_gain_mask",
            "estimand": "same_snapshot_candidate_local_unknown_to_known_gain",
            "unit": "m^2",
            "label_source": "branch_real_merged_map",
        }
    elif _has("target_local_marginal_unknown_to_known_gain") and _has(
        "target_local_marginal_unknown_to_known_gain_mask"
    ):
        descriptors["coverage"] = {
            "target": "target_local_marginal_unknown_to_known_gain",
            "mask": "target_local_marginal_unknown_to_known_gain_mask",
            "estimand": "same_snapshot_candidate_marginal_unknown_to_known_gain",
            "unit": "m^2",
            "label_source": "branch_real_merged_map",
        }
    elif _has("future_coverage_gain") and _has("valid_mask"):
        descriptors["coverage"] = {
            "target": "future_coverage_gain",
            "mask": "valid_mask",
            "estimand": "same_snapshot_fixed_action_coverage_fraction_gain",
            "unit": "fraction",
            "label_source": "branch_real_merged_map",
        }

    # A four-head repair contract must not relabel the historical fixed-horizon
    # path scalar as an executed-overhead estimand.  Only the versioned sidecar
    # is eligible here, and its full provenance is validated before advertising
    # the head.
    travel_labels = sample.get("travel_cost_labels")
    if (
        isinstance(travel_labels, Mapping)
        and travel_labels.get("schema") == TRAVEL_COST_OVERHEAD_SCHEMA
        and _has("travel_cost_labels.executed_cost_residual_m")
        and _has("travel_cost_labels.measured_mask")
    ):
        validate_travel_overhead_labels(sample, source="<collector>")
        descriptors["travel"] = {
            "target": "travel_cost_labels.executed_cost_residual_m",
            "mask": "travel_cost_labels.measured_mask",
            "estimand": "executed_cost_m_minus_decision_time_belief_astar_m",
            "unit": "m",
            "label_source": "branch_real_trajectory",
        }

    comm = sample.get("comm_labels")
    if (
        isinstance(comm, Mapping)
        and comm.get("schema") == COMM_RISK_K_STEP_SCHEMA
        and _has("comm_labels.comm_risk")
        and _has("comm_labels.comm_risk_mask")
    ):
        validate_communication_k_step_labels(sample, source="<collector>")
        descriptors["communication"] = {
            "target": "comm_labels.comm_risk",
            "mask": "comm_labels.comm_risk_mask",
            "estimand": "mean_per_step_link_severity_over_fixed_candidate_branch",
            "unit": "probability",
            "label_source": "branch_real_comm",
        }

    # Legacy teacher-score regret is not a physical Switching outcome.  Only
    # Track-A paired branch deltas with explicit public identity can be
    # advertised under the repair contract.
    if (
        has_track_a_keep_switch_schema(sample)
        and _has("keep_switch_delta_outcomes")
        and _has("keep_switch_delta_measured_mask")
        and _has("public_keep_identity")
    ):
        descriptors["switching"] = {
            "target": "keep_switch_delta_outcomes",
            "mask": "keep_switch_delta_measured_mask",
            "estimand": "same_snapshot_candidate_minus_keep_physical_outcomes",
            "unit": "physical_component_vector",
            "label_source": "track_a_paired_branch_outcomes",
        }

    if mode == "visual_only":
        # ``visual_only`` is intentionally narrower than a generic subset:
        # legacy endpoint/trajectory fields are not silently promoted to
        # physical-head supervision merely because they happen to be present
        # in a visual sample.  A future explicitly supervised visual Travel
        # arm should use ``head_subset`` with its own provenance.
        descriptors = {
            key: value for key, value in descriptors.items() if key == "coverage"
        }

    if requested is not None:
        # Keep only explicitly requested declarations.  Missing requested
        # labels remain missing and make the builder fail closed.
        canonical_requested: list[str] = []
        for key in requested:
            normalized = str(key).strip().lower()
            canonical = {
                "gain": "coverage",
                "opportunity": "coverage",
                "coverage_gain": "coverage",
                "travel_cost": "travel",
                "travel_cost_residual": "travel",
                "path_length": "travel",
                "comm": "communication",
                "comm_residual": "communication",
                "communication_risk": "communication",
                "switch": "switching",
                "switch_advantage": "switching",
                "physical_switch": "switching",
            }.get(normalized, normalized)
            canonical_requested.append(canonical)
        descriptors = {
            key: descriptors[key]
            for key in canonical_requested
            if key in descriptors
        }
        selected = tuple(canonical_requested)
    else:
        selected = None
    if mode == "visual_only" and not descriptors:
        raise ValueError(
            "visual_only four-head repair contract found no measured visual/coverage label"
        )
    meta = sample.get("meta") if isinstance(sample.get("meta"), Mapping) else {}
    snapshot_id = str(
        sample.get("snapshot_id")
        or meta.get("snapshot_id")
        or "fhr:{scene}:{seed}:{step}".format(
            scene=str(meta.get("scene", sample.get("scene", "unknown"))),
            seed=int(meta.get("sample_seed", 0) or 0),
            step=int(meta.get("episode_step", sample.get("step", 0)) or 0),
        )
    )
    resolved_continuation = str(continuation).strip().lower()
    if resolved_continuation == "auto":
        scoring_mode = str(meta.get("teacher_scoring_mode", ""))
        resolved_continuation = (
            "deadline_policy"
            if scoring_mode == "rollout_path_auc"
            else "fixed_action"
        )
    payload = build_four_head_repair_contract(
        sample,
        mode=mode,
        snapshot_id=snapshot_id,
        label_horizon_steps=int(horizon_steps),
        continuation=resolved_continuation,
        descriptors=descriptors,
        heads=selected,
    )
    sample[FOUR_HEAD_REPAIR_KEY] = payload
    return sample


def _worker_collect(job: tuple[int, int, str | None, Dict[str, Any]]) -> tuple[int, list[Dict[str, Any]], list[dict[str, Any]]]:
    index, sample_seed, forced_scene, cfg = job
    labeler = OneStepLabeler(
        step_seconds=cfg["step_seconds"],
        match_tolerance_m=cfg["match_tolerance"],
        observe_tolerance_m=cfg["observe_tolerance"],
    )
    samples, logs = _collect_single_sample(
        scenes=cfg["scenes"],
        robots=cfg["robots"],
        labeler=labeler,
        sample_seed=sample_seed,
        episode_index=int(index),
        top_k=cfg["top_k"],
        random_k=cfg["random_k"],
        random_start=cfg["random_start"],
        rollout_mode=cfg["rollout_mode"],
        rollout_distance_m=cfg["rollout_distance_m"],
        visualize_rollout=cfg["visualize_rollout"],
        use_vision_env=cfg["use_vision_env"],
        vision_mode=str(cfg.get("vision_mode", "embedded")),
        vision_address=str(
            cfg.get("vision_address", "/tmp/habitat_vision.sock")
        ),
        enable_intermediate_rgb=bool(
            cfg.get("enable_intermediate_rgb", False)
        ),
        scene_glb=cfg["scene_glb"],
        data_path=cfg["data_path"],
        width=cfg["width"],
        height=cfg["height"],
        gpu_device_id=cfg["gpu_device_id"],
        episode_steps=cfg["episode_steps"],
        execute_repeat=cfg["execute_repeat"],
        label_execute_repeat=cfg.get("label_execute_repeat"),
        candidate_ranking=str(cfg.get("candidate_ranking", "index")),
        branch_others_policy=str(cfg.get("branch_others_policy", "none")),
        causal_marginal_coverage_labels=bool(
            cfg.get("causal_marginal_coverage_labels", False)
        ),
        consequence_geometry_features=bool(
            cfg.get("consequence_geometry_features", False)
        ),
        gain_path_visibility_features=bool(
            cfg.get("gain_path_visibility_features", False)
        ),
        gain_path_patch_features=bool(
            cfg.get("gain_path_patch_features", False)
        ),
        gain_physical_upper_contract=bool(
            cfg.get("gain_physical_upper_contract", False)
        ),
        gain_patch_eligible_channel=int(
            cfg.get(
                "gain_patch_eligible_channel", GAIN_PATH_PATCH_ELIGIBLE_CHANNEL
            )
        ),
        visual_world_belief=bool(cfg.get("visual_world_belief", False)),
        segformer_checkpoint=cfg.get("segformer_checkpoint"),
        segformer_device=str(cfg.get("segformer_device", "cpu")),
        visual_ontology_json=cfg.get("visual_ontology_json"),
        initial_pose_yaml=cfg.get("initial_pose_yaml"),
        visual_semantic_source=str(
            cfg.get("visual_semantic_source", "segformer")
        ),
        allow_g4_gt_semantic_oracle=bool(
            cfg.get("allow_g4_gt_semantic_oracle", False)
        ),
        spatial_patch_size=int(cfg.get("spatial_patch_size", 80)),
        spatial_patch_resolution_m=float(
            cfg.get("spatial_patch_resolution_m", 0.5)
        ),
        sampling_strategy=cfg["sampling_strategy"],
        future_better_k=cfg["future_better_k"],
        future_better_margin=cfg["future_better_margin"],
        future_comm_k=cfg["future_comm_k"],
        planner_horizon=cfg["planner_horizon"],
        planner_beam_width=cfg["planner_beam_width"],
        planner_candidate_limit=cfg["planner_candidate_limit"],
        planner_discount=cfg["planner_discount"],
        team_max_root_joint_actions=cfg["team_max_root_joint_actions"],
        team_corrected_exact=bool(cfg.get("team_corrected_exact", False)),
        team_clear_bonus_tiebreak=cfg["team_clear_bonus_tiebreak"],
        team_remain_penalty_tiebreak=cfg["team_remain_penalty_tiebreak"],
        team_idle_penalty=cfg["team_idle_penalty"],
        team_exact_rank_replay_count=int(
            cfg.get("team_exact_rank_replay_count", 1)
        ),
        team_exact_rank_target_matrix=str(
            cfg.get("team_exact_rank_target_matrix", "mplus")
        ),
        team_exact_rank_train_return_iqr=cfg.get(
            "team_exact_rank_train_return_iqr"
        ),
        team_exact_rank_alpha=float(cfg.get("team_exact_rank_alpha", 0.05)),
        team_exact_rank_replay_seed=cfg.get("team_exact_rank_replay_seed"),
        transition_pocket_sidecar=bool(
            cfg.get("transition_pocket_sidecar", False)
        ),
        require_transition_pocket_sidecar=bool(
            cfg.get("require_transition_pocket_sidecar", False)
        ),
        privileged_semantic_tiebreak=bool(
            cfg.get("privileged_semantic_tiebreak", False)
        ),
        camera_seen_coverage=bool(
            cfg.get("camera_seen_coverage", False)
        ),
        switch_replan_cost=cfg["switch_replan_cost"],
        switch_margin=cfg["switch_margin"],
        switch_match_tolerance_m=cfg["switch_match_tolerance_m"],
        target_switch_replan_distance_m=cfg.get("target_switch_replan_distance_m"),
        legacy_teacher_switch_penalty=bool(cfg.get("legacy_teacher_switch_penalty", False)),
        teacher_scoring_mode=str(cfg.get("teacher_scoring_mode", "utility")),
        teacher_gain_key=str(cfg.get("teacher_gain_key", "future_coverage_gain")),
        teacher_norm_mode=str(cfg.get("teacher_norm_mode", "global")),
        rollout_noise_replay_count=int(
            cfg.get("rollout_noise_replay_count", 1)
        ),
        rollout_noise_replay_seed=cfg.get("rollout_noise_replay_seed"),
        rollout_noise_alpha=float(
            cfg.get("rollout_noise_alpha", ROLLOUT_NOISE_ALPHA)
        ),
        simulate_comm_delivery=bool(cfg.get("simulate_comm_delivery", False)),
        live_resource_belief=bool(cfg.get("live_resource_belief", False)),
        comm_max_range_m=cfg.get("comm_max_range_m"),
        comm_fixed_latency_ms=cfg.get("comm_fixed_latency_ms"),
        comm_fixed_packet_loss_percent=cfg.get("comm_fixed_packet_loss_percent"),
        battery_init_soc_range=cfg.get("battery_init_soc_range"),
        strict_map_delivery=bool(cfg.get("strict_map_delivery", False)),
        realism_profile=str(cfg.get("realism_profile", "legacy")),
        execute_policy=str(cfg.get("execute_policy", "random")),
        execute_model_path=cfg.get("execute_model_path"),
        execute_model_fail_closed=bool(
            cfg.get("execute_model_fail_closed", False)
        ),
        execute_switch_penalty_alpha=float(cfg.get("execute_switch_penalty_alpha", 3.0)),
        execute_switch_penalty_warmup_steps=int(cfg.get("execute_switch_penalty_warmup_steps", 0)),
        execute_switch_penalty_mode=str(cfg.get("execute_switch_penalty_mode", "const")),
        execute_switch_penalty_const=float(cfg.get("execute_switch_penalty_const", 0.15)),
        inject_locked_target_candidate=bool(cfg.get("inject_locked_target_candidate", False)),
        teacher_commitment_bonus=float(cfg.get("teacher_commitment_bonus", 0.0)),
        track_a_keep_switch=bool(cfg.get("track_a_keep_switch", False)),
        travel_overhead_sidecar=bool(cfg.get("travel_overhead_sidecar", False)),
        require_travel_overhead_sidecar=bool(
            cfg.get("require_travel_overhead_sidecar", False)
        ),
        communication_k_step_sidecar=bool(
            cfg.get("communication_k_step_sidecar", False)
        ),
        require_communication_k_step_sidecar=bool(
            cfg.get("require_communication_k_step_sidecar", False)
        ),
        communication_k_steps=(
            None
            if cfg.get("communication_k_steps") is None
            else int(cfg.get("communication_k_steps"))
        ),
        formal_launch_provenance=cfg.get("formal_launch_provenance"),
        recovery_scene_index=cfg.get("recovery_scene_index"),
        recovery_attempt_index=cfg.get("recovery_attempt_index"),
        recovery_protocol_sha256=cfg.get("recovery_protocol_sha256"),
        forced_scene=forced_scene,
    )
    repair_mode = cfg.get("four_head_repair_mode")
    if repair_mode:
        horizon_steps = cfg.get("label_execute_repeat")
        if horizon_steps is None:
            horizon_steps = cfg.get("execute_repeat", 1)
        samples = [
            _attach_four_head_repair_contract(
                sample,
                mode=str(repair_mode),
                heads_spec=cfg.get("four_head_repair_heads"),
                continuation=str(
                    cfg.get("four_head_repair_continuation", "auto")
                ),
                horizon_steps=int(horizon_steps),
            )
            for sample in samples
        ]
    return index, samples, logs


def _write_jsonl(path: Path, items: Iterable[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _atomic_torch_save(value: Any, path: Path) -> None:
    """Publish a sample only after ``torch.save`` completes successfully."""

    temporary = path.with_name(f".{path.name}.{_os.getpid()}.tmp")
    try:
        torch.save(value, temporary)
        _os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _camera_lidar_gap_json_row(
    sample: Mapping[str, Any],
    *,
    sample_path: Path,
    episode_index: int,
) -> dict[str, Any] | None:
    raw_record = sample.get("camera_lidar_gap")
    if raw_record is None:
        return None
    if not isinstance(raw_record, Mapping):
        raise ValueError("sample camera_lidar_gap must be a mapping")
    row = validate_camera_lidar_gap_record(raw_record)
    row.update(
        {
            "sample_key": sample_path.name,
            "sample_path": str(sample_path),
            "episode_index": int(episode_index),
        }
    )
    return row


def _existing_episode_indices(output_dir: Path) -> set[int]:
    indices: set[int] = set()
    for path in output_dir.glob("sample_*.pt"):
        match = SAMPLE_STEP_RE.match(path.name)
        if match:
            indices.add(int(match.group(1)))
    return indices


def _resume_progress(metrics_dir: Path, output_dir: Path) -> tuple[list[float], list[int], int, set[int]]:
    episode_rows = [row for row in _read_jsonl(metrics_dir / "episode_stats.jsonl") if row.get("episode_index") is not None]
    latest_by_episode: dict[int, dict[str, Any]] = {}
    for row in episode_rows:
        latest_by_episode[int(row["episode_index"])] = row
    ordered = [latest_by_episode[idx] for idx in sorted(latest_by_episode)]
    final_coverages = [float(row.get("final_coverage", 0.0)) for row in ordered]
    completion_steps = [int(row.get("completion_steps", 0) or 0) for row in ordered]
    existing_indices = _existing_episode_indices(output_dir)
    saved = sum(1 for _ in output_dir.glob("sample_*.pt"))
    return final_coverages, completion_steps, saved, existing_indices


def _infer_episodes_completed(output_dir: Path, metrics_dir: Path) -> int:
    _, _, _, existing_indices = _resume_progress(metrics_dir, output_dir)
    return int(len(existing_indices))


def _resolve_formal_launch_provenance(
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    """Validate formal launch arguments before any output/runtime side effect."""

    if not bool(args.formal_collection):
        if args.launch_config is not None or args.launch_workflow is not None:
            raise FormalLaunchContractError(
                "--launch-config/--launch-workflow require --formal-collection"
            )
        return None
    if not args.launch_config:
        raise FormalLaunchContractError(
            "formal collection requires --launch-config"
        )
    if not args.launch_workflow:
        raise FormalLaunchContractError(
            "formal collection requires --launch-workflow"
        )
    scene_list_value = args.launch_scene_list or args.scene_list
    if not scene_list_value:
        raise FormalLaunchContractError(
            "formal collection requires --scene-list or --launch-scene-list"
        )
    selected_scene = (
        None if args.map_yaml is None else Path(args.map_yaml)
    )
    return validate_formal_launch(
        Path(args.launch_config),
        workflow=str(args.launch_workflow),
        scene_list_path=Path(scene_list_value),
        cli_values=vars(args),
        seed_index=args.launch_seed_index,
        attempt_index=args.launch_attempt_index,
        selected_scene=selected_scene,
    )


def _assert_resume_launch_identity(
    *,
    run_dir: Path,
    output_dir: Path,
    provenance: dict[str, Any] | None,
) -> None:
    """Forbid resuming a formal run under a missing or different contract."""

    metadata_path = run_dir / "run_metadata.json"
    existing: Mapping[str, Any] = {}
    if metadata_path.is_file():
        try:
            parsed = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise FormalLaunchContractError(
                f"cannot validate existing run metadata: {metadata_path}"
            ) from exc
        if not isinstance(parsed, Mapping):
            raise FormalLaunchContractError(
                f"existing run metadata is not an object: {metadata_path}"
            )
        existing = parsed
    existing_launch = existing.get("formal_collection_launch")
    has_samples = any(output_dir.glob("sample_*.pt"))
    if provenance is None:
        if existing_launch is not None:
            raise FormalLaunchContractError(
                "refusing to resume a formal run without its frozen launch config"
            )
        return
    if existing_launch is None:
        if has_samples:
            raise FormalLaunchContractError(
                "formal run directory contains samples without launch provenance"
            )
        return
    if not isinstance(existing_launch, Mapping):
        raise FormalLaunchContractError(
            "existing formal_collection_launch metadata is invalid"
        )
    for key in ("config_sha256", "workflow", "scene_list_sha256"):
        if existing_launch.get(key) != provenance.get(key):
            raise FormalLaunchContractError(
                f"formal resume provenance mismatch for {key}"
            )


def main() -> None:
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    args = parse_args()
    formal_launch_provenance = _resolve_formal_launch_provenance(args)
    if args.output_dir:
        output_dir = Path(args.output_dir)
        run_dir = output_dir.parent if output_dir.name == "samples" else output_dir
        metrics_dir = run_dir / "metrics"
    elif args.run_dir:
        run_dir = Path(args.run_dir)
        output_dir = run_dir / "samples"
        metrics_dir = run_dir / "metrics"
    else:
        run_paths = ensure_run_dirs("collection", run_name=args.run_name)
        run_dir = run_paths.run_dir
        output_dir = run_paths.samples_dir
        metrics_dir = run_paths.metrics_dir
    _assert_resume_launch_identity(
        run_dir=run_dir,
        output_dir=output_dir,
        provenance=formal_launch_provenance,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    collection_logger = JsonlMetricLogger(
        metrics_dir / "collection_metrics.jsonl",
        dashboard_url=args.dashboard_url,
        run_dir=run_dir,
    )
    episode_logger = JsonlMetricLogger(
        metrics_dir / "episode_stats.jsonl",
        dashboard_url=args.dashboard_url,
        run_dir=run_dir,
    )
    camera_lidar_gap_log_path = metrics_dir / "camera_lidar_gap.jsonl"
    camera_lidar_gap_seen = {
        str(row.get("sample_key"))
        for row in _read_jsonl(camera_lidar_gap_log_path)
        if row.get("sample_key") is not None
    }

    scenes = _load_scene_paths(args.map_yaml, args.scene_list)
    workers = max(1, int(args.workers))
    scene_sampling = str(args.scene_sampling)
    episode_plan = _expand_episode_plan(
        scenes,
        total_samples=int(args.samples),
        scene_sampling=scene_sampling,
        samples_per_scene=int(args.samples_per_scene),
        seed=int(args.seed),
    )
    scheduled_episode_plan = _apply_operational_episode_limit(
        episode_plan,
        scene_sampling=scene_sampling,
        stop_after_episodes=args.operational_stop_after_episodes,
    )
    operational_boundary = int(len(scheduled_episode_plan))
    is_checkpoint_pause = operational_boundary < int(len(episode_plan))

    use_vision_env = bool(args.vision_mode in {"embedded", "ipc"})
    if workers > 1 and args.vision_mode == "embedded":
        logging.getLogger("graph_scorer.collector").warning(
            "workers=%d with vision_mode=embedded: each worker creates a separate "
            "habitat-sim GPU context. GPU memory may be exhausted. "
            "Use --vision-mode none for multi-worker collection.", workers
        )

    cfg = {
        "scenes": scenes,
        "robots": int(args.robots),
        "step_seconds": float(args.step_seconds),
        "match_tolerance": float(args.match_tolerance),
        "observe_tolerance": float(args.observe_tolerance),
        "top_k": int(args.top_k),
        "random_k": int(args.random_k),
        "random_start": bool(args.random_start),
        "episode_steps": int(args.episode_steps),
        "execute_repeat": int(args.execute_repeat),
        "label_execute_repeat": args.label_execute_repeat,
        "candidate_ranking": str(args.candidate_ranking),
        "branch_others_policy": str(args.branch_others_policy),
        "causal_marginal_coverage_labels": bool(
            args.causal_marginal_coverage_labels
        ),
        "consequence_geometry_features": bool(args.consequence_geometry_features),
        "gain_path_visibility_features": bool(
            args.gain_path_visibility_features
        ),
        "gain_path_patch_features": bool(args.gain_path_patch_features),
        "gain_physical_upper_contract": bool(
            args.gain_physical_upper_contract
        ),
        "gain_patch_eligible_channel": int(args.gain_patch_eligible_channel),
        "visual_world_belief": bool(args.visual_world_belief),
        "segformer_checkpoint": args.segformer_checkpoint,
        "segformer_device": str(args.segformer_device),
        "visual_ontology_json": args.visual_ontology_json,
        "initial_pose_yaml": args.initial_pose_yaml,
        "visual_semantic_source": str(args.visual_semantic_source),
        "allow_g4_gt_semantic_oracle": bool(
            args.allow_g4_gt_semantic_oracle
        ),
        "spatial_patch_size": int(args.spatial_patch_size),
        "spatial_patch_resolution_m": float(args.spatial_patch_resolution_m),
        "rollout_mode": args.rollout_mode,
        "rollout_distance_m": float(args.rollout_distance_m),
        "visualize_rollout": bool(args.visualize_rollout),
        "use_vision_env": use_vision_env,
        "vision_mode": str(args.vision_mode),
        "vision_address": str(args.vision_address),
        "enable_intermediate_rgb": bool(args.enable_intermediate_rgb),
        "scene_glb": args.scene_glb,
        "data_path": args.data_path,
        "width": int(args.width),
        "height": int(args.height),
        "gpu_device_id": int(args.gpu_device_id),
        "sampling_strategy": str(args.sampling_strategy),
        "four_head_repair_mode": args.four_head_repair_mode,
        "four_head_repair_heads": args.four_head_repair_heads,
        "four_head_repair_continuation": str(args.four_head_repair_continuation),
        "future_better_k": int(args.future_better_k),
        "future_better_margin": float(args.future_better_margin),
        "future_comm_k": int(args.future_comm_k),
        "planner_horizon": int(args.planner_horizon),
        "planner_beam_width": int(args.planner_beam_width),
        "planner_candidate_limit": int(args.planner_candidate_limit),
        "planner_discount": float(args.planner_discount),
        "team_max_root_joint_actions": int(args.team_max_root_joint_actions),
        "team_corrected_exact": bool(args.team_corrected_exact),
        "team_exact_rank_replay_count": int(args.team_exact_rank_replay_count),
        "team_exact_rank_target_matrix": str(args.team_exact_rank_target_matrix),
        "team_exact_rank_train_return_iqr": args.team_exact_rank_train_return_iqr,
        "team_exact_rank_alpha": float(args.team_exact_rank_alpha),
        "team_exact_rank_replay_seed": args.team_exact_rank_replay_seed,
        "transition_pocket_sidecar": bool(args.transition_pocket_sidecar),
        "require_transition_pocket_sidecar": bool(
            args.require_transition_pocket_sidecar
        ),
        "privileged_semantic_tiebreak": bool(
            args.privileged_semantic_tiebreak
        ),
        "camera_seen_coverage": bool(args.camera_seen_coverage),
        "team_clear_bonus_tiebreak": float(args.team_clear_bonus_tiebreak),
        "team_remain_penalty_tiebreak": float(args.team_remain_penalty_tiebreak),
        "team_idle_penalty": float(args.team_idle_penalty),
        "switch_replan_cost": float(args.switch_replan_cost),
        "switch_margin": float(args.switch_margin),
        "switch_match_tolerance_m": float(args.switch_match_tolerance_m),
        "target_switch_replan_distance_m": args.target_switch_replan_distance_m,
        "legacy_teacher_switch_penalty": bool(args.legacy_teacher_switch_penalty),
        "teacher_scoring_mode": str(args.teacher_scoring_mode),
        "teacher_gain_key": str(args.teacher_gain_key),
        "teacher_norm_mode": str(args.teacher_norm_mode),
        "rollout_noise_replay_count": int(args.rollout_noise_replay_count),
        "rollout_noise_replay_seed": args.rollout_noise_replay_seed,
        "rollout_noise_alpha": float(args.rollout_noise_alpha),
        "simulate_comm_delivery": bool(args.simulate_comm_delivery),
        "live_resource_belief": bool(args.live_resource_belief),
        "comm_max_range_m": args.comm_max_range_m,
        "comm_fixed_latency_ms": args.comm_fixed_latency_ms,
        "comm_fixed_packet_loss_percent": args.comm_fixed_packet_loss_percent,
        "battery_init_soc_range": args.battery_init_soc_range,
        "strict_map_delivery": bool(args.strict_map_delivery),
        "realism_profile": str(args.realism_profile),
        "execute_policy": args.execute_policy,
        "execute_model_path": args.execute_model_path,
        "execute_model_fail_closed": bool(args.execute_model_fail_closed),
        "execute_switch_penalty_alpha": float(args.execute_switch_penalty_alpha),
        "execute_switch_penalty_warmup_steps": int(args.execute_switch_penalty_warmup_steps),
        "execute_switch_penalty_mode": str(args.execute_switch_penalty_mode),
        "execute_switch_penalty_const": float(args.execute_switch_penalty_const),
        "inject_locked_target_candidate": bool(args.inject_locked_target_candidate),
        "teacher_commitment_bonus": float(args.teacher_commitment_bonus),
        "track_a_keep_switch": bool(args.track_a_keep_switch),
        "travel_overhead_sidecar": bool(args.travel_overhead_sidecar),
        "require_travel_overhead_sidecar": bool(
            args.require_travel_overhead_sidecar
        ),
        "communication_k_step_sidecar": bool(
            args.communication_k_step_sidecar
        ),
        "require_communication_k_step_sidecar": bool(
            args.require_communication_k_step_sidecar
        ),
        "communication_k_steps": (
            None
            if args.communication_k_steps is None
            else int(args.communication_k_steps)
        ),
        "formal_launch_provenance": formal_launch_provenance,
        "recovery_scene_index": args.recovery_scene_index,
        "recovery_attempt_index": args.recovery_attempt_index,
        "recovery_protocol_sha256": args.recovery_protocol_sha256,
    }

    episode_final_coverages, episode_completion_steps, saved, completed_episode_indices = _resume_progress(metrics_dir, output_dir)
    allowed_episode_indices = {int(item[0]) for item in scheduled_episode_plan}
    unexpected_indices = completed_episode_indices - allowed_episode_indices
    if unexpected_indices:
        raise ValueError(
            "run already contains episodes beyond the requested operational "
            f"boundary: {sorted(unexpected_indices)[:10]}"
        )
    pending_plan = [
        item
        for item in scheduled_episode_plan
        if item[0] not in completed_episode_indices
    ]
    jobs = [(idx, sample_seed, forced_scene, cfg) for idx, sample_seed, forced_scene in pending_plan]

    visual_log_path = Path(args.visual_log) if args.visual_log else metrics_dir / "rollout_visual_log.jsonl"
    total_episodes = int(len(episode_plan))
    write_run_metadata(
        run_dir / "run_metadata.json",
        {
            "run_type": "collection",
            "run_dir": str(run_dir),
            "samples_target": total_episodes,
            "operational_stop_after_episodes": operational_boundary,
            "operational_checkpoint_pause": bool(is_checkpoint_pause),
            "robots": int(args.robots),
            "scene_list": scenes,
            "scene_sampling": scene_sampling,
            "samples_per_scene": int(args.samples_per_scene),
            "workers": int(workers),
            "four_head_repair": (
                None
                if args.four_head_repair_mode is None
                else {
                    "schema": "four_head_repair.v1",
                    "mode": str(args.four_head_repair_mode),
                    "heads": None
                    if args.four_head_repair_heads is None
                    else str(args.four_head_repair_heads),
                    "continuation": str(args.four_head_repair_continuation),
                }
            ),
            "strict_physical_sidecars": {
                "travel_overhead_enabled": bool(args.travel_overhead_sidecar),
                "travel_overhead_required": bool(
                    args.require_travel_overhead_sidecar
                ),
                "communication_k_step_enabled": bool(
                    args.communication_k_step_sidecar
                ),
                "communication_k_step_required": bool(
                    args.require_communication_k_step_sidecar
                ),
                "communication_k_steps": (
                    None
                    if args.communication_k_steps is None
                    else int(args.communication_k_steps)
                ),
                "schema_travel": TRAVEL_COST_OVERHEAD_SCHEMA,
                "schema_communication": COMM_RISK_K_STEP_SCHEMA,
            },
            "gain_physical_upper_contract": (
                None
                if not args.gain_physical_upper_contract
                else {
                    "schema": "gain_physical_upper_bound.v1",
                    "eligible_channel": int(args.gain_patch_eligible_channel),
                    "eligible_channel_name": GAIN_PATH_PATCH_CHANNELS[
                        int(args.gain_patch_eligible_channel)
                    ],
                }
            ),
            "enable_intermediate_rgb": bool(args.enable_intermediate_rgb),
            "initial_pose_yaml": args.initial_pose_yaml,
            "formal_collection_launch": formal_launch_provenance,
            "e1_recovery": (
                None
                if args.recovery_scene_index is None
                else {
                    "scene_index": int(args.recovery_scene_index),
                    "attempt_index": int(args.recovery_attempt_index),
                    "recovery_protocol_sha256": str(
                        args.recovery_protocol_sha256
                    ),
                    "sample_overwrite_forbidden": bool(
                        args.forbid_sample_overwrite
                    ),
                }
            ),
            "status": "collecting",
            "episodes_completed": int(_infer_episodes_completed(output_dir, metrics_dir)),
        },
    )
    collection_logger.log_run_status("collecting", status_message="collection started")

    if not pending_plan:
        terminal_status = "checkpoint_paused" if is_checkpoint_pause else "complete"
        terminal_message = (
            f"collection paused at operational episode boundary {operational_boundary}"
            if is_checkpoint_pause
            else "collection already complete"
        )
        update_run_metadata(
            run_dir / "run_metadata.json",
            {
                "status": terminal_status,
                "status_message": terminal_message,
                "episodes_completed": int(_infer_episodes_completed(output_dir, metrics_dir)),
            },
        )
        collection_logger.log_run_status(
            terminal_status,
            status_message=terminal_message,
        )
        print(f"Collection boundary already complete in {output_dir}")
        print(f"Run directory: {run_dir}")
        return

    live_window = None
    if bool(args.live_window) and workers == 1:
        from simulation_habitat.lite_live_window import LiteLiveWindow  # lazy: avoids matplotlib crash in spawned workers
        live_window = LiteLiveWindow(slot_count=1, draw_fps=float(args.live_window_fps), follow_latest=True, title="Teacher Collector Live")

    try:
        if workers == 1:
            labeler = OneStepLabeler(
                step_seconds=float(args.step_seconds),
                match_tolerance_m=float(args.match_tolerance),
                observe_tolerance_m=float(args.observe_tolerance),
            )
            for idx, sample_seed, forced_scene in pending_plan:
                samples, logs = _collect_single_sample(
                    scenes=scenes,
                    robots=int(args.robots),
                    labeler=labeler,
                    sample_seed=sample_seed,
                    episode_index=int(idx),
                    top_k=int(args.top_k),
                    random_k=int(args.random_k),
                    random_start=bool(args.random_start),
                    rollout_mode=args.rollout_mode,
                    rollout_distance_m=float(args.rollout_distance_m),
                    visualize_rollout=bool(args.visualize_rollout),
                    use_vision_env=use_vision_env,
                    vision_mode=str(args.vision_mode),
                    vision_address=str(args.vision_address),
                    enable_intermediate_rgb=bool(args.enable_intermediate_rgb),
                    scene_glb=args.scene_glb,
                    data_path=args.data_path,
                    width=int(args.width),
                    height=int(args.height),
                    gpu_device_id=int(args.gpu_device_id),
                    episode_steps=int(args.episode_steps),
                    execute_repeat=int(args.execute_repeat),
                    label_execute_repeat=args.label_execute_repeat,
                    candidate_ranking=str(args.candidate_ranking),
                    branch_others_policy=str(args.branch_others_policy),
                    causal_marginal_coverage_labels=bool(
                        args.causal_marginal_coverage_labels
                    ),
                    consequence_geometry_features=bool(
                        args.consequence_geometry_features
                    ),
                    gain_path_visibility_features=bool(
                        args.gain_path_visibility_features
                    ),
                    gain_path_patch_features=bool(
                        args.gain_path_patch_features
                    ),
                    gain_physical_upper_contract=bool(
                        args.gain_physical_upper_contract
                    ),
                    gain_patch_eligible_channel=int(
                        args.gain_patch_eligible_channel
                    ),
                    visual_world_belief=bool(args.visual_world_belief),
                    segformer_checkpoint=args.segformer_checkpoint,
                    segformer_device=str(args.segformer_device),
                    visual_ontology_json=args.visual_ontology_json,
                    visual_semantic_source=str(args.visual_semantic_source),
                    allow_g4_gt_semantic_oracle=bool(
                        args.allow_g4_gt_semantic_oracle
                    ),
                    spatial_patch_size=int(args.spatial_patch_size),
                    spatial_patch_resolution_m=float(
                        args.spatial_patch_resolution_m
                    ),
                    sampling_strategy=str(args.sampling_strategy),
                    future_better_k=int(args.future_better_k),
                    future_better_margin=float(args.future_better_margin),
                    future_comm_k=int(args.future_comm_k),
                    planner_horizon=int(args.planner_horizon),
                    planner_beam_width=int(args.planner_beam_width),
                    planner_candidate_limit=int(args.planner_candidate_limit),
                    planner_discount=float(args.planner_discount),
                    team_max_root_joint_actions=int(args.team_max_root_joint_actions),
                    team_corrected_exact=bool(args.team_corrected_exact),
                    team_clear_bonus_tiebreak=float(args.team_clear_bonus_tiebreak),
                    team_remain_penalty_tiebreak=float(args.team_remain_penalty_tiebreak),
                    team_idle_penalty=float(args.team_idle_penalty),
                    team_exact_rank_replay_count=int(
                        args.team_exact_rank_replay_count
                    ),
                    team_exact_rank_target_matrix=str(
                        args.team_exact_rank_target_matrix
                    ),
                    team_exact_rank_train_return_iqr=(
                        args.team_exact_rank_train_return_iqr
                    ),
                    team_exact_rank_alpha=float(args.team_exact_rank_alpha),
                    team_exact_rank_replay_seed=args.team_exact_rank_replay_seed,
                    transition_pocket_sidecar=bool(
                        args.transition_pocket_sidecar
                    ),
                    require_transition_pocket_sidecar=bool(
                        args.require_transition_pocket_sidecar
                    ),
                    privileged_semantic_tiebreak=bool(
                        args.privileged_semantic_tiebreak
                    ),
                    camera_seen_coverage=bool(args.camera_seen_coverage),
                    switch_replan_cost=float(args.switch_replan_cost),
                    switch_margin=float(args.switch_margin),
                    switch_match_tolerance_m=float(args.switch_match_tolerance_m),
                    target_switch_replan_distance_m=args.target_switch_replan_distance_m,
                    legacy_teacher_switch_penalty=bool(args.legacy_teacher_switch_penalty),
                    teacher_scoring_mode=str(args.teacher_scoring_mode),
                    teacher_gain_key=str(args.teacher_gain_key),
                    teacher_norm_mode=str(args.teacher_norm_mode),
                    rollout_noise_replay_count=int(
                        args.rollout_noise_replay_count
                    ),
                    rollout_noise_replay_seed=args.rollout_noise_replay_seed,
                    rollout_noise_alpha=float(args.rollout_noise_alpha),
                    simulate_comm_delivery=bool(args.simulate_comm_delivery),
                    live_resource_belief=bool(args.live_resource_belief),
                    comm_max_range_m=args.comm_max_range_m,
                    comm_fixed_latency_ms=args.comm_fixed_latency_ms,
                    comm_fixed_packet_loss_percent=args.comm_fixed_packet_loss_percent,
                    battery_init_soc_range=args.battery_init_soc_range,
                    strict_map_delivery=bool(args.strict_map_delivery),
                    realism_profile=str(args.realism_profile),
                    execute_policy=args.execute_policy,
                    execute_model_path=args.execute_model_path,
                    execute_model_fail_closed=bool(
                        args.execute_model_fail_closed
                    ),
                    execute_switch_penalty_alpha=float(args.execute_switch_penalty_alpha),
                    execute_switch_penalty_warmup_steps=int(args.execute_switch_penalty_warmup_steps),
                    execute_switch_penalty_mode=str(args.execute_switch_penalty_mode),
                    execute_switch_penalty_const=float(args.execute_switch_penalty_const),
                    inject_locked_target_candidate=bool(args.inject_locked_target_candidate),
                    teacher_commitment_bonus=float(args.teacher_commitment_bonus),
                    track_a_keep_switch=bool(args.track_a_keep_switch),
                    travel_overhead_sidecar=bool(args.travel_overhead_sidecar),
                    require_travel_overhead_sidecar=bool(
                        args.require_travel_overhead_sidecar
                    ),
                    communication_k_step_sidecar=bool(
                        args.communication_k_step_sidecar
                    ),
                    require_communication_k_step_sidecar=bool(
                        args.require_communication_k_step_sidecar
                    ),
                    communication_k_steps=(
                        None
                        if args.communication_k_steps is None
                        else int(args.communication_k_steps)
                    ),
                    formal_launch_provenance=formal_launch_provenance,
                    recovery_scene_index=args.recovery_scene_index,
                    recovery_attempt_index=args.recovery_attempt_index,
                    recovery_protocol_sha256=args.recovery_protocol_sha256,
                    live_window=live_window,
                    forced_scene=forced_scene,
                )
                if args.four_head_repair_mode:
                    direct_horizon = args.label_execute_repeat
                    if direct_horizon is None:
                        direct_horizon = args.execute_repeat
                    samples = [
                        _attach_four_head_repair_contract(
                            sample,
                            mode=str(args.four_head_repair_mode),
                            heads_spec=args.four_head_repair_heads,
                            continuation=str(args.four_head_repair_continuation),
                            horizon_steps=int(direct_horizon),
                        )
                        for sample in samples
                    ]
                for step_id, sample in enumerate(samples):
                    sample_path = output_dir / f"sample_{idx:06d}_step_{step_id:03d}.pt"
                    if formal_launch_provenance is not None:
                        attach_formal_launch_provenance(
                            sample, formal_launch_provenance
                        )
                    if (
                        sample.get("teacher_label_exact_or_sampled") == "exact"
                        or has_track_a_keep_switch_schema(sample)
                        or sample.get("visual_world_belief") is not None
                        or sample.get(FOUR_HEAD_REPAIR_KEY) is not None
                    ):
                        validate_teacher_sample(sample, source=str(sample_path))
                    if sample_path.exists():
                        if args.forbid_sample_overwrite:
                            raise FileExistsError(
                                f"refusing to overwrite recovery sample: {sample_path}"
                            )
                    if _os.environ.get("COLLECT_SLIM_V11") == "1":
                        from graph_scorer.training.slim_v11 import slim_sample as _slim_sample
                        _atomic_torch_save(_slim_sample(sample, source=str(sample_path)), sample_path)
                    else:
                        _atomic_torch_save(sample, sample_path)
                    gap_row = _camera_lidar_gap_json_row(
                        sample,
                        sample_path=sample_path,
                        episode_index=idx,
                    )
                    if (
                        gap_row is not None
                        and gap_row["sample_key"] not in camera_lidar_gap_seen
                    ):
                        _write_jsonl(camera_lidar_gap_log_path, [gap_row])
                        camera_lidar_gap_seen.add(str(gap_row["sample_key"]))
                    saved += 1
                if samples:
                    final_sample = samples[-1]
                    episode_stats = _summarize_episode(final_sample, idx, len(samples))
                    episode_final_coverages.append(float(episode_stats["final_coverage"]))
                    episode_completion_steps.append(int(episode_stats["completion_steps"]))
                    episode_logger.log("episode_stats", episode_stats)
                    update_run_metadata(
                        run_dir / "run_metadata.json",
                        {
                            "episodes_completed": int(_infer_episodes_completed(output_dir, metrics_dir)),
                        },
                    )
                    collection_logger.log(
                        "collection_progress",
                        {
                            "episodes_completed": int(len(episode_final_coverages)),
                            "samples_saved": int(saved),
                            "mean_final_coverage": float(sum(episode_final_coverages) / len(episode_final_coverages)),
                            "mean_completion_steps": float(sum(episode_completion_steps) / len(episode_completion_steps)),
                        },
                    )
                if args.visualize_rollout:
                    _write_jsonl(visual_log_path, logs)
        else:
            # Spawned workers don't inherit shell PYTHONPATH; set it in
            # os.environ so the child processes can resolve module imports.
            _spawn_pythonpath = _os.environ.get("PYTHONPATH", "")
            _sim_py = _os.path.abspath(_os.path.join(_os.getcwd(), "..", "simulation_habitat", "python"))
            _cwd = _os.path.abspath(_os.getcwd())
            _needed = [p for p in [_cwd, _sim_py] if p not in _spawn_pythonpath.split(_os.pathsep)]
            if _needed:
                _os.environ["PYTHONPATH"] = _os.pathsep.join(_needed + [_spawn_pythonpath] if _spawn_pythonpath else _needed)

            with mp.get_context("spawn").Pool(processes=workers) as pool:
                # Wrap imap_unordered to improve diagnostics on worker crashes.
                # Pool workers that segfault (e.g. inside habitat-sim C++ code)
                # raise MaybeEncodingError with opaque messages; we surface the
                # worker index here to help identify which job caused the crash.
                _it = pool.imap_unordered(_worker_collect, jobs)
                _episode_failures = 0
                _consecutive_failures = 0
                while True:
                    try:
                        result = next(_it)
                    except StopIteration:
                        break
                    except Exception as exc:
                        # A single episode can die on data grounds (e.g. the
                        # fail-closed camera projection audit on a degenerate
                        # random-start pose).  Skip it: the episode wrote no
                        # samples, so the dataset stays clean.  Only abort on
                        # sustained consecutive failures, which indicate the
                        # pool itself is broken rather than one bad episode.
                        _episode_failures += 1
                        _consecutive_failures += 1
                        logging.getLogger("graph_scorer.collector").error(
                            "episode job failed (%d total, %d consecutive): %s",
                            _episode_failures,
                            _consecutive_failures,
                            exc,
                        )
                        if _consecutive_failures >= max(4, workers):
                            raise RuntimeError(
                                f"Worker pool iteration failed {_consecutive_failures}x consecutively. "
                                f"Total jobs submitted={len(jobs)}, completed={saved}. "
                                f"Common causes: GPU memory exhaustion (--workers > 1 with "
                                f"--vision-mode embedded), fd limit, or habitat-sim segfault. "
                                f"Last error: {exc}"
                            ) from exc
                        continue
                    _consecutive_failures = 0
                    idx, samples, logs = result
                    for step_id, sample in enumerate(samples):
                        sample_path = output_dir / f"sample_{idx:06d}_step_{step_id:03d}.pt"
                        if formal_launch_provenance is not None:
                            attach_formal_launch_provenance(
                                sample, formal_launch_provenance
                            )
                        if (
                            sample.get("teacher_label_exact_or_sampled") == "exact"
                            or has_track_a_keep_switch_schema(sample)
                            or sample.get("visual_world_belief") is not None
                            or sample.get(FOUR_HEAD_REPAIR_KEY) is not None
                        ):
                            validate_teacher_sample(sample, source=str(sample_path))
                        if sample_path.exists():
                            if args.forbid_sample_overwrite:
                                raise FileExistsError(
                                    "refusing to overwrite recovery sample: "
                                    f"{sample_path}"
                                )
                        if _os.environ.get("COLLECT_SLIM_V11") == "1":
                            from graph_scorer.training.slim_v11 import slim_sample as _slim_sample
                            _atomic_torch_save(_slim_sample(sample, source=str(sample_path)), sample_path)
                        else:
                            _atomic_torch_save(sample, sample_path)
                        gap_row = _camera_lidar_gap_json_row(
                            sample,
                            sample_path=sample_path,
                            episode_index=idx,
                        )
                        if (
                            gap_row is not None
                            and gap_row["sample_key"] not in camera_lidar_gap_seen
                        ):
                            _write_jsonl(camera_lidar_gap_log_path, [gap_row])
                            camera_lidar_gap_seen.add(str(gap_row["sample_key"]))
                        saved += 1
                    if samples:
                        episode_stats = _summarize_episode(samples[-1], idx, len(samples))
                        episode_final_coverages.append(float(episode_stats["final_coverage"]))
                        episode_completion_steps.append(int(episode_stats["completion_steps"]))
                        episode_logger.log("episode_stats", episode_stats)
                        update_run_metadata(
                            run_dir / "run_metadata.json",
                            {
                                "episodes_completed": int(_infer_episodes_completed(output_dir, metrics_dir)),
                            },
                        )
                        collection_logger.log(
                            "collection_progress",
                            {
                                "episodes_completed": int(len(episode_final_coverages)),
                                "samples_saved": int(saved),
                                "mean_final_coverage": float(sum(episode_final_coverages) / len(episode_final_coverages)),
                                "mean_completion_steps": float(sum(episode_completion_steps) / len(episode_completion_steps)),
                            },
                        )
                    if args.visualize_rollout:
                        _write_jsonl(visual_log_path, logs)
        completed_after = _existing_episode_indices(output_dir)
        missing_at_boundary = allowed_episode_indices - completed_after
        if missing_at_boundary:
            raise RuntimeError(
                "operational checkpoint underfilled; missing episode indices "
                f"{sorted(missing_at_boundary)[:10]}"
            )
        terminal_status = "checkpoint_paused" if is_checkpoint_pause else "complete"
        terminal_message = (
            f"collection paused at operational episode boundary {operational_boundary}"
            if is_checkpoint_pause
            else "collection finished"
        )
        update_run_metadata(
            run_dir / "run_metadata.json",
            {
                "status": terminal_status,
                "status_message": terminal_message,
                "episodes_completed": int(_infer_episodes_completed(output_dir, metrics_dir)),
            },
        )
        collection_logger.log_run_status(
            terminal_status,
            status_message=terminal_message,
        )
    except Exception as exc:
        update_run_metadata(
            run_dir / "run_metadata.json",
            {
                "status": "failed",
                "status_message": str(exc),
                "episodes_completed": int(_infer_episodes_completed(output_dir, metrics_dir)),
            },
        )
        collection_logger.log_run_status("failed", status_message=str(exc))
        raise
    finally:
        if live_window is not None:
            live_window.close()

    print(f"Collected {saved} samples into {output_dir}")
    print(f"Run directory: {run_dir}")
    if args.visualize_rollout:
        print(f"Rollout logs saved to {visual_log_path}")


def _summarize_episode(sample: dict[str, Any], episode_index: int, completion_steps: int) -> dict[str, Any]:
    resource_labels = sample.get("resource_labels", {}) or {}
    comm_labels = sample.get("comm_labels", {}) or {}
    meta = sample.get("meta", {}) or {}
    scene = meta.get("scene")

    def _tensor_stats(value: Any) -> dict[str, float] | None:
        # Strict sidecars are mappings containing schema/provenance strings in
        # addition to numeric tensors.  Episode summaries are a numeric view;
        # metadata must not make an otherwise valid collection fail at the
        # terminal bookkeeping step.
        if isinstance(value, Mapping):
            return None
        try:
            tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        except (TypeError, ValueError, RuntimeError):
            return None
        tensor = tensor.float()
        if tensor.numel() == 0:
            return {"max": 0.0, "mean": 0.0, "p95": 0.0}
        return {
            "max": float(tensor.max().item()),
            "mean": float(tensor.mean().item()),
            "p95": float(torch.quantile(tensor.flatten(), 0.95).item()),
        }

    return {
        "episode_index": int(episode_index),
        "scene": scene,
        "scene_name": Path(str(scene)).parent.name if scene else None,
        "completion_steps": int(completion_steps),
        "final_coverage": float(meta.get("coverage_rate", 0.0)),
        "selected_pairs": int(meta.get("selected_pairs", 0)),
        "resource_stats": {
            key: stats
            for key, val in resource_labels.items()
            if (stats := _tensor_stats(val)) is not None
        },
        "comm_stats": {
            key: stats
            for key, val in comm_labels.items()
            if (stats := _tensor_stats(val)) is not None
        },
    }


if __name__ == "__main__":
    main()
