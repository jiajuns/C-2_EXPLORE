"""Offline trainer for teacher-supervised one-step collaborative scorer learning."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch.nn.parameter import UninitializedBuffer, UninitializedParameter
from torch.utils.data import DataLoader

from graph_scorer.assignment import solve_assignment
from graph_scorer.model.scorer import AUX_HEAD_SPECS, CollaborativeScorer
from graph_scorer.model.ablations import (
    memoryless_gain_discovery_target_view,
    memoryless_gain_patch_view,
    resolve_scorer_ablation,
)
from graph_scorer.monitoring import JsonlMetricLogger
from graph_scorer.model.rule_score import compute_rule_score
from graph_scorer.switch_advantage import (
    derive_switch_advantage_target,
    switch_advantage_contract,
    switch_advantage_scale,
)
from graph_scorer.physical_switch import (
    PHYSICAL_SWITCH_ADVERSE_THRESHOLDS,
    PHYSICAL_SWITCH_COMPONENTS,
    derive_physical_switch_outcomes,
    derive_physical_switch_risk,
    physical_switch_component_scales,
    physical_switch_contract,
    stack_physical_switch_components,
)
from graph_scorer.switch_public_identity import (
    EXPLICIT_KEEP_MATCH_CONTRACT,
    EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT,
    PublicKeepIdentity,
    explicit_public_keep_enabled,
    validate_public_keep_identity,
)
from graph_scorer.consequence_contracts import (
    communication_risk_contract,
    coverage_gain_contract,
    travel_cost_contract,
)
from graph_scorer.training.teacher_dataset import (
    OWNER_PRIVATE_BC_SCHEMA,
    TeacherDataset,
    collate_teacher_samples,
)
from graph_scorer.training.v22_losses import (
    V22Phase1Loss,
    _decision_scores_with_private,
    _row_rank_pair_counts,
    _score_supervision_gap_row_weights,
    _structured_hamming_margin_loss,
)
from graph_scorer.training.teacher_training_plots import plot_teacher_training_history
from graph_scorer.training.semantic_target_overlay import (
    SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA_V2,
    SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMAS,
    resolve_semantic_class_balance,
    summarize_semantic_overlay_class_mass,
)
from graph_scorer.training.memory_ablation_overlay import (
    MEMORY_TARGET_CONTRACT_SCHEMA,
    MEMORY_TARGET_OVERLAY_REPORT_SCHEMA,
    MEMORY_TARGET_OVERLAY_SCHEMA,
)
from graph_scorer.training.ablation_training_contract import (
    build_ablation_training_contract,
    is_controlled_ablation_config,
    require_matching_ablation_training_contract,
)
from graph_scorer.training.joint_all_head_provenance import (
    JOINT_RESOLVED_CONFIG_PROVENANCE_SCHEMA,
    TEACHER_FILE_CONTENT_PANEL_HASH_SCHEMA,
    TEACHER_FILE_PANEL_HASH_SCHEMA,
    canonical_sha256,
    teacher_file_inventory_sha256,
    teacher_file_panel_sha256,
)
from graph_scorer.training.aux_head_acceptance import (
    CANONICAL_HEADS as CANONICAL_CONSEQUENCE_HEADS,
    build_evaluation_subject as build_aux_head_evaluation_subject,
    reconcile_head_acceptance_bindings,
    validate_head_acceptance_bindings,
)
from graph_scorer.training.four_consequence_teacher import (
    resolve_teacher_targets as resolve_four_consequence_teacher_targets,
    teacher_consequence_contributions,
    teacher_contract as four_consequence_teacher_contract,
)
from graph_scorer.training.four_head_repair_contract import (
    CANONICAL_HEADS as FOUR_HEAD_REPAIR_HEADS,
    MODE_FULL as FOUR_HEAD_REPAIR_FULL_MODE,
    MODE_VISUAL_ONLY as FOUR_HEAD_REPAIR_VISUAL_ONLY_MODE,
    REPAIR_LEGACY_MODEL_HEADS,
    REPAIR_MODEL_HEADS,
    VISUAL_ONLY_HEADS,
    canonical_head_name as canonical_four_head_repair_name,
    resolve_four_head_repair_config,
)
from graph_scorer.training.spatial_completion_losses import (
    SPATIAL_TARGET_SCHEMA_V2,
    binary_auprc,
    exclude_invalid_patch_anchor_supervision,
    spatial_completion_loss,
)
from graph_scorer.visual_world_belief import resolve_world_belief_alias
from graph_scorer.travel_cost import (
    TRAVEL_COST_ASTAR_HISTORY_KEY,
    truncated_belief_astar_cost,
)
from graph_scorer.consequence_target_contracts import (
    COMM_RISK_K_STEP_MODE,
    TRAVEL_COST_OVERHEAD_MODE,
    resolve_communication_risk_supervision,
    resolve_travel_cost_supervision,
    validate_training_target_modes,
)
from graph_scorer.spatial_d4 import (
    deterministic_spatial_d4_index,
    transform_spatial_completion_targets_d4,
    validate_spatial_d4_config,
)

logger = logging.getLogger("graph_scorer.teacher_trainer")

TRAINING_RNG_STATE_SCHEMA = "teacher_training_rng_state.v1"
SEMANTIC_EARLY_STOPPING_STATE_SCHEMA = (
    "teacher_semantic_early_stopping_state.v1"
)
AUX_HEAD_PROVENANCE_SCHEMA = "aux_head_training_provenance.v1"

_SAMPLE_RE = re.compile(r"(sample_\d+)_step_\d+\.pt$")


def _cpu_state_dict_snapshot(model: torch.nn.Module) -> Dict[str, Any]:
    """Clone one coherent model snapshot for state and contract hashing."""

    snapshot: Dict[str, Any] = {}
    for raw_name, value in model.state_dict().items():
        name = str(raw_name)
        if isinstance(value, (UninitializedParameter, UninitializedBuffer)):
            # Uninitialized tensors carry no storage.  A fresh instance keeps
            # the schema visible without aliasing live module state.
            snapshot[name] = type(value)()
        elif torch.is_tensor(value):
            snapshot[name] = value.detach().cpu().clone()
        else:
            raise TypeError(f"model state value is not a tensor: {name}")
    return snapshot


def _dataset_info_with_resolved_config_provenance(
    dataset_info: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    resolved = dict(dataset_info)
    resolved["resolved_config_provenance"] = {
        "schema": JOINT_RESOLVED_CONFIG_PROVENANCE_SCHEMA,
        "canonical_sha256": canonical_sha256(config),
        "scope": "fully_resolved_checkpoint_config",
    }
    return resolved


def _file_sha256_if_present(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_content_sha256(value: torch.Tensor) -> str:
    """Hash one tensor by dtype, shape, and exact bytes."""

    if isinstance(value, UninitializedParameter):
        return hashlib.sha256(b"uninitialized_parameter").hexdigest()
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("utf-8"))
    digest.update(b"\0")
    digest.update(json.dumps(list(tensor.shape)).encode("utf-8"))
    digest.update(b"\0")
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _aux_head_module_prefixes(head: str) -> tuple[str, ...]:
    spec = AUX_HEAD_SPECS.get(str(head))
    if not isinstance(spec, Mapping):
        return ()
    return tuple(f"{name}." for name in spec.get("modules", ()))


def _aux_head_hashes(
    model: torch.nn.Module,
    *,
    state_dict: Optional[Mapping[str, Any]] = None,
    heads: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return deterministic per-head state and parameter hashes.

    ``state_dict`` may come from an initialization checkpoint. Parameter names
    are resolved from the target model so buffers and parameters remain
    distinguishable while comparing architecture-compatible checkpoints.
    """

    state_dict_fn = getattr(model, "state_dict", None)
    named_parameters_fn = getattr(model, "named_parameters", None)
    if state_dict is None:
        if not callable(state_dict_fn):
            return {}
        state = state_dict_fn()
    else:
        state = state_dict
    if not isinstance(state, Mapping):
        return {}
    active = tuple(
        str(name)
        for name in (
            getattr(model, "active_aux_heads", ())
            if heads is None
            else heads
        )
    )
    parameter_names = (
        {str(name) for name, _ in named_parameters_fn()}
        if callable(named_parameters_fn)
        else set()
    )
    report: Dict[str, Dict[str, Any]] = {}
    for head in active:
        prefixes = _aux_head_module_prefixes(head)
        tensor_rows = []
        parameter_rows = []
        for raw_name, raw_value in state.items():
            name = str(raw_name)
            if not prefixes or not any(name.startswith(prefix) for prefix in prefixes):
                continue
            if not torch.is_tensor(raw_value) and not isinstance(
                raw_value, UninitializedParameter
            ):
                continue
            row = {
                "name": name,
                "sha256": _tensor_content_sha256(raw_value),
            }
            tensor_rows.append(row)
            if name in parameter_names:
                parameter_rows.append(row)

        def group_sha256(rows: Sequence[Mapping[str, Any]]) -> Optional[str]:
            if not rows:
                return None
            payload = json.dumps(
                sorted((dict(row) for row in rows), key=lambda row: row["name"]),
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
            return hashlib.sha256(payload).hexdigest()

        report[head] = {
            "tensor_sha256": group_sha256(tensor_rows),
            "parameter_sha256": group_sha256(parameter_rows),
            "tensor_count": len(tensor_rows),
            "parameter_count": len(parameter_rows),
        }
    return report


def _ordered_aux_head_subset(
    active_heads: Sequence[str], values: Iterable[Any]
) -> list[str]:
    requested = {str(value) for value in values}
    return [str(head) for head in active_heads if str(head) in requested]


def _parent_deployable_aux_heads(contract: Mapping[str, Any]) -> tuple[str, ...]:
    raw = contract.get("deployable_heads")
    if raw is None:
        raw = contract.get("trained_heads", ())
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple, set)):
        raise TypeError("checkpoint aux_contract deployable heads must be a sequence")
    return tuple(dict.fromkeys(str(value) for value in raw))


def _declared_aux_head_tensor_hashes(
    contract: Mapping[str, Any],
) -> Dict[str, str]:
    """Resolve and cross-check optional per-head hashes in a checkpoint contract."""

    resolved: Dict[str, str] = {}
    top_level = contract.get("head_tensor_sha256")
    if top_level is not None and not isinstance(top_level, Mapping):
        raise TypeError("checkpoint aux_contract head_tensor_sha256 must be a mapping")
    for raw_head, raw_digest in (top_level or {}).items():
        if raw_digest is None:
            continue
        head = str(raw_head)
        digest = str(raw_digest)
        if digest:
            resolved[head] = digest

    per_head = contract.get("head_training_provenance")
    if per_head is not None and not isinstance(per_head, Mapping):
        raise TypeError(
            "checkpoint aux_contract head_training_provenance must be a mapping"
        )
    for raw_head, raw_row in (per_head or {}).items():
        if not isinstance(raw_row, Mapping):
            raise TypeError(
                "checkpoint aux_contract head_training_provenance rows must be mappings"
            )
        raw_digest = raw_row.get("tensor_sha256")
        if raw_digest is None:
            continue
        head = str(raw_head)
        digest = str(raw_digest)
        previous = resolved.get(head)
        if previous is not None and previous != digest:
            raise RuntimeError(
                "checkpoint aux_contract contains conflicting tensor hashes for "
                f"head {head!r}"
            )
        if digest:
            resolved[head] = digest
    return resolved


def _is_scorehead_only_aux_calibration(trainer: Any) -> bool:
    prefixes = tuple(
        str(value) for value in getattr(trainer, "train_only_head_prefixes", ())
    )
    score_output_prefixes = (
        "consequence_conditioned_score_head.",
        "consequence_neutral_base_adapter.",
    )
    if not prefixes or not all(
        any(value.startswith(prefix) for prefix in score_output_prefixes)
        for value in prefixes
    ):
        return False
    criterion = getattr(trainer, "criterion", None)
    raw_lambda_aux = getattr(criterion, "lambda_aux", None)
    if raw_lambda_aux is None:
        raw_lambda_aux = ((getattr(trainer, "config", {}) or {}).get("loss") or {}).get(
            "lambda_aux", 0.0
        )
    return float(raw_lambda_aux) <= 0.0


def _analytic_frozen_aux_heads(
    trainer: Any, active_heads: Sequence[str]
) -> list[str]:
    """Return active heads whose deployment prediction is analytic and immutable."""

    active = {str(value) for value in active_heads}
    if "travel_cost_residual" not in active:
        return []
    training = ((getattr(trainer, "config", {}) or {}).get("offline_training") or {})
    if training.get("travel_residual_anchor_mode") != "frozen_zero_residual_astar":
        return []
    head = getattr(
        getattr(trainer, "model", None), "aux_travel_cost_residual_head", None
    )
    net = getattr(head, "net", None)
    parameters = list(head.parameters()) if isinstance(head, torch.nn.Module) else []
    if (
        not parameters
        or not isinstance(net, torch.nn.Sequential)
        or not isinstance(net[-1], torch.nn.Linear)
        or net[-1].bias is None
        or any(parameter.requires_grad for parameter in parameters)
        or int(torch.count_nonzero(net[-1].weight).item()) != 0
        or int(torch.count_nonzero(net[-1].bias).item()) != 0
    ):
        return []
    return ["travel_cost_residual"]


def _validate_four_head_repair_active_heads(
    repair_config: Mapping[str, Any],
    configured_aux_heads: Optional[Sequence[str]],
    *,
    travel_target_mode: str,
    communication_target_mode: str,
    loss_config: Optional[Mapping[str, Any]] = None,
    training_config: Optional[Mapping[str, Any]] = None,
) -> None:
    """Enforce the concrete modules/estimands used by a repair stage.

    The marker contract uses physical canonical names (Coverage/Travel/Comm/
    Switching), whereas the model exposes several historical aliases.  A
    strict repair run must not silently train ``path_length`` or ``comm`` and
    then report those numbers as residual-head repair.  This check is kept at
    trainer construction so a bad configuration fails before a dataset split
    or optimizer is created.
    """

    if not bool(repair_config.get("enabled", False)):
        return
    if configured_aux_heads is None:
        raise ValueError(
            "four_head_repair requires an explicit model.active_aux_heads list; "
            "the legacy implicit head set is not an exact repair implementation"
        )
    active = {str(value).strip() for value in configured_aux_heads if str(value).strip()}
    mode = str(repair_config.get("mode") or "").strip().lower()
    if mode == FOUR_HEAD_REPAIR_FULL_MODE:
        required_canonical = set(FOUR_HEAD_REPAIR_HEADS)
    elif mode == FOUR_HEAD_REPAIR_VISUAL_ONLY_MODE:
        required_canonical = set(VISUAL_ONLY_HEADS)
    else:
        required_canonical = {
            canonical_four_head_repair_name(value)
            for value in repair_config.get("required_heads", ())
        }
        if not required_canonical:
            raise ValueError(
                "four_head_repair head_subset requires at least one required head"
            )
    required_impl = {REPAIR_MODEL_HEADS[name] for name in required_canonical}
    missing_impl = sorted(required_impl - active)
    if missing_impl:
        raise ValueError(
            "four_head_repair is missing exact model.active_aux_heads "
            f"implementations: {missing_impl}"
        )

    strict_impl = set(REPAIR_MODEL_HEADS.values())
    legacy_impl = set().union(*REPAIR_LEGACY_MODEL_HEADS.values())
    active_repair_impl = active & (strict_impl | legacy_impl)
    if mode == FOUR_HEAD_REPAIR_VISUAL_ONLY_MODE:
        # ``coverage`` is represented by the concrete ``opportunity`` module;
        # no physical repair module may be active in a visual-only stage.
        unsupported_visual = active_repair_impl - {
            REPAIR_MODEL_HEADS["coverage"]
        }
        if unsupported_visual:
            raise ValueError(
                "four_head_repair visual_only permits only the exact "
                "opportunity implementation among consequence heads; found "
                f"{sorted(unsupported_visual)}"
            )
    elif mode == "head_subset":
        unsupported = active_repair_impl - required_impl
        if unsupported:
            raise ValueError(
                "four_head_repair head_subset has active consequence modules "
                f"outside required_heads: {sorted(unsupported)}"
            )

    # Never allow a legacy and repaired implementation of one estimand to be
    # active together.  Their losses use different horizons/targets and would
    # make a single checkpoint's reported head ambiguous.
    conflicts = (
        ("travel_cost_residual", "path_length"),
        ("comm_residual", "comm"),
        ("physical_switch", "switch"),
        ("physical_switch", "switch_advantage"),
    )
    for strict_name, legacy_name in conflicts:
        if strict_name in active and legacy_name in active:
            raise ValueError(
                "four_head_repair cannot activate legacy and strict estimands "
                f"together: {legacy_name!r} + {strict_name!r}"
            )
    if mode == FOUR_HEAD_REPAIR_FULL_MODE:
        if travel_target_mode != TRAVEL_COST_OVERHEAD_MODE:
            raise ValueError(
                "full_four_head repair requires "
                "targets.travel_cost_target=executed_cost_residual_v1"
            )
        if communication_target_mode != COMM_RISK_K_STEP_MODE:
            raise ValueError(
                "full_four_head repair requires "
                "targets.communication_risk_target=k_step_mean_residual_v1"
            )

    # An active module is not the same thing as an active objective.  In
    # particular, older configs commonly left ``path_length`` and
    # ``physical_switch`` at zero while still listing those modules.  A strict
    # repair checkpoint must have a positive, explicit loss weight for every
    # declared head, otherwise its apparent four-head result is a no-op.
    if not isinstance(loss_config, Mapping):
        raise ValueError(
            "four_head_repair requires an explicit loss mapping so every "
            "active head can be proven supervised"
        )
    try:
        lambda_aux = float(loss_config.get("lambda_aux", 1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "four_head_repair loss.lambda_aux must be finite and positive"
        ) from exc
    if not math.isfinite(lambda_aux) or lambda_aux <= 0.0:
        raise ValueError(
            "four_head_repair requires loss.lambda_aux>0 so auxiliary heads "
            "contribute to the objective"
        )
    loss_key_by_impl = {
        REPAIR_MODEL_HEADS["coverage"]: "opportunity",
        REPAIR_MODEL_HEADS["travel"]: "path_length",
        REPAIR_MODEL_HEADS["communication"]: "comm",
        REPAIR_MODEL_HEADS["switching"]: "physical_switch",
    }
    for implementation in sorted(required_impl):
        key = loss_key_by_impl[implementation]
        if key not in loss_config:
            raise ValueError(
                f"four_head_repair requires explicit loss.{key}>0 for "
                f"{implementation}"
            )
        try:
            weight = float(loss_config[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"four_head_repair loss.{key} must be a finite positive number"
            ) from exc
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(
                f"four_head_repair requires loss.{key}>0 for {implementation}; "
                f"got {loss_config[key]!r}"
            )
    if "communication" in required_canonical:
        comm_mode = str(loss_config.get("comm_mode", "") or "").strip().lower()
        if comm_mode != "logit_residual":
            raise ValueError(
                "strict Communication repair requires loss.comm_mode=logit_residual"
            )
    if training_config is not None:
        anchor_mode = str(
            training_config.get("travel_residual_anchor_mode", "") or ""
        ).strip().lower()
        if "travel" in required_canonical and anchor_mode == "frozen_zero_residual_astar":
            raise ValueError(
                "strict Travel repair cannot use the frozen_zero_residual_astar anchor"
            )


def _teacher_file_panel_sha256(
    files: Sequence[Path],
    *,
    dataset_dir: Path,
    digest_cache: Optional[Dict[Path, str]] = None,
) -> str:
    """Compatibility wrapper for the historical path/size panel digest."""

    del digest_cache
    return teacher_file_inventory_sha256(
        files, dataset_dir=dataset_dir
    )

_SCORE_SUPERVISION_KEYS = (
    "lambda_rule_score",
    "lambda_score_kl",
    "lambda_score_ce",
    "sinkhorn_assign",
    "lambda_score_rank",
    "lambda_structured_match",
    "lambda_active_private",
    "lambda_outcome_score_benefit",
)

_AUX_HEAD_WEIGHT_KEYS = {
    "event": ("event",),
    "opportunity": ("opportunity",),
    "valid": ("valid",),
    "energy": ("energy",),
    "compute": ("compute",),
    "comm": ("comm",),
    "comm_residual": ("comm",),
    "travel_cost_residual": ("path_length",),
    "before_arrival_margin": ("before_arrival_margin",),
    "after_arrival": ("after_arrival_found", "after_arrival_bucket", "after_arrival_margin"),
    "switch": ("switch_regret", "switch_risk"),
    "switch_advantage": ("switch_advantage",),
    "physical_switch": ("physical_switch",),
    "path_length": ("path_length",),
    "remaining": ("remaining",),
}

_AUX_HEAD_LABEL_KEYS = {
    "event": ("has_exploration_event",),
    "opportunity": ("delta_frontier_opportunity",),
    "valid": ("target_frontier_valid_t1",),
    "energy": ("energy_used_wh",),
    "compute": ("compute_delay_ms",),
    "comm": ("comm_risk",),
    "comm_residual": ("comm_risk",),
    "travel_cost_residual": ("future_executed_path_length",),
    "before_arrival_margin": ("better_frontier_before_arrival_margin_k",),
    "after_arrival": (
        "better_frontier_after_arrival_margin_k",
        "after_arrival_better_bucket_k",
        "after_arrival_better_found_k",
    ),
    "switch": ("switch_regret", "switch_risk"),
    "switch_advantage": ("switch_advantage",),
    "physical_switch": ("physical_switch_deltas", "physical_switch_risk"),
    "path_length": ("future_executed_path_length",),
    "remaining": ("remaining_distance",),
}


def _capture_training_rng_state(device: torch.device) -> Dict[str, Any]:
    """Capture every global RNG consumed by the single-process trainer."""

    resolved = torch.device(device)
    cuda_states: list[torch.Tensor] = []
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("cannot capture CUDA RNG state without CUDA")
        cuda_states = [state.cpu() for state in torch.cuda.get_rng_state_all()]
    return {
        "schema": TRAINING_RNG_STATE_SCHEMA,
        "device_type": resolved.type,
        "python_random_state": random.getstate(),
        "torch_cpu_rng_state": torch.get_rng_state().cpu(),
        "torch_cuda_rng_states": cuda_states,
        "cuda_device_count": len(cuda_states),
    }


def _restore_training_rng_state(
    state: Mapping[str, Any], device: torch.device
) -> Dict[str, Any]:
    """Restore a checkpoint RNG snapshot, failing on CUDA topology drift."""

    if state.get("schema") != TRAINING_RNG_STATE_SCHEMA:
        raise ValueError("checkpoint training RNG schema is missing or unsupported")
    python_state = state.get("python_random_state")
    cpu_state = state.get("torch_cpu_rng_state")
    if not isinstance(python_state, tuple):
        raise TypeError("checkpoint Python RNG state is invalid")
    if not torch.is_tensor(cpu_state) or cpu_state.dtype != torch.uint8:
        raise TypeError("checkpoint Torch CPU RNG state is invalid")
    random.setstate(python_state)
    torch.set_rng_state(cpu_state.cpu())

    resolved = torch.device(device)
    cuda_restored = False
    if resolved.type == "cuda":
        if state.get("device_type") != "cuda":
            raise ValueError("CUDA resume requires a checkpoint captured on CUDA")
        cuda_states = state.get("torch_cuda_rng_states")
        if not isinstance(cuda_states, (list, tuple)) or not all(
            torch.is_tensor(value) and value.dtype == torch.uint8
            for value in cuda_states
        ):
            raise TypeError("checkpoint CUDA RNG states are invalid")
        current_count = int(torch.cuda.device_count())
        declared_count = int(state.get("cuda_device_count", -1))
        if len(cuda_states) != declared_count or declared_count != current_count:
            raise RuntimeError(
                "CUDA RNG device-count drift: "
                f"checkpoint={declared_count}, current={current_count}"
            )
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda_states])
        cuda_restored = True
    return {
        "schema": TRAINING_RNG_STATE_SCHEMA,
        "python_restored": True,
        "torch_cpu_restored": True,
        "torch_cuda_restored": cuda_restored,
        "cuda_device_count": int(state.get("cuda_device_count", 0)),
    }


def _fixed_shuffle_generator(
    *, shuffle: bool, seed: Optional[Any]
) -> Optional[torch.Generator]:
    """Build a loader-local generator without perturbing model RNG state."""

    if seed is None:
        return None
    if not shuffle:
        raise ValueError("offline_training.shuffle_seed requires shuffle=true")
    resolved = int(seed)
    if resolved < 0:
        raise ValueError("offline_training.shuffle_seed must be non-negative")
    generator = torch.Generator()
    generator.manual_seed(resolved)
    return generator


def _rescale_partial_accumulation_gradients(
    parameters: Iterable[torch.nn.Parameter],
    *,
    configured_steps: int,
    pending_steps: int,
) -> None:
    """Convert a tail accumulated with ``1/configured`` into its true mean."""

    configured = int(configured_steps)
    pending = int(pending_steps)
    if configured <= 0 or pending <= 0 or pending > configured:
        raise ValueError("invalid gradient accumulation tail")
    if pending == configured:
        return
    correction = float(configured) / float(pending)
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.mul_(correction)


def _select_trainable_parameters(
    model: torch.nn.Module,
    train_only_head_prefixes: Sequence[str],
    train_also_module_prefixes: Sequence[str] = (),
) -> List[torch.nn.Parameter]:
    """Freeze everything except explicitly listed supported head prefixes.

    ``train_also_module_prefixes`` is a deliberately separate key for
    representation modules that are NOT heads (the semantic world-attention /
    spatial-completion overlay).  Those modules write residuals into the
    tensors the consequence heads read, so training the heads on a frozen
    geometry-only representation can never make them semantic.  They are kept
    out of ``train_only_head_prefixes`` on purpose: that key's guarantee is
    "this stage trains heads only", and quietly widening its allow-list would
    let any config train the trunk while still reading as head-only.  Naming
    them separately keeps the intent auditable in the config and the
    checkpoint.
    """

    prefixes = tuple(str(prefix) for prefix in train_only_head_prefixes if str(prefix))
    module_prefixes = tuple(
        str(prefix) for prefix in train_also_module_prefixes if str(prefix)
    )
    if not prefixes and not module_prefixes:
        return [parameter for parameter in model.parameters() if parameter.requires_grad]

    auxiliary_prefixes = tuple(
        f"{module_name}."
        for spec in AUX_HEAD_SPECS.values()
        for module_name in spec["modules"]
    )
    supported_head_prefixes = auxiliary_prefixes + (
        "score_head.",
        "consequence_conditioned_score_head.",
        "consequence_neutral_base_adapter.",
        "private_score_head.",
        "role_local_semantic_rank_head.",
    )
    matched_prefixes = set()
    trainable: List[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        matching = [prefix for prefix in prefixes if name.startswith(prefix)]
        if matching and not any(
            name.startswith(prefix) for prefix in supported_head_prefixes
        ):
            raise ValueError(
                "offline_training.train_only_head_prefixes may select supported "
                f"decision or auxiliary heads only; matched parameter {name!r}. "
                "Use offline_training.train_also_module_prefixes for "
                "representation modules such as the semantic overlay."
            )
        module_matching = [
            prefix for prefix in module_prefixes if name.startswith(prefix)
        ]
        matching = matching + module_matching
        requires_grad = bool(matching)
        if isinstance(parameter, UninitializedParameter):
            parameter.requires_grad = requires_grad
        else:
            parameter.requires_grad_(requires_grad)
        if requires_grad:
            trainable.append(parameter)
            matched_prefixes.update(matching)
    missing = sorted(set(prefixes) - matched_prefixes)
    if missing:
        raise ValueError(f"train_only_head_prefixes matched no parameters: {missing}")
    missing_modules = sorted(set(module_prefixes) - matched_prefixes)
    if missing_modules:
        # Same fail-closed rule as the head prefixes: a module carve-out that
        # matches nothing means the overlay silently never trains, which reads
        # downstream as "semantics does not help".
        raise ValueError(
            f"train_also_module_prefixes matched no parameters: {missing_modules}"
        )
    if not trainable:
        raise ValueError("train_only_head_prefixes selected no trainable parameters")
    return trainable


def _set_train_only_module_modes(
    model: torch.nn.Module,
    train_only_head_prefixes: Sequence[str],
) -> Tuple[str, ...]:
    """Keep frozen modules in eval mode while selected auxiliary modules train."""

    module_names = tuple(
        dict.fromkeys(
            str(prefix).rstrip(".")
            for prefix in train_only_head_prefixes
            if str(prefix)
        )
    )
    modules = dict(model.named_modules())
    missing = sorted(name for name in module_names if name not in modules)
    if missing:
        raise ValueError(
            "train-only frozen-eval prefixes must name complete modules: "
            f"{missing}"
        )
    model.eval()
    for name in module_names:
        modules[name].train()
    return module_names


def score_supervision_weights(config: Dict[str, Any]) -> Dict[str, float]:
    """Return every loss weight that directly trains ``predictions['scores']``."""

    loss_cfg = config.get("loss") or {}
    # Preserve the legacy public mapping for old recipes while surfacing the
    # new joint-only weights whenever a recipe explicitly declares them.
    joint_optional = {
        "lambda_structured_match",
        "lambda_active_private",
        "lambda_outcome_score_benefit",
    }
    return {
        key: float(loss_cfg.get(key, 0.0))
        for key in _SCORE_SUPERVISION_KEYS
        if key not in joint_optional or key in loss_cfg
    }


def require_score_supervision(config: Dict[str, Any], *, config_path: Optional[str] = None) -> Dict[str, float]:
    """Fail when a deployment-score training recipe leaves ScoreHead random."""

    weights = score_supervision_weights(config)
    if not any(value > 0.0 for value in weights.values()):
        source = config_path or "<defaults>"
        rendered = ", ".join(f"{key}={value:g}" for key, value in weights.items())
        raise ValueError(
            "formal decision training requires at least one positive direct score loss; "
            f"config={source} has {rendered}. loss_weights.score is a legacy LiteTrainer "
            "field and does not train TeacherTrainer's ScoreHead."
        )
    return weights


def _joint_matrix_target(config: Dict[str, Any]) -> tuple[str, str, str]:
    """Resolve the configured corrected-O3b matrix and its measured mask."""

    targets_cfg = config.get("targets") or {}
    matrix_kind = str(
        targets_cfg.get("joint_matrix_target", "mplus")
    ).strip().lower()
    matrix_fields = {
        "single_pair_o1": (
            "teacher_matrix_single_pair_o1",
            "single_pair_o1_mask",
        ),
        "mplus": ("teacher_matrix_mplus", "mplus_mask"),
        "advantage": ("teacher_matrix_advantage", "advantage_mask"),
    }
    if matrix_kind not in matrix_fields:
        raise ValueError(
            "targets.joint_matrix_target must be single_pair_o1, mplus, or advantage"
        )
    matrix_key, matrix_mask_key = matrix_fields[matrix_kind]
    return matrix_kind, matrix_key, matrix_mask_key


def _joint_include_private_columns(config: Dict[str, Any]) -> bool:
    """Return whether the selected deadline arm learns owner-private columns.

    The explicit target flag prevents an architecture-matched ``000`` arm from
    accidentally consuming KEEP/NOOP columns merely because its corrected O3b
    source sample contains them.  When omitted, the model's private-head flag
    is authoritative so existing corrected recipes retain their behaviour.
    """

    targets_cfg = config.get("targets") or {}
    if "joint_include_private_columns" in targets_cfg:
        return bool(targets_cfg["joint_include_private_columns"])
    model_cfg = config.get("model") or {}
    if "private_score_enabled" in model_cfg:
        return bool(model_cfg["private_score_enabled"])
    # Corrected O3b training historically consumed the full matrix whenever
    # this target stanza was present.  Keep that behaviour unless a deadline
    # arm explicitly freezes the column ablation above.
    return True


def _selected_joint_matrix(
    sample: Mapping[str, Any],
    config: Dict[str, Any],
) -> tuple[str, torch.Tensor, torch.Tensor]:
    """Select one corrected matrix/mask and apply the arm's column contract."""

    matrix_kind, matrix_key, matrix_mask_key = _joint_matrix_target(config)
    teacher_scores = torch.as_tensor(sample[matrix_key], dtype=torch.float32)
    valid_mask = torch.as_tensor(sample["score_valid_mask"], dtype=torch.bool)
    valid_mask = valid_mask & torch.as_tensor(
        sample[matrix_mask_key], dtype=torch.bool
    )
    pair_mask = torch.as_tensor(sample["pair_label_mask"], dtype=torch.bool)
    if not _joint_include_private_columns(config):
        active_columns = int(pair_mask.shape[1])
        teacher_scores = teacher_scores[:, :active_columns]
        valid_mask = valid_mask[:, :active_columns]
    return matrix_kind, teacher_scores, valid_mask


def require_effective_score_supervision(
    samples: Any,
    config: Dict[str, Any],
    weights: Dict[str, float],
    *,
    config_path: Optional[str] = None,
) -> Dict[str, int]:
    """Fail when enabled score losses have no trainable decision rows."""

    loss_cfg = config.get("loss") or {}
    rank_eps = float(loss_cfg.get("score_rank_eps", 0.05))
    teacher_global_center = float(loss_cfg.get("teacher_global_center", 0.0))
    teacher_global_scale = float(loss_cfg.get("teacher_global_scale", 1.0))
    if not torch.isfinite(torch.tensor(teacher_global_scale)) or teacher_global_scale <= 0.0:
        raise ValueError("loss.teacher_global_scale must be finite and positive")
    if not torch.isfinite(torch.tensor(teacher_global_center)):
        raise ValueError("loss.teacher_global_center must be finite")
    supervision_gap_scale = float(
        loss_cfg.get("score_supervision_gap_scale", 0.0)
    )
    supervision_gap_floor = float(
        loss_cfg.get("score_supervision_gap_floor", 0.0)
    )
    supervision_gap_min_weight = float(
        loss_cfg.get("score_supervision_gap_min_weight", 0.0)
    )
    gap_gate_enabled = supervision_gap_scale > 0.0
    if not math.isfinite(supervision_gap_scale) or supervision_gap_scale < 0.0:
        raise ValueError(
            "loss.score_supervision_gap_scale must be finite and non-negative"
        )
    if (
        not math.isfinite(supervision_gap_floor)
        or supervision_gap_floor < 0.0
    ):
        raise ValueError(
            "loss.score_supervision_gap_floor must be finite and non-negative"
        )
    if (
        not math.isfinite(supervision_gap_min_weight)
        or not 0.0 <= supervision_gap_min_weight <= 1.0
    ):
        raise ValueError(
            "loss.score_supervision_gap_min_weight must be finite in [0,1]"
        )
    if not gap_gate_enabled and (
        supervision_gap_floor != 0.0
        or supervision_gap_min_weight != 0.0
    ):
        raise ValueError(
            "score supervision gap floor/min_weight require a positive scale"
        )
    stats = {
        "samples": int(len(samples)),
        "multi_candidate_rows": 0,
        "rule_score_multi_candidate_rows": 0,
        "teacher_score_nontie_rows": 0,
        "assigned_multi_candidate_rows": 0,
        "rank_eligible_rows": 0,
        "rank_eligible_pairs": 0,
        "structured_assignment_samples": 0,
        "structured_partial_assignment_samples": 0,
        "active_private_rows": 0,
        "identifiable_active_rows": 0,
        "identifiable_assigned_rows": 0,
        "identifiable_structured_samples": 0,
    }
    with torch.no_grad():
        for index in range(len(samples)):
            sample = samples[index]
            pair_mask = torch.as_tensor(
                sample.get(
                    "pair_label_mask",
                    sample.get("label_mask", sample["valid_mask"]),
                ),
                dtype=torch.bool,
            )
            is_exact_joint = sample.get("teacher_label_exact_or_sampled") == "exact"
            is_owner_private_bc = (
                sample.get("decision_supervision_schema")
                == OWNER_PRIVATE_BC_SCHEMA
            )
            if is_exact_joint:
                matrix_kind, teacher_scores, valid_mask = _selected_joint_matrix(
                    sample, config
                )
                teacher_assignment = torch.as_tensor(
                    sample["canonical_best_assignment"], dtype=torch.long
                ).reshape(-1)
                is_joint = True
            elif is_owner_private_bc:
                teacher_scores = torch.as_tensor(
                    sample["teacher_scores"], dtype=torch.float32
                )
                valid_mask = torch.as_tensor(
                    sample["score_valid_mask"], dtype=torch.bool
                )
                teacher_assignment = torch.as_tensor(
                    sample["teacher_assignment"], dtype=torch.long
                ).reshape(-1)
                matrix_kind = "owner_private_bc"
                is_joint = True
            else:
                (
                    teacher_scores,
                    teacher_assignment,
                    _,
                ) = resolve_four_consequence_teacher_targets(sample, config)
                valid_mask = torch.as_tensor(
                    sample.get("label_mask", sample["valid_mask"]),
                    dtype=torch.bool,
                )
                teacher_assignment = teacher_assignment.reshape(-1)
                matrix_kind = "legacy"
                is_joint = False
            if teacher_scores.shape != valid_mask.shape:
                raise ValueError(
                    f"{matrix_kind} teacher score/mask shape mismatch in sample {index}"
                )
            if pair_mask.dim() != 2 or pair_mask.shape[0] != valid_mask.shape[0]:
                raise ValueError(f"pair label mask shape mismatch in sample {index}")
            candidate_counts = valid_mask.sum(dim=1)
            multi_candidate = candidate_counts >= 2
            stats["multi_candidate_rows"] += int(multi_candidate.sum().item())
            stats["rule_score_multi_candidate_rows"] += int(
                (pair_mask.sum(dim=1) >= 2).sum().item()
            )
            assigned_legal = torch.zeros_like(multi_candidate)
            if teacher_assignment.shape == (valid_mask.shape[0],):
                rows = torch.arange(valid_mask.shape[0])
                in_range = (teacher_assignment >= 0) & (
                    teacher_assignment < valid_mask.shape[1]
                )
                if bool(in_range.any()):
                    assigned_legal[in_range] = valid_mask[
                        rows[in_range], teacher_assignment[in_range]
                    ]
            stats["assigned_multi_candidate_rows"] += int(
                (assigned_legal & multi_candidate).sum().item()
            )
            if gap_gate_enabled:
                normalized_teacher = (
                    teacher_scores - teacher_global_center
                ) / teacher_global_scale
                supervision_row_weights = _score_supervision_gap_row_weights(
                    normalized_teacher,
                    valid_mask,
                    gap_scale=supervision_gap_scale,
                    gap_floor=supervision_gap_floor,
                    min_weight=supervision_gap_min_weight,
                )
                identifiable_rows = supervision_row_weights > 0.0
                stats["identifiable_active_rows"] += int(
                    identifiable_rows.sum().item()
                )
                stats["identifiable_assigned_rows"] += int(
                    (identifiable_rows & assigned_legal).sum().item()
                )
            else:
                supervision_row_weights = None
                identifiable_rows = multi_candidate
            for row_idx in torch.nonzero(multi_candidate, as_tuple=False).reshape(-1).tolist():
                row_scores = teacher_scores[row_idx][valid_mask[row_idx]]
                score_span = float((row_scores.max() - row_scores.min()).item())
                if score_span > 1.0e-12:
                    stats["teacher_score_nontie_rows"] += 1
                if not is_exact_joint and score_span > rank_eps:
                    stats["rank_eligible_rows"] += 1

            if is_exact_joint:
                rank_indices = torch.as_tensor(
                    sample["rank_pair_indices"], dtype=torch.long
                )
                rank_noise = torch.as_tensor(
                    sample["rank_noise_halfwidth"], dtype=torch.float32
                )
                rank_mask = torch.as_tensor(
                    sample["rank_pair_mask"], dtype=torch.bool
                )
                if rank_indices.dim() != 2 or rank_indices.shape[1:] != (3,):
                    raise ValueError("rank_pair_indices must have shape [P,3]")
                if rank_noise.shape != (rank_indices.shape[0],) or rank_mask.shape != (
                    rank_indices.shape[0],
                ):
                    raise ValueError("rank noise/mask must have shape [P]")
                if rank_indices.numel() > 0:
                    rank_rows, rank_left, rank_right = rank_indices.unbind(dim=1)
                    in_range = (
                        (rank_rows >= 0)
                        & (rank_rows < valid_mask.shape[0])
                        & (rank_left >= 0)
                        & (rank_left < valid_mask.shape[1])
                        & (rank_right >= 0)
                        & (rank_right < valid_mask.shape[1])
                    )
                    if bool(in_range.any()):
                        kept_rows = rank_rows[in_range]
                        kept_left = rank_left[in_range]
                        kept_right = rank_right[in_range]
                        cells_valid = valid_mask[kept_rows, kept_left] & valid_mask[
                            kept_rows, kept_right
                        ]
                        teacher_diff = teacher_scores[
                            kept_rows, kept_left
                        ] - teacher_scores[kept_rows, kept_right]
                        eligible = (
                            rank_mask[in_range]
                            & cells_valid
                            & torch.isfinite(teacher_diff)
                            & (teacher_diff.abs() > rank_noise[in_range])
                        )
                        stats["rank_eligible_pairs"] += int(eligible.sum().item())
                        stats["rank_eligible_rows"] += len(
                            torch.unique(kept_rows[eligible])
                        )

            if (
                is_joint
                and teacher_scores.shape[1]
                == pair_mask.shape[1] + valid_mask.shape[0]
            ):
                active_columns = int(pair_mask.shape[1])
                for row_idx in range(int(valid_mask.shape[0])):
                    private_col = active_columns + row_idx
                    active_mask = valid_mask[row_idx, :active_columns]
                    if not bool(active_mask.any()) or not bool(
                        valid_mask[row_idx, private_col]
                    ):
                        continue
                    active_teacher = teacher_scores[
                        row_idx, :active_columns
                    ].masked_fill(~active_mask, float("-inf"))
                    best_active = int(torch.argmax(active_teacher).item())
                    teacher_gap = teacher_scores[
                        row_idx, best_active
                    ] - teacher_scores[row_idx, private_col]
                    if bool(torch.isfinite(teacher_gap)) and abs(
                        float(teacher_gap.item())
                    ) > rank_eps * teacher_global_scale:
                        stats["active_private_rows"] += 1

            if weights.get("lambda_structured_match", 0.0) > 0.0:
                structured_row_weights = sample.get("structured_row_weights")
                supplied_structured_weights = (
                    None
                    if structured_row_weights is None
                    else torch.as_tensor(
                        structured_row_weights, dtype=torch.float32
                    )
                )
                try:
                    structured_probe = _structured_hamming_margin_loss(
                        torch.zeros_like(teacher_scores, dtype=torch.float32),
                        teacher_assignment,
                        valid_mask,
                        row_weights=supplied_structured_weights,
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"invalid structured assignment target in sample {index}: {exc}"
                    ) from exc
                if float(structured_probe.item()) > 0.0:
                    stats["structured_assignment_samples"] += 1
                    if bool((teacher_assignment == -1).any()):
                        stats["structured_partial_assignment_samples"] += 1
                if supervision_row_weights is not None:
                    gated_structured_weights = supervision_row_weights
                    if supplied_structured_weights is not None:
                        gated_structured_weights = (
                            supplied_structured_weights
                            * supervision_row_weights
                        )
                    gated_structured_probe = _structured_hamming_margin_loss(
                        torch.zeros_like(teacher_scores, dtype=torch.float32),
                        teacher_assignment,
                        valid_mask,
                        row_weights=gated_structured_weights,
                        weight_score_terms=True,
                    )
                    if float(gated_structured_probe.item()) > 0.0:
                        stats["identifiable_structured_samples"] += 1

    effective_sources = []
    if (
        weights["lambda_rule_score"] > 0.0
        and stats["rule_score_multi_candidate_rows"] > 0
    ):
        effective_sources.append("lambda_rule_score")
    kl_row_count = (
        stats["identifiable_active_rows"]
        if gap_gate_enabled
        else stats["teacher_score_nontie_rows"]
    )
    ce_row_count = (
        stats["identifiable_assigned_rows"]
        if gap_gate_enabled
        else stats["assigned_multi_candidate_rows"]
    )
    structured_sample_count = (
        stats["identifiable_structured_samples"]
        if gap_gate_enabled
        else stats["structured_assignment_samples"]
    )
    if weights["lambda_score_kl"] > 0.0 and kl_row_count > 0:
        effective_sources.append("lambda_score_kl")
    if weights["lambda_score_ce"] > 0.0 and ce_row_count > 0:
        effective_sources.append("lambda_score_ce")
    if weights["sinkhorn_assign"] > 0.0 and stats["assigned_multi_candidate_rows"] > 0:
        effective_sources.append("sinkhorn_assign")
    if weights["lambda_score_rank"] > 0.0 and stats["rank_eligible_rows"] > 0:
        effective_sources.append("lambda_score_rank")
    if (
        weights.get("lambda_structured_match", 0.0) > 0.0
        and structured_sample_count > 0
    ):
        effective_sources.append("lambda_structured_match")
    if (
        weights.get("lambda_active_private", 0.0) > 0.0
        and stats["active_private_rows"] > 0
    ):
        effective_sources.append("lambda_active_private")
    if weights.get("lambda_outcome_score_benefit", 0.0) > 0.0:
        pair_weight = float(
            loss_cfg.get("outcome_score_benefit_pair_weight", 1.0)
        )
        assignment_weight = float(
            loss_cfg.get("outcome_score_benefit_assignment_weight", 1.0)
        )
        reliability_weight = float(
            loss_cfg.get(
                "outcome_score_reliability_calibration_weight",
                0.0,
            )
        )
        reliability_target_mode = str(
            loss_cfg.get(
                "outcome_score_reliability_calibration_target_mode",
                "binary_non_harmful",
            )
        ).strip().lower()
        pair_effective = (
            pair_weight > 0.0 and stats["teacher_score_nontie_rows"] > 0
        )
        assignment_effective = (
            assignment_weight > 0.0
            and stats["assigned_multi_candidate_rows"] > 0
        )
        # The v22 quantized Coverage safety arm deliberately disables every
        # smooth score surrogate.  Its only trainable signal is the explicit
        # class label produced by the exact joint four-head Hungarian oracle.
        # Count that signal only when the recipe selects the exact target mode
        # and the split contains both ordered teacher rows and legal assigned
        # multi-candidate rows.  A merely positive reliability weight must not
        # let an unsupported or label-empty recipe through this preflight.
        joint_discrete_reliability_effective = (
            reliability_weight > 0.0
            and reliability_target_mode == "joint_discrete_common_mode"
            and stats["teacher_score_nontie_rows"] > 0
            and stats["assigned_multi_candidate_rows"] > 0
        )
        if pair_effective or assignment_effective:
            effective_sources.append("lambda_outcome_score_benefit")
        if joint_discrete_reliability_effective:
            effective_sources.append(
                "outcome_score_joint_discrete_reliability"
            )
    gated_primary_losses = {
        "lambda_score_kl",
        "lambda_score_ce",
        "lambda_structured_match",
    }
    if gap_gate_enabled:
        enabled_gated_primary = {
            name
            for name in gated_primary_losses
            if weights.get(name, 0.0) > 0.0
        }
        effective_gated_primary = enabled_gated_primary.intersection(
            effective_sources
        )
        if enabled_gated_primary and not effective_gated_primary:
            source = config_path or "<defaults>"
            raise ValueError(
                "unified score supervision gap gate leaves no effective KL/CE/"
                "structured supervision in the training split; "
                f"config={source}, enabled={sorted(enabled_gated_primary)}, "
                f"stats={stats}"
            )
    if not effective_sources:
        source = config_path or "<defaults>"
        raise ValueError(
            "formal decision training has positive score-loss weights but no effective "
            f"decision supervision in the training split; config={source}, stats={stats}. "
            "KL/rank need non-tied decision supervision; CE/Sinkhorn need assigned "
            "multi-candidate rows; structured/AP need legal canonical/private targets; "
            "joint-discrete reliability needs ordered and assigned multi-candidate rows."
        )
    stats["effective_source_count"] = len(effective_sources)
    logger.info("Effective score supervision sources=%s stats=%s", effective_sources, stats)
    return stats


def _backward_with_aux_pcgrad(
    base_loss: torch.Tensor,
    auxiliary_loss: torch.Tensor,
    parameters: Sequence[torch.nn.Parameter],
) -> Dict[str, float]:
    """Backpropagate two objectives while protecting the base objective.

    If their global gradient dot product is negative, only the auxiliary
    gradient is projected onto the normal plane of the base gradient. This
    keeps useful non-conflicting opportunity gradients and prevents them from
    increasing the score objective to first order.
    """
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    if not trainable:
        return {
            "opportunity_score_grad_cosine": 0.0,
            "opportunity_gradient_projected": 0.0,
            "score_shared_gradient_norm": 0.0,
            "opportunity_shared_gradient_norm": 0.0,
        }
    if base_loss.requires_grad:
        base_grads = torch.autograd.grad(
            base_loss,
            trainable,
            retain_graph=bool(auxiliary_loss.requires_grad),
            allow_unused=True,
        )
    else:
        base_grads = tuple(None for _ in trainable)
    if auxiliary_loss.requires_grad:
        auxiliary_grads = torch.autograd.grad(
            auxiliary_loss,
            trainable,
            allow_unused=True,
        )
    else:
        auxiliary_grads = tuple(None for _ in trainable)

    shared = [
        (base_grad, auxiliary_grad)
        for base_grad, auxiliary_grad in zip(base_grads, auxiliary_grads)
        if base_grad is not None and auxiliary_grad is not None
    ]
    if shared:
        dot = sum((base_grad * auxiliary_grad).sum() for base_grad, auxiliary_grad in shared)
        base_norm_sq = sum(base_grad.square().sum() for base_grad, _ in shared)
        aux_norm_sq = sum(auxiliary_grad.square().sum() for _, auxiliary_grad in shared)
        denominator = torch.sqrt(base_norm_sq * aux_norm_sq).clamp_min(1.0e-12)
        cosine = float((dot / denominator).detach().item())
        base_norm = float(torch.sqrt(base_norm_sq).detach().item())
        auxiliary_norm = float(torch.sqrt(aux_norm_sq).detach().item())
        should_project = bool(dot.detach().item() < 0.0 and base_norm_sq.detach().item() > 1.0e-12)
        coefficient = dot / base_norm_sq.clamp_min(1.0e-12) if should_project else None
    else:
        cosine = 0.0
        base_norm = 0.0
        auxiliary_norm = 0.0
        should_project = False
        coefficient = None

    for parameter, base_grad, auxiliary_grad in zip(trainable, base_grads, auxiliary_grads):
        if auxiliary_grad is not None and coefficient is not None and base_grad is not None:
            auxiliary_grad = auxiliary_grad - coefficient * base_grad
        if base_grad is None:
            combined = auxiliary_grad
        elif auxiliary_grad is None:
            combined = base_grad
        else:
            combined = base_grad + auxiliary_grad
        parameter.grad = None if combined is None else combined.detach()

    return {
        "opportunity_score_grad_cosine": cosine,
        "opportunity_gradient_projected": float(should_project),
        "score_shared_gradient_norm": base_norm,
        "opportunity_shared_gradient_norm": auxiliary_norm,
    }


def _backward_with_decision_pcgrad(
    decision_loss: torch.Tensor,
    auxiliary_loss: torch.Tensor,
    parameters: Sequence[torch.nn.Parameter],
    *,
    max_aux_to_decision_norm: Optional[float] = None,
) -> Dict[str, float]:
    """Protect the public decision objective from all auxiliary conflicts.

    World attention is shared by Assignment, Opportunity and the physical
    outcome heads.  Projecting only Opportunity left Travel/Comm/spatial
    gradients free to increase assignment CE.  This variant anchors the exact
    public decision objective and projects the aggregate auxiliary gradient
    when their first-order directions conflict.  An optional shared-gradient
    norm cap also prevents a very large orthogonal spatial objective from
    overwhelming that local protection; auxiliary-only parameters are never
    clipped by this decision-relative bound.
    """

    if max_aux_to_decision_norm is not None:
        max_aux_to_decision_norm = float(max_aux_to_decision_norm)
        if (
            not math.isfinite(max_aux_to_decision_norm)
            or max_aux_to_decision_norm <= 0.0
        ):
            raise ValueError(
                "max_aux_to_decision_norm must be finite and positive"
            )

    trainable = [
        parameter for parameter in parameters if parameter.requires_grad
    ]
    if not trainable:
        return {
            "decision_aux_grad_cosine": 0.0,
            "aux_gradient_projected": 0.0,
            "decision_shared_gradient_norm": 0.0,
            "aux_shared_gradient_norm": 0.0,
            "aux_projected_shared_gradient_norm": 0.0,
            "aux_shared_gradient_scale": 1.0,
            "aux_gradient_norm_clipped": 0.0,
        }
    if decision_loss.requires_grad:
        decision_grads = torch.autograd.grad(
            decision_loss,
            trainable,
            retain_graph=bool(auxiliary_loss.requires_grad),
            allow_unused=True,
        )
    else:
        decision_grads = tuple(None for _ in trainable)
    if auxiliary_loss.requires_grad:
        auxiliary_grads = torch.autograd.grad(
            auxiliary_loss,
            trainable,
            allow_unused=True,
        )
    else:
        auxiliary_grads = tuple(None for _ in trainable)
    shared = [
        (decision_grad, auxiliary_grad)
        for decision_grad, auxiliary_grad in zip(
            decision_grads, auxiliary_grads
        )
        if decision_grad is not None and auxiliary_grad is not None
    ]
    if shared:
        dot = sum(
            (decision_grad * auxiliary_grad).sum()
            for decision_grad, auxiliary_grad in shared
        )
        decision_norm_sq = sum(
            decision_grad.square().sum()
            for decision_grad, _ in shared
        )
        auxiliary_norm_sq = sum(
            auxiliary_grad.square().sum()
            for _, auxiliary_grad in shared
        )
        denominator = torch.sqrt(
            decision_norm_sq * auxiliary_norm_sq
        ).clamp_min(1.0e-12)
        cosine = float((dot / denominator).detach().item())
        decision_norm = float(
            torch.sqrt(decision_norm_sq).detach().item()
        )
        auxiliary_norm = float(
            torch.sqrt(auxiliary_norm_sq).detach().item()
        )
        should_project = bool(
            dot.detach().item() < 0.0
            and decision_norm_sq.detach().item() > 1.0e-12
        )
        coefficient = (
            dot / decision_norm_sq.clamp_min(1.0e-12)
            if should_project
            else None
        )
        projected_auxiliary_norm_sq = sum(
            (
                auxiliary_grad
                if coefficient is None
                else auxiliary_grad - coefficient * decision_grad
            )
            .square()
            .sum()
            for decision_grad, auxiliary_grad in shared
        )
        projected_auxiliary_norm = float(
            torch.sqrt(projected_auxiliary_norm_sq).detach().item()
        )
        if (
            max_aux_to_decision_norm is not None
            and decision_norm > 1.0e-12
            and projected_auxiliary_norm
            > max_aux_to_decision_norm * decision_norm
        ):
            auxiliary_scale = (
                max_aux_to_decision_norm
                * decision_norm
                / max(projected_auxiliary_norm, 1.0e-12)
            )
            norm_clipped = True
        else:
            auxiliary_scale = 1.0
            norm_clipped = False
    else:
        cosine = 0.0
        decision_norm = 0.0
        auxiliary_norm = 0.0
        should_project = False
        coefficient = None
        projected_auxiliary_norm = 0.0
        auxiliary_scale = 1.0
        norm_clipped = False
    for parameter, decision_grad, auxiliary_grad in zip(
        trainable, decision_grads, auxiliary_grads
    ):
        if (
            auxiliary_grad is not None
            and coefficient is not None
            and decision_grad is not None
        ):
            auxiliary_grad = auxiliary_grad - coefficient * decision_grad
        if auxiliary_grad is not None and decision_grad is not None:
            auxiliary_grad = auxiliary_grad * auxiliary_scale
        if decision_grad is None:
            combined = auxiliary_grad
        elif auxiliary_grad is None:
            combined = decision_grad
        else:
            combined = decision_grad + auxiliary_grad
        parameter.grad = None if combined is None else combined.detach()
    return {
        "decision_aux_grad_cosine": cosine,
        "aux_gradient_projected": float(should_project),
        "decision_shared_gradient_norm": decision_norm,
        "aux_shared_gradient_norm": auxiliary_norm,
        "aux_projected_shared_gradient_norm": projected_auxiliary_norm,
        "aux_shared_gradient_scale": float(auxiliary_scale),
        "aux_gradient_norm_clipped": float(norm_clipped),
    }


def _require_finite_tensors(
    named_tensors: Iterable[tuple[str, Optional[torch.Tensor]]],
    *,
    stage: str,
) -> None:
    """Fail before a non-finite loss or gradient can corrupt a checkpoint."""

    invalid = [
        str(name)
        for name, value in named_tensors
        if value is not None
        and torch.is_tensor(value)
        and value.is_floating_point()
        and not bool(torch.isfinite(value).all())
    ]
    if invalid:
        raise FloatingPointError(
            f"non-finite {stage} tensor(s): {', '.join(invalid[:20])}"
        )


def resolve_teacher_training_config(
    config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Materialize the exact default-expanded scorer/trainer configuration."""

    defaults: Dict[str, Any] = {
        "model": {
            "history_state_dim": 194,
            "history_max_seq_len": 20,
            "d_head_hidden": 64,
        },
        "offline_training": {
            "lr": 1e-4,
            "optimizer_weight_decay": 0.0,
            "epochs": 10,
            "batch_size": 1,
            "shuffle": True,
            "train_only_frozen_modules_eval": False,
            "num_workers": 0,
            "val_ratio": 0.2,
            "split_by": "episode",
            "seed": 0,
            "semantic_early_stopping": {
                "enabled": False,
                "metric": "spatial_semantic_multinomial_nll",
                "mode": "min",
                "patience": 5,
                "min_delta": 0.0,
                "min_epochs": 1,
            },
        },
        "targets": {
            "opportunity_target": "auto",
            "energy_target": "auto",
            "selection_metric": "total",
            "selection_mode": "min",
            "assignment_selection_metric": "assignment_pair_acc",
            "assignment_selection_mode": "max",
            "prediction_selection_metric": "opportunity_rmse_over_std",
            "prediction_selection_mode": "min",
            "semantic_selection_metric": "spatial_semantic_multinomial_nll",
            "semantic_selection_mode": "min",
        },
        "loss": {
            "lambda_rule_score": 0.1,
            "lambda_aux": 1.0,
            "tau_student": 1.0,
            "tau_rule": 3.0,
            "event": 1.0,
            "opportunity": 1.0,
            "valid": 0.5,
            "energy": 1.0,
            "compute": 0.5,
            "comm": 1.0,
        },
        "target_scales": {
            "future_coverage_gain": 0.05,
            "future_executed_path_length": 5.0,
            "future_progress_rate": 1.0,
            "remaining_distance": 5.0,
            "comm_quality": 1.0,
            "battery_drain": 10.0,
            "nominal_motion_energy_wh": 5.0,
            "compute_cost": 100.0,
        },
    }

    loaded = {} if config is None else dict(config)
    for key, value in loaded.items():
        if (
            key in defaults
            and isinstance(defaults[key], dict)
            and isinstance(value, dict)
        ):
            defaults[key].update(value)
        else:
            defaults[key] = value
    from graph_scorer.model.ablations import apply_scorer_ablation_config

    return apply_scorer_ablation_config(defaults)


def _load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    import yaml

    loaded: Mapping[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Config file does not exist: {config_path}"
            )
        with path.open("r", encoding="utf-8") as stream:
            parsed = yaml.safe_load(stream) or {}
        if not isinstance(parsed, Mapping):
            raise TypeError("teacher training config must be a mapping")
        loaded = parsed
    return resolve_teacher_training_config(loaded)


PRIVATE_SCORE_MODES = frozenset({"absolute", "relative_best_active"})


def apply_private_score_config_overrides(
    config: Dict[str, Any],
    *,
    private_score_mode: Optional[str] = None,
    private_score_advantage_scale: Optional[float] = None,
) -> tuple[str, float]:
    """Validate optional private-score overrides without changing legacy defaults."""

    model = config.setdefault("model", {})
    if not isinstance(model, dict):
        raise TypeError("model config must be a mapping")
    configured_mode = model.get("private_score_mode", "absolute")
    effective_mode = str(
        configured_mode if private_score_mode is None else private_score_mode
    ).strip().lower()
    if effective_mode not in PRIVATE_SCORE_MODES:
        raise ValueError(
            "model.private_score_mode must be absolute or relative_best_active"
        )
    if private_score_mode is not None or "private_score_mode" in model:
        model["private_score_mode"] = effective_mode

    configured_scale = model.get("private_score_advantage_scale", 1.0)
    effective_scale = float(
        configured_scale
        if private_score_advantage_scale is None
        else private_score_advantage_scale
    )
    if not math.isfinite(effective_scale) or effective_scale <= 0.0:
        raise ValueError(
            "model.private_score_advantage_scale must be finite and positive"
        )
    if (
        private_score_advantage_scale is not None
        or "private_score_advantage_scale" in model
    ):
        model["private_score_advantage_scale"] = effective_scale
    if effective_mode == "relative_best_active" and model.get(
        "private_score_enabled"
    ) is not True:
        raise ValueError(
            "relative_best_active requires model.private_score_enabled=true"
        )
    return effective_mode, effective_scale


def private_score_training_frontier_mask(
    private_score_mode: str,
    targets: Mapping[str, Any],
) -> Optional[torch.Tensor]:
    """Return the legal per-robot active mask needed by relative scoring."""

    if str(private_score_mode) == "absolute":
        return None
    if str(private_score_mode) != "relative_best_active":
        raise ValueError(f"unsupported private score mode {private_score_mode!r}")
    score_mask = targets.get("score_valid_mask")
    pair_mask = targets.get("pair_label_mask")
    if score_mask is None or pair_mask is None:
        raise ValueError(
            "relative_best_active training requires score_valid_mask and "
            "pair_label_mask"
        )
    decision_mask = torch.as_tensor(score_mask, dtype=torch.bool)
    active_mask = torch.as_tensor(pair_mask, dtype=torch.bool)
    if decision_mask.dim() != 2 or active_mask.dim() != 2:
        raise ValueError(
            "relative_best_active masks must have shapes [N,M+N] and [N,M]"
        )
    num_robots, active_columns = map(int, active_mask.shape)
    if tuple(decision_mask.shape) != (
        num_robots,
        active_columns + num_robots,
    ):
        raise ValueError(
            "relative_best_active score_valid_mask must have shape [N,M+N] "
            "matching pair_label_mask [N,M]"
        )
    return decision_mask[:, :active_columns] & active_mask


def _required_semantic_overlay_hash(config: Mapping[str, Any]) -> Optional[str]:
    """Resolve the optional formal world-model overlay requirement."""

    contract = config.get("world_model_ablation_contract")
    if contract is None:
        return None
    if not isinstance(contract, Mapping):
        raise ValueError("world_model_ablation_contract must be a mapping")
    required = contract.get("semantic_overlay_required", False)
    if not isinstance(required, bool):
        raise ValueError(
            "world_model_ablation_contract.semantic_overlay_required must be boolean"
        )
    if not required:
        return None
    expected = str(contract.get("semantic_overlay_report_sha256", "")).strip()
    if len(expected) != 64 or any(
        character not in "0123456789abcdef" for character in expected.lower()
    ):
        raise ValueError(
            "required semantic overlay report SHA-256 is missing or invalid"
        )
    spatial_contract = config.get("spatial_completion")
    if not isinstance(spatial_contract, Mapping) or spatial_contract.get(
        "target_schema"
    ) != SPATIAL_TARGET_SCHEMA_V2:
        raise ValueError(
            "required semantic overlay runs must declare "
            "spatial_completion.target_schema=spatial_completion.targets.v2"
        )
    training = config.get("offline_training") or {}
    if bool(training.get("ignore_spatial_targets", False)):
        raise ValueError(
            "required semantic overlay runs cannot ignore spatial targets"
        )
    return expected.lower()


def _audit_required_semantic_overlay(
    config: Mapping[str, Any],
    dataset: TeacherDataset,
) -> Optional[Dict[str, Any]]:
    """Fail closed unless the configured overlay is exact and effective."""

    expected_hash = _required_semantic_overlay_hash(config)
    if expected_hash is None:
        return None
    info = dataset.semantic_target_overlay_info
    if info.get("enabled") is not True:
        raise ValueError(
            "world-model config requires --semantic-target-overlay-dir"
        )
    actual_hash = str(info.get("report_sha256") or "").lower()
    if actual_hash != expected_hash:
        raise ValueError(
            "semantic target overlay report SHA-256 differs from the "
            f"configured contract: {actual_hash or '<missing>'} != {expected_hash}"
        )
    report = info.get("report")
    if not isinstance(report, Mapping):
        raise ValueError("required semantic target overlay report is missing")
    if (
        report.get("schema") not in SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMAS
        or report.get("status") != "complete"
        or int(report.get("sample_count") or 0) != len(dataset)
        or report.get("future_world_belief_used_as_student_input") is not False
        or report.get("future_world_belief_raster_stored_in_overlays") is not False
        or report.get("source_samples_modified") is not False
    ):
        raise ValueError(
            "required semantic target overlay report is not complete/label-only "
            "or does not match the dataset"
        )
    if report.get("schema") == SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA_V2 and (
        report.get("semantic_target_distribution") != "soft_probability"
        or report.get("semantic_target_mass_semantics")
        != "expected_class_count_per_future_observed_cell"
        or report.get("semantic_selected_probability_renormalized") is not True
        or report.get("semantic_multinomial_combinatorial_constant_valid")
        is not False
    ):
        raise ValueError("soft semantic target overlay report provenance is invalid")
    audit = dataset.audit_required_semantic_targets()
    count_fields = (
        "samples_with_semantic_labels",
        "hidden_semantic_supervised_bin_count",
        "hidden_semantic_labeled_cell_count",
    )
    for field in count_fields:
        reported = int(report.get(field) or 0)
        observed = int(audit[field])
        if reported <= 0 or observed <= 0 or reported != observed:
            raise ValueError(
                f"semantic target overlay {field} is empty or differs from "
                f"the applied overlays: report={reported}, observed={observed}"
            )
    return {
        **audit,
        "report_sha256": actual_hash,
        "report_schema": str(report["schema"]),
        "status": "verified",
    }


def _required_memory_overlay_hash(config: Mapping[str, Any]) -> Optional[str]:
    """Resolve the exact frontier-target report required by memory_off."""

    ablation = resolve_scorer_ablation(config)
    contract = config.get("memory_ablation_target_contract")
    if not ablation.disable_memory:
        if contract is not None:
            raise ValueError(
                "memory_ablation_target_contract is only valid for memory_off"
            )
        return None
    model = config.get("model") or {}
    training = config.get("offline_training") or {}
    needs_frontier_targets = bool(
        isinstance(model, Mapping)
        and bool(model.get("spatial_completion_enabled", False))
        and float(model.get("spatial_completion_g_map", 0.0)) > 0.0
        and not bool(training.get("ignore_spatial_targets", False))
    )
    if not needs_frontier_targets:
        if contract is not None:
            raise ValueError(
                "memory target contract is invalid when spatial targets are disabled"
            )
        return None
    if not isinstance(contract, Mapping):
        raise ValueError(
            "memory_off training requires memory_ablation_target_contract"
        )
    if contract.get("schema") != MEMORY_TARGET_CONTRACT_SCHEMA:
        raise ValueError("unsupported memory ablation target contract schema")
    if contract.get("required") is not True:
        raise ValueError("memory ablation frontier target overlay must be required")
    expected = str(contract.get("overlay_report_sha256", "")).lower()
    if len(expected) != 64 or any(
        character not in "0123456789abcdef" for character in expected
    ):
        raise ValueError("memory target overlay report SHA-256 is invalid")
    return expected


def _audit_required_memory_overlay(
    config: Mapping[str, Any], dataset: TeacherDataset
) -> Optional[Dict[str, Any]]:
    expected = _required_memory_overlay_hash(config)
    if expected is None:
        return None
    info = dataset.memory_target_overlay_info
    if info.get("enabled") is not True:
        raise ValueError("memory_off requires --memory-target-overlay-dir")
    actual = str(info.get("report_sha256") or "").lower()
    if actual != expected:
        raise ValueError(
            "memory target overlay report SHA-256 differs from configured "
            f"contract: {actual or '<missing>'} != {expected}"
        )
    report = info.get("report")
    if not isinstance(report, Mapping):
        raise ValueError("required memory target overlay report is missing")
    if (
        report.get("schema") != MEMORY_TARGET_OVERLAY_REPORT_SCHEMA
        or report.get("status") != "complete"
        or int(report.get("sample_count") or 0) != len(dataset)
        or report.get("endpoint_target_reused") is not False
        or report.get("future_semantics_used_for_labels_only") is not True
        or report.get("future_world_belief_raster_stored_in_overlays") is not False
        or report.get("source_samples_modified") is not False
        or report.get("source_samples_copied") is not False
        or report.get("discovery_opened_count_used_by_spatial_loss") is not False
    ):
        raise ValueError(
            "memory target overlay report is not complete, label-only, or "
            "does not match the dataset"
        )
    return {
        "report_sha256": actual,
        "report_schema": str(report["schema"]),
        "sample_count": int(report["sample_count"]),
        "status": "verified",
    }


def _episode_key(path: Path) -> str:
    match = _SAMPLE_RE.match(path.name)
    return match.group(1) if match else path.stem


def _extract_building_hash(scene_id: str) -> str:
    m = re.search(r"(\d{5})[_-]([A-Za-z0-9]{11})", str(scene_id))
    return m.group(2) if m else str(scene_id)


def _scene_key(path: Path) -> str:
    try:
        sample = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(
            f"split_by='scene' failed to load sample {path}; refusing silent fallback to episode grouping"
        ) from exc
    meta = sample.get("meta") if isinstance(sample, dict) else None
    scene = (meta or {}).get("scene")
    if not scene or not str(scene).strip():
        raise ValueError(
            f"split_by='scene' requires non-empty meta.scene in {path}; refusing silent fallback to episode grouping"
        )
    # Group by the scene directory name, not the full path: the same physical
    # scene must land on one side of the split even when datasets collected on
    # different machines carry different absolute prefixes.
    scene_dir = Path(str(scene)).parent.name
    key = scene_dir or str(scene).strip()
    if not key or key in (".", "/"):
        raise ValueError(f"split_by='scene' produced invalid scene key {key!r} from {scene!r} in {path}")
    return key


def _load_scene_id_file(file_path: Path) -> set[str]:
    out: set[str] = set()
    for raw in Path(file_path).read_text().splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        p = Path(s)
        cand = p.parent.name if p.suffix in (".yaml", ".yml", ".json", ".glb", ".npz") and p.parent.name else p.stem
        out.add(cand or s)
    return out


def split_teacher_files(
    files: Sequence[Path],
    val_ratio: float,
    split_by: str = "episode",
    seed: int = 0,
    fixed_val_scenes: Optional[Sequence[str]] = None,
) -> tuple[list[Path], list[Path]]:
    files = sorted(Path(path) for path in files)
    if not files:
        return [], []
    if val_ratio <= 0.0 or len(files) < 2:
        return files, []

    key_fn = _scene_key if split_by == "scene" else _episode_key
    groups: Dict[str, list[Path]] = {}
    for path in files:
        groups.setdefault(key_fn(path), []).append(path)

    keys = sorted(groups)
    # Optional fixed pipeline validation scene list (e.g., locked across Stage B1 & Stage B3)
    if fixed_val_scenes is None and split_by == "scene":
        env_fixed = os.environ.get("V13_FIXED_VAL_SCENES_FILE", "").strip()
        if env_fixed:
            fixed_val_scenes = sorted(_load_scene_id_file(Path(env_fixed)))

    if fixed_val_scenes is not None and split_by == "scene":
        fixed_set = set(fixed_val_scenes)
        fixed_hashes = {_extract_building_hash(s) for s in fixed_set}
        val_keys = {k for k in keys if (k in fixed_set or _extract_building_hash(k) in fixed_hashes)}
        if not val_keys:
            raise ValueError(
                f"V13_FIXED_VAL_SCENES_FILE matched 0 scenes out of {len(keys)} dataset scenes"
            )
        min_req_str = os.environ.get("V13_REQUIRE_FIXED_VAL_MIN_SCENES", "").strip()
        if min_req_str:
            min_req = int(min_req_str)
            if len(val_keys) < min_req:
                missing_fixed = sorted(fixed_hashes - {_extract_building_hash(k) for k in val_keys})
                raise ValueError(
                    f"V13_FIXED_VAL_SCENES_FILE matched only {len(val_keys)} scenes < required {min_req} "
                    f"(missing_hashes={missing_fixed[:8]})"
                )
    else:
        rng = random.Random(int(seed))
        rng.shuffle(keys)
        val_group_count = max(1, int(round(len(keys) * float(val_ratio))))
        if val_group_count >= len(keys) and len(keys) > 1:
            val_group_count = len(keys) - 1
        val_keys = set(keys[:val_group_count])

    train_keys = sorted(k for k in keys if k not in val_keys)
    val_keys_sorted = sorted(val_keys)

    if split_by == "scene":
        # Assert strict disjointness of train vs val scenes (exact + HM3D building hash)
        tr_hashes = {_extract_building_hash(k) for k in train_keys}
        va_hashes = {_extract_building_hash(k) for k in val_keys_sorted}
        overlap_tv = tr_hashes & va_hashes
        if overlap_tv:
            raise ValueError(f"Scene split train/val building-hash overlap detected: {sorted(overlap_tv)}")

        # Optional fail-closed overlap guard against forbidden held-out panels (Dev16 / HM3D-val / MP3D / HSSD)
        forbid_env = os.environ.get("V13_FORBID_VAL_OVERLAP_FILES", "").strip()
        if forbid_env:
            all_keys = set(keys)
            all_hashes = tr_hashes | va_hashes
            for fentry in forbid_env.split(":"):
                fentry = fentry.strip()
                if not fentry:
                    continue
                fp = Path(fentry)
                if not fp.exists():
                    raise FileNotFoundError(f"V13_FORBID_VAL_OVERLAP_FILES entry missing: {fp}")
                f_scenes = _load_scene_id_file(fp)
                f_hashes = {_extract_building_hash(s) for s in f_scenes}
                hit_exact = sorted(all_keys & f_scenes)
                hit_hash = sorted(all_hashes & f_hashes)
                if hit_exact or hit_hash:
                    raise ValueError(
                        f"Held-out overlap violation against {fp}: exact={hit_exact[:5]}, hash={hit_hash[:5]}"
                    )
        import logging as _logging
        _logging.getLogger(__name__).info(
            "Scene-grouped split: train_scenes=%d val_scenes=%d fixed=%s val_scene_list=%s",
            len(train_keys),
            len(val_keys_sorted),
            bool(fixed_val_scenes is not None),
            val_keys_sorted,
        )

    train_files = [path for key in train_keys for path in groups[key]]
    val_files = [path for key in val_keys_sorted for path in groups[key]]
    if not train_files:
        raise ValueError(
            f"Scene/episode split produced 0 training files (val_files={len(val_files)}, "
            f"total_files={len(files)}, fixed_val={fixed_val_scenes is not None})"
        )
    if not val_files and (fixed_val_scenes is not None or float(val_ratio) > 0.0):
        raise ValueError(
            f"Scene/episode split produced 0 validation files (train_files={len(train_files)}, "
            f"total_files={len(files)}, fixed_val={fixed_val_scenes is not None})"
        )
    return sorted(train_files), sorted(val_files)


def _average_dicts(items: List[Dict[str, float]]) -> Dict[str, float]:
    if not items:
        return {"total": 0.0}
    keys = sorted({key for item in items for key in item.keys()})
    return {key: sum(item.get(key, 0.0) for item in items) / len(items) for key in keys}


def _pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    if x.numel() < 2:
        return 0.0
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(torch.sqrt((xm ** 2).sum() * (ym ** 2).sum()).item())
    if denom < 1e-12:
        return 0.0
    return float((xm * ym).sum().item() / denom)


def _spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    if x.numel() < 2:
        return 0.0
    # Constant inputs have no meaningful ranking; argsort would fabricate an
    # arbitrary rank order and report spurious correlation.
    if bool((x == x.flatten()[0]).all()) or bool((y == y.flatten()[0]).all()):
        return 0.0
    xr = x.argsort().argsort().to(dtype=torch.float32)
    yr = y.argsort().argsort().to(dtype=torch.float32)
    return _pearson_corr(xr, yr)


def _resolve_opportunity_target_name(sample: Dict[str, Any], targets_cfg: Optional[Dict[str, Any]] = None) -> str:
    requested = str(((targets_cfg or {}).get("opportunity_target", "auto") or "auto")).strip()
    if requested and requested.lower() not in {"auto", "legacy"}:
        if requested not in sample:
            raise KeyError(f"Configured opportunity_target '{requested}' is missing from sample")
        return requested
    for key in (
        "future_frontier_cluster_count_delta_ratio",
        "future_frontier_cluster_count_delta",
        "future_coverage_gain",
    ):
        if key in sample:
            return key
    raise KeyError("Missing opportunity target in sample: expected frontier delta ratio, frontier delta, or coverage gain")


def _resolve_opportunity_target(sample: Dict[str, Any], targets_cfg: Optional[Dict[str, Any]] = None) -> Any:
    return sample[_resolve_opportunity_target_name(sample, targets_cfg)]


def audit_masked_opportunity_supervision(
    dataset: Any,
    *,
    target_name: str,
    tie_eps: float = 1.0e-6,
) -> Dict[str, Any]:
    """Fail-closed preflight statistics for a masked per-pair target."""

    if not str(target_name).strip():
        raise ValueError("target_name must be non-empty")
    if not math.isfinite(float(tie_eps)) or float(tie_eps) < 0.0:
        raise ValueError("tie_eps must be finite and non-negative")
    measured_cells = 0
    comparable_rows = 0
    sortable_pairs = 0
    sample_count = int(len(dataset))
    for index in range(sample_count):
        sample = dataset[index]
        if target_name not in sample:
            raise KeyError(
                f"Configured opportunity_target '{target_name}' is missing from "
                f"training sample index {index}"
            )
        target = torch.as_tensor(sample[target_name], dtype=torch.float64)
        label_mask_value = sample.get("pair_label_mask")
        if label_mask_value is None:
            label_mask_value = sample.get("label_mask", sample.get("valid_mask"))
        if label_mask_value is None:
            raise KeyError("opportunity supervision audit requires a pair/label mask")
        label_mask = torch.as_tensor(label_mask_value, dtype=torch.bool)
        measured_value = sample.get(f"{target_name}_mask")
        measured = (
            torch.ones_like(label_mask)
            if measured_value is None
            else torch.as_tensor(measured_value, dtype=torch.bool)
        )
        if target.dim() != 2 or tuple(target.shape) != tuple(label_mask.shape):
            raise ValueError("opportunity target and label mask must be aligned [N,M]")
        if tuple(measured.shape) != tuple(target.shape):
            raise ValueError("opportunity target mask must align with target")
        valid = label_mask & measured & torch.isfinite(target)
        measured_cells += int(valid.sum().item())
        for robot_index in range(int(target.shape[0])):
            values = target[robot_index][valid[robot_index]]
            if int(values.numel()) < 2:
                continue
            comparable_rows += 1
            differences = (values[:, None] - values[None, :]).abs()
            upper = torch.triu(
                torch.ones_like(differences, dtype=torch.bool), diagonal=1
            )
            sortable_pairs += int(
                (upper & (differences > float(tie_eps))).sum().item()
            )
    return {
        "target_name": str(target_name),
        "sample_count": sample_count,
        "measured_cells": int(measured_cells),
        "comparable_rows": int(comparable_rows),
        "sortable_pairs": int(sortable_pairs),
        "tie_eps": float(tie_eps),
    }


def resolve_event_label(
    sample: Dict[str, Any],
    targets_cfg: Optional[Dict[str, Any]] = None,
    threshold: float = 1.0e-6,
) -> torch.Tensor:
    """has_exploration_event label with a configurable gain source.

    targets.event_source selects which per-cell gain defines an exploration
    event (default: whole-map future_coverage_gain, the historical behavior).
    With target_local_unknown_to_known_gain an event means "this frontier's own
    pocket opened"; a companion <source>_mask ANDs in so unmeasured cells never
    fabricate positive events (they become negatives — acceptable only on
    replan-style datasets where measured coverage is ~100%).
    """
    source = str(((targets_cfg or {}).get("event_source", "future_coverage_gain")) or "future_coverage_gain").strip()
    if source != "future_coverage_gain" and sample.get(source) is None:
        raise KeyError(f"Configured event_source '{source}' is missing from sample")
    gain = sample[source] if source in sample else sample["future_coverage_gain"]
    if not isinstance(gain, torch.Tensor):
        gain = torch.as_tensor(gain)
    event = gain.to(dtype=torch.float32) > threshold
    if source != "future_coverage_gain":
        measured = sample.get(f"{source}_mask")
        if measured is not None:
            if not isinstance(measured, torch.Tensor):
                measured = torch.as_tensor(measured)
            event = event & measured.to(dtype=torch.bool)
    return event.to(dtype=torch.float32)


def _resolve_energy_target_name(sample: Dict[str, Any], targets_cfg: Optional[Dict[str, Any]] = None) -> str:
    requested = str(((targets_cfg or {}).get("energy_target", "auto") or "auto")).strip()
    resource_labels = sample.get("resource_labels") or {}
    if requested and requested.lower() not in {"auto", "legacy"}:
        if requested in resource_labels:
            return requested
        if requested == "nominal_motion_energy_wh" and "future_executed_path_length" in sample:
            return requested
        raise KeyError(f"Configured energy_target '{requested}' is missing from sample/resource_labels")
    if "nominal_motion_energy_wh" in resource_labels or "future_executed_path_length" in sample:
        return "nominal_motion_energy_wh"
    for key in ("motion_energy_wh", "battery_drain"):
        if key in resource_labels:
            return key
    raise KeyError("Missing energy target in sample/resource_labels")


def _resolve_energy_target(sample: Dict[str, Any], targets_cfg: Optional[Dict[str, Any]] = None) -> Any:
    resource_labels = sample.get("resource_labels") or {}
    target_name = _resolve_energy_target_name(sample, targets_cfg)
    if target_name == "nominal_motion_energy_wh" and target_name not in resource_labels:
        return sample["future_executed_path_length"]
    return resource_labels[target_name]


def _transform_opportunity_target(
    target: torch.Tensor,
    loss_cfg: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    transformed = target
    clip_abs = ((loss_cfg or {}).get("opportunity_clip_abs"))
    if clip_abs is not None:
        transformed = transformed.clamp(min=-float(clip_abs), max=float(clip_abs))
    transform = str(((loss_cfg or {}).get("opportunity_target_transform", "none") or "none")).strip().lower()
    if transform == "signed_sqrt":
        transformed = torch.sign(transformed) * torch.sqrt(transformed.abs().clamp_min(0.0))
    return transformed


def _inverse_opportunity_transform(
    value: torch.Tensor,
    loss_cfg: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    transform = str(
        ((loss_cfg or {}).get("opportunity_target_transform", "none") or "none")
    ).strip().lower()
    if transform == "signed_sqrt":
        return torch.sign(value) * value.abs().square()
    if transform in {"none", "identity"}:
        return value
    raise ValueError(f"unsupported opportunity target transform: {transform}")


def opportunity_physical_gate_rank_score(
    rmse_over_std: float,
    rank_acc: float,
    *,
    max_rmse_over_std: float,
) -> float:
    """Lexicographic checkpoint score: physical feasibility, then rank.

    Any checkpoint satisfying the physical RMSE gate outranks every failing
    checkpoint.  Among feasible checkpoints rank is maximized; if none is
    feasible, minimizing RMSE remains the fallback.
    """

    rmse = float(rmse_over_std)
    rank = float(rank_acc)
    threshold = float(max_rmse_over_std)
    return rank if rmse <= threshold else -rmse


def _resolve_opportunity_prediction(predictions: Dict[str, Any], loss_cfg: Optional[Dict[str, Any]] = None) -> torch.Tensor:
    aux_predictions = predictions.get("aux_predictions") or {}
    opportunity_mode = str(((loss_cfg or {}).get("opportunity_mode", "hurdle") or "hurdle")).strip().lower()
    if opportunity_mode == "signed_regression":
        pred = aux_predictions.get("delta_frontier_opportunity_raw", aux_predictions.get("delta_frontier_opportunity"))
    else:
        pred = aux_predictions.get("delta_frontier_opportunity")
    if pred is None:
        raise KeyError("Model predictions missing delta_frontier_opportunity output")
    return pred


def _after_arrival_margin_scale(config: Optional[Dict[str, Any]] = None) -> float:
    target_scales = (config or {}).get("target_scales") or {}
    value = target_scales.get("better_frontier_after_arrival_margin_k", 1.0)
    try:
        scale = float(value)
    except Exception:
        scale = 1.0
    return scale if abs(scale) > 1.0e-8 else 1.0


def _after_arrival_bucket_indices(margin: torch.Tensor) -> torch.Tensor:
    buckets = torch.zeros_like(margin, dtype=torch.long)
    buckets = torch.where(margin > 0.01, torch.full_like(buckets, 1), buckets)
    buckets = torch.where(margin > 0.03, torch.full_like(buckets, 2), buckets)
    buckets = torch.where(margin > 0.07, torch.full_like(buckets, 3), buckets)
    buckets = torch.where(margin > 0.15, torch.full_like(buckets, 4), buckets)
    return buckets


def _temperature_kl(
    student_logits: torch.Tensor,
    teacher_scores: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 2.0,
) -> float:
    if not mask.any():
        return 0.0
    t = float(max(temperature, 1.0e-6))
    masked_student = student_logits.masked_fill(~mask, -1e9)
    masked_teacher = teacher_scores.masked_fill(~mask, -1e9)
    valid_rows = mask.any(dim=-1)
    if not valid_rows.any():
        return 0.0
    student_log_prob = F.log_softmax(masked_student / t, dim=-1)
    teacher_prob = F.softmax(masked_teacher / t, dim=-1)
    value = F.kl_div(student_log_prob[valid_rows], teacher_prob[valid_rows], reduction="batchmean") * (t ** 2)
    return float(value.item())


def _decision_scores_for_metrics(
    predictions: Dict[str, torch.Tensor],
    score_valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Select legacy active scores or assemble the corrected full matrix."""

    active_scores = predictions["scores"]
    metric_mask = score_valid_mask.to(
        device=active_scores.device, dtype=torch.bool
    )
    if metric_mask.shape == active_scores.shape:
        return active_scores
    decision_scores = _decision_scores_with_private(
        active_scores, predictions.get("private_scores")
    )
    if decision_scores.shape != metric_mask.shape:
        raise ValueError(
            f"validation score mask shape {tuple(metric_mask.shape)} does not match "
            f"active {tuple(active_scores.shape)} or full "
            f"{tuple(decision_scores.shape)} decision scores"
        )
    return decision_scores


def _sparse_rank_pair_counts(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    score_valid_mask: torch.Tensor,
    rank_pair_indices: torch.Tensor,
    rank_noise_halfwidth: torch.Tensor,
    rank_pair_mask: torch.Tensor,
) -> tuple[int, int]:
    """Count correctly ordered pair-specific joint labels for validation."""

    teacher = teacher_scores.to(
        device=student_scores.device, dtype=student_scores.dtype
    )
    valid = score_valid_mask.to(device=student_scores.device, dtype=torch.bool)
    if teacher.shape != student_scores.shape or valid.shape != student_scores.shape:
        raise ValueError("joint rank metric score/mask shape mismatch")
    indices = rank_pair_indices.to(device=student_scores.device, dtype=torch.long)
    halfwidth = rank_noise_halfwidth.to(
        device=student_scores.device, dtype=student_scores.dtype
    )
    pair_mask = rank_pair_mask.to(device=student_scores.device, dtype=torch.bool)
    if indices.dim() != 2 or indices.shape[1:] != (3,):
        raise ValueError("rank_pair_indices must have shape [P,3]")
    if halfwidth.shape != (indices.shape[0],) or pair_mask.shape != (
        indices.shape[0],
    ):
        raise ValueError("rank noise/mask must have shape [P]")
    # A single exact replay intentionally records unknown (NaN) half-widths
    # while disabling every corresponding pair.  Validate only enabled pairs:
    # disabled values never participate in the metric, but an enabled unknown
    # or negative width must still fail closed.
    enabled_halfwidth = halfwidth[pair_mask]
    if bool((enabled_halfwidth < 0).any()) or not bool(
        torch.isfinite(enabled_halfwidth).all()
    ):
        raise ValueError("rank noise half-width must be finite and non-negative")
    if indices.shape[0] == 0:
        return 0, 0
    rows, left, right = indices.unbind(dim=1)
    in_range = (
        (rows >= 0)
        & (rows < student_scores.shape[0])
        & (left >= 0)
        & (left < student_scores.shape[1])
        & (right >= 0)
        & (right < student_scores.shape[1])
    )
    if not bool(in_range.all()):
        raise ValueError("rank pair index is out of range")
    pair_cells_valid = valid[rows, left] & valid[rows, right]
    if bool((pair_mask & ~pair_cells_valid).any()):
        raise ValueError("enabled rank pair references an invalid decision cell")
    teacher_diff = teacher[rows, left] - teacher[rows, right]
    resolvable = (
        pair_mask
        & pair_cells_valid
        & torch.isfinite(teacher_diff)
        & (teacher_diff.abs() > halfwidth)
    )
    if not bool(resolvable.any()):
        return 0, 0
    student_diff = student_scores[rows, left] - student_scores[rows, right]
    if not bool(torch.isfinite(student_diff[resolvable]).all()):
        raise FloatingPointError("non-finite student score in joint rank metric")
    correct = (student_diff[resolvable] * teacher_diff[resolvable]) > 0.0
    return int(correct.sum().item()), int(resolvable.sum().item())


def _metric_value(metrics: Dict[str, Any], selection_metric: str) -> float:
    key = str(selection_metric or "total").strip()
    value = metrics.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    fallback = metrics.get("total", 0.0)
    return float(fallback) if isinstance(fallback, (int, float)) else 0.0


def _metric_direction(selection_metric: str, configured_mode: Optional[str] = None) -> str:
    mode = str(configured_mode or "").strip().lower()
    if mode in {"min", "max"}:
        return mode
    key = str(selection_metric or "total").strip()
    if key in {"assignment_pair_acc", "row_top1_acc", "assignment_exact_match_rate", "assigned_cleared_rate"}:
        return "max"
    return "min"


def _metric_present(metrics: Dict[str, Any], selection_metric: str) -> bool:
    key = str(selection_metric or "total").strip()
    value = metrics.get(key)
    return isinstance(value, (int, float))


def _is_metric_better(current: float, best: Optional[float], direction: str) -> bool:
    if best is None:
        return True
    if direction == "max":
        return current > best
    return current < best


def _is_metric_better_by_delta(
    current: float,
    best: Optional[float],
    direction: str,
    min_delta: float,
) -> bool:
    """Return whether ``current`` improves ``best`` by the required margin."""

    if best is None:
        return True
    if direction == "max":
        return current > best + min_delta
    return current < best - min_delta


def _assignment_batch_statistics(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    teacher_assignment: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    temperature: float,
) -> Dict[str, Any]:
    pred_scores = student_scores.detach().cpu().to(dtype=torch.float32)
    teacher_scores = teacher_scores.detach().cpu().to(dtype=torch.float32)
    teacher_assignment = teacher_assignment.detach().cpu().to(dtype=torch.long)
    valid_mask = valid_mask.detach().cpu().to(dtype=torch.bool)

    finite_scores = pred_scores.masked_fill(~valid_mask, float("-inf"))
    row_pred = finite_scores.argmax(dim=-1)
    pred_assignments = solve_assignment(pred_scores, valid_mask=valid_mask, maximize=True)["assignments"]

    row_top1_correct = 0
    row_top1_total = 0
    pair_correct = 0
    pair_total = 0
    exact_correct = 0
    exact_total = 0
    regrets: List[float] = []
    sample_exact = True
    sample_compared = False

    for robot_idx in range(int(teacher_assignment.numel())):
        target_idx = int(teacher_assignment[robot_idx].item())
        if target_idx < 0 or target_idx >= pred_scores.size(1) or not bool(valid_mask[robot_idx, target_idx]):
            continue
        row_top1_total += 1
        if int(row_pred[robot_idx].item()) == target_idx:
            row_top1_correct += 1
        pred_idx = pred_assignments.get(robot_idx, -1)
        pair_total += 1
        sample_compared = True
        if pred_idx == target_idx:
            pair_correct += 1
        else:
            sample_exact = False
        if pred_idx >= 0:
            regrets.append(float((teacher_scores[robot_idx, target_idx] - teacher_scores[robot_idx, pred_idx]).item()))

    if sample_compared:
        exact_total = 1
        exact_correct = int(sample_exact)

    return {
        "score_kl": _temperature_kl(pred_scores, teacher_scores, valid_mask, temperature=temperature),
        "row_top1_correct": row_top1_correct,
        "row_top1_total": row_top1_total,
        "pair_correct": pair_correct,
        "pair_total": pair_total,
        "exact_correct": exact_correct,
        "exact_total": exact_total,
        "regrets": regrets,
    }


def validate_semantic_training_policy(config: Mapping[str, Any]) -> None:
    """Reject a semantic objective whose prediction route is frozen.

    With both train-prior residual scales fixed at zero, semantic probability
    is a constant prior.  Adding its encoder/logit tensors to Adam cannot teach
    that predictor; connected zero gradients only allow coupled weight decay
    to erase inherited parameters.  Reject the contradiction before loading a
    dataset so formal runs fail closed.
    """

    training = config.get("offline_training") or {}
    weights = config.get("spatial_loss_weights") or {}
    mode = str(
        training.get("semantic_residual_scale_anchor_mode", "off") or "off"
    ).strip().lower()
    semantic_weight = float(weights.get("semantic", 0.0))
    semantic_prefix = (
        "spatial_completion_fusion.completion.semantic_affordance."
    )
    trainable_prefixes = tuple(
        str(value) for value in training.get("warmup_trainable_prefixes", ())
    )
    frozen_zero = mode == "frozen_zero_train_prior"
    if frozen_zero and semantic_weight > 0.0:
        raise ValueError(
            "semantic loss cannot train a frozen-zero train-prior residual"
        )
    if frozen_zero and any(
        prefix.startswith(semantic_prefix)
        or semantic_prefix.startswith(prefix)
        for prefix in trainable_prefixes
    ):
        raise ValueError(
            "frozen-zero semantic affordance must be absent from optimizer prefixes"
        )


class TeacherTrainer:
    """Trains CollaborativeScorer using offline teacher-supervised samples."""

    def __init__(
        self,
        dataset_dir: str,
        config_path: Optional[str] = None,
        device: str = "cpu",
        val_ratio: Optional[float] = None,
        split_by: Optional[str] = None,
        seed: Optional[int] = None,
        split_seed: Optional[int] = None,
        allow_running_dataset: bool = False,
        metrics_path: Optional[str] = None,
        dashboard_url: Optional[str] = None,
        run_dir: Optional[str] = None,
        require_decision_score_supervision: bool = False,
        train_only_head_prefixes: Optional[Sequence[str]] = None,
        semantic_target_overlay_dir: Optional[str] = None,
        memory_target_overlay_dir: Optional[str] = None,
        num_workers: Optional[int] = None,
        teacher_path_cost_lambda: Optional[float] = None,
        private_score_mode: Optional[str] = None,
        private_score_advantage_scale: Optional[float] = None,
    ):
        self.config = _load_config(config_path)
        # New Travel/Communication estimands are opt-in.  Validate their
        # cross-head contract before opening any dataset; absent keys resolve
        # to the historical behavior and remain bit-compatible.
        self.consequence_target_modes = validate_training_target_modes(
            self.config
        )
        self.travel_cost_target_mode = self.consequence_target_modes[
            "travel_cost_target"
        ]
        self.communication_risk_target_mode = self.consequence_target_modes[
            "communication_risk_target"
        ]
        validate_semantic_training_policy(self.config)
        if num_workers is not None:
            if int(num_workers) < 0:
                raise ValueError("num_workers must be non-negative")
            self.config.setdefault("offline_training", {})[
                "num_workers"
            ] = int(num_workers)
        if teacher_path_cost_lambda is not None:
            if float(teacher_path_cost_lambda) < 0.0:
                raise ValueError("teacher_path_cost_lambda must be non-negative")
            self.config.setdefault("offline_training", {})[
                "teacher_path_cost_lambda"
            ] = float(teacher_path_cost_lambda)
        (
            self.private_score_mode,
            self.private_score_advantage_scale,
        ) = apply_private_score_config_overrides(
            self.config,
            private_score_mode=private_score_mode,
            private_score_advantage_scale=private_score_advantage_scale,
        )
        self.scorer_ablation = resolve_scorer_ablation(self.config)
        required_semantic_overlay_hash = _required_semantic_overlay_hash(
            self.config
        )
        if (
            required_semantic_overlay_hash is not None
            and semantic_target_overlay_dir is None
        ):
            raise ValueError(
                "world-model config requires --semantic-target-overlay-dir"
            )
        required_memory_overlay_hash = _required_memory_overlay_hash(self.config)
        if (
            required_memory_overlay_hash is not None
            and memory_target_overlay_dir is None
        ):
            raise ValueError("memory_off requires --memory-target-overlay-dir")
        self.score_supervision_weights = score_supervision_weights(self.config)
        if require_decision_score_supervision:
            self.score_supervision_weights = require_score_supervision(
                self.config,
                config_path=config_path,
            )
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")

        self.dataset_dir = Path(dataset_dir)
        training_cfg = self.config["offline_training"]
        self.deterministic_algorithms = bool(
            training_cfg.get("deterministic_algorithms", False)
        )
        self.deterministic_warn_only = bool(
            training_cfg.get("deterministic_warn_only", False)
        )
        if self.deterministic_algorithms:
            if self.device.type == "cuda" and os.environ.get(
                "CUBLAS_WORKSPACE_CONFIG"
            ) not in {":4096:8", ":16:8"}:
                raise RuntimeError(
                    "deterministic CUDA training requires "
                    "CUBLAS_WORKSPACE_CONFIG=:4096:8 (or :16:8)"
                )
            torch.use_deterministic_algorithms(
                True, warn_only=self.deterministic_warn_only
            )
            if torch.backends.cudnn.is_available():
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            if self.device.type == "cuda" and hasattr(
                torch.backends.cuda, "enable_mem_efficient_sdp"
            ):
                # The fused memory-efficient attention backward is explicitly
                # non-deterministic in torch 2.5.  Use the common math kernel
                # on both RTX 3060 nodes; this changes no scorer semantics.
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
                torch.backends.cuda.enable_math_sdp(True)
        model_cfg = self.config.get("model") or {}
        self._selective_aux_contract = "active_aux_heads" in model_cfg
        configured_aux_heads = (
            tuple(str(name) for name in model_cfg.get("active_aux_heads", ()))
            if self._selective_aux_contract
            else None
        )
        dataset_aux_heads = configured_aux_heads
        if bool(training_cfg.get("spatial_only_forward", False)):
            # External Semantic/Occupancy pretraining deliberately carries no
            # Outcome claim.  Validate the common decision/sample contract and
            # spatial targets, but do not require active deployment-head labels
            # such as fixed-A* Travel from fixed-step collection.
            dataset_aux_heads = tuple()
        elif configured_aux_heads is not None:
            loss_cfg = self.config.get("loss") or {}
            dataset_aux_heads = tuple(
                name
                for name in configured_aux_heads
                if not (
                    name == "comm_residual"
                    and float(loss_cfg.get("comm", 0.0)) <= 0.0
                )
            )
            if dataset_aux_heads != configured_aux_heads:
                logging.getLogger(__name__).info(
                    "Dataset comm-residual labels are optional because loss.comm=0; "
                    "the checkpoint head remains present and unsupervised."
                )
        # Next-generation four-head repair runs use an explicit per-sample
        # estimand/provenance contract.  Resolve it before opening any dataset
        # so a visual-only collection cannot accidentally activate physical
        # heads with None/zero labels.
        self.four_head_repair_config = resolve_four_head_repair_config(self.config)
        repair_targets_cfg = self.config.get("targets") or {}
        repair_target_bindings: Dict[str, Dict[str, Any]] = {}
        if self.four_head_repair_config.get("enabled") and "coverage" in set(
            self.four_head_repair_config.get("required_heads", ())
        ):
            configured_target = str(
                repair_targets_cfg.get("opportunity_target", "") or ""
            ).strip()
            if not configured_target or configured_target.lower() in {"auto", "legacy"}:
                raise ValueError(
                    "strict four_head_repair requires an explicit "
                    "targets.opportunity_target"
                )
            configured_mask = str(
                repair_targets_cfg.get("opportunity_target_mask", "") or ""
            ).strip()
            if not configured_mask:
                configured_mask = (
                    "valid_mask"
                    if configured_target == "future_coverage_gain"
                    else f"{configured_target}_mask"
                )
            repair_target_bindings["coverage"] = {
                "target": configured_target,
                "mask": configured_mask,
            }
        self.four_head_repair_target_bindings = repair_target_bindings
        _validate_four_head_repair_active_heads(
            self.four_head_repair_config,
            configured_aux_heads,
            travel_target_mode=self.travel_cost_target_mode,
            communication_target_mode=self.communication_risk_target_mode,
            loss_config=self.config.get("loss") or {},
            training_config=training_cfg,
        )
        if not self.four_head_repair_config.get("enabled"):
            self.four_head_repair_config = {
                "enabled": False,
                "mode": None,
                "required_heads": (),
            }
        batch_size = int(training_cfg.get("batch_size", 1))
        if batch_size != 1:
            raise ValueError("Current teacher training requires offline_training.batch_size=1")

        # Explicit opt-out for datasets that carry spatial_completion_targets
        # (visual collection) when this training arm deliberately keeps the
        # score path free of any spatial completion module. Without the flag,
        # the targets-require-outputs contract fails closed as before.
        self.ignore_spatial_targets = bool(
            training_cfg.get("ignore_spatial_targets", False)
        )
        self.exclude_invalid_spatial_patch_anchors = bool(
            (self.config.get("spatial_completion") or {}).get(
                "exclude_invalid_patch_anchors_from_supervision", False
            )
        )
        self.spatial_only_forward = bool(
            training_cfg.get("spatial_only_forward", False)
        )
        if self.spatial_only_forward:
            if self.ignore_spatial_targets:
                raise ValueError(
                    "offline_training.spatial_only_forward cannot ignore spatial targets"
                )
            if not bool(model_cfg.get("spatial_completion_enabled", False)):
                raise ValueError(
                    "offline_training.spatial_only_forward requires spatial completion"
                )
            loss_cfg = self.config.get("loss") or {}
            forbidden_weights = {
                "lambda_rule_score": float(
                    loss_cfg.get("lambda_rule_score", 0.0)
                ),
                "lambda_aux": float(loss_cfg.get("lambda_aux", 0.0)),
                **{
                    name: float(value)
                    for name, value in self.score_supervision_weights.items()
                },
            }
            nonzero = sorted(
                name
                for name, value in forbidden_weights.items()
                if value != 0.0
            )
            if nonzero:
                raise ValueError(
                    "offline_training.spatial_only_forward requires exact-zero "
                    "decision/auxiliary loss weights; nonzero: "
                    + ", ".join(nonzero)
                )
            if float(loss_cfg.get("lambda_spatial_completion", 1.0)) <= 0.0:
                raise ValueError(
                    "offline_training.spatial_only_forward requires positive "
                    "lambda_spatial_completion"
                )
            spatial_prefix = "spatial_completion_fusion.completion."
            configured_prefixes = tuple(
                str(value)
                for value in training_cfg.get("warmup_trainable_prefixes", ())
            )
            if not configured_prefixes or any(
                not value.startswith(spatial_prefix)
                for value in configured_prefixes
            ):
                raise ValueError(
                    "offline_training.spatial_only_forward trainable prefixes "
                    "must be non-empty and completion-only"
                )
        if self.ignore_spatial_targets:
            logging.getLogger(__name__).warning(
                "offline_training.ignore_spatial_targets=true: "
                "spatial_completion_targets in the dataset will NOT be "
                "supervised by this run (score-path-only training arm)."
            )
        memory_requires_frontier_targets = bool(
            self.scorer_ablation.disable_memory
            and bool(model_cfg.get("spatial_completion_enabled", False))
            and float(model_cfg.get("spatial_completion_g_map", 0.0)) > 0.0
            and not self.ignore_spatial_targets
        )
        if memory_requires_frontier_targets and memory_target_overlay_dir is None:
            raise ValueError(
                "memory_off with spatial completion requires "
                "--memory-target-overlay-dir; endpoint-centred source labels "
                "cannot be reused or losslessly translated"
            )

        val_ratio = float(training_cfg.get("val_ratio", 0.2) if val_ratio is None else val_ratio)
        split_by = str(training_cfg.get("split_by", "episode") if split_by is None else split_by)
        seed = int(training_cfg.get("seed", 0) if seed is None else seed)
        split_seed = int(
            training_cfg.get("split_seed", seed)
            if split_seed is None
            else split_seed
        )
        self.training_seed = seed
        self._training_epoch_index = 0
        self.spatial_d4_augmentation_enabled = validate_spatial_d4_config(
            training_cfg.get("spatial_d4_augmentation")
        )
        random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        # Cost-aware deadline teacher: score' = union_coverage - lambda * path_m.
        # 0.0 keeps the legacy coverage-only labels bit-exact.
        teacher_path_cost_lambda = float(
            training_cfg.get("teacher_path_cost_lambda", 0.0)
        )
        self.teacher_path_cost_lambda = teacher_path_cost_lambda
        required_teacher_scoring_mode = training_cfg.get(
            "required_teacher_scoring_mode"
        )
        required_teacher_objective_schema = training_cfg.get(
            "required_teacher_objective_schema"
        )
        required_teacher_label_exact = training_cfg.get(
            "required_teacher_label_exact"
        )
        required_teacher_contract_kwargs = {
            "required_teacher_scoring_mode": required_teacher_scoring_mode,
            "required_teacher_objective_schema": (
                required_teacher_objective_schema
            ),
            "required_teacher_label_exact": required_teacher_label_exact,
        }

        all_dataset = TeacherDataset(
            dataset_dir,
            allow_running=allow_running_dataset,
            active_aux_heads=dataset_aux_heads,
            semantic_target_overlay_dir=semantic_target_overlay_dir,
            memory_target_overlay_dir=memory_target_overlay_dir,
            teacher_path_cost_lambda=teacher_path_cost_lambda,
            four_head_repair=self.four_head_repair_config,
            four_head_repair_target_bindings=self.four_head_repair_target_bindings,
            **required_teacher_contract_kwargs,
        )
        self.four_head_repair_audit = all_dataset.audit_four_head_repair_contract()
        semantic_overlay_audit = _audit_required_semantic_overlay(
            self.config, all_dataset
        )
        memory_overlay_audit = _audit_required_memory_overlay(
            self.config, all_dataset
        )
        train_files, val_files = split_teacher_files(
            all_dataset.files,
            val_ratio=val_ratio,
            split_by=split_by,
            seed=split_seed,
        )
        self.train_dataset = TeacherDataset(
            dataset_dir,
            files=train_files,
            allow_running=allow_running_dataset,
            active_aux_heads=dataset_aux_heads,
            semantic_target_overlay_dir=semantic_target_overlay_dir,
            memory_target_overlay_dir=memory_target_overlay_dir,
            teacher_path_cost_lambda=teacher_path_cost_lambda,
            four_head_repair=self.four_head_repair_config,
            four_head_repair_target_bindings=self.four_head_repair_target_bindings,
            **required_teacher_contract_kwargs,
        )
        self.val_dataset = (
            TeacherDataset(
                dataset_dir,
                files=val_files,
                allow_running=True,
                active_aux_heads=dataset_aux_heads,
                semantic_target_overlay_dir=semantic_target_overlay_dir,
                memory_target_overlay_dir=memory_target_overlay_dir,
                teacher_path_cost_lambda=teacher_path_cost_lambda,
                four_head_repair=self.four_head_repair_config,
                four_head_repair_target_bindings=self.four_head_repair_target_bindings,
                **required_teacher_contract_kwargs,
            )
            if val_files
            else None
        )
        opportunity_supervision_audit = None
        targets_cfg = self.config.get("targets") or {}
        require_opportunity_support = bool(
            targets_cfg.get("require_nonempty_opportunity_supervision", False)
        )
        if require_opportunity_support:
            target_name = str(targets_cfg.get("opportunity_target", "") or "").strip()
            if not target_name or target_name.lower() in {"auto", "legacy"}:
                raise ValueError(
                    "required opportunity supervision needs an explicit "
                    "targets.opportunity_target"
                )
            if "opportunity" not in set(configured_aux_heads or ()):
                raise ValueError(
                    "required opportunity supervision needs model.active_aux_heads "
                    "to include opportunity"
                )
            loss_cfg = self.config.get("loss") or {}
            if float(loss_cfg.get("opportunity", 0.0)) <= 0.0:
                raise ValueError(
                    "required opportunity supervision needs loss.opportunity>0"
                )
            if (
                target_name == "target_transition_pocket_open_fraction"
                and float(loss_cfg.get("event", 0.0)) != 0.0
            ):
                raise ValueError(
                    "transition pocket target requires loss.event=0 because event "
                    "does not yet carry an independent measured mask"
                )
            tie_eps = float(targets_cfg.get("opportunity_rank_tie_eps", 1.0e-6))
            train_audit = audit_masked_opportunity_supervision(
                self.train_dataset,
                target_name=target_name,
                tie_eps=tie_eps,
            )
            if int(train_audit["measured_cells"]) <= 0:
                raise ValueError(
                    f"opportunity target '{target_name}' has zero measured training cells"
                )
            if (
                float(loss_cfg.get("opportunity_rank_beta", 0.0)) > 0.0
                and int(train_audit["sortable_pairs"]) <= 0
            ):
                raise ValueError(
                    f"opportunity target '{target_name}' has no sortable training pairs"
                )
            val_audit = None
            if self.val_dataset is not None:
                val_audit = audit_masked_opportunity_supervision(
                    self.val_dataset,
                    target_name=target_name,
                    tie_eps=tie_eps,
                )
                if bool(
                    targets_cfg.get(
                        "require_validation_opportunity_supervision", False
                    )
                ) and int(val_audit["measured_cells"]) <= 0:
                    raise ValueError(
                        f"opportunity target '{target_name}' has zero measured "
                        "validation cells"
                    )
            opportunity_supervision_audit = {
                "train": train_audit,
                "validation": val_audit,
            }
        class_balance_config = self.config.get("semantic_class_balance")
        class_balance_summary = None
        if class_balance_config is not None:
            if not isinstance(class_balance_config, Mapping):
                # Use the common resolver for the canonical error contract.
                resolve_semantic_class_balance(class_balance_config)
            mode = str(class_balance_config.get("mode", "none")).strip().lower()
            if mode != "none":
                if self.train_dataset.semantic_target_overlay_dir is None:
                    raise ValueError(
                        "enabled semantic class balancing requires a semantic "
                        "target overlay directory"
                    )
                class_balance_summary = summarize_semantic_overlay_class_mass(
                    overlay_dir=self.train_dataset.semantic_target_overlay_dir,
                    dataset_dir=self.train_dataset.dataset_dir,
                    source_paths=self.train_dataset.files,
                )
        (
            self.semantic_class_weights,
            self.semantic_class_balance_audit,
        ) = resolve_semantic_class_balance(
            class_balance_config,
            split_summary=class_balance_summary,
        )
        self.score_supervision_stats = None
        if require_decision_score_supervision:
            self.score_supervision_stats = require_effective_score_supervision(
                self.train_dataset,
                self.config,
                self.score_supervision_weights,
                config_path=config_path,
            )
        file_digest_cache: Dict[Path, str] = {}
        self.dataset_info = {
            "dataset_dir": str(self.dataset_dir),
            "num_total": len(all_dataset.files),
            "num_train": len(self.train_dataset.files),
            "num_val": 0 if self.val_dataset is None else len(self.val_dataset.files),
            "four_head_repair_contract": dict(
                getattr(self, "four_head_repair_config", {})
            ),
            "four_head_repair_audit": dict(
                getattr(self, "four_head_repair_audit", {})
            ),
            "file_panel_hash_schema": TEACHER_FILE_PANEL_HASH_SCHEMA,
            "source_files_sha256": _teacher_file_panel_sha256(
                all_dataset.files,
                dataset_dir=self.dataset_dir,
                digest_cache=file_digest_cache,
            ),
            "train_files_sha256": _teacher_file_panel_sha256(
                self.train_dataset.files,
                dataset_dir=self.dataset_dir,
                digest_cache=file_digest_cache,
            ),
            "val_files_sha256": _teacher_file_panel_sha256(
                (),
                dataset_dir=self.dataset_dir,
                digest_cache=file_digest_cache,
            )
            if self.val_dataset is None
            else _teacher_file_panel_sha256(
                self.val_dataset.files,
                dataset_dir=self.dataset_dir,
                digest_cache=file_digest_cache,
            ),
            "content_file_panel_hash_schema": (
                TEACHER_FILE_CONTENT_PANEL_HASH_SCHEMA
            ),
            "source_files_content_sha256": teacher_file_panel_sha256(
                all_dataset.files,
                dataset_dir=self.dataset_dir,
                digest_cache=file_digest_cache,
            ),
            "train_files_content_sha256": teacher_file_panel_sha256(
                self.train_dataset.files,
                dataset_dir=self.dataset_dir,
                digest_cache=file_digest_cache,
            ),
            "val_files_content_sha256": teacher_file_panel_sha256(
                (),
                dataset_dir=self.dataset_dir,
                digest_cache=file_digest_cache,
            )
            if self.val_dataset is None
            else teacher_file_panel_sha256(
                self.val_dataset.files,
                dataset_dir=self.dataset_dir,
                digest_cache=file_digest_cache,
            ),
            "dataset_manifest_sha256": _file_sha256_if_present(
                self.dataset_dir / "manifest.json"
            ),
            "val_ratio": val_ratio,
            "split_by": split_by,
            "seed": seed,
            "split_seed": split_seed,
            "deterministic_algorithms": self.deterministic_algorithms,
            "deterministic_warn_only": self.deterministic_warn_only,
            "private_score_mode": self.private_score_mode,
            "private_score_advantage_scale": (
                self.private_score_advantage_scale
            ),
            "opportunity_target": str(((self.config.get("targets") or {}).get("opportunity_target", "auto"))),
            "selection_metric": str(((self.config.get("targets") or {}).get("selection_metric", "total"))),
            "selection_mode": str(((self.config.get("targets") or {}).get("selection_mode", "min"))),
            "assignment_selection_metric": str(((self.config.get("targets") or {}).get("assignment_selection_metric", "assignment_pair_acc"))),
            "assignment_selection_mode": str(((self.config.get("targets") or {}).get("assignment_selection_mode", "max"))),
            "prediction_selection_metric": str(((self.config.get("targets") or {}).get("prediction_selection_metric", "opportunity_rmse_over_std"))),
            "prediction_selection_mode": str(((self.config.get("targets") or {}).get("prediction_selection_mode", "min"))),
            "score_supervision": self.score_supervision_stats,
            "semantic_target_overlay": dict(
                all_dataset.semantic_target_overlay_info
            ),
            "semantic_target_overlay_audit": semantic_overlay_audit,
            "semantic_class_balance": self.semantic_class_balance_audit,
            "memory_target_overlay": dict(
                all_dataset.memory_target_overlay_info
            ),
            "memory_target_overlay_audit": memory_overlay_audit,
            "required_teacher_contract": dict(
                all_dataset.required_teacher_contract
            ),
            "opportunity_supervision_audit": opportunity_supervision_audit,
        }

        train_shuffle = bool(training_cfg.get("shuffle", True))
        self.train_shuffle_seed = training_cfg.get("shuffle_seed")
        self.train_shuffle_generator = _fixed_shuffle_generator(
            shuffle=train_shuffle,
            seed=self.train_shuffle_seed,
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=1,
            shuffle=train_shuffle,
            num_workers=int(training_cfg.get("num_workers", 0)),
            collate_fn=collate_teacher_samples,
            generator=self.train_shuffle_generator,
        )
        self.val_loader = None
        if self.val_dataset is not None:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=int(training_cfg.get("num_workers", 0)),
                collate_fn=collate_teacher_samples,
            )

        self.model = CollaborativeScorer(config=self.config).to(self.device)
        loss_cfg = self.config.get("loss", {})
        physical_switch_scales = physical_switch_component_scales(self.config)
        self.criterion = V22Phase1Loss(
            lambda_rule_score=float(loss_cfg.get("lambda_rule_score", 0.1)),
            lambda_aux=float(loss_cfg.get("lambda_aux", 1.0)),
            tau_student=float(loss_cfg.get("tau_student", 1.0)),
            tau_rule=float(loss_cfg.get("tau_rule", 3.0)),
            aux_weights={
                "event": float(loss_cfg.get("event", 1.0)),
                "opportunity": float(loss_cfg.get("opportunity", 1.0)),
                "valid": float(loss_cfg.get("valid", 0.5)),
                "energy": float(loss_cfg.get("energy", 1.0)),
                "compute": float(loss_cfg.get("compute", 0.5)),
                "comm": float(loss_cfg.get("comm", 1.0)),
                "before_arrival_margin": float(loss_cfg.get("before_arrival_margin", 0.0)),
                "after_arrival_found": float(loss_cfg.get("after_arrival_found", 0.0)),
                "after_arrival_bucket": float(loss_cfg.get("after_arrival_bucket", 0.0)),
                "after_arrival_margin": float(loss_cfg.get("after_arrival_margin", 0.0)),
                "switch_regret": float(loss_cfg.get("switch_regret", 0.0)),
                "switch_risk": float(loss_cfg.get("switch_risk", 0.0)),
                "switch_advantage": float(loss_cfg.get("switch_advantage", 0.0)),
                "switch_advantage_rank_beta": float(
                    loss_cfg.get("switch_advantage_rank_beta", 0.0)
                ),
                "switch_advantage_sign_beta": float(
                    loss_cfg.get("switch_advantage_sign_beta", 0.0)
                ),
                "switch_advantage_scale": float(
                    loss_cfg.get("switch_advantage_scale", 1.0)
                ),
                "switch_advantage_rank_min_diff": float(
                    loss_cfg.get("switch_advantage_rank_min_diff", 1.0e-4)
                ),
                "switch_advantage_sign_tie_abs": float(
                    loss_cfg.get("switch_advantage_sign_tie_abs", 0.05)
                ),
                "physical_switch": float(loss_cfg.get("physical_switch", 0.0)),
                "physical_switch_rank_beta": float(
                    loss_cfg.get("physical_switch_rank_beta", 0.0)
                ),
                "physical_switch_sign_beta": float(
                    loss_cfg.get("physical_switch_sign_beta", 0.0)
                ),
                "physical_switch_risk_beta": float(
                    loss_cfg.get("physical_switch_risk_beta", 1.0)
                ),
                "physical_switch_channel_risk_beta": float(
                    loss_cfg.get("physical_switch_channel_risk_beta", 0.0)
                ),
                "physical_switch_risk_regression_beta": float(
                    loss_cfg.get("physical_switch_risk_regression_beta", 0.0)
                ),
                "physical_switch_risk_mse_beta": float(
                    loss_cfg.get("physical_switch_risk_mse_beta", 0.0)
                ),
                "physical_switch_risk_rank_beta": float(
                    loss_cfg.get("physical_switch_risk_rank_beta", 0.0)
                ),
                "physical_switch_risk_rank_min_diff": float(
                    loss_cfg.get("physical_switch_risk_rank_min_diff", 0.19)
                ),
                **{
                    f"physical_switch_scale_{index}": float(scale)
                    for index, scale in enumerate(physical_switch_scales)
                },
                **{
                    f"physical_switch_min_diff_{index}": float(
                        PHYSICAL_SWITCH_ADVERSE_THRESHOLDS[name]
                    )
                    for index, name in enumerate(PHYSICAL_SWITCH_COMPONENTS)
                },
                "path_length": float(loss_cfg.get("path_length", 0.0)),
                "travel_cost_scale_m": float(
                    loss_cfg.get("travel_cost_scale_m", 1.0)
                ),
                "travel_cost_rank_beta": float(
                    loss_cfg.get("travel_cost_rank_beta", 0.0)
                ),
                "travel_cost_rank_min_diff_m": float(
                    loss_cfg.get("travel_cost_rank_min_diff_m", 0.05)
                ),
                "travel_residual_l2_beta": float(
                    loss_cfg.get("travel_residual_l2_beta", 0.0)
                ),
                "remaining": float(loss_cfg.get("remaining", 0.0)),
                "opportunity_rank_beta": float(loss_cfg.get("opportunity_rank_beta", 0.0)),
                "opportunity_rank_min_diff": float(
                    loss_cfg.get("opportunity_rank_min_diff", 1.0e-4)
                ),
                "opportunity_physical_beta": float(
                    loss_cfg.get("opportunity_physical_beta", 0.0)
                ),
                "opportunity_physical_mse_beta": float(
                    loss_cfg.get("opportunity_physical_mse_beta", 0.0)
                ),
                # Keep the candidate-area-normalized Coverage objective on
                # the same explicit YAML -> Phase1 -> AuxiliaryLoss path as
                # the physical-MSE and patch objectives.  Omitting this key
                # silently falls back to zero inside V22AuxiliaryLoss.
                "opportunity_fraction_beta": float(
                    loss_cfg.get("opportunity_fraction_beta", 0.0)
                ),
                "opportunity_physical_label_scale": float(
                    loss_cfg.get("opportunity_physical_label_scale", 1.0)
                ),
                "opportunity_patch_beta": float(
                    loss_cfg.get("opportunity_patch_beta", 0.0)
                ),
                "comm_rule_logit_scale": float(
                    loss_cfg.get("comm_rule_logit_scale", 1.0)
                ),
                "comm_rule_logit_bias": float(
                    loss_cfg.get("comm_rule_logit_bias", 0.0)
                ),
                "comm_residual_l2_beta": float(
                    loss_cfg.get("comm_residual_l2_beta", 0.0)
                ),
                "comm_rank_beta": float(loss_cfg.get("comm_rank_beta", 0.0)),
                "comm_rank_min_diff": float(
                    loss_cfg.get("comm_rank_min_diff", 0.02)
                ),
                # Keys below were read inside V22AuxiliaryLoss via
                # self.weights.get(...) but never passed from config -- the
                # YAML entries were silent no-ops. Defaults match the loss's
                # internal fallbacks, so this is bit-exact for configs that
                # do not set them.
                "gain_eps": float(loss_cfg.get("gain_eps", 1.0e-4)),
                "opportunity_positive_weight": float(loss_cfg.get("opportunity_positive_weight", 4.0)),
                "opportunity_positive_beta": float(loss_cfg.get("opportunity_positive_beta", 1.0)),
                "opportunity_final_beta": float(loss_cfg.get("opportunity_final_beta", 0.1)),
                "after_arrival_positive_beta": float(loss_cfg.get("after_arrival_positive_beta", 1.0)),
                "after_arrival_final_beta": float(loss_cfg.get("after_arrival_final_beta", 0.1)),
            },
            far_distance_threshold=float(loss_cfg.get("far_distance_threshold", 0.7)),
            far_zero_weight=float(loss_cfg.get("far_zero_weight", 0.1)),
            opportunity_mode=str(loss_cfg.get("opportunity_mode", "hurdle")),
            energy_label_transform=str(loss_cfg.get("energy_label_transform", "none")),
            comm_mode=str(loss_cfg.get("comm_mode", "regression")),
            comm_bce_threshold=float(loss_cfg.get("comm_bce_threshold", 0.1)),
            opportunity_label_scale=float(loss_cfg.get("opportunity_label_scale", 1.0)),
            opportunity_target_transform=str(
                loss_cfg.get("opportunity_target_transform", "none")
            ),
            lambda_score_kl=float(loss_cfg.get("lambda_score_kl", 0.0)),
            lambda_score_ce=float(loss_cfg.get("lambda_score_ce", 0.0)),
            teacher_temperature=float(loss_cfg.get("teacher_temperature", 2.0)),
            lambda_sinkhorn_assign=float(loss_cfg.get("sinkhorn_assign", 0.0)),
            sinkhorn_tau=float(loss_cfg.get("sinkhorn_tau", 0.1)),
            sinkhorn_iters=int(loss_cfg.get("sinkhorn_iters", 20)),
            lambda_score_rank=float(loss_cfg.get("lambda_score_rank", 0.0)),
            score_rank_eps=float(loss_cfg.get("score_rank_eps", 0.05)),
            score_rank_margin=float(loss_cfg.get("score_rank_margin", 0.0)),
            lambda_outcome_score_benefit=float(
                loss_cfg.get("lambda_outcome_score_benefit", 0.0)
            ),
            outcome_score_benefit_margin=float(
                loss_cfg.get("outcome_score_benefit_margin", 0.01)
            ),
            outcome_score_benefit_pair_weight=float(
                loss_cfg.get("outcome_score_benefit_pair_weight", 1.0)
            ),
            outcome_score_benefit_assignment_weight=float(
                loss_cfg.get(
                    "outcome_score_benefit_assignment_weight", 1.0
                )
            ),
            outcome_score_benefit_team_utility_weight=float(
                loss_cfg.get(
                    "outcome_score_benefit_team_utility_weight", 0.0
                )
            ),
            outcome_score_benefit_sinkhorn_tau=float(
                loss_cfg.get("outcome_score_benefit_sinkhorn_tau", 0.1)
            ),
            outcome_score_benefit_sinkhorn_iters=int(
                loss_cfg.get("outcome_score_benefit_sinkhorn_iters", 20)
            ),
            outcome_score_contribution_distillation_weight=float(
                loss_cfg.get(
                    "outcome_score_contribution_distillation_weight", 0.0
                )
            ),
            outcome_score_contribution_distillation_normalization=str(
                loss_cfg.get(
                    "outcome_score_contribution_distillation_normalization",
                    "none",
                )
            ),
            outcome_score_contribution_distillation_scale_floor=float(
                loss_cfg.get(
                    "outcome_score_contribution_distillation_scale_floor",
                    0.05,
                )
            ),
            outcome_score_reliability_calibration_weight=float(
                loss_cfg.get(
                    "outcome_score_reliability_calibration_weight", 0.0
                )
            ),
            outcome_score_reliability_calibration_target_mode=str(
                loss_cfg.get(
                    "outcome_score_reliability_calibration_target_mode",
                    "binary_non_harmful",
                )
            ),
            outcome_score_reliability_calibration_log_space=bool(
                loss_cfg.get(
                    "outcome_score_reliability_calibration_log_space",
                    False,
                )
            ),
            outcome_score_reliability_calibration_nonunit_weight=float(
                loss_cfg.get(
                    "outcome_score_reliability_calibration_nonunit_weight",
                    1.0,
                )
            ),
            outcome_score_base_residual_distillation_weight=float(
                loss_cfg.get(
                    "outcome_score_base_residual_distillation_weight",
                    0.0,
                )
            ),
            outcome_score_benefit_detach_counterfactual=bool(
                loss_cfg.get(
                    "outcome_score_benefit_detach_counterfactual", True
                )
            ),
            score_ce_gap_scale=float(loss_cfg.get("score_ce_gap_scale", 0.0)),
            score_ce_gap_min_weight=float(loss_cfg.get("score_ce_gap_min_weight", 0.0)),
            score_supervision_gap_scale=float(
                loss_cfg.get("score_supervision_gap_scale", 0.0)
            ),
            score_supervision_gap_floor=float(
                loss_cfg.get("score_supervision_gap_floor", 0.0)
            ),
            score_supervision_gap_min_weight=float(
                loss_cfg.get("score_supervision_gap_min_weight", 0.0)
            ),
            lambda_structured_match=float(
                loss_cfg.get("lambda_structured_match", 0.0)
            ),
            lambda_active_private=float(
                loss_cfg.get("lambda_active_private", 0.0)
            ),
            teacher_global_center=float(
                loss_cfg.get("teacher_global_center", 0.0)
            ),
            teacher_global_scale=float(
                loss_cfg.get("teacher_global_scale", 1.0)
            ),
            legacy_full_aux=not self._selective_aux_contract,
        ).to(self.device)
        configured_train_only = training_cfg.get("train_only_head_prefixes", ())
        self.train_only_head_prefixes = tuple(
            str(prefix)
            for prefix in (
                configured_train_only
                if train_only_head_prefixes is None
                else train_only_head_prefixes
            )
        )
        self.train_also_module_prefixes = tuple(
            str(value)
            for value in (training_cfg.get("train_also_module_prefixes") or ())
            if str(value)
        )
        optimizer_parameters = _select_trainable_parameters(
            self.model,
            self.train_only_head_prefixes,
            self.train_also_module_prefixes,
        )
        self.train_only_frozen_modules_eval = bool(
            training_cfg.get("train_only_frozen_modules_eval", False)
        )
        if self.train_only_frozen_modules_eval and not self.train_only_head_prefixes:
            raise ValueError(
                "offline_training.train_only_frozen_modules_eval requires "
                "offline_training.train_only_head_prefixes"
            )
        self.train_only_training_modules: Tuple[str, ...] = ()
        if self.train_only_frozen_modules_eval:
            self.train_only_training_modules = _set_train_only_module_modes(
                self.model, self.train_only_head_prefixes
            )
        self.dataset_info["train_only_frozen_modules_eval"] = (
            self.train_only_frozen_modules_eval
        )
        self.dataset_info["train_only_training_modules"] = list(
            self.train_only_training_modules
        )
        optimizer_weight_decay = float(
            training_cfg.get("optimizer_weight_decay", 0.0)
        )
        if (
            not math.isfinite(optimizer_weight_decay)
            or optimizer_weight_decay < 0.0
        ):
            raise ValueError(
                "offline_training.optimizer_weight_decay must be finite and non-negative"
            )
        self.optimizer_weight_decay = optimizer_weight_decay
        optimizer_lr = float(training_cfg.get("lr", 1.0e-4))
        if not math.isfinite(optimizer_lr) or optimizer_lr <= 0.0:
            raise ValueError("offline_training.lr must be finite and positive")
        raw_lr_multipliers = training_cfg.get("optimizer_lr_multipliers") or {}
        if not isinstance(raw_lr_multipliers, Mapping):
            raise ValueError(
                "offline_training.optimizer_lr_multipliers must be a mapping"
            )
        lr_multipliers: Dict[str, float] = {}
        for raw_prefix, raw_multiplier in raw_lr_multipliers.items():
            prefix = str(raw_prefix)
            multiplier = float(raw_multiplier)
            if (
                not prefix
                or not math.isfinite(multiplier)
                or multiplier <= 0.0
            ):
                raise ValueError(
                    "optimizer LR prefixes must be non-empty with finite "
                    "positive multipliers"
                )
            lr_multipliers[prefix] = multiplier
        optimizer_type = str(training_cfg.get("optimizer_type", "adam") or "adam").strip().lower()
        if optimizer_type not in {"adam", "adamw"}:
            raise ValueError("offline_training.optimizer_type must be 'adam' or 'adamw'")
        no_wd_1d_and_norm = bool(
            training_cfg.get("no_weight_decay_1d_and_norm", optimizer_type == "adamw")
        )
        selected_ids = {id(parameter) for parameter in optimizer_parameters}
        grouped: Dict[Tuple[float, float], List[torch.nn.Parameter]] = {}
        matched_prefixes = set()
        _no_wd_suffixes = (
            "camera_evidence_v12.hazard_weight_raw",
            "comm_rule_logit_scale",
            "comm_rule_logit_bias",
        )
        for name, parameter in self.model.named_parameters():
            if id(parameter) not in selected_ids:
                continue
            matching = [
                prefix for prefix in lr_multipliers if name.startswith(prefix)
            ]
            if len(matching) > 1:
                raise ValueError(
                    f"optimizer LR multiplier prefixes overlap for {name!r}"
                )
            multiplier = 1.0
            if matching:
                matched_prefixes.add(matching[0])
                multiplier = lr_multipliers[matching[0]]
            is_no_wd = any(name == s or name.endswith("." + s) for s in _no_wd_suffixes)
            if no_wd_1d_and_norm and (
                parameter.ndim <= 1
                or name.endswith(".bias")
                or "norm" in name.lower()
            ):
                is_no_wd = True
            wd = 0.0 if is_no_wd else optimizer_weight_decay
            grouped.setdefault((multiplier, wd), []).append(parameter)
        unmatched = sorted(set(lr_multipliers) - matched_prefixes)
        if unmatched:
            raise ValueError(
                f"optimizer LR multiplier prefixes matched no parameter: {unmatched}"
            )
        optimizer_groups = [
            {
                "params": parameters,
                "lr": optimizer_lr * multiplier,
                "lr_multiplier": multiplier,
                "weight_decay": wd,
            }
            for (multiplier, wd), parameters in sorted(grouped.items())
            if parameters
        ]
        optim_cls = torch.optim.AdamW if optimizer_type == "adamw" else torch.optim.Adam
        self.optimizer = optim_cls(
            optimizer_groups,
            lr=optimizer_lr,
            weight_decay=optimizer_weight_decay,
        )
        self.optimizer_type = optimizer_type
        self.grad_clip_norm = float(training_cfg.get("grad_clip_norm", 0.0) or 0.0)
        if not math.isfinite(self.grad_clip_norm) or self.grad_clip_norm < 0.0:
            raise ValueError("offline_training.grad_clip_norm must be finite and non-negative")
        self.dataset_info["optimizer_type"] = optimizer_type
        self.dataset_info["optimizer_weight_decay"] = optimizer_weight_decay
        self.dataset_info["no_weight_decay_1d_and_norm"] = no_wd_1d_and_norm
        self.dataset_info["grad_clip_norm"] = self.grad_clip_norm
        self.dataset_info["optimizer_base_lr"] = optimizer_lr
        self.dataset_info["optimizer_lr_multipliers"] = dict(lr_multipliers)
        self.gradient_conflict_mode = str(
            training_cfg.get("gradient_conflict_mode", "none") or "none"
        ).strip().lower()
        if self.gradient_conflict_mode not in {
            "none",
            "pcgrad_opportunity",
            "pcgrad_decision",
        }:
            raise ValueError(
                "offline_training.gradient_conflict_mode must be one of "
                "none, pcgrad_opportunity, pcgrad_decision"
            )
        if self.spatial_only_forward and self.gradient_conflict_mode != "none":
            raise ValueError(
                "offline_training.spatial_only_forward requires "
                "gradient_conflict_mode=none"
            )
        self.gradient_accumulation_steps = int(
            training_cfg.get("gradient_accumulation_steps", 1)
        )
        if self.gradient_accumulation_steps <= 0:
            raise ValueError(
                "offline_training.gradient_accumulation_steps must be positive"
            )
        if (
            self.gradient_accumulation_steps > 1
            and self.gradient_conflict_mode != "none"
        ):
            raise ValueError(
                "gradient accumulation currently requires "
                "gradient_conflict_mode=none"
            )
        self.dataset_info["gradient_accumulation_steps"] = (
            self.gradient_accumulation_steps
        )
        lr_schedule = str(training_cfg.get("lr_schedule", "none") or "none").strip().lower()
        if lr_schedule not in {"none", "cosine"}:
            raise ValueError("offline_training.lr_schedule must be 'none' or 'cosine'")
        self.lr_schedule = lr_schedule
        self.lr_scheduler = None
        self.total_optimizer_steps = 0
        if lr_schedule == "cosine":
            total_epochs = max(1, int(training_cfg.get("epochs", 1) or 1))
            steps_per_epoch = max(1, math.ceil(len(self.train_loader) / max(1, self.gradient_accumulation_steps)))
            total_opt_steps = max(1, steps_per_epoch * total_epochs)
            warmup_epochs = max(0.0, float(training_cfg.get("lr_warmup_epochs", 0.5) or 0.0))
            warmup_steps = min(max(0, int(round(warmup_epochs * steps_per_epoch))), max(0, total_opt_steps - 1))
            min_ratio = float(training_cfg.get("lr_min_ratio", 0.05))
            if not (0.0 <= min_ratio <= 1.0):
                raise ValueError("offline_training.lr_min_ratio must lie in [0, 1]")

            def _cosine_with_warmup(step_idx: int) -> float:
                if warmup_steps > 0 and step_idx < warmup_steps:
                    return float(step_idx + 1) / float(warmup_steps)
                denom = max(1, total_opt_steps - warmup_steps)
                prog = min(1.0, max(0.0, float(step_idx - warmup_steps) / float(denom)))
                return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=_cosine_with_warmup)
            self.dataset_info["lr_schedule"] = "cosine"
            self.dataset_info["lr_total_opt_steps"] = total_opt_steps
            self.dataset_info["lr_warmup_steps"] = warmup_steps
            self.dataset_info["lr_min_ratio"] = min_ratio
        else:
            self.dataset_info["lr_schedule"] = "none"
        raw_decision_aux_norm_cap = training_cfg.get(
            "pcgrad_decision_max_aux_to_decision_norm"
        )
        self.pcgrad_decision_max_aux_to_decision_norm: Optional[float] = None
        if raw_decision_aux_norm_cap is not None:
            if self.gradient_conflict_mode != "pcgrad_decision":
                raise ValueError(
                    "pcgrad_decision_max_aux_to_decision_norm requires "
                    "gradient_conflict_mode=pcgrad_decision"
                )
            resolved_norm_cap = float(raw_decision_aux_norm_cap)
            if not math.isfinite(resolved_norm_cap) or resolved_norm_cap <= 0.0:
                raise ValueError(
                    "pcgrad_decision_max_aux_to_decision_norm must be "
                    "finite and positive"
                )
            self.pcgrad_decision_max_aux_to_decision_norm = resolved_norm_cap
        self.dataset_info["pcgrad_decision_max_aux_to_decision_norm"] = (
            self.pcgrad_decision_max_aux_to_decision_norm
        )
        self._weighted_opportunity_scale = float(
            self.criterion.lambda_aux
            * self.criterion.aux_loss.weights.get("opportunity", 0.0)
        )
        if self.gradient_conflict_mode == "pcgrad_opportunity" and self._weighted_opportunity_scale <= 0.0:
            raise ValueError(
                "pcgrad_opportunity requires positive loss.lambda_aux and loss.opportunity"
            )
        if (
            self.gradient_conflict_mode == "pcgrad_opportunity"
            and not self.model.is_aux_head_active("opportunity")
        ):
            raise ValueError(
                "pcgrad_opportunity requires model.active_aux_heads to include opportunity"
            )
        self._aux_supervised_cells: Dict[str, int] = {}
        self.loaded_aux_contract: Optional[Dict[str, Any]] = None
        self.inherited_aux_contract: Optional[Dict[str, Any]] = None
        self.parent_checkpoint_sha256: Optional[str] = None
        self._inherited_aux_heads: tuple[str, ...] = ()
        self._aux_deployable_baseline_heads: tuple[str, ...] = ()
        self._previous_current_stage_supervised_heads: tuple[str, ...] = ()
        self._previous_updated_parameter_heads: tuple[str, ...] = ()
        self._inherited_aux_head_hashes: Dict[str, Dict[str, Any]] = {}
        self._aux_head_initial_hashes = _aux_head_hashes(self.model)
        self.allow_new_head_prefixes = tuple(
            str(prefix)
            for prefix in training_cfg.get(
                "allow_new_head_prefixes",
                model_cfg.get("allow_new_head_prefixes", ()),
            )
        )
        self.allow_retired_source_keys = tuple(
            str(key)
            for key in training_cfg.get(
                "allow_retired_source_keys",
                model_cfg.get("allow_retired_source_keys", ()),
            )
        )
        if any(not key.strip() for key in self.allow_retired_source_keys):
            raise ValueError("allow_retired_source_keys cannot contain empty keys")
        if len(set(self.allow_retired_source_keys)) != len(
            self.allow_retired_source_keys
        ):
            raise ValueError("allow_retired_source_keys cannot contain duplicates")
        self.freeze_backbone_epochs = max(int(training_cfg.get("freeze_backbone_epochs", 0)), 0)
        self.warmup_trainable_prefixes = tuple(
            str(prefix) for prefix in training_cfg.get("warmup_trainable_prefixes", ())
        )
        self.include_initialized_checkpoint_in_selection = bool(
            training_cfg.get("include_initialized_checkpoint_in_selection", False)
        )
        if (
            training_cfg.get("semantic_residual_adapter_anchor_required", False)
            and not self.include_initialized_checkpoint_in_selection
        ):
            raise ValueError(
                "semantic residual adapter training requires "
                "offline_training.include_initialized_checkpoint_in_selection=true"
            )
        if (
            training_cfg.get(
                "semantic_world_attention_v3_anchor_required", False
            )
            and not self.include_initialized_checkpoint_in_selection
        ):
            raise ValueError(
                "semantic world-attention v3 training requires "
                "offline_training.include_initialized_checkpoint_in_selection=true"
            )
        if self.freeze_backbone_epochs > 0 and not self.warmup_trainable_prefixes:
            raise ValueError(
                "offline_training.freeze_backbone_epochs requires "
                "offline_training.warmup_trainable_prefixes"
            )
        if self.train_only_head_prefixes and self.freeze_backbone_epochs > 0:
            raise ValueError(
                "offline_training.train_only_head_prefixes cannot be combined with "
                "offline_training.freeze_backbone_epochs"
            )
        self._base_requires_grad = {
            name: bool(parameter.requires_grad) for name, parameter in self.model.named_parameters()
        }
        self._training_stage: Optional[str] = None
        self.initialization_info: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        self.start_epoch = 0
        self.best_metric: Optional[float] = None
        self.best_assignment_metric: Optional[float] = None
        self.best_prediction_metric: Optional[float] = None
        targets_cfg = self.config.get("targets") or {}
        self.selection_metric = str((targets_cfg.get("selection_metric", "total") or "total")).strip()
        self.selection_mode = _metric_direction(self.selection_metric, targets_cfg.get("selection_mode"))
        self.assignment_selection_metric = str((targets_cfg.get("assignment_selection_metric", "assignment_pair_acc") or "assignment_pair_acc")).strip()
        self.assignment_selection_mode = _metric_direction(
            self.assignment_selection_metric,
            targets_cfg.get("assignment_selection_mode"),
        )
        self.prediction_selection_metric = str((targets_cfg.get("prediction_selection_metric", self.selection_metric) or self.selection_metric)).strip()
        self.prediction_selection_mode = _metric_direction(
            self.prediction_selection_metric,
            targets_cfg.get("prediction_selection_mode"),
        )
        # Per-head best snapshots. The consequence heads bottom out at very
        # different epochs -- measured 2026-08-01 on a completed 20-epoch run,
        # Coverage was best at epoch 7 and then degraded 25% by epoch 20, while
        # Travel/Comm/Switch-travel kept improving to 16-18 -- so any single
        # stopping point ships at least one head well past its own optimum, and
        # that loss is pure scheduling waste rather than a capacity limit.
        # Keeping each head's own best weights costs megabytes (the four heads
        # are ~0.5M params total), unlike a full checkpoint per epoch.
        # Opt-in: absent config leaves every code path bit-identical.
        raw_per_head = training_cfg.get("per_head_best_metrics") or {}
        if not isinstance(raw_per_head, Mapping):
            raise ValueError(
                "offline_training.per_head_best_metrics must be a mapping of "
                "parameter-name prefix -> validation metric"
            )
        self.per_head_best_metrics = {
            str(prefix): str(metric) for prefix, metric in raw_per_head.items()
        }
        self.per_head_best_modes = {
            prefix: _metric_direction(metric, None)
            for prefix, metric in self.per_head_best_metrics.items()
        }
        self.per_head_best_value: Dict[str, float] = {}
        self.per_head_best_epoch: Dict[str, int] = {}
        self.per_head_best_state: Dict[str, Dict[str, torch.Tensor]] = {}
        # Freeze-on-plateau: stop training a head once its own metric stops
        # improving, and let the others keep going. This is the honest way to
        # give each head its own stopping point. Splicing per-head best epochs
        # together after the fact would also put every head at its own optimum,
        # but the heads are NOT independent in effect -- the Coverage head's
        # output flows through discovery_score_fusion into score_head, so a
        # spliced model's decision path is a combination that never existed
        # during training and was never validated. Freezing keeps a single real
        # trajectory in which the interactions are present throughout.
        # 0 disables (default), leaving every path bit-identical.
        self.per_head_freeze_patience = int(
            training_cfg.get("per_head_freeze_patience", 0) or 0
        )
        if self.per_head_freeze_patience and not self.per_head_best_metrics:
            raise ValueError(
                "offline_training.per_head_freeze_patience requires "
                "per_head_best_metrics to say which metric gates which head"
            )
        self.per_head_stale: Dict[str, int] = {}
        self.per_head_frozen: set = set()
        semantic_early_cfg = training_cfg.get("semantic_early_stopping") or {}
        if not isinstance(semantic_early_cfg, Mapping):
            raise ValueError(
                "offline_training.semantic_early_stopping must be a mapping"
            )
        semantic_early_enabled = semantic_early_cfg.get("enabled", False)
        if not isinstance(semantic_early_enabled, bool):
            raise ValueError(
                "offline_training.semantic_early_stopping.enabled must be boolean"
            )
        self.semantic_early_stopping_enabled = semantic_early_enabled
        self.semantic_selection_metric = str(
            semantic_early_cfg.get(
                "metric",
                targets_cfg.get(
                    "semantic_selection_metric",
                    "spatial_semantic_multinomial_nll",
                ),
            )
            or "spatial_semantic_multinomial_nll"
        ).strip()
        configured_semantic_mode = semantic_early_cfg.get(
            "mode", targets_cfg.get("semantic_selection_mode", "min")
        )
        self.semantic_selection_mode = _metric_direction(
            self.semantic_selection_metric, configured_semantic_mode
        )
        self.semantic_early_stopping_patience = int(
            semantic_early_cfg.get("patience", 5)
        )
        self.semantic_early_stopping_min_delta = float(
            semantic_early_cfg.get("min_delta", 0.0)
        )
        self.semantic_early_stopping_min_epochs = int(
            semantic_early_cfg.get("min_epochs", 1)
        )
        if self.semantic_early_stopping_enabled:
            requested_mode = str(configured_semantic_mode or "").strip().lower()
            if requested_mode not in {"min", "max"}:
                raise ValueError(
                    "semantic early-stopping mode must be 'min' or 'max'"
                )
            if self.semantic_early_stopping_patience <= 0:
                raise ValueError(
                    "semantic early-stopping patience must be positive"
                )
            if self.semantic_early_stopping_min_epochs <= 0:
                raise ValueError(
                    "semantic early-stopping min_epochs must be positive"
                )
            if (
                not math.isfinite(self.semantic_early_stopping_min_delta)
                or self.semantic_early_stopping_min_delta < 0.0
            ):
                raise ValueError(
                    "semantic early-stopping min_delta must be finite and non-negative"
                )
            if self.val_loader is None:
                raise ValueError(
                    "semantic early stopping requires a non-empty validation split"
                )
        self.best_semantic_metric: Optional[float] = None
        self.semantic_early_stopping_bad_epochs = 0
        self.semantic_early_stopping_stopped = False
        self.semantic_early_stopping_stopped_epoch: Optional[int] = None
        self.semantic_early_stopping_stop_reason: Optional[str] = None
        if self.semantic_early_stopping_enabled:
            self.dataset_info["semantic_early_stopping"] = {
                "enabled": True,
                "metric": self.semantic_selection_metric,
                "mode": self.semantic_selection_mode,
                "patience": self.semantic_early_stopping_patience,
                "min_delta": self.semantic_early_stopping_min_delta,
                "min_epochs": self.semantic_early_stopping_min_epochs,
            }
        self.metric_logger = (
            JsonlMetricLogger(Path(metrics_path), dashboard_url=dashboard_url, run_dir=run_dir)
            if metrics_path
            else None
        )
        # v12 (camera evidence + hazard head): None for v11 configs -> nothing below changes.
        from graph_scorer.training import v12_camera as _v12c
        self._v12 = _v12c.resolve_v12_training(self.config)
        if self._v12 is not None:
            if self._v12["camera_enabled"] != (getattr(self.model, "camera_evidence_v12", None) is not None):
                raise RuntimeError("v12 config/model mismatch: camera_evidence_v12 module construction")
            _v12c.apply_runtime(self.model, self._v12)
            _mod = getattr(self.model, "camera_evidence_v12", None)
            logger.info("[v12] training switches %s model_runtime=%s",
                        {k: v for k, v in self._v12.items() if k != "_source"},
                        None if _mod is None else _mod.runtime_settings())

    def _to_device_targets(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if bool(getattr(self, "spatial_only_forward", False)):
            valid_mask = sample.get("label_mask", sample.get("valid_mask"))
            if valid_mask is None:
                raise KeyError(
                    "Missing required target key: valid_mask/label_mask"
                )
            return {
                "valid_mask": torch.as_tensor(
                    valid_mask, device=self.device, dtype=torch.bool
                ),
                "rule_score": None,
                "target_name": None,
                "teacher_scores": None,
                "teacher_assignment": None,
                "aux_labels": {},
                "spatial_completion_targets": sample.get(
                    "spatial_completion_targets"
                ),
            }
        if not getattr(self, "_selective_aux_contract", False):
            return self._to_device_targets_legacy(sample)
        return self._to_device_targets_selective(sample)

    def _joint_decision_targets(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Move corrected O3b decision tensors while keeping pair masks separate."""

        if sample.get("teacher_label_exact_or_sampled") != "exact":
            return {}
        matrix_kind, selected_scores, selected_mask = _selected_joint_matrix(
            sample, self.config
        )
        teacher_scores = selected_scores.to(device=self.device)
        score_valid = selected_mask.to(device=self.device)
        teacher_global_scale = float(
            getattr(self.criterion, "teacher_global_scale", 1.0)
        )
        if not torch.isfinite(torch.tensor(teacher_global_scale)) or teacher_global_scale <= 0.0:
            raise ValueError("teacher_global_scale must be finite and positive")
        rank_pair_indices = torch.as_tensor(
            sample["rank_pair_indices"], device=self.device, dtype=torch.long
        )
        rank_pair_mask = torch.as_tensor(
            sample["rank_pair_mask"], device=self.device, dtype=torch.bool
        )
        if rank_pair_indices.shape[0] > 0:
            rank_rows, rank_left, rank_right = rank_pair_indices.unbind(dim=1)
            in_range = (
                (rank_rows >= 0)
                & (rank_rows < score_valid.shape[0])
                & (rank_left >= 0)
                & (rank_left < score_valid.shape[1])
                & (rank_right >= 0)
                & (rank_right < score_valid.shape[1])
            )
            rank_pair_indices = rank_pair_indices[in_range]
            rank_pair_mask = rank_pair_mask[in_range]
            rank_noise_halfwidth = torch.as_tensor(
                sample["rank_noise_halfwidth"],
                device=self.device,
                dtype=torch.float32,
            )[in_range]
            rank_rows, rank_left, rank_right = rank_pair_indices.unbind(dim=1)
            rank_pair_mask = (
                rank_pair_mask
                & score_valid[rank_rows, rank_left]
                & score_valid[rank_rows, rank_right]
            )
        else:
            rank_noise_halfwidth = torch.as_tensor(
                sample["rank_noise_halfwidth"],
                device=self.device,
                dtype=torch.float32,
            )
        return {
            "teacher_scores": teacher_scores,
            "teacher_assignment": torch.as_tensor(
                sample["canonical_best_assignment"],
                device=self.device,
                dtype=torch.long,
            ),
            "score_valid_mask": score_valid,
            "pair_label_mask": torch.as_tensor(
                sample["pair_label_mask"],
                device=self.device,
                dtype=torch.bool,
            ),
            "rank_pair_indices": rank_pair_indices,
            "rank_noise_halfwidth": rank_noise_halfwidth / teacher_global_scale,
            "rank_pair_mask": rank_pair_mask,
            "structured_row_weights": (
                None
                if sample.get("structured_row_weights") is None
                else torch.as_tensor(
                    sample["structured_row_weights"],
                    device=self.device,
                    dtype=torch.float32,
                )
            ),
            "joint_matrix_target": matrix_kind,
        }

    def _to_device_targets_selective(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        valid_mask = sample.get("label_mask", sample.get("valid_mask"))
        if valid_mask is None:
            raise KeyError("Missing required target key: valid_mask/label_mask")
        valid_mask = torch.as_tensor(valid_mask, device=self.device, dtype=torch.bool)
        active = set(self.model.active_aux_heads)
        aux_labels: Dict[str, Any] = {}
        target_name: Optional[str] = None

        if "event" in active:
            aux_labels["has_exploration_event"] = resolve_event_label(
                sample, self.config.get("targets")
            ).to(self.device)

        if "opportunity" in active:
            target_name = _resolve_opportunity_target_name(sample, self.config.get("targets"))
            opportunity_target = torch.as_tensor(
                sample[target_name], device=self.device, dtype=torch.float32
            )
            aux_labels["delta_frontier_opportunity"] = _transform_opportunity_target(
                opportunity_target, self.config.get("loss")
            )
            opportunity_mask = sample.get(f"{target_name}_mask")
            aux_labels["delta_frontier_opportunity_mask"] = (
                None
                if opportunity_mask is None
                else torch.as_tensor(opportunity_mask, device=self.device, dtype=torch.bool)
            )
            discovery_counts = sample.get("gain_discovery_patch_counts")
            if discovery_counts is not None:
                source_patch = sample["gain_path_patch"]
                pair_mask_value = sample["gain_discovery_patch_mask"]
                if self.scorer_ablation.disable_memory:
                    (
                        discovery_counts,
                        pair_mask_value,
                        _,
                    ) = memoryless_gain_discovery_target_view(
                        discovery_counts,
                        source_patch=source_patch,
                        pair_mask=pair_mask_value,
                        total_opened=sample[
                            "gain_discovery_patch_total_opened"
                        ],
                    )
                    source_patch = memoryless_gain_patch_view(source_patch)
                patch = torch.as_tensor(
                    source_patch,
                    device=self.device,
                    dtype=torch.float32,
                )
                provenance = (sample.get("meta") or {}).get(
                    "gain_path_patch_provenance"
                ) or {}
                pooling_scale = int(provenance.get("pooling_scale", 0) or 0)
                if pooling_scale <= 0:
                    raise ValueError(
                        "gain discovery patch requires positive pooling_scale"
                    )
                capacity = float(pooling_scale**2)
                eligible_counts = torch.round(
                    patch[..., 3, :, :] * capacity / 255.0
                )
                native_resolution_m = float(
                    provenance.get("native_resolution_m", 0.0) or 0.0
                )
                if (
                    not math.isfinite(native_resolution_m)
                    or native_resolution_m <= 0.0
                ):
                    raise ValueError(
                        "gain discovery patch requires positive native_resolution_m"
                    )
                # This is a decision-input quantity, not an outcome label.  It
                # lets the loss supervise discovery *fraction* without giving
                # the model any branch-after information.
                patch_eligible_area_m2 = eligible_counts.sum(dim=(-2, -1)) * (
                    native_resolution_m**2
                )
                physical_upper_enabled = bool(
                    (self.config.get("model") or {}).get(
                        "opportunity_physical_upper_bound_enabled", False
                    )
                )
                if physical_upper_enabled:
                    physical_upper = sample.get(
                        "gain_physical_upper_bound_m2"
                    )
                    physical_valid = sample.get("gain_patch_input_valid")
                    if physical_upper is None or physical_valid is None:
                        raise ValueError(
                            "opportunity_physical_upper_bound_enabled requires "
                            "gain_physical_upper_bound_m2 and gain_patch_input_valid"
                        )
                    physical_upper = torch.as_tensor(
                        physical_upper,
                        device=self.device,
                        dtype=torch.float32,
                    )
                    physical_valid = torch.as_tensor(
                        physical_valid, device=self.device, dtype=torch.bool
                    )
                    if tuple(physical_upper.shape) != tuple(valid_mask.shape):
                        raise ValueError(
                            "gain_physical_upper_bound_m2 must match [N,M] labels"
                        )
                    if tuple(physical_valid.shape) != tuple(valid_mask.shape):
                        raise ValueError(
                            "gain_patch_input_valid must match [N,M] labels"
                        )
                    if not bool(torch.isfinite(physical_upper).all()) or bool(
                        (physical_upper < 0.0).any()
                    ):
                        raise ValueError(
                            "gain_physical_upper_bound_m2 must be finite/non-negative"
                        )
                    # Valid patch rows retain the exact raster capacity; only
                    # invalid-anchor rows use the full decision-time pocket
                    # upper bound.  This keeps dense pixel supervision masked
                    # while making scalar fraction supervision representable.
                    scalar_eligible_area_m2 = torch.where(
                        physical_valid,
                        patch_eligible_area_m2,
                        physical_upper,
                    )
                else:
                    scalar_eligible_area_m2 = patch_eligible_area_m2
                aux_labels[
                    "delta_frontier_opportunity_eligible_area_m2"
                ] = scalar_eligible_area_m2
                discovery_counts = torch.as_tensor(
                    discovery_counts,
                    device=self.device,
                    dtype=torch.float32,
                )
                if bool((discovery_counts > eligible_counts + 1.0e-5).any()):
                    raise ValueError(
                        "gain discovery labels exceed decision-time pocket capacity"
                    )
                pair_mask = torch.as_tensor(
                    pair_mask_value,
                    device=self.device,
                    dtype=torch.bool,
                )
                pixel_mask = pair_mask.unsqueeze(-1).unsqueeze(-1) & (
                    eligible_counts > 0.0
                )
                target_probability = torch.where(
                    eligible_counts > 0.0,
                    discovery_counts / eligible_counts.clamp_min(1.0),
                    torch.zeros_like(discovery_counts),
                ).clamp(0.0, 1.0)
                aux_labels["gain_discovery_patch_probability"] = target_probability
                aux_labels["gain_discovery_patch_pixel_mask"] = pixel_mask
                aux_labels["gain_discovery_patch_weight"] = (
                    eligible_counts / capacity
                )

        if "valid" in active:
            if "target_region_outcome" not in sample:
                raise KeyError("active valid head requires target_region_outcome")
            outcome = torch.as_tensor(
                sample["target_region_outcome"], device=self.device, dtype=torch.long
            )
            aux_labels["target_frontier_valid_t1"] = (outcome == 0).to(dtype=torch.float32)

        resource_labels = sample.get("resource_labels") or {}
        if "energy" in active:
            try:
                energy = _resolve_energy_target(sample, self.config.get("targets"))
            except KeyError:
                energy = None
            aux_labels["energy_used_wh"] = (
                None
                if energy is None
                else torch.as_tensor(energy, device=self.device, dtype=torch.float32)
            )
        if "compute" in active:
            compute = resource_labels.get("compute_cost")
            aux_labels["compute_delay_ms"] = (
                None
                if compute is None
                else torch.as_tensor(compute, device=self.device, dtype=torch.float32)
            )
        if "comm" in active or "comm_residual" in active:
            comm_labels = sample.get("comm_labels") or {}
            comm_supervision = None
            if "comm_residual" in active and getattr(
                self,
                "communication_risk_target_mode",
                "legacy_endpoint",
            ) == COMM_RISK_K_STEP_MODE:
                comm_supervision = resolve_communication_risk_supervision(
                    sample,
                    mode=COMM_RISK_K_STEP_MODE,
                    source=str(sample.get("meta", {}).get("source", "<sample>")),
                )
                comm = comm_supervision.risk
            else:
                comm = comm_labels.get("comm_risk")
            aux_labels["comm_risk"] = (
                None
                if comm is None
                else torch.as_tensor(comm, device=self.device, dtype=torch.float32)
            )
            if "comm_residual" in active:
                comm_rule = (
                    comm_supervision.rule_risk
                    if comm_supervision is not None
                    else comm_labels.get("comm_rule_risk")
                )
                aux_labels["comm_rule_risk"] = (
                    None
                    if comm_rule is None
                    else torch.as_tensor(
                        comm_rule,
                        device=self.device,
                        dtype=torch.float32,
                    )
                )
                if comm_supervision is not None:
                    aux_labels["comm_risk_mask"] = comm_supervision.measured_mask.to(
                        self.device, dtype=torch.bool
                    )
        if "before_arrival_margin" in active:
            before = sample.get("better_frontier_before_arrival_margin_k")
            aux_labels["better_frontier_before_arrival_margin_k"] = (
                None
                if before is None
                else torch.as_tensor(before, device=self.device, dtype=torch.float32)
            )
        if "after_arrival" in active:
            after = sample.get("better_frontier_after_arrival_margin_k")
            if after is None:
                aux_labels.update(
                    {
                        "after_arrival_better_found_k": None,
                        "after_arrival_better_bucket_k": None,
                        "better_frontier_after_arrival_margin_k": None,
                    }
                )
            else:
                after = torch.as_tensor(after, device=self.device, dtype=torch.float32)
                aux_labels["after_arrival_better_found_k"] = (after > 1.0e-6).to(dtype=torch.float32)
                aux_labels["after_arrival_better_bucket_k"] = _after_arrival_bucket_indices(after)
                aux_labels["better_frontier_after_arrival_margin_k"] = (
                    after / _after_arrival_margin_scale(self.config)
                )
        if "switch" in active:
            switch_labels = sample.get("switch_regret_labels") or {}
            switch_regret = switch_labels.get("switch_regret_ij")
            aux_labels["switch_regret"] = (
                None
                if switch_regret is None
                else torch.as_tensor(switch_regret, device=self.device, dtype=torch.float32)
            )
            switch_mask = sample.get("switch_regret_mask")
            aux_labels["switch_regret_mask"] = (
                None
                if switch_mask is None
                else torch.as_tensor(switch_mask, device=self.device, dtype=torch.bool)
            )
            switch_risk = sample.get("switch_risk_ij")
            aux_labels["switch_risk"] = (
                None
                if switch_risk is None
                else torch.as_tensor(switch_risk, device=self.device, dtype=torch.float32)
            )
        if "switch_advantage" in active:
            raw_advantage, advantage_mask = derive_switch_advantage_target(sample)
            scale = switch_advantage_scale(self.config)
            aux_labels["switch_advantage"] = (
                raw_advantage.to(self.device, dtype=torch.float32) / scale
            )
            aux_labels["switch_advantage_mask"] = advantage_mask.to(
                self.device, dtype=torch.bool
            )
        if "physical_switch" in active:
            physical_labels, physical_mask = derive_physical_switch_outcomes(sample)
            aux_labels["physical_switch_deltas"] = stack_physical_switch_components(
                physical_labels
            ).to(self.device, dtype=torch.float32)
            aux_labels["physical_switch_risk"] = derive_physical_switch_risk(
                physical_labels,
                self.config,
            ).to(self.device, dtype=torch.float32)
            aux_labels["physical_switch_mask"] = physical_mask.to(
                self.device, dtype=torch.bool
            )
            aux_labels["physical_switch_required_mask"] = torch.as_tensor(
                physical_labels["switch_required_ij"],
                device=self.device,
                dtype=torch.bool,
            )
            aux_labels["physical_switch_same_as_locked"] = torch.as_tensor(
                physical_labels["same_as_locked_target_ij"],
                device=self.device,
                dtype=torch.bool,
            )
        if "path_length" in active or "travel_cost_residual" in active:
            travel_supervision = None
            if "travel_cost_residual" in active and getattr(
                self,
                "travel_cost_target_mode",
                "legacy_fixed_horizon",
            ) == TRAVEL_COST_OVERHEAD_MODE:
                travel_supervision = resolve_travel_cost_supervision(
                    sample,
                    mode=TRAVEL_COST_OVERHEAD_MODE,
                    source=str(sample.get("meta", {}).get("source", "<sample>")),
                )
                path_length = travel_supervision.executed_cost_m
            else:
                path_length = sample.get("future_executed_path_length")
            aux_labels["future_executed_path_length"] = (
                None
                if path_length is None
                else torch.as_tensor(path_length, device=self.device, dtype=torch.float32)
            )
            if "travel_cost_residual" in active:
                if travel_supervision is None:
                    _, measured = truncated_belief_astar_cost(sample)
                else:
                    measured = travel_supervision.measured_mask
                    if travel_supervision.residual_target_m is None:
                        raise ValueError(
                            "executed_cost_residual_v1 resolver returned no residual target"
                        )
                    aux_labels["travel_cost_residual_target_m"] = (
                        travel_supervision.residual_target_m.to(
                            self.device, dtype=torch.float32
                        )
                    )
                aux_labels["future_executed_path_length_mask"] = measured.to(
                    self.device,
                    dtype=torch.bool,
                )
        if "remaining" in active:
            aux_labels["remaining_distance"] = self._remaining_distance_label(sample)

        teacher_scores = sample.get("teacher_scores")
        teacher_assignment = sample.get("teacher_assignment")
        if teacher_scores is not None:
            (
                teacher_scores,
                teacher_assignment,
                _,
            ) = resolve_four_consequence_teacher_targets(sample, self.config)
            teacher_scores = teacher_scores.to(
                device=self.device, dtype=torch.float32
            )
            teacher_assignment = teacher_assignment.to(
                device=self.device, dtype=torch.long
            )
        # Best-response joint teacher (mixed team sizes).  Opt-in via BR_TEACHER=1:
        # evaluated cells get the row-normalised conditional value in [-scale, 0],
        # valid-but-unevaluated cells a finite floor below every evaluated cell, and
        # the assignment is the converged best-response joint action.  Masks and the
        # model's decision support are unchanged.
        import os as _br_os
        # v11: field prefix (BR_FIELD_PREFIX=br|br2) and optional RL share (DUAL_RL_W); defaults
        # reproduce the v10 block exactly (graph_scorer/training/dual_teacher_v11.py).
        from graph_scorer.training import dual_teacher_v11 as _dt11
        _pref = _dt11.br_prefix()
        if _br_os.environ.get("BR_TEACHER") == "1" and sample.get(f"{_pref}_teacher_scores") is not None:
            _scale = float(_br_os.environ.get("BR_SCORE_SCALE", "4.0"))
            _t, _a, _ = _dt11.dual_teacher_targets(sample, valid_mask, scale=_scale, prefix=_pref)
            teacher_scores = _t.to(self.device)
            teacher_assignment = _a.to(self.device)
        consequence_teacher_contributions = None
        if bool(
            (self.config.get("model") or {}).get(
                "consequence_conditioned_score_head_enabled", False
            )
        ):
            consequence_teacher_contributions = {
                name: value.to(self.device, dtype=torch.float32)
                for name, value in teacher_consequence_contributions(
                    sample, self.config
                ).items()
            }
        rule_graph = sample["graph_data"].to(self.device)
        result = {
            "valid_mask": valid_mask,
            "rule_score": compute_rule_score(rule_graph, valid_mask=valid_mask).to(self.device),
            "target_name": target_name,
            "teacher_scores": teacher_scores,
            "teacher_assignment": teacher_assignment,
            "teacher_consequence_contributions": (
                consequence_teacher_contributions
            ),
            "aux_labels": aux_labels,
            "spatial_completion_targets": sample.get(
                "spatial_completion_targets"
            ),
        }
        if sample.get("score_valid_mask") is not None:
            result["score_valid_mask"] = torch.as_tensor(
                sample["score_valid_mask"],
                device=self.device,
                dtype=torch.bool,
            )
        result.update(self._joint_decision_targets(sample))
        return result

    def _to_device_targets_legacy(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        valid_mask = sample.get("label_mask", sample.get("valid_mask"))
        if valid_mask is None:
            raise KeyError("Missing required target key: valid_mask/label_mask")
        if not isinstance(valid_mask, torch.Tensor):
            valid_mask = torch.as_tensor(valid_mask)
        valid_mask = valid_mask.to(self.device, dtype=torch.bool)

        opportunity_target = _resolve_opportunity_target(sample, self.config.get("targets"))
        # Domain guard: the "auto" preference order picks SIGNED targets
        # (frontier delta ratio / delta) first, but hurdle-mode's main output
        # is sigmoid(has)*positive >= 0 and its has-gain split treats negative
        # labels as "no gain" -- the negative half of the target is
        # unrepresentable and the head collapses toward the mean. Warn once.
        if not getattr(self, "_opportunity_domain_warned", False):
            resolved_name = _resolve_opportunity_target_name(sample, self.config.get("targets"))
            mode = getattr(getattr(self.criterion, "aux_loss", None), "opportunity_mode", "hurdle")
            signed_targets = {
                "future_frontier_cluster_count_delta_ratio",
                "future_frontier_cluster_count_delta",
            }
            if resolved_name in signed_targets and mode != "signed_regression":
                logger.warning(
                    "opportunity target '%s' is SIGNED but loss.opportunity_mode='%s' "
                    "(non-negative output domain); negative labels are unlearnable. "
                    "Set loss.opportunity_mode: signed_regression or pick a non-negative "
                    "targets.opportunity_target.",
                    resolved_name,
                    mode,
                )
            self._opportunity_domain_warned = True
        if not isinstance(opportunity_target, torch.Tensor):
            opportunity_target = torch.as_tensor(opportunity_target)
        opportunity_target = opportunity_target.to(self.device, dtype=torch.float32)
        opportunity_target = _transform_opportunity_target(opportunity_target, self.config.get("loss"))
        # Targets measured per-cell (e.g. target_local_unknown_to_known_gain)
        # carry a companion <name>_mask; unmeasured cells must be excluded from
        # the opportunity loss, not trained as zeros.
        opportunity_mask = sample.get(
            f"{_resolve_opportunity_target_name(sample, self.config.get('targets'))}_mask"
        )
        if opportunity_mask is not None:
            if not isinstance(opportunity_mask, torch.Tensor):
                opportunity_mask = torch.as_tensor(opportunity_mask)
            opportunity_mask = opportunity_mask.to(self.device, dtype=torch.bool)
        future_gain = sample["future_coverage_gain"]
        if not isinstance(future_gain, torch.Tensor):
            future_gain = torch.as_tensor(future_gain)
        future_gain = future_gain.to(self.device, dtype=torch.float32)

        outcome = sample["target_region_outcome"]
        if not isinstance(outcome, torch.Tensor):
            outcome = torch.as_tensor(outcome)
        outcome = outcome.to(self.device, dtype=torch.long)

        resource_labels = sample.get("resource_labels") or {}
        comm_labels = sample.get("comm_labels") or {}
        try:
            battery = _resolve_energy_target(sample, self.config.get("targets"))
        except KeyError:
            # Not measured for this sample (e.g. team-choice data): pass None so
            # the loss skips the head with a warning instead of training on zeros.
            battery = None
        compute = resource_labels.get("compute_cost")
        comm_risk = comm_labels.get("comm_risk")

        if battery is not None and not isinstance(battery, torch.Tensor):
            battery = torch.as_tensor(battery)
        if compute is not None and not isinstance(compute, torch.Tensor):
            compute = torch.as_tensor(compute)
        if comm_risk is not None and not isinstance(comm_risk, torch.Tensor):
            comm_risk = torch.as_tensor(comm_risk)

        target_name = _resolve_opportunity_target_name(sample, self.config.get("targets"))
        rule_graph = sample["graph_data"].to(self.device)

        teacher_scores = sample.get("teacher_scores")
        if teacher_scores is not None:
            if not isinstance(teacher_scores, torch.Tensor):
                teacher_scores = torch.as_tensor(teacher_scores)
            teacher_scores = teacher_scores.to(self.device, dtype=torch.float32)
        teacher_assignment = sample.get("teacher_assignment")
        if teacher_assignment is not None:
            if not isinstance(teacher_assignment, torch.Tensor):
                teacher_assignment = torch.as_tensor(teacher_assignment)
            teacher_assignment = teacher_assignment.to(self.device, dtype=torch.long)

        before_arrival_margin = torch.as_tensor(
            sample.get("better_frontier_before_arrival_margin_k", torch.zeros_like(future_gain)),
            device=self.device,
            dtype=torch.float32,
        )
        after_arrival_margin = torch.as_tensor(
            sample.get("better_frontier_after_arrival_margin_k", torch.zeros_like(future_gain)),
            device=self.device,
            dtype=torch.float32,
        )
        after_arrival_found = (after_arrival_margin > 1.0e-6).to(self.device, dtype=torch.float32)
        after_arrival_bucket = _after_arrival_bucket_indices(after_arrival_margin).to(self.device)
        after_arrival_scale = _after_arrival_margin_scale(self.config)
        after_arrival_margin = after_arrival_margin / after_arrival_scale

        switch_regret_labels = sample.get("switch_regret_labels") or {}
        switch_regret_target = switch_regret_labels.get("switch_regret_ij")
        if switch_regret_target is not None:
            switch_regret_target = torch.as_tensor(
                switch_regret_target, device=self.device, dtype=torch.float32
            )
            switch_regret_mask = sample.get("switch_regret_mask")
            if switch_regret_mask is not None:
                switch_regret_mask = torch.as_tensor(switch_regret_mask, device=self.device).to(dtype=torch.bool)
        else:
            switch_regret_target = None
            switch_regret_mask = None

        # DEPRECATED: legacy coarse switch_risk_ij marks every non-locked
        # candidate as risk, so it cannot separate bad switches from necessary
        # ones (v52 verdict: rollout-negative). Kept readable for backward
        # compat only -- do not wire it into the main loss in new recipes;
        # supervise switching via switch_regret labels instead.
        switch_risk_target = sample.get("switch_risk_ij")
        if switch_risk_target is not None:
            switch_risk_target = torch.as_tensor(
                switch_risk_target, device=self.device, dtype=torch.float32
            )

        result = {
            "valid_mask": valid_mask,
            "rule_score": compute_rule_score(rule_graph, valid_mask=valid_mask).to(self.device),
            "target_name": target_name,
            "teacher_scores": teacher_scores,
            "teacher_assignment": teacher_assignment,
            "aux_labels": {
                "has_exploration_event": resolve_event_label(sample, self.config.get("targets")).to(self.device),
                "delta_frontier_opportunity": opportunity_target,
                "delta_frontier_opportunity_mask": opportunity_mask,
                "target_frontier_valid_t1": (outcome == 0).to(self.device, dtype=torch.float32),
                "energy_used_wh": None if battery is None else battery.to(self.device, dtype=torch.float32),
                "compute_delay_ms": None if compute is None else compute.to(self.device, dtype=torch.float32),
                "comm_risk": None if comm_risk is None else comm_risk.to(self.device, dtype=torch.float32),
                "better_frontier_before_arrival_margin_k": before_arrival_margin,
                "after_arrival_better_found_k": after_arrival_found,
                "after_arrival_better_bucket_k": after_arrival_bucket,
                "better_frontier_after_arrival_margin_k": after_arrival_margin,
                "switch_regret": switch_regret_target,
                "switch_regret_mask": switch_regret_mask,
                "switch_risk": switch_risk_target,
                "future_executed_path_length": self._move_to_device(sample.get("future_executed_path_length", torch.zeros_like(future_gain))),
                "remaining_distance": self._remaining_distance_label(sample),
            },
            "spatial_completion_targets": sample.get(
                "spatial_completion_targets"
            ),
        }
        if sample.get("score_valid_mask") is not None:
            result["score_valid_mask"] = torch.as_tensor(
                sample["score_valid_mask"],
                device=self.device,
                dtype=torch.bool,
            )
        result.update(self._joint_decision_targets(sample))
        return result

    def _remaining_distance_label(self, sample: Dict[str, Any]) -> Optional[torch.Tensor]:
        """Scaled remaining-distance label; None (not fake zeros) when absent.

        Applies config target_scales.remaining_distance so the raw-meter label
        does not dominate the O(1) losses at nonzero head weight.
        """
        label = sample.get("remaining_distance")
        if label is None:
            return None
        label = self._move_to_device(label)
        if not isinstance(label, torch.Tensor):
            return label
        scales = (self.config.get("target_scales") or {})
        try:
            scale = float(scales.get("remaining_distance", 1.0))
        except Exception:
            scale = 1.0
        return label / scale if abs(scale) > 1.0e-8 else label

    def _move_to_device(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.to(self.device)
        if isinstance(value, dict):
            return {key: self._move_to_device(val) for key, val in value.items()}
        if isinstance(value, (list, tuple)):
            try:
                tensor = torch.as_tensor(value)
            except Exception:
                tensor = None
            else:
                return tensor.to(self.device)
            moved = [self._move_to_device(item) for item in value]
            return tuple(moved) if isinstance(value, tuple) else moved
        if hasattr(value, "__array__"):
            try:
                return torch.as_tensor(value).to(self.device)
            except Exception:
                return value
        return value

    def _record_aux_supervision(
        self,
        aux_labels: Dict[str, Any],
        valid_mask: torch.Tensor,
    ) -> None:
        if float(getattr(self.criterion, "lambda_aux", 0.0)) <= 0.0:
            return
        weights = getattr(getattr(self.criterion, "aux_loss", None), "weights", {})
        active = set(getattr(self.model, "active_aux_heads", tuple(AUX_HEAD_SPECS)))
        for head in active:
            if not any(float(weights.get(key, 0.0)) > 0.0 for key in _AUX_HEAD_WEIGHT_KEYS[head]):
                continue
            if head == "physical_switch":
                measured = aux_labels.get("physical_switch_mask")
                deltas = aux_labels.get("physical_switch_deltas")
                if isinstance(measured, torch.Tensor) and isinstance(
                    deltas, torch.Tensor
                ):
                    mask = valid_mask.to(
                        device=measured.device, dtype=torch.bool
                    ) & measured.to(dtype=torch.bool)
                    finite = torch.isfinite(deltas).all(dim=-1)
                    count = int((mask & finite).sum().item())
                    self._aux_supervised_cells[head] = (
                        self._aux_supervised_cells.get(head, 0) + count
                    )
                continue
            counts = []
            for label_key in _AUX_HEAD_LABEL_KEYS[head]:
                label = aux_labels.get(label_key)
                if not isinstance(label, torch.Tensor):
                    continue
                mask = valid_mask.to(device=label.device, dtype=torch.bool)
                if head == "opportunity":
                    measured = aux_labels.get("delta_frontier_opportunity_mask")
                    if measured is not None:
                        mask = mask & measured.to(device=label.device, dtype=torch.bool)
                elif head == "switch" and label_key == "switch_regret":
                    measured = aux_labels.get("switch_regret_mask")
                    if measured is not None:
                        mask = mask & measured.to(device=label.device, dtype=torch.bool)
                elif head == "switch_advantage":
                    measured = aux_labels.get("switch_advantage_mask")
                    if measured is not None:
                        mask = mask & measured.to(device=label.device, dtype=torch.bool)
                elif head == "travel_cost_residual":
                    measured = aux_labels.get("future_executed_path_length_mask")
                    if measured is not None:
                        mask = mask & measured.to(device=label.device, dtype=torch.bool)
                if label.dtype.is_floating_point:
                    mask = mask & torch.isfinite(label)
                counts.append(int(mask.sum().item()))
            if counts:
                self._aux_supervised_cells[head] = self._aux_supervised_cells.get(head, 0) + max(counts)

    def _build_aux_contract(
        self,
        *,
        state_dict: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        config = getattr(self, "config", {}) or {}
        model = getattr(self, "model", None)
        active = list(getattr(model, "active_aux_heads", tuple(AUX_HEAD_SPECS)))
        counts = getattr(self, "_aux_supervised_cells", {})
        base_contract: Dict[str, Any] = {}
        inherited_contract = getattr(self, "inherited_aux_contract", None)
        loaded_contract = getattr(self, "loaded_aux_contract", None)
        if isinstance(inherited_contract, Mapping):
            base_contract.update(dict(inherited_contract))
        if isinstance(loaded_contract, Mapping):
            base_contract.update(dict(loaded_contract))

        inherited = _ordered_aux_head_subset(
            active,
            getattr(
                self,
                "_inherited_aux_heads",
                base_contract.get("inherited_heads", ()),
            ),
        )
        baseline_deployable = tuple(
            getattr(self, "_aux_deployable_baseline_heads", ())
        )
        if not baseline_deployable and base_contract:
            baseline_deployable = _parent_deployable_aux_heads(base_contract)
        previous_supervised = tuple(
            getattr(self, "_previous_current_stage_supervised_heads", ())
        )
        current_stage_supervised = _ordered_aux_head_subset(
            active,
            tuple(previous_supervised)
            + tuple(
                head for head in active if int(counts.get(head, 0)) > 0
            ),
        )
        deployable = _ordered_aux_head_subset(
            active, tuple(baseline_deployable) + tuple(current_stage_supervised)
        )

        current_hashes = _aux_head_hashes(
            model,
            state_dict=state_dict,
            heads=active,
        )
        initial_hashes = getattr(self, "_aux_head_initial_hashes", {}) or {}
        changed_since_baseline = []
        for head in active:
            before = initial_hashes.get(head) or {}
            after = current_hashes.get(head) or {}
            before_digest = before.get("parameter_sha256")
            after_digest = after.get("parameter_sha256")
            if (
                before_digest is not None
                and after_digest is not None
                and before_digest != after_digest
            ):
                changed_since_baseline.append(head)
        updated_parameters = _ordered_aux_head_subset(
            active,
            tuple(getattr(self, "_previous_updated_parameter_heads", ()))
            + tuple(changed_since_baseline),
        )
        analytic_frozen = _analytic_frozen_aux_heads(self, active)
        targets_cfg = config.get("targets") or {}
        loss_cfg = config.get("loss") or {}
        contract = dict(base_contract)
        contract.update({
            "aux_schema_version": 1,
            "aux_provenance_schema": AUX_HEAD_PROVENANCE_SCHEMA,
            "active_aux_heads": active,
            # Backward-compatible deployment guard: historically decoders read
            # trained_heads.  A head inherited bit-exactly from a supervised
            # parent remains deployable even when this stage trains ScoreHead only.
            "trained_heads": deployable,
            "parent_checkpoint_sha256": getattr(
                self,
                "parent_checkpoint_sha256",
                base_contract.get("parent_checkpoint_sha256"),
            ),
            "inherited_heads": inherited,
            "deployable_heads": deployable,
            "current_stage_supervised_heads": current_stage_supervised,
            "updated_parameter_heads": updated_parameters,
            "analytic_frozen_heads": analytic_frozen,
            "head_tensor_sha256": {
                head: (current_hashes.get(head) or {}).get("tensor_sha256")
                for head in active
            },
            "head_parameter_sha256": {
                head: (current_hashes.get(head) or {}).get("parameter_sha256")
                for head in active
            },
            "head_target": str(targets_cfg.get("opportunity_target", "auto") or "auto"),
            "head_transform": str(loss_cfg.get("opportunity_target_transform", "none") or "none"),
            "emit_aux_default": True,
        })
        inherited_hashes = getattr(self, "_inherited_aux_head_hashes", {}) or {}
        contract["head_training_provenance"] = {
            head: {
                **(current_hashes.get(head) or {}),
                "parent_tensor_sha256": (
                    inherited_hashes.get(head) or {}
                ).get("tensor_sha256"),
                "inherited": head in inherited,
                "deployable": head in deployable,
                "current_stage_supervised": head in current_stage_supervised,
                "updated_parameters": head in updated_parameters,
                "analytic_frozen": head in analytic_frozen,
                "supervised_cells": int(counts.get(head, 0)),
            }
            for head in active
        }
        head_contracts: Dict[str, Any] = {}
        if "opportunity" in active:
            head_contracts["opportunity"] = coverage_gain_contract(config)
        if "travel_cost_residual" in active:
            head_contracts["travel_cost_residual"] = travel_cost_contract(
                config
            )
        if "comm_residual" in active:
            head_contracts["comm_residual"] = communication_risk_contract(config)
        if "switch_advantage" in active:
            head_contracts["switch_advantage"] = switch_advantage_contract(
                switch_advantage_scale(config)
            )
        if "physical_switch" in active:
            head_contracts["physical_switch"] = physical_switch_contract(config)
        if head_contracts:
            contract["head_contracts"] = head_contracts
        else:
            contract.pop("head_contracts", None)
        runtime_state = (
            state_dict
            if state_dict is not None
            else model.state_dict()
        )
        return reconcile_head_acceptance_bindings(
            contract,
            runtime_state,
            config,
        )

    def _physical_switch_identity_for_sample(
        self,
        sample: Mapping[str, Any],
        *,
        expected_shape: tuple[int, int],
    ) -> PublicKeepIdentity:
        """Read the decision-layer identity without using Track-A labels.

        Explicit v2 training is intentionally fail-closed.  New collectors may
        serialize either the dataclass-like mapping under
        ``public_keep_identity`` or its five primitive fields.  The old
        ``same_as_locked_target_ij`` label is never accepted as a substitute.
        """

        raw = sample.get("public_keep_identity")
        if raw is None:
            required = (
                "public_keep_index",
                "public_same_mask",
                "locked_target_present",
                "physical_switch_action_mask",
            )
            if not all(key in sample for key in required):
                raise ValueError(
                    "explicit Physical Switch training requires decision-layer "
                    "public_keep_identity fields; Track-A label same_as_locked_target_ij "
                    "cannot be used as a substitute"
                )
            raw = {
                "public_keep_index": sample["public_keep_index"],
                "public_same_mask": sample["public_same_mask"],
                "locked_target_present": sample["locked_target_present"],
                "action_mask": sample["physical_switch_action_mask"],
                "nearest_index": sample.get(
                    "public_keep_nearest_index",
                    torch.as_tensor(
                        sample["public_keep_index"], dtype=torch.long
                    ).clone(),
                ),
                "physical_switch_keep_match_contract": EXPLICIT_KEEP_MATCH_CONTRACT,
                "public_keep_input_contract": EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT,
            }
        action = sample.get("action_mask")
        if action is None:
            raise ValueError(
                "explicit Physical Switch training requires sample.action_mask"
            )
        return validate_public_keep_identity(
            raw,
            action_mask=action,
            expected_shape=expected_shape,
        )

    def _to_device_history(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        history_states = sample.get("history_states")
        history_mask = sample.get("history_mask")
        if history_states is None or history_mask is None:
            raise KeyError("Sample must contain history_states and history_mask")
        if not isinstance(history_states, torch.Tensor):
            history_states = torch.as_tensor(history_states)
        if not isinstance(history_mask, torch.Tensor):
            history_mask = torch.as_tensor(history_mask)
        history_data: Dict[str, Any] = {
            "history_states": history_states.to(self.device),
            "history_mask": history_mask.to(self.device, dtype=torch.bool),
        }
        for key in ("history_target_xy", "history_target_changed", "history_target_present"):
            if sample.get(key) is not None:
                history_data[key] = self._move_to_device(sample[key])
        for key in ("locked_target_valid", "locked_target_xy"):
            if sample.get(key) is not None:
                history_data[key] = self._move_to_device(sample[key])
        if sample.get("private_column_semantic") is not None:
            history_data["private_column_semantic"] = list(
                sample["private_column_semantic"]
            )
        if sample.get("map_bounds_xy") is not None:
            history_data["map_bounds_xy"] = sample["map_bounds_xy"]
        world_belief = resolve_world_belief_alias(sample)
        if world_belief is not None:
            if self.scorer_ablation.disable_memory:
                alignment = sample.get("memory_ablation_target_alignment")
                if (
                    not isinstance(alignment, Mapping)
                    or alignment.get("schema") != MEMORY_TARGET_OVERLAY_SCHEMA
                    or alignment.get("endpoint_target_reused") is not False
                ):
                    raise ValueError(
                        "memory_off refuses endpoint-centred spatial targets; "
                        "load the validated frontier target overlay"
                    )
            history_data["visual_world_belief"] = world_belief
            history_data["semantic_belief"] = world_belief
            history_data["spatial_patch_anchor_grid"] = torch.as_tensor(
                sample["spatial_patch_anchor_grid"],
                device=self.device,
                dtype=torch.long,
            )
            spatial_targets = sample.get("spatial_completion_targets") or {}
            target_shape = torch.as_tensor(
                spatial_targets["hidden_cell_count"]
            ).shape
            history_data["spatial_patch_size"] = int(target_shape[-1])
            history_data["spatial_patch_resolution_m"] = float(
                (spatial_targets.get("label_provenance") or {}).get(
                    "patch_resolution_m", 0.5
                )
            )
        if sample.get("path_data") is not None:
            history_data["path_data"] = self._move_to_device(sample["path_data"])
        for key in (
            "frontier_gain_geometry",
            "comm_path_geometry",
            "gain_path_visibility",
            "gain_path_patch",
            "gain_path_patch_anchor_grid",
            "gain_patch_input_valid",
            "gain_physical_upper_bound_m2",
            "camera_seen_coverage",
            "validated_consequence_expert_levels",
        ):
            if sample.get(key) is not None:
                history_data[key] = self._move_to_device(sample[key])
        gain_patch_provenance = (sample.get("meta") or {}).get(
            "gain_path_patch_provenance"
        )
        if gain_patch_provenance is not None:
            history_data["gain_path_patch_provenance"] = dict(
                gain_patch_provenance
            )
        if sample.get("frontier_distance_to_base_norm") is not None:
            history_data["distance_to_base_norm"] = self._move_to_device(sample["frontier_distance_to_base_norm"])
        elif sample.get("frontier_distance_to_center_norm") is not None:
            history_data["distance_to_base_norm"] = self._move_to_device(sample["frontier_distance_to_center_norm"])
        comm_rule = (sample.get("comm_labels") or {}).get("comm_rule_risk")
        if (
            "comm_residual" in set(getattr(self.model, "active_aux_heads", ()))
            and getattr(self, "communication_risk_target_mode", "legacy_endpoint")
            == COMM_RISK_K_STEP_MODE
        ):
            comm_rule = resolve_communication_risk_supervision(
                sample,
                mode=COMM_RISK_K_STEP_MODE,
                source=str(sample.get("meta", {}).get("source", "<sample>")),
            ).rule_risk
        if comm_rule is not None:
            history_data["comm_rule_risk"] = self._move_to_device(comm_rule)
        active_heads = set(getattr(self.model, "active_aux_heads", ()))
        if (
            not bool(getattr(self, "spatial_only_forward", False))
            and active_heads & {"travel_cost_residual", "physical_switch"}
        ):
            target_mode = getattr(
                self,
                "travel_cost_target_mode",
                "legacy_fixed_horizon",
            )
            if target_mode == TRAVEL_COST_OVERHEAD_MODE and (
                "travel_cost_residual" in active_heads
            ):
                travel_supervision = resolve_travel_cost_supervision(
                    sample,
                    mode=target_mode,
                    source=str(sample.get("meta", {}).get("source", "<sample>")),
                )
                analytic_cost = travel_supervision.analytic_cost_m
            else:
                analytic_cost, _ = truncated_belief_astar_cost(sample)
            history_data[TRAVEL_COST_ASTAR_HISTORY_KEY] = analytic_cost.to(
                self.device,
                dtype=torch.float32,
            )
        if getattr(self.model, "camera_evidence_v12", None) is not None:
            from graph_scorer.training import v12_camera as _v12c
            history_data.update(_v12c.camera_history(sample, getattr(self, "_v12", None) or {}, self.device))
        return history_data

    def _br_assignment_contrast(self, scores, sample):
        """Whole-assignment listwise loss over the best-response trial joints.

        Each trial is a complete joint action whose team value was measured by rollout.
        Model joint score = sum over robots of its chosen cell's score; target distribution =
        softmax of the row-normalised measured values (scale BR_SCORE_SCALE); loss = KL.
        Trials that pick a masked (non-finite) cell are dropped.
        """
        import os as _os
        from graph_scorer.training import dual_teacher_v11 as _dt11
        joints = torch.as_tensor(_dt11.br_field(sample, "trial_joints"), dtype=torch.long, device=scores.device)
        values = torch.as_tensor(_dt11.br_field(sample, "trial_values"), dtype=torch.float32, device=scores.device)
        if joints.dim() != 2 or joints.shape[0] < 2 or joints.shape[1] != scores.shape[0]:
            return None
        n, m = scores.shape
        idx = joints.clamp(min=0, max=m - 1)
        picked = scores[torch.arange(n, device=scores.device).unsqueeze(0), idx]  # [K, N]
        chosen = (joints >= 0) & (joints < m)
        bad = (chosen & ~torch.isfinite(picked)).any(1)
        keep = ~bad
        if int(keep.sum()) < 2:
            return None
        n_active = chosen.sum(1).clamp_min(1).to(picked.dtype)[keep]
        joint_score = (
            torch.where(chosen, torch.nan_to_num(picked, neginf=0.0), torch.zeros_like(picked)).sum(1)[keep]
            / n_active
        )
        v = values[keep]
        rng = float(v.max() - v.min())
        min_rng = float(_os.environ.get("BR_CONTRAST_MIN_RANGE", "0.01"))
        if rng < min_rng:
            return None
        rng_floor = float(_os.environ.get("BR_CONTRAST_RANGE_FLOOR", "0.02"))
        denom = max(rng, rng_floor)
        scale = float(_os.environ.get("BR_SCORE_SCALE", "4.0"))
        target = torch.softmax((v - v.max()) / denom * scale, dim=0)
        logq = torch.log_softmax(joint_score, dim=0)
        return (target * (torch.log(target.clamp_min(1e-12)) - logq)).sum()

    def _br_anchor_blend_enabled(self) -> bool:
        import os as _os
        raw = _os.environ.get("BR_ANCHOR_W", "").strip().lower()
        if raw in ("", "0", "0.0", "off", "false", "none"):
            return False
        w = float(raw)
        if w <= 0.0 or w >= 1.0:
            # w=1.0 is pure BR (no anchor); w<=0 is disabled (never silently substitute 100% anchor).
            return False
        has_init = bool((self.config.get("offline_training") or {}).get("init_checkpoint"))
        allow_scratch = _os.environ.get("BR_ANCHOR_ALLOW_SCRATCH", "0") == "1"
        if not has_init and not allow_scratch:
            raise ValueError(
                f"BR_ANCHOR_W={raw!r} requested during from-scratch training (init_checkpoint=None): "
                "refusing to blend BR teacher with randomly initialized anchor weights. "
                "Unset BR_ANCHOR_W (or set BR_ANCHOR_W=off) for pure measured BR teacher."
            )
        return True

    def _br_anchor_blend(self, graph_data, model_kwargs, targets, sample) -> None:
        """Blend best-response targets with the frozen initial model's own scores.

        teacher = w * BR_rownorm + (1 - w) * anchor_rownorm on the cells the BR
        override made finite; the assignment label is the Hungarian solution of the
        blend.  Samples whose BR improvement is below BR_GAIN_MIN use the anchor alone.
        The anchor (deep copy of the model at its first forward) is cached per snapshot.
        """
        import copy as _copy
        import os as _os
        from scipy.optimize import linear_sum_assignment as _lsa

        w = float(_os.environ.get("BR_ANCHOR_W", "0.5"))
        scale = float(_os.environ.get("BR_SCORE_SCALE", "4.0"))
        gain_min = float(_os.environ.get("BR_GAIN_MIN", "0.0"))
        teacher = targets.get("teacher_scores")
        if teacher is None:
            return
        if not hasattr(self, "_br_anchor_model"):
            self._br_anchor_model = _copy.deepcopy(self.model).eval()
            for parameter in self._br_anchor_model.parameters():
                parameter.requires_grad_(False)
            self._br_anchor_cache = {}
        key = (str(sample.get("snapshot_id")), tuple(teacher.shape))
        anchor = self._br_anchor_cache.get(key)
        if anchor is None:
            with torch.no_grad():
                anchor = self._br_anchor_model(graph_data, **model_kwargs)["scores"].detach().float().cpu()
            self._br_anchor_cache[key] = anchor
        anchor = anchor.to(teacher.device)
        valid = teacher > -1e8
        from graph_scorer.training import dual_teacher_v11 as _dt11
        gain = _dt11.br_gain(sample)
        w_eff = w if gain >= gain_min else 0.0
        _an_rows = {}
        for r in range(teacher.shape[0]):
            m = valid[r]
            if not bool(m.any()):
                continue
            row = anchor[r][m]
            row = torch.where(torch.isfinite(row), row, torch.full_like(row, float(row[torch.isfinite(row)].min()) if bool(torch.isfinite(row).any()) else 0.0))
            hi, lo = float(row.max()), float(row.min())
            _an_rows[r] = (row - hi) / max(hi - lo, 1e-4) * scale
        _ev = _dt11.br_field(sample, "evaluated_mask")
        _ev = None if _ev is None else torch.as_tensor(_ev, dtype=torch.bool, device=teacher.device)
        _w_rl = _dt11.dual_rl_weight()
        _rn = None
        if _w_rl > 0.0:
            _rn = _dt11.dual_teacher_targets(sample, valid.detach().cpu(), scale=scale)[2].to(teacher.device)
        blended = _dt11.anchor_blend(teacher, _an_rows, valid, w_eff=w_eff, evaluated=_ev,
                                     uneval_anchor=_os.environ.get("BR_UNEVAL_ANCHOR") == "1",
                                     rl_rownorm=_rn, w_rl=_w_rl)
        cost = (-blended).detach().cpu().numpy()
        cost[cost > 1e8] = 1e6
        rows, cols = _lsa(cost)
        assignment = torch.full((teacher.shape[0],), -1, dtype=torch.long, device=teacher.device)
        for r, c in zip(rows, cols):
            if bool(valid[r, c]):
                assignment[r] = int(c)
        targets["teacher_scores"] = blended
        targets["teacher_assignment"] = assignment

    def _run_loader(self, loader: DataLoader, *, train: bool) -> Dict[str, float]:
        self.model.train(mode=train)
        if train and self.train_only_frozen_modules_eval:
            _set_train_only_module_modes(
                self.model, self.train_only_head_prefixes
            )
        epoch_losses: List[Dict[str, float]] = []
        optimizer_steps = 0
        d4_transform_counts = [0] * 8
        spatial_d4_enabled = bool(
            getattr(self, "spatial_d4_augmentation_enabled", False)
        )
        spatial_only_forward = bool(
            getattr(self, "spatial_only_forward", False)
        )
        opportunity_pred_batches: List[torch.Tensor] = []
        opportunity_target_batches: List[torch.Tensor] = []
        opportunity_target_name: Optional[str] = None
        opportunity_rank_correct = 0
        opportunity_rank_total = 0
        opportunity_rank_min_diff = float(
            (self.config.get("loss") or {}).get(
                "opportunity_rank_min_diff", 1.0e-4
            )
        )
        if (
            not math.isfinite(opportunity_rank_min_diff)
            or opportunity_rank_min_diff < 0.0
        ):
            raise ValueError(
                "loss.opportunity_rank_min_diff must be finite and non-negative"
            )
        assignment_stats: List[Dict[str, Any]] = []
        score_pair_eps_correct = 0
        score_pair_eps_total = 0
        score_rank_eps = float(getattr(self.criterion, "score_rank_eps", 0.05))
        switch_regret_pred_batches: List[torch.Tensor] = []
        switch_regret_target_batches: List[torch.Tensor] = []
        switch_advantage_pred_batches: List[torch.Tensor] = []
        switch_advantage_target_batches: List[torch.Tensor] = []
        switch_advantage_rank_correct = 0
        switch_advantage_rank_total = 0
        physical_switch_pred_batches: Dict[str, List[torch.Tensor]] = {
            name: [] for name in PHYSICAL_SWITCH_COMPONENTS
        }
        physical_switch_target_batches: Dict[str, List[torch.Tensor]] = {
            name: [] for name in PHYSICAL_SWITCH_COMPONENTS
        }
        physical_switch_rank_correct = {
            name: 0 for name in PHYSICAL_SWITCH_COMPONENTS
        }
        physical_switch_rank_total = {
            name: 0 for name in PHYSICAL_SWITCH_COMPONENTS
        }
        physical_switch_risk_pred_batches: List[torch.Tensor] = []
        physical_switch_risk_target_batches: List[torch.Tensor] = []
        physical_switch_risk_rank_correct = 0
        physical_switch_risk_rank_total = 0
        physical_switch_zero_control_max_abs = 0.0
        comm_pred_batches: List[torch.Tensor] = []
        comm_target_batches: List[torch.Tensor] = []
        comm_rank_correct = 0
        comm_rank_total = 0
        travel_cost_pred_batches: List[torch.Tensor] = []
        travel_cost_target_batches: List[torch.Tensor] = []
        travel_cost_rank_correct = 0
        travel_cost_rank_total = 0
        reachability_probability_batches: List[torch.Tensor] = []
        reachability_target_batches: List[torch.Tensor] = []
        detour_prediction_batches: List[torch.Tensor] = []
        detour_target_batches: List[torch.Tensor] = []
        teacher_temperature = float((self.config.get("loss") or {}).get("teacher_temperature", 2.0))
        accumulation_steps = (
            int(getattr(self, "gradient_accumulation_steps", 1))
            if train
            else 1
        )
        pending_accumulation_steps = 0
        total_batches = len(loader)
        if train:
            self.optimizer.zero_grad()
        _v12 = getattr(self, "_v12", None)
        _v12_steplog = None
        _v12_grad_seen: set = set()
        _v12_cal_probs_batches: List[torch.Tensor] = []
        _v12_cal_targets_batches: List[torch.Tensor] = []
        if _v12 is not None:
            from graph_scorer.training import v12_camera as _v12c
            _v12_steplog = _v12c.StepLog(int(_v12.get("log_every", 50)), logger, "train" if train else "val")
        for batch_index, sample in enumerate(loader):
            graph_data = sample["graph_data"].to(self.device)
            history_data = self._to_device_history(sample)
            if train and _v12 is not None and getattr(self.model, "camera_evidence_v12", None) is not None:
                history_data["camera_dropout_active"] = True
            targets = self._to_device_targets(sample)
            d4_transform_index = 0
            if train and spatial_d4_enabled:
                world_belief = resolve_world_belief_alias(sample)
                if not isinstance(world_belief, Mapping):
                    raise ValueError(
                        "spatial D4 augmentation requires visual_world_belief"
                    )
                d4_transform_index = deterministic_spatial_d4_index(
                    str(world_belief.get("snapshot_id", "")),
                    seed=self.training_seed,
                    epoch_index=self._training_epoch_index,
                )
                history_data["spatial_completion_d4_transform"] = (
                    d4_transform_index
                )
                d4_transform_counts[d4_transform_index] += 1
            model_kwargs = {"history_data": history_data, "frontier_mask": None}
            if isinstance(self.model, CollaborativeScorer):
                model_kwargs["emit_aux"] = not spatial_only_forward
                model_kwargs["spatial_only"] = spatial_only_forward
                if not spatial_only_forward:
                    model_kwargs["private_reference_mask"] = (
                        private_score_training_frontier_mask(
                            getattr(self, "private_score_mode", "absolute"),
                            targets,
                        )
                    )
                    if (
                        self.model.consequence_conditioned_score_head is not None
                        or (
                            self.model.aux_delta_opportunity_head
                            .row_comparison_calibrator
                            is not None
                        )
                    ):
                        # Keep attention behavior unchanged while giving the
                        # final four-consequence ScoreHead and the Coverage row
                        # calibrator the exact active [N,M] action support used
                        # by deployment/Hungarian.  Losses retain their separate
                        # label-availability masks.
                        # ``targets[valid_mask]`` is label availability on
                        # partially measured teacher panels and may be stricter
                        # than deployment action support.  Row-relative model
                        # features must instead see the causal environment mask
                        # used at inference; label masks remain loss-only.
                        # Explicit Physical v2 uses the deployment support,
                        # never the partially measured label mask, for all
                        # decision-time row-relative inputs.
                        if bool(
                            getattr(
                                self.model,
                                "physical_switch_explicit_public_keep_identity",
                                False,
                            )
                        ) and sample.get("action_mask") is not None:
                            decision_mask_value = sample.get("action_mask")
                        else:
                            decision_mask_value = sample.get("valid_mask")
                        if decision_mask_value is None:
                            decision_mask_value = targets["valid_mask"]
                        model_kwargs["decision_valid_mask"] = torch.as_tensor(
                            decision_mask_value,
                            device=self.device,
                            dtype=torch.bool,
                        )
                if (
                    not spatial_only_forward
                    and "physical_switch" in set(
                        getattr(self.model, "active_aux_heads", ())
                    )
                    and bool(
                        getattr(
                            self.model,
                            "physical_switch_explicit_public_keep_identity",
                            False,
                        )
                    )
                ):
                    action_shape_value = sample.get("action_mask")
                    if action_shape_value is None:
                        raise ValueError(
                            "explicit Physical Switch training requires sample.action_mask"
                        )
                    action_shape = tuple(
                        torch.as_tensor(action_shape_value).shape
                    )
                    if len(action_shape) != 2:
                        raise ValueError(
                            "sample.action_mask must have shape [N,M]"
                        )
                    identity = self._physical_switch_identity_for_sample(
                        sample,
                        expected_shape=(int(action_shape[0]), int(action_shape[1])),
                    )
                    # The graph shape is [N,M]; infer N from the action mask
                    # rather than from frontier features (the latter is a
                    # common source of accidental square-shape acceptance).
                    expected = tuple(identity.action_mask.shape)
                    if expected[1] != int(graph_data["frontier"].x.size(0)):
                        raise ValueError(
                            "explicit Physical Switch action_mask frontier width "
                            "does not match graph frontier count"
                        )
                    model_kwargs["physical_switch_action_mask"] = identity.action_mask.to(
                        self.device, dtype=torch.bool
                    )
                    model_kwargs["public_keep_identity"] = identity.to(self.device)
            predictions = self.model(graph_data, **model_kwargs)
            if self._br_anchor_blend_enabled() and not spatial_only_forward:
                self._br_anchor_blend(graph_data, model_kwargs, targets, sample)
            if (
                isinstance(self.model, CollaborativeScorer)
                and bool(
                    getattr(
                        self.model,
                        "physical_switch_explicit_public_keep_identity",
                        False,
                    )
                )
                and "physical_switch" in set(
                    getattr(self.model, "active_aux_heads", ())
                )
            ):
                physical_labels = targets["aux_labels"]
                label_required = physical_labels.get(
                    "physical_switch_required_mask"
                )
                label_measured = physical_labels.get("physical_switch_mask")
                forward_required = predictions.get("aux_predictions", {}).get(
                    "physical_switch_required_mask"
                )
                if (
                    label_required is None
                    or label_measured is None
                    or forward_required is None
                ):
                    raise ValueError(
                        "explicit Physical Switch training requires label and "
                        "forward required masks"
                    )
                unsupported = (
                    label_required.to(dtype=torch.bool)
                    & label_measured.to(dtype=torch.bool)
                    & ~forward_required.to(dtype=torch.bool)
                )
                if bool(unsupported.any()) and __import__("os").environ.get("BR_TEACHER") == "1":
                    # frozen switch head in the refiner runs: drop the unsupported KEEP cells
                    physical_labels["physical_switch_mask"] = (
                        label_measured.to(dtype=torch.bool) & ~unsupported
                    )
                    unsupported = torch.zeros_like(unsupported)
                if bool(unsupported.any()):
                    rows = torch.nonzero(
                        unsupported.any(dim=1), as_tuple=False
                    ).flatten().detach().cpu().tolist()
                    raise ValueError(
                        "explicit Physical Switch cannot supervise private/unmatched "
                        f"KEEP rows without a public reference: rows={rows}"
                    )
            if train and not spatial_only_forward:
                self._record_aux_supervision(targets["aux_labels"], targets["valid_mask"])
            if spatial_only_forward:
                spatial_predictions = predictions.get("spatial_completion")
                if not isinstance(spatial_predictions, dict):
                    raise ValueError(
                        "spatial-only forward did not emit spatial completion"
                    )
                loss_anchor = spatial_predictions.get("occupancy_logits")
                if not isinstance(loss_anchor, torch.Tensor):
                    raise ValueError(
                        "spatial-only forward did not emit occupancy logits"
                    )
                exact_zero = loss_anchor.sum() * 0.0
                losses = {
                    "total": exact_zero,
                    "decision_total": exact_zero,
                    "auxiliary_total": exact_zero,
                }
            else:
                losses = self.criterion(
                    predictions,
                    targets["rule_score"],
                    targets["aux_labels"],
                    valid_mask=targets["valid_mask"],
                    # NOTE: far-frontier down-weighting in V22AuxiliaryLoss is
                    # deliberately NOT wired here (distance_norm=None disables it).
                    # If an experiment needs it, pass the per-pair distance tensor
                    # and add a unit test proving the weights change.
                    distance_norm=None,
                    teacher_scores=targets.get("teacher_scores"),
                    teacher_assignment=targets.get("teacher_assignment"),
                    score_valid_mask=targets.get("score_valid_mask"),
                    pair_label_mask=targets.get("pair_label_mask"),
                    rank_pair_indices=targets.get("rank_pair_indices"),
                    rank_noise_halfwidth=targets.get("rank_noise_halfwidth"),
                    rank_pair_mask=targets.get("rank_pair_mask"),
                    structured_row_weights=targets.get("structured_row_weights"),
                    teacher_consequence_contributions=targets.get(
                        "teacher_consequence_contributions"
                    ),
                )
            _br_cw = float(__import__("os").environ.get("BR_CONTRAST_W", "0") or 0)
            if _br_cw > 0 and not spatial_only_forward and sample.get(__import__("graph_scorer.training.dual_teacher_v11", fromlist=["x"]).br_prefix() + "_trial_joints") is not None:
                _br_cl = self._br_assignment_contrast(predictions["scores"], sample)
                if _br_cl is not None:
                    losses["total"] = losses["total"] + _br_cw * _br_cl
                    losses["br_contrast"] = _br_cl.detach()
            if _v12 is not None and not spatial_only_forward:
                _v12c.add_v12_losses(
                    losses,
                    predictions,
                    sample,
                    _v12,
                    self.device,
                    teacher_scores_override=targets.get("teacher_scores"),
                )
            spatial_targets = targets.get("spatial_completion_targets")
            if spatial_targets is not None and self.ignore_spatial_targets:
                spatial_targets = None
            if spatial_only_forward and spatial_targets is None:
                raise ValueError(
                    "spatial_only_forward requires spatial completion targets"
                )
            if spatial_targets is not None:
                if bool(
                    getattr(
                        self,
                        "exclude_invalid_spatial_patch_anchors",
                        False,
                    )
                ):
                    anchors_grid = sample.get("spatial_patch_anchor_grid")
                    if anchors_grid is None:
                        raise ValueError(
                            "invalid-anchor exclusion requires "
                            "spatial_patch_anchor_grid"
                        )
                    spatial_targets = exclude_invalid_patch_anchor_supervision(
                        spatial_targets,
                        torch.as_tensor(anchors_grid),
                    )
                if train and spatial_d4_enabled:
                    spatial_targets = transform_spatial_completion_targets_d4(
                        spatial_targets, d4_transform_index
                    )
                spatial_predictions = predictions.get("spatial_completion")
                if not isinstance(spatial_predictions, dict):
                    raise ValueError(
                        "visual completion targets require model spatial outputs"
                    )
                occupancy_logits = spatial_predictions["occupancy_logits"]
                if occupancy_logits.dim() != 5 or occupancy_logits.size(2) != 1:
                    raise ValueError(
                        "spatial occupancy logits must be [N,M,1,H,W]"
                    )
                spatial_loss_predictions = {
                    "occupancy_bin_logits": occupancy_logits.squeeze(2),
                    "reachability_logit": spatial_predictions[
                        "reachability_logit"
                    ],
                    "detour_delta": spatial_predictions["detour_delta"],
                }
                for source_name, loss_name in (
                    (
                        "occupancy_proper_training_logits",
                        "occupancy_proper_bin_logits",
                    ),
                    (
                        "occupancy_ranking_training_logits",
                        "occupancy_ranking_bin_logits",
                    ),
                ):
                    training_logits = spatial_predictions.get(source_name)
                    if training_logits is None:
                        continue
                    if (
                        training_logits.dim() != 5
                        or training_logits.size(2) != 1
                        or training_logits.shape != occupancy_logits.shape
                    ):
                        raise ValueError(
                            f"{source_name} must align with occupancy_logits"
                        )
                    spatial_loss_predictions[loss_name] = (
                        training_logits.squeeze(2)
                    )
                path_support = spatial_predictions.get(
                    "reachability_path_support_map"
                )
                if path_support is not None:
                    if path_support.dim() != 5 or path_support.size(2) != 1:
                        raise ValueError(
                            "spatial path support must be [N,M,1,H,W]"
                        )
                    spatial_loss_predictions[
                        "reachability_path_support"
                    ] = path_support.squeeze(2)
                world_reachability_residual = spatial_predictions.get(
                    "world_reachability_logit_residual"
                )
                if world_reachability_residual is not None:
                    spatial_loss_predictions[
                        "world_reachability_logit_residual"
                    ] = world_reachability_residual
                for detour_name in (
                    "detour_has_logit",
                    "detour_positive_magnitude",
                ):
                    detour_value = spatial_predictions.get(detour_name)
                    if detour_value is not None:
                        spatial_loss_predictions[detour_name] = detour_value
                for residual_name in (
                    "geometry_context_residual_logits",
                    "geometry_global_context_residual_logits",
                    "occupancy_ranking_residual_logits",
                    "depth_effective_residual_logits",
                    "feature_effective_residual_logits",
                    "semantic_effective_residual_logits",
                ):
                    residual = spatial_predictions.get(residual_name)
                    if residual is not None:
                        if residual.dim() != 5 or residual.size(2) != 1:
                            raise ValueError(
                                f"{residual_name} must be [N,M,1,H,W]"
                            )
                        spatial_loss_predictions[residual_name] = (
                            residual.squeeze(2)
                        )
                if spatial_predictions.get("semantic_completion_logits") is not None:
                    spatial_loss_predictions["semantic_completion_logits"] = (
                        spatial_predictions["semantic_completion_logits"]
                    )
                spatial_losses = spatial_completion_loss(
                    spatial_loss_predictions,
                    spatial_targets,
                    weights=(self.config.get("spatial_loss_weights") or None),
                    semantic_class_weights=self.semantic_class_weights,
                    reachability_class_weights=getattr(
                        self, "reachability_class_weights", None
                    ),
                )
                reachability_mask = torch.as_tensor(
                    spatial_targets["reachability_measured_mask"],
                    device=self.device,
                    dtype=torch.bool,
                )
                reachability_target = torch.as_tensor(
                    spatial_targets["reachability_target"],
                    device=self.device,
                    dtype=torch.float32,
                )
                reachability_probability = torch.sigmoid(
                    spatial_predictions["reachability_logit"]
                )
                if bool(reachability_mask.any()):
                    reachability_probability_batches.append(
                        reachability_probability[reachability_mask]
                        .detach()
                        .cpu()
                    )
                    reachability_target_batches.append(
                        reachability_target[reachability_mask].detach().cpu()
                    )
                detour_mask = torch.as_tensor(
                    spatial_targets["detour_measured_mask"],
                    device=self.device,
                    dtype=torch.bool,
                )
                detour_target = torch.as_tensor(
                    spatial_targets["detour_target_m"],
                    device=self.device,
                    dtype=torch.float32,
                )
                if bool(detour_mask.any()):
                    detour_prediction_batches.append(
                        spatial_predictions["detour_delta"][detour_mask]
                        .detach()
                        .cpu()
                    )
                    detour_target_batches.append(
                        detour_target[detour_mask].detach().cpu()
                    )
                lambda_spatial = float(
                    (self.config.get("loss") or {}).get(
                        "lambda_spatial_completion", 1.0
                    )
                )
                if lambda_spatial < 0.0:
                    raise ValueError(
                        "loss.lambda_spatial_completion must be non-negative"
                    )
                losses["total"] = (
                    losses["total"] + lambda_spatial * spatial_losses["loss"]
                )
                if "auxiliary_total" in losses and not spatial_only_forward:
                    losses["auxiliary_total"] = (
                        losses["auxiliary_total"]
                        + lambda_spatial * spatial_losses["loss"]
                    )
                for name, value in spatial_losses.items():
                    losses[f"spatial_{name}"] = value
            _require_finite_tensors(losses.items(), stage="loss")
            if train:
                if self.gradient_conflict_mode == "pcgrad_opportunity":
                    weighted_opportunity = self._weighted_opportunity_scale * losses["aux_opportunity"]
                    base_objective = losses["total"] - weighted_opportunity
                    grad_metrics = _backward_with_aux_pcgrad(
                        base_objective,
                        weighted_opportunity,
                        tuple(self.model.parameters()),
                    )
                    for key, value in grad_metrics.items():
                        losses[key] = losses["total"].new_tensor(value)
                elif self.gradient_conflict_mode == "pcgrad_decision":
                    decision_objective = losses.get("decision_total")
                    if decision_objective is None:
                        raise KeyError(
                            "pcgrad_decision requires criterion decision_total"
                        )
                    auxiliary_objective = losses.get("auxiliary_total")
                    if auxiliary_objective is None:
                        raise KeyError(
                            "pcgrad_decision requires criterion auxiliary_total"
                        )
                    grad_metrics = _backward_with_decision_pcgrad(
                        decision_objective,
                        auxiliary_objective,
                        tuple(self.model.parameters()),
                        max_aux_to_decision_norm=getattr(
                            self,
                            "pcgrad_decision_max_aux_to_decision_norm",
                            None,
                        ),
                    )
                    for key, value in grad_metrics.items():
                        losses[key] = losses["total"].new_tensor(value)
                else:
                    # A frozen-probe batch may contain no supervised cells for
                    # the trained head, leaving total as a constant with no
                    # grad_fn; skip backward instead of crashing.
                    if losses["total"].requires_grad:
                        (
                            losses["total"] / float(accumulation_steps)
                        ).backward()
                pending_accumulation_steps += 1
                if _v12 is not None:
                    # v12 gradient audit: which trainable tensors ever receive a non-zero gradient
                    # this epoch (the champion's visual branch silently never did).
                    for _gn, _gp in self.model.named_parameters():
                        if _gp.requires_grad and _gn not in _v12_grad_seen and _gp.grad is not None and bool(_gp.grad.any()):
                            _v12_grad_seen.add(_gn)
                _require_finite_tensors(
                    (
                        (name, parameter.grad)
                        for name, parameter in self.model.named_parameters()
                        if parameter.requires_grad
                    ),
                    stage="gradient",
                )
                should_step = (
                    pending_accumulation_steps >= accumulation_steps
                    or batch_index + 1 == total_batches
                )
                if should_step:
                    _rescale_partial_accumulation_gradients(
                        self.model.parameters(),
                        configured_steps=accumulation_steps,
                        pending_steps=pending_accumulation_steps,
                    )
                    if float(getattr(self, "grad_clip_norm", 0.0)) > 0.0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            max_norm=float(self.grad_clip_norm),
                        )
                    self.optimizer.step()
                    if getattr(self, "lr_scheduler", None) is not None:
                        self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                    optimizer_steps += 1
                    self.total_optimizer_steps = int(getattr(self, "total_optimizer_steps", 0)) + 1
                    pending_accumulation_steps = 0
            epoch_losses.append({k: float(v.detach().item()) for k, v in losses.items()})
            if _v12 is not None:
                v12_out = predictions.get("camera_evidence_v12")
                if isinstance(v12_out, Mapping) and v12_out.get("hazard_calibrated_probs") is not None:
                    from graph_scorer.model import camera_evidence_v12 as _cev12
                    _htg = _cev12.hazard_targets_from_sample(sample)
                    if _htg is not None and bool(_htg["mask"].any()):
                        _hm = _htg["mask"].to(device=v12_out["hazard_calibrated_probs"].device)
                        _v12_cal_probs_batches.append(
                            v12_out["hazard_calibrated_probs"].detach()[_hm].to(dtype=torch.float32).cpu()
                        )
                        _v12_cal_targets_batches.append(
                            _htg["targets"].detach()[_htg["mask"]].to(dtype=torch.float32).cpu()
                        )
            if _v12_steplog is not None:
                _v12_steplog.add(losses)
            aux_predictions = predictions.get("aux_predictions") or {}
            comm_label = targets["aux_labels"].get("comm_risk")
            comm_pred = aux_predictions.get("comm_risk")
            if comm_label is not None and comm_pred is not None:
                comm_mask = targets["valid_mask"] & torch.isfinite(comm_label)
                if bool(comm_mask.any()):
                    comm_pred_batches.append(
                        comm_pred.detach()[comm_mask].to(dtype=torch.float32).cpu()
                    )
                    comm_target_batches.append(
                        comm_label.detach()[comm_mask].to(dtype=torch.float32).cpu()
                    )
                    rank_correct, rank_total = _row_rank_pair_counts(
                        comm_pred.detach(),
                        comm_label.detach(),
                        comm_mask,
                        min_diff=0.02,
                    )
                    comm_rank_correct += rank_correct
                    comm_rank_total += rank_total
            travel_cost_label = targets["aux_labels"].get(
                "future_executed_path_length"
            )
            travel_cost_pred = aux_predictions.get("future_executed_path_length")
            if travel_cost_label is not None and travel_cost_pred is not None:
                travel_cost_mask = targets["valid_mask"] & torch.isfinite(
                    travel_cost_label
                )
                measured = targets["aux_labels"].get(
                    "future_executed_path_length_mask"
                )
                if measured is not None:
                    travel_cost_mask = travel_cost_mask & measured.to(
                        device=travel_cost_mask.device,
                        dtype=torch.bool,
                    )
                if bool(travel_cost_mask.any()):
                    travel_cost_pred_batches.append(
                        travel_cost_pred.detach()[travel_cost_mask]
                        .to(dtype=torch.float32)
                        .cpu()
                    )
                    travel_cost_target_batches.append(
                        travel_cost_label.detach()[travel_cost_mask]
                        .to(dtype=torch.float32)
                        .cpu()
                    )
                    rank_correct, rank_total = _row_rank_pair_counts(
                        travel_cost_pred.detach(),
                        travel_cost_label.detach(),
                        travel_cost_mask,
                        min_diff=0.05,
                    )
                    travel_cost_rank_correct += rank_correct
                    travel_cost_rank_total += rank_total
            opportunity_label = targets["aux_labels"].get("delta_frontier_opportunity")
            if opportunity_label is not None and (
                aux_predictions.get("delta_frontier_opportunity") is not None
                or aux_predictions.get("delta_frontier_opportunity_raw") is not None
            ):
                opportunity_pred = _resolve_opportunity_prediction(predictions, self.config.get("loss"))
                opportunity_metric_mask = targets["valid_mask"]
                _opp_measured = targets["aux_labels"].get("delta_frontier_opportunity_mask")
                if _opp_measured is not None:
                    opportunity_metric_mask = opportunity_metric_mask & _opp_measured.to(dtype=torch.bool)
                opportunity_pred_batches.append(opportunity_pred.detach()[opportunity_metric_mask].to(dtype=torch.float32).cpu())
                opportunity_target_batches.append(opportunity_label.detach()[opportunity_metric_mask].to(dtype=torch.float32).cpu())
                rank_correct, rank_total = _row_rank_pair_counts(
                    opportunity_pred.detach(),
                    opportunity_label.detach(),
                    opportunity_metric_mask,
                    min_diff=opportunity_rank_min_diff,
                )
                opportunity_rank_correct += rank_correct
                opportunity_rank_total += rank_total
                if opportunity_target_name is None:
                    opportunity_target_name = str(targets.get("target_name") or "delta_frontier_opportunity")
            # Switch-regret head quality: masked-cell rmse/std and Spearman,
            # mirroring the opportunity accumulation above. Only cells that are
            # both candidate-valid and switch-regret-measured contribute.
            _sr_label = targets["aux_labels"].get("switch_regret")
            _sr_measured = targets["aux_labels"].get("switch_regret_mask")
            _sr_pred = aux_predictions.get("switch_regret")
            if _sr_label is not None and _sr_measured is not None and _sr_pred is not None:
                sr_cell_mask = targets["valid_mask"] & _sr_measured.to(dtype=torch.bool)
                if bool(sr_cell_mask.any()):
                    switch_regret_pred_batches.append(_sr_pred.detach()[sr_cell_mask].to(dtype=torch.float32).cpu())
                    switch_regret_target_batches.append(_sr_label.detach()[sr_cell_mask].to(dtype=torch.float32).cpu())
            advantage_label = targets["aux_labels"].get("switch_advantage")
            advantage_measured = targets["aux_labels"].get("switch_advantage_mask")
            advantage_pred = aux_predictions.get("switch_advantage")
            if (
                advantage_label is not None
                and advantage_measured is not None
                and advantage_pred is not None
            ):
                advantage_mask = targets["valid_mask"] & advantage_measured.to(dtype=torch.bool)
                if bool(advantage_mask.any()):
                    scale = switch_advantage_scale(self.config)
                    switch_advantage_pred_batches.append(
                        (advantage_pred.detach() * scale)[advantage_mask]
                        .to(dtype=torch.float32)
                        .cpu()
                    )
                    switch_advantage_target_batches.append(
                        (advantage_label.detach() * scale)[advantage_mask]
                        .to(dtype=torch.float32)
                        .cpu()
                    )
                    rank_correct, rank_total = _row_rank_pair_counts(
                        advantage_pred.detach(),
                        advantage_label.detach(),
                        advantage_mask,
                    )
                    switch_advantage_rank_correct += rank_correct
                    switch_advantage_rank_total += rank_total
            physical_label = targets["aux_labels"].get(
                "physical_switch_deltas"
            )
            physical_measured = targets["aux_labels"].get(
                "physical_switch_mask"
            )
            physical_required = targets["aux_labels"].get(
                "physical_switch_required_mask"
            )
            physical_same = targets["aux_labels"].get(
                "physical_switch_same_as_locked"
            )
            physical_pred = aux_predictions.get("physical_switch_deltas")
            physical_risk_pred = aux_predictions.get("physical_switch_risk")
            physical_risk_target = targets["aux_labels"].get(
                "physical_switch_risk"
            )
            if (
                physical_label is not None
                and physical_measured is not None
                and physical_required is not None
                and physical_pred is not None
            ):
                physical_mask = (
                    targets["valid_mask"]
                    & physical_measured.to(dtype=torch.bool)
                    & physical_required.to(dtype=torch.bool)
                )
                if bool(physical_mask.any()):
                    for component, name in enumerate(PHYSICAL_SWITCH_COMPONENTS):
                        pred_component = physical_pred[..., component]
                        target_component = physical_label[..., component]
                        physical_switch_pred_batches[name].append(
                            pred_component.detach()[physical_mask]
                            .to(dtype=torch.float32)
                            .cpu()
                        )
                        physical_switch_target_batches[name].append(
                            target_component.detach()[physical_mask]
                            .to(dtype=torch.float32)
                            .cpu()
                        )
                        correct, total_pairs = _row_rank_pair_counts(
                            pred_component.detach(),
                            target_component.detach(),
                            physical_mask,
                            min_diff=float(
                                PHYSICAL_SWITCH_ADVERSE_THRESHOLDS[name]
                            ),
                        )
                        physical_switch_rank_correct[name] += correct
                        physical_switch_rank_total[name] += total_pairs
                    if (
                        physical_risk_pred is not None
                        and physical_risk_target is not None
                    ):
                        physical_switch_risk_pred_batches.append(
                            physical_risk_pred.detach()[physical_mask]
                            .to(dtype=torch.float32)
                            .cpu()
                        )
                        physical_switch_risk_target_batches.append(
                            physical_risk_target.detach()[physical_mask]
                            .to(dtype=torch.float32)
                            .cpu()
                        )
                        correct, total_pairs = _row_rank_pair_counts(
                            physical_risk_pred.detach(),
                            physical_risk_target.detach(),
                            physical_mask,
                            min_diff=float(
                                (self.config.get("loss") or {}).get(
                                    "physical_switch_risk_rank_min_diff",
                                    0.19,
                                )
                            ),
                        )
                        physical_switch_risk_rank_correct += correct
                        physical_switch_risk_rank_total += total_pairs
                if physical_same is not None and bool(physical_same.any()):
                    control_abs = float(
                        physical_pred.detach()[physical_same.to(dtype=torch.bool)]
                        .abs()
                        .max()
                        .item()
                    )
                    physical_switch_zero_control_max_abs = max(
                        physical_switch_zero_control_max_abs,
                        control_abs,
                    )
            if (
                not train
                and not spatial_only_forward
                and targets.get("teacher_scores") is not None
            ):
                metric_mask = targets.get(
                    "score_valid_mask", targets["valid_mask"]
                )
                metric_scores = _decision_scores_for_metrics(
                    predictions, metric_mask
                ).detach()
                teacher_center = float(
                    getattr(self.criterion, "teacher_global_center", 0.0)
                )
                teacher_scale = float(
                    getattr(self.criterion, "teacher_global_scale", 1.0)
                )
                if not torch.isfinite(torch.tensor(teacher_scale)) or teacher_scale <= 0.0:
                    raise ValueError("teacher_global_scale must be finite and positive")
                metric_teacher_scores = (
                    targets["teacher_scores"].detach() - teacher_center
                ) / teacher_scale
                # Corrected joint labels carry their own pair-specific noise;
                # legacy pair matrices retain the historical fixed epsilon.
                if targets.get("rank_pair_indices") is not None:
                    pair_eps_correct, pair_eps_total = _sparse_rank_pair_counts(
                        metric_scores,
                        metric_teacher_scores,
                        metric_mask,
                        targets["rank_pair_indices"],
                        targets["rank_noise_halfwidth"],
                        targets["rank_pair_mask"],
                    )
                else:
                    pair_eps_correct, pair_eps_total = _row_rank_pair_counts(
                        metric_scores,
                        metric_teacher_scores,
                        metric_mask,
                        min_diff=score_rank_eps,
                    )
                score_pair_eps_correct += pair_eps_correct
                score_pair_eps_total += pair_eps_total
                if targets.get("teacher_assignment") is not None:
                    assignment_stats.append(
                        _assignment_batch_statistics(
                            metric_scores,
                            metric_teacher_scores,
                            targets["teacher_assignment"],
                            metric_mask,
                            temperature=teacher_temperature,
                        )
                    )
        if _v12_steplog is not None:
            _v12_steplog.flush()
        if _v12 is not None and train:
            _trainable = [n for n, p in self.model.named_parameters() if p.requires_grad]
            _never = [n for n in _trainable if n not in _v12_grad_seen]
            _cam_never = [n for n in _never if n.startswith(("camera_evidence_v12.", "pair_grid_refiner.extra_in"))]
            logger.info("[v12] grad audit: %d/%d trainable tensors got a non-zero gradient this epoch; never: %s",
                        len(_trainable) - len(_never), len(_trainable), _never[:20])
            if _cam_never:
                logger.warning("[v12] camera/hazard tensors WITHOUT gradient this epoch: %s", _cam_never)
        averaged = _average_dicts(epoch_losses)
        if opportunity_pred_batches and opportunity_target_batches:
            pred_cat = torch.cat(opportunity_pred_batches)
            tgt_cat = torch.cat(opportunity_target_batches)
            diff = pred_cat - tgt_cat
            tgt_std = float(tgt_cat.std(unbiased=False).item()) if tgt_cat.numel() else 0.0
            opportunity_rmse = float(torch.sqrt((diff ** 2).mean()).item()) if diff.numel() else 0.0
            averaged["opportunity_rmse"] = opportunity_rmse
            averaged["opportunity_tgt_std"] = tgt_std
            averaged["opportunity_rmse_over_std"] = opportunity_rmse / max(tgt_std, 1.0e-8)
            physical_pred = _inverse_opportunity_transform(
                pred_cat, self.config.get("loss")
            )
            physical_tgt = _inverse_opportunity_transform(
                tgt_cat, self.config.get("loss")
            )
            physical_diff = physical_pred - physical_tgt
            physical_std = float(
                physical_tgt.std(unbiased=False).item()
            ) if physical_tgt.numel() else 0.0
            physical_rmse = float(
                torch.sqrt(physical_diff.square().mean()).item()
            ) if physical_diff.numel() else 0.0
            averaged["opportunity_physical_rmse"] = physical_rmse
            averaged["opportunity_physical_tgt_std"] = physical_std
            averaged["opportunity_physical_rmse_over_std"] = (
                physical_rmse / max(physical_std, 1.0e-8)
            )
            if opportunity_target_name:
                averaged["opportunity_target_name"] = opportunity_target_name
        if opportunity_rank_total > 0:
            averaged["opportunity_rank_acc"] = opportunity_rank_correct / opportunity_rank_total
            averaged["opportunity_rank_pairs"] = float(opportunity_rank_total)
        if (
            "opportunity_physical_rmse_over_std" in averaged
            and "opportunity_rank_acc" in averaged
        ):
            targets_cfg = self.config.get("targets") or {}
            max_physical_rmse = float(
                targets_cfg.get(
                    "opportunity_prediction_max_physical_rmse_over_std",
                    0.60,
                )
            )
            averaged["opportunity_physical_gate_rank_score"] = (
                opportunity_physical_gate_rank_score(
                    averaged["opportunity_physical_rmse_over_std"],
                    averaged["opportunity_rank_acc"],
                    max_rmse_over_std=max_physical_rmse,
                )
            )
        if comm_pred_batches and comm_target_batches:
            comm_pred_cat = torch.cat(comm_pred_batches)
            comm_target_cat = torch.cat(comm_target_batches)
            comm_diff = comm_pred_cat - comm_target_cat
            comm_rmse = float(torch.sqrt(comm_diff.square().mean()).item())
            comm_std = float(comm_target_cat.std(unbiased=False).item())
            averaged["comm_risk_rmse"] = comm_rmse
            averaged["comm_risk_tgt_std"] = comm_std
            averaged["comm_risk_rmse_over_std"] = comm_rmse / max(comm_std, 1.0e-8)
            averaged["comm_risk_cells"] = float(comm_target_cat.numel())
            if comm_rank_total > 0:
                averaged["comm_risk_rank_acc"] = comm_rank_correct / comm_rank_total
                averaged["comm_risk_rank_pairs"] = float(comm_rank_total)
        if travel_cost_pred_batches and travel_cost_target_batches:
            travel_cost_pred_cat = torch.cat(travel_cost_pred_batches)
            travel_cost_target_cat = torch.cat(travel_cost_target_batches)
            travel_cost_diff = travel_cost_pred_cat - travel_cost_target_cat
            travel_cost_rmse = float(
                torch.sqrt(travel_cost_diff.square().mean()).item()
            )
            travel_cost_std = float(
                travel_cost_target_cat.std(unbiased=False).item()
            )
            averaged["travel_cost_rmse"] = travel_cost_rmse
            averaged["travel_cost_tgt_std"] = travel_cost_std
            averaged["travel_cost_rmse_over_std"] = travel_cost_rmse / max(
                travel_cost_std,
                1.0e-8,
            )
            averaged["travel_cost_cells"] = float(
                travel_cost_target_cat.numel()
            )
            if travel_cost_rank_total > 0:
                averaged["travel_cost_rank_acc"] = (
                    travel_cost_rank_correct / travel_cost_rank_total
                )
                averaged["travel_cost_rank_pairs"] = float(
                    travel_cost_rank_total
                )
        if reachability_probability_batches and reachability_target_batches:
            reachability_probability = torch.cat(
                reachability_probability_batches
            )
            reachability_target = torch.cat(reachability_target_batches)
            positive = reachability_target >= 0.5
            negative = ~positive
            prediction = reachability_probability >= 0.5
            positive_count = int(positive.sum().item())
            negative_count = int(negative.sum().item())
            averaged["spatial_reachability_positive_cells"] = float(
                positive_count
            )
            averaged["spatial_reachability_negative_cells"] = float(
                negative_count
            )
            if positive_count > 0:
                averaged["spatial_reachability_positive_recall"] = float(
                    prediction[positive].to(torch.float32).mean().item()
                )
            if negative_count > 0:
                averaged["spatial_reachability_negative_recall"] = float(
                    (~prediction[negative]).to(torch.float32).mean().item()
                )
            if positive_count > 0 and negative_count > 0:
                averaged["spatial_reachability_balanced_accuracy"] = 0.5 * (
                    averaged["spatial_reachability_positive_recall"]
                    + averaged["spatial_reachability_negative_recall"]
                )
                positive_probability = reachability_probability[positive]
                negative_probability = reachability_probability[negative]
                averaged[
                    "spatial_reachability_positive_probability_mean"
                ] = float(positive_probability.mean().item())
                averaged[
                    "spatial_reachability_negative_probability_mean"
                ] = float(negative_probability.mean().item())
                epsilon = torch.finfo(
                    reachability_probability.dtype
                ).eps
                averaged["spatial_reachability_positive_bce"] = float(
                    (-positive_probability.clamp_min(epsilon).log())
                    .mean()
                    .item()
                )
                averaged["spatial_reachability_negative_bce"] = float(
                    (
                        -(1.0 - negative_probability)
                        .clamp_min(epsilon)
                        .log()
                    )
                    .mean()
                    .item()
                )
                averaged["spatial_reachability_positive_brier"] = float(
                    (1.0 - positive_probability).square().mean().item()
                )
                averaged["spatial_reachability_negative_brier"] = float(
                    negative_probability.square().mean().item()
                )
                comparisons = (
                    positive_probability[:, None]
                    - negative_probability[None, :]
                )
                averaged["spatial_reachability_auroc"] = float(
                    (
                        (comparisons > 0.0).to(torch.float32)
                        + 0.5
                        * (comparisons == 0.0).to(torch.float32)
                    )
                    .mean()
                    .item()
                )
                all_cells = torch.ones_like(positive, dtype=torch.bool)
                averaged["spatial_reachability_negative_auprc"] = float(
                    binary_auprc(
                        1.0 - reachability_probability,
                        negative,
                        all_cells,
                    ).item()
                )
        if detour_prediction_batches and detour_target_batches:
            detour_prediction = torch.cat(detour_prediction_batches)
            detour_target = torch.cat(detour_target_batches)
            detour_error = (detour_prediction - detour_target).abs()
            detour_positive = detour_target > 1.0e-6
            positive_count = int(detour_positive.sum().item())
            averaged["spatial_detour_measured_cells"] = float(
                detour_target.numel()
            )
            averaged["spatial_detour_positive_measured_cells"] = float(
                positive_count
            )
            averaged["spatial_detour_mae_m"] = float(
                detour_error.mean().item()
            )
            if positive_count > 0:
                averaged["spatial_detour_positive_mae_m"] = float(
                    detour_error[detour_positive].mean().item()
                )
        if switch_regret_pred_batches and switch_regret_target_batches:
            sr_pred_cat = torch.cat(switch_regret_pred_batches)
            sr_tgt_cat = torch.cat(switch_regret_target_batches)
            sr_diff = sr_pred_cat - sr_tgt_cat
            sr_rmse = float(torch.sqrt((sr_diff ** 2).mean()).item()) if sr_diff.numel() else 0.0
            sr_tgt_std = float(sr_tgt_cat.std(unbiased=False).item()) if sr_tgt_cat.numel() else 0.0
            averaged["switch_regret_rmse"] = sr_rmse
            averaged["switch_regret_tgt_std"] = sr_tgt_std
            averaged["switch_regret_rmse_over_std"] = sr_rmse / max(sr_tgt_std, 1.0e-8)
            averaged["switch_regret_spearman"] = _spearman_corr(sr_pred_cat, sr_tgt_cat)
            averaged["switch_regret_cells"] = float(sr_pred_cat.numel())
        if switch_advantage_pred_batches and switch_advantage_target_batches:
            advantage_pred_cat = torch.cat(switch_advantage_pred_batches)
            advantage_target_cat = torch.cat(switch_advantage_target_batches)
            advantage_diff = advantage_pred_cat - advantage_target_cat
            advantage_rmse = float(torch.sqrt((advantage_diff ** 2).mean()).item())
            advantage_std = float(advantage_target_cat.std(unbiased=False).item())
            averaged["switch_advantage_rmse"] = advantage_rmse
            averaged["switch_advantage_tgt_std"] = advantage_std
            averaged["switch_advantage_rmse_over_std"] = advantage_rmse / max(
                advantage_std, 1.0e-8
            )
            averaged["switch_advantage_cells"] = float(advantage_pred_cat.numel())
            if switch_advantage_rank_total > 0:
                averaged["switch_advantage_rank_acc"] = (
                    switch_advantage_rank_correct / switch_advantage_rank_total
                )
                averaged["switch_advantage_rank_pairs"] = float(
                    switch_advantage_rank_total
                )
            sign_mask = advantage_target_cat.abs() >= 0.05
            if bool(sign_mask.any()):
                averaged["switch_advantage_sign_acc"] = float(
                    (
                        torch.sign(advantage_pred_cat[sign_mask])
                        == torch.sign(advantage_target_cat[sign_mask])
                    )
                    .to(dtype=torch.float32)
                    .mean()
                    .item()
                )
                averaged["switch_advantage_sign_cells"] = float(sign_mask.sum().item())
        physical_component_ratios = []
        physical_component_scale_ratios = []
        physical_component_ranks = []
        component_scales = physical_switch_component_scales(self.config)
        for component_index, name in enumerate(PHYSICAL_SWITCH_COMPONENTS):
            if not physical_switch_pred_batches[name]:
                continue
            component_pred = torch.cat(physical_switch_pred_batches[name])
            component_target = torch.cat(physical_switch_target_batches[name])
            component_rmse = float(
                torch.sqrt((component_pred - component_target).square().mean()).item()
            )
            component_std = float(component_target.std(unbiased=False).item())
            component_ratio = component_rmse / max(component_std, 1.0e-8)
            component_scale_ratio = component_rmse / max(
                float(component_scales[component_index]), 1.0e-8
            )
            prefix = f"physical_switch_{name}"
            averaged[f"{prefix}_rmse"] = component_rmse
            averaged[f"{prefix}_tgt_std"] = component_std
            averaged[f"{prefix}_rmse_over_std"] = component_ratio
            averaged[f"{prefix}_nrmse_by_physical_scale"] = (
                component_scale_ratio
            )
            averaged[f"{prefix}_cells"] = float(component_target.numel())
            physical_component_ratios.append(component_ratio)
            physical_component_scale_ratios.append(component_scale_ratio)
            if physical_switch_rank_total[name] > 0:
                rank = (
                    physical_switch_rank_correct[name]
                    / physical_switch_rank_total[name]
                )
                averaged[f"{prefix}_rank_acc"] = rank
                averaged[f"{prefix}_rank_pairs"] = float(
                    physical_switch_rank_total[name]
                )
                physical_component_ranks.append(rank)
        if physical_component_ratios:
            averaged["physical_switch_component_rmse_over_std_mean"] = float(
                sum(physical_component_ratios) / len(physical_component_ratios)
            )
        if physical_component_scale_ratios:
            averaged[
                "physical_switch_component_nrmse_by_physical_scale_mean"
            ] = float(
                sum(physical_component_scale_ratios)
                / len(physical_component_scale_ratios)
            )
        if physical_component_ranks:
            averaged["physical_switch_component_rank_acc_mean"] = float(
                sum(physical_component_ranks) / len(physical_component_ranks)
            )
        if (
            physical_switch_risk_pred_batches
            and physical_switch_risk_target_batches
        ):
            risk_pred = torch.cat(physical_switch_risk_pred_batches)
            risk_target = torch.cat(physical_switch_risk_target_batches)
            risk_rmse = float(
                torch.sqrt((risk_pred - risk_target).square().mean()).item()
            )
            risk_std = float(risk_target.std(unbiased=False).item())
            averaged["physical_switch_risk_rmse"] = risk_rmse
            averaged["physical_switch_risk_tgt_std"] = risk_std
            averaged["physical_switch_risk_rmse_over_std"] = risk_rmse / max(
                risk_std, 1.0e-8
            )
            averaged["physical_switch_risk_cells"] = float(risk_target.numel())
            if physical_switch_risk_rank_total > 0:
                averaged["physical_switch_risk_rank_acc"] = (
                    physical_switch_risk_rank_correct
                    / physical_switch_risk_rank_total
                )
                averaged["physical_switch_risk_rank_pairs"] = float(
                    physical_switch_risk_rank_total
                )
            risk_ratio = averaged["physical_switch_risk_rmse_over_std"]
            risk_rank = averaged.get("physical_switch_risk_rank_acc")
            risk_threshold = float(
                (self.config.get("targets") or {}).get(
                    "physical_switch_prediction_max_risk_rmse_over_std",
                    0.85,
                )
            )
            averaged["physical_switch_risk_gate_rank_score"] = (
                float(risk_rank)
                if risk_rank is not None and risk_ratio <= risk_threshold
                else -float(risk_ratio)
            )
            averaged["physical_switch_zero_control_max_abs"] = float(
                physical_switch_zero_control_max_abs
            )
        if score_pair_eps_total > 0:
            averaged["score_pair_acc_eps"] = score_pair_eps_correct / score_pair_eps_total
            averaged["score_pair_eps_pairs"] = float(score_pair_eps_total)
        if assignment_stats:
            kl_values = [float(item["score_kl"]) for item in assignment_stats]
            row_top1_correct = sum(int(item["row_top1_correct"]) for item in assignment_stats)
            row_top1_total = sum(int(item["row_top1_total"]) for item in assignment_stats)
            pair_correct = sum(int(item["pair_correct"]) for item in assignment_stats)
            pair_total = sum(int(item["pair_total"]) for item in assignment_stats)
            exact_correct = sum(int(item["exact_correct"]) for item in assignment_stats)
            exact_total = sum(int(item["exact_total"]) for item in assignment_stats)
            regrets = [float(value) for item in assignment_stats for value in item["regrets"]]
            averaged["score_kl"] = sum(kl_values) / len(kl_values)
            averaged["row_top1_acc"] = row_top1_correct / max(row_top1_total, 1)
            averaged["row_top1_total"] = row_top1_total
            averaged["assignment_pair_acc"] = pair_correct / max(pair_total, 1)
            averaged["assignment_pair_total"] = pair_total
            averaged["assignment_exact_match_rate"] = exact_correct / max(exact_total, 1)
            averaged["assignment_exact_total"] = exact_total
            averaged["teacher_score_regret_mean"] = sum(regrets) / len(regrets) if regrets else 0.0
        if _v12_cal_probs_batches and _v12_cal_targets_batches:
            import numpy as _np
            from graph_scorer.model import camera_evidence_v12 as _cev12
            _cp = torch.cat(_v12_cal_probs_batches, dim=0).numpy()
            _ct = torch.cat(_v12_cal_targets_batches, dim=0).numpy()
            _cal_summary = []
            for _ci, _cname in enumerate(_cev12.HAZARD_CHANNELS):
                _y = (_ct[:, _ci] >= 0.5).astype(_np.float64)
                _p = _np.clip(_cp[:, _ci].astype(_np.float64), 0.0, 1.0)
                _n = int(_y.size)
                _pos = int(_y.sum())
                _brier = float(_np.mean((_p - _y) ** 2)) if _n > 0 else float("nan")
                # 10-bin ECE on calibrated probabilities
                _ece = 0.0
                if _n > 0:
                    _edges = _np.linspace(0.0, 1.0, 11)
                    for _bi in range(10):
                        _lo, _hi = _edges[_bi], _edges[_bi + 1]
                        _bm = (_p >= _lo) & (_p <= _hi if _bi == 9 else _p < _hi)
                        _bc = int(_bm.sum())
                        if _bc > 0:
                            _ece += (_bc / float(_n)) * abs(float(_y[_bm].mean()) - float(_p[_bm].mean()))
                else:
                    _ece = float("nan")
                if 0 < _pos < _n:
                    # Exact tie-aware AUROC (Mann-Whitney U)
                    _ord = _np.argsort(_p, kind="mergesort")
                    _ps = _p[_ord]
                    _ranks = _np.empty(_n, dtype=_np.float64)
                    _i = 0
                    while _i < _n:
                        _j = _i
                        while _j + 1 < _n and _ps[_j + 1] == _ps[_i]:
                            _j += 1
                        _ranks[_i : _j + 1] = 0.5 * (_i + _j) + 1.0
                        _i = _j + 1
                    _pos_rank_sum = float(_ranks[_y[_ord] > 0.5].sum())
                    _auroc = (_pos_rank_sum - 0.5 * _pos * (_pos + 1)) / float(_pos * (_n - _pos))
                    # Exact step-function AUPRC (matches sklearn average_precision_score)
                    _dord = _np.argsort(-_p, kind="mergesort")
                    _ys = _y[_dord]
                    _ps_desc = _p[_dord]
                    _tp = _np.cumsum(_ys)
                    _denom = _np.arange(1, _n + 1, dtype=_np.float64)
                    _distinct = _np.r_[_np.where(_ps_desc[:-1] != _ps_desc[1:])[0], _n - 1]
                    _rec = _tp[_distinct] / float(_pos)
                    _prec = _tp[_distinct] / _denom[_distinct]
                    _prev_rec = _np.r_[0.0, _rec[:-1]]
                    _auprc = float(_np.sum((_rec - _prev_rec) * _prec))
                else:
                    _auroc = float("nan")
                    _auprc = float("nan")
                if math.isfinite(_auprc):
                    averaged[f"v12_cal_auprc_{_cname}"] = float(_auprc)
                if math.isfinite(_auroc):
                    averaged[f"v12_cal_auroc_{_cname}"] = float(_auroc)
                if math.isfinite(_ece):
                    averaged[f"v12_cal_ece_{_cname}"] = float(_ece)
                if math.isfinite(_brier):
                    averaged[f"v12_cal_brier_{_cname}"] = float(_brier)
                _cal_summary.append(
                    f"{_cname}(auprc={_auprc:.3f},auroc={_auroc:.3f},ece={_ece:.3f})"
                    if math.isfinite(_auprc)
                    else f"{_cname}(single_class,ece={_ece:.3f})"
                )
            if not train:
                logger.info("[v12-cal val] %s", " | ".join(_cal_summary))
        if train:
            # Persist calls to optimizer.step(), rather than inferring them
            # later from dataset size and epoch count.  Formal short-run gates
            # use this as the authoritative executed-step evidence.
            averaged["optimizer_steps"] = float(optimizer_steps)
            if self.optimizer.param_groups:
                averaged["lr"] = float(self.optimizer.param_groups[0]["lr"])
            if spatial_d4_enabled:
                for transform_index, count in enumerate(d4_transform_counts):
                    averaged[
                        f"spatial_d4_transform_{transform_index}_count"
                    ] = float(count)
        return averaged

    def train_epoch(self) -> Dict[str, float]:
        return self._run_loader(self.train_loader, train=True)

    def eval_epoch(self) -> Optional[Dict[str, float]]:
        if self.val_loader is None:
            return None
        with torch.no_grad():
            return self._run_loader(self.val_loader, train=False)

    def _semantic_early_stopping_state(self) -> Dict[str, Any]:
        """Return the checkpointable semantic selection/early-stop state."""

        return {
            "schema": SEMANTIC_EARLY_STOPPING_STATE_SCHEMA,
            "enabled": bool(
                getattr(self, "semantic_early_stopping_enabled", False)
            ),
            "metric": str(
                getattr(
                    self,
                    "semantic_selection_metric",
                    "spatial_semantic_multinomial_nll",
                )
            ),
            "mode": str(
                getattr(self, "semantic_selection_mode", "min")
            ),
            "patience": int(
                getattr(self, "semantic_early_stopping_patience", 5)
            ),
            "min_delta": float(
                getattr(self, "semantic_early_stopping_min_delta", 0.0)
            ),
            "min_epochs": int(
                getattr(self, "semantic_early_stopping_min_epochs", 1)
            ),
            "best_metric": getattr(self, "best_semantic_metric", None),
            "bad_epochs": int(
                getattr(self, "semantic_early_stopping_bad_epochs", 0)
            ),
            "stopped": bool(
                getattr(self, "semantic_early_stopping_stopped", False)
            ),
            "stopped_epoch": getattr(
                self, "semantic_early_stopping_stopped_epoch", None
            ),
            "stop_reason": getattr(
                self, "semantic_early_stopping_stop_reason", None
            ),
        }

    def _restore_semantic_early_stopping_state(
        self,
        checkpoint: Mapping[str, Any],
    ) -> None:
        """Restore semantic patience counters while accepting legacy checkpoints."""

        state = checkpoint.get("semantic_early_stopping_state")
        checkpoint_best = checkpoint.get("best_semantic_metric")
        if state is None:
            self.best_semantic_metric = checkpoint_best
            self.semantic_early_stopping_bad_epochs = 0
            self.semantic_early_stopping_stopped = False
            self.semantic_early_stopping_stopped_epoch = None
            self.semantic_early_stopping_stop_reason = None
            return
        if not isinstance(state, Mapping) or state.get("schema") != (
            SEMANTIC_EARLY_STOPPING_STATE_SCHEMA
        ):
            raise ValueError(
                "checkpoint semantic early-stopping state is invalid"
            )

        saved_enabled = bool(state.get("enabled", False))
        current_enabled = bool(
            getattr(self, "semantic_early_stopping_enabled", False)
        )
        if saved_enabled and current_enabled:
            contract_fields = {
                "metric": str(
                    getattr(self, "semantic_selection_metric", "")
                ),
                "mode": str(getattr(self, "semantic_selection_mode", "")),
                "patience": int(
                    getattr(self, "semantic_early_stopping_patience", 0)
                ),
                "min_delta": float(
                    getattr(self, "semantic_early_stopping_min_delta", 0.0)
                ),
                "min_epochs": int(
                    getattr(self, "semantic_early_stopping_min_epochs", 0)
                ),
            }
            mismatches = {
                key: (state.get(key), current)
                for key, current in contract_fields.items()
                if state.get(key) != current
            }
            if mismatches:
                raise RuntimeError(
                    "semantic early-stopping contract differs on resume: "
                    f"{mismatches}"
                )

        self.best_semantic_metric = state.get(
            "best_metric", checkpoint_best
        )
        self.semantic_early_stopping_bad_epochs = int(
            state.get("bad_epochs", 0)
        )
        self.semantic_early_stopping_stopped = bool(
            state.get("stopped", False)
        )
        stopped_epoch = state.get("stopped_epoch")
        self.semantic_early_stopping_stopped_epoch = (
            None if stopped_epoch is None else int(stopped_epoch)
        )
        stop_reason = state.get("stop_reason")
        self.semantic_early_stopping_stop_reason = (
            None if stop_reason is None else str(stop_reason)
        )

    def _update_semantic_early_stopping(
        self,
        val_losses: Mapping[str, Any],
        *,
        epoch: int,
        count_patience: bool,
    ) -> Dict[str, Any]:
        """Update semantic best/patience state from one completed validation."""

        metric = self.semantic_selection_metric
        if not _metric_present(dict(val_losses), metric):
            raise KeyError(
                "semantic early-stopping metric is absent from validation: "
                f"{metric}"
            )
        value = _metric_value(dict(val_losses), metric)
        if not math.isfinite(value):
            raise FloatingPointError(
                f"semantic early-stopping metric is non-finite: {metric}={value}"
            )
        improved = _is_metric_better_by_delta(
            value,
            self.best_semantic_metric,
            self.semantic_selection_mode,
            self.semantic_early_stopping_min_delta,
        )
        if improved:
            self.best_semantic_metric = value
            self.semantic_early_stopping_bad_epochs = 0
        elif count_patience:
            self.semantic_early_stopping_bad_epochs += 1

        should_stop = bool(
            self.semantic_early_stopping_enabled
            and count_patience
            and int(epoch) >= self.semantic_early_stopping_min_epochs
            and self.semantic_early_stopping_bad_epochs
            >= self.semantic_early_stopping_patience
        )
        if should_stop:
            self.semantic_early_stopping_stopped = True
            self.semantic_early_stopping_stopped_epoch = int(epoch)
            self.semantic_early_stopping_stop_reason = (
                "semantic_validation_patience"
            )
        return {
            "enabled": self.semantic_early_stopping_enabled,
            "metric": metric,
            "mode": self.semantic_selection_mode,
            "value": value,
            "best_value": self.best_semantic_metric,
            "is_best_semantic": improved,
            "bad_epochs": self.semantic_early_stopping_bad_epochs,
            "patience": self.semantic_early_stopping_patience,
            "min_delta": self.semantic_early_stopping_min_delta,
            "min_epochs": self.semantic_early_stopping_min_epochs,
            "should_stop": should_stop,
            "stop_reason": (
                self.semantic_early_stopping_stop_reason
                if should_stop
                else None
            ),
        }

    def train(
        self,
        epochs: Optional[int] = None,
        save_best: Optional[str] = None,
        save_best_assignment: Optional[str] = None,
        save_best_prediction: Optional[str] = None,
        save_best_semantic: Optional[str] = None,
        save_every: int = 0,
        latest_path: Optional[str] = None,
        log_json: Optional[str] = None,
        plot_output: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if self.freeze_backbone_epochs > 0 and self.start_epoch == 0 and self.initialization_info is None:
            raise RuntimeError(
                "offline_training.freeze_backbone_epochs requires --init-from (or a resumed "
                "checkpoint); refusing to freeze a randomly initialized backbone"
            )
        if self.train_only_head_prefixes and self.start_epoch == 0 and self.initialization_info is None:
            raise RuntimeError(
                "offline_training.train_only_head_prefixes requires --init-from (or a resumed "
                "checkpoint); refusing to probe a random frozen backbone"
            )
        if bool(
            getattr(self, "semantic_early_stopping_enabled", False)
            and getattr(self, "semantic_early_stopping_stopped", False)
        ):
            logger.info(
                "Semantic early stopping was already reached at epoch %s; "
                "no further epochs will run",
                self.semantic_early_stopping_stopped_epoch,
            )
            return self.history
        if epochs is None:
            epochs = int(self.config["offline_training"].get("epochs", 10))
        self._record_initialized_checkpoint_selection(
            save_best=save_best,
            save_best_assignment=save_best_assignment,
            save_best_prediction=save_best_prediction,
            save_best_semantic=save_best_semantic,
            log_json=log_json,
            plot_output=plot_output,
        )
        for epoch_idx in range(self.start_epoch, self.start_epoch + int(epochs)):
            training_stage = self._configure_training_stage(epoch_idx)
            started = time.time()
            train_losses = self.train_epoch()
            val_losses = self.eval_epoch()
            entry = {
                "epoch": int(epoch_idx + 1),
                "seconds": float(time.time() - started),
                "training_stage": training_stage,
                "train": train_losses,
            }
            if val_losses is not None:
                entry["val"] = val_losses
                active_heads = tuple(
                    str(value)
                    for value in getattr(self.model, "active_aux_heads", ())
                )
                if set(CANONICAL_CONSEQUENCE_HEADS).issubset(
                    set(active_heads)
                ):
                    validation_panel_sha256 = str(
                        (getattr(self, "dataset_info", {}) or {}).get(
                            "val_files_content_sha256", ""
                        )
                    )
                    entry["physical_head_evaluation_subject"] = (
                        build_aux_head_evaluation_subject(
                            _cpu_state_dict_snapshot(self.model),
                            self.config,
                            epoch=int(epoch_idx + 1),
                            validation_files_content_sha256=(
                                validation_panel_sha256
                            ),
                            metrics=val_losses,
                            heads=CANONICAL_CONSEQUENCE_HEADS,
                        )
                    )
            self.history.append(entry)
            if self.metric_logger is not None:
                payload = {
                    "epoch": int(epoch_idx + 1),
                    "epochs_total": int(self.start_epoch + int(epochs)),
                    "losses": train_losses,
                }
                if val_losses is not None:
                    payload["val_losses"] = val_losses
                self.metric_logger.log("training_epoch", payload)
            metric_losses = val_losses if val_losses is not None else train_losses
            current_metric = _metric_value(metric_losses, self.selection_metric)
            prediction_metric = _metric_value(metric_losses, self.prediction_selection_metric)
            assignment_metric = _metric_value(metric_losses, self.assignment_selection_metric)
            semantic_status = None
            semantic_tracking_requested = bool(
                save_best_semantic
                or getattr(self, "semantic_early_stopping_enabled", False)
            )
            if semantic_tracking_requested:
                if val_losses is None and getattr(
                    self, "semantic_early_stopping_enabled", False
                ):
                    raise RuntimeError(
                        "semantic early stopping requires validation metrics"
                    )
                if val_losses is not None and _metric_present(
                    val_losses, self.semantic_selection_metric
                ):
                    semantic_status = self._update_semantic_early_stopping(
                        val_losses,
                        epoch=int(epoch_idx + 1),
                        count_patience=bool(
                            self.semantic_early_stopping_enabled
                        ),
                    )
                elif getattr(
                    self, "semantic_early_stopping_enabled", False
                ):
                    raise KeyError(
                        "semantic early-stopping metric is absent from "
                        f"validation: {self.semantic_selection_metric}"
                    )
            is_best = bool(
                save_best
                and _metric_present(metric_losses, self.selection_metric)
                and _is_metric_better(current_metric, self.best_metric, self.selection_mode)
            )
            is_best_assignment = bool(
                save_best_assignment
                and _metric_present(metric_losses, self.assignment_selection_metric)
                and _is_metric_better(assignment_metric, self.best_assignment_metric, self.assignment_selection_mode)
            )
            # prediction_selection_metric used to be logged only -- the
            # prediction-best epoch was never checkpointed, so prediction-head
            # evaluations silently graded whatever epoch model_best*.pt held.
            is_best_prediction = bool(
                save_best_prediction
                and _metric_present(metric_losses, self.prediction_selection_metric)
                and _is_metric_better(prediction_metric, self.best_prediction_metric, self.prediction_selection_mode)
            )
            if is_best:
                self.best_metric = current_metric
            if is_best_assignment:
                self.best_assignment_metric = assignment_metric
            if is_best_prediction:
                self.best_prediction_metric = prediction_metric
            per_head_improved: List[str] = []
            for _prefix, _metric_name in self.per_head_best_metrics.items():
                if not _metric_present(metric_losses, _metric_name):
                    continue
                _value = _metric_value(metric_losses, _metric_name)
                if not _is_metric_better(
                    _value,
                    self.per_head_best_value.get(_prefix),
                    self.per_head_best_modes[_prefix],
                ):
                    if self.per_head_freeze_patience and _prefix not in self.per_head_frozen:
                        self.per_head_stale[_prefix] = (
                            self.per_head_stale.get(_prefix, 0) + 1
                        )
                        if self.per_head_stale[_prefix] >= self.per_head_freeze_patience:
                            _n = 0
                            for _name, _param in self.model.named_parameters():
                                if _name.startswith(_prefix):
                                    _param.requires_grad_(False)
                                    # _configure_training_stage() runs at the
                                    # TOP of every epoch and rewrites
                                    # requires_grad from _base_requires_grad, so
                                    # clearing the flag alone is undone one
                                    # epoch later and the head keeps training.
                                    # Measured: a head "frozen" at epoch 2 had
                                    # still moved 1.1e-2 by epoch 6, against a
                                    # bit-reproducible baseline.
                                    self._base_requires_grad[_name] = False
                                    _n += 1
                            # With requires_grad False from here on, backward
                            # never writes .grad, zero_grad(set_to_none=True)
                            # leaves it None, and Adam skips params without a
                            # gradient -- so the head stops updating without
                            # touching optimizer param groups.
                            self.per_head_frozen.add(_prefix)
                            logging.info(
                                "froze head %s at epoch %d after %d epochs "
                                "without improvement (best %.4f @ epoch %d, "
                                "%d tensors)",
                                _prefix,
                                int(entry.get("epoch", 0)),
                                self.per_head_stale[_prefix],
                                float(self.per_head_best_value.get(_prefix, float("nan"))),
                                int(self.per_head_best_epoch.get(_prefix, -1)),
                                _n,
                            )
                    continue
                self.per_head_stale[_prefix] = 0
                _snapshot = {
                    name: tensor.detach().clone().cpu()
                    for name, tensor in self.model.state_dict().items()
                    if name.startswith(_prefix)
                }
                if not _snapshot:
                    # A prefix matching nothing would silently record an empty
                    # "best", exactly the kind of no-op that reads as configured.
                    raise ValueError(
                        "offline_training.per_head_best_metrics prefix matched no "
                        f"parameter: {_prefix!r}"
                    )
                self.per_head_best_value[_prefix] = _value
                self.per_head_best_epoch[_prefix] = int(entry.get("epoch", 0))
                self.per_head_best_state[_prefix] = _snapshot
                per_head_improved.append(_prefix)
            entry["selection"] = {
                "metric": self.selection_metric,
                "mode": self.selection_mode,
                "value": current_metric,
                "prediction_metric": self.prediction_selection_metric,
                "prediction_mode": self.prediction_selection_mode,
                "prediction_value": prediction_metric,
                "assignment_metric": self.assignment_selection_metric,
                "assignment_mode": self.assignment_selection_mode,
                "assignment_value": assignment_metric,
                "is_best": is_best,
                "is_best_assignment": is_best_assignment,
                "is_best_prediction": is_best_prediction,
            }
            if semantic_status is not None:
                entry["selection"].update(
                    {
                        "semantic_metric": self.semantic_selection_metric,
                        "semantic_mode": self.semantic_selection_mode,
                        "semantic_value": semantic_status["value"],
                        "is_best_semantic": semantic_status[
                            "is_best_semantic"
                        ],
                    }
                )
                if self.semantic_early_stopping_enabled:
                    entry["semantic_early_stopping"] = semantic_status
                if (
                    self.semantic_early_stopping_enabled
                    and self.metric_logger is not None
                ):
                    self.metric_logger.log(
                        "training_semantic_early_stopping",
                        {"epoch": int(epoch_idx + 1), **semantic_status},
                    )
            if log_json:
                Path(log_json).write_text(json.dumps(self.history, indent=2, ensure_ascii=False), encoding="utf-8")
            if latest_path:
                self.save(latest_path, epoch=epoch_idx + 1)
            if save_best and is_best:
                self.save(save_best, epoch=epoch_idx + 1)
            if save_best_assignment and is_best_assignment:
                self.save(save_best_assignment, epoch=epoch_idx + 1)
            if save_best_prediction and is_best_prediction:
                self.save(save_best_prediction, epoch=epoch_idx + 1)
            if per_head_improved and (save_best_prediction or save_best):
                # Sidecar, not a full checkpoint: it holds only each head's own
                # best tensors plus provenance, so a downstream tool can splice
                # them onto any compatible checkpoint. Rewritten whenever any
                # head improves, so an interrupted run still leaves the best
                # weights seen so far.
                _anchor = Path(str(save_best_prediction or save_best))
                _sidecar = _anchor.with_name(f"{_anchor.stem}_per_head_best.pt")
                torch.save(
                    {
                        "schema": "per_head_best_snapshots.v1",
                        "metrics": dict(self.per_head_best_metrics),
                        "modes": dict(self.per_head_best_modes),
                        "best_value": dict(self.per_head_best_value),
                        "best_epoch": dict(self.per_head_best_epoch),
                        "state_by_prefix": self.per_head_best_state,
                    },
                    _sidecar,
                )
                logging.info(
                    "per-head best updated at epoch %d: %s",
                    epoch_idx + 1,
                    ", ".join(
                        f"{p}@{self.per_head_best_epoch[p]}"
                        f"={self.per_head_best_value[p]:.4f}"
                        for p in per_head_improved
                    ),
                )
            if (
                save_best_semantic
                and semantic_status is not None
                and semantic_status["is_best_semantic"]
            ):
                self.save(save_best_semantic, epoch=epoch_idx + 1)
            if save_every > 0 and (epoch_idx + 1) % save_every == 0 and latest_path:
                checkpoint_path = f"{Path(latest_path).with_suffix('')}_epoch_{epoch_idx + 1:03d}.pt"
                self.save(checkpoint_path, epoch=epoch_idx + 1)
            if plot_output:
                plot_teacher_training_history(self.history, plot_output)
            if semantic_status is not None and semantic_status["should_stop"]:
                logger.info(
                    "Stopped after complete epoch %d validation: %s=%g "
                    "best=%g bad_epochs=%d patience=%d",
                    int(epoch_idx + 1),
                    self.semantic_selection_metric,
                    semantic_status["value"],
                    semantic_status["best_value"],
                    semantic_status["bad_epochs"],
                    semantic_status["patience"],
                )
                break
        return self.history

    def _record_initialized_checkpoint_selection(
        self,
        *,
        save_best: Optional[str],
        save_best_assignment: Optional[str],
        save_best_prediction: Optional[str],
        log_json: Optional[str],
        plot_output: Optional[str],
        save_best_semantic: Optional[str] = None,
    ) -> None:
        """Grade an ``--init-from`` model as epoch 0 before any update.

        This is opt-in because it adds a validation pass.  Semantic residual
        adapters enable it so a weak adapter can never displace their common
        feature anchor merely because checkpoint selection started at epoch 1.
        """

        if not getattr(
            self, "include_initialized_checkpoint_in_selection", False
        ):
            return
        if self.start_epoch != 0:
            # A resumed checkpoint already carries the epoch-0 history and
            # best metrics from the original trajectory.
            return
        if self.initialization_info is None:
            raise RuntimeError(
                "initialized-checkpoint selection requires --init-from"
            )
        if any(int(entry.get("epoch", -1)) == 0 for entry in self.history):
            return
        if self.history:
            raise RuntimeError(
                "cannot insert initialized-checkpoint selection into non-empty history"
            )
        if self.val_loader is None:
            raise RuntimeError(
                "initialized-checkpoint selection requires a validation split"
            )

        started = time.time()
        val_losses = self.eval_epoch()
        if val_losses is None:
            raise RuntimeError(
                "initialized-checkpoint selection produced no validation metrics"
            )
        current_metric = _metric_value(val_losses, self.selection_metric)
        prediction_metric = _metric_value(
            val_losses, self.prediction_selection_metric
        )
        assignment_metric = _metric_value(
            val_losses, self.assignment_selection_metric
        )
        semantic_status = None
        semantic_tracking_requested = bool(
            save_best_semantic
            or getattr(self, "semantic_early_stopping_enabled", False)
        )
        if semantic_tracking_requested and _metric_present(
            val_losses, self.semantic_selection_metric
        ):
            semantic_status = self._update_semantic_early_stopping(
                val_losses,
                epoch=0,
                count_patience=False,
            )
        elif getattr(self, "semantic_early_stopping_enabled", False):
            raise KeyError(
                "semantic early-stopping metric is absent from validation: "
                f"{self.semantic_selection_metric}"
            )
        is_best = bool(
            save_best
            and _metric_present(val_losses, self.selection_metric)
            and _is_metric_better(
                current_metric, self.best_metric, self.selection_mode
            )
        )
        is_best_assignment = bool(
            save_best_assignment
            and _metric_present(val_losses, self.assignment_selection_metric)
            and _is_metric_better(
                assignment_metric,
                self.best_assignment_metric,
                self.assignment_selection_mode,
            )
        )
        is_best_prediction = bool(
            save_best_prediction
            and _metric_present(val_losses, self.prediction_selection_metric)
            and _is_metric_better(
                prediction_metric,
                self.best_prediction_metric,
                self.prediction_selection_mode,
            )
        )
        if is_best:
            self.best_metric = current_metric
        if is_best_assignment:
            self.best_assignment_metric = assignment_metric
        if is_best_prediction:
            self.best_prediction_metric = prediction_metric

        entry = {
            "epoch": 0,
            "seconds": float(time.time() - started),
            "training_stage": "initialized_anchor",
            "train": {},
            "val": val_losses,
            "selection": {
                "metric": self.selection_metric,
                "mode": self.selection_mode,
                "value": current_metric,
                "prediction_metric": self.prediction_selection_metric,
                "prediction_mode": self.prediction_selection_mode,
                "prediction_value": prediction_metric,
                "assignment_metric": self.assignment_selection_metric,
                "assignment_mode": self.assignment_selection_mode,
                "assignment_value": assignment_metric,
                "is_best": is_best,
                "is_best_assignment": is_best_assignment,
                "is_best_prediction": is_best_prediction,
                "initialized_checkpoint_candidate": True,
            },
        }
        active_heads = tuple(
            str(value)
            for value in getattr(self.model, "active_aux_heads", ())
        )
        if set(CANONICAL_CONSEQUENCE_HEADS).issubset(set(active_heads)):
            entry["physical_head_evaluation_subject"] = (
                build_aux_head_evaluation_subject(
                    _cpu_state_dict_snapshot(self.model),
                    self.config,
                    epoch=0,
                    validation_files_content_sha256=str(
                        (getattr(self, "dataset_info", {}) or {}).get(
                            "val_files_content_sha256", ""
                        )
                    ),
                    metrics=val_losses,
                    heads=CANONICAL_CONSEQUENCE_HEADS,
                )
            )
        if semantic_status is not None:
            entry["selection"].update(
                {
                    "semantic_metric": self.semantic_selection_metric,
                    "semantic_mode": self.semantic_selection_mode,
                    "semantic_value": semantic_status["value"],
                    "is_best_semantic": semantic_status[
                        "is_best_semantic"
                    ],
                }
            )
            if self.semantic_early_stopping_enabled:
                entry["semantic_early_stopping"] = {
                    **semantic_status,
                    "initialized_checkpoint_candidate": True,
                }
        self.history.append(entry)
        if self.metric_logger is not None:
            self.metric_logger.log(
                "training_initialized_checkpoint_selection",
                {"epoch": 0, "val_losses": val_losses},
            )
        if log_json:
            Path(log_json).write_text(
                json.dumps(self.history, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if save_best and is_best:
            self.save(save_best, epoch=0)
        if save_best_assignment and is_best_assignment:
            self.save(save_best_assignment, epoch=0)
        if save_best_prediction and is_best_prediction:
            self.save(save_best_prediction, epoch=0)
        if (
            save_best_semantic
            and semantic_status is not None
            and semantic_status["is_best_semantic"]
        ):
            self.save(save_best_semantic, epoch=0)
        if plot_output:
            plot_teacher_training_history(self.history, plot_output)

    def _configure_training_stage(self, epoch_idx: int) -> str:
        """Apply the configured warmup freeze schedule for one absolute epoch."""
        self._training_epoch_index = int(epoch_idx)
        warmup = int(epoch_idx) < self.freeze_backbone_epochs
        stage = "warmup" if warmup else "full"
        trainable = 0
        total = 0
        matched_prefixes = set()
        for name, parameter in self.model.named_parameters():
            base = self._base_requires_grad.get(name, True)
            if warmup:
                matching = [prefix for prefix in self.warmup_trainable_prefixes if name.startswith(prefix)]
                requires_grad = bool(base and matching)
                matched_prefixes.update(matching)
            else:
                requires_grad = bool(base)
            if isinstance(parameter, UninitializedParameter):
                parameter.requires_grad = requires_grad
            else:
                parameter.requires_grad_(requires_grad)
                total += parameter.numel()
                if requires_grad:
                    trainable += parameter.numel()
        if warmup:
            missing = sorted(set(self.warmup_trainable_prefixes) - matched_prefixes)
            if missing:
                raise ValueError(f"warmup_trainable_prefixes matched no parameters: {missing}")
        if self._training_stage != stage:
            logger.info(
                "Training stage=%s epoch=%d trainable_parameters=%d/%d",
                stage,
                int(epoch_idx) + 1,
                trainable,
                total,
            )
            self._training_stage = stage
        return stage

    def initialize_from(
        self,
        path: str,
        *,
        expand_frontier_input: bool = False,
        allow_new_head_prefixes: Optional[Sequence[str]] = None,
        allow_retired_source_keys: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Initialize model weights only, leaving optimizer/history freshly reset.

        ``expand_frontier_input`` permits exactly one architecture drift: the
        first frontier encoder weight may grow from ``[out, D]`` to
        ``[out, D+1]``. Existing columns are copied and the new column is zero,
        so a zero-valued new feature preserves the source model function.
        """
        if is_controlled_ablation_config(self.config):
            raise RuntimeError(
                "ablation_full_retrain/controlled ablation forbids --init-from; "
                "start this arm from its own fresh initialization"
            )
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        checkpoint_state = checkpoint.get("model_state_dict", checkpoint)
        if not isinstance(checkpoint_state, dict):
            raise TypeError(f"Checkpoint {path} has no model state dict")
        raw_parent_aux_contract = (
            checkpoint.get("aux_contract") if isinstance(checkpoint, Mapping) else None
        )
        if raw_parent_aux_contract is not None and not isinstance(
            raw_parent_aux_contract, Mapping
        ):
            raise TypeError("init-from checkpoint aux_contract must be a mapping")
        parent_aux_contract = (
            None
            if raw_parent_aux_contract is None
            else dict(raw_parent_aux_contract)
        )
        parent_checkpoint_sha256 = _file_sha256_if_present(Path(path))
        current_state = self.model.state_dict()
        adapted_state: Dict[str, torch.Tensor] = {}
        expanded_keys = []
        retired_source_keys = []
        unexpected_keys = []
        incompatible_keys = []
        frontier_weight_key = "encoder.frontier_encoder.0.weight"
        allowed_prefixes = tuple(
            str(prefix)
            for prefix in (
                getattr(self, "allow_new_head_prefixes", ())
                if allow_new_head_prefixes is None
                else allow_new_head_prefixes
            )
        )
        allowed_retired_keys = tuple(
            str(key)
            for key in (
                getattr(self, "allow_retired_source_keys", ())
                if allow_retired_source_keys is None
                else allow_retired_source_keys
            )
        )
        if any(not key.strip() for key in allowed_retired_keys):
            raise ValueError("allow_retired_source_keys cannot contain empty keys")
        if len(set(allowed_retired_keys)) != len(allowed_retired_keys):
            raise ValueError("allow_retired_source_keys cannot contain duplicates")
        still_current = sorted(set(allowed_retired_keys) & set(current_state))
        if still_current:
            raise RuntimeError(
                "allow_retired_source_keys contains parameters that still exist "
                f"in the target model: {still_current}"
            )
        allowed_retired_key_set = set(allowed_retired_keys)

        def is_allowed_new_key(key: str) -> bool:
            return any(key.startswith(prefix) for prefix in allowed_prefixes)

        for key, value in checkpoint_state.items():
            current_value = current_state.get(key)
            if current_value is None:
                if key in allowed_retired_key_set:
                    retired_source_keys.append(key)
                    continue
                unexpected_keys.append(key)
                continue
            if isinstance(current_value, UninitializedParameter):
                adapted_state[key] = value
                continue
            current_shape = tuple(current_value.shape)
            value_shape = tuple(value.shape)
            if current_shape == value_shape:
                adapted_state[key] = value
                continue
            can_expand = (
                expand_frontier_input
                and key == frontier_weight_key
                and len(current_shape) == 2
                and len(value_shape) == 2
                and current_shape[0] == value_shape[0]
                and current_shape[1] == value_shape[1] + 1
            )
            if can_expand:
                expanded = torch.zeros_like(current_value)
                expanded[:, : value_shape[1]].copy_(value.to(device=expanded.device, dtype=expanded.dtype))
                adapted_state[key] = expanded
                expanded_keys.append(key)
            elif is_allowed_new_key(key):
                continue
            else:
                incompatible_keys.append((key, value_shape, current_shape))

        missing_source_keys = sorted(
            key
            for key in set(current_state) - set(checkpoint_state)
            if not is_allowed_new_key(key)
        )
        if unexpected_keys or incompatible_keys or missing_source_keys:
            raise RuntimeError(
                "init-from checkpoint is not architecture-compatible: "
                f"unexpected={unexpected_keys}, incompatible={incompatible_keys}, "
                f"missing_source={missing_source_keys}"
            )
        if expand_frontier_input and expanded_keys != [frontier_weight_key]:
            raise RuntimeError(
                "--init-expand-frontier-input requested but the expected 19->20 "
                f"frontier weight expansion did not occur: expanded={expanded_keys}"
            )
        load_result = self.model.load_state_dict(adapted_state, strict=False)
        disallowed_missing = [
            key for key in load_result.missing_keys if not is_allowed_new_key(key)
        ]
        if disallowed_missing or load_result.unexpected_keys:
            raise RuntimeError(f"strict init-from load failed: {load_result}")

        active_aux_heads = tuple(
            str(value) for value in getattr(self.model, "active_aux_heads", ())
        )
        current_aux_hashes = _aux_head_hashes(
            self.model, heads=active_aux_heads
        )
        source_aux_hashes = _aux_head_hashes(
            self.model,
            state_dict=checkpoint_state,
            heads=active_aux_heads,
        )
        parent_deployable_heads: tuple[str, ...] = ()
        inherited_aux_heads: list[str] = []
        if parent_aux_contract is not None:
            parent_deployable_heads = _parent_deployable_aux_heads(
                parent_aux_contract
            )
            declared_hashes = _declared_aux_head_tensor_hashes(
                parent_aux_contract
            )
            declared_source_hashes = _aux_head_hashes(
                self.model,
                state_dict=checkpoint_state,
                heads=tuple(declared_hashes),
            )
            for head, declared_digest in declared_hashes.items():
                actual_digest = (declared_source_hashes.get(head) or {}).get(
                    "tensor_sha256"
                )
                if actual_digest != declared_digest:
                    raise RuntimeError(
                        "init-from checkpoint aux_contract tensor hash mismatch "
                        f"for head {head!r}: declared={declared_digest}, "
                        f"actual={actual_digest}"
                    )
            if _is_scorehead_only_aux_calibration(self):
                required_acceptance = tuple(
                    head
                    for head in CANONICAL_CONSEQUENCE_HEADS
                    if head in set(active_aux_heads)
                )
                acceptance_report = validate_head_acceptance_bindings(
                    parent_aux_contract,
                    self.model.state_dict(),
                    self.config,
                    required_heads=required_acceptance,
                )
                if not acceptance_report["all_required_valid"]:
                    raise RuntimeError(
                        "ScoreHead-only initialization requires content-bound "
                        "acceptance for every active physical head; "
                        f"missing={acceptance_report['missing_required_heads']} "
                        f"invalid={acceptance_report['invalid_heads']}"
                    )
            deployable_set = set(parent_deployable_heads)
            for head in active_aux_heads:
                if head not in deployable_set:
                    continue
                source_row = source_aux_hashes.get(head) or {}
                current_row = current_aux_hashes.get(head) or {}
                if (
                    int(source_row.get("tensor_count", 0)) > 0
                    and source_row.get("tensor_count")
                    == current_row.get("tensor_count")
                    and source_row.get("tensor_sha256")
                    == current_row.get("tensor_sha256")
                ):
                    inherited_aux_heads.append(head)
            if _is_scorehead_only_aux_calibration(self):
                missing_inherited = [
                    head
                    for head in active_aux_heads
                    if head not in inherited_aux_heads
                ]
                if missing_inherited:
                    raise RuntimeError(
                        "ScoreHead-only calibration requires every active auxiliary "
                        "head to be deployable and inherited bit-exactly from the "
                        f"parent checkpoint; missing={missing_inherited}"
                    )

        self.start_epoch = 0
        self.best_metric = None
        self.best_assignment_metric = None
        self.best_prediction_metric = None
        self.best_semantic_metric = None
        self.semantic_early_stopping_bad_epochs = 0
        self.semantic_early_stopping_stopped = False
        self.semantic_early_stopping_stopped_epoch = None
        self.semantic_early_stopping_stop_reason = None
        self.history = []
        self.loaded_aux_contract = None
        self.inherited_aux_contract = parent_aux_contract
        self.parent_checkpoint_sha256 = parent_checkpoint_sha256
        self._inherited_aux_heads = tuple(inherited_aux_heads)
        self._aux_deployable_baseline_heads = tuple(inherited_aux_heads)
        self._previous_current_stage_supervised_heads = ()
        self._previous_updated_parameter_heads = ()
        self._inherited_aux_head_hashes = {
            head: dict(current_aux_hashes[head])
            for head in inherited_aux_heads
        }
        self._aux_head_initial_hashes = current_aux_hashes
        self._aux_supervised_cells = {}
        # Model construction consumes a shape-dependent number of random
        # draws. Reset after loading so architecture ablations initialized
        # from the same checkpoint use identical shuffling and dropout RNG.
        training_seed = int(getattr(self, "dataset_info", {}).get("seed", 0))
        random.seed(training_seed)
        torch.manual_seed(training_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(training_seed)
        self.initialization_info = {
            "path": str(path),
            "source_sha256": parent_checkpoint_sha256,
            "parent_checkpoint_sha256": parent_checkpoint_sha256,
            "source_epoch": int(checkpoint.get("epoch", 0)) if isinstance(checkpoint, dict) else 0,
            "source_aux_contract_present": parent_aux_contract is not None,
            "source_deployable_aux_heads": list(parent_deployable_heads),
            "inherited_aux_heads": list(inherited_aux_heads),
            "inherited_aux_head_tensor_sha256": {
                head: current_aux_hashes[head]["tensor_sha256"]
                for head in inherited_aux_heads
            },
            "expand_frontier_input": bool(expand_frontier_input),
            "expanded_keys": expanded_keys,
            "allow_new_head_prefixes": list(allowed_prefixes),
            "allow_retired_source_keys": list(allowed_retired_keys),
            "retired_source_keys": sorted(retired_source_keys),
            "unmatched_retired_source_keys": sorted(
                allowed_retired_key_set - set(retired_source_keys)
            ),
            "fresh_keys": sorted(key for key in load_result.missing_keys if is_allowed_new_key(key)),
            "loaded_keys": len(adapted_state),
            "optimizer_restored": False,
            "history_restored": False,
            "training_rng_seed": training_seed,
        }
        logger.info("Initialized model weights from %s: %s", path, self.initialization_info)
        return dict(self.initialization_info)

    def save(self, path: str, epoch: Optional[int] = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if epoch is not None:
            checkpoint_epoch = int(epoch)
        elif self.history:
            checkpoint_epoch = int(
                self.history[-1].get("epoch", len(self.history))
            )
        else:
            checkpoint_epoch = 0
        checkpoint_device = getattr(self, "device", None)
        if checkpoint_device is None:
            checkpoint_device = next(
                (parameter.device for parameter in self.model.parameters()),
                torch.device("cpu"),
            )
        model_snapshot = _cpu_state_dict_snapshot(self.model)
        aux_contract_snapshot = self._build_aux_contract(
            state_dict=model_snapshot
        )
        torch.save(
            {
                "epoch": checkpoint_epoch,
                "best_metric": self.best_metric,
                "best_assignment_metric": self.best_assignment_metric,
                "best_prediction_metric": self.best_prediction_metric,
                "best_semantic_metric": getattr(
                    self, "best_semantic_metric", None
                ),
                "semantic_early_stopping_state": (
                    self._semantic_early_stopping_state()
                ),
                "history": self.history,
                "dataset": _dataset_info_with_resolved_config_provenance(
                    self.dataset_info,
                    self.config,
                ),
                "initialization": getattr(self, "initialization_info", None),
                "reachability_anchor_reset": getattr(
                    self, "reachability_prior_reset", None
                ),
                "detour_anchor_reset": getattr(
                    self, "detour_anchor_reset", None
                ),
                "semantic_residual_scale_anchor": getattr(
                    self, "semantic_residual_scale_anchor", None
                ),
                "travel_analytic_anchor": getattr(
                    self, "travel_analytic_anchor", None
                ),
                "model_state_dict": model_snapshot,
                "optimizer_state_dict": self.optimizer.state_dict(),
                "lr_scheduler_state_dict": (
                    self.lr_scheduler.state_dict()
                    if getattr(self, "lr_scheduler", None) is not None
                    else None
                ),
                "total_optimizer_steps": int(getattr(self, "total_optimizer_steps", 0)),
                "config": self.config,
                "ablation_training_contract": build_ablation_training_contract(
                    self.config,
                    dataset_info=getattr(self, "dataset_info", None),
                ),
                "aux_contract": aux_contract_snapshot,
                "outcome_decomposed_score_contract": (
                    self.model.outcome_decomposed_score.contract()
                    if getattr(
                        self.model, "outcome_decomposed_score", None
                    )
                    is not None
                    else None
                ),
                "consequence_score_fusion_contract": (
                    self.model.consequence_score_fusion.contract()
                    if getattr(
                        self.model, "consequence_score_fusion", None
                    )
                    is not None
                    else None
                ),
                "consequence_conditioned_score_head_contract": (
                    self.model.consequence_conditioned_score_head.contract()
                    if getattr(
                        self.model,
                        "consequence_conditioned_score_head",
                        None,
                    )
                    is not None
                    else None
                ),
                "four_consequence_teacher_score_contract": (
                    four_consequence_teacher_contract(self.config)
                ),
                "training_rng_state": _capture_training_rng_state(
                    torch.device(checkpoint_device)
                ),
                "training_shuffle_rng_state": (
                    getattr(self, "train_shuffle_generator").get_state().cpu()
                    if getattr(self, "train_shuffle_generator", None) is not None
                    else None
                ),
                "camera_dropout_rng_state": (
                    self.model.camera_evidence_v12._rng.getstate()
                    if getattr(self.model, "camera_evidence_v12", None) is not None
                    and hasattr(self.model.camera_evidence_v12, "_rng")
                    else None
                ),
            },
            path,
        )
        logger.info("Saved checkpoint to %s", path)

    def load(self, path: str, *, require_rng_state: bool = False) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        checkpoint_config = checkpoint.get("config") or {}
        current_config = getattr(self, "config", {}) or {}
        exact_ablation_resume = bool(
            is_controlled_ablation_config(current_config)
            or is_controlled_ablation_config(checkpoint_config)
        )
        if exact_ablation_resume:
            require_matching_ablation_training_contract(
                current_config=current_config,
                checkpoint_config=checkpoint_config,
                checkpoint_contract=checkpoint.get(
                    "ablation_training_contract"
                ),
                current_dataset_info=getattr(self, "dataset_info", None),
            )
            if checkpoint.get("initialization") is not None:
                raise RuntimeError(
                    "controlled ablation checkpoint must not originate from --init-from"
                )
            if checkpoint.get("training_rng_state") is None:
                raise RuntimeError(
                    "controlled ablation exact resume requires training_rng_state"
                )
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        else:
            self._load_legacy_resume_state(checkpoint, path)

        self.start_epoch = int(checkpoint.get("epoch", 0))
        self.best_metric = checkpoint.get("best_metric")
        self.best_assignment_metric = checkpoint.get("best_assignment_metric")
        self.best_prediction_metric = checkpoint.get("best_prediction_metric")
        self._restore_semantic_early_stopping_state(checkpoint)
        self.initialization_info = checkpoint.get("initialization")
        raw_loaded_aux_contract = checkpoint.get("aux_contract")
        if raw_loaded_aux_contract is not None and not isinstance(
            raw_loaded_aux_contract, Mapping
        ):
            raise TypeError("checkpoint aux_contract must be a mapping")
        if raw_loaded_aux_contract is None:
            self.loaded_aux_contract = None
        else:
            acceptance_report = validate_head_acceptance_bindings(
                raw_loaded_aux_contract,
                self.model.state_dict(),
                self.config,
                required_heads=(),
            )
            if (
                isinstance(
                    raw_loaded_aux_contract.get("head_acceptance"), Mapping
                )
                and acceptance_report["invalid_heads"]
            ):
                raise RuntimeError(
                    "checkpoint physical-head acceptance does not match its "
                    f"loaded runtime: {acceptance_report['invalid_heads']}"
                )
            self.loaded_aux_contract = reconcile_head_acceptance_bindings(
                raw_loaded_aux_contract,
                self.model.state_dict(),
                self.config,
            )
        self.inherited_aux_contract = None
        self._aux_supervised_cells = {}
        active_aux_heads = tuple(
            str(value) for value in getattr(self.model, "active_aux_heads", ())
        )
        current_aux_hashes = _aux_head_hashes(
            self.model, heads=active_aux_heads
        )
        if self.loaded_aux_contract is None:
            self.parent_checkpoint_sha256 = None
            self._inherited_aux_heads = ()
            self._aux_deployable_baseline_heads = ()
            self._previous_current_stage_supervised_heads = ()
            self._previous_updated_parameter_heads = ()
            self._inherited_aux_head_hashes = {}
        else:
            self.parent_checkpoint_sha256 = self.loaded_aux_contract.get(
                "parent_checkpoint_sha256"
            )
            self._inherited_aux_heads = tuple(
                _ordered_aux_head_subset(
                    active_aux_heads,
                    self.loaded_aux_contract.get("inherited_heads", ()),
                )
            )
            self._aux_deployable_baseline_heads = tuple(
                _ordered_aux_head_subset(
                    active_aux_heads,
                    _parent_deployable_aux_heads(self.loaded_aux_contract),
                )
            )
            previous_supervised = self.loaded_aux_contract.get(
                "current_stage_supervised_heads"
            )
            if previous_supervised is None:
                # Legacy contracts cannot distinguish inherited deployment from
                # supervision in the saved trajectory. Preserve their old meaning.
                previous_supervised = self.loaded_aux_contract.get(
                    "trained_heads", ()
                )
            self._previous_current_stage_supervised_heads = tuple(
                _ordered_aux_head_subset(active_aux_heads, previous_supervised)
            )
            self._previous_updated_parameter_heads = tuple(
                _ordered_aux_head_subset(
                    active_aux_heads,
                    self.loaded_aux_contract.get(
                        "updated_parameter_heads", ()
                    ),
                )
            )
            loaded_head_provenance = self.loaded_aux_contract.get(
                "head_training_provenance"
            )
            if not isinstance(loaded_head_provenance, Mapping):
                loaded_head_provenance = {}
            self._inherited_aux_head_hashes = {}
            for head in self._inherited_aux_heads:
                current_row = dict(current_aux_hashes.get(head) or {})
                provenance_row = loaded_head_provenance.get(head)
                if isinstance(provenance_row, Mapping):
                    parent_digest = provenance_row.get(
                        "parent_tensor_sha256"
                    )
                    if parent_digest is not None:
                        current_row["tensor_sha256"] = str(parent_digest)
                self._inherited_aux_head_hashes[head] = current_row
            for head in self._previous_current_stage_supervised_heads:
                provenance_row = loaded_head_provenance.get(head)
                raw_count = (
                    provenance_row.get("supervised_cells", 1)
                    if isinstance(provenance_row, Mapping)
                    else 1
                )
                self._aux_supervised_cells[head] = max(int(raw_count), 1)
        self._aux_head_initial_hashes = current_aux_hashes
        self.history = list(checkpoint.get("history", []))
        rng_state = checkpoint.get("training_rng_state")
        if rng_state is None:
            self.resume_rng_info = {
                "schema": None,
                "restored": False,
                "reason": "legacy_checkpoint_missing_training_rng_state",
            }
            if require_rng_state or exact_ablation_resume:
                raise RuntimeError(
                    "exact resume requires checkpoint training_rng_state"
                )
            logger.warning(
                "Checkpoint %s lacks training RNG state; resumed stochastic "
                "trajectory is not exact",
                path,
            )
        else:
            self.resume_rng_info = {
                **_restore_training_rng_state(rng_state, self.device),
                "restored": True,
            }
        shuffle_rng_state = checkpoint.get("training_shuffle_rng_state")
        train_shuffle_generator = getattr(
            self, "train_shuffle_generator", None
        )
        if train_shuffle_generator is not None:
            if not torch.is_tensor(shuffle_rng_state):
                if require_rng_state or exact_ablation_resume:
                    raise RuntimeError(
                        "exact resume requires checkpoint training_shuffle_rng_state"
                    )
                self.resume_rng_info["shuffle_generator_restored"] = False
            else:
                train_shuffle_generator.set_state(shuffle_rng_state.cpu())
                self.resume_rng_info["shuffle_generator_restored"] = True
        elif shuffle_rng_state is not None:
            raise RuntimeError(
                "checkpoint has a fixed shuffle generator but current config does not"
            )
        self.total_optimizer_steps = int(checkpoint.get("total_optimizer_steps", 0))
        sched_state = checkpoint.get("lr_scheduler_state_dict")
        if getattr(self, "lr_scheduler", None) is not None:
            if sched_state is not None:
                self.lr_scheduler.load_state_dict(sched_state)
                self.resume_rng_info["lr_scheduler_restored"] = True
            else:
                if require_rng_state or exact_ablation_resume:
                    raise RuntimeError(
                        "exact resume requires checkpoint lr_scheduler_state_dict"
                    )
                self.resume_rng_info["lr_scheduler_restored"] = False
        cam_mod = getattr(self.model, "camera_evidence_v12", None)
        cam_rng_state = checkpoint.get("camera_dropout_rng_state")
        if cam_mod is not None and hasattr(cam_mod, "_rng"):
            if cam_rng_state is not None:
                cam_mod._rng.setstate(cam_rng_state)
                self.resume_rng_info["camera_dropout_rng_restored"] = True
            else:
                if require_rng_state or exact_ablation_resume:
                    raise RuntimeError(
                        "exact resume requires checkpoint camera_dropout_rng_state"
                    )
                self.resume_rng_info["camera_dropout_rng_restored"] = False
        logger.info(
            "Loaded checkpoint from %s at epoch %d rng_restored=%s",
            path,
            self.start_epoch,
            self.resume_rng_info.get("restored"),
        )

    def _load_legacy_resume_state(
        self, checkpoint: Mapping[str, Any], path: str
    ) -> None:
        """Preserve the historical drift-tolerant loader for non-ablation runs."""

        current_state = self.model.state_dict()
        checkpoint_state = checkpoint["model_state_dict"]
        filtered_state = {}
        skipped_keys = []
        for key, value in checkpoint_state.items():
            current_value = current_state.get(key)
            if current_value is None:
                continue
            if isinstance(current_value, UninitializedParameter):
                filtered_state[key] = value
                continue
            try:
                current_shape = tuple(current_value.shape)
                value_shape = tuple(value.shape)
            except Exception:
                skipped_keys.append(key)
                continue
            if current_shape != value_shape:
                skipped_keys.append(key)
                continue
            filtered_state[key] = value
        load_result = self.model.load_state_dict(filtered_state, strict=False)
        if skipped_keys or load_result.missing_keys or load_result.unexpected_keys:
            logger.warning(
                "Loaded checkpoint %s with state-dict drift: skipped_keys=%s missing_keys=%s unexpected_keys=%s",
                path,
                skipped_keys,
                load_result.missing_keys,
                load_result.unexpected_keys,
            )
        try:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except Exception as exc:
            logger.warning("Loaded checkpoint %s with optimizer drift: %s", path, exc)
