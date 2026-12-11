"""Content-bound acceptance contracts for the four physical consequence heads.

``validated_heads`` used to be a free-standing list copied from parent
checkpoints.  That made it possible for a later training stage to change a
physical producer while retaining the old PASS label.  This module makes the
runtime subject of every accepted head explicit and reproducible.

The subject is deliberately broader than the head's final MLP.  It binds the
shared producer state, physical runtime configuration and, for the inline
Switch head, the three expert heads on which its forward pass depends.
Downstream ScoreHead-only modules are excluded so a proven frozen-physical
calibration can preserve acceptance bit-exactly.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional, Sequence

import torch

from graph_scorer.training.joint_all_head_provenance import canonical_sha256


ACCEPTANCE_SCHEMA = "consequence_head_acceptance_bindings.v1"
RUNTIME_SUBJECT_SCHEMA = "consequence_head_runtime_subject.v1"
EVALUATION_SUBJECT_SCHEMA = "consequence_head_evaluation_subject.v1"

CANONICAL_HEADS = (
    "opportunity",
    "travel_cost_residual",
    "comm_residual",
    "physical_switch",
)

# Only selectors which execute these fixed gates may issue formal physical
# acceptance.  Adding a future selector is an explicit schema migration, not
# a free-form metadata string.
SELECTOR_GATES = {
    "four_consequence_physical_checkpoint_selection.v19": {
        "opportunity": {
            "opportunity_physical_rmse_over_std": ("max", 0.60),
            "opportunity_rank_acc": ("min", 0.78),
        },
        "travel_cost_residual": {
            "travel_cost_rmse_over_std": ("max", 0.60),
            "travel_cost_rank_acc": ("min", 0.78),
        },
        "comm_residual": {
            "comm_risk_rmse_over_std": ("max", 0.85),
            "comm_risk_rank_acc": ("min", 0.60),
        },
        "physical_switch": {
            "physical_switch_risk_rmse_over_std": ("max", 0.85),
            "physical_switch_risk_rank_acc": ("min", 0.60),
        },
    },
    "four_consequence_physical_checkpoint_selection.v25": {
        "opportunity": {
            "opportunity_physical_rmse_over_std": ("max", 0.60),
            "opportunity_rank_acc": ("min", 0.78),
        },
        "travel_cost_residual": {
            "travel_cost_rmse_over_std": ("max", 0.60),
            "travel_cost_rank_acc": ("min", 0.78),
        },
        "comm_residual": {
            "comm_risk_rmse_over_std": ("max", 0.85),
            "comm_risk_rank_acc": ("min", 0.60),
        },
        "physical_switch": {
            "physical_switch_risk_rmse_over_std": ("max", 0.85),
            "physical_switch_risk_rank_acc": ("min", 0.60),
        },
    },
    "four_consequence_coverage_checkpoint_selection.v26": {
        "opportunity": {
            "opportunity_physical_rmse_over_std": ("max", 0.60),
            "opportunity_rank_acc": ("min", 0.78),
        },
    },
    "four_consequence_switch_profile_checkpoint_selection.v25b": {
        "physical_switch": {
            "physical_switch_risk_rmse_over_std": ("max", 0.85),
            "physical_switch_risk_rank_acc": ("min", 0.60),
        },
    },
}

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_RUNTIME_IMPLEMENTATION_FILES = (
    "assignment.py",
    "consequence_inputs.py",
    "physical_switch.py",
    "travel_cost.py",
    "model/aux_features.py",
    "model/heads.py",
    "model/scorer.py",
    "model/spatial_completion.py",
)
_EVALUATION_IMPLEMENTATION_FILES = (
    "assignment.py",
    "training/teacher_trainer.py",
    "training/v22_losses.py",
)

HEAD_PREFIXES = {
    "opportunity": (
        "aux_delta_opportunity_head.",
        "aux_delta_opportunity_hurdle_head.",
    ),
    "travel_cost_residual": ("aux_travel_cost_residual_head.",),
    "comm_residual": ("aux_comm_residual_head.",),
    "physical_switch": ("aux_physical_switch_head.",),
}

# The deployed physical Switch reuses the other three predictions as inline
# expert evidence.  Updating any expert therefore invalidates an older Switch
# acceptance even when every aux_physical_switch_head tensor is unchanged.
HEAD_DEPENDENCIES = {
    "opportunity": (),
    "travel_cost_residual": (),
    "comm_residual": (),
    "physical_switch": (
        "opportunity",
        "travel_cost_residual",
        "comm_residual",
    ),
}

# These modules consume physical outputs or score_mid only after every
# physical prediction has been produced.  They may be calibrated without
# changing the physical runtime subject.
DOWNSTREAM_ONLY_PREFIXES = (
    "score_head.",
    "private_score_head.",
    "outcome_decomposed_score.",
    "consequence_score_fusion.",
    "consequence_conditioned_score_head.",
    "consequence_neutral_base_adapter.",
)

# Despite their historical ``aux_`` name, these modules refine the shared
# pair representation before every physical head and are therefore part of
# the shared producer subject.
SHARED_AUX_PREFIXES = (
    "aux_pair_proj.",
    "aux_pair_norm.",
)

_DOWNSTREAM_MODEL_CONFIG_PREFIXES = (
    "score_head_",
    "private_score_",
    "outcome_decomposed_score_",
    "consequence_score_fusion_",
    "consequence_conditioned_score_head_",
    "consequence_neutral_base_adapter_",
)


def _canonical_head(value: Any) -> str:
    head = str(value)
    if head not in CANONICAL_HEADS:
        raise ValueError(f"unsupported canonical consequence head: {head!r}")
    return head


def canonical_head_tuple(values: Iterable[Any]) -> tuple[str, ...]:
    """Return an exact canonical tuple and reject aliases or duplicates."""

    result = tuple(_canonical_head(value) for value in values)
    if len(set(result)) != len(result):
        raise ValueError("canonical consequence head sequence contains duplicates")
    return tuple(head for head in CANONICAL_HEADS if head in set(result))


def _is_sha256(value: Any) -> bool:
    text = str(value or "")
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _require_sha256(value: Any, label: str) -> str:
    text = str(value or "")
    if not _is_sha256(text):
        raise ValueError(f"{label} must be a lowercase hexadecimal SHA256")
    return text


def _source_manifest(relative_paths: Sequence[str]) -> Dict[str, Any]:
    rows = []
    for relative in relative_paths:
        path = (_PACKAGE_ROOT / relative).resolve()
        try:
            path.relative_to(_PACKAGE_ROOT)
        except ValueError as error:  # pragma: no cover - constant invariant
            raise RuntimeError(f"implementation path escapes package: {relative}") from error
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append(
            {
                "relative_path": str(relative),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return {
        "files": rows,
        "manifest_sha256": canonical_sha256(rows),
    }


def runtime_implementation_manifest() -> Dict[str, Any]:
    """Content identity of code which can change physical predictions."""

    return _source_manifest(_RUNTIME_IMPLEMENTATION_FILES)


def evaluation_implementation_manifest() -> Dict[str, Any]:
    """Content identity of code which computes physical acceptance metrics."""

    return _source_manifest(_EVALUATION_IMPLEMENTATION_FILES)


def _selector_gate_failures(
    head: str,
    evidence: Mapping[str, Any],
) -> list[str]:
    canonical = _canonical_head(head)
    schema = str(evidence.get("selector_schema") or "")
    selectors = SELECTOR_GATES.get(schema)
    if not isinstance(selectors, Mapping) or canonical not in selectors:
        return [f"unregistered selector schema for {canonical}: {schema!r}"]
    if evidence.get("thresholds_relaxed") is not False:
        return ["acceptance thresholds must be explicitly unrelaxed"]
    metrics = evidence.get("selected_metrics")
    if not isinstance(metrics, Mapping):
        return ["selected metrics are missing"]
    failures = []
    for name, (direction, threshold) in selectors[canonical].items():
        try:
            value = float(metrics[name])
        except (KeyError, TypeError, ValueError):
            failures.append(f"missing or invalid gate metric {name}")
            continue
        if not math.isfinite(value):
            failures.append(f"non-finite gate metric {name}")
            continue
        passed = value <= threshold if direction == "max" else value >= threshold
        if not passed:
            failures.append(
                f"{name}={value:.9g} fails {direction} threshold {threshold:.9g}"
            )
    return failures


def _tensor_content_sha256(value: Any) -> str:
    if isinstance(
        value,
        (
            torch.nn.parameter.UninitializedParameter,
            torch.nn.parameter.UninitializedBuffer,
        ),
    ):
        return hashlib.sha256(b"uninitialized_tensor").hexdigest()
    if not torch.is_tensor(value):
        raise TypeError("runtime subject state values must be tensors")
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("utf-8"))
    digest.update(b"\0")
    digest.update(json.dumps(list(tensor.shape)).encode("utf-8"))
    digest.update(b"\0")
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _tensor_group(
    state: Mapping[str, Any],
    *,
    include: Any,
) -> Dict[str, Any]:
    rows = []
    uninitialized = []
    for raw_name, value in sorted(state.items(), key=lambda item: str(item[0])):
        name = str(raw_name)
        if not bool(include(name)):
            continue
        if not torch.is_tensor(value) and not isinstance(
            value,
            (
                torch.nn.parameter.UninitializedParameter,
                torch.nn.parameter.UninitializedBuffer,
            ),
        ):
            continue
        if isinstance(
            value,
            (
                torch.nn.parameter.UninitializedParameter,
                torch.nn.parameter.UninitializedBuffer,
            ),
        ):
            uninitialized.append(name)
        rows.append({"name": name, "sha256": _tensor_content_sha256(value)})
    return {
        "tensor_sha256": canonical_sha256(rows),
        "tensor_manifest_sha256": canonical_sha256(
            [row["name"] for row in rows]
        ),
        "tensor_count": len(rows),
        "uninitialized_tensors": uninitialized,
    }


_HEAD_CONFIG_PREFIXES = {
    "opportunity": ("opportunity_",),
    "travel_cost_residual": ("travel_cost_",),
    "comm_residual": ("comm_",),
    "physical_switch": ("physical_switch_",),
}


def physical_runtime_config(
    config: Mapping[str, Any],
    head: Optional[str] = None,
) -> Dict[str, Any]:
    """Project a full recipe onto settings that can change one head.

    Per-head projection is important for strict head-only merging: enabling a
    sibling producer does not change this head's forward function.  Switch is
    the exception because its inline expert path consumes the other three
    predictions, so their physical settings are part of the Switch subject.
    """

    canonical = None if head is None else _canonical_head(head)
    relevant_heads = (
        set(CANONICAL_HEADS)
        if canonical is None
        else {canonical, *HEAD_DEPENDENCIES[canonical]}
    )

    def belongs_to_physical_head(key: str) -> Optional[str]:
        for name, prefixes in _HEAD_CONFIG_PREFIXES.items():
            if any(key.startswith(prefix) for prefix in prefixes):
                return name
        return None

    def keep_physical_key(key: str) -> bool:
        owner = belongs_to_physical_head(key)
        return owner is None or owner in relevant_heads

    model = dict(config.get("model") or {})
    physical_model = {
        str(key): copy.deepcopy(value)
        for key, value in model.items()
        if str(key) != "active_aux_heads"
        if not any(
            str(key).startswith(prefix)
            for prefix in _DOWNSTREAM_MODEL_CONFIG_PREFIXES
        )
        if keep_physical_key(str(key))
    }
    loss = dict(config.get("loss") or {})
    physical_loss = {
        str(key): copy.deepcopy(value)
        for key, value in loss.items()
        if belongs_to_physical_head(str(key)) in relevant_heads
    }
    targets = dict(config.get("targets") or {})
    physical_targets = {
        str(key): copy.deepcopy(value)
        for key, value in targets.items()
        if (
            str(key) == "opportunity_target"
            and "opportunity" in relevant_heads
        )
        or belongs_to_physical_head(str(key)) in relevant_heads
    }
    target_scales = copy.deepcopy(config.get("target_scales") or {})
    if canonical not in {None, "physical_switch"}:
        target_scales = {}
    return {
        "model": physical_model,
        "loss": physical_loss,
        "targets": physical_targets,
        "target_scales": target_scales,
    }


def build_head_runtime_subject(
    state: Mapping[str, Any],
    config: Mapping[str, Any],
    head: str,
) -> Dict[str, Any]:
    """Build a deterministic state/config/dependency identity for one head."""

    canonical = _canonical_head(head)
    model_config = config.get("model")
    if not isinstance(model_config, Mapping):
        raise ValueError("runtime subject requires model configuration")
    raw_active = model_config.get("active_aux_heads")
    if not isinstance(raw_active, Sequence) or isinstance(
        raw_active, (str, bytes)
    ):
        raise ValueError("runtime subject requires explicit active_aux_heads")
    active = tuple(str(value) for value in raw_active)
    if len(set(active)) != len(active):
        raise ValueError("active_aux_heads contains duplicates")
    if canonical not in active:
        raise ValueError(f"runtime subject head {canonical!r} is not active")
    switch_sidecar = bool(
        model_config.get("physical_switch_expert_sidecar_input", False)
    )
    switch_inline = bool(
        canonical == "physical_switch"
        and model_config.get("physical_switch_expert_input", False)
        and not switch_sidecar
    )
    if switch_inline:
        missing_active_dependencies = [
            dependency
            for dependency in HEAD_DEPENDENCIES[canonical]
            if dependency not in active
        ]
        if missing_active_dependencies:
            raise ValueError(
                "inline physical_switch runtime subject lacks active experts: "
                + ", ".join(missing_active_dependencies)
            )
    prefixes = HEAD_PREFIXES[canonical]
    direct = _tensor_group(
        state,
        include=lambda name: any(name.startswith(prefix) for prefix in prefixes),
    )
    if int(direct["tensor_count"]) <= 0:
        raise ValueError(f"runtime subject has no direct tensors for {canonical}")
    if direct["uninitialized_tensors"]:
        raise ValueError(
            f"runtime subject has uninitialized direct tensors for {canonical}: "
            f"{direct['uninitialized_tensors'][:3]}"
        )

    # All aux_* modules are independent terminal producers.  Exclude them
    # from the shared group, then bind the current head and explicit
    # dependencies separately.
    shared = _tensor_group(
        state,
        include=lambda name: (
            (
                not name.startswith("aux_")
                or any(
                    name.startswith(prefix)
                    for prefix in SHARED_AUX_PREFIXES
                )
            )
            and not any(
                name.startswith(prefix)
                for prefix in DOWNSTREAM_ONLY_PREFIXES
            )
        ),
    )
    dependencies = {}
    for dependency in HEAD_DEPENDENCIES[canonical]:
        dependency_prefixes = HEAD_PREFIXES[dependency]
        dependency_group = _tensor_group(
            state,
            include=lambda name, prefixes=dependency_prefixes: any(
                name.startswith(prefix) for prefix in prefixes
            ),
        )
        if int(dependency_group["tensor_count"]) <= 0:
            raise ValueError(
                f"runtime subject dependency {dependency!r} has no tensors"
            )
        dependencies[dependency] = dependency_group

    runtime_config = physical_runtime_config(config, canonical)
    core = {
        "schema": RUNTIME_SUBJECT_SCHEMA,
        "canonical_head": canonical,
        # Bind activation semantics without binding unrelated siblings.  This
        # preserves head plug-in equivalence while preventing an inactive head
        # from inheriting a PASS label.
        "activation": {
            "head_active": True,
            "switch_dependency_mode": (
                "sidecar"
                if canonical == "physical_switch" and switch_sidecar
                else "inline"
                if switch_inline
                else "none"
            ),
            "required_active_dependencies": (
                list(HEAD_DEPENDENCIES[canonical]) if switch_inline else []
            ),
        },
        "module_prefixes": list(prefixes),
        "direct_tensors": direct,
        "shared_producer_tensors": shared,
        "dependency_tensors": dependencies,
        "runtime_behavior_sha256": canonical_sha256(runtime_config),
        "runtime_implementation": runtime_implementation_manifest(),
    }
    return {**core, "subject_sha256": canonical_sha256(core)}


def build_evaluation_subject(
    state: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    epoch: int,
    validation_files_content_sha256: str,
    metrics: Mapping[str, Any],
    heads: Sequence[str] = CANONICAL_HEADS,
) -> Dict[str, Any]:
    """Bind validation metrics to the exact evaluated runtime and file panel."""

    ordered = canonical_head_tuple(heads)
    panel_digest = _require_sha256(
        validation_files_content_sha256,
        "validation content panel",
    )
    runtime_subjects = {
        head: build_head_runtime_subject(state, config, head)
        for head in ordered
    }
    core = {
        "schema": EVALUATION_SUBJECT_SCHEMA,
        "epoch": int(epoch),
        "validation_files_content_sha256": panel_digest,
        "metrics_sha256": canonical_sha256(dict(metrics)),
        "runtime_subject_sha256": {
            head: runtime_subjects[head]["subject_sha256"] for head in ordered
        },
        "evaluation_implementation": evaluation_implementation_manifest(),
    }
    return {
        **core,
        "evaluation_subject_sha256": canonical_sha256(core),
        "runtime_subjects": runtime_subjects,
    }


def build_acceptance_evidence(
    evaluation: Mapping[str, Any],
    subject: Mapping[str, Any],
    metrics: Mapping[str, Any],
    *,
    selector_schema: str,
    source_checkpoint_sha256: str,
) -> Dict[str, Any]:
    """Build self-contained selector evidence from one evaluated subject."""

    canonical = _canonical_head(subject.get("canonical_head"))
    core_keys = {
        "schema",
        "epoch",
        "validation_files_content_sha256",
        "metrics_sha256",
        "runtime_subject_sha256",
        "evaluation_implementation",
    }
    core = {
        key: copy.deepcopy(evaluation.get(key))
        for key in core_keys
    }
    runtime_digests = core.get("runtime_subject_sha256")
    subject_sha = str(subject.get("subject_sha256") or "")
    if not isinstance(runtime_digests, Mapping) or str(
        runtime_digests.get(canonical) or ""
    ) != subject_sha:
        raise ValueError("evaluation does not contain the accepted runtime subject")
    metrics_sha = canonical_sha256(dict(metrics))
    if str(core.get("metrics_sha256") or "") != metrics_sha:
        raise ValueError("acceptance metrics differ from the evaluated metrics")
    evaluation_sha = str(evaluation.get("evaluation_subject_sha256") or "")
    if evaluation_sha != canonical_sha256(core):
        raise ValueError("evaluation subject digest is inconsistent")
    panel_sha = str(core.get("validation_files_content_sha256") or "")
    evidence = {
        "selector_schema": str(selector_schema),
        "evaluation_subject_sha256": evaluation_sha,
        "evaluation_subject_core": core,
        "runtime_subject_sha256": subject_sha,
        "validation_files_content_sha256": panel_sha,
        "selected_metrics": copy.deepcopy(dict(metrics)),
        "selected_metrics_sha256": metrics_sha,
        "evaluated_payload_sha256": canonical_sha256(
            {
                "evaluation_subject_sha256": evaluation_sha,
                "runtime_subject_sha256": subject_sha,
                "selected_metrics_sha256": metrics_sha,
                "validation_files_content_sha256": panel_sha,
            }
        ),
        "source_checkpoint_sha256": _require_sha256(
            source_checkpoint_sha256,
            "source checkpoint digest",
        ),
        "thresholds_relaxed": False,
    }
    error = _binding_evidence_error(canonical, subject, evidence)
    if error is not None:
        raise ValueError(f"invalid acceptance evidence: {error}")
    return evidence


def validate_evaluation_subject_for_head(
    checkpoint: Mapping[str, Any],
    history_entry: Mapping[str, Any],
    head: str,
) -> Dict[str, Any]:
    """Validate one selector row against checkpoint state and embedded history.

    The external history file is convenient for selection, but is not an
    authority on its own.  The same row must be embedded in the checkpoint and
    its evaluation subject must reproduce from the checkpoint's current
    state/config plus the content-addressed validation panel.
    """

    canonical = _canonical_head(head)
    state = checkpoint.get("model_state_dict")
    config = checkpoint.get("config")
    if not isinstance(state, Mapping) or not isinstance(config, Mapping):
        raise ValueError("accepted checkpoint requires state and config mappings")
    epoch = int(history_entry.get("epoch", -1))
    if epoch < 0 or int(checkpoint.get("epoch", -2)) != epoch:
        raise ValueError("selection history epoch does not match checkpoint epoch")
    metrics = history_entry.get("val")
    evaluation = history_entry.get("physical_head_evaluation_subject")
    if not isinstance(metrics, Mapping) or not isinstance(evaluation, Mapping):
        raise ValueError("selection history lacks bound validation metrics")
    if evaluation.get("schema") != EVALUATION_SUBJECT_SCHEMA:
        raise ValueError("selection history evaluation subject schema mismatch")
    core = {
        "schema": evaluation.get("schema"),
        "epoch": int(evaluation.get("epoch", -1)),
        "validation_files_content_sha256": str(
            evaluation.get("validation_files_content_sha256") or ""
        ),
        "metrics_sha256": str(evaluation.get("metrics_sha256") or ""),
        "runtime_subject_sha256": copy.deepcopy(
            evaluation.get("runtime_subject_sha256")
        ),
        "evaluation_implementation": copy.deepcopy(
            evaluation.get("evaluation_implementation")
        ),
    }
    if core["epoch"] != epoch:
        raise ValueError("evaluation subject epoch mismatch")
    if core["metrics_sha256"] != canonical_sha256(dict(metrics)):
        raise ValueError("evaluation subject metrics digest mismatch")
    _require_sha256(
        core["validation_files_content_sha256"],
        "evaluation validation panel digest",
    )
    if canonical_sha256(core.get("evaluation_implementation")) != canonical_sha256(
        evaluation_implementation_manifest()
    ):
        raise ValueError("evaluation implementation manifest mismatch")
    if str(evaluation.get("evaluation_subject_sha256") or "") != (
        canonical_sha256(core)
    ):
        raise ValueError("evaluation subject digest mismatch")

    dataset = checkpoint.get("dataset")
    if not isinstance(dataset, Mapping):
        raise ValueError("accepted checkpoint lacks dataset provenance")
    panel_digest = str(dataset.get("val_files_content_sha256") or "")
    if panel_digest != core["validation_files_content_sha256"]:
        raise ValueError("evaluation subject validation panel mismatch")

    declared_runtime = evaluation.get("runtime_subjects")
    runtime_digests = evaluation.get("runtime_subject_sha256")
    if not isinstance(declared_runtime, Mapping) or not isinstance(
        runtime_digests, Mapping
    ):
        raise ValueError("evaluation subject lacks per-head runtime subjects")
    stored_subject = declared_runtime.get(canonical)
    if not isinstance(stored_subject, Mapping):
        raise ValueError(f"evaluation subject lacks head {canonical!r}")
    current_subject = build_head_runtime_subject(state, config, canonical)
    stored_digest = str(stored_subject.get("subject_sha256") or "")
    if stored_digest != str(runtime_digests.get(canonical) or ""):
        raise ValueError("evaluation runtime subject map is inconsistent")
    if stored_digest != current_subject["subject_sha256"]:
        raise ValueError("evaluated runtime subject differs from checkpoint")

    embedded_history = checkpoint.get("history")
    if not isinstance(embedded_history, Sequence) or isinstance(
        embedded_history, (str, bytes)
    ):
        raise ValueError("accepted checkpoint lacks embedded training history")
    embedded = [
        row
        for row in embedded_history
        if isinstance(row, Mapping) and int(row.get("epoch", -1)) == epoch
    ]
    if len(embedded) != 1:
        raise ValueError("checkpoint must embed exactly one selected epoch row")
    embedded_row = embedded[0]
    if canonical_sha256(embedded_row.get("val")) != canonical_sha256(metrics):
        raise ValueError("external and embedded validation metrics disagree")
    if canonical_sha256(
        embedded_row.get("physical_head_evaluation_subject")
    ) != canonical_sha256(evaluation):
        raise ValueError("external and embedded evaluation subjects disagree")

    return {
        "selector_epoch": epoch,
        "evaluation_subject_sha256": evaluation[
            "evaluation_subject_sha256"
        ],
        "evaluation_subject_core": core,
        "selected_metrics_sha256": core["metrics_sha256"],
        "runtime_subject_sha256": current_subject["subject_sha256"],
        "validation_files_content_sha256": panel_digest,
        "selected_metrics": copy.deepcopy(dict(metrics)),
        "evaluated_payload_sha256": canonical_sha256(
            {
                "evaluation_subject_sha256": evaluation[
                    "evaluation_subject_sha256"
                ],
                "runtime_subject_sha256": current_subject["subject_sha256"],
                "selected_metrics_sha256": core["metrics_sha256"],
                "validation_files_content_sha256": panel_digest,
            }
        ),
        "subject": current_subject,
    }


def _acceptance_bindings(contract: Mapping[str, Any]) -> Mapping[str, Any]:
    acceptance = contract.get("head_acceptance")
    if not isinstance(acceptance, Mapping):
        return {}
    if acceptance.get("schema") != ACCEPTANCE_SCHEMA:
        raise ValueError("unsupported consequence head acceptance schema")
    bindings = acceptance.get("bindings")
    if not isinstance(bindings, Mapping):
        raise ValueError("consequence head acceptance bindings must be a mapping")
    return bindings


def _binding_evidence_error(
    head: str,
    subject: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> Optional[str]:
    canonical = _canonical_head(head)
    subject_sha = str(subject.get("subject_sha256") or "")
    try:
        _require_sha256(subject_sha, "runtime subject digest")
        panel_sha = _require_sha256(
            evidence.get("validation_files_content_sha256"),
            "validation panel digest",
        )
        evaluation_sha = _require_sha256(
            evidence.get("evaluation_subject_sha256"),
            "evaluation subject digest",
        )
        source_sha = _require_sha256(
            evidence.get("source_checkpoint_sha256"),
            "source checkpoint digest",
        )
        del source_sha  # provenance only; external attestation binds source bytes
        metrics_sha = _require_sha256(
            evidence.get("selected_metrics_sha256"),
            "selected metrics digest",
        )
        payload_sha = _require_sha256(
            evidence.get("evaluated_payload_sha256"),
            "evaluated payload digest",
        )
    except ValueError as error:
        return str(error)

    if str(evidence.get("runtime_subject_sha256") or "") != subject_sha:
        return "evaluation subject is not bound to the runtime subject"
    metrics = evidence.get("selected_metrics")
    if not isinstance(metrics, Mapping):
        return "selected metrics are missing"
    if canonical_sha256(dict(metrics)) != metrics_sha:
        return "selected metrics digest mismatch"
    core = evidence.get("evaluation_subject_core")
    if not isinstance(core, Mapping):
        return "evaluation subject core is missing"
    expected_core_keys = {
        "schema",
        "epoch",
        "validation_files_content_sha256",
        "metrics_sha256",
        "runtime_subject_sha256",
        "evaluation_implementation",
    }
    if set(core) != expected_core_keys:
        return "evaluation subject core fields mismatch"
    if core.get("schema") != EVALUATION_SUBJECT_SCHEMA:
        return "evaluation subject core schema mismatch"
    if str(core.get("validation_files_content_sha256") or "") != panel_sha:
        return "evaluation subject panel digest mismatch"
    if str(core.get("metrics_sha256") or "") != metrics_sha:
        return "evaluation subject metrics digest mismatch"
    runtime_digests = core.get("runtime_subject_sha256")
    if not isinstance(runtime_digests, Mapping):
        return "evaluation subject runtime digest map is missing"
    if str(runtime_digests.get(canonical) or "") != subject_sha:
        return "evaluation core is not bound to this runtime subject"
    if canonical_sha256(core) != evaluation_sha:
        return "evaluation subject digest mismatch"
    if canonical_sha256(core.get("evaluation_implementation")) != canonical_sha256(
        evaluation_implementation_manifest()
    ):
        return "evaluation implementation manifest mismatch"
    expected_payload = canonical_sha256(
        {
            "evaluation_subject_sha256": evaluation_sha,
            "runtime_subject_sha256": subject_sha,
            "selected_metrics_sha256": metrics_sha,
            "validation_files_content_sha256": panel_sha,
        }
    )
    if payload_sha != expected_payload:
        return "evaluated payload digest mismatch"
    gate_failures = _selector_gate_failures(canonical, evidence)
    if gate_failures:
        return "; ".join(gate_failures)
    return None


def binding_derived_validated_heads(contract: Mapping[str, Any]) -> tuple[str, ...]:
    """Return only structurally self-contained accepted head names.

    This helper cannot compare against live model state/config; checkpoint
    loaders must still run :func:`validate_head_acceptance_bindings`.  It is
    intentionally sufficient to prevent inference consumers from trusting a
    legacy free-standing ``validated_heads`` list.
    """

    try:
        bindings = _acceptance_bindings(contract)
    except (TypeError, ValueError):
        return ()
    valid = []
    for head in CANONICAL_HEADS:
        binding = bindings.get(head)
        if not isinstance(binding, Mapping):
            continue
        subject = binding.get("subject")
        evidence = binding.get("evidence")
        if not isinstance(subject, Mapping) or not isinstance(evidence, Mapping):
            continue
        stored_core = {
            key: value for key, value in subject.items() if key != "subject_sha256"
        }
        if str(subject.get("subject_sha256") or "") != canonical_sha256(
            stored_core
        ):
            continue
        if str(subject.get("canonical_head") or "") != head:
            continue
        if _binding_evidence_error(head, subject, evidence) is None:
            valid.append(head)
    declared = contract.get("validated_heads")
    try:
        declared_tuple = canonical_head_tuple(declared or ())
    except (TypeError, ValueError):
        return ()
    return tuple(valid) if tuple(valid) == declared_tuple else ()


def validate_head_acceptance_bindings(
    contract: Mapping[str, Any],
    state: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    required_heads: Sequence[str] = (),
) -> Dict[str, Any]:
    """Validate stored acceptance subjects against the current runtime."""

    bindings = _acceptance_bindings(contract)
    required = canonical_head_tuple(required_heads)
    valid = []
    invalid: Dict[str, Any] = {}
    for head in CANONICAL_HEADS:
        binding = bindings.get(head)
        if not isinstance(binding, Mapping):
            if head in required:
                invalid[head] = {"reason": "missing_or_legacy_unbound"}
            continue
        stored_subject = binding.get("subject")
        evidence = binding.get("evidence")
        if not isinstance(stored_subject, Mapping) or not isinstance(
            evidence, Mapping
        ):
            invalid[head] = {"reason": "malformed_binding"}
            continue
        try:
            current_subject = build_head_runtime_subject(state, config, head)
        except (KeyError, TypeError, ValueError) as error:
            invalid[head] = {
                "reason": "runtime_subject_unavailable",
                "detail": str(error),
            }
            continue
        expected = str(stored_subject.get("subject_sha256") or "")
        current = str(current_subject["subject_sha256"])
        stored_core = {
            key: value
            for key, value in stored_subject.items()
            if key != "subject_sha256"
        }
        if expected != canonical_sha256(stored_core):
            invalid[head] = {"reason": "stored_subject_digest_mismatch"}
            continue
        evaluation_subject = str(
            evidence.get("runtime_subject_sha256") or ""
        )
        if expected != current:
            invalid[head] = {
                "reason": "runtime_subject_changed",
                "accepted_subject_sha256": expected,
                "current_subject_sha256": current,
            }
            continue
        if evaluation_subject != expected:
            invalid[head] = {
                "reason": "evaluation_subject_not_bound_to_runtime",
                "accepted_subject_sha256": expected,
                "evaluation_runtime_subject_sha256": evaluation_subject,
            }
            continue
        evidence_error = _binding_evidence_error(
            head, stored_subject, evidence
        )
        if evidence_error is not None:
            invalid[head] = {
                "reason": "acceptance_evidence_invalid",
                "detail": evidence_error,
            }
            continue
        valid.append(head)

    missing = [head for head in required if head not in valid]
    return {
        "schema": ACCEPTANCE_SCHEMA,
        "valid_heads": valid,
        "invalid_heads": invalid,
        "required_heads": list(required),
        "missing_required_heads": missing,
        "all_required_valid": not missing,
    }


def reconcile_head_acceptance_bindings(
    contract: Mapping[str, Any],
    state: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Drop stale bindings and derive ``validated_heads`` fail closed."""

    reconciled = copy.deepcopy(dict(contract))
    bindings = _acceptance_bindings(contract)
    report = validate_head_acceptance_bindings(
        contract, state, config, required_heads=()
    )
    valid = list(report["valid_heads"])
    kept = {head: copy.deepcopy(bindings[head]) for head in valid}
    invalid = dict(report["invalid_heads"])
    prior_invalid = contract.get("validation_invalidation")
    if isinstance(prior_invalid, Mapping):
        for head, reason in prior_invalid.items():
            if head in CANONICAL_HEADS and head not in kept:
                invalid.setdefault(str(head), copy.deepcopy(reason))

    legacy_names = []
    if not bindings:
        raw_legacy = contract.get("validated_heads") or ()
        try:
            legacy_names = list(canonical_head_tuple(raw_legacy))
        except (TypeError, ValueError):
            legacy_names = [str(value) for value in raw_legacy]
        for head in legacy_names:
            invalid.setdefault(head, {"reason": "legacy_unbound"})

    reconciled["head_acceptance"] = {
        "schema": ACCEPTANCE_SCHEMA,
        "bindings": kept,
    }
    reconciled["validated_heads"] = valid
    reconciled["validation_invalidated_heads"] = [
        head for head in CANONICAL_HEADS if head in invalid
    ]
    reconciled["validation_invalidation"] = invalid
    return reconciled


def add_head_acceptance_binding(
    contract: Mapping[str, Any],
    *,
    subject: Mapping[str, Any],
    evidence: Mapping[str, Any],
    state: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Add one selector-produced immutable binding and derive valid names."""

    head = _canonical_head(subject.get("canonical_head"))
    if subject.get("schema") != RUNTIME_SUBJECT_SCHEMA:
        raise ValueError("head acceptance requires a runtime subject")
    subject_sha = str(subject.get("subject_sha256") or "")
    if subject_sha != canonical_sha256(
        {key: value for key, value in subject.items() if key != "subject_sha256"}
    ):
        raise ValueError("runtime subject digest is inconsistent")
    current_subject = build_head_runtime_subject(state, config, head)
    if current_subject["subject_sha256"] != subject_sha:
        raise ValueError("accepted runtime subject differs from current state/config")
    evidence_error = _binding_evidence_error(head, subject, evidence)
    if evidence_error is not None:
        raise ValueError(f"invalid acceptance evidence: {evidence_error}")

    # Never carry a stale sibling through a successful re-selection.
    updated = reconcile_head_acceptance_bindings(
        contract,
        state,
        config,
    )
    existing = _acceptance_bindings(updated)
    bindings: MutableMapping[str, Any] = {
        str(name): copy.deepcopy(value) for name, value in existing.items()
    }
    bindings[head] = {
        "subject": copy.deepcopy(dict(subject)),
        "evidence": copy.deepcopy(dict(evidence)),
    }
    updated["head_acceptance"] = {
        "schema": ACCEPTANCE_SCHEMA,
        "bindings": dict(bindings),
    }
    updated["validated_heads"] = [
        name for name in CANONICAL_HEADS if name in bindings
    ]
    invalidation = updated.get("validation_invalidation")
    if isinstance(invalidation, Mapping):
        remaining = {
            str(name): copy.deepcopy(value)
            for name, value in invalidation.items()
            if str(name) != head
        }
        if remaining:
            updated["validation_invalidation"] = remaining
            updated["validation_invalidated_heads"] = [
                name for name in CANONICAL_HEADS if name in remaining
            ]
        else:
            updated.pop("validation_invalidated_heads", None)
            updated.pop("validation_invalidation", None)
    return updated


__all__ = [
    "ACCEPTANCE_SCHEMA",
    "CANONICAL_HEADS",
    "EVALUATION_SUBJECT_SCHEMA",
    "HEAD_DEPENDENCIES",
    "HEAD_PREFIXES",
    "RUNTIME_SUBJECT_SCHEMA",
    "SELECTOR_GATES",
    "add_head_acceptance_binding",
    "binding_derived_validated_heads",
    "build_acceptance_evidence",
    "build_evaluation_subject",
    "build_head_runtime_subject",
    "canonical_head_tuple",
    "physical_runtime_config",
    "reconcile_head_acceptance_bindings",
    "runtime_implementation_manifest",
    "evaluation_implementation_manifest",
    "validate_head_acceptance_bindings",
    "validate_evaluation_subject_for_head",
]
