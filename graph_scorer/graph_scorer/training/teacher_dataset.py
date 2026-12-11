"""Offline teacher dataset for one-step collaborative scorer training."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
from torch.utils.data import Dataset

from graph_scorer.consequence_features import (
    CAMERA_SEEN_COVERAGE_DIM,
    GAIN_DISCOVERY_LABEL_SOURCE,
    GAIN_PATH_PATCH_CHANNELS,
    GAIN_PATH_PATCH_DIM,
    gain_patch_physical_upper_bound,
    resolve_gain_patch_eligible_channel,
)
from graph_scorer.path_features import validate_path_data
from graph_scorer.physical_switch import (
    PHYSICAL_SWITCH_COMPONENTS,
    TRACK_A_KEEP_SWITCH_REQUIRED_FIELDS,
    derive_physical_switch_outcomes,
    validate_track_a_keep_switch_schema,
)
from graph_scorer.switch_advantage import derive_switch_advantage_target
from graph_scorer.teacher.joint_projection import (
    PRIVATE_KEEP_HANDOFF_PROTOCOL,
    enumerate_exact_joint_actions,
    project_joint_table,
)
from graph_scorer.teacher.rank_noise import (
    EXACT_REPLAY_METHOD,
    calibrate_exact_replay_rank_noise,
    enumerate_rank_pairs,
)
from graph_scorer.teacher.path_auc import (
    PATH_AUC_CONTINUATION_POLICY,
    PATH_AUC_COVERAGE_METRIC_VERSION,
    PATH_AUC_INTEGRATION_RULE,
    PATH_AUC_OBJECTIVE_SCHEMA,
    PATH_AUC_ZERO_PATH_POLICY,
)
from graph_scorer.travel_cost import truncated_belief_astar_cost
from graph_scorer.torch_compat import load_full_torch_object
from graph_scorer.visual_world_belief import (
    resolve_world_belief_alias,
    validate_world_belief_snapshot,
)
from graph_scorer.training.spatial_completion_losses import (
    SPATIAL_TARGET_SCHEMA_V2,
    SPATIAL_TARGET_SCHEMAS,
    validate_spatial_completion_targets,
)
from graph_scorer.training.semantic_target_overlay import (
    SEMANTIC_TARGET_OVERLAY_REPORT_FILENAME,
    SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA_V2,
    SEMANTIC_TARGET_OVERLAY_SCHEMA,
    SEMANTIC_TARGET_OVERLAY_SCHEMA_V1,
    SEMANTIC_TARGET_OVERLAY_SCHEMA_V2,
    SEMANTIC_TARGET_OVERLAY_SCHEMAS,
    apply_semantic_target_overlay,
    semantic_target_overlay_path,
)
from graph_scorer.training.memory_ablation_overlay import (
    MEMORY_TARGET_OVERLAY_REPORT_FILENAME,
    MEMORY_TARGET_OVERLAY_SCHEMA,
    apply_memory_target_overlay,
    memory_target_overlay_path,
)
from graph_scorer.training.four_head_repair_contract import (
    resolve_four_head_repair_config,
    validate_four_head_repair_contract,
)
from graph_scorer.consequence_contracts import (
    CAUSAL_MARGINAL_COVERAGE_GAIN_MASK,
    CAUSAL_MARGINAL_COVERAGE_REQUIRED_PROVENANCE,
    CAUSAL_MARGINAL_COVERAGE_GAIN_TARGET,
)
from graph_scorer.consequence_target_contracts import (
    COMM_RISK_K_STEP_SCHEMA,
    validate_declared_consequence_target_contracts,
)


SINGLE_REPLAY_RANK_METHOD = "single_replay_evidence_insufficient_v1"
SELECTION_PANEL_PURPOSE = "joint_label_selection"
EVALUATION_PANEL_PURPOSE = "independent_joint_evaluation"
CORRECTED_EXACT_PROVENANCE_SCHEMA = "corrected_exact_2r_provenance_v1"
OWNER_PRIVATE_BC_SCHEMA = "owner_private_behavior_cloning_v1"
TRANSITION_POCKET_SIDECAR_SCHEMA = "transition_pocket_consequence.v1"
TRANSITION_POCKET_OPEN_FRACTION_TARGET = (
    "target_transition_pocket_open_fraction"
)
TRANSITION_POCKET_OPEN_FRACTION_MASK = (
    "target_transition_pocket_open_fraction_mask"
)
TRANSITION_POCKET_JOINT_TABLE_SCHEMA = (
    "transition_pocket_joint_outcomes.v1"
)
TRANSITION_POCKET_JOINT_COMPONENTS = (
    "target_local_unknown_to_known_gain",
    "target_local_pocket_area_m2",
    TRANSITION_POCKET_OPEN_FRACTION_TARGET,
)
PRIVILEGED_SEMANTIC_OUTCOME_SCHEMA = (
    "privileged_semantic_joint_outcomes.v1"
)
PRIVILEGED_SEMANTIC_COMPONENTS = (
    "transition_novelty_cells",
    "room_novelty_cells",
)
TRACK_A_SHARED_PROVENANCE_FIELDS = frozenset({"snapshot_id", "branch_seed"})
TRACK_A_SPECIFIC_MARKERS = frozenset(TRACK_A_KEEP_SWITCH_REQUIRED_FIELDS) - (
    TRACK_A_SHARED_PROVENANCE_FIELDS
)


def _required_contract_string(value: Any, *, name: str) -> Optional[str]:
    """Normalize one optional dataset contract value without coercion."""

    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string when configured")
    return value.strip()


def _validate_required_teacher_contract(
    sample: Mapping[str, Any],
    *,
    required_teacher_scoring_mode: Optional[str],
    required_teacher_objective_schema: Optional[str],
    required_teacher_label_exact: bool,
    source: str,
) -> None:
    """Fail closed when a run declares a frozen teacher-label contract.

    The check intentionally runs on the serialized source sample, before any
    overlay or load-time score transformation.  Current Path-AUC samples put
    the mode in ``meta``, duplicate the objective schema in ``meta`` and
    ``teacher_objective_provenance``, and declare exactness at the top level.
    Every configured field must therefore be present and mutually consistent.
    """

    if (
        required_teacher_scoring_mode is None
        and required_teacher_objective_schema is None
        and not required_teacher_label_exact
    ):
        return

    meta = sample.get("meta")
    if not isinstance(meta, Mapping):
        raise ValueError(
            f"Sample {source} required teacher contract needs meta to be a mapping"
        )

    if required_teacher_scoring_mode is not None:
        actual_mode = meta.get("teacher_scoring_mode")
        if actual_mode != required_teacher_scoring_mode:
            raise ValueError(
                f"Sample {source} meta.teacher_scoring_mode={actual_mode!r}; "
                f"required {required_teacher_scoring_mode!r}"
            )

    if required_teacher_objective_schema is not None:
        provenance = sample.get("teacher_objective_provenance")
        if not isinstance(provenance, Mapping):
            raise ValueError(
                f"Sample {source} missing mapping teacher_objective_provenance "
                "required by the teacher objective contract"
            )
        meta_schema = meta.get("objective_schema")
        provenance_schema = provenance.get("objective_schema")
        if meta_schema != provenance_schema:
            raise ValueError(
                f"Sample {source} objective_schema provenance conflict: "
                f"meta={meta_schema!r}, teacher_objective_provenance="
                f"{provenance_schema!r}"
            )
        if provenance_schema != required_teacher_objective_schema:
            raise ValueError(
                f"Sample {source} objective_schema={provenance_schema!r}; "
                f"required {required_teacher_objective_schema!r}"
            )
        provenance_mode = provenance.get("teacher_scoring_mode")
        if (
            provenance_mode is not None
            and provenance_mode != meta.get("teacher_scoring_mode")
        ):
            raise ValueError(
                f"Sample {source} teacher_scoring_mode provenance conflict: "
                f"meta={meta.get('teacher_scoring_mode')!r}, "
                f"teacher_objective_provenance={provenance_mode!r}"
            )

    if required_teacher_label_exact and sample.get(
        "teacher_label_exact_or_sampled"
    ) != "exact":
        raise ValueError(
            f"Sample {source} requires an exact teacher label; expected "
            "teacher_label_exact_or_sampled='exact'"
        )


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _seed_panel_sha256(values: Sequence[int]) -> str:
    return _canonical_sha256([int(value) for value in values])


def _derive_exact_seed_panel(
    *,
    snapshot_id: str,
    base_seed: int,
    purpose: str,
    count: int,
) -> list[int]:
    if int(count) < 1:
        raise ValueError("exact seed panel count must be positive")
    values: list[int] = []
    for index in range(int(count)):
        digest = hashlib.sha256(
            (
                f"corrected_exact_2r_v1|{snapshot_id}|{int(base_seed)}|"
                f"{purpose}|{index}"
            ).encode("utf-8")
        ).digest()
        values.append(int.from_bytes(digest[:8], "big") & ((1 << 63) - 1))
    if len(values) != len(set(values)):
        raise ValueError("derived exact seed panel contains a collision")
    return values


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _history_locked_target_valid(sample: Mapping[str, Any], num_robots: int) -> torch.Tensor:
    """Recover the causal per-row locked-target bit used by the private head."""

    direct = sample.get("locked_target_valid")
    if direct is not None:
        valid = torch.as_tensor(direct, dtype=torch.bool).reshape(-1)
        if valid.shape != (num_robots,):
            raise ValueError("locked_target_valid must have shape [N]")
        return valid
    history_mask = torch.as_tensor(sample["history_mask"], dtype=torch.bool)
    target_present = sample.get("history_target_present")
    if target_present is None:
        return torch.zeros(num_robots, dtype=torch.bool)
    target_present = torch.as_tensor(target_present, dtype=torch.bool)
    if history_mask.dim() != 2 or history_mask.shape[0] != num_robots:
        raise ValueError("history_mask must have shape [N,T]")
    if target_present.shape != history_mask.shape:
        raise ValueError("history_target_present must match history_mask")
    indices = torch.arange(history_mask.shape[1]).view(1, -1)
    last = indices.masked_fill(~history_mask, 0).amax(dim=1)
    rows = torch.arange(num_robots)
    return history_mask.any(dim=1) & target_present[rows, last]


PATH_COST_EXACT_KEY = "teacher_branch_path_m"
PATH_COST_PROXY_KEY = "belief_astar_distance_m"


def apply_path_cost_aware_teacher_scores(
    sample: Dict[str, Any],
    *,
    lambda_per_meter: float,
    source: str = "",
) -> Dict[str, Any]:
    """Re-price a ``rollout_marginal`` teacher with an explicit path term.

    The deadline rollout teacher scores every branch by its FINAL union
    coverage only (``_run_rollout_marginal_planning._rollout`` in
    ``scripts/collect_one_step_teacher_dataset.py``), so it is indifferent
    between covering the same area in 20 m and in 50 m.  The distilled student
    inherits that indifference: on the heldout-5 panel it walked further than
    ``costutil_b2`` in 5 of 5 scenes.

    This turns the teacher into a cost-aware one at dataset-load time::

        score' = coverage - lambda_per_meter * path_cost_m

    ``path_cost_m`` prefers the exact per-branch rollout path
    (``teacher_branch_path_m``, written by newer collections) and falls back to
    the decision-time A* distance to the candidate
    (``belief_astar_distance_m``), which prices only the first leg.  The hard
    ``teacher_assignment`` is re-decoded from the re-priced matrix so score
    distillation and the assignment CE see the same objective.
    """

    if not lambda_per_meter:
        return sample
    if lambda_per_meter < 0.0:
        raise ValueError(
            f"teacher_path_cost_lambda must be >= 0, got {lambda_per_meter!r}"
        )

    meta = sample.get("meta") or {}
    mode = meta.get("teacher_scoring_mode")
    if mode != "rollout_marginal":
        raise ValueError(
            f"Sample {source} teacher_path_cost_lambda>0 requires "
            f"teacher_scoring_mode='rollout_marginal', got {mode!r}. The path "
            "term is defined against deadline union-coverage scores; applying "
            "it to another teacher would silently change the label semantics."
        )
    if "decision_supervision_schema" in sample:
        raise NotImplementedError(
            f"Sample {source} uses the owner-private joint schema; re-pricing "
            "would break the private KEEP/NOOP column invariants. Re-collect "
            "with an exact path channel instead."
        )

    teacher_scores = torch.as_tensor(sample["teacher_scores"], dtype=torch.float32)
    evaluated = sample.get("teacher_rollout_evaluated_mask")
    if evaluated is None:
        raise KeyError(
            f"Sample {source} missing teacher_rollout_evaluated_mask; cannot "
            "tell labelled cells from the -1e9 sentinel"
        )
    evaluated = torch.as_tensor(evaluated, dtype=torch.bool)

    exact = PATH_COST_EXACT_KEY in sample
    cost_key = PATH_COST_EXACT_KEY if exact else PATH_COST_PROXY_KEY
    if cost_key not in sample:
        raise KeyError(
            f"Sample {source} missing both {PATH_COST_EXACT_KEY!r} and "
            f"{PATH_COST_PROXY_KEY!r}; cannot price the path term"
        )
    path_cost = torch.as_tensor(sample[cost_key], dtype=torch.float32)
    if tuple(path_cost.shape) != tuple(teacher_scores.shape):
        raise ValueError(
            f"Sample {source} {cost_key} shape {tuple(path_cost.shape)} != "
            f"teacher_scores shape {tuple(teacher_scores.shape)}"
        )
    if tuple(evaluated.shape) != tuple(teacher_scores.shape):
        raise ValueError(
            f"Sample {source} teacher_rollout_evaluated_mask shape "
            f"{tuple(evaluated.shape)} != teacher_scores shape "
            f"{tuple(teacher_scores.shape)}"
        )
    if not bool(torch.isfinite(path_cost[evaluated]).all()):
        raise ValueError(
            f"Sample {source} {cost_key} must be finite on evaluated cells"
        )

    from graph_scorer.teacher.utility_teacher import build_teacher_assignment

    repriced = teacher_scores.clone()
    repriced[evaluated] = (
        teacher_scores[evaluated] - float(lambda_per_meter) * path_cost[evaluated]
    )

    # The collector may have anchored the hard target to the costutil_b2 base
    # action when the Hungarian joint action rolled out worse than the base
    # (``rollout_marginal_anchor.anchored_to_base``).  That row is deliberately
    # NOT the argmax of the matrix, and re-decoding would silently discard the
    # label-level ">= costutil_b2" guarantee.  costutil_b2 already prices
    # distance, so keeping its action under a path-aware objective is the
    # conservative choice; only the soft KL target is re-priced for those rows.
    anchor = meta.get("rollout_marginal_anchor") or {}
    anchored_to_base = bool(anchor.get("anchored_to_base"))
    if anchored_to_base:
        assignment = torch.as_tensor(
            sample["teacher_assignment"], dtype=torch.long
        ).reshape(-1)
    else:
        assignment = build_teacher_assignment(repriced, evaluated)

    sample = dict(sample)
    sample["teacher_scores"] = repriced
    sample["teacher_scores_coverage_only"] = teacher_scores
    sample["teacher_assignment"] = assignment
    sample["meta"] = {
        **meta,
        "teacher_path_cost_lambda": float(lambda_per_meter),
        "teacher_path_cost_source": cost_key,
        "teacher_path_cost_is_exact": bool(exact),
        "teacher_path_cost_assignment_kept_base_anchor": anchored_to_base,
        "teacher_scoring_mode": "rollout_marginal_path_cost",
    }
    return sample


from graph_scorer.training import slim_v11 as _slim_v11  # noqa: E402  (v11 slim sample format)


class TeacherDataset(Dataset):
    """Loads torch-serialized teacher samples from a directory."""

    def __init__(
        self,
        dataset_dir: str,
        files: Sequence[str | Path] | None = None,
        allow_running: bool = False,
        cache_in_memory: Optional[bool] = None,
        active_aux_heads: Optional[Sequence[str]] = None,
        semantic_target_overlay_dir: Optional[str | Path] = None,
        memory_target_overlay_dir: Optional[str | Path] = None,
        teacher_path_cost_lambda: float = 0.0,
        required_teacher_scoring_mode: Optional[str] = None,
        required_teacher_objective_schema: Optional[str] = None,
        required_teacher_label_exact: Optional[bool] = None,
        four_head_repair: Optional[Mapping[str, Any]] = None,
        four_head_repair_target_bindings: Optional[
            Mapping[str, Mapping[str, Any]]
        ] = None,
    ):
        self.teacher_path_cost_lambda = float(teacher_path_cost_lambda)
        self.required_teacher_scoring_mode = _required_contract_string(
            required_teacher_scoring_mode,
            name="required_teacher_scoring_mode",
        )
        self.required_teacher_objective_schema = _required_contract_string(
            required_teacher_objective_schema,
            name="required_teacher_objective_schema",
        )
        if required_teacher_label_exact is not None and not isinstance(
            required_teacher_label_exact, bool
        ):
            raise ValueError(
                "required_teacher_label_exact must be boolean when configured"
            )
        self.required_teacher_label_exact = bool(required_teacher_label_exact)
        self.required_teacher_contract = {
            "enabled": bool(
                self.required_teacher_scoring_mode is not None
                or self.required_teacher_objective_schema is not None
                or self.required_teacher_label_exact
            ),
            "required_teacher_scoring_mode": self.required_teacher_scoring_mode,
            "required_teacher_objective_schema": (
                self.required_teacher_objective_schema
            ),
            "required_teacher_label_exact": self.required_teacher_label_exact,
        }
        # The unified four-head contract is deliberately opt-in.  Existing
        # score/visual datasets therefore retain their historical validation
        # behavior until a next-generation training config explicitly enables
        # ``offline_training.four_head_repair`` (the trainer passes the
        # normalized mapping here).
        if four_head_repair is None:
            self.four_head_repair_config = resolve_four_head_repair_config({})
        elif isinstance(four_head_repair, Mapping) and "enabled" in four_head_repair:
            self.four_head_repair_config = resolve_four_head_repair_config(
                {"four_head_repair": four_head_repair}
            )
        else:
            self.four_head_repair_config = resolve_four_head_repair_config(
                {"four_head_repair": four_head_repair}
            )
        self.four_head_repair_info: Dict[str, Any] = dict(
            self.four_head_repair_config
        )
        # Experiment-level target/mask bindings are kept separately from the
        # per-sample contract.  Strict Trainer construction supplies these so
        # a marker cannot quietly select a different Coverage estimand.
        self.four_head_repair_target_bindings: Dict[str, Dict[str, Any]] = {
            str(head): dict(binding)
            for head, binding in (four_head_repair_target_bindings or {}).items()
            if isinstance(binding, Mapping)
        }
        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")
        if not allow_running:
            manifest_path = self.dataset_dir / "manifest.json"
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except Exception:
                    manifest = {}
                if manifest.get("status") == "running":
                    raise RuntimeError(
                        f"Dataset {self.dataset_dir} has manifest status=running. "
                        "Train from a fixed snapshot, or pass allow_running=True for smoke/debug only."
                    )
        if files is None:
            self.files = sorted(self.dataset_dir.glob("*.pt"))
        else:
            self.files = sorted(Path(path) for path in files)
        self.active_aux_heads = None if active_aux_heads is None else tuple(active_aux_heads)
        if not self.files:
            raise ValueError(f"No .pt samples found in {self.dataset_dir}")
        self.semantic_target_overlay_dir: Optional[Path] = None
        self.semantic_target_overlay_info: Dict[str, Any] = {"enabled": False}
        if semantic_target_overlay_dir is not None:
            overlay_dir = Path(semantic_target_overlay_dir).expanduser().resolve()
            if not overlay_dir.is_dir():
                raise FileNotFoundError(
                    f"Semantic target overlay directory not found: {overlay_dir}"
                )
            missing_overlay_paths = []
            for source_path in self.files:
                overlay_path = semantic_target_overlay_path(
                    overlay_dir,
                    dataset_dir=self.dataset_dir,
                    source_path=source_path,
                )
                if not overlay_path.is_file():
                    missing_overlay_paths.append(str(overlay_path))
                    if len(missing_overlay_paths) >= 3:
                        break
            if missing_overlay_paths:
                raise FileNotFoundError(
                    "Semantic target overlay is incomplete; missing "
                    + ", ".join(missing_overlay_paths)
                )
            report_path = overlay_dir / SEMANTIC_TARGET_OVERLAY_REPORT_FILENAME
            report_sha256 = None
            report_summary = None
            if report_path.is_file():
                report_bytes = report_path.read_bytes()
                report_sha256 = hashlib.sha256(report_bytes).hexdigest()
                try:
                    report = json.loads(report_bytes.decode("utf-8"))
                except Exception as exc:
                    raise ValueError(
                        f"Semantic target overlay report is invalid: {report_path}"
                    ) from exc
                if not isinstance(report, Mapping):
                    raise ValueError("Semantic target overlay report must be a mapping")
                report_summary = {
                    key: report.get(key)
                    for key in (
                        "schema",
                        "status",
                        "sample_count",
                        "samples_with_semantic_labels",
                        "trajectory_count",
                        "scene_count",
                        "confidence_threshold",
                        "current_availability_threshold",
                        "semantic_target_distribution",
                        "semantic_target_mass_semantics",
                        "semantic_selected_probability_renormalized",
                        "semantic_multinomial_combinatorial_constant_valid",
                        "hidden_semantic_supervised_bin_count",
                        "hidden_semantic_supervised_pair_count",
                        "hidden_semantic_labeled_cell_count",
                        "future_world_belief_used_as_student_input",
                        "future_world_belief_raster_stored_in_overlays",
                        "source_samples_modified",
                    )
                    if key in report
                }
            self.semantic_target_overlay_dir = overlay_dir
            self.semantic_target_overlay_info = {
                "enabled": True,
                "schema": (
                    SEMANTIC_TARGET_OVERLAY_SCHEMA_V2
                    if isinstance(report_summary, Mapping)
                    and report_summary.get("schema")
                    == SEMANTIC_TARGET_OVERLAY_REPORT_SCHEMA_V2
                    else SEMANTIC_TARGET_OVERLAY_SCHEMA
                ),
                "directory": str(overlay_dir),
                "report_path": str(report_path) if report_path.is_file() else None,
                "report_sha256": report_sha256,
                "report": report_summary,
            }
        self.memory_target_overlay_dir: Optional[Path] = None
        self.memory_target_overlay_info: Dict[str, Any] = {"enabled": False}
        if memory_target_overlay_dir is not None:
            overlay_dir = Path(memory_target_overlay_dir).expanduser().resolve()
            if not overlay_dir.is_dir():
                raise FileNotFoundError(
                    f"Memory target overlay directory not found: {overlay_dir}"
                )
            missing_overlay_paths = []
            for source_path in self.files:
                overlay_path = memory_target_overlay_path(
                    overlay_dir,
                    dataset_dir=self.dataset_dir,
                    source_path=source_path,
                )
                if not overlay_path.is_file():
                    missing_overlay_paths.append(str(overlay_path))
                    if len(missing_overlay_paths) >= 3:
                        break
            if missing_overlay_paths:
                raise FileNotFoundError(
                    "Memory target overlay is incomplete; missing "
                    + ", ".join(missing_overlay_paths)
                )
            report_path = overlay_dir / MEMORY_TARGET_OVERLAY_REPORT_FILENAME
            report_sha256 = None
            report_summary = None
            if report_path.is_file():
                report_bytes = report_path.read_bytes()
                report_sha256 = hashlib.sha256(report_bytes).hexdigest()
                try:
                    report = json.loads(report_bytes.decode("utf-8"))
                except Exception as exc:
                    raise ValueError(
                        f"Memory target overlay report is invalid: {report_path}"
                    ) from exc
                if not isinstance(report, Mapping):
                    raise ValueError(
                        "Memory target overlay report must be a mapping"
                    )
                report_summary = dict(report)
            self.memory_target_overlay_dir = overlay_dir
            self.memory_target_overlay_info = {
                "enabled": True,
                "schema": MEMORY_TARGET_OVERLAY_SCHEMA,
                "directory": str(overlay_dir),
                "report_path": str(report_path) if report_path.is_file() else None,
                "report_sha256": report_sha256,
                "report": report_summary,
            }
        if cache_in_memory is None:
            cache_in_memory = os.environ.get("TEACHER_DATASET_CACHE", "1") != "0"
        # Samples are read-only downstream (no in-place mutation in the trainer),
        # so caching the loaded dicts is behaviorally identical to re-reading and
        # removes the per-epoch torch.load + validate cost (30x for 30 epochs).
        self._cache: Optional[List[Optional[Dict[str, Any]]]] = (
            [None] * len(self.files) if cache_in_memory else None
        )
        # Semantic overlays are deliberately sparse on disk but expand into
        # dense [N,M,C,H,W] supervision tensors when applied.  Caching that
        # upgraded sample would retain the dense label payload for every
        # decision and can exceed host memory on visual datasets.  Keep the
        # immutable v1 source sample and the small sparse overlay in separate
        # caches, then reconstruct only the current item's v2 targets.
        self._semantic_overlay_cache: Optional[
            List[Optional[Dict[str, Any]]]
        ] = (
            [None] * len(self.files)
            if self._cache is not None
            and self.semantic_target_overlay_dir is not None
            else None
        )
        self._memory_overlay_cache: Optional[List[Optional[Dict[str, Any]]]] = (
            [None] * len(self.files)
            if self._cache is not None
            and self.memory_target_overlay_dir is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.files)

    def audit_four_head_repair_contract(self) -> Dict[str, Any]:
        """Eagerly audit only the unified contract for every source file.

        This is used by a strict next-generation trainer before splitting the
        dataset.  It intentionally does not run the heavyweight legacy sample
        validator or materialize overlays; those checks still happen in
        ``__getitem__``.  Thus the audit catches a missing/partial contract
        without changing legacy loading cost or cache semantics.
        """

        cfg = self.four_head_repair_config
        required_mode = cfg.get("mode") if cfg.get("enabled") else None
        required_heads = cfg.get("required_heads") if cfg.get("enabled") else None
        counts: Dict[str, int] = {}
        if not cfg.get("enabled"):
            return {
                "enabled": False,
                "schema": cfg.get("schema"),
                "sample_count": len(self.files),
                "head_counts": counts,
            }
        if (
            self.semantic_target_overlay_dir is not None
            or self.memory_target_overlay_dir is not None
        ):
            # Sparse overlays may provide the declared target/mask after the
            # source file is merged.  Defer the strict check to __getitem__;
            # validating the compact source here would report a false missing
            # label.
            return {
                "enabled": True,
                "schema": cfg.get("schema"),
                "mode": cfg.get("mode"),
                "sample_count": len(self.files),
                "head_counts": counts,
                "deferred_until_overlay_merge": True,
            }
        for path in self.files:
            sample = load_full_torch_object(path, map_location="cpu")
            if not isinstance(sample, Mapping):
                raise TypeError(f"Sample {path} must be a mapping")
            report = validate_four_head_repair_contract(
                sample,
                required_mode=required_mode,
                required_heads=required_heads,
                expected_target_bindings=self.four_head_repair_target_bindings,
                source=str(path),
            )
            for head in report.get("heads", ()):
                counts[str(head)] = counts.get(str(head), 0) + 1
        return {
            "enabled": True,
            "schema": cfg.get("schema"),
            "mode": cfg.get("mode"),
            "sample_count": len(self.files),
            "head_counts": counts,
        }

    def audit_required_semantic_targets(self) -> Dict[str, Any]:
        """Prove that sparse overlays materialize non-empty v2 supervision.

        The formal world-model run cannot rely only on a report counter: an
        omitted, empty, or drifted overlay would otherwise make semantic NLL
        an exact zero while the training loop continued normally.  Scan the
        compact overlay payloads, then apply one genuinely supervised overlay
        through the normal dataset path and validate its dense v2 target.
        """

        if self.semantic_target_overlay_dir is None:
            raise ValueError(
                "required semantic target overlay directory was not provided"
            )

        supervised_bins = 0
        labeled_cells = 0
        samples_with_labels = 0
        first_supervised_index: Optional[int] = None
        for index, source_path in enumerate(self.files):
            overlay_path = semantic_target_overlay_path(
                self.semantic_target_overlay_dir,
                dataset_dir=self.dataset_dir,
                source_path=source_path,
            )
            overlay = load_full_torch_object(overlay_path, map_location="cpu")
            if not isinstance(overlay, Mapping):
                raise TypeError(f"Semantic overlay {overlay_path} must be a mapping")
            schema = overlay.get("schema")
            if schema not in SEMANTIC_TARGET_OVERLAY_SCHEMAS:
                raise ValueError(
                    f"Semantic overlay {overlay_path} has an unsupported schema"
                )
            if overlay.get("oracle_raster_included") is not False or overlay.get(
                "student_input_included"
            ) is not False:
                raise ValueError(
                    f"Semantic overlay {overlay_path} is not label-only"
                )

            indices = torch.as_tensor(overlay.get("semantic_bin_indices"))
            value_field = (
                "semantic_class_count"
                if schema == SEMANTIC_TARGET_OVERLAY_SCHEMA_V1
                else "semantic_class_mass"
            )
            counts = torch.as_tensor(overlay.get(value_field))
            if indices.dim() != 2 or tuple(indices.shape[1:]) != (4,):
                raise ValueError(
                    f"Semantic overlay {overlay_path} bin indices must be [K,4]"
                )
            if counts.dim() != 2 or counts.shape[0] != indices.shape[0]:
                raise ValueError(
                    f"Semantic overlay {overlay_path} class counts do not align"
                )
            count_values = counts.to(torch.float64)
            if not bool(torch.isfinite(count_values).all()) or bool(
                (count_values < 0).any()
            ):
                raise ValueError(
                    f"Semantic overlay {overlay_path} class counts are invalid"
                )
            per_bin = count_values.sum(dim=1)
            if bool((per_bin <= 0).any()):
                raise ValueError(
                    f"Semantic overlay {overlay_path} stores an empty supervised bin"
                )
            sample_bins = int(per_bin.numel())
            supervised_bins += sample_bins
            labeled_cells += int(round(float(per_bin.sum().item())))
            if sample_bins > 0:
                samples_with_labels += 1
                if first_supervised_index is None:
                    first_supervised_index = index

        if first_supervised_index is None or supervised_bins <= 0 or labeled_cells <= 0:
            raise ValueError(
                "required semantic target overlays contain no effective supervision"
            )

        materialized = self[first_supervised_index]
        targets = materialized.get("spatial_completion_targets")
        if not isinstance(targets, Mapping) or targets.get("schema") != (
            SPATIAL_TARGET_SCHEMA_V2
        ):
            raise ValueError(
                "semantic target overlay did not materialize spatial_completion.targets.v2"
            )
        validated = validate_spatial_completion_targets(targets)
        semantic_mask = validated.get("hidden_semantic_supervision_mask")
        semantic_valid = validated.get("hidden_semantic_valid_count")
        if (
            semantic_mask is None
            or semantic_valid is None
            or not bool(semantic_mask.any())
            or float(semantic_valid.sum().item()) <= 0.0
        ):
            raise ValueError(
                "materialized v2 target has no effective semantic supervision"
            )
        return {
            "target_schema": SPATIAL_TARGET_SCHEMA_V2,
            "overlay_count": len(self.files),
            "samples_with_semantic_labels": samples_with_labels,
            "hidden_semantic_supervised_bin_count": supervised_bins,
            "hidden_semantic_labeled_cell_count": labeled_cells,
            "materialized_supervised_sample": str(
                self.files[first_supervised_index]
            ),
        }

    def __getitem__(self, index: int) -> Dict[str, Any]:
        cached_source = None
        if self._cache is not None:
            cached_source = self._cache[index]
            if (
                cached_source is not None
                and self.semantic_target_overlay_dir is None
                and self.memory_target_overlay_dir is None
            ):
                if _slim_v11.is_slim(cached_source):
                    # v11 slim cache: keep the compact form in RAM, restore per access
                    return apply_path_cost_aware_teacher_scores(
                        _slim_v11.restore(cached_source),
                        lambda_per_meter=self.teacher_path_cost_lambda,
                        source=str(self.files[index]),
                    )
                return cached_source
        sample = cached_source
        source_loaded = sample is None
        if source_loaded:
            sample = load_full_torch_object(
                self.files[index], map_location="cpu"
            )
        slim_source = None
        if _slim_v11.is_slim(sample):
            if (
                self.semantic_target_overlay_dir is not None
                or self.memory_target_overlay_dir is not None
            ):
                raise NotImplementedError("slim v11 samples do not support target overlays")
            slim_source = sample
            sample = _slim_v11.restore(sample)
        if not isinstance(sample, dict):
            raise TypeError(f"Sample {self.files[index]} must be a dict")
        _validate_required_teacher_contract(
            sample,
            required_teacher_scoring_mode=self.required_teacher_scoring_mode,
            required_teacher_objective_schema=(
                self.required_teacher_objective_schema
            ),
            required_teacher_label_exact=self.required_teacher_label_exact,
            source=str(self.files[index]),
        )
        if self.semantic_target_overlay_dir is not None:
            overlay_path = semantic_target_overlay_path(
                self.semantic_target_overlay_dir,
                dataset_dir=self.dataset_dir,
                source_path=self.files[index],
            )
            overlay = (
                None
                if self._semantic_overlay_cache is None
                else self._semantic_overlay_cache[index]
            )
            if overlay is None:
                overlay = load_full_torch_object(
                    overlay_path, map_location="cpu"
                )
                if not isinstance(overlay, dict):
                    raise TypeError(
                        f"Semantic overlay {overlay_path} must be a dict"
                    )
                if self._semantic_overlay_cache is not None:
                    self._semantic_overlay_cache[index] = overlay
            if source_loaded and self._cache is not None:
                # Cache only the compact v1 source.  The overlay merge below
                # returns new dictionaries and never mutates this object.
                source_validation_sample = sample
                if (
                    "four_head_repair_contract" in sample
                    or "four_head_repair" in sample
                ):
                    # A descriptor may intentionally point at a sparse overlay
                    # target; defer only this marker check until after merge.
                    source_validation_sample = dict(sample)
                    source_validation_sample.pop("four_head_repair_contract", None)
                    source_validation_sample.pop("four_head_repair", None)
                if self.active_aux_heads is None:
                    validate_teacher_sample(
                        source_validation_sample,
                        source=str(self.files[index]),
                    )
                else:
                    validate_teacher_sample(
                        source_validation_sample,
                        source=str(self.files[index]),
                        active_aux_heads=self.active_aux_heads,
                    )
                self._cache[index] = sample
            source_path = Path(os.path.abspath(self.files[index]))
            dataset_root = self.dataset_dir.expanduser().resolve()
            try:
                source_relative_path = source_path.relative_to(dataset_root)
            except ValueError as exc:
                raise ValueError(
                    "Semantic target overlay source must be inside dataset_dir"
                ) from exc
            sample = apply_semantic_target_overlay(
                sample,
                overlay,
                expected_source_relative_path=source_relative_path,
            )
        if self.memory_target_overlay_dir is not None:
            overlay_path = memory_target_overlay_path(
                self.memory_target_overlay_dir,
                dataset_dir=self.dataset_dir,
                source_path=self.files[index],
            )
            overlay = (
                None
                if self._memory_overlay_cache is None
                else self._memory_overlay_cache[index]
            )
            if overlay is None:
                overlay = load_full_torch_object(
                    overlay_path, map_location="cpu"
                )
                if not isinstance(overlay, dict):
                    raise TypeError(f"Memory overlay {overlay_path} must be a dict")
                if self._memory_overlay_cache is not None:
                    self._memory_overlay_cache[index] = overlay
            if (
                source_loaded
                and self._cache is not None
                and self._cache[index] is None
            ):
                source_validation_sample = sample
                if (
                    "four_head_repair_contract" in sample
                    or "four_head_repair" in sample
                ):
                    source_validation_sample = dict(sample)
                    source_validation_sample.pop("four_head_repair_contract", None)
                    source_validation_sample.pop("four_head_repair", None)
                if self.active_aux_heads is None:
                    validate_teacher_sample(
                        source_validation_sample,
                        source=str(self.files[index]),
                    )
                else:
                    validate_teacher_sample(
                        source_validation_sample,
                        source=str(self.files[index]),
                        active_aux_heads=self.active_aux_heads,
                    )
                self._cache[index] = sample
            source_path = Path(os.path.abspath(self.files[index]))
            dataset_root = self.dataset_dir.expanduser().resolve()
            try:
                source_relative_path = source_path.relative_to(dataset_root)
            except ValueError as exc:
                raise ValueError(
                    "Memory target overlay source must be inside dataset_dir"
                ) from exc
            sample = apply_memory_target_overlay(
                sample,
                overlay,
                expected_source_relative_path=source_relative_path,
            )
        repair_cfg = self.four_head_repair_config
        validate_four_head_repair_contract(
            sample,
            required_mode=(
                repair_cfg.get("mode")
                if bool(repair_cfg.get("enabled", False))
                else None
            ),
            required_heads=(
                repair_cfg.get("required_heads")
                if bool(repair_cfg.get("enabled", False))
                else None
            ),
            expected_target_bindings=self.four_head_repair_target_bindings,
            source=str(self.files[index]),
        )
        if self.active_aux_heads is None:
            validate_teacher_sample(sample, source=str(self.files[index]))
        else:
            validate_teacher_sample(
                sample,
                source=str(self.files[index]),
                active_aux_heads=self.active_aux_heads,
            )
        # Re-price AFTER validation: the schema contract is defined on the
        # collected coverage-only labels, the path term is a training-time
        # objective change on top of them.
        sample = apply_path_cost_aware_teacher_scores(
            sample,
            lambda_per_meter=self.teacher_path_cost_lambda,
            source=str(self.files[index]),
        )
        if (
            self._cache is not None
            and self.semantic_target_overlay_dir is None
            and self.memory_target_overlay_dir is None
        ):
            self._cache[index] = (
                slim_source
                if slim_source is not None and os.environ.get("TEACHER_SLIM_CACHE", "1") != "0"
                else sample
            )
        return sample


def collate_teacher_samples(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(batch) != 1:
        raise ValueError("Current teacher training expects batch_size=1 due to variable graph/frontier sizes")
    return batch[0]


def _require_tensor(sample: Dict[str, Any], key: str, source: str) -> torch.Tensor:
    if key not in sample:
        raise KeyError(f"Sample {source} missing required key: {key}")
    value = sample[key]
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    return value


def _assert_tensor_equal(
    actual: Any,
    expected: torch.Tensor,
    *,
    key: str,
    source: str,
    atol: float = 1.0e-10,
    rtol: float = 1.0e-8,
) -> None:
    actual_t = torch.as_tensor(actual).detach().cpu()
    expected_t = torch.as_tensor(expected).detach().cpu()
    if actual_t.shape != expected_t.shape:
        raise ValueError(
            f"Sample {source} {key} shape {tuple(actual_t.shape)} != "
            f"recomputed shape {tuple(expected_t.shape)}"
        )
    if actual_t.dtype == torch.bool or expected_t.dtype == torch.bool:
        equal = torch.equal(actual_t.to(torch.bool), expected_t.to(torch.bool))
    elif actual_t.is_floating_point() or expected_t.is_floating_point():
        equal = torch.allclose(
            actual_t.to(torch.float64),
            expected_t.to(torch.float64),
            atol=float(atol),
            rtol=float(rtol),
            equal_nan=True,
        )
    else:
        equal = torch.equal(actual_t.to(torch.long), expected_t.to(torch.long))
    if not bool(equal):
        raise ValueError(f"Sample {source} {key} does not match the joint table")


def _validate_seed_panel(
    sample: Mapping[str, Any],
    key: str,
    *,
    purpose: str,
    source: str,
) -> list[int]:
    raw = sample[key]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"Sample {source} {key} must be a non-empty seed panel")
    if any(isinstance(value, bool) for value in raw):
        raise ValueError(f"Sample {source} {key} cannot contain booleans")
    try:
        values = [int(value) for value in raw]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Sample {source} {key} must contain integer seeds"
        ) from exc
    if len(values) != len(set(values)):
        raise ValueError(f"Sample {source} {key} must contain unique seeds")
    if sample[f"{key}_purpose"] != purpose:
        raise ValueError(f"Sample {source} {key} purpose is not frozen")
    if str(sample[f"{key}_sha256"]) != _seed_panel_sha256(values):
        raise ValueError(f"Sample {source} {key} SHA256 is not reproducible")
    return values


def _validate_provenance_mapping(
    value: Any,
    *,
    name: str,
    source: str,
    require_version: bool = False,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Sample {source} {name} must be a mapping")
    if not str(value.get("source", "")).strip():
        raise ValueError(f"Sample {source} {name}.source must be non-empty")
    if not _is_sha256(value.get("protocol_hash")):
        raise ValueError(f"Sample {source} {name}.protocol_hash must be SHA256")
    if require_version and not str(value.get("version", "")).strip():
        raise ValueError(f"Sample {source} {name}.version must be non-empty")
    protocol = value.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError(f"Sample {source} {name}.protocol must be a mapping")
    if str(value["protocol_hash"]) != _canonical_sha256(dict(protocol)):
        raise ValueError(
            f"Sample {source} {name}.protocol_hash is not reproducible"
        )
    return protocol


def _validate_exact_provenance_protocols(
    sample: Mapping[str, Any],
    *,
    selection_panel: Sequence[int],
    evaluation_panel: Sequence[int],
    input_protocol: Mapping[str, Any],
    label_protocol: Mapping[str, Any],
    environment_protocol: Mapping[str, Any],
    active_column_count: int,
    source: str,
) -> None:
    if sample.get("sample_provenance_schema") != CORRECTED_EXACT_PROVENANCE_SCHEMA:
        raise ValueError(f"Sample {source} corrected exact provenance schema is not frozen")

    if input_protocol.get("schema") != "corrected_exact_input_v1":
        raise ValueError(f"Sample {source} input provenance schema is not frozen")
    snapshot_payload = input_protocol.get("snapshot_payload")
    if not isinstance(snapshot_payload, Mapping):
        raise ValueError(f"Sample {source} snapshot payload must be a mapping")
    snapshot_hash = _canonical_sha256(dict(snapshot_payload))
    if (
        snapshot_hash != str(sample["snapshot_id"])
        or str(input_protocol.get("snapshot_id", "")) != snapshot_hash
        or str(input_protocol.get("snapshot_payload_sha256", "")) != snapshot_hash
    ):
        raise ValueError(f"Sample {source} snapshot provenance is not reproducible")
    expected_snapshot_fields = {
        "schema": "corrected_exact_2r_snapshot_v1",
        "scene": str(sample["scene"]),
        "episode": int(sample["episode"]),
        "step": int(sample["step"]),
        "sample_seed": int(sample["branch_seed"]),
        "rank_replay_seed": int(sample["rank_replay_seed"]),
        "rank_replay_count": len(selection_panel),
    }
    for key, expected in expected_snapshot_fields.items():
        if snapshot_payload.get(key) != expected:
            raise ValueError(
                f"Sample {source} snapshot payload {key} disagrees with sample"
            )
    if not isinstance(snapshot_payload.get("state_signature"), Mapping):
        raise ValueError(f"Sample {source} snapshot state signature must be a mapping")
    expected_active_ids = list(sample["physical_target_id"])[
        : int(active_column_count)
    ]
    if list(snapshot_payload.get("active_physical_target_ids", ())) != expected_active_ids:
        raise ValueError(
            f"Sample {source} snapshot active physical target IDs disagree"
        )
    if not isinstance(snapshot_payload.get("locked_physical_target_ids"), Mapping):
        raise ValueError(
            f"Sample {source} snapshot locked physical target IDs must be a mapping"
        )
    if input_protocol.get("branch_after_forbidden") is not True or str(
        input_protocol.get("student_input_source", "")
    ) != "pre_decision_server_belief":
        raise ValueError(f"Sample {source} input provenance is not causal/frozen")

    if label_protocol.get("schema") != "corrected_exact_label_v1":
        raise ValueError(f"Sample {source} label provenance schema is not frozen")
    if str(label_protocol.get("source", "")) != "fresh_seeded_branch_execution":
        raise ValueError(f"Sample {source} label provenance source is not frozen")
    if (
        label_protocol.get("selection_seed_panel_purpose")
        != SELECTION_PANEL_PURPOSE
        or label_protocol.get("evaluation_seed_panel_purpose")
        != EVALUATION_PANEL_PURPOSE
        or str(label_protocol.get("selection_seed_panel_sha256", ""))
        != _seed_panel_sha256(selection_panel)
        or str(label_protocol.get("evaluation_seed_panel_sha256", ""))
        != _seed_panel_sha256(evaluation_panel)
    ):
        raise ValueError(f"Sample {source} label seed-panel provenance disagrees")
    replay_seed = int(sample["rank_replay_seed"])
    if int(label_protocol.get("rank_replay_seed", replay_seed + 1)) != replay_seed:
        raise ValueError(f"Sample {source} label replay seed disagrees")
    if label_protocol.get("seed_derivation_schema") != "corrected_exact_2r_v1":
        raise ValueError(f"Sample {source} seed derivation schema is not frozen")
    expected_selection = _derive_exact_seed_panel(
        snapshot_id=str(sample["snapshot_id"]),
        base_seed=replay_seed,
        purpose=SELECTION_PANEL_PURPOSE,
        count=len(selection_panel),
    )
    expected_evaluation = _derive_exact_seed_panel(
        snapshot_id=str(sample["snapshot_id"]),
        base_seed=replay_seed,
        purpose=EVALUATION_PANEL_PURPOSE,
        count=len(evaluation_panel),
    )
    if list(selection_panel) != expected_selection or list(
        evaluation_panel
    ) != expected_evaluation:
        raise ValueError(f"Sample {source} seed panels are not reproducible")
    horizon = sample["execution_horizon_provenance"]
    if int(label_protocol.get("execute_repeat", 0)) != int(horizon["repeat_count"]):
        raise ValueError(f"Sample {source} label execution repeat disagrees")
    if label_protocol.get("joint_return_formula_id") != sample.get(
        "joint_return_formula_id"
    ) or dict(label_protocol.get("joint_return_formula_weights", {})) != dict(
        sample["joint_return_formula_weights"]
    ):
        raise ValueError(f"Sample {source} label return formula disagrees")
    if str(sample.get("joint_return_formula_id")) == (
        "deadline_team_union_coverage_auc_path_v1"
    ):
        objective = label_protocol.get("objective_provenance")
        if not isinstance(objective, Mapping):
            raise ValueError(
                f"Sample {source} path-AUC objective provenance is missing"
            )
        expected_objective = {
            "objective_schema": PATH_AUC_OBJECTIVE_SCHEMA,
            "coverage_metric_version": PATH_AUC_COVERAGE_METRIC_VERSION,
            "auc_integration_rule": PATH_AUC_INTEGRATION_RULE,
            "zero_path_policy": PATH_AUC_ZERO_PATH_POLICY,
            "continuation_policy": PATH_AUC_CONTINUATION_POLICY,
            "score_unit": "percentage_points",
            "coverage_history_scope": "episode_reset_to_branch_deadline",
            "curve_sample_cadence": "after_every_action_repeat_execution",
            "curve_origin": (
                "decision_snapshot_path_zero_with_episode_cumulative_coverage"
            ),
        }
        for key, expected in expected_objective.items():
            if objective.get(key) != expected:
                raise ValueError(
                    f"Sample {source} path-AUC objective {key} is not frozen"
                )
        if int(objective.get("deadline_steps_left", 0)) <= 0:
            raise ValueError(
                f"Sample {source} path-AUC deadline must be positive"
            )
        if int(objective.get("action_repeat_per_deadline_step", 0)) != int(
            label_protocol.get("execute_repeat", 0)
        ):
            raise ValueError(
                f"Sample {source} path-AUC action repeat disagrees"
            )
        if dict(sample.get("teacher_objective_provenance") or {}) != dict(
            objective
        ):
            raise ValueError(
                f"Sample {source} top-level path-AUC provenance disagrees"
            )
    meta = sample.get("meta")
    if not isinstance(meta, Mapping):
        raise ValueError(f"Sample {source} corrected exact meta must be a mapping")
    expected_meta_fields = {
        "sample_seed": int(sample["branch_seed"]),
        "episode_index": int(sample["episode"]),
        "episode_step": int(sample["step"]),
        "rollout_mode": str(label_protocol.get("rollout_mode", "")),
    }
    for key, expected in expected_meta_fields.items():
        if meta.get(key) != expected:
            raise ValueError(f"Sample {source} meta.{key} disagrees with provenance")
    try:
        rollout_distance_matches = math.isclose(
            float(meta["rollout_distance_m"]),
            float(label_protocol["rollout_distance_m"]),
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        )
    except (KeyError, TypeError, ValueError):
        rollout_distance_matches = False
    if not rollout_distance_matches:
        raise ValueError(
            f"Sample {source} meta.rollout_distance_m disagrees with provenance"
        )

    if environment_protocol.get("schema") != "corrected_exact_environment_v1":
        raise ValueError(f"Sample {source} environment provenance schema is not frozen")
    environment = sample["environment_provenance"]
    if (
        str(environment_protocol.get("environment_source", ""))
        != str(environment["source"])
        or str(environment_protocol.get("environment_version", ""))
        != str(environment["version"])
        or environment_protocol.get("restore") != "snapshot_state_restore_state"
        or environment_protocol.get("branch_isolation")
        != "fresh_env_same_frozen_snapshot"
        or environment_protocol.get("branch_rng")
        != "post_restore_scoped_reseed_v1"
    ):
        raise ValueError(f"Sample {source} environment provenance disagrees")


def _validate_execution_horizon_provenance(
    value: Any,
    *,
    source: str,
) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(
            f"Sample {source} execution_horizon_provenance must be a mapping"
        )
    per_repeat = float(value.get("per_repeat_motion_budget_m", float("nan")))
    repeats = int(value.get("repeat_count", 0))
    actual = float(value.get("actual_execution_horizon_m", float("nan")))
    declared = float(value.get("declared_execution_horizon_m", float("nan")))
    spacing = float(value.get("scan_spacing_m", float("nan")))
    if (
        not all(math.isfinite(item) and item > 0.0 for item in (per_repeat, actual, declared, spacing))
        or repeats < 1
    ):
        raise ValueError(
            f"Sample {source} execution horizon values must be finite and positive"
        )
    expected = per_repeat * repeats
    if not math.isclose(actual, expected, rel_tol=1.0e-9, abs_tol=1.0e-9):
        raise ValueError(f"Sample {source} execution horizon is not reproducible")
    if not math.isclose(declared, actual, rel_tol=1.0e-9, abs_tol=1.0e-9):
        raise ValueError(f"Sample {source} declared/actual horizon mismatch")
    if value.get("declared_matches_actual") is not True:
        raise ValueError(
            f"Sample {source} execution horizon must declare an exact match"
        )


def _validate_rank_noise_contract(
    sample: Mapping[str, Any],
    *,
    actions: torch.Tensor,
    score_mask: torch.Tensor,
    active_column_count: int,
    private_column_semantic: Sequence[str],
    physical_target_ids: Sequence[Optional[str]],
    return_tie_tolerance: float,
    selection_seed_panel: Sequence[int],
    source: str,
) -> None:
    indices = torch.as_tensor(sample["rank_pair_indices"], dtype=torch.long)
    halfwidth = torch.as_tensor(sample["rank_noise_halfwidth"], dtype=torch.float64)
    pair_mask = torch.as_tensor(sample["rank_pair_mask"], dtype=torch.bool)
    measured_mask = torch.as_tensor(
        sample["rank_pair_measured_mask"], dtype=torch.bool
    )
    if indices.dim() != 2 or tuple(indices.shape[1:]) != (3,):
        raise ValueError(f"Sample {source} rank_pair_indices must be [P,3]")
    pair_count = int(indices.shape[0])
    if any(
        tuple(value.shape) != (pair_count,)
        for value in (halfwidth, pair_mask, measured_mask)
    ):
        raise ValueError(f"Sample {source} rank tensors must have shape [P]")
    if pair_count:
        rows, left, right = indices.unbind(dim=1)
        in_range = (
            (rows >= 0)
            & (rows < score_mask.shape[0])
            & (left >= 0)
            & (left < score_mask.shape[1])
            & (right >= 0)
            & (right < score_mask.shape[1])
            & (left != right)
        )
        if not bool(in_range.all()):
            raise ValueError(f"Sample {source} rank_pair_indices is out of range")
        legal_pair = score_mask[rows, left] & score_mask[rows, right]
        if bool((measured_mask & ~legal_pair).any()) or bool(
            (pair_mask & ~measured_mask).any()
        ):
            raise ValueError(
                f"Sample {source} rank masks enable an unmeasured/illegal pair"
            )
    expected_indices = enumerate_rank_pairs(score_mask)
    if not torch.equal(indices.detach().cpu(), expected_indices):
        raise ValueError(
            f"Sample {source} rank_pair_indices must enumerate every legal pair"
        )

    repeat_count = int(sample["rank_replay_repeat_count"])
    if repeat_count != len(selection_seed_panel):
        raise ValueError(
            f"Sample {source} rank replay count must match selection seed panel"
        )
    protocol = sample["rank_replay_protocol"]
    if not isinstance(protocol, Mapping):
        raise ValueError(f"Sample {source} rank_replay_protocol must be a mapping")
    if str(sample["rank_replay_protocol_hash"]) != _canonical_sha256(dict(protocol)):
        raise ValueError(
            f"Sample {source} rank replay protocol hash is not reproducible"
        )
    if not _is_sha256(sample["rank_replay_evidence_hash"]):
        raise ValueError(f"Sample {source} rank replay evidence hash must be SHA256")
    if int(sample["rank_replay_seed"]) != int(protocol.get("replay_seed", -1)):
        raise ValueError(f"Sample {source} rank replay seed disagrees with protocol")
    replay_indices = torch.as_tensor(
        sample["rank_replay_indices"], dtype=torch.long
    ).detach().cpu()
    if not torch.equal(replay_indices, torch.arange(repeat_count, dtype=torch.long)):
        raise ValueError(
            f"Sample {source} rank replay indices must be contiguous from zero"
        )

    status = str(sample["rank_noise_evidence_status"])
    method = str(sample["rank_noise_method"])
    if str(protocol.get("method", "")) != method:
        raise ValueError(f"Sample {source} rank replay method disagrees with protocol")
    protocol_repeat_count = protocol.get(
        "replay_count", protocol.get("replay_repeat_count", -1)
    )
    if int(protocol_repeat_count) != repeat_count:
        raise ValueError(f"Sample {source} rank replay count disagrees with protocol")
    if str(protocol.get("joint_action_hash", "")) != str(
        sample["joint_action_hash"]
    ):
        raise ValueError(
            f"Sample {source} rank replay action hash disagrees with joint table"
        )
    if int(sample["rank_resolvable_pair_count"]) != int(pair_mask.sum()) or int(
        sample["rank_measured_pair_count"]
    ) != int(measured_mask.sum()):
        raise ValueError(f"Sample {source} rank pair counts disagree with masks")
    if repeat_count == 1:
        if status != "insufficient" or method != SINGLE_REPLAY_RANK_METHOD:
            raise ValueError(
                f"Sample {source} single replay must be evidence insufficient"
            )
        if bool(pair_mask.any()) or bool(measured_mask.any()):
            raise ValueError(
                f"Sample {source} single replay must disable every rank pair"
            )
        if not bool(torch.isnan(halfwidth).all()):
            raise ValueError(
                f"Sample {source} single replay rank halfwidth must remain unknown"
            )
        if int(sample["rank_resolvable_pair_count"]) != 0 or int(
            sample["rank_measured_pair_count"]
        ) != 0:
            raise ValueError(
                f"Sample {source} single replay cannot claim measured rank evidence"
            )
        expected_evidence_hash = _canonical_sha256(
            {
                "rank_replay_protocol_hash": sample[
                    "rank_replay_protocol_hash"
                ],
                "joint_returns_by_seed": torch.as_tensor(
                    sample["joint_returns_by_seed"], dtype=torch.float64
                ).tolist(),
            }
        )
        if str(sample["rank_replay_evidence_hash"]) != expected_evidence_hash:
            raise ValueError(
                f"Sample {source} single replay evidence hash is not reproducible"
            )
        return
    if repeat_count < 3:
        raise ValueError(f"Sample {source} rank replay count must be 1 or at least 3")
    if status != "sufficient" or method != EXACT_REPLAY_METHOD:
        raise ValueError(f"Sample {source} multi-replay rank evidence is not sufficient")
    if not bool(torch.isfinite(halfwidth).all()) or bool((halfwidth < 0).any()):
        raise ValueError(
            f"Sample {source} sufficient rank halfwidth must be finite/non-negative"
        )
    formal_required = {
        "joint_returns_by_replay",
        "rank_replay_teacher_matrix_mplus",
        "rank_replay_teacher_matrix_mminus",
        "rank_replay_teacher_matrix_advantage",
        "rank_pair_gap",
        "rank_replay_pair_gap",
        "rank_noise_target_matrix",
        "rank_noise_alpha",
        "rank_noise_quantile",
        "rank_noise_train_return_iqr",
        "rank_noise_epsilon_num",
    }
    missing_formal = sorted(formal_required - set(sample))
    if missing_formal:
        raise KeyError(
            f"Sample {source} multi-replay rank evidence is incomplete; "
            f"missing {missing_formal}"
        )
    recomputed = calibrate_exact_replay_rank_noise(
        actions,
        sample["joint_returns_by_seed"],
        score_valid_mask=score_mask,
        active_column_count=int(active_column_count),
        private_column_semantic=private_column_semantic,
        physical_target_ids=physical_target_ids,
        target_matrix=str(protocol["target_matrix"]),
        train_return_iqr=float(protocol["train_return_iqr"]),
        replay_seed=int(sample["rank_replay_seed"]),
        alpha=float(protocol["alpha"]),
        return_tie_tolerance=float(return_tie_tolerance),
        allow_noop=True,
        require_at_least_one_action=False,
        expected_joint_action_hash=str(sample["joint_action_hash"]),
    )
    for key in (
        "joint_returns_by_replay",
        "rank_replay_teacher_matrix_mplus",
        "rank_replay_teacher_matrix_mminus",
        "rank_replay_teacher_matrix_advantage",
        "rank_pair_indices",
        "rank_pair_gap",
        "rank_replay_pair_gap",
        "rank_pair_measured_mask",
        "rank_noise_halfwidth",
        "rank_pair_mask",
        "rank_replay_indices",
    ):
        _assert_tensor_equal(sample[key], recomputed[key], key=key, source=source)
    for key in (
        "rank_noise_target_matrix",
        "rank_noise_method",
        "rank_noise_alpha",
        "rank_noise_quantile",
        "rank_noise_train_return_iqr",
        "rank_noise_epsilon_num",
        "rank_replay_seed",
        "rank_replay_repeat_count",
        "rank_replay_protocol_hash",
        "rank_replay_evidence_hash",
        "rank_noise_evidence_status",
        "rank_resolvable_pair_count",
        "rank_measured_pair_count",
    ):
        if sample[key] != recomputed[key]:
            raise ValueError(
                f"Sample {source} {key} does not match replay recomputation"
            )


def _validate_exact_2r_provenance_and_outcomes(
    sample: Mapping[str, Any],
    *,
    actions: torch.Tensor,
    joint_returns: torch.Tensor,
    joint_components: torch.Tensor,
    pair_mask: torch.Tensor,
    score_mask: torch.Tensor,
    semantics: Sequence[str],
    return_formula_weights: Mapping[str, float],
    source: str,
) -> None:
    if not _is_sha256(sample["snapshot_id"]):
        raise ValueError(f"Sample {source} snapshot_id must be SHA256")
    if not str(sample["scene"]).strip():
        raise ValueError(f"Sample {source} scene must be non-empty")
    for key in ("episode", "step"):
        if isinstance(sample[key], bool) or int(sample[key]) < 0:
            raise ValueError(f"Sample {source} {key} must be a non-negative integer")
    if isinstance(sample["branch_seed"], bool):
        raise ValueError(f"Sample {source} branch_seed must be an integer")
    int(sample["branch_seed"])

    selection_panel = _validate_seed_panel(
        sample,
        "selection_seed_panel",
        purpose=SELECTION_PANEL_PURPOSE,
        source=source,
    )
    evaluation_panel = _validate_seed_panel(
        sample,
        "evaluation_seed_panel",
        purpose=EVALUATION_PANEL_PURPOSE,
        source=source,
    )
    if set(selection_panel).intersection(evaluation_panel):
        raise ValueError(
            f"Sample {source} selection/evaluation seed panels must be disjoint"
        )

    input_protocol = _validate_provenance_mapping(
        sample["input_provenance"], name="input_provenance", source=source
    )
    label_protocol = _validate_provenance_mapping(
        sample["label_provenance"], name="label_provenance", source=source
    )
    environment_protocol = _validate_provenance_mapping(
        sample["environment_provenance"],
        name="environment_provenance",
        source=source,
        require_version=True,
    )
    _validate_execution_horizon_provenance(
        sample["execution_horizon_provenance"], source=source
    )
    _validate_exact_provenance_protocols(
        sample,
        selection_panel=selection_panel,
        evaluation_panel=evaluation_panel,
        input_protocol=input_protocol,
        label_protocol=label_protocol,
        environment_protocol=environment_protocol,
        active_column_count=int(pair_mask.shape[1]),
        source=source,
    )

    owners = list(sample["physical_target_owner"])
    expected_owners: list[Optional[int]] = [None] * pair_mask.shape[1] + [0, 1]
    if owners != expected_owners:
        raise ValueError(
            f"Sample {source} physical_target_owner must mark owner-private columns"
        )
    mapping_payload = {
        "physical_target_id": list(sample["physical_target_id"]),
        "physical_target_owner": owners,
        "private_column_semantic": list(semantics),
    }
    if str(sample["physical_target_mapping_hash"]) != _canonical_sha256(
        mapping_payload
    ):
        raise ValueError(
            f"Sample {source} physical target mapping hash is not reproducible"
        )

    pair_names = [str(name) for name in sample["pair_outcome_component_names"]]
    if not pair_names or len(pair_names) != len(set(pair_names)):
        raise ValueError(
            f"Sample {source} pair outcome component names must be unique/non-empty"
        )
    pair_outcomes = torch.as_tensor(sample["pair_outcomes"], dtype=torch.float64)
    pair_measured = torch.as_tensor(
        sample["pair_outcome_measured_mask"], dtype=torch.bool
    )
    expected_pair_shape = (*pair_mask.shape, len(pair_names))
    if tuple(pair_outcomes.shape) != expected_pair_shape or tuple(
        pair_measured.shape
    ) != expected_pair_shape:
        raise ValueError(
            f"Sample {source} pair outcomes/mask must be [N,M,C]"
        )
    if bool((pair_measured & ~pair_mask.unsqueeze(-1)).any()):
        raise ValueError(
            f"Sample {source} pair outcome mask exceeds pair_label_mask"
        )
    if bool(pair_measured.any()) and not bool(
        torch.isfinite(pair_outcomes[pair_measured]).all()
    ):
        raise ValueError(f"Sample {source} measured pair outcomes must be finite")
    pair_by_seed = torch.as_tensor(
        sample["pair_outcomes_by_seed"], dtype=torch.float64
    )
    pair_measured_by_seed = torch.as_tensor(
        sample["pair_outcome_measured_by_seed"], dtype=torch.bool
    )
    expected_by_seed_shape = (
        *pair_mask.shape,
        len(selection_panel),
        len(pair_names),
    )
    if tuple(pair_by_seed.shape) != expected_by_seed_shape or tuple(
        pair_measured_by_seed.shape
    ) != expected_by_seed_shape:
        raise ValueError(
            f"Sample {source} pair outcomes by seed must be [N,M,R_sel,C]"
        )
    if bool(
        (
            pair_measured_by_seed
            & ~pair_mask[:, :, None, None]
        ).any()
    ):
        raise ValueError(
            f"Sample {source} pair outcome seed mask exceeds pair_label_mask"
        )
    if bool(pair_measured_by_seed.any()) and not bool(
        torch.isfinite(pair_by_seed[pair_measured_by_seed]).all()
    ):
        raise ValueError(
            f"Sample {source} measured pair outcomes by seed must be finite"
        )
    expected_pair_measured = pair_measured_by_seed.all(dim=2) & pair_mask.unsqueeze(
        -1
    )
    if not torch.equal(pair_measured, expected_pair_measured):
        raise ValueError(
            f"Sample {source} pair outcome mask must require every selection seed"
        )
    pair_protocol = sample["pair_outcome_aggregation_protocol"]
    if not isinstance(pair_protocol, Mapping):
        raise ValueError(
            f"Sample {source} pair outcome aggregation protocol must be a mapping"
        )
    expected_pair_protocol = {
        "schema_version": 1,
        "selection_seed_panel_sha256": sample["selection_seed_panel_sha256"],
        "support": "max_selection_mean_joint_return_first_exact_table_index",
        "continuous": "arithmetic_mean_over_selection_seed_panel",
        "categorical": {"target_region_outcome": "mode_tie_smallest"},
        "missing": "measured_only_if_present_for_every_selection_seed",
    }
    if dict(pair_protocol) != expected_pair_protocol or str(
        sample["pair_outcome_aggregation_protocol_hash"]
    ) != _canonical_sha256(expected_pair_protocol):
        raise ValueError(
            f"Sample {source} pair outcome aggregation protocol is not frozen"
        )
    for component_index, name in enumerate(pair_names):
        component_mask = pair_measured[..., component_index]
        if name == "target_region_outcome":
            expected_component = torch.full_like(
                pair_outcomes[..., component_index], float("nan")
            )
            for robot_idx, frontier_idx in torch.nonzero(
                component_mask, as_tuple=False
            ).tolist():
                values = [
                    int(value)
                    for value in pair_by_seed[
                        robot_idx, frontier_idx, :, component_index
                    ].tolist()
                ]
                counts = {
                    value: values.count(value) for value in set(values)
                }
                max_count = max(counts.values())
                expected_component[robot_idx, frontier_idx] = min(
                    value
                    for value, count in counts.items()
                    if count == max_count
                )
        else:
            expected_component = pair_by_seed[..., component_index].mean(dim=2)
        _assert_tensor_equal(
            pair_outcomes[..., component_index][component_mask],
            expected_component[component_mask],
            key=f"pair_outcomes_by_seed.{name}",
            source=source,
        )
        if name not in sample:
            continue
        values = torch.as_tensor(sample[name], dtype=torch.float64)
        if tuple(values.shape) != tuple(pair_mask.shape):
            raise ValueError(f"Sample {source} pair outcome component {name} shape drift")
        _assert_tensor_equal(
            pair_outcomes[..., component_index][component_mask],
            values[component_mask],
            key=f"pair_outcomes.{name}",
            source=source,
            atol=1.0e-6,
            rtol=1.0e-6,
        )

    by_seed = torch.as_tensor(sample["joint_returns_by_seed"], dtype=torch.float64)
    components_by_seed = torch.as_tensor(
        sample["joint_return_components_by_seed"], dtype=torch.float64
    )
    action_count, component_count = joint_components.shape
    if tuple(by_seed.shape) != (action_count, len(selection_panel)):
        raise ValueError(f"Sample {source} joint_returns_by_seed must be [A,R_sel]")
    if tuple(components_by_seed.shape) != (
        action_count,
        len(selection_panel),
        component_count,
    ):
        raise ValueError(
            f"Sample {source} joint_return_components_by_seed must be [A,R_sel,C]"
        )
    if not bool(torch.isfinite(by_seed).all()) or not bool(
        torch.isfinite(components_by_seed).all()
    ):
        raise ValueError(f"Sample {source} joint selection outcomes must be finite")
    _assert_tensor_equal(
        by_seed.mean(dim=1), joint_returns, key="joint_returns_by_seed.mean", source=source
    )
    _assert_tensor_equal(
        components_by_seed.mean(dim=1),
        joint_components,
        key="joint_return_components_by_seed.mean",
        source=source,
    )
    formula_id = str(sample["joint_return_formula_id"])

    def reconstruct(component_tensor: torch.Tensor) -> torch.Tensor:
        if formula_id == "deadline_team_union_coverage_auc_path_v1":
            return (
                component_tensor[..., 0]
                * return_formula_weights["coverage_auc_path_pp"]
            )
        return (
            component_tensor[..., 0]
            * return_formula_weights["coverage_gain"]
            + component_tensor[..., 1]
            * return_formula_weights["cleared_count"]
            + component_tensor[..., 2]
            * return_formula_weights["remaining_distance_sum"]
            + (component_tensor[..., 3] == 0).to(torch.float64)
            * return_formula_weights["all_private_idle_indicator"]
        )

    reconstructed_by_seed = reconstruct(components_by_seed)
    _assert_tensor_equal(
        by_seed,
        reconstructed_by_seed,
        key="joint_returns_by_seed_from_components",
        source=source,
    )

    evaluation_by_seed = torch.as_tensor(
        sample["joint_evaluation_returns_by_seed"], dtype=torch.float64
    )
    evaluation_components = torch.as_tensor(
        sample["joint_evaluation_return_components_by_seed"], dtype=torch.float64
    )
    evaluation_mean = torch.as_tensor(
        sample["joint_evaluation_returns"], dtype=torch.float64
    )
    if tuple(evaluation_by_seed.shape) != (action_count, len(evaluation_panel)):
        raise ValueError(
            f"Sample {source} joint_evaluation_returns_by_seed must be [A,R_eval]"
        )
    if tuple(evaluation_components.shape) != (
        action_count,
        len(evaluation_panel),
        component_count,
    ):
        raise ValueError(
            f"Sample {source} evaluation return components must be [A,R_eval,C]"
        )
    if (
        tuple(evaluation_mean.shape) != (action_count,)
        or not bool(torch.isfinite(evaluation_by_seed).all())
        or not bool(torch.isfinite(evaluation_components).all())
    ):
        raise ValueError(f"Sample {source} joint evaluation outcomes are invalid")
    _assert_tensor_equal(
        evaluation_by_seed.mean(dim=1),
        evaluation_mean,
        key="joint_evaluation_returns_by_seed.mean",
        source=source,
    )
    reconstructed_evaluation_by_seed = reconstruct(evaluation_components)
    _assert_tensor_equal(
        evaluation_by_seed,
        reconstructed_evaluation_by_seed,
        key="joint_evaluation_returns_by_seed_from_components",
        source=source,
    )

    keep_outcome = torch.as_tensor(sample["private_keep_outcome"], dtype=torch.float64)
    noop_outcome = torch.as_tensor(sample["private_noop_outcome"], dtype=torch.float64)
    keep_mask = torch.as_tensor(sample["private_keep_outcome_mask"], dtype=torch.bool)
    noop_mask = torch.as_tensor(sample["private_noop_outcome_mask"], dtype=torch.bool)
    private_indices = torch.as_tensor(
        sample["private_outcome_action_index"], dtype=torch.long
    )
    if tuple(keep_outcome.shape) != (2, component_count) or tuple(
        noop_outcome.shape
    ) != (2, component_count):
        raise ValueError(f"Sample {source} private outcomes must be [N,C_R]")
    expected_keep = torch.tensor(
        [semantic == "KEEP" for semantic in semantics], dtype=torch.bool
    )
    if not torch.equal(keep_mask, expected_keep) or not torch.equal(
        noop_mask, ~expected_keep
    ):
        raise ValueError(f"Sample {source} private outcome masks disagree with semantics")
    if tuple(private_indices.shape) != (2,):
        raise ValueError(f"Sample {source} private_outcome_action_index must be [N]")
    for robot_idx, semantic in enumerate(semantics):
        action_index = int(private_indices[robot_idx])
        private_column = pair_mask.shape[1] + robot_idx
        if not (0 <= action_index < action_count) or int(
            actions[action_index, robot_idx]
        ) != private_column:
            raise ValueError(
                f"Sample {source} private outcome action is not owner-private"
            )
        support = torch.nonzero(
            actions[:, robot_idx] == private_column, as_tuple=False
        ).flatten()
        best_value = joint_returns[support].max()
        expected_index = int(
            support[
                torch.nonzero(
                    joint_returns[support] == best_value, as_tuple=False
                ).flatten()[0]
            ].item()
        )
        if action_index != expected_index:
            raise ValueError(
                f"Sample {source} private outcome action is not canonical mplus support"
            )
        selected_outcome = keep_outcome if semantic == "KEEP" else noop_outcome
        _assert_tensor_equal(
            selected_outcome[robot_idx],
            joint_components[action_index],
            key=f"private_{semantic.lower()}_outcome",
            source=source,
        )
        absent_outcome = noop_outcome if semantic == "KEEP" else keep_outcome
        if bool(torch.isfinite(absent_outcome[robot_idx]).any()):
            raise ValueError(
                f"Sample {source} non-semantic private outcome must remain unknown"
            )
    expected_private_protocol_hash = _canonical_sha256(
        {
            "joint_action_hash": sample["joint_action_hash"],
            "support": "mplus_conditioned_first_exact_table_index",
            "component_names": [str(value) for value in sample["joint_return_component_names"]],
        }
    )
    if str(sample["private_outcome_protocol_hash"]) != (
        expected_private_protocol_hash
    ):
        raise ValueError(
            f"Sample {source} private outcome protocol hash is not reproducible"
        )

    _validate_rank_noise_contract(
        sample,
        actions=actions,
        score_mask=score_mask,
        active_column_count=pair_mask.shape[1],
        private_column_semantic=semantics,
        physical_target_ids=sample["physical_target_id"],
        return_tie_tolerance=float(sample["return_tie_tolerance"]),
        selection_seed_panel=selection_panel,
        source=source,
    )


def _validate_owner_private_bc_contract(
    sample: Dict[str, Any],
    *,
    source: str,
) -> Optional[tuple[int, int]]:
    """Validate the lightweight exact-execution BC decision matrix.

    This schema is deliberately separate from the corrected O3b exact-rollout
    schema below.  It says only that a recorded active-only partial matching
    was lifted into owner-private columns; it does not claim counterfactual
    KEEP/NOOP consequence measurements.
    """

    schema = sample.get("decision_supervision_schema")
    if schema is None:
        return None
    if schema != OWNER_PRIVATE_BC_SCHEMA:
        raise ValueError(
            f"Sample {source} has unsupported decision_supervision_schema={schema!r}"
        )
    required = {
        "active_column_count",
        "private_column_semantic",
        "owner_private_locked_target_valid",
        "owner_private_bc_conversion",
        "teacher_scores_active_only",
        "score_valid_mask_active_only",
        "teacher_assignment_active_only",
        "teacher_scores",
        "score_valid_mask",
        "teacher_assignment",
    }
    missing = sorted(required - set(sample))
    if missing:
        raise KeyError(
            f"Sample {source} owner-private BC schema is incomplete; missing {missing}"
        )

    pair_mask = torch.as_tensor(
        sample.get("label_mask", sample.get("valid_mask")), dtype=torch.bool
    )
    if pair_mask.dim() != 2:
        raise ValueError(f"Sample {source} active pair mask must be [N,M]")
    num_robots, active_columns = map(int, pair_mask.shape)
    if int(sample["active_column_count"]) != active_columns:
        raise ValueError(
            f"Sample {source} active_column_count disagrees with pair mask"
        )
    full_shape = (num_robots, active_columns + num_robots)
    score_mask = torch.as_tensor(sample["score_valid_mask"], dtype=torch.bool)
    teacher_scores = torch.as_tensor(sample["teacher_scores"], dtype=torch.float32)
    if tuple(score_mask.shape) != full_shape or tuple(teacher_scores.shape) != full_shape:
        raise ValueError(
            f"Sample {source} owner-private score tensors must be [N,M+N]={full_shape}"
        )
    active_mask = torch.as_tensor(
        sample["score_valid_mask_active_only"], dtype=torch.bool
    )
    active_scores = torch.as_tensor(
        sample["teacher_scores_active_only"], dtype=torch.float32
    )
    if tuple(active_mask.shape) != (num_robots, active_columns) or tuple(
        active_scores.shape
    ) != (num_robots, active_columns):
        raise ValueError(
            f"Sample {source} active-only anchors must have shape [N,M]"
        )
    if not torch.equal(score_mask[:, :active_columns], active_mask):
        raise ValueError(
            f"Sample {source} owner-private conversion changed the active score mask"
        )
    if not torch.allclose(
        teacher_scores[:, :active_columns],
        active_scores,
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    ):
        raise ValueError(
            f"Sample {source} owner-private conversion changed an active teacher score"
        )
    expected_private_mask = torch.eye(num_robots, dtype=torch.bool)
    if not torch.equal(score_mask[:, active_columns:], expected_private_mask):
        raise ValueError(
            f"Sample {source} private columns must be owner-only"
        )
    if not bool(torch.isfinite(teacher_scores[score_mask]).all()):
        raise ValueError(
            f"Sample {source} teacher scores must be finite on every decision cell"
        )

    active_assignment = torch.as_tensor(
        sample["teacher_assignment_active_only"], dtype=torch.long
    ).reshape(-1)
    assignment = torch.as_tensor(sample["teacher_assignment"], dtype=torch.long).reshape(-1)
    if active_assignment.shape != (num_robots,) or assignment.shape != (num_robots,):
        raise ValueError(f"Sample {source} assignments must have shape [N]")
    expected_assignment = active_assignment.clone()
    unassigned = expected_assignment < 0
    expected_assignment[unassigned] = active_columns + torch.arange(num_robots)[
        unassigned
    ]
    if not torch.equal(assignment, expected_assignment):
        raise ValueError(
            f"Sample {source} private targets must exactly replace active -1 rows"
        )
    rows = torch.arange(num_robots)
    if not bool(score_mask[rows, assignment].all()) or int(
        torch.unique(assignment).numel()
    ) != num_robots:
        raise ValueError(
            f"Sample {source} owner-private target must be a legal one-to-one full matching"
        )
    from graph_scorer.teacher.utility_teacher import build_teacher_assignment

    decoded = build_teacher_assignment(teacher_scores, score_mask)
    if not torch.equal(decoded, assignment):
        raise ValueError(
            f"Sample {source} owner-private scores do not decode to the recorded target"
        )

    locked_valid = _history_locked_target_valid(sample, num_robots)
    declared_locked = torch.as_tensor(
        sample["owner_private_locked_target_valid"], dtype=torch.bool
    ).reshape(-1)
    semantics = [str(value).upper() for value in sample["private_column_semantic"]]
    if declared_locked.shape != (num_robots,) or not torch.equal(
        declared_locked, locked_valid
    ):
        raise ValueError(
            f"Sample {source} owner-private locked-target provenance is stale"
        )
    if len(semantics) != num_robots or any(
        value not in {"KEEP", "NOOP"} for value in semantics
    ):
        raise ValueError(
            f"Sample {source} private_column_semantic must contain N KEEP|NOOP values"
        )
    expected_semantics = ["KEEP" if bool(value) else "NOOP" for value in locked_valid]
    if semantics != expected_semantics:
        raise ValueError(
            f"Sample {source} private semantics disagree with causal history"
        )
    conversion = sample["owner_private_bc_conversion"]
    if not isinstance(conversion, Mapping) or conversion.get("schema") != OWNER_PRIVATE_BC_SCHEMA:
        raise ValueError(
            f"Sample {source} owner_private_bc_conversion provenance is invalid"
        )
    if int(conversion.get("unassigned_row_count", -1)) != int(unassigned.sum()):
        raise ValueError(
            f"Sample {source} owner-private unassigned-row count is inconsistent"
        )
    return full_shape


def _validate_joint_teacher_contract(
    sample: Dict[str, Any],
    *,
    source: str,
) -> Optional[tuple[int, int]]:
    """Validate and independently recompute a corrected exact O3b sample.

    Legacy pair-only datasets omit ``teacher_label_exact_or_sampled`` and pass
    through untouched.  Once a sample opts into the corrected schema, the
    complete exact table is mandatory; a partial/stub payload is rejected.
    """

    owner_private_shape = _validate_owner_private_bc_contract(
        sample, source=source
    )
    if owner_private_shape is not None:
        return owner_private_shape

    schema_kind = sample.get("teacher_label_exact_or_sampled")
    joint_markers = {
        "joint_action_columns",
        "joint_returns",
        "joint_return_components",
        "joint_return_component_names",
        "joint_return_formula_id",
        "joint_return_formula_weights",
        "teacher_matrix_mplus",
        "teacher_matrix_mminus",
        "teacher_matrix_advantage",
        "teacher_matrix_single_pair_o1",
    }
    present_markers = sorted(key for key in joint_markers if key in sample)
    if schema_kind is None and not present_markers:
        return None
    if schema_kind != "exact":
        raise ValueError(
            f"Sample {source} corrected deadline schema requires "
            "teacher_label_exact_or_sampled='exact'"
        )

    required = {
        "pair_label_mask",
        "score_valid_mask",
        "joint_action_columns",
        "joint_returns",
        "joint_return_components",
        "joint_return_component_names",
        "joint_return_formula_id",
        "joint_return_formula_weights",
        "joint_table_complete",
        "joint_action_count_total",
        "joint_action_count_evaluated",
        "joint_allow_noop",
        "joint_require_at_least_one_action",
        "all_private_action_present",
        "all_private_action_hash",
        "joint_action_hash",
        "physical_target_id",
        "private_column_semantic",
        "locked_target_valid",
        "teacher_matrix_mplus",
        "teacher_matrix_mminus",
        "teacher_matrix_advantage",
        "teacher_matrix_single_pair_o1",
        "mplus_feasible_mask",
        "mminus_feasible_mask",
        "mplus_support_ok_mask",
        "mminus_support_ok_mask",
        "mplus_measured_mask",
        "mminus_measured_mask",
        "advantage_measured_mask",
        "mplus_mask",
        "mminus_mask",
        "advantage_mask",
        "single_pair_o1_mask",
        "edge_positive_action_count_total",
        "edge_negative_action_count_total",
        "edge_positive_sample_count",
        "edge_negative_sample_count",
        "required_positive_support",
        "required_negative_support",
        "snapshot_support_complete",
        "return_tie_tolerance",
        "return_optimal_action_set",
        "canonical_best_assignment",
        "declared_action_columns",
        "executed_action_columns",
        "direct_best_return",
        "teacher_best_kind",
        "rank_pair_indices",
        "rank_noise_halfwidth",
        "rank_pair_mask",
        "joint_protocol_hash",
    }
    missing = sorted(key for key in required if key not in sample)
    if missing:
        raise KeyError(
            f"Sample {source} exact joint schema is incomplete; missing {missing}"
        )

    pair_mask = torch.as_tensor(sample["pair_label_mask"], dtype=torch.bool)
    score_mask = torch.as_tensor(sample["score_valid_mask"], dtype=torch.bool)
    if pair_mask.dim() != 2 or score_mask.dim() != 2:
        raise ValueError(
            f"Sample {source} pair_label_mask/score_valid_mask must be matrices"
        )
    num_robots, active_columns = map(int, pair_mask.shape)
    if tuple(score_mask.shape) != (num_robots, active_columns + num_robots):
        raise ValueError(
            f"Sample {source} score_valid_mask must be [N,M+N], got "
            f"{tuple(score_mask.shape)} for pair shape {tuple(pair_mask.shape)}"
        )
    if num_robots == 2:
        exact_2r_required = {
            "sample_provenance_schema",
            "snapshot_id",
            "scene",
            "episode",
            "step",
            "branch_seed",
            "selection_seed_panel",
            "selection_seed_panel_purpose",
            "selection_seed_panel_sha256",
            "evaluation_seed_panel",
            "evaluation_seed_panel_purpose",
            "evaluation_seed_panel_sha256",
            "input_provenance",
            "label_provenance",
            "environment_provenance",
            "execution_horizon_provenance",
            "physical_target_owner",
            "physical_target_mapping_hash",
            "pair_outcome_component_names",
            "pair_outcomes",
            "pair_outcome_measured_mask",
            "pair_outcomes_by_seed",
            "pair_outcome_measured_by_seed",
            "pair_outcome_aggregation_protocol",
            "pair_outcome_aggregation_protocol_hash",
            "joint_returns_by_seed",
            "joint_return_components_by_seed",
            "joint_evaluation_returns",
            "joint_evaluation_returns_by_seed",
            "joint_evaluation_return_components_by_seed",
            "private_keep_outcome",
            "private_noop_outcome",
            "private_keep_outcome_mask",
            "private_noop_outcome_mask",
            "private_outcome_action_index",
            "private_outcome_protocol_hash",
            "rank_pair_measured_mask",
            "rank_noise_method",
            "rank_noise_evidence_status",
            "rank_replay_seed",
            "rank_replay_repeat_count",
            "rank_replay_indices",
            "rank_replay_protocol",
            "rank_replay_protocol_hash",
            "rank_replay_evidence_hash",
            "rank_resolvable_pair_count",
            "rank_measured_pair_count",
        }
        missing_2r = sorted(exact_2r_required - set(sample))
        if missing_2r:
            raise KeyError(
                f"Sample {source} exact 2R schema/provenance is incomplete; "
                f"missing {missing_2r}"
            )
    legacy_label_mask = torch.as_tensor(
        sample.get("label_mask", sample.get("valid_mask")), dtype=torch.bool
    )
    if not torch.equal(legacy_label_mask, pair_mask):
        raise ValueError(
            f"Sample {source} pair_label_mask must equal the active pair label mask"
        )
    locked_valid = torch.as_tensor(sample["locked_target_valid"], dtype=torch.bool)
    if locked_valid.shape != (num_robots,):
        raise ValueError(f"Sample {source} locked_target_valid must be [N]")
    semantics = [str(value).upper() for value in sample["private_column_semantic"]]
    if len(semantics) != num_robots:
        raise ValueError(
            f"Sample {source} private_column_semantic must have N entries"
        )
    expected_locked = torch.tensor(
        [value == "KEEP" for value in semantics], dtype=torch.bool
    )
    if not torch.equal(locked_valid, expected_locked):
        raise ValueError(
            f"Sample {source} KEEP/NOOP semantics disagree with locked_target_valid"
        )
    if sample["joint_table_complete"] is not True:
        raise ValueError(f"Sample {source} exact joint table must be complete")
    if sample["joint_allow_noop"] is not True:
        raise ValueError(f"Sample {source} corrected exact table must allow private actions")
    if sample["joint_require_at_least_one_action"] is not False:
        raise ValueError(
            f"Sample {source} corrected exact table must include all-private"
        )

    actions = torch.as_tensor(sample["joint_action_columns"], dtype=torch.long)
    exact_actions = enumerate_exact_joint_actions(
        score_mask,
        active_column_count=active_columns,
        private_column_semantic=semantics,
        physical_target_ids=sample["physical_target_id"],
        allow_noop=True,
        require_at_least_one_action=False,
    )
    if not torch.equal(actions, exact_actions):
        raise ValueError(
            f"Sample {source} joint_action_columns is not the deterministic complete table"
        )
    action_count = int(actions.shape[0])
    if int(sample["joint_action_count_total"]) != action_count or int(
        sample["joint_action_count_evaluated"]
    ) != action_count:
        raise ValueError(f"Sample {source} exact action counts disagree with the table")

    recomputed = project_joint_table(
        actions,
        sample["joint_returns"],
        score_valid_mask=score_mask,
        active_column_count=active_columns,
        private_column_semantic=semantics,
        physical_target_ids=sample["physical_target_id"],
        return_tie_tolerance=float(sample["return_tie_tolerance"]),
        evaluation_returns=sample.get("joint_evaluation_returns"),
        joint_return_components=sample.get("joint_return_components"),
        allow_noop=True,
        require_at_least_one_action=False,
    ).as_dict()
    tensor_keys = (
        "teacher_matrix_mplus",
        "teacher_matrix_mminus",
        "teacher_matrix_advantage",
        "teacher_matrix_single_pair_o1",
        "mplus_feasible_mask",
        "mminus_feasible_mask",
        "mplus_support_ok_mask",
        "mminus_support_ok_mask",
        "mplus_measured_mask",
        "mminus_measured_mask",
        "advantage_measured_mask",
        "mplus_mask",
        "mminus_mask",
        "advantage_mask",
        "single_pair_o1_mask",
        "edge_positive_action_count_total",
        "edge_negative_action_count_total",
        "edge_positive_sample_count",
        "edge_negative_sample_count",
        "required_positive_support",
        "required_negative_support",
        "canonical_best_assignment",
    )
    for key in tensor_keys:
        _assert_tensor_equal(sample[key], recomputed[key], key=key, source=source)
    scalar_keys = (
        "joint_action_count_total",
        "joint_action_count_evaluated",
        "all_private_action_present",
        "all_private_action_hash",
        "joint_action_hash",
        "snapshot_support_complete",
        "direct_best_return",
        "teacher_best_kind",
    )
    for key in scalar_keys:
        if sample[key] != recomputed[key]:
            raise ValueError(
                f"Sample {source} {key}={sample[key]!r} != recomputed "
                f"{recomputed[key]!r}"
            )
    if list(sample["return_optimal_action_set"]) != list(
        recomputed["return_optimal_action_set"]
    ):
        raise ValueError(
            f"Sample {source} return_optimal_action_set does not match the table"
        )
    if str(sample["joint_protocol_hash"]) != str(recomputed["joint_action_hash"]):
        raise ValueError(
            f"Sample {source} joint_protocol_hash must equal the frozen action hash"
        )

    component_names = [str(value) for value in sample["joint_return_component_names"]]
    formula_id = str(sample["joint_return_formula_id"])
    if formula_id == "o1_matched_one_step_v1":
        expected_component_names = [
            "coverage_gain",
            "cleared_count",
            "remaining_distance_sum",
            "active_count",
        ]
        expected_weight_keys = {
            "coverage_gain",
            "cleared_count",
            "remaining_distance_sum",
            "all_private_idle_indicator",
        }
    elif formula_id == "deadline_team_union_coverage_auc_path_v1":
        expected_component_names = [
            "coverage_auc_path_pp",
            "final_union_coverage",
            "team_path_m",
            "active_count",
        ]
        expected_weight_keys = {"coverage_auc_path_pp"}

        meta = sample.get("meta")
        team_debug = (
            meta.get("team_choice_debug") if isinstance(meta, Mapping) else None
        )
        if not isinstance(team_debug, Mapping):
            raise ValueError(
                f"Sample {source} exact path-AUC team_choice_debug is missing"
            )
        if team_debug.get("private_keep_handoff_protocol") != (
            PRIVATE_KEEP_HANDOFF_PROTOCOL
        ):
            raise ValueError(
                f"Sample {source} exact path-AUC KEEP handoff protocol is missing "
                "or stale"
            )
        suppressed_cells = team_debug.get(
            "private_keep_suppressed_active_cells"
        )
        suppressed_columns = team_debug.get(
            "private_keep_suppressed_active_columns"
        )
        if not isinstance(suppressed_cells, list) or not isinstance(
            suppressed_columns, list
        ):
            raise ValueError(
                f"Sample {source} exact path-AUC KEEP handoff evidence is missing"
            )
        normalized_cells: list[tuple[int, int]] = []
        for value in suppressed_cells:
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(
                    f"Sample {source} KEEP handoff cells must be [robot,column]"
                )
            robot_idx, column = map(int, value)
            if not (0 <= robot_idx < num_robots) or not (
                0 <= column < active_columns
            ):
                raise ValueError(
                    f"Sample {source} KEEP handoff cell is outside [N,M]"
                )
            if semantics[robot_idx] != "KEEP":
                raise ValueError(
                    f"Sample {source} suppressed public cell has no KEEP owner"
                )
            private_target = sample["physical_target_id"][
                active_columns + robot_idx
            ]
            active_target = sample["physical_target_id"][column]
            if private_target is None or str(private_target) != str(active_target):
                raise ValueError(
                    f"Sample {source} KEEP handoff physical targets disagree"
                )
            if bool(score_mask[robot_idx, column]):
                raise ValueError(
                    f"Sample {source} KEEP owner public duplicate remains valid"
                )
            normalized_cells.append((robot_idx, column))
        if normalized_cells != sorted(set(normalized_cells)):
            raise ValueError(
                f"Sample {source} KEEP handoff cells must be unique and sorted"
            )
        expected_columns = sorted({column for _, column in normalized_cells})
        if [int(value) for value in suppressed_columns] != expected_columns:
            raise ValueError(
                f"Sample {source} KEEP handoff column summary disagrees with cells"
            )
    else:
        raise ValueError(f"Sample {source} has an unsupported joint return formula")
    if component_names != expected_component_names:
        raise ValueError(
            f"Sample {source} joint return component order must be "
            f"{expected_component_names}"
        )
    components = torch.as_tensor(
        sample["joint_return_components"], dtype=torch.float64
    )
    if tuple(components.shape) != (action_count, 4):
        raise ValueError(
            f"Sample {source} joint_return_components must have shape [A,4]"
        )
    weights = sample["joint_return_formula_weights"]
    if not isinstance(weights, dict):
        raise ValueError(f"Sample {source} joint_return_formula_weights must be a dict")
    if set(weights) != expected_weight_keys:
        raise ValueError(
            f"Sample {source} joint return weights must contain "
            f"{sorted(expected_weight_keys)}"
        )
    numeric_weights = {
        key: float(value) for key, value in weights.items()
    }
    if not all(math.isfinite(value) for value in numeric_weights.values()):
        raise ValueError(f"Sample {source} joint return weights must be finite")
    if formula_id == "o1_matched_one_step_v1":
        reconstructed_returns = (
            components[:, 0] * numeric_weights["coverage_gain"]
            + components[:, 1] * numeric_weights["cleared_count"]
            + components[:, 2] * numeric_weights["remaining_distance_sum"]
            + (components[:, 3] == 0).to(torch.float64)
            * numeric_weights["all_private_idle_indicator"]
        )
    else:
        if not bool(torch.isfinite(components).all()):
            raise ValueError(
                f"Sample {source} path-AUC return components must be finite"
            )
        if bool(((components[:, 0] < 0.0) | (components[:, 0] > 100.0 + 1e-6)).any()):
            raise ValueError(
                f"Sample {source} coverage_auc_path_pp must be within [0,100]"
            )
        if bool(((components[:, 1] < 0.0) | (components[:, 1] > 1.0 + 1e-6)).any()):
            raise ValueError(
                f"Sample {source} final union coverage must be within [0,1]"
            )
        if bool((components[:, 2] < 0.0).any()):
            raise ValueError(
                f"Sample {source} team path must be nonnegative"
            )
        active_joint_actions = components[:, 3] > 0.0
        if bool(active_joint_actions.any()) and not bool(
            (components[active_joint_actions, 2] > 1.0e-6).any()
        ):
            raise ValueError(
                f"Sample {source} path-AUC contract is invalid: all active "
                "joint paths are zero"
            )
        if bool(
            (
                (components[:, 3] < 0.0)
                | (components[:, 3] > float(num_robots))
            ).any()
        ):
            raise ValueError(
                f"Sample {source} active_count is outside the team size"
            )
        reconstructed_returns = (
            components[:, 0] * numeric_weights["coverage_auc_path_pp"]
        )
    _assert_tensor_equal(
        sample["joint_returns"],
        reconstructed_returns,
        key="joint_returns_from_components",
        source=source,
    )
    declared = torch.as_tensor(sample["declared_action_columns"], dtype=torch.long)
    executed = torch.as_tensor(sample["executed_action_columns"], dtype=torch.long)
    canonical = torch.as_tensor(sample["canonical_best_assignment"], dtype=torch.long)
    if not torch.equal(declared, canonical) or not torch.equal(executed, canonical):
        raise ValueError(
            f"Sample {source} declared/executed action must equal canonical direct-best"
        )
    if formula_id == "deadline_team_union_coverage_auc_path_v1":
        anchor = sample.get("rollout_path_auc_base_anchor")
        if not isinstance(anchor, Mapping):
            raise ValueError(
                f"Sample {source} exact path-AUC base anchor is missing"
            )
        base_index = int(anchor.get("base_action_index", -1))
        best_index = int(anchor.get("best_action_index", -1))
        if not (0 <= base_index < action_count) or best_index != int(
            sample["canonical_best_action_index"]
        ):
            raise ValueError(
                f"Sample {source} exact path-AUC anchor indices disagree"
            )
        base_columns = torch.as_tensor(
            anchor.get("base_action_columns"), dtype=torch.long
        )
        if not torch.equal(base_columns, actions[base_index]):
            raise ValueError(
                f"Sample {source} exact path-AUC base columns disagree"
            )
        joint_returns_tensor = torch.as_tensor(
            sample["joint_returns"], dtype=torch.float64
        )
        if not math.isclose(
            float(anchor.get("base_score")),
            float(joint_returns_tensor[base_index]),
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        ) or not math.isclose(
            float(anchor.get("best_score")),
            float(joint_returns_tensor[best_index]),
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                f"Sample {source} exact path-AUC anchor scores disagree"
            )
        if float(anchor["best_score"]) + 1.0e-9 < float(
            anchor["base_score"]
        ):
            raise ValueError(
                f"Sample {source} exact path-AUC base guarantee is invalid"
            )
        base_resolution = str(
            anchor.get("base_action_resolution", "EXACT_COSTUTIL_B2_ACTION")
        )
        projection_applied = bool(
            anchor.get("base_action_projection_applied", False)
        )
        projection = anchor.get("base_action_projection_provenance")
        if base_resolution == "EXACT_COSTUTIL_B2_ACTION":
            if (
                projection_applied
                or projection is not None
                or anchor.get("guarantee")
                != "exact_best_score_greater_equal_costutil_b2_base"
            ):
                raise ValueError(
                    f"Sample {source} exact costutil anchor provenance is invalid"
                )
        elif base_resolution == "FEASIBLE_UNIQUE_TARGET_PROJECTION":
            if (
                not projection_applied
                or not isinstance(projection, Mapping)
                or anchor.get("guarantee")
                != (
                    "exact_best_score_greater_equal_projected_feasible_"
                    "costutil_b2_base"
                )
            ):
                raise ValueError(
                    f"Sample {source} projected costutil anchor provenance is invalid"
                )
            if (
                projection.get("schema")
                != "feasible_unique_target_projection.v1"
                or projection.get("candidate_scope")
                != "complete_legal_exact_joint_action_table"
                or projection.get("rollout_return_used") is not False
                or projection.get("semantic_outcome_used") is not False
                or projection.get("deterministic_tie_break")
                != "lexicographic_action_columns"
            ):
                raise ValueError(
                    f"Sample {source} projected anchor selection contract is invalid"
                )
            projected_columns = torch.as_tensor(
                projection.get("projected_action_columns"), dtype=torch.long
            )
            if not torch.equal(projected_columns, base_columns):
                raise ValueError(
                    f"Sample {source} projected anchor columns disagree"
                )
            projected_ids = projection.get("projected_physical_target_ids")
            if not isinstance(projected_ids, list) or len(projected_ids) != num_robots:
                raise ValueError(
                    f"Sample {source} projected anchor target IDs are invalid"
                )
            expected_ids = [
                sample["physical_target_id"][int(column)]
                for column in base_columns.tolist()
            ]
            if projected_ids != expected_ids:
                raise ValueError(
                    f"Sample {source} projected anchor target IDs disagree"
                )
            nonnull_projected_ids = [
                str(value) for value in projected_ids if value is not None
            ]
            if len(nonnull_projected_ids) != len(set(nonnull_projected_ids)):
                raise ValueError(
                    f"Sample {source} projected anchor repeats a physical target"
                )
            reasons = projection.get("trigger_reasons")
            allowed_reasons = {
                "COSTUTIL_UNASSIGNED_ROW_HAS_KEEP_ONLY",
                "REFERENCE_PHYSICAL_TARGET_CONFLICT",
            }
            if (
                not isinstance(reasons, list)
                or not reasons
                or reasons != sorted(set(reasons))
                or any(str(reason) not in allowed_reasons for reason in reasons)
            ):
                raise ValueError(
                    f"Sample {source} projected anchor trigger is invalid"
                )
            objective_order = projection.get("objective_order")
            if objective_order != [
                "physical_target_identity_mismatch_count",
                "missing_target_coordinate_count",
                "summed_target_coordinate_distance_m",
                "lexicographic_action_columns",
            ]:
                raise ValueError(
                    f"Sample {source} projected anchor objective is invalid"
                )
            rows = projection.get("rows")
            if not isinstance(rows, list) or len(rows) != num_robots:
                raise ValueError(
                    f"Sample {source} projected anchor row trace is invalid"
                )
            for robot_idx, row in enumerate(rows):
                if (
                    not isinstance(row, Mapping)
                    or int(row.get("projected_column", -1))
                    != int(base_columns[robot_idx].item())
                    or row.get("projected_physical_target_id")
                    != projected_ids[robot_idx]
                ):
                    raise ValueError(
                        f"Sample {source} projected anchor row trace disagrees"
                    )
        else:
            raise ValueError(
                f"Sample {source} exact path-AUC base resolution is unknown"
            )

    if num_robots == 2:
        _validate_exact_2r_provenance_and_outcomes(
            sample,
            actions=actions,
            joint_returns=torch.as_tensor(
                sample["joint_returns"], dtype=torch.float64
            ),
            joint_components=components,
            pair_mask=pair_mask,
            score_mask=score_mask,
            semantics=semantics,
            return_formula_weights=numeric_weights,
            source=source,
        )

    rank_indices = torch.as_tensor(sample["rank_pair_indices"], dtype=torch.long)
    rank_halfwidth = torch.as_tensor(
        sample["rank_noise_halfwidth"], dtype=torch.float64
    )
    rank_mask = torch.as_tensor(sample["rank_pair_mask"], dtype=torch.bool)
    if rank_indices.dim() != 2 or rank_indices.shape[1:] != (3,):
        raise ValueError(f"Sample {source} rank_pair_indices must be [P,3]")
    if rank_halfwidth.shape != (rank_indices.shape[0],) or rank_mask.shape != (
        rank_indices.shape[0],
    ):
        raise ValueError(
            f"Sample {source} rank noise/mask must have one value per rank pair"
        )
    if num_robots != 2 and (
        bool((rank_halfwidth < 0).any())
        or not bool(torch.isfinite(rank_halfwidth).all())
    ):
        raise ValueError(
            f"Sample {source} rank_noise_halfwidth must be finite and non-negative"
        )
    return tuple(score_mask.shape)


def _camera_lidar_expected_environment_step(
    sample: Mapping[str, Any], *, source: str
) -> Optional[int]:
    """Map a saved decision index to the G0 environment-step timestamp."""

    if "step" not in sample:
        return None
    expected = int(sample["step"])
    horizon = sample.get("execution_horizon_provenance")
    if isinstance(horizon, Mapping):
        _validate_execution_horizon_provenance(horizon, source=source)
        expected *= int(horizon["repeat_count"])
    return expected


def _validate_causal_marginal_coverage_label(
    sample: Mapping[str, Any],
    *,
    label_mask: torch.Tensor,
    action_mask: Optional[torch.Tensor],
    source: str,
) -> None:
    """Validate the paired same-snapshot Coverage intervention contract."""

    meta = sample.get("meta") or {}
    enabled = bool(
        sample.get(
            "causal_marginal_coverage_label_enabled",
            meta.get("causal_marginal_coverage_label_enabled", False),
        )
    )
    target_present = CAUSAL_MARGINAL_COVERAGE_GAIN_TARGET in sample
    mask_present = CAUSAL_MARGINAL_COVERAGE_GAIN_MASK in sample
    if not enabled and not target_present and not mask_present:
        return
    if not enabled:
        raise ValueError(
            f"Sample {source} has causal marginal Coverage tensors without "
            "an enabled provenance contract"
        )
    if not target_present or not mask_present:
        raise KeyError(
            f"Sample {source} causal marginal Coverage contract is incomplete"
        )

    shape = tuple(label_mask.shape)
    target = torch.as_tensor(
        sample[CAUSAL_MARGINAL_COVERAGE_GAIN_TARGET], dtype=torch.float64
    )
    measured = torch.as_tensor(
        sample[CAUSAL_MARGINAL_COVERAGE_GAIN_MASK], dtype=torch.bool
    )
    if tuple(target.shape) != shape or tuple(measured.shape) != shape:
        raise ValueError(
            f"Sample {source} causal marginal Coverage target/mask must "
            f"match {shape}"
        )
    if not bool(torch.isfinite(target).all()) or bool((target < 0.0).any()):
        raise ValueError(
            f"Sample {source} causal marginal Coverage values must be finite "
            "and non-negative"
        )
    if bool((target[~measured] != 0.0).any()):
        raise ValueError(
            f"Sample {source} unmeasured causal marginal Coverage cells must "
            "remain exact zero"
        )
    pair_mask = torch.as_tensor(
        sample.get("pair_label_mask", label_mask), dtype=torch.bool
    )
    if tuple(pair_mask.shape) != shape or bool((measured & ~pair_mask).any()):
        raise ValueError(
            f"Sample {source} causal marginal Coverage mask must be a subset "
            "of pair_label_mask"
        )
    if action_mask is not None and bool((measured & ~action_mask).any()):
        raise ValueError(
            f"Sample {source} causal marginal Coverage mask must be a subset "
            "of action_mask"
        )

    pocket_area_value = sample.get("target_local_pocket_area_m2")
    if pocket_area_value is not None:
        pocket_area = torch.as_tensor(pocket_area_value, dtype=torch.float64)
        if tuple(pocket_area.shape) != shape:
            raise ValueError(
                f"Sample {source} causal marginal Coverage pocket area must "
                "match the target"
            )
        if bool((target[measured] > pocket_area[measured] + 1.0e-6).any()):
            raise ValueError(
                f"Sample {source} causal marginal Coverage exceeds its frozen "
                "pocket area"
            )
    provenance = sample.get("causal_marginal_coverage_provenance")
    if provenance is None:
        provenance = meta.get("causal_marginal_coverage_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError(
            f"Sample {source} causal marginal Coverage provenance must be a mapping"
        )
    for key, value in CAUSAL_MARGINAL_COVERAGE_REQUIRED_PROVENANCE.items():
        if provenance.get(key) != value:
            raise ValueError(
                f"Sample {source} causal marginal Coverage provenance "
                f"{key}={provenance.get(key)!r}; expected {value!r}"
            )


def _validate_transition_pocket_sidecar(
    sample: Mapping[str, Any],
    *,
    label_mask: torch.Tensor,
    action_mask: Optional[torch.Tensor],
    source: str,
) -> None:
    """Validate the label-only exact-rollout pocket consequence contract."""

    value_keys = (
        "target_local_unknown_to_known_gain",
        "target_local_pocket_area_m2",
        "target_local_unknown_to_known_gain_mask",
        TRANSITION_POCKET_OPEN_FRACTION_TARGET,
        TRANSITION_POCKET_OPEN_FRACTION_MASK,
    )
    enabled = bool(
        sample.get(
            "transition_pocket_sidecar_enabled",
            (sample.get("meta") or {}).get(
                "transition_pocket_sidecar_enabled", False
            ),
        )
    )
    present = {key for key in value_keys if key in sample}
    if not enabled and not present.intersection(
        {TRANSITION_POCKET_OPEN_FRACTION_TARGET, TRANSITION_POCKET_OPEN_FRACTION_MASK}
    ):
        return
    missing = sorted(set(value_keys) - set(sample))
    if missing:
        raise KeyError(
            f"Sample {source} transition pocket sidecar is incomplete; missing {missing}"
        )

    shape = tuple(label_mask.shape)
    gain = torch.as_tensor(
        sample["target_local_unknown_to_known_gain"], dtype=torch.float64
    )
    area = torch.as_tensor(
        sample["target_local_pocket_area_m2"], dtype=torch.float64
    )
    gain_mask = torch.as_tensor(
        sample["target_local_unknown_to_known_gain_mask"], dtype=torch.bool
    )
    fraction = torch.as_tensor(
        sample[TRANSITION_POCKET_OPEN_FRACTION_TARGET], dtype=torch.float64
    )
    fraction_mask = torch.as_tensor(
        sample[TRANSITION_POCKET_OPEN_FRACTION_MASK], dtype=torch.bool
    )
    for key, tensor in (
        ("target_local_unknown_to_known_gain", gain),
        ("target_local_pocket_area_m2", area),
        ("target_local_unknown_to_known_gain_mask", gain_mask),
        (TRANSITION_POCKET_OPEN_FRACTION_TARGET, fraction),
        (TRANSITION_POCKET_OPEN_FRACTION_MASK, fraction_mask),
    ):
        if tuple(tensor.shape) != shape:
            raise ValueError(
                f"Sample {source} {key} shape {tuple(tensor.shape)} != {shape}"
            )
    if not torch.equal(gain_mask, fraction_mask):
        raise ValueError(
            f"Sample {source} transition pocket gain/fraction masks must match"
        )
    pair_mask = torch.as_tensor(
        sample.get("pair_label_mask", label_mask), dtype=torch.bool
    )
    if tuple(pair_mask.shape) != shape or bool((fraction_mask & ~pair_mask).any()):
        raise ValueError(
            f"Sample {source} transition pocket mask must be a subset of pair_label_mask"
        )
    if action_mask is not None and bool((fraction_mask & ~action_mask).any()):
        raise ValueError(
            f"Sample {source} transition pocket mask must be a subset of action_mask"
        )
    for key, tensor in (
        ("target_local_unknown_to_known_gain", gain),
        ("target_local_pocket_area_m2", area),
        (TRANSITION_POCKET_OPEN_FRACTION_TARGET, fraction),
    ):
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Sample {source} {key} must be finite")
    if bool((gain[fraction_mask] < 0.0).any()):
        raise ValueError(f"Sample {source} measured transition gain must be non-negative")
    if bool((area[fraction_mask] <= 0.0).any()):
        raise ValueError(f"Sample {source} measured transition pocket area must be positive")
    if bool(
        (
            (fraction[fraction_mask] < 0.0)
            | (fraction[fraction_mask] > 1.0)
        ).any()
    ):
        raise ValueError(
            f"Sample {source} measured transition pocket fraction must be in [0,1]"
        )
    if bool(fraction_mask.any()) and not torch.allclose(
        gain[fraction_mask],
        area[fraction_mask] * fraction[fraction_mask],
        atol=1.0e-6,
        rtol=1.0e-6,
    ):
        raise ValueError(
            f"Sample {source} transition pocket gain/area/fraction violates conservation"
        )
    if not enabled:
        if bool(fraction_mask.any()):
            raise ValueError(
                f"Sample {source} disabled transition pocket sidecar has measured labels"
            )
        return

    expected_provenance = {
        "transition_pocket_sidecar_schema": TRANSITION_POCKET_SIDECAR_SCHEMA,
        "transition_pocket_measurement_timing": (
            "branch_deadline_after_full_rollout"
        ),
        "transition_pocket_input_timing": "decision_time_hard_map_frozen",
        "transition_pocket_label_source": "branch_real_merged_map",
        "transition_pocket_semantic_input_used": False,
    }
    for key, expected in expected_provenance.items():
        if sample.get(key) != expected:
            raise ValueError(
                f"Sample {source} {key}={sample.get(key)!r}; expected {expected!r}"
            )
    frozen_count = int(sample.get("transition_pocket_frozen_pair_count", -1))
    nonempty_count = int(sample.get("transition_pocket_nonempty_pair_count", -1))
    if frozen_count < 0 or not 0 <= nonempty_count <= frozen_count:
        raise ValueError(f"Sample {source} transition pocket pair counts are invalid")
    cells_hash = sample.get("transition_pocket_cells_sha256")
    if frozen_count > 0 and not _is_sha256(cells_hash):
        raise ValueError(
            f"Sample {source} transition pocket cell hash must be SHA256"
        )
    if frozen_count == 0 and cells_hash is not None:
        raise ValueError(
            f"Sample {source} empty transition pocket mapping must not have a hash"
        )

    pair_names_value = sample.get("pair_outcome_component_names")
    if pair_names_value is None:
        return
    pair_names = [str(name) for name in pair_names_value]
    required_components = (
        "target_local_unknown_to_known_gain",
        "target_local_pocket_area_m2",
        TRANSITION_POCKET_OPEN_FRACTION_TARGET,
    )
    if any(name not in pair_names for name in required_components):
        raise ValueError(
            f"Sample {source} transition pocket components are missing from exact outcomes"
        )
    by_seed = torch.as_tensor(sample["pair_outcomes_by_seed"], dtype=torch.float64)
    measured_by_seed = torch.as_tensor(
        sample["pair_outcome_measured_by_seed"], dtype=torch.bool
    )
    indices = {name: pair_names.index(name) for name in required_components}
    seed_masks = [measured_by_seed[..., indices[name]] for name in required_components]
    if not all(torch.equal(seed_masks[0], other) for other in seed_masks[1:]):
        raise ValueError(
            f"Sample {source} transition pocket seed component masks must match"
        )
    seed_mask = seed_masks[0]
    seed_gain = by_seed[..., indices[required_components[0]]]
    seed_area = by_seed[..., indices[required_components[1]]]
    seed_fraction = by_seed[..., indices[required_components[2]]]
    if bool(seed_mask.any()):
        if bool((seed_area[seed_mask] <= 0.0).any()) or bool(
            ((seed_fraction[seed_mask] < 0.0) | (seed_fraction[seed_mask] > 1.0)).any()
        ):
            raise ValueError(
                f"Sample {source} transition pocket per-seed values are invalid"
            )
        if not torch.allclose(
            seed_gain[seed_mask],
            seed_area[seed_mask] * seed_fraction[seed_mask],
            atol=1.0e-9,
            rtol=1.0e-9,
        ):
            raise ValueError(
                f"Sample {source} transition pocket per-seed conservation failed"
            )


def _validate_transition_pocket_joint_table(
    sample: Mapping[str, Any],
    *,
    pair_mask: torch.Tensor,
    source: str,
) -> None:
    """Validate raw transition outcomes for every joint action and replay."""

    required = {
        "joint_transition_pocket_table_schema",
        "joint_transition_pocket_component_names",
        "joint_transition_pocket_outcomes_by_seed",
        "joint_transition_pocket_measured_by_seed",
        "joint_transition_pocket_active_pair_mask",
        "joint_transition_pocket_table_provenance",
        "joint_transition_pocket_table_sha256",
    }
    present = required.intersection(sample)
    if not present:
        return
    missing = sorted(required - set(sample))
    if missing:
        raise KeyError(
            f"Sample {source} transition pocket joint table is incomplete; "
            f"missing {missing}"
        )
    if sample["joint_transition_pocket_table_schema"] != (
        TRANSITION_POCKET_JOINT_TABLE_SCHEMA
    ):
        raise ValueError(
            f"Sample {source} transition pocket joint-table schema drifted"
        )
    component_names = [
        str(value)
        for value in sample["joint_transition_pocket_component_names"]
    ]
    if component_names != list(TRANSITION_POCKET_JOINT_COMPONENTS):
        raise ValueError(
            f"Sample {source} transition pocket joint components drifted"
        )

    actions = torch.as_tensor(sample["joint_action_columns"], dtype=torch.long)
    if actions.dim() != 2:
        raise ValueError(f"Sample {source} joint actions must have shape [A,N]")
    action_count, num_robots = map(int, actions.shape)
    if pair_mask.dim() != 2 or int(pair_mask.shape[0]) != num_robots:
        raise ValueError(
            f"Sample {source} joint transition pair mask shape drifted"
        )
    num_frontiers = int(pair_mask.shape[1])
    replay_count = int(sample["rank_replay_repeat_count"])
    component_count = len(component_names)
    outcomes = torch.as_tensor(
        sample["joint_transition_pocket_outcomes_by_seed"],
        dtype=torch.float64,
    )
    measured = torch.as_tensor(
        sample["joint_transition_pocket_measured_by_seed"],
        dtype=torch.bool,
    )
    active = torch.as_tensor(
        sample["joint_transition_pocket_active_pair_mask"],
        dtype=torch.bool,
    )
    expected_outcome_shape = (
        action_count,
        num_robots,
        num_frontiers,
        replay_count,
        component_count,
    )
    if tuple(outcomes.shape) != expected_outcome_shape or tuple(
        measured.shape
    ) != expected_outcome_shape:
        raise ValueError(
            f"Sample {source} joint transition outcomes must have shape "
            f"{expected_outcome_shape}"
        )
    if tuple(active.shape) != (
        action_count,
        num_robots,
        num_frontiers,
    ):
        raise ValueError(
            f"Sample {source} joint transition active mask shape drifted"
        )
    expected_active = torch.zeros_like(active)
    for action_idx in range(action_count):
        for robot_idx in range(num_robots):
            column = int(actions[action_idx, robot_idx].item())
            if column < num_frontiers:
                if not bool(pair_mask[robot_idx, column]):
                    raise ValueError(
                        f"Sample {source} joint action references an unlabeled "
                        "transition pair"
                    )
                expected_active[action_idx, robot_idx, column] = True
    if not torch.equal(active, expected_active):
        raise ValueError(
            f"Sample {source} joint transition active mask is not reproducible"
        )
    if bool(
        (
            measured
            & ~active.unsqueeze(-1).unsqueeze(-1)
        ).any()
    ):
        raise ValueError(
            f"Sample {source} joint transition measurement exceeds active support"
        )
    component_mask = measured[..., 0]
    if any(
        not torch.equal(component_mask, measured[..., index])
        for index in range(1, component_count)
    ):
        raise ValueError(
            f"Sample {source} joint transition component masks must match"
        )
    if not bool(torch.isfinite(outcomes[measured]).all()):
        raise ValueError(
            f"Sample {source} measured joint transition values must be finite"
        )
    if bool((~measured).any()) and not bool(
        torch.isnan(outcomes[~measured]).all()
    ):
        raise ValueError(
            f"Sample {source} unmeasured joint transition values must be NaN"
        )
    gain = outcomes[..., 0]
    area = outcomes[..., 1]
    fraction = outcomes[..., 2]
    if bool(component_mask.any()):
        if bool((gain[component_mask] < 0.0).any()) or bool(
            (area[component_mask] <= 0.0).any()
        ) or bool(
            (
                (fraction[component_mask] < 0.0)
                | (fraction[component_mask] > 1.0)
            ).any()
        ):
            raise ValueError(
                f"Sample {source} measured joint transition values are invalid"
            )
        if not torch.allclose(
            gain[component_mask],
            area[component_mask] * fraction[component_mask],
            atol=1.0e-9,
            rtol=1.0e-9,
        ):
            raise ValueError(
                f"Sample {source} joint transition conservation failed"
            )

    best_action = torch.as_tensor(
        sample["pair_best_joint_action_index"], dtype=torch.long
    )
    if tuple(best_action.shape) != tuple(pair_mask.shape):
        raise ValueError(
            f"Sample {source} pair_best_joint_action_index shape drifted"
        )
    legacy_names = [str(value) for value in sample["pair_outcome_component_names"]]
    legacy_outcomes = torch.as_tensor(
        sample["pair_outcomes_by_seed"], dtype=torch.float64
    )
    legacy_measured = torch.as_tensor(
        sample["pair_outcome_measured_by_seed"], dtype=torch.bool
    )
    for robot_idx, frontier_idx in torch.nonzero(
        best_action >= 0, as_tuple=False
    ).tolist():
        action_idx = int(best_action[robot_idx, frontier_idx].item())
        for component_idx, component_name in enumerate(component_names):
            legacy_idx = legacy_names.index(component_name)
            _assert_tensor_equal(
                outcomes[
                    action_idx,
                    robot_idx,
                    frontier_idx,
                    :,
                    component_idx,
                ],
                legacy_outcomes[robot_idx, frontier_idx, :, legacy_idx],
                key=(
                    "joint_transition_pocket_best_action_"
                    f"{robot_idx}_{frontier_idx}_{component_name}"
                ),
                source=source,
                atol=0.0,
                rtol=0.0,
            )
            if not torch.equal(
                measured[
                    action_idx,
                    robot_idx,
                    frontier_idx,
                    :,
                    component_idx,
                ],
                legacy_measured[
                    robot_idx, frontier_idx, :, legacy_idx
                ],
            ):
                raise ValueError(
                    f"Sample {source} joint transition best-action mask drifted"
                )

    provenance = sample["joint_transition_pocket_table_provenance"]
    if not isinstance(provenance, Mapping):
        raise TypeError(
            f"Sample {source} joint transition provenance must be a mapping"
        )
    expected_provenance = {
        "schema": TRANSITION_POCKET_JOINT_TABLE_SCHEMA,
        "axes": [
            "joint_action",
            "robot",
            "frontier",
            "selection_replay",
            "component",
        ],
        "component_names": list(TRANSITION_POCKET_JOINT_COMPONENTS),
        "joint_action_hash": sample["joint_action_hash"],
        "joint_action_count": action_count,
        "selection_replay_count": replay_count,
        "selection_seed_panel_sha256": sample.get(
            "selection_seed_panel_sha256"
        ),
        "transition_pocket_cells_sha256": sample.get(
            "transition_pocket_cells_sha256"
        ),
        "measurement_timing": "branch_deadline_after_full_rollout",
        "label_source": "branch_real_merged_map",
        "semantic_input_used": False,
        "student_input_allowed": False,
        "raw_per_replay_values": True,
        "joint_action_table_complete": True,
        "canonical_teacher_mutated": False,
    }
    if dict(provenance) != expected_provenance:
        raise ValueError(
            f"Sample {source} joint transition provenance drifted"
        )
    hash_payload = {
        "provenance": expected_provenance,
        "outcomes_shape": list(outcomes.shape),
        "outcomes_nan_filled_zero": torch.nan_to_num(
            outcomes, nan=0.0, posinf=0.0, neginf=0.0
        ).tolist(),
        "measured": measured.tolist(),
        "active_pair_mask": active.tolist(),
    }
    expected_hash = _canonical_sha256(hash_payload)
    if sample["joint_transition_pocket_table_sha256"] != expected_hash:
        raise ValueError(
            f"Sample {source} joint transition table hash is not reproducible"
        )


def _validate_privileged_semantic_joint_outcome(
    sample: Mapping[str, Any], *, source: str
) -> None:
    """Validate label-only semantic outcomes and their isolation contract."""

    required = {
        "privileged_semantic_joint_outcome_schema",
        "privileged_semantic_joint_component_names",
        "privileged_semantic_joint_outcomes_by_seed",
        "privileged_semantic_joint_outcome_provenance",
        "privileged_semantic_joint_outcome_sha256",
        "privileged_semantic_grid_provenance",
        "privileged_semantic_grid_sha256",
        "privileged_semantic_input_used_for_label",
        "privileged_semantic_gt_label",
        "privileged_semantic_student_input_allowed",
        "path_auc_semantic_lexicographic_tiebreak",
    }
    present = required.intersection(sample)
    if not present:
        return
    missing = sorted(required - set(sample))
    if missing:
        raise KeyError(
            f"Sample {source} privileged semantic target is incomplete; "
            f"missing {missing}"
        )
    if sample["privileged_semantic_joint_outcome_schema"] != (
        PRIVILEGED_SEMANTIC_OUTCOME_SCHEMA
    ):
        raise ValueError(
            f"Sample {source} privileged semantic outcome schema drifted"
        )
    component_names = [
        str(value)
        for value in sample["privileged_semantic_joint_component_names"]
    ]
    if component_names != list(PRIVILEGED_SEMANTIC_COMPONENTS):
        raise ValueError(
            f"Sample {source} privileged semantic components drifted"
        )
    actions = torch.as_tensor(sample["joint_action_columns"], dtype=torch.long)
    replay_count = int(sample["rank_replay_repeat_count"])
    outcomes = torch.as_tensor(
        sample["privileged_semantic_joint_outcomes_by_seed"],
        dtype=torch.float64,
    )
    expected_shape = (
        int(actions.shape[0]),
        replay_count,
        len(PRIVILEGED_SEMANTIC_COMPONENTS),
    )
    if tuple(outcomes.shape) != expected_shape:
        raise ValueError(
            f"Sample {source} privileged semantic outcome shape "
            f"{tuple(outcomes.shape)} != {expected_shape}"
        )
    if not bool(torch.isfinite(outcomes).all()) or bool(
        (outcomes < 0.0).any()
    ):
        raise ValueError(
            f"Sample {source} privileged semantic outcomes must be finite/non-negative"
        )
    if not torch.equal(outcomes, outcomes.round()):
        raise ValueError(
            f"Sample {source} privileged semantic cell counts must be integers"
        )
    if (
        sample["privileged_semantic_input_used_for_label"] is not False
        or sample["privileged_semantic_gt_label"] is not True
        or sample["privileged_semantic_student_input_allowed"] is not False
    ):
        raise ValueError(
            f"Sample {source} privileged semantic isolation markers drifted"
        )
    grid_provenance = sample["privileged_semantic_grid_provenance"]
    if not isinstance(grid_provenance, Mapping):
        raise ValueError(
            f"Sample {source} privileged semantic grid provenance must be a mapping"
        )
    for key, expected in (
        ("schema", "privileged_semantic_grid.v1"),
        ("semantic_input_used_for_label", False),
        ("privileged_gt_label", True),
        ("student_input_allowed", False),
    ):
        if grid_provenance.get(key) != expected:
            raise ValueError(
                f"Sample {source} privileged semantic grid {key} drifted"
            )
    expected_grid_hash = _canonical_sha256(dict(grid_provenance))
    if sample["privileged_semantic_grid_sha256"] != expected_grid_hash:
        raise ValueError(
            f"Sample {source} privileged semantic grid hash is not reproducible"
        )
    provenance = sample["privileged_semantic_joint_outcome_provenance"]
    if not isinstance(provenance, Mapping):
        raise ValueError(
            f"Sample {source} privileged semantic outcome provenance must be a mapping"
        )
    expected_provenance = {
        "schema": PRIVILEGED_SEMANTIC_OUTCOME_SCHEMA,
        "axes": ["joint_action", "selection_replay", "component"],
        "component_names": list(PRIVILEGED_SEMANTIC_COMPONENTS),
        "joint_action_hash": sample["joint_action_hash"],
        "selection_seed_panel_sha256": sample.get(
            "selection_seed_panel_sha256"
        ),
        "privileged_semantic_grid_sha256": expected_grid_hash,
        "opened_cell_support": (
            "unique_union_of_active_decision_pockets_unknown_before_"
            "and_known_at_branch_deadline"
        ),
        "overlapping_pockets_count_once_per_joint_action_replay": True,
        "semantic_input_used_for_label": False,
        "privileged_gt_label": True,
        "student_input_allowed": False,
        "derived_from_existing_selection_rollouts": True,
        "additional_rollout_count": 0,
        "canonical_teacher_mutated": False,
    }
    if dict(provenance) != expected_provenance:
        raise ValueError(
            f"Sample {source} privileged semantic outcome provenance drifted"
        )
    expected_table_hash = _canonical_sha256(
        {
            "provenance": expected_provenance,
            "outcomes": outcomes.tolist(),
        }
    )
    if sample["privileged_semantic_joint_outcome_sha256"] != expected_table_hash:
        raise ValueError(
            f"Sample {source} privileged semantic outcome hash is not reproducible"
        )
    from graph_scorer.teacher.path_auc_semantic_lexicographic import (
        validate_materialized_path_auc_semantic_lexicographic_tiebreak,
    )

    validate_materialized_path_auc_semantic_lexicographic_tiebreak(
        sample, source=source
    )


def _positive_physical_float(
    provenance: Mapping[str, Any], *, key: str, schema: str, source: str
) -> float:
    """Read one positive finite physical quantity without a silent default."""

    raw = provenance.get(key)
    if isinstance(raw, bool):
        raise ValueError(
            f"Sample {source} {schema} {key} must be a positive finite number"
        )
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Sample {source} {schema} {key} must be a positive finite number"
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"Sample {source} {schema} {key} must be a positive finite number"
        )
    return value


def _positive_physical_int(
    provenance: Mapping[str, Any], *, key: str, schema: str, source: str
) -> int:
    """Read one strictly integral positive physical-grid quantity."""

    raw = provenance.get(key)
    if isinstance(raw, bool):
        raise ValueError(
            f"Sample {source} {schema} {key} must be a positive integer"
        )
    try:
        numeric = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Sample {source} {schema} {key} must be a positive integer"
        ) from exc
    if (
        not math.isfinite(numeric)
        or numeric <= 0.0
        or not numeric.is_integer()
    ):
        raise ValueError(
            f"Sample {source} {schema} {key} must be a positive integer"
        )
    return int(numeric)


def _same_physical_resolution(left: float, right: float) -> bool:
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1.0e-12)


def _validate_gain_spatial_alignment(
    sample: Mapping[str, Any], *, source: str
) -> None:
    """Bind Gain and spatial-completion rasters to one physical grid.

    The two optional schemas are useful independently.  Once both appear in
    one sample, however, downstream code fuses their candidate-local cells as
    if they share an anchor and bin geometry.  Reject every partial or
    inconsistent combined payload instead of allowing a spatially shifted or
    rescaled target to train the Gain readout.
    """

    meta = sample.get("meta")
    gain_markers = {
        "gain_path_patch",
        "gain_path_patch_anchor_grid",
    }.intersection(sample)
    if isinstance(meta, Mapping) and "gain_path_patch_provenance" in meta:
        gain_markers.add("meta.gain_path_patch_provenance")
    spatial_markers = {
        "spatial_patch_anchor_grid",
        "spatial_completion_targets",
    }.intersection(sample)
    if not gain_markers or not spatial_markers:
        return

    required_gain = {
        "gain_path_patch",
        "gain_path_patch_anchor_grid",
    }
    required_spatial = {
        "spatial_patch_anchor_grid",
        "spatial_completion_targets",
    }
    missing = sorted(
        (required_gain | required_spatial) - set(sample)
    )
    if not isinstance(meta, Mapping) or not isinstance(
        meta.get("gain_path_patch_provenance"), Mapping
    ):
        missing.append("meta.gain_path_patch_provenance")
    if missing:
        raise KeyError(
            f"Sample {source} combined Gain/spatial schema is incomplete; "
            f"missing {missing}"
        )

    gain_patch = torch.as_tensor(sample["gain_path_patch"])
    gain_anchor = torch.as_tensor(sample["gain_path_patch_anchor_grid"])
    spatial_anchor = torch.as_tensor(sample["spatial_patch_anchor_grid"])
    spatial_targets = sample["spatial_completion_targets"]
    if not isinstance(spatial_targets, Mapping):
        raise ValueError(
            f"Sample {source} spatial_completion_targets must be a mapping"
        )
    hidden_count_value = spatial_targets.get("hidden_cell_count")
    if hidden_count_value is None:
        raise KeyError(
            f"Sample {source} combined Gain/spatial schema requires "
            "spatial hidden_cell_count"
        )
    hidden_count = torch.as_tensor(hidden_count_value)
    if gain_patch.dim() != 5 or hidden_count.dim() != 4:
        raise ValueError(
            f"Sample {source} combined Gain/spatial patches must be "
            "[N,M,C,H,W] and [N,M,H,W]"
        )
    if (
        int(gain_patch.shape[-2]) != int(gain_patch.shape[-1])
        or int(hidden_count.shape[-2]) != int(hidden_count.shape[-1])
    ):
        raise ValueError(
            f"Sample {source} combined Gain/spatial patches must be square"
        )

    gain_patch_size = int(gain_patch.shape[-1])
    spatial_patch_size = int(hidden_count.shape[-1])
    if gain_patch_size != spatial_patch_size:
        raise ValueError(
            f"Sample {source} Gain/spatial patch size mismatch: "
            f"{gain_patch_size} != {spatial_patch_size}"
        )
    pair_shape = tuple(int(value) for value in gain_patch.shape[:2])
    expected_anchor_shape = (*pair_shape, 2)
    if (
        tuple(gain_anchor.shape) != expected_anchor_shape
        or tuple(spatial_anchor.shape) != expected_anchor_shape
        or tuple(hidden_count.shape[:2]) != pair_shape
    ):
        raise ValueError(
            f"Sample {source} Gain/spatial panel or anchor shape mismatch"
        )
    for name, anchor in (
        ("gain_path_patch_anchor_grid", gain_anchor),
        ("spatial_patch_anchor_grid", spatial_anchor),
    ):
        if (
            anchor.dtype == torch.bool
            or anchor.dtype.is_floating_point
            or anchor.dtype.is_complex
        ):
            raise ValueError(
                f"Sample {source} {name} must use integer grid cells"
            )
    if not torch.equal(
        gain_anchor.to(dtype=torch.int64),
        spatial_anchor.to(dtype=torch.int64),
    ):
        raise ValueError(
            f"Sample {source} Gain/spatial anchor mismatch"
        )

    gain_provenance = meta["gain_path_patch_provenance"]
    spatial_provenance = spatial_targets.get("label_provenance")
    if not isinstance(spatial_provenance, Mapping):
        raise ValueError(
            f"Sample {source} combined Gain/spatial schema requires spatial "
            "label_provenance"
        )
    gain_declared_size = _positive_physical_int(
        gain_provenance,
        key="patch_size",
        schema="Gain provenance",
        source=source,
    )
    if gain_declared_size != gain_patch_size:
        raise ValueError(
            f"Sample {source} Gain provenance patch_size does not match its tensor"
        )
    if "patch_size" in spatial_provenance:
        spatial_declared_size = _positive_physical_int(
            spatial_provenance,
            key="patch_size",
            schema="spatial provenance",
            source=source,
        )
        if spatial_declared_size != spatial_patch_size:
            raise ValueError(
                f"Sample {source} spatial provenance patch_size does not match "
                "its target tensor"
            )

    gain_native = _positive_physical_float(
        gain_provenance,
        key="native_resolution_m",
        schema="Gain provenance",
        source=source,
    )
    spatial_native = _positive_physical_float(
        spatial_provenance,
        key="native_resolution_m",
        schema="spatial provenance",
        source=source,
    )
    gain_pooling = _positive_physical_int(
        gain_provenance,
        key="pooling_scale",
        schema="Gain provenance",
        source=source,
    )
    spatial_pooling = _positive_physical_int(
        spatial_provenance,
        key="pooling_scale",
        schema="spatial provenance",
        source=source,
    )
    gain_resolution = _positive_physical_float(
        gain_provenance,
        key="patch_resolution_m",
        schema="Gain provenance",
        source=source,
    )
    spatial_resolution = _positive_physical_float(
        spatial_provenance,
        key="patch_resolution_m",
        schema="spatial provenance",
        source=source,
    )
    if not _same_physical_resolution(gain_native, spatial_native):
        raise ValueError(
            f"Sample {source} Gain/spatial native_resolution_m mismatch"
        )
    if gain_pooling != spatial_pooling:
        raise ValueError(
            f"Sample {source} Gain/spatial pooling_scale mismatch"
        )
    if not _same_physical_resolution(gain_resolution, spatial_resolution):
        raise ValueError(
            f"Sample {source} Gain/spatial patch_resolution_m mismatch"
        )
    for schema, native, pooling, resolution in (
        ("Gain", gain_native, gain_pooling, gain_resolution),
        ("spatial", spatial_native, spatial_pooling, spatial_resolution),
    ):
        if not _same_physical_resolution(
            resolution, native * float(pooling)
        ):
            raise ValueError(
                f"Sample {source} {schema} patch_resolution_m must equal "
                "native_resolution_m * pooling_scale"
            )


def validate_teacher_sample(
    sample: Dict[str, Any],
    source: str = "<sample>",
    active_aux_heads: Optional[Sequence[str]] = None,
) -> None:
    """Validate the offline teacher sample schema before training."""
    # Marker-driven validation keeps legacy samples unchanged while ensuring a
    # newly collected four-head repair sample cannot bypass its estimand and
    # measured-label contract through a direct validator call.
    validate_four_head_repair_contract(sample, source=source)
    joint_score_shape = _validate_joint_teacher_contract(sample, source=source)
    if "camera_lidar_gap" in sample:
        try:
            from simulation_habitat.g0_protocol import (
                validate_camera_lidar_gap_record,
            )
        except ImportError as exc:
            raise RuntimeError(
                f"Sample {source} contains camera_lidar_gap but its validator "
                "is unavailable"
            ) from exc
        gap_record = sample["camera_lidar_gap"]
        if not isinstance(gap_record, Mapping):
            raise ValueError(
                f"Sample {source} camera_lidar_gap must be a mapping"
            )
        validated_gap = validate_camera_lidar_gap_record(gap_record)
        if "scene" in sample and str(validated_gap["scene"]) != str(
            sample["scene"]
        ):
            raise ValueError(
                f"Sample {source} camera_lidar_gap scene disagrees with sample provenance"
            )
        # ``sample.step`` is the high-level decision index, whereas the G0
        # record is stamped with the underlying environment step.  One
        # decision executes ``repeat_count`` environment steps before the next
        # frozen snapshot.
        expected_gap_step = _camera_lidar_expected_environment_step(
            sample, source=source
        )
        if (
            expected_gap_step is not None
            and int(validated_gap["decision_step"]) != expected_gap_step
        ):
            raise ValueError(
                f"Sample {source} camera_lidar_gap decision_step disagrees with "
                "sample provenance"
            )
    if active_aux_heads is None:
        required_matrix_keys = [
            "valid_mask",
            "teacher_scores",
            "future_coverage_gain",
            "future_executed_path_length",
            "future_progress_rate",
            "remaining_distance",
            "target_region_outcome",
        ]
    else:
        # Explicit active-head configs validate only the common decision
        # schema here. Head-specific requirements are resolved by the trainer,
        # allowing score-only datasets to omit every auxiliary tensor.
        required_matrix_keys = ["valid_mask"]
    optional_matrix_keys = [
        "arrived_within_k",
        "better_frontier_before_arrival_margin_k",
        "better_frontier_after_arrival_margin_k",
        "target_local_unknown_to_known_gain",
        "target_local_pocket_area_m2",
        "target_local_unknown_to_known_gain_mask",
        CAUSAL_MARGINAL_COVERAGE_GAIN_TARGET,
        CAUSAL_MARGINAL_COVERAGE_GAIN_MASK,
        TRANSITION_POCKET_OPEN_FRACTION_TARGET,
        TRANSITION_POCKET_OPEN_FRACTION_MASK,
        "belief_astar_distance_m",
        "belief_astar_distance_mask",
        "frontier_distance_to_base_norm",
    ]
    if active_aux_heads is not None:
        optional_matrix_keys.extend(
            [
                "teacher_scores",
                "future_coverage_gain",
                "future_executed_path_length",
                "future_progress_rate",
                "remaining_distance",
                "target_region_outcome",
            ]
        )
    if "graph_data" not in sample:
        raise KeyError(f"Sample {source} missing required key: graph_data")
    if "history_states" not in sample or "history_mask" not in sample:
        raise KeyError(f"Sample {source} must contain history_states and history_mask")

    label_mask = sample.get("label_mask", sample.get("valid_mask"))
    if label_mask is None:
        raise KeyError(f"Sample {source} missing valid_mask/label_mask")
    if not isinstance(label_mask, torch.Tensor):
        label_mask = torch.as_tensor(label_mask)
    label_mask = label_mask.to(dtype=torch.bool)
    if label_mask.dim() != 2:
        raise ValueError(f"Sample {source} label mask must be [N, M], got {tuple(label_mask.shape)}")
    shape = tuple(label_mask.shape)
    if not bool(label_mask.any()):
        # Corrected exact joint tables deliberately include owner-private
        # KEEP/NOOP columns and the all-private action.  A natural decision
        # can therefore have no feasible public robot--frontier pair while
        # still carrying a complete, useful exact supervision table.  The
        # joint contract above has already been independently recomputed;
        # retain the strict legacy rejection and additionally require one
        # valid private choice for every robot before accepting this case.
        if joint_score_shape is None:
            raise ValueError(
                f"Sample {source} has no labeled robot-frontier pairs"
            )
        score_mask = torch.as_tensor(
            sample["score_valid_mask"], dtype=torch.bool
        )
        private_mask = score_mask[:, shape[1] :]
        if tuple(private_mask.shape) != (shape[0], shape[0]) or not bool(
            private_mask.any(dim=1).all()
        ):
            raise ValueError(
                f"Sample {source} has neither labeled robot-frontier pairs "
                "nor one valid private choice per robot"
            )

    action_mask = sample.get("action_mask")
    if action_mask is not None:
        if not isinstance(action_mask, torch.Tensor):
            action_mask = torch.as_tensor(action_mask)
        action_mask = action_mask.to(dtype=torch.bool)
        if tuple(action_mask.shape) != shape:
            raise ValueError(f"Sample {source} action_mask shape {tuple(action_mask.shape)} != label mask shape {shape}")
        if bool((label_mask & ~action_mask).any()):
            raise ValueError(f"Sample {source} label_mask must be a subset of action_mask")
        for gain_mask_name in (
            "target_local_unknown_to_known_gain_mask",
            CAUSAL_MARGINAL_COVERAGE_GAIN_MASK,
        ):
            gain_mask = sample.get(gain_mask_name)
            if gain_mask is None:
                continue
            gain_mask = torch.as_tensor(gain_mask, dtype=torch.bool)
            if tuple(gain_mask.shape) != shape:
                raise ValueError(
                    f"Sample {source} {gain_mask_name} shape "
                    f"{tuple(gain_mask.shape)} != label mask shape {shape}"
                )
            if bool((gain_mask & ~action_mask).any()):
                raise ValueError(
                    f"Sample {source} {gain_mask_name} must be a subset of "
                    "action_mask"
                )

    _validate_causal_marginal_coverage_label(
        sample,
        label_mask=label_mask,
        action_mask=action_mask,
        source=source,
    )

    _validate_transition_pocket_sidecar(
        sample,
        label_mask=label_mask,
        action_mask=action_mask,
        source=source,
    )
    _validate_transition_pocket_joint_table(
        sample,
        pair_mask=torch.as_tensor(
            sample.get("pair_label_mask", label_mask), dtype=torch.bool
        ),
        source=source,
    )
    _validate_privileged_semantic_joint_outcome(sample, source=source)

    legacy_score_mask = None
    if joint_score_shape is None and sample.get("score_valid_mask") is not None:
        legacy_score_mask = torch.as_tensor(
            sample["score_valid_mask"], dtype=torch.bool
        )
        if tuple(legacy_score_mask.shape) != shape:
            raise ValueError(
                f"Sample {source} score_valid_mask shape "
                f"{tuple(legacy_score_mask.shape)} != label mask shape {shape}"
            )
        if bool((label_mask & ~legacy_score_mask).any()):
            raise ValueError(
                f"Sample {source} label_mask must be a subset of "
                "score_valid_mask"
            )
        if action_mask is not None and bool((legacy_score_mask & ~action_mask).any()):
            raise ValueError(
                f"Sample {source} score_valid_mask must be a subset of action_mask"
            )

    # ``snapshot_id`` and ``branch_seed`` are shared by exact 2R provenance
    # and Track A.  Only a Track-A-specific marker opts into that optional
    # schema; once present, its validator still requires the complete payload.
    if TRACK_A_SPECIFIC_MARKERS.intersection(sample):
        validate_track_a_keep_switch_schema(sample, source=source)

    visual_markers = {
        "visual_world_belief",
        "semantic_belief",
        "visual_frame_refs",
        "spatial_patch_anchor_grid",
        "spatial_completion_targets",
    }
    present_visual_markers = sorted(visual_markers & set(sample))
    if present_visual_markers:
        required_visual = {
            "visual_frame_refs", "spatial_patch_anchor_grid",
            "spatial_completion_targets",
        }
        missing_visual = sorted(required_visual - set(sample))
        if not {"visual_world_belief", "semantic_belief"}.intersection(sample):
            missing_visual.append("visual_world_belief/semantic_belief")
        if missing_visual:
            raise KeyError(
                f"Sample {source} optional visual schema is incomplete; "
                f"missing {missing_visual}"
            )
        world_belief = resolve_world_belief_alias(sample, required=True)
        assert world_belief is not None
        validate_world_belief_snapshot(world_belief)
        frame_refs = [str(value) for value in sample["visual_frame_refs"]]
        if frame_refs != [str(value) for value in world_belief["frame_ids"]]:
            raise ValueError(
                f"Sample {source} visual_frame_refs must match the one "
                "snapshot-level world belief"
            )
        anchors = torch.as_tensor(sample["spatial_patch_anchor_grid"])
        if tuple(anchors.shape) != (*shape, 2):
            raise ValueError(
                f"Sample {source} spatial_patch_anchor_grid must be "
                f"{(*shape, 2)}, got {tuple(anchors.shape)}"
            )
        if anchors.dtype.is_floating_point:
            raise ValueError(
                f"Sample {source} spatial_patch_anchor_grid must use integer cells"
            )
        targets = sample["spatial_completion_targets"]
        if (
            not isinstance(targets, dict)
            or targets.get("schema") not in SPATIAL_TARGET_SCHEMAS
        ):
            raise ValueError(
                f"Sample {source} has an invalid spatial completion target schema"
            )
        validated_targets = validate_spatial_completion_targets(targets)
        hidden_count_shape = tuple(
            validated_targets["hidden_cell_count"].shape
        )
        if (
            len(hidden_count_shape) != 4
            or hidden_count_shape[:2] != shape
        ):
            raise ValueError(
                f"Sample {source} spatial completion target bins must be "
                f"[N,M,H,W] with panel {shape}, got {hidden_count_shape}"
            )
        forbidden_student_keys = {
            "hidden_occupied_count",
            "hidden_occupancy_target",
            "reachability_target",
            "detour_target_m",
            "branch_after_map",
            "ground_truth_map",
        }
        leaked = sorted(forbidden_student_keys & set(world_belief.get("belief", {})))
        if leaked:
            raise ValueError(
                f"Sample {source} hidden labels leaked into world belief: {leaked}"
            )
        # Pair feature rasters must be created lazily from the one shared
        # world belief.  Storing them here would repeat visual channels for
        # every robot--frontier pair and break the snapshot-level contract.
        repeated_pair_payloads = sorted(
            key
            for key in (
                "spatial_completion_inputs",
                "spatial_geometry_patch",
                "spatial_feature_patch",
                "spatial_semantic_patch",
            )
            if key in sample
        )
        if repeated_pair_payloads:
            raise ValueError(
                f"Sample {source} stores forbidden repeated visual pair "
                f"payloads: {repeated_pair_payloads}"
            )

    for key in required_matrix_keys:
        value = _require_tensor(sample, key, source)
        expected_shape = (
            joint_score_shape
            if key == "teacher_scores" and joint_score_shape is not None
            else shape
        )
        if tuple(value.shape) != expected_shape:
            raise ValueError(
                f"Sample {source} {key} shape {tuple(value.shape)} != "
                f"expected shape {expected_shape}"
            )
        if key == "teacher_scores":
            teacher_mask = (
                torch.as_tensor(sample["score_valid_mask"], dtype=torch.bool)
                if joint_score_shape is not None
                else legacy_score_mask
                if legacy_score_mask is not None
                else label_mask
            )
            if not bool(torch.isfinite(value[teacher_mask]).all()):
                raise ValueError(
                    f"Sample {source} teacher_scores must be finite on labeled pairs"
                )
    for key in optional_matrix_keys:
        if key not in sample:
            continue
        value = _require_tensor(sample, key, source)
        expected_shape = (
            joint_score_shape
            if key == "teacher_scores" and joint_score_shape is not None
            else shape
        )
        if tuple(value.shape) != expected_shape:
            raise ValueError(
                f"Sample {source} {key} shape {tuple(value.shape)} != "
                f"expected shape {expected_shape}"
            )

    gain_geometry = sample.get("frontier_gain_geometry")
    if gain_geometry is not None:
        gain_geometry = torch.as_tensor(gain_geometry, dtype=torch.float32)
        if gain_geometry.dim() != 2 or gain_geometry.size(0) != shape[1]:
            raise ValueError(
                f"Sample {source} frontier_gain_geometry must be [M, D] with "
                f"M={shape[1]}, got {tuple(gain_geometry.shape)}"
            )
        if not bool(torch.isfinite(gain_geometry).all()):
            raise ValueError(f"Sample {source} frontier_gain_geometry must be finite")
    comm_geometry = sample.get("comm_path_geometry")
    if comm_geometry is not None:
        comm_geometry = torch.as_tensor(comm_geometry, dtype=torch.float32)
        if comm_geometry.dim() != 3 or tuple(comm_geometry.shape[:2]) != shape:
            raise ValueError(
                f"Sample {source} comm_path_geometry must be [N, M, D] with "
                f"(N, M)={shape}, got {tuple(comm_geometry.shape)}"
            )
        if not bool(torch.isfinite(comm_geometry).all()):
            raise ValueError(f"Sample {source} comm_path_geometry must be finite")
    gain_visibility = sample.get("gain_path_visibility")
    if gain_visibility is not None:
        gain_visibility = torch.as_tensor(gain_visibility, dtype=torch.float32)
        if gain_visibility.dim() != 3 or tuple(gain_visibility.shape[:2]) != shape:
            raise ValueError(
                f"Sample {source} gain_path_visibility must be [N, M, D] with "
                f"(N, M)={shape}, got {tuple(gain_visibility.shape)}"
            )
        if not bool(torch.isfinite(gain_visibility).all()):
            raise ValueError(
                f"Sample {source} gain_path_visibility must be finite"
            )
    camera_seen = sample.get("camera_seen_coverage")
    if camera_seen is not None:
        camera_seen = torch.as_tensor(camera_seen, dtype=torch.float32)
        if (
            camera_seen.dim() != 3
            or tuple(camera_seen.shape[:2]) != shape
            or int(camera_seen.shape[2]) != CAMERA_SEEN_COVERAGE_DIM
        ):
            raise ValueError(
                f"Sample {source} camera_seen_coverage must be [N, M, "
                f"{CAMERA_SEEN_COVERAGE_DIM}] with (N, M)={shape}, got "
                f"{tuple(camera_seen.shape)}"
            )
        if not bool(torch.isfinite(camera_seen).all()):
            raise ValueError(
                f"Sample {source} camera_seen_coverage must be finite"
            )
    gain_patch = sample.get("gain_path_patch")
    if gain_patch is not None:
        gain_patch = torch.as_tensor(gain_patch)
        if (
            gain_patch.dim() != 5
            or tuple(gain_patch.shape[:2]) != shape
            or int(gain_patch.shape[2]) != GAIN_PATH_PATCH_DIM
            or int(gain_patch.shape[-2]) != int(gain_patch.shape[-1])
        ):
            raise ValueError(
                f"Sample {source} gain_path_patch must be "
                f"[N,M,{GAIN_PATH_PATCH_DIM},H,H], got {tuple(gain_patch.shape)}"
            )
        if gain_patch.dtype != torch.uint8:
            raise ValueError(
                f"Sample {source} gain_path_patch must use uint8 fraction encoding"
            )
        anchor_value = sample.get("gain_path_patch_anchor_grid")
        if anchor_value is None:
            raise ValueError(
                f"Sample {source} gain_path_patch requires anchor grid"
            )
        anchor = torch.as_tensor(anchor_value)
        if tuple(anchor.shape) != (*shape, 2):
            raise ValueError(
                f"Sample {source} gain_path_patch_anchor_grid must be "
                f"{(*shape, 2)}, got {tuple(anchor.shape)}"
            )
        provenance = (sample.get("meta") or {}).get(
            "gain_path_patch_provenance"
        )
        if not isinstance(provenance, dict):
            raise ValueError(
                f"Sample {source} gain_path_patch requires provenance"
            )
        causal_contract_ok = (
            provenance.get("input_timing")
            == "decision_time_server_belief"
            and provenance.get("channels") == list(GAIN_PATH_PATCH_CHANNELS)
            and provenance.get("encoding") == "uint8_fraction_0_255"
            and provenance.get("branch_after_state_used") is False
            and provenance.get("hidden_ground_truth_used") is False
        )
        if not causal_contract_ok:
            raise ValueError(
                f"Sample {source} gain_path_patch causal provenance is invalid"
            )

        counts = sample.get("gain_discovery_patch_counts")
        patch_mask = sample.get("gain_discovery_patch_mask")
        total_opened = sample.get("gain_discovery_patch_total_opened")
        if counts is None or patch_mask is None or total_opened is None:
            raise ValueError(
                f"Sample {source} gain_path_patch requires discovery labels"
            )
        counts = torch.as_tensor(counts)
        patch_mask = torch.as_tensor(patch_mask, dtype=torch.bool)
        total_opened = torch.as_tensor(total_opened)
        expected_counts_shape = (*shape, int(gain_patch.shape[-2]), int(gain_patch.shape[-1]))
        if tuple(counts.shape) != expected_counts_shape or counts.dtype != torch.uint8:
            raise ValueError(
                f"Sample {source} gain_discovery_patch_counts must be uint8 "
                f"{expected_counts_shape}, got {counts.dtype} {tuple(counts.shape)}"
            )
        if tuple(patch_mask.shape) != shape or tuple(total_opened.shape) != shape:
            raise ValueError(
                f"Sample {source} gain discovery masks/count totals must match {shape}"
            )
        pooling_scale = int(provenance.get("pooling_scale", 0) or 0)
        native_resolution = float(
            provenance.get("native_resolution_m", 0.0) or 0.0
        )
        if pooling_scale <= 0 or native_resolution <= 0.0:
            raise ValueError(
                f"Sample {source} gain patch resolution provenance is invalid"
            )
        if int(counts.max().item()) > pooling_scale * pooling_scale:
            raise ValueError(
                f"Sample {source} gain discovery count exceeds bin capacity"
            )
        captured = counts.to(dtype=torch.int64).sum(dim=(-2, -1))
        if bool((captured[patch_mask] != total_opened[patch_mask]).any()):
            raise ValueError(
                f"Sample {source} gain discovery patch is cropped on a valid cell"
            )
        scalar_gain = sample.get("target_local_unknown_to_known_gain")
        if bool(
            (sample.get("meta") or {}).get("dual_track_same_snapshot", False)
        ):
            # The discovery raster is emitted by the explicit Track-A
            # per-pair branch.  In a dual-track corrected-exact sample the
            # canonical top-level labels deliberately remain Track B, so
            # comparing the Track-A raster with that unrelated scalar rejects
            # otherwise valid samples.  Keep both tracks separate and bind
            # area conservation to the branch that actually produced the
            # raster.
            switch_outcomes_value = sample.get(
                "switch_branch_outcomes_by_seed"
            )
            switch_measured_value = sample.get(
                "switch_branch_outcome_measured_by_seed"
            )
            component_order = list(
                sample.get("keep_switch_component_order") or []
            )
            if (
                switch_outcomes_value is None
                or switch_measured_value is None
                or component_order != list(PHYSICAL_SWITCH_COMPONENTS)
            ):
                raise ValueError(
                    f"Sample {source} dual-track gain patch requires the "
                    "aligned Track-A physical outcome schema"
                )
            switch_outcomes = torch.as_tensor(
                switch_outcomes_value, dtype=torch.float64
            )
            switch_measured = torch.as_tensor(
                switch_measured_value, dtype=torch.bool
            )
            expected_track_shape = (
                1,
                *shape,
                len(PHYSICAL_SWITCH_COMPONENTS),
            )
            if tuple(switch_outcomes.shape) != expected_track_shape or tuple(
                switch_measured.shape
            ) != expected_track_shape:
                raise ValueError(
                    f"Sample {source} dual-track gain patch requires exactly "
                    "one aligned Track-A branch seed"
                )
            gain_component = PHYSICAL_SWITCH_COMPONENTS.index(
                "local_gain_delta_m2"
            )
            # Track-A's SWITCH mask is intentionally false before a robot has
            # a feasible locked target.  The underlying per-pair branch is
            # still the measured source of this raster at the initial
            # decision; ``patch_mask`` is its gain-channel validity mask.
            # Therefore do not conflate switch feasibility with discovery
            # label availability here.
            scalar_gain = switch_outcomes[0, ..., gain_component]
        if scalar_gain is not None and bool(patch_mask.any()):
            scalar_gain = torch.as_tensor(scalar_gain, dtype=torch.float64)
            patch_gain = captured.to(dtype=torch.float64) * native_resolution**2
            if not torch.allclose(
                patch_gain[patch_mask],
                scalar_gain[patch_mask],
                atol=1.0e-5,
                rtol=1.0e-5,
            ):
                raise ValueError(
                    f"Sample {source} gain discovery patch violates area conservation"
                )
        label_semantics = (sample.get("meta") or {}).get(
            "gain_discovery_patch_label_semantics"
        )
        if (
            not isinstance(label_semantics, dict)
            or label_semantics.get("source") != GAIN_DISCOVERY_LABEL_SOURCE
            or label_semantics.get("used_as_model_input") is not False
        ):
            raise ValueError(
                f"Sample {source} gain discovery label/input separation is invalid"
            )
    gain_upper_marker = (sample.get("meta") or {}).get(
        "gain_physical_upper_contract"
    )
    if (
        gain_upper_marker is not None
        or "gain_patch_input_valid" in sample
        or "gain_physical_upper_bound_m2" in sample
    ):
        if not isinstance(gain_upper_marker, Mapping):
            raise ValueError(
                f"Sample {source} Gain physical-upper contract requires metadata"
            )
        for key, expected in (
            ("schema", "gain_physical_upper_bound.v1"),
            ("input_timing", "decision_time_server_belief"),
            ("invalid_anchor_fallback", "full_decision_time_pocket_area"),
            ("branch_after_state_used", False),
        ):
            if gain_upper_marker.get(key) != expected:
                raise ValueError(
                    f"Sample {source} Gain physical-upper metadata {key!r} "
                    f"must be {expected!r}"
                )
        if gain_patch is None or gain_geometry is None:
            raise ValueError(
                f"Sample {source} Gain physical-upper contract requires "
                "gain_path_patch and frontier_gain_geometry"
            )
        provenance = (sample.get("meta") or {}).get(
            "gain_path_patch_provenance"
        )
        if not isinstance(provenance, Mapping):
            raise ValueError(
                f"Sample {source} Gain physical-upper contract requires "
                "gain_path_patch provenance"
            )
        eligible_channel = resolve_gain_patch_eligible_channel(
            provenance,
            require_explicit=True,
            source=f"Sample {source} Gain patch provenance",
        )
        marker_channel = resolve_gain_patch_eligible_channel(
            gain_upper_marker,
            require_explicit=True,
            source=f"Sample {source} Gain physical-upper metadata",
        )
        if marker_channel != eligible_channel:
            raise ValueError(
                f"Sample {source} Gain physical-upper eligible_channel disagrees "
                "with gain_path_patch_provenance"
            )
        valid_value = sample.get("gain_patch_input_valid")
        upper_value = sample.get("gain_physical_upper_bound_m2")
        if valid_value is None or upper_value is None:
            raise ValueError(
                f"Sample {source} Gain physical-upper contract requires "
                "gain_patch_input_valid and gain_physical_upper_bound_m2"
            )
        declared_valid = torch.as_tensor(valid_value, dtype=torch.bool)
        declared_upper = torch.as_tensor(upper_value, dtype=torch.float32)
        if tuple(declared_valid.shape) != shape:
            raise ValueError(
                f"Sample {source} gain_patch_input_valid must be {shape}"
            )
        if tuple(declared_upper.shape) != shape or not bool(
            torch.isfinite(declared_upper).all()
        ) or bool((declared_upper < 0.0).any()):
            raise ValueError(
                f"Sample {source} gain_physical_upper_bound_m2 must be finite/non-negative {shape}"
            )
        patch_resolution = float(provenance.get("patch_resolution_m", 0.0) or 0.0)
        pooling_scale = int(provenance.get("pooling_scale", 0) or 0)
        expected_upper, expected_valid = gain_patch_physical_upper_bound(
            gain_patch,
            anchor,
            gain_geometry,
            patch_resolution_m=patch_resolution,
            pooling_scale=pooling_scale,
            eligible_channel=eligible_channel,
        )
        if not torch.equal(declared_valid, expected_valid.to(dtype=torch.bool)):
            raise ValueError(
                f"Sample {source} gain_patch_input_valid disagrees with anchors"
            )
        if not torch.allclose(
            declared_upper, expected_upper.to(dtype=torch.float32), atol=1.0e-5, rtol=1.0e-5
        ):
            raise ValueError(
                f"Sample {source} gain_physical_upper_bound_m2 is not reproducible"
            )
    _validate_gain_spatial_alignment(sample, source=source)
    expert_levels = sample.get("validated_consequence_expert_levels")
    if expert_levels is not None:
        expert_levels = torch.as_tensor(expert_levels, dtype=torch.float32)
        expected_expert_shape = (*shape, 3)
        if tuple(expert_levels.shape) != expected_expert_shape:
            raise ValueError(
                f"Sample {source} validated_consequence_expert_levels must be "
                f"{expected_expert_shape}, got {tuple(expert_levels.shape)}"
            )
        if not bool(torch.isfinite(expert_levels).all()):
            raise ValueError(
                f"Sample {source} validated consequence expert levels must be finite"
            )
        provenance = (sample.get("meta") or {}).get(
            "validated_consequence_expert_provenance"
        )
        if not isinstance(provenance, dict):
            raise ValueError(
                f"Sample {source} expert levels require provenance"
            )
        expected_order = [
            "coverage_gain_m2",
            "travel_cost_m",
            "communication_risk",
        ]
        provenance_ok = (
            provenance.get("expert_order") == expected_order
            and provenance.get("teacher_scores_used") is False
            and provenance.get("heads_merged") is False
        )
        for key in ("gain", "travel", "communication"):
            expert = provenance.get(key)
            provenance_ok = provenance_ok and isinstance(expert, dict)
            if isinstance(expert, dict):
                provenance_ok = (
                    provenance_ok
                    and expert.get("acceptance_verdict") == "PASS"
                    and Path(str(expert.get("checkpoint") or "")).name
                    == "model_best_prediction.pt"
                    and len(str(expert.get("checkpoint_sha256") or "")) == 64
                    and len(str(expert.get("acceptance_report_sha256") or ""))
                    == 64
                )
        if not provenance_ok:
            raise ValueError(
                f"Sample {source} expert provenance contract is invalid"
            )

    if active_aux_heads is None or "teacher_assignment" in sample:
        assignment = _require_tensor(sample, "teacher_assignment", source).to(dtype=torch.long)
        if assignment.dim() != 1 or assignment.numel() != shape[0]:
            raise ValueError(f"Sample {source} teacher_assignment must be [N], got {tuple(assignment.shape)}")
        # Assignment supervision follows the score decision domain, which may
        # intentionally be wider than the measured consequence-label domain.
        # This applies to both legacy active-only matrices and joint matrices;
        # using ``label_mask`` here rejects deployable-but-unmeasured targets
        # that ``score_valid_mask`` was introduced to supervise.
        assignment_mask = (
            torch.as_tensor(sample["score_valid_mask"], dtype=torch.bool)
            if sample.get("score_valid_mask") is not None
            else label_mask
        )
        for robot_idx, frontier_idx in enumerate(assignment.tolist()):
            if frontier_idx < 0:
                continue
            if frontier_idx >= assignment_mask.shape[1] or not bool(
                assignment_mask[robot_idx, frontier_idx]
            ):
                raise ValueError(
                    f"Sample {source} teacher_assignment[{robot_idx}]={frontier_idx} "
                    "is outside the decision mask"
                )

    if active_aux_heads is None or "target_region_outcome" in sample:
        outcome = _require_tensor(sample, "target_region_outcome", source).to(dtype=torch.long)
        labeled_outcomes = outcome[label_mask]
        if labeled_outcomes.numel() and (int(labeled_outcomes.min()) < 0 or int(labeled_outcomes.max()) > 1):
            raise ValueError(f"Sample {source} target_region_outcome must be in [0, 1] on labeled pairs")

    comm_labels = sample.get("comm_labels")
    active = set(active_aux_heads or ())
    if "comm_residual" in active:
        if not isinstance(comm_labels, dict):
            raise KeyError(f"Sample {source} active comm_residual head requires comm_labels")
        # The versioned k-step contract has its own field names and must not
        # be silently interpreted as the historical endpoint contract.
        if comm_labels.get("schema") != COMM_RISK_K_STEP_SCHEMA:
            required_comm = (
                "comm_risk",
                "comm_rule_risk",
                "future_comm_latency_ms",
                "future_comm_packet_loss_rate_k",
                "future_comm_blackout_ratio",
                "future_comm_status_fresh",
            )
            missing_comm = [key for key in required_comm if comm_labels.get(key) is None]
            if missing_comm:
                raise KeyError(
                    f"Sample {source} active comm_residual head missing comm consequence fields: {missing_comm}"
                )
        if sample.get("frontier_distance_to_base_norm") is None:
            raise KeyError(
                f"Sample {source} active comm_residual head requires "
                "frontier_distance_to_base_norm"
            )
    if comm_labels is not None:
        if active_aux_heads is None and "comm_quality" not in comm_labels:
            raise ValueError(f"Sample {source} comm_labels must contain comm_quality")
        if "comm_quality" in comm_labels:
            comm_quality = _require_tensor(comm_labels, "comm_quality", source).to(dtype=torch.float32)
            if tuple(comm_quality.shape) != shape:
                raise ValueError(f"Sample {source} comm_quality shape {tuple(comm_quality.shape)} != label mask shape {shape}")
        for key in (
            "comm_risk",
            "comm_rule_risk",
            "future_comm_latency_ms",
            "future_comm_quality_mean_k",
            "future_comm_quality_min_k",
            "future_comm_packet_loss_rate_k",
            "future_comm_blackout_ratio",
            "future_comm_status_fresh",
        ):
            if key not in comm_labels:
                continue
            value = _require_tensor(comm_labels, key, source).to(dtype=torch.float32)
            if tuple(value.shape) != shape:
                raise ValueError(f"Sample {source} {key} shape {tuple(value.shape)} != label mask shape {shape}")

    if "travel_cost_residual" in active:
        if "travel_cost_labels" in sample:
            # Explicit v1 payload validation also checks the raw legacy aliases
            # when present, then supplies its own full decision-time baseline.
            # Late-episode snapshots with no reached target within the branch
            # horizon (or invalid belief-A* anchors) legitimately have an empty
            # measured_mask; validate_travel_overhead_labels(..., allow_empty=True)
            # still rejects any sample with genuinely measurable cells omitted,
            # while masked loss skips unmeasured travel cells without zero-filling.
            from graph_scorer.consequence_target_contracts import (
                validate_travel_overhead_labels,
            )

            travel_supervision = validate_travel_overhead_labels(
                sample, source=source, allow_empty=True
            )
            analytic_cost, analytic_mask = (
                travel_supervision.analytic_cost_m,
                travel_supervision.measured_mask,
            )
            if tuple(analytic_cost.shape) != shape or tuple(analytic_mask.shape) != shape:
                raise ValueError(
                    f"Sample {source} travel-cost analytic tensors must match "
                    f"label mask shape {shape}"
                )
        else:
            path_length = sample.get("future_executed_path_length")
            if path_length is None:
                raise KeyError(
                    f"Sample {source} active travel_cost_residual head requires "
                    "future_executed_path_length"
                )
            analytic_cost, analytic_mask = truncated_belief_astar_cost(sample)
            if tuple(analytic_cost.shape) != shape or tuple(analytic_mask.shape) != shape:
                raise ValueError(
                    f"Sample {source} travel-cost analytic tensors must match "
                    f"label mask shape {shape}"
                )
            if not bool((label_mask & analytic_mask).any()):
                raise ValueError(
                    f"Sample {source} has no measured belief-A* travel-cost cells"
                )

    # Marker-driven validation keeps all historical samples unchanged while
    # rejecting malformed next-generation payloads before a DataLoader worker
    # can turn them into fabricated zeros.
    validate_declared_consequence_target_contracts(sample, source=source)

    switch_regret_labels = sample.get("switch_regret_labels")
    if switch_regret_labels is not None:
        for key in ("same_as_locked_target_ij", "switch_required_ij", "switch_value_ij", "switch_regret_ij"):
            if key not in switch_regret_labels:
                continue
            value = _require_tensor(switch_regret_labels, key, source).to(dtype=torch.float32)
            if tuple(value.shape) != shape:
                raise ValueError(f"Sample {source} {key} shape {tuple(value.shape)} != label mask shape {shape}")
        for key in ("keep_value_i", "locked_target_valid_i"):
            if key not in switch_regret_labels:
                continue
            value = _require_tensor(switch_regret_labels, key, source)
            if value.dim() != 1 or value.numel() != shape[0]:
                raise ValueError(f"Sample {source} {key} must be [N], got {tuple(value.shape)}")
        switch_regret_mask = sample.get("switch_regret_mask")
        if switch_regret_mask is not None:
            switch_regret_mask = torch.as_tensor(switch_regret_mask).to(dtype=torch.bool)
            if tuple(switch_regret_mask.shape) != shape:
                raise ValueError(f"Sample {source} switch_regret_mask shape {tuple(switch_regret_mask.shape)} != label mask shape {shape}")

    if active_aux_heads is not None and "switch_advantage" in set(active_aux_heads):
        # Performs the complete raw-field, shape, mask and finiteness checks.
        derive_switch_advantage_target(sample)

    if active_aux_heads is not None and "physical_switch" in set(active_aux_heads):
        # Performs strict teacher-score-free branch outcome, lock matching,
        # shape, mask, and finiteness validation.
        derive_physical_switch_outcomes(sample)
        for key in ("frontier_gain_geometry", "comm_path_geometry"):
            if sample.get(key) is None:
                raise KeyError(
                    f"Sample {source} active physical_switch head requires {key}"
                )
        _, analytic_mask = truncated_belief_astar_cost(sample)
        if tuple(analytic_mask.shape) != shape:
            raise ValueError(
                f"Sample {source} active physical_switch analytic_mask shape "
                f"{tuple(analytic_mask.shape)} != {shape}"
            )
        if "travel_cost_labels" not in sample and not bool((label_mask & analytic_mask).any()):
            raise ValueError(
                f"Sample {source} active physical_switch head has no measured belief-A* cells"
            )
        comm_rule = (sample.get("comm_labels") or {}).get("comm_rule_risk")
        if comm_rule is None:
            raise KeyError(
                f"Sample {source} active physical_switch head requires comm_labels.comm_rule_risk"
            )

    switch_risk = sample.get("switch_risk_ij")
    if switch_risk is not None:
        switch_risk = _require_tensor(sample, "switch_risk_ij", source).to(dtype=torch.float32)
        if tuple(switch_risk.shape) != shape:
            raise ValueError(f"Sample {source} switch_risk_ij shape {tuple(switch_risk.shape)} != label mask shape {shape}")

    resource_labels = sample.get("resource_labels")
    if resource_labels is not None:
        for key in ("battery_drain", "motion_energy_wh", "nominal_motion_energy_wh", "compute_cost"):
            if key not in resource_labels:
                continue
            value = _require_tensor(resource_labels, key, source).to(dtype=torch.float32)
            if tuple(value.shape) != shape:
                raise ValueError(f"Sample {source} {key} shape {tuple(value.shape)} != label mask shape {shape}")

    path_data = sample.get("path_data")
    if path_data is not None:
        validate_path_data(path_data, source=source)
