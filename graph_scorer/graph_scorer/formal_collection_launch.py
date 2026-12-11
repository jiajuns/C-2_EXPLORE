"""Fail-closed launch contract for formal teacher-data collection.

Formal runs are deliberately stricter than exploratory collector invocations:
their scene identity, seed derivation, rollout semantics, execution horizon and
critical collector arguments must all be frozen in one YAML file.  This module
contains no Habitat or torch imports so runners can validate the contract
before creating a run directory or starting a simulator process.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional

import yaml


FORMAL_COLLECTION_LAUNCH_SCHEMA = "formal_collection_launch.v1"
FORMAL_COLLECTION_PROVENANCE_SCHEMA = "formal_collection_provenance.v1"
E1_VISUAL_RECOVERY_PROTOCOL_SHA256 = (
    "eb38d85543216591e2da1ef581942030d91ed31681bdbf131d5e11989daf8f60"
)
SUPPORTED_SCENE_HASH_MODES = frozenset(
    {"raw_file_sha256", "canonical_scene_id_order_sha256"}
)


class FormalLaunchContractError(ValueError):
    """The frozen formal-collection launch contract is absent or inconsistent."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scene_lines(path: Path) -> list[str]:
    lines = [
        raw.strip()
        for raw in path.read_text(encoding="utf-8").splitlines()
        if raw.strip() and not raw.lstrip().startswith("#")
    ]
    if not lines:
        raise FormalLaunchContractError(f"frozen scene list is empty: {path}")
    if len(lines) != len(set(lines)):
        raise FormalLaunchContractError(
            f"frozen scene list contains duplicate entries: {path}"
        )
    return lines


def scene_list_sha256(path: Path, mode: str) -> str:
    hash_mode = str(mode)
    if hash_mode == "raw_file_sha256":
        return sha256_file(path)
    if hash_mode == "canonical_scene_id_order_sha256":
        scene_ids = [Path(line).parent.name for line in _scene_lines(path)]
        payload = ("\n".join(scene_ids) + "\n").encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    raise FormalLaunchContractError(f"unsupported scene hash mode: {mode!r}")


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise FormalLaunchContractError(f"{name} must be a mapping")
    return value


def _positive_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise FormalLaunchContractError(f"{name} must be a positive number") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise FormalLaunchContractError(f"{name} must be a positive finite number")
    return number


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise FormalLaunchContractError(f"{name} must be a positive integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise FormalLaunchContractError(f"{name} must be a positive integer") from exc
    if number < 1 or float(number) != float(value):
        raise FormalLaunchContractError(f"{name} must be a positive integer")
    return number


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise FormalLaunchContractError(f"{name} must be a non-negative integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise FormalLaunchContractError(
            f"{name} must be a non-negative integer"
        ) from exc
    if number < 0 or float(number) != float(value):
        raise FormalLaunchContractError(f"{name} must be a non-negative integer")
    return number


def load_frozen_launch_config(path: Path) -> dict[str, Any]:
    """Load and validate the immutable portions of a formal launch YAML."""

    config_path = path.expanduser().resolve()
    if not config_path.is_file():
        raise FormalLaunchContractError(
            f"formal collection launch config is missing: {config_path}"
        )
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, MutableMapping):
        raise FormalLaunchContractError("formal launch YAML must contain a mapping")
    config = dict(payload)
    if config.get("schema") != FORMAL_COLLECTION_LAUNCH_SCHEMA:
        raise FormalLaunchContractError(
            f"unsupported formal launch schema: {config.get('schema')!r}"
        )
    if config.get("frozen") is not True:
        raise FormalLaunchContractError("formal launch config must set frozen: true")
    workflow = str(config.get("workflow", "")).strip()
    if not workflow:
        raise FormalLaunchContractError("formal launch config lacks workflow")
    if workflow == "e1_visual_recovery":
        recovery_protocol_sha256 = str(
            config.get("recovery_protocol_sha256", "")
        ).lower()
        if recovery_protocol_sha256 != E1_VISUAL_RECOVERY_PROTOCOL_SHA256:
            raise FormalLaunchContractError(
                "e1_visual_recovery requires the approved "
                "recovery_protocol_sha256"
            )
        recovery = _mapping(config.get("recovery"), "recovery")
        expected_recovery = {
            "exact_target_per_scene": 10,
            "max_attempts_per_scene": 10,
            "max_steps_per_attempt": 10,
            "restart_on_frontier_exhaustion": True,
            "stop_inside_collector_at_exact_target": True,
            "oversample_then_trim_forbidden": True,
            "padding_or_duplication_forbidden": True,
            "old_samples_reused": False,
            "initial_pose_policy": (
                "deterministic_clustered_free_cells_in_largest_connected_component"
            ),
            "attempt_ledger": "atomic_append_only_per_attempt_json",
        }
        for key, expected_value in expected_recovery.items():
            if recovery.get(key) != expected_value:
                raise FormalLaunchContractError(
                    f"recovery.{key} must equal {expected_value!r}"
                )

    rollout = _mapping(config.get("rollout"), "rollout")
    rollout_mode = str(rollout.get("mode", ""))
    if rollout_mode not in {"fixed_step_seconds", "fixed_astar_distance"}:
        raise FormalLaunchContractError(
            "rollout.mode must be fixed_step_seconds or fixed_astar_distance"
        )
    expected_modes = {
        "e1_visual_collection": "fixed_astar_distance",
        "e1_visual_recovery": "fixed_astar_distance",
        "phase_b_pipe_cleaner": "fixed_astar_distance",
        "phase_b_visual_closure": "fixed_astar_distance",
        "c1_o3b": "fixed_step_seconds",
    }
    expected_mode = expected_modes.get(workflow)
    if expected_mode is not None and rollout_mode != expected_mode:
        raise FormalLaunchContractError(
            f"workflow {workflow!r} requires rollout.mode={expected_mode}"
        )

    horizon = _mapping(config.get("execution_horizon"), "execution_horizon")
    repeat_count = _positive_int(
        horizon.get("repeat_count"), "execution_horizon.repeat_count"
    )
    label_repeat_count = _positive_int(
        horizon.get("label_repeat_count"),
        "execution_horizon.label_repeat_count",
    )
    per_repeat = _positive_float(
        horizon.get("per_repeat_motion_budget_m"),
        "execution_horizon.per_repeat_motion_budget_m",
    )
    total = _positive_float(
        horizon.get("total_m"), "execution_horizon.total_m"
    )
    if repeat_count != 5 or label_repeat_count != 5:
        raise FormalLaunchContractError(
            "formal execution horizon requires 5 execute and 5 label repeats"
        )
    if not math.isclose(per_repeat, 5.0, rel_tol=0.0, abs_tol=1.0e-9):
        raise FormalLaunchContractError(
            "formal execution horizon requires 5 m per repeat"
        )
    if not math.isclose(total, 25.0, rel_tol=0.0, abs_tol=1.0e-9):
        raise FormalLaunchContractError("formal execution horizon must be 25 m")
    if not math.isclose(
        total, per_repeat * repeat_count, rel_tol=0.0, abs_tol=1.0e-9
    ):
        raise FormalLaunchContractError(
            "execution_horizon.total_m is inconsistent with repeats and motion budget"
        )

    seed = _mapping(config.get("seed"), "seed")
    scheme = str(seed.get("scheme", ""))
    if scheme == "base_plus_scene_index":
        int(seed["base_seed"])
    elif scheme == "base_plus_scene_stride_plus_attempt":
        _non_negative_int(seed.get("base_seed"), "seed.base_seed")
        scene_stride = _positive_int(seed.get("scene_stride"), "seed.scene_stride")
        max_attempts = _positive_int(seed.get("max_attempts"), "seed.max_attempts")
        if scene_stride < max_attempts:
            raise FormalLaunchContractError(
                "seed.scene_stride must be at least seed.max_attempts"
            )
    elif scheme == "collector_base_plus_episode_index":
        int(seed["base_seed"])
    elif scheme == "explicit_seed_panel":
        values = seed.get("values")
        if (
            not isinstance(values, list)
            or not values
            or len(values) != len(set(int(value) for value in values))
        ):
            raise FormalLaunchContractError(
                "seed.values must be a non-empty unique explicit panel"
            )
        [int(value) for value in values]
    else:
        raise FormalLaunchContractError(f"unsupported seed scheme: {scheme!r}")
    expected_seed_schemes = {
        "e1_visual_collection": "base_plus_scene_index",
        "e1_visual_recovery": "base_plus_scene_stride_plus_attempt",
        # Phase B launches one isolated IPC sidecar per scene.  The collector's
        # episode index therefore resets to zero for every subprocess; deriving
        # the seed from the frozen global scene index is the only way to retain
        # the declared 20260722..20260731 panel across those subprocesses.
        "phase_b_pipe_cleaner": "base_plus_scene_index",
        "phase_b_visual_closure": "base_plus_scene_index",
        "c1_o3b": "explicit_seed_panel",
    }
    expected_seed_scheme = expected_seed_schemes.get(workflow)
    if expected_seed_scheme is not None and scheme != expected_seed_scheme:
        raise FormalLaunchContractError(
            f"workflow {workflow!r} requires seed.scheme={expected_seed_scheme}"
        )

    scenes = _mapping(config.get("scenes"), "scenes")
    if not str(scenes.get("path", "")).strip():
        raise FormalLaunchContractError("scenes.path is required")
    expected_scene_hash = str(scenes.get("sha256", ""))
    if len(expected_scene_hash) != 64:
        raise FormalLaunchContractError("scenes.sha256 must be a SHA-256 hex digest")
    try:
        int(expected_scene_hash, 16)
    except ValueError as exc:
        raise FormalLaunchContractError(
            "scenes.sha256 must be a SHA-256 hex digest"
        ) from exc
    hash_mode = str(scenes.get("hash_mode", ""))
    if hash_mode not in SUPPORTED_SCENE_HASH_MODES:
        raise FormalLaunchContractError(
            f"unsupported scenes.hash_mode: {hash_mode!r}"
        )
    _positive_int(scenes.get("count"), "scenes.count")

    collector = _mapping(config.get("collector"), "collector")
    for required_key in (
        "robots",
        "step_seconds",
        "episode_steps",
        "execute_repeat",
        "label_execute_repeat",
        "top_k",
        "random_k",
        "rollout_distance_m",
    ):
        if required_key not in collector:
            raise FormalLaunchContractError(
                f"collector.{required_key} is required in a formal launch"
            )
    if int(collector["execute_repeat"]) != repeat_count:
        raise FormalLaunchContractError(
            "collector.execute_repeat disagrees with execution_horizon.repeat_count"
        )
    if int(collector["label_execute_repeat"]) != label_repeat_count:
        raise FormalLaunchContractError(
            "collector.label_execute_repeat disagrees with execution horizon"
        )
    if workflow == "e1_visual_recovery":
        recovery = _mapping(config["recovery"], "recovery")
        seed_max_attempts = int(seed["max_attempts"])
        if seed_max_attempts != int(recovery["max_attempts_per_scene"]):
            raise FormalLaunchContractError(
                "seed.max_attempts disagrees with recovery.max_attempts_per_scene"
            )
        episode_steps = collector.get("episode_steps")
        expected_steps = list(
            range(1, int(recovery["max_steps_per_attempt"]) + 1)
        )
        if not isinstance(episode_steps, Mapping) or episode_steps.get(
            "allowed"
        ) != expected_steps:
            raise FormalLaunchContractError(
                "recovery collector.episode_steps must freeze allowed [1..10]"
            )
        for key, expected_value in (
            ("random_start", True),
            ("forbid_sample_overwrite", True),
            ("recovery_protocol_sha256", recovery_protocol_sha256),
        ):
            if collector.get(key) != expected_value:
                raise FormalLaunchContractError(
                    f"recovery collector.{key} must equal {expected_value!r}"
                )
    return config


def _same_value(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(
            float(actual), float(expected), rel_tol=0.0, abs_tol=1.0e-9
        )
    return actual == expected


def _validate_collector_values(
    collector: Mapping[str, Any], cli_values: Mapping[str, Any]
) -> dict[str, Any]:
    actuals: dict[str, Any] = {}
    for key, expected_spec in collector.items():
        if key not in cli_values:
            raise FormalLaunchContractError(
                f"collector launch value is unavailable for frozen key {key!r}"
            )
        actual = cli_values[key]
        if isinstance(expected_spec, Mapping) and "allowed" in expected_spec:
            allowed = expected_spec["allowed"]
            if not isinstance(allowed, list) or not any(
                _same_value(actual, value) for value in allowed
            ):
                raise FormalLaunchContractError(
                    f"collector.{key}={actual!r} is not in frozen allowed panel {allowed!r}"
                )
        elif not _same_value(actual, expected_spec):
            raise FormalLaunchContractError(
                f"collector.{key} mismatch: launch={actual!r}, frozen={expected_spec!r}"
            )
        actuals[key] = actual
    return actuals


def _validate_seed(
    seed: Mapping[str, Any],
    actual_seed: Any,
    seed_index: Optional[int],
    attempt_index: Optional[int],
) -> None:
    scheme = str(seed["scheme"])
    actual = (
        _non_negative_int(actual_seed, "seed")
        if scheme == "base_plus_scene_stride_plus_attempt"
        else int(actual_seed)
    )
    if scheme == "base_plus_scene_index":
        if seed_index is None:
            raise FormalLaunchContractError(
                "base_plus_scene_index requires --launch-seed-index"
            )
        expected = int(seed["base_seed"]) + int(seed_index)
        if actual != expected:
            raise FormalLaunchContractError(
                f"seed mismatch: launch={actual}, frozen derivation={expected}"
            )
    elif scheme == "base_plus_scene_stride_plus_attempt":
        if seed_index is None:
            raise FormalLaunchContractError(
                "base_plus_scene_stride_plus_attempt requires --launch-seed-index"
            )
        scene_index = _non_negative_int(seed_index, "seed_index")
        if attempt_index is None:
            raise FormalLaunchContractError(
                "base_plus_scene_stride_plus_attempt requires attempt_index"
            )
        attempt = _non_negative_int(attempt_index, "attempt_index")
        max_attempts = int(seed["max_attempts"])
        if attempt < 0 or attempt >= max_attempts:
            raise FormalLaunchContractError(
                "attempt_index must satisfy 0 <= attempt_index < seed.max_attempts"
            )
        expected = (
            int(seed["base_seed"])
            + scene_index * int(seed["scene_stride"])
            + attempt
        )
        if actual != expected:
            raise FormalLaunchContractError(
                f"seed mismatch: launch={actual}, frozen derivation={expected}"
            )
    elif scheme == "collector_base_plus_episode_index":
        expected = int(seed["base_seed"])
        if actual != expected:
            raise FormalLaunchContractError(
                f"collector base seed mismatch: launch={actual}, frozen={expected}"
            )
    elif actual not in {int(value) for value in seed["values"]}:
        raise FormalLaunchContractError(
            f"seed {actual} is outside the frozen explicit panel"
        )


def validate_formal_launch(
    config_path: Path,
    *,
    workflow: str,
    scene_list_path: Path,
    cli_values: Optional[Mapping[str, Any]] = None,
    seed_index: Optional[int] = None,
    attempt_index: Optional[int] = None,
    selected_scene: Optional[Path] = None,
) -> dict[str, Any]:
    """Validate a frozen config against one concrete collector invocation.

    ``cli_values=None`` is intended for outer-runner preflight.  The collector
    always supplies its complete argparse dictionary, making every frozen
    critical key fail closed on absence or mismatch.
    """

    path = config_path.expanduser().resolve()
    config = load_frozen_launch_config(path)
    frozen_workflow = str(config["workflow"])
    if str(workflow) != frozen_workflow:
        raise FormalLaunchContractError(
            f"workflow mismatch: launch={workflow!r}, frozen={frozen_workflow!r}"
        )

    scene_list = scene_list_path.expanduser().resolve()
    if not scene_list.is_file():
        raise FormalLaunchContractError(f"frozen scene list is missing: {scene_list}")
    scenes = _mapping(config["scenes"], "scenes")
    lines = _scene_lines(scene_list)
    expected_count = int(scenes["count"])
    if len(lines) != expected_count:
        raise FormalLaunchContractError(
            f"scene count mismatch: launch={len(lines)}, frozen={expected_count}"
        )
    actual_hash = scene_list_sha256(scene_list, str(scenes["hash_mode"]))
    if actual_hash != str(scenes["sha256"]).lower():
        raise FormalLaunchContractError(
            f"scene list hash mismatch: launch={actual_hash}, frozen={scenes['sha256']}"
        )
    if selected_scene is not None:
        selected = str(selected_scene.expanduser().resolve())
        members = {str(Path(line).expanduser().resolve()) for line in lines}
        if selected not in members:
            raise FormalLaunchContractError(
                f"selected scene is outside the frozen scene list: {selected}"
            )

    rollout = _mapping(config["rollout"], "rollout")
    horizon = _mapping(config["execution_horizon"], "execution_horizon")
    seed = _mapping(config["seed"], "seed")
    collector = _mapping(config["collector"], "collector")
    seed_scheme = str(seed["scheme"])
    if seed_scheme == "base_plus_scene_stride_plus_attempt":
        if cli_values is None and (
            seed_index is not None or attempt_index is not None
        ):
            raise FormalLaunchContractError(
                "recovery seed_index/attempt_index require concrete collector values"
            )
        if seed_index is not None:
            recovery_scene_index = _non_negative_int(seed_index, "seed_index")
            if recovery_scene_index >= len(lines):
                raise FormalLaunchContractError(
                    "seed_index is outside the frozen scene list"
                )
            if selected_scene is not None:
                expected_scene = str(
                    Path(lines[recovery_scene_index]).expanduser().resolve()
                )
                if str(selected_scene.expanduser().resolve()) != expected_scene:
                    raise FormalLaunchContractError(
                        "selected scene does not match the frozen seed_index"
                    )
    elif attempt_index is not None:
        raise FormalLaunchContractError(
            "attempt_index is only valid for "
            "base_plus_scene_stride_plus_attempt"
        )
    critical_values: dict[str, Any] = {}
    if cli_values is not None:
        if str(cli_values.get("rollout_mode", "")) != str(rollout["mode"]):
            raise FormalLaunchContractError(
                "rollout_mode mismatch between collector CLI and frozen launch config"
            )
        critical_values = _validate_collector_values(collector, cli_values)
        if "seed" not in cli_values:
            raise FormalLaunchContractError("formal collector launch lacks seed")
        _validate_seed(
            seed,
            cli_values["seed"],
            seed_index,
            attempt_index,
        )

    return {
        "schema": FORMAL_COLLECTION_PROVENANCE_SCHEMA,
        "config_path": str(path),
        "config_sha256": sha256_file(path),
        "workflow": frozen_workflow,
        "rollout_mode": str(rollout["mode"]),
        "execution_horizon": {
            "total_m": float(horizon["total_m"]),
            "repeat_count": int(horizon["repeat_count"]),
            "label_repeat_count": int(horizon["label_repeat_count"]),
            "per_repeat_motion_budget_m": float(
                horizon["per_repeat_motion_budget_m"]
            ),
        },
        "seed": dict(seed),
        **(
            {
                "recovery": dict(config["recovery"]),
                "recovery_protocol_sha256": str(
                    config["recovery_protocol_sha256"]
                ).lower(),
            }
            if seed_scheme == "base_plus_scene_stride_plus_attempt"
            else {}
        ),
        **(
            {
                "seed_index": int(seed_index),
                "attempt_index": int(attempt_index),
            }
            if seed_scheme == "base_plus_scene_stride_plus_attempt"
            and seed_index is not None
            and attempt_index is not None
            else {}
        ),
        "scene_list": str(scene_list),
        "scene_list_declared_path": str(scenes["path"]),
        "scene_list_hash_mode": str(scenes["hash_mode"]),
        "scene_list_sha256": actual_hash,
        "scene_count": len(lines),
        "critical_collector_parameters": critical_values,
    }


def attach_formal_launch_provenance(
    sample: MutableMapping[str, Any], provenance: Mapping[str, Any]
) -> None:
    """Attach the frozen launch identity at sample and sample-meta level."""

    payload = dict(provenance)
    sample["formal_collection_launch"] = payload
    meta = sample.setdefault("meta", {})
    if not isinstance(meta, MutableMapping):
        raise FormalLaunchContractError("sample meta must be mutable mapping")
    meta["formal_collection_launch"] = dict(payload)


__all__ = [
    "E1_VISUAL_RECOVERY_PROTOCOL_SHA256",
    "FORMAL_COLLECTION_LAUNCH_SCHEMA",
    "FORMAL_COLLECTION_PROVENANCE_SCHEMA",
    "FormalLaunchContractError",
    "attach_formal_launch_provenance",
    "load_frozen_launch_config",
    "scene_list_sha256",
    "sha256_file",
    "validate_formal_launch",
]
