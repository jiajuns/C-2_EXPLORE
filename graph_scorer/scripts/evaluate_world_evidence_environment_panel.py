#!/usr/bin/env python3
"""Evaluate fixed world-evidence checkpoints across observable environment strata.

The environment panel is selected without looking at model predictions or future
labels.  Every held-out scene is still evaluated; the selected top/bottom panels
are diagnostic strata rather than a replacement for the full held-out result.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional, Sequence

import torch
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from graph_scorer.training.teacher_dataset import TeacherDataset  # noqa: E402
from graph_scorer.training.teacher_trainer import TeacherTrainer  # noqa: E402


SCHEMA = "world_evidence_environment_panel.v1"
SAMPLE_PATTERN = re.compile(r"^e(\d+)\.pt$")
ARM_ORDER = (
    "geometry",
    "depth",
    "feature",
    "full",
    "shuffled",
    "mask_view_count_only",
)
ROLE_METRICS = {
    "assignment": {
        "assignment_pair_acc": "higher",
        "assignment_exact_match_rate": "higher",
        "teacher_score_regret_mean": "lower",
    },
    "prediction": {
        "opportunity_physical_gate_rank_score": "higher",
        "opportunity_physical_rmse_over_std": "lower",
        "opportunity_rank_acc": "higher",
        "spatial_occupancy_binomial_nll": "lower",
        "spatial_occupancy_brier": "lower",
        "spatial_occupancy_ece": "lower",
        "spatial_occupancy_auprc": "higher",
        "spatial_reachability_bce": "lower",
        "spatial_reachability_brier": "lower",
        "spatial_detour_censored_loss": "lower",
        "travel_cost_rmse_over_std": "lower",
        "comm_risk_rmse_over_std": "lower",
    },
}
COMPARISONS = (
    ("depth_minus_geometry", "depth", "geometry"),
    ("feature_minus_geometry", "feature", "geometry"),
    ("feature_minus_depth", "feature", "depth"),
    ("full_minus_feature", "full", "feature"),
    ("full_minus_shuffled", "full", "shuffled"),
    ("full_minus_mask_only", "full", "mask_view_count_only"),
)

# All fields are available at decision time.  No teacher score, future gain,
# hidden occupancy, reachability, or detour label participates in selection.
ENVIRONMENT_SCORE_WEIGHTS = {
    "coverage_need": 0.25,
    "frontier_complexity": 0.20,
    "belief_astar_distance": 0.15,
    "unknown_pocket_fraction": 0.15,
    "semantic_class_diversity": 0.15,
    "semantic_support": 0.10,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _scene_name(sample: Mapping[str, Any], path: Path) -> str:
    scene = str((sample.get("meta") or {}).get("scene") or "")
    if scene:
        return Path(scene).parent.name or Path(scene).stem
    return path.stem


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / max(len(values), 1))


def _masked_values(value: Any, mask: Any) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float64)
    selected = torch.as_tensor(mask, dtype=torch.bool)
    if tensor.shape != selected.shape:
        raise ValueError("masked decision-time tensor shapes do not match")
    return tensor[selected & torch.isfinite(tensor)]


def _new_scene_accumulator() -> Dict[str, Any]:
    return {
        "paths": [],
        "coverage": [],
        "frontiers": [],
        "astar": [],
        "unknown_pocket": [],
        "semantic_support_numerator": 0.0,
        "semantic_support_denominator": 0.0,
        "semantic_confidence_numerator": 0.0,
        "semantic_confidence_denominator": 0.0,
        "semantic_class_mass": torch.zeros(16, dtype=torch.float64),
    }


def scan_observable_environments(
    dataset_dir: Path,
    *,
    heldout_start_index: int,
) -> tuple[list[Dict[str, Any]], Dict[str, list[Path]]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    files = []
    for path in sorted(dataset_dir.glob("e*.pt")):
        match = SAMPLE_PATTERN.match(path.name)
        if match and int(match.group(1)) >= int(heldout_start_index):
            files.append(path)
    if not files:
        raise ValueError("held-out file selection is empty")

    for position, path in enumerate(files, start=1):
        sample = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(sample, Mapping):
            raise TypeError(f"{path} is not a sample mapping")
        scene = _scene_name(sample, path)
        accumulator = grouped.setdefault(scene, _new_scene_accumulator())
        accumulator["paths"].append(path)
        meta = sample.get("meta") or {}
        accumulator["coverage"].append(float(meta.get("coverage_rate", 0.0)))
        accumulator["frontiers"].append(float(meta.get("frontier_count", 0.0)))

        astar = sample.get("belief_astar_distance_m")
        astar_mask = sample.get("belief_astar_distance_mask")
        if astar is not None and astar_mask is not None:
            accumulator["astar"].extend(
                _masked_values(astar, astar_mask).tolist()
            )

        gain_patch = sample.get("gain_path_patch")
        valid_mask = sample.get("valid_mask")
        if gain_patch is not None and valid_mask is not None:
            patch = torch.as_tensor(gain_patch, dtype=torch.float64)
            valid = torch.as_tensor(valid_mask, dtype=torch.bool)
            if patch.dim() != 5 or patch.shape[:2] != valid.shape:
                raise ValueError("gain_path_patch does not align with valid_mask")
            # Channel 3 is the decision-time target unknown-pocket fraction.
            pocket = patch[..., 3, :, :].mean(dim=(-2, -1)) / 255.0
            accumulator["unknown_pocket"].extend(pocket[valid].tolist())

        visual = sample.get("visual_world_belief") or sample.get(
            "semantic_belief"
        )
        belief = (visual or {}).get("belief") if isinstance(visual, Mapping) else None
        if isinstance(belief, Mapping):
            observed = torch.as_tensor(belief["observed_occupancy"])
            availability = torch.as_tensor(belief["A_sem"]) > 0
            known = observed >= 0
            supported = availability & known
            accumulator["semantic_support_numerator"] += float(
                supported.sum().item()
            )
            accumulator["semantic_support_denominator"] += float(
                known.sum().item()
            )
            confidence = torch.as_tensor(
                belief["C_sem"], dtype=torch.float64
            )
            accumulator["semantic_confidence_numerator"] += float(
                (confidence * availability).sum().item()
            )
            accumulator["semantic_confidence_denominator"] += float(
                availability.sum().item()
            )
            probability = torch.as_tensor(
                belief["semantic_probability"], dtype=torch.float64
            )
            class_count = min(
                int(probability.shape[0]),
                int(accumulator["semantic_class_mass"].numel()),
            )
            accumulator["semantic_class_mass"][:class_count] += (
                probability[:class_count] * availability.unsqueeze(0)
            ).sum(dim=(-2, -1))
        if position % 100 == 0 or position == len(files):
            print(
                f"environment scan {position}/{len(files)} samples",
                flush=True,
            )
        del sample

    rows: list[Dict[str, Any]] = []
    scene_paths: Dict[str, list[Path]] = {}
    for scene, value in sorted(grouped.items()):
        mass = value["semantic_class_mass"]
        distribution = mass / mass.sum().clamp_min(1.0e-12)
        nonzero = distribution > 0
        semantic_entropy = 0.0
        if bool(nonzero.any()):
            semantic_entropy = float(
                -(
                    distribution[nonzero] * distribution[nonzero].log()
                ).sum().item()
                / math.log(max(int(distribution.numel()), 2))
            )
        paths = sorted(value["paths"])
        scene_paths[scene] = paths
        rows.append(
            {
                "scene": scene,
                "sample_count": len(paths),
                "coverage_rate": _mean(value["coverage"]),
                "frontier_count": _mean(value["frontiers"]),
                "belief_astar_distance_m": _mean(value["astar"]),
                "unknown_pocket_fraction": _mean(value["unknown_pocket"]),
                "semantic_known_support_ratio": float(
                    value["semantic_support_numerator"]
                    / max(value["semantic_support_denominator"], 1.0)
                ),
                "semantic_confidence": float(
                    value["semantic_confidence_numerator"]
                    / max(value["semantic_confidence_denominator"], 1.0)
                ),
                "semantic_class_entropy": semantic_entropy,
                "files": [path.name for path in paths],
            }
        )
    return rows, scene_paths


def _percentile_ranks(values: Sequence[float]) -> list[float]:
    if len(values) == 1:
        return [0.5]
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    result = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average_rank = 0.5 * (position + end - 1) / (len(values) - 1)
        for ordered_index in order[position:end]:
            result[ordered_index] = float(average_rank)
        position = end
    return result


def score_environments(rows: list[Dict[str, Any]]) -> None:
    raw_fields = {
        "coverage_need": [1.0 - float(row["coverage_rate"]) for row in rows],
        "frontier_complexity": [float(row["frontier_count"]) for row in rows],
        "belief_astar_distance": [
            float(row["belief_astar_distance_m"]) for row in rows
        ],
        "unknown_pocket_fraction": [
            float(row["unknown_pocket_fraction"]) for row in rows
        ],
        "semantic_class_diversity": [
            float(row["semantic_class_entropy"]) for row in rows
        ],
        "semantic_support": [
            float(row["semantic_known_support_ratio"]) for row in rows
        ],
    }
    ranks = {
        name: _percentile_ranks(values) for name, values in raw_fields.items()
    }
    for index, row in enumerate(rows):
        components = {name: values[index] for name, values in ranks.items()}
        row["environment_score_components"] = components
        row["environment_score"] = float(
            sum(
                ENVIRONMENT_SCORE_WEIGHTS[name] * components[name]
                for name in ENVIRONMENT_SCORE_WEIGHTS
            )
        )


def _materialize_arm_configs(
    config_dir: Path,
    output_dir: Path,
    *,
    residual_logit_bound: Optional[float] = None,
    geometry_base_hard_only: bool = False,
) -> Dict[str, Path]:
    configs: Dict[str, MutableMapping[str, Any]] = {}
    for arm in ("feature", "full", "shuffled", "mask_view_count_only"):
        path = config_dir / f"{arm}.yaml"
        if not path.is_file():
            raise FileNotFoundError(path)
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, MutableMapping):
            raise ValueError(f"{path} must contain a YAML mapping")
        configs[arm] = loaded

    for arm, gates in {
        "geometry": {
            "g_map": 1.0,
            "g_vis": 0.0,
            "g_depth": 0.0,
            "g_feat": 0.0,
            "g_sem": 0.0,
        },
        "depth": {
            "g_map": 1.0,
            "g_vis": 1.0,
            "g_depth": 1.0,
            "g_feat": 0.0,
            "g_sem": 0.0,
        },
    }.items():
        config = copy.deepcopy(configs["feature"])
        model = config.setdefault("model", {})
        model["spatial_completion_arm"] = arm
        for name, value in gates.items():
            model[f"spatial_completion_{name}"] = value
        marker = config.get("semantic_world_attention_v3")
        if isinstance(marker, MutableMapping):
            marker["arm"] = f"fixed_checkpoint_{arm}_intervention"
        config["environment_panel_inference_intervention"] = {
            "arm": arm,
            "fixed_checkpoint": True,
        }
        configs[arm] = config

    paths: Dict[str, Path] = {}
    config_output = output_dir / "configs"
    config_output.mkdir(parents=True, exist_ok=True)
    for arm in ARM_ORDER:
        if geometry_base_hard_only:
            configs[arm].setdefault("model", {})[
                "spatial_geometry_base_hard_only"
            ] = True
        if residual_logit_bound is not None:
            model = configs[arm].setdefault("model", {})
            model["spatial_depth_residual_logit_bound"] = float(
                residual_logit_bound
            )
            model["spatial_feature_residual_logit_bound"] = float(
                residual_logit_bound
            )
            configs[arm]["environment_panel_residual_bound"] = {
                "depth": float(residual_logit_bound),
                "feature": float(residual_logit_bound),
                "selected_before_this_evaluation": True,
            }
        path = config_output / f"{arm}.yaml"
        path.write_text(
            yaml.safe_dump(dict(configs[arm]), sort_keys=False),
            encoding="utf-8",
        )
        paths[arm] = path
    return paths


def _checkpoint_state(path: Path) -> tuple[Dict[str, Any], Dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        state = checkpoint.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError(f"{path} contains no model state")
    return state, {
        "path": str(path),
        "sha256": _sha256(path),
        "epoch": int(checkpoint.get("epoch", 0)),
    }


def _iter_scene_samples(
    dataset: TeacherDataset,
    indices: Iterable[int],
) -> Iterable[Dict[str, Any]]:
    for index in indices:
        yield dataset[int(index)]


def evaluate_fixed_checkpoints(
    *,
    dataset_dir: Path,
    overlay_dir: Path,
    config_paths: Mapping[str, Path],
    scene_paths: Mapping[str, Sequence[Path]],
    checkpoint_paths: Mapping[str, Path],
    device: str,
) -> Dict[str, Any]:
    checkpoint_states = {
        role: _checkpoint_state(path) for role, path in checkpoint_paths.items()
    }
    evaluations: Dict[str, Any] = {}
    scenes = sorted(scene_paths)
    selected_paths = [path for scene in scenes for path in scene_paths[scene]]
    path_to_scene = {
        Path(path).resolve(): scene
        for scene, paths in scene_paths.items()
        for path in paths
    }

    for arm_index, arm in enumerate(ARM_ORDER, start=1):
        print(f"arm {arm_index}/{len(ARM_ORDER)} {arm}: initialize", flush=True)
        trainer = TeacherTrainer(
            dataset_dir=str(dataset_dir),
            semantic_target_overlay_dir=str(overlay_dir),
            config_path=str(config_paths[arm]),
            device=device,
            val_ratio=0.0,
        )
        dataset = TeacherDataset(
            str(dataset_dir),
            files=selected_paths,
            cache_in_memory=False,
            active_aux_heads=tuple(trainer.model.active_aux_heads),
            semantic_target_overlay_dir=str(overlay_dir),
        )
        indices: Dict[str, list[int]] = {scene: [] for scene in scenes}
        for dataset_index, path in enumerate(dataset.files):
            scene = path_to_scene.get(Path(path).resolve())
            if scene is None:
                raise KeyError(f"dataset path is absent from scene map: {path}")
            indices[scene].append(dataset_index)
        if any(not scene_indices for scene_indices in indices.values()):
            raise ValueError("at least one selected scene has no dataset samples")
        evaluations[arm] = {}
        for role, (state, checkpoint_info) in checkpoint_states.items():
            trainer.model.load_state_dict(state, strict=True)
            trainer.model.eval()
            per_scene: Dict[str, Dict[str, float]] = {}
            with torch.no_grad():
                for scene_index, scene in enumerate(scenes, start=1):
                    metrics = trainer._run_loader(
                        _iter_scene_samples(dataset, indices[scene]),
                        train=False,
                    )
                    missing = [
                        name for name in ROLE_METRICS[role] if name not in metrics
                    ]
                    if missing:
                        raise KeyError(
                            f"{arm}/{role}/{scene} lacks metrics {missing}"
                        )
                    per_scene[scene] = {
                        name: float(metrics[name])
                        for name in ROLE_METRICS[role]
                    }
                    if scene_index % 5 == 0 or scene_index == len(scenes):
                        print(
                            f"arm {arm_index}/{len(ARM_ORDER)} {arm} "
                            f"role {role} scenes {scene_index}/{len(scenes)}",
                            flush=True,
                        )
            evaluations[arm][role] = {
                "checkpoint": dict(checkpoint_info),
                "per_scene": per_scene,
            }
        del dataset
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return evaluations


def _stable_seed(base_seed: int, *parts: str) -> int:
    payload = "\0".join(parts).encode("utf-8")
    return (int(base_seed) + int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")) % (
        2**63 - 1
    )


def _paired_bootstrap(
    first: Mapping[str, float],
    second: Mapping[str, float],
    scenes: Sequence[str],
    *,
    direction: str,
    repetitions: int,
    seed: int,
) -> Dict[str, Any]:
    sign = 1.0 if direction == "higher" else -1.0
    differences = torch.tensor(
        [
            sign * (float(first[scene]) - float(second[scene]))
            for scene in scenes
        ],
        dtype=torch.float64,
    )
    generator = torch.Generator().manual_seed(int(seed))
    indices = torch.randint(
        0,
        len(scenes),
        (int(repetitions), len(scenes)),
        generator=generator,
    )
    replicates = differences[indices].mean(dim=1)
    interval = torch.quantile(
        replicates,
        torch.tensor([0.025, 0.975], dtype=torch.float64),
    )
    return {
        "scene_count": len(scenes),
        "direction": direction,
        "oriented_delta_mean": float(differences.mean().item()),
        "ci95_low": float(interval[0].item()),
        "ci95_high": float(interval[1].item()),
        "positive_means": "first_arm_better",
        "bootstrap_repetitions": int(repetitions),
        "scene_oriented_deltas": {
            scene: float(value)
            for scene, value in zip(scenes, differences.tolist())
        },
    }


def build_comparisons(
    evaluations: Mapping[str, Any],
    panels: Mapping[str, Sequence[str]],
    *,
    repetitions: int,
    seed: int,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {}
    for panel_name, scenes in panels.items():
        report[panel_name] = {}
        for comparison_name, first_arm, second_arm in COMPARISONS:
            role_report: Dict[str, Any] = {}
            for role, metric_directions in ROLE_METRICS.items():
                metric_report = {}
                for metric, direction in metric_directions.items():
                    first = {
                        scene: evaluations[first_arm][role]["per_scene"][scene][
                            metric
                        ]
                        for scene in scenes
                    }
                    second = {
                        scene: evaluations[second_arm][role]["per_scene"][scene][
                            metric
                        ]
                        for scene in scenes
                    }
                    metric_report[metric] = _paired_bootstrap(
                        first,
                        second,
                        scenes,
                        direction=direction,
                        repetitions=int(repetitions),
                        seed=_stable_seed(
                            seed, panel_name, comparison_name, role, metric
                        ),
                    )
                role_report[role] = metric_report
            report[panel_name][comparison_name] = role_report
    return report


def _panel_summary(
    rows_by_scene: Mapping[str, Mapping[str, Any]], scenes: Sequence[str]
) -> Dict[str, float]:
    keys = (
        "environment_score",
        "coverage_rate",
        "frontier_count",
        "belief_astar_distance_m",
        "unknown_pocket_fraction",
        "semantic_known_support_ratio",
        "semantic_confidence",
        "semantic_class_entropy",
    )
    return {
        key: _mean([float(rows_by_scene[scene][key]) for scene in scenes])
        for key in keys
    }


def run(args: argparse.Namespace) -> Dict[str, Any]:
    dataset_dir = args.dataset_dir.expanduser().resolve()
    overlay_dir = args.overlay_dir.expanduser().resolve()
    config_dir = args.config_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    manifest_path = output_dir / "run_manifest.json"
    manifest: Dict[str, Any] = {
        "schema": SCHEMA,
        "status": "running",
        "started_at": _now(),
        "completed_at": None,
        "dataset_dir": str(dataset_dir),
        "overlay_dir": str(overlay_dir),
        "config_dir": str(config_dir),
        "heldout_start_index": int(args.heldout_start_index),
        "panel_size": int(args.panel_size),
        "environment_score_weights": dict(ENVIRONMENT_SCORE_WEIGHTS),
        "selection_uses_predictions_or_future_labels": False,
        "residual_logit_bound": args.residual_logit_bound,
        "geometry_base_hard_only": bool(args.geometry_base_hard_only),
        "scene_filter_report": (
            None
            if args.scene_filter_report is None
            else str(args.scene_filter_report.expanduser().resolve())
        ),
        "scene_filter_split": args.scene_filter_split,
        "device": str(args.device),
    }
    _write_json(manifest_path, manifest)
    try:
        rows, scene_paths = scan_observable_environments(
            dataset_dir,
            heldout_start_index=int(args.heldout_start_index),
        )
        if args.scene_filter_report is not None:
            filter_path = args.scene_filter_report.expanduser().resolve()
            filter_report = json.loads(filter_path.read_text(encoding="utf-8"))
            split = filter_report.get("split") or {}
            filter_key = f"{args.scene_filter_split}_scenes"
            allowed_scenes = set(str(scene) for scene in split.get(filter_key, ()))
            if not allowed_scenes:
                raise ValueError(
                    f"scene filter report contains no {filter_key}"
                )
            missing = sorted(allowed_scenes - set(scene_paths))
            if missing:
                raise ValueError(
                    f"scene filter contains scenes absent from dataset: {missing}"
                )
            scene_paths = {
                scene: paths
                for scene, paths in scene_paths.items()
                if scene in allowed_scenes
            }
            rows = [
                row for row in rows if str(row["scene"]) in allowed_scenes
            ]
        score_environments(rows)
        ranked = sorted(
            rows,
            key=lambda row: (-float(row["environment_score"]), row["scene"]),
        )
        panel_size = int(args.panel_size)
        if panel_size < 2 or 2 * panel_size > len(ranked):
            raise ValueError("panel_size must leave disjoint top and bottom panels")
        all_scenes = sorted(scene_paths)
        stress_scenes = [str(row["scene"]) for row in ranked[:panel_size]]
        benign_scenes = [str(row["scene"]) for row in ranked[-panel_size:]]
        panels = {
            "all_heldout": all_scenes,
            "observable_stress_top": stress_scenes,
            "observable_benign_bottom": benign_scenes,
        }
        rows_by_scene = {str(row["scene"]): row for row in rows}
        environment_report = {
            "selection_protocol": {
                "observable_fields_only": True,
                "uses_model_outputs": False,
                "uses_future_or_hidden_labels": False,
                "weights": dict(ENVIRONMENT_SCORE_WEIGHTS),
                "claim_boundary": (
                    "diagnostic environment stratum; full held-out panel remains "
                    "the generalization result"
                ),
            },
            "scene_count": len(rows),
            "sample_count": sum(len(paths) for paths in scene_paths.values()),
            "panels": {
                name: {
                    "scenes": list(scenes),
                    "summary": _panel_summary(rows_by_scene, scenes),
                }
                for name, scenes in panels.items()
            },
            "scenes": ranked,
        }
        _write_json(output_dir / "environment_panel.json", environment_report)
        print(
            "selected observable stress scenes: " + ", ".join(stress_scenes),
            flush=True,
        )

        config_paths = _materialize_arm_configs(
            config_dir,
            output_dir,
            residual_logit_bound=args.residual_logit_bound,
            geometry_base_hard_only=bool(args.geometry_base_hard_only),
        )
        checkpoint_paths = {
            "assignment": args.assignment_checkpoint.expanduser().resolve(),
            "prediction": args.prediction_checkpoint.expanduser().resolve(),
        }
        evaluations = evaluate_fixed_checkpoints(
            dataset_dir=dataset_dir,
            overlay_dir=overlay_dir,
            config_paths=config_paths,
            scene_paths=scene_paths,
            checkpoint_paths=checkpoint_paths,
            device=str(args.device),
        )
        comparisons = build_comparisons(
            evaluations,
            panels,
            repetitions=int(args.bootstrap_repetitions),
            seed=int(args.bootstrap_seed),
        )
        result = {
            "schema": SCHEMA,
            "status": "complete",
            "completed_at": _now(),
            "environment_panel": environment_report,
            "fixed_checkpoint_inference_interventions": True,
            "arm_order": list(ARM_ORDER),
            "config_sha256": {
                arm: _sha256(path) for arm, path in config_paths.items()
            },
            "evaluations": evaluations,
            "comparisons": comparisons,
            "bootstrap_seed": int(args.bootstrap_seed),
            "bootstrap_repetitions": int(args.bootstrap_repetitions),
            "residual_logit_bound": args.residual_logit_bound,
            "geometry_base_hard_only": bool(args.geometry_base_hard_only),
            "scene_filter": {
                "report": (
                    None
                    if args.scene_filter_report is None
                    else str(args.scene_filter_report.expanduser().resolve())
                ),
                "split": args.scene_filter_split,
            },
            "claim_boundary": (
                "offline fixed-snapshot evidence only; closed-loop exploration "
                "gain requires runnable scene assets"
            ),
        }
        result_path = output_dir / "world_evidence_environment_panel.json"
        _write_json(result_path, result)
        manifest.update(
            {
                "status": "complete",
                "completed_at": _now(),
                "scene_count": len(rows),
                "sample_count": sum(
                    len(paths) for paths in scene_paths.values()
                ),
                "result_path": str(result_path),
                "result_sha256": _sha256(result_path),
            }
        )
        _write_json(manifest_path, manifest)
        return result
    except Exception as exc:
        manifest.update(
            {
                "status": "failed",
                "completed_at": _now(),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        _write_json(manifest_path, manifest)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--overlay-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--assignment-checkpoint", type=Path, required=True)
    parser.add_argument("--prediction-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--heldout-start-index", type=int, default=400)
    parser.add_argument("--panel-size", type=int, default=20)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260725)
    parser.add_argument("--residual-logit-bound", type=float, default=None)
    parser.add_argument("--geometry-base-hard-only", action="store_true")
    parser.add_argument("--scene-filter-report", type=Path, default=None)
    parser.add_argument(
        "--scene-filter-split",
        choices=("calibration", "test"),
        default="test",
    )
    args = parser.parse_args()
    if args.residual_logit_bound is not None and (
        not math.isfinite(float(args.residual_logit_bound))
        or float(args.residual_logit_bound) <= 0.0
    ):
        parser.error("--residual-logit-bound must be finite and positive")
    os.environ.setdefault("TEACHER_DATASET_CACHE", "0")
    result = run(args)
    compact = {
        "status": result["status"],
        "claim_boundary": result["claim_boundary"],
        "output": str(args.output_dir.expanduser().resolve()),
    }
    print(json.dumps(compact, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
