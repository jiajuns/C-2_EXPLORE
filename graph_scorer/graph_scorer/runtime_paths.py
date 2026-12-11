"""Runtime directory helpers for dataset collection, training, and dashboards."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_runs_root() -> Path:
    return package_root() / "runs"


def default_samples_root() -> Path:
    return package_root() / "samples"


def default_models_root() -> Path:
    return package_root() / "models"


def make_run_name(prefix: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}"


@dataclass(frozen=True)
class RunPaths:
    run_name: str
    run_dir: Path
    samples_dir: Path
    metrics_dir: Path
    checkpoints_dir: Path
    dashboard_dir: Path
    models_dir: Path
    metadata_path: Path


def ensure_run_dirs(
    run_type: str,
    run_name: Optional[str] = None,
    root_dir: Optional[str] = None,
) -> RunPaths:
    name = run_name or make_run_name(run_type)
    if root_dir:
        run_dir = Path(root_dir) / run_type / name
    elif run_type == "collection":
        run_dir = default_samples_root() / name
    else:
        run_dir = default_runs_root() / run_type / name

    samples_dir = run_dir if run_type == "collection" else run_dir / "samples"
    metrics_dir = run_dir / "metrics"
    checkpoints_dir = run_dir / "checkpoints"
    dashboard_dir = run_dir / "dashboard"
    models_dir = default_models_root() / name

    for path in (run_dir, samples_dir, metrics_dir, checkpoints_dir, dashboard_dir, models_dir):
        path.mkdir(parents=True, exist_ok=True)

    metadata_path = run_dir / "run_metadata.json"
    return RunPaths(
        run_name=name,
        run_dir=run_dir,
        samples_dir=samples_dir,
        metrics_dir=metrics_dir,
        checkpoints_dir=checkpoints_dir,
        dashboard_dir=dashboard_dir,
        models_dir=models_dir,
        metadata_path=metadata_path,
    )


def write_run_metadata(metadata_path: Path, payload: Dict[str, Any]) -> None:
    metadata_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def update_run_metadata(metadata_path: Path, updates: Dict[str, Any]) -> Dict[str, Any]:
    current: Dict[str, Any] = {}
    if metadata_path.exists():
        try:
            current = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            current = {}
    current.update(updates)
    write_run_metadata(metadata_path, current)
    return current
