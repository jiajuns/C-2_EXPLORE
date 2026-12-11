"""Local HTTP dashboard for collection and training runs."""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

from graph_scorer.runtime_paths import default_models_root, default_runs_root, default_samples_root

SAMPLE_RE = re.compile(r"sample_(\d+)_step_(\d+)\.pt$")
SAVED_RE = re.compile(r"\[saved\]\s+sample=(\d+)\s+steps=(\d+)\s+total=(\d+)")
COVERAGE_CACHE: Dict[str, Dict[str, Any]] = {}
LIVE_EVENTS: Dict[str, List[Dict[str, Any]]] = {}


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_json_any(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return items


def _looks_like_run_dir(path: Path) -> bool:
    if (path / "run_metadata.json").exists() or (path / "manifest.json").exists():
        return True
    if (path / "metrics" / "training_metrics.jsonl").exists():
        return True
    return False


def _dedupe_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for event in events:
        key = (
            event.get("event_type"),
            event.get("episodes_completed"),
            event.get("samples_saved"),
            event.get("epoch"),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(event)
    return deduped


def _dedupe_training_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    latest_by_epoch: Dict[int, Dict[str, Any]] = {}
    passthrough: List[Dict[str, Any]] = []
    for event in events:
        if event.get("event_type") != "training_epoch" or event.get("epoch") is None:
            passthrough.append(event)
            continue
        latest_by_epoch[int(event["epoch"])] = event
    return [*passthrough, *[latest_by_epoch[epoch] for epoch in sorted(latest_by_epoch)]]


def _dedupe_episode_stats(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    latest_by_episode: Dict[int, Dict[str, Any]] = {}
    passthrough: List[Dict[str, Any]] = []
    for event in events:
        if event.get("event_type") != "episode_stats" or event.get("episode_index") is None:
            passthrough.append(event)
            continue
        latest_by_episode[int(event["episode_index"])] = event
    return [*passthrough, *[latest_by_episode[idx] for idx in sorted(latest_by_episode)]]


def _expected_step_target(manifest: Dict[str, Any]) -> int | None:
    args = manifest.get("args") or {}
    episode_steps = args.get("episode_steps")
    if episode_steps is None:
        return None
    if args.get("scene_sampling") == "sequential":
        scene_list = args.get("scene_list")
        samples_per_scene = int(args.get("samples_per_scene") or 1)
        if not scene_list:
            return None
        try:
            with Path(scene_list).open("r", encoding="utf-8") as f:
                scene_count = sum(1 for line in f if line.strip())
        except OSError:
            return None
        return scene_count * samples_per_scene * int(episode_steps)
    samples = args.get("samples")
    return int(samples) * int(episode_steps) if samples is not None else None


def _expected_episode_target(manifest: Dict[str, Any]) -> int | None:
    args = manifest.get("args") or {}
    if args.get("scene_sampling") == "sequential":
        scene_list = args.get("scene_list")
        samples_per_scene = int(args.get("samples_per_scene") or 1)
        if not scene_list:
            return None
        try:
            with Path(scene_list).open("r", encoding="utf-8") as f:
                scene_count = sum(1 for line in f if line.strip())
        except OSError:
            return None
        return scene_count * samples_per_scene
    samples = args.get("samples")
    return int(samples) if samples is not None else None


def _episode_target_from_metadata(metadata: Dict[str, Any], manifest: Dict[str, Any]) -> int | None:
    manifest_target = _expected_episode_target(manifest)
    if manifest_target is not None:
        return int(manifest_target)
    samples_target = metadata.get("samples_target")
    if samples_target is not None:
        try:
            return int(samples_target)
        except (TypeError, ValueError):
            return None
    return None


def _history_rows_to_training_events(rows: Any) -> List[Dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    events: List[Dict[str, Any]] = []
    epochs_total = len(rows)
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        train_losses = row.get("train")
        if not isinstance(train_losses, dict):
            continue
        event: Dict[str, Any] = {
            "event_type": "training_epoch",
            "epoch": int(row.get("epoch", idx + 1) or (idx + 1)),
            "epochs_total": int(row.get("epochs_total", epochs_total) or epochs_total),
            "losses": dict(train_losses),
        }
        val_losses = row.get("val")
        if isinstance(val_losses, dict):
            event["val_losses"] = dict(val_losses)
        events.append(event)
    return events


def _parse_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _infer_missing_episodes(
    episode_ids: set[int],
    episode_target: int | None,
    completed_hint: int | None,
) -> List[int]:
    if not episode_ids or episode_target is None or completed_hint is None:
        return []
    max_seen = max(episode_ids)
    if completed_hint != max_seen + 1:
        return []
    upper_bound = min(int(episode_target), completed_hint)
    return [idx for idx in range(upper_bound) if idx not in episode_ids]


def _sibling_log_path(run_dir: Path) -> Path:
    return run_dir.parent / f"{run_dir.name}.log"


def _final_step_files(sample_files: List[Path]) -> List[Path]:
    latest: Dict[int, tuple[int, Path]] = {}
    for path in sample_files:
        match = SAMPLE_RE.match(path.name)
        if not match:
            continue
        sample_idx = int(match.group(1))
        step_idx = int(match.group(2))
        if sample_idx not in latest or step_idx > latest[sample_idx][0]:
            latest[sample_idx] = (step_idx, path)
    return [item[1] for _, item in sorted(latest.items())]


def _episode_count_from_samples(sample_files: List[Path]) -> int:
    sample_ids: set[int] = set()
    for path in sample_files:
        match = SAMPLE_RE.match(path.name)
        if match:
            sample_ids.add(int(match.group(1)))
    return len(sample_ids)


def _episode_ids_from_samples(sample_files: List[Path]) -> set[int]:
    sample_ids: set[int] = set()
    for path in sample_files:
        match = SAMPLE_RE.match(path.name)
        if match:
            sample_ids.add(int(match.group(1)))
    return sample_ids


def _episode_ids_from_stats(events: List[Dict[str, Any]]) -> set[int]:
    episode_ids: set[int] = set()
    for event in events:
        if event.get("event_type") != "episode_stats" or event.get("episode_index") is None:
            continue
        episode_ids.add(int(event["episode_index"]))
    return episode_ids


def _coverage_series_from_samples(run_dir: Path, sample_files: List[Path]) -> List[float]:
    final_files = _final_step_files(sample_files)
    latest_mtime = max((path.stat().st_mtime for path in final_files), default=0.0)
    cache_key = str(run_dir.resolve())
    cached = COVERAGE_CACHE.get(cache_key)
    if cached and cached.get("file_count") == len(final_files) and cached.get("latest_mtime") == latest_mtime:
        return list(cached.get("series") or [])

    try:
        import torch
    except Exception:
        return []

    values: List[float] = []
    scenes: set[str] = set()
    running = 0.0
    for path in final_files:
        try:
            sample = torch.load(path, map_location="cpu", weights_only=False)
            scene = sample.get("meta", {}).get("scene")
            if scene:
                scenes.add(str(scene))
            graph_data = sample.get("graph_data")
            global_attr = getattr(graph_data, "global_attr", None)
            if global_attr is None or len(global_attr) == 0:
                value = float(sample.get("meta", {}).get("coverage_rate", 0.0))
            else:
                value = float(global_attr[0].item())
        except Exception:
            value = 0.0
        running += value
        values.append(running / len(values + [value]))

    COVERAGE_CACHE[cache_key] = {
        "file_count": len(final_files),
        "latest_mtime": latest_mtime,
        "series": values,
        "scenes": sorted(scenes),
    }
    return values


def _cached_scene_count(run_dir: Path) -> int:
    cached = COVERAGE_CACHE.get(str(run_dir.resolve())) or {}
    return len(cached.get("scenes") or [])


def _short_scene_name(scene: Any) -> str | None:
    if not scene:
        return None
    scene_path = Path(str(scene))
    if scene_path.name == "map.yaml":
        return scene_path.parent.name
    return scene_path.stem or scene_path.name


def _sample_dir_for_run(run_dir: Path, metadata: Dict[str, Any] | None = None) -> Path:
    metadata = metadata or {}
    run_type = metadata.get("run_type")
    if run_type != "training":
        dataset_dir = metadata.get("dataset_dir")
        if isinstance(dataset_dir, str) and dataset_dir.strip():
            return Path(dataset_dir)
    sample_dir = run_dir / "samples"
    if sample_dir.exists() and any(sample_dir.glob("*.pt")):
        return sample_dir
    return run_dir


def _episode_scene_from_sample(sample_dir: Path, episode_index: int) -> tuple[str | None, str | None]:
    files = sorted(sample_dir.glob(f"sample_{episode_index:06d}_step_*.pt"))
    if not files:
        return None, None
    try:
        import torch

        sample = torch.load(files[0], map_location="cpu", weights_only=False)
        scene = (sample.get("meta") or {}).get("scene")
    except Exception:
        return None, None
    return (str(scene), _short_scene_name(scene)) if scene else (None, None)
def _derive_collection_events(
    run_dir: Path,
    sample_files: List[Path],
    manifest: Dict[str, Any],
    coverage_series: List[float] | None = None,
) -> List[Dict[str, Any]]:
    log_path = _sibling_log_path(run_dir)
    events: List[Dict[str, Any]] = []
    completed = 0
    coverage_series = coverage_series or []
    if log_path.exists():
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                match = SAVED_RE.search(line)
                if not match:
                    continue
                completed += 1
                steps = int(match.group(2))
                total = int(match.group(3))
                coverage = coverage_series[min(completed - 1, len(coverage_series) - 1)] if coverage_series else None
                events.append(
                    {
                        "event_type": "collection_progress",
                        "episodes_completed": completed,
                        "samples_saved": total,
                        "latest_episode_steps": steps,
                        "mean_final_coverage": coverage,
                    }
                )
    if events:
        return events
    sample_count = len(sample_files)
    if sample_count:
        target_episodes = _expected_episode_target(manifest)
        episode_steps = int((manifest.get("args") or {}).get("episode_steps") or 1)
        episodes = min(target_episodes or sample_count, max(1, sample_count // max(episode_steps, 1)))
        coverage = coverage_series[min(episodes, len(coverage_series)) - 1] if coverage_series else None
        return [
            {
                "event_type": "collection_progress",
                "episodes_completed": episodes,
                "samples_saved": sample_count,
                "mean_final_coverage": coverage,
            }
        ]
    return []


def _resolve_run_dirs(run_dirs: List[Path], watch_globs: List[str]) -> List[Path]:
    resolved: List[Path] = []
    seen: set[str] = set()
    for run_dir in run_dirs:
        key = str(run_dir.resolve())
        if key not in seen:
            resolved.append(run_dir)
            seen.add(key)
    for pattern in watch_globs:
        for match in sorted(glob.glob(pattern)):
            path = Path(match)
            if not path.is_dir():
                continue
            if not _looks_like_run_dir(path):
                continue
            key = str(path.resolve())
            if key not in seen:
                resolved.append(path)
                seen.add(key)
    for key in sorted(LIVE_EVENTS):
        if key not in seen:
            resolved.append(Path(key))
            seen.add(key)
    return sorted(resolved, key=_run_sort_mtime, reverse=True)


def _run_sort_mtime(run_dir: Path) -> float:
    candidates = [run_dir / "run_metadata.json", run_dir / "manifest.json", run_dir / "metrics"]
    mtimes: List[float] = []
    for path in candidates:
        try:
            if path.exists():
                mtimes.append(path.stat().st_mtime)
        except OSError:
            pass
    for pattern in ("*.pt", "samples/*.pt", "metrics/*.jsonl"):
        try:
            mtimes.extend(path.stat().st_mtime for path in run_dir.glob(pattern))
        except OSError:
            pass
    try:
        mtimes.append(run_dir.stat().st_mtime)
    except OSError:
        pass
    return max(mtimes, default=0.0)


def _normalize_run_key(path: str | Path) -> str:
    return str(Path(path).resolve())


def _make_handler(run_dirs: List[Path], watch_globs: List[str]):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(_json_safe(payload), ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/event":
                self._send_json({"error": "not found"}, status=404)
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                run_dir = payload.get("run_dir")
                event = payload.get("event")
                if not run_dir or not isinstance(event, dict):
                    self._send_json({"error": "run_dir and event are required"}, status=400)
                    return
                key = _normalize_run_key(str(run_dir))
                events = LIVE_EVENTS.setdefault(key, [])
                events.append(event)
                if len(events) > 10000:
                    del events[:-10000]
                self._send_json({"ok": True})
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_html(_dashboard_html())
                return
            if parsed.path == "/api/summary":
                self._send_json(_build_multi_summary(_resolve_run_dirs(run_dirs, watch_globs)))
                return
            if parsed.path == "/api/episode":
                params = parse_qs(parsed.query)
                run_idx = int(params.get("run", ["0"])[0])
                episode = int(params.get("episode", ["-1"])[0])
                current_dirs = _resolve_run_dirs(run_dirs, watch_globs)
                if run_idx < 0 or run_idx >= len(current_dirs):
                    self._send_json({"error": "invalid run index"}, status=400)
                    return
                self._send_json(_build_episode(current_dirs[run_idx], episode))
                return
            self._send_json({"error": "not found"}, status=404)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def _build_multi_summary(run_dirs: List[Path]) -> Dict[str, Any]:
    runs = []
    for idx, run_dir in enumerate(run_dirs):
        summary = _build_summary(run_dir)
        summary["run_index"] = idx
        summary["run_dir"] = str(run_dir)
        runs.append(summary)
    primary = runs[0] if runs else {}
    return {
        **primary,
        "runs": runs,
        "multi_run": len(runs) > 1,
    }


def _build_summary(run_dir: Path) -> Dict[str, Any]:
    metadata = _read_json(run_dir / "run_metadata.json")
    manifest = _read_json(run_dir / "manifest.json")
    history_json = _read_json_any(run_dir / "metrics" / "teacher_train_history.json")
    collection_events = _read_jsonl(run_dir / "metrics" / "collection_metrics.jsonl")
    episode_stats = _dedupe_episode_stats(_read_jsonl(run_dir / "metrics" / "episode_stats.jsonl"))
    training_events = _read_jsonl(run_dir / "metrics" / "training_metrics.jsonl")
    if not training_events:
        training_events = _history_rows_to_training_events(history_json)
    live_events = LIVE_EVENTS.get(_normalize_run_key(run_dir), [])
    if live_events:
        collection_events = _dedupe_events([
            *collection_events,
            *[event for event in live_events if event.get("event_type") == "collection_progress"],
        ])
        episode_stats = _dedupe_episode_stats([
            *episode_stats,
            *[event for event in live_events if event.get("event_type") == "episode_stats"],
        ])
        training_events = _dedupe_training_events([
            *training_events,
            *[event for event in live_events if event.get("event_type") == "training_epoch"],
        ])
    status_events = [event for event in live_events if event.get("event_type") == "run_status"]
    if status_events:
        latest_status = status_events[-1]
        if latest_status.get("status"):
            metadata["status"] = latest_status.get("status")
        if latest_status.get("status_message"):
            metadata["status_message"] = latest_status.get("status_message")
    training_events = _dedupe_training_events(training_events)
    dataset_dir = metadata.get("dataset_dir")
    if not episode_stats and metadata.get("run_type") != "training" and isinstance(dataset_dir, str) and dataset_dir.strip():
        episode_stats = _dedupe_episode_stats(_read_jsonl(Path(dataset_dir) / "metrics" / "episode_stats.jsonl"))
    sample_dir = _sample_dir_for_run(run_dir, metadata)
    sample_files = sorted(sample_dir.glob("*.pt"))
    coverage_series = _coverage_series_from_samples(run_dir, sample_files)
    if metadata.get("run_type") != "training":
        if not collection_events:
            collection_events = _derive_collection_events(run_dir, sample_files, manifest, coverage_series)
        elif coverage_series and all(float(item.get("mean_final_coverage") or 0.0) == 0.0 for item in collection_events):
            for idx, item in enumerate(collection_events):
                item["mean_final_coverage"] = coverage_series[min(idx, len(coverage_series) - 1)]
    model_dirs: List[Path] = []
    model_dir = metadata.get("model_dir")
    if isinstance(model_dir, str) and model_dir.strip():
        model_dirs.append(Path(model_dir))
    model_dirs.append(default_models_root() / run_dir.name)
    model_dirs.append(run_dir / "checkpoints")
    checkpoint_files: List[Path] = []
    seen_model_files: set[str] = set()
    for candidate_dir in model_dirs:
        if not candidate_dir.exists():
            continue
        for path in sorted(candidate_dir.glob("*.pt")):
            key = str(path.resolve())
            if key in seen_model_files:
                continue
            seen_model_files.add(key)
            checkpoint_files.append(path)
    run_state = str(metadata.get("status") or "idle")
    if run_state == "idle":
        if training_events:
            run_state = "training"
        elif collection_events or sample_files:
            run_state = "collecting"
    episode_target = _episode_target_from_metadata(metadata, manifest)
    step_target = _expected_step_target(manifest)
    scene_list = metadata.get("scene_list")
    scene_target = len(scene_list) if isinstance(scene_list, list) else None
    stats_episode_ids = _episode_ids_from_stats(episode_stats)
    sample_episode_ids = _episode_ids_from_samples(sample_files)
    stats_completed = len(stats_episode_ids)
    metrics_completed = max(
        (_parse_int(event.get("episodes_completed")) or 0 for event in collection_events),
        default=0,
    )
    metadata_completed = _parse_int(metadata.get("episodes_completed"))
    explicit_completed_candidates = [value for value in (metadata_completed, stats_completed, metrics_completed) if value is not None]
    episodes_completed = max(explicit_completed_candidates, default=len(sample_episode_ids))
    missing_episodes = _infer_missing_episodes(stats_episode_ids, episode_target, metadata_completed or metrics_completed)
    if episodes_completed and (not collection_events or int(collection_events[-1].get("episodes_completed", 0)) < episodes_completed):
        last = dict(collection_events[-1]) if collection_events else {"event_type": "collection_progress"}
        coverage = coverage_series[min(episodes_completed - 1, len(coverage_series) - 1)] if coverage_series else last.get("mean_final_coverage")
        stats_coverage = next(
            (
                item.get("final_coverage")
                for item in reversed(episode_stats)
                if item.get("final_coverage") is not None
            ),
            None,
        ) if stats_completed else None
        if stats_coverage is not None and (not coverage_series or all(float(value or 0.0) == 0.0 for value in coverage_series)):
            coverage = stats_coverage
        last.update(
            {
                "event_type": "collection_progress",
                "episodes_completed": episodes_completed,
                "samples_saved": len(sample_files),
                "mean_final_coverage": coverage,
            }
        )
        collection_events.append(last)
    event_samples_saved = max(
        (_parse_int(event.get("samples_saved")) or 0 for event in collection_events),
        default=0,
    )
    samples_saved = max(len(sample_files), event_samples_saved)
    scenes_completed = _cached_scene_count(run_dir)
    if metadata.get("run_type") == "collection":
        if episode_target is not None and episodes_completed >= int(episode_target):
            run_state = "complete"
        elif episodes_completed > 0 or sample_files or collection_events:
            run_state = "collecting"
        elif episode_target is not None:
            run_state = "queued"
    return {
        "metadata": {**(manifest.get("args") or {}), **metadata},
        "manifest": manifest,
        "step_target": step_target,
        "episode_target": episode_target,
        "scene_target": scene_target,
        "collection_progress": {
            "episodes_completed": episodes_completed,
            "episodes_remaining": max(int(episode_target) - episodes_completed, 0) if episode_target is not None else None,
            "missing_episodes": missing_episodes,
            "scenes_completed": scenes_completed,
            "scenes_remaining": max(int(scene_target) - scenes_completed, 0) if scene_target is not None else None,
            "samples_saved": samples_saved,
        },
        "run_state": run_state,
        "sample_count": samples_saved,
        "checkpoint_count": len(checkpoint_files),
        "latest_checkpoint": str(checkpoint_files[-1].name) if checkpoint_files else None,
        "history_points": len(history_json) if isinstance(history_json, list) else 0,
        "collection_events": collection_events,
        "collection_episode_stats": episode_stats,
        "training_events": training_events,
    }


def _build_episode(run_dir: Path, episode_index: int) -> Dict[str, Any]:
    metadata = _read_json(run_dir / "run_metadata.json")
    sample_dir = _sample_dir_for_run(run_dir, metadata)
    stats_path = sample_dir / "metrics" / "episode_stats.jsonl"
    events = _dedupe_episode_stats(_read_jsonl(stats_path))
    for item in events:
        if int(item.get("episode_index", -1)) == episode_index:
            result = dict(item)
            if not result.get("scene"):
                scene, scene_name = _episode_scene_from_sample(sample_dir, episode_index)
                if scene:
                    result["scene"] = scene
                if scene_name:
                    result["scene_name"] = scene_name
            return result
    scene, scene_name = _episode_scene_from_sample(sample_dir, episode_index)
    return {"episode_index": episode_index, "found": False, "scene": scene, "scene_name": scene_name}


def _dashboard_html() -> str:
    return """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>graph_scorer dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      font-family: sans-serif;
      margin: 0;
      background: #f6f1e8;
      color: #1f1f1f;
      height: 100vh;
      overflow: hidden;
      display: grid;
      grid-template-rows: auto minmax(240px, 34vh) minmax(0, 1fr);
      gap: 10px;
      padding: 12px;
    }
    h1 { margin: 0; font-size: 22px; line-height: 1.15; }
    .row { display: grid; gap: 10px; min-height: 0; }
    .top-row { grid-template-columns: minmax(0, 1.2fr) minmax(300px, 0.8fr); min-height: 0; }
    .chart-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .chart-row.collection-only { grid-template-columns: 1fr; }
    .card {
      background: white;
      padding: 10px;
      border-radius: 10px;
      box-shadow: 0 4px 18px rgba(0,0,0,0.08);
      min-height: 0;
      overflow: hidden;
    }
    .top-row > .card {
      overflow: auto;
    }
    .run-panel {
      display: grid;
      grid-template-rows: minmax(0, 1fr) auto auto;
      gap: 8px;
      overflow: hidden;
    }
    #runsTable {
      min-height: 0;
      overflow: auto;
    }
    .chart-card { position: relative; }
    .chart-card canvas { width: 100% !important; height: 100% !important; }
    .empty { height: 100%; display: none; align-items: center; justify-content: center; color: #6c6258; font-size: 15px; text-align: center; }
    .pill { display: inline-block; padding: 3px 8px; border-radius: 999px; background: #e9dcc7; margin-right: 6px; margin-bottom: 6px; font-size: 13px; }
    .meta-grid { display: grid; grid-template-columns: repeat(3, minmax(120px, 1fr)); gap: 8px; font-size: 12px; }
    .runs-table { width: 100%; border-collapse: collapse; font-size: 12px; }
    .runs-table th, .runs-table td { padding: 5px 6px; border-bottom: 1px solid #eee4d6; text-align: left; white-space: nowrap; }
    .runs-table tr { cursor: pointer; }
    .runs-table tr.selected { background: #f1e3cf; }
    .runs-table .path-cell { max-width: 360px; overflow: hidden; text-overflow: ellipsis; }
    pre { white-space: pre-wrap; max-height: 74px; overflow: auto; margin: 8px 0 0; font-size: 12px; }
    input { width: 80px; }
    @media (max-width: 1000px) {
      body {
        overflow: auto;
        height: auto;
        min-height: 100vh;
        grid-template-rows: auto auto auto;
      }
      .top-row, .chart-row { grid-template-columns: 1fr; }
      .top-row { max-height: none; }
      .top-row > .card { overflow: visible; }
      .run-panel { grid-template-rows: auto auto auto; }
      #runsTable { overflow: visible; }
      .chart-card { height: 42vh; min-height: 320px; }
    }
  </style>
</head>
<body>
  <h1>graph_scorer dashboard</h1>
  <div class="row top-row">
    <div class="card half">
      <div id="summaryPills"></div>
      <div id="meta" class="meta-grid"></div>
    </div>
    <div class="card half run-panel">
      <div id="runsTable"></div>
      <label>Episode index <input id="episodeInput" type="number" min="0" value="0"></label>
      <button onclick="loadEpisode()">Load episode</button>
      <pre id="episodeStats"></pre>
    </div>
  </div>
  <div class="row chart-row">
    <div class="card wide chart-card"><canvas id="coverageChart"></canvas><div id="coverageEmpty" class="empty"></div></div>
    <div class="card wide chart-card"><canvas id="lossChart"></canvas><div id="lossEmpty" class="empty"></div></div>
  </div>
  <script>
    let coverageChart = null;
    let lossChart = null;
    let currentSummary = null;
    let selectedRun = 0;
    let selectedRunDir = null;
    async function fetchSummary() {
      const res = await fetch('/api/summary');
      const data = await res.json();
      currentSummary = data;
      const runs = data.runs || [data];
      if (selectedRunDir) {
        const idx = runs.findIndex(run => run.run_dir === selectedRunDir);
        if (idx >= 0) selectedRun = idx;
      }
      if (selectedRun >= runs.length) selectedRun = 0;
      renderRuns(runs);
      const selected = runs[selectedRun] || data;
      selectedRunDir = selected.run_dir || selectedRunDir;
      renderMeta(selected);
      renderCoverage(selected);
      renderLoss(selected.training_events || [], selected);
    }
    function finiteNumbers(values) {
      return (values || []).filter(v => typeof v === 'number' && Number.isFinite(v));
    }
    function shortName(path) {
      if (!path) return '-';
      return String(path).split('/').filter(Boolean).pop();
    }
    function renderRuns(runs) {
      if (!runs.length) {
        document.getElementById('runsTable').innerHTML = '';
        return;
      }
      document.getElementById('runsTable').innerHTML = `
        <table class="runs-table">
          <thead><tr><th>run</th><th>state</th><th>episodes</th><th>scenes</th><th>.pt</th></tr></thead>
          <tbody>
            ${runs.map((run, idx) => {
              const progress = run.collection_progress || {};
              return `<tr class="${idx === selectedRun ? 'selected' : ''}" onclick="selectRun(${idx})">
                <td class="path-cell" title="${run.run_dir || ''}">${shortName(run.run_dir || (run.metadata || {}).run_dir)}</td>
                <td>${run.run_state || '-'}</td>
                <td>${progress.episodes_completed ?? 0}/${run.episode_target ?? '-'}</td>
                <td>${progress.scenes_completed ?? 0}/${run.scene_target ?? '-'}</td>
                <td>${progress.samples_saved ?? run.sample_count ?? 0}</td>
              </tr>`;
            }).join('')}
          </tbody>
        </table>`;
    }
    function selectRun(idx) {
      selectedRun = idx;
      document.getElementById('episodeStats').innerText = '';
      if (currentSummary) {
        const runs = currentSummary.runs || [currentSummary];
        selectedRunDir = (runs[selectedRun] || {}).run_dir || null;
        renderRuns(runs);
        const selected = runs[selectedRun] || currentSummary;
        renderMeta(selected);
        renderCoverage(selected);
        renderLoss(selected.training_events || [], selected);
      }
    }
    function renderMeta(data) {
      const meta = data.metadata || {};
      const progress = data.collection_progress || {};
      const isCollection = meta.run_type === 'collection' || (data.collection_events || []).length > 0;
      if (isCollection) {
        document.getElementById('summaryPills').innerHTML = [
          `<span class="pill">state: ${data.run_state || 'unknown'}</span>`,
          `<span class="pill">episodes: ${progress.episodes_completed ?? 0}/${data.episode_target ?? 'unknown'}</span>`,
          `<span class="pill">remaining episodes: ${progress.episodes_remaining ?? 'unknown'}</span>`,
          `<span class="pill">missing episodes: ${(progress.missing_episodes || []).join(',') || '-'}</span>`,
          `<span class="pill">scenes: ${progress.scenes_completed ?? 0}/${data.scene_target ?? 'unknown'}</span>`,
          `<span class="pill">remaining scenes: ${progress.scenes_remaining ?? 'unknown'}</span>`,
          `<span class="pill">saved .pt: ${progress.samples_saved ?? data.sample_count ?? 0}</span>`
        ].join('');
        document.getElementById('meta').innerHTML = [
          ['run_type', meta.run_type],
          ['run_dir', meta.run_dir || meta.output_dir],
          ['workers', meta.workers],
          ['robots', meta.robots],
          ['episode_target', data.episode_target],
          ['scene_target', data.scene_target]
        ].map(([k,v]) => `<div><strong>${k}</strong><br>${v == null ? '-' : v}</div>`).join('');
        return;
      }
      document.getElementById('summaryPills').innerHTML = [
        `<span class="pill">state: ${data.run_state || 'unknown'}</span>`,
        `<span class="pill">samples: ${data.sample_count || 0}</span>`,
        `<span class="pill">checkpoints: ${data.checkpoint_count || 0}</span>`,
        `<span class="pill">history points: ${data.history_points || 0}</span>`
      ].join('');
      document.getElementById('meta').innerHTML = [
        ['run_type', meta.run_type],
        ['run_dir', meta.run_dir || meta.output_dir],
        ['scene_sampling', meta.scene_sampling],
        ['step_target', data.step_target],
        ['episode_target', data.episode_target],
        ['robots', meta.robots],
        ['latest_checkpoint', data.latest_checkpoint]
      ].map(([k,v]) => `<div><strong>${k}</strong><br>${v == null ? '-' : v}</div>`).join('');
    }
    function renderCoverage(data) {
      const filtered = (data.collection_episode_stats || []).filter(x => x.event_type === 'episode_stats');
      const canvas = document.getElementById('coverageChart');
      const empty = document.getElementById('coverageEmpty');
      if (!filtered.length) {
        if (coverageChart) coverageChart.destroy();
        canvas.style.display = 'none';
        empty.style.display = 'flex';
        empty.textContent = 'No collection episode stats found for this run.';
        return;
      }
      canvas.style.display = 'block';
      empty.style.display = 'none';
      const labels = filtered.map(x => x.episode_index);
      const completionSteps = filtered.map(x => x.completion_steps == null ? null : x.completion_steps);
      const selectedPairs = filtered.map(x => {
        if (x.selected_pairs != null) return x.selected_pairs;
        if (x.samples_saved != null) return x.samples_saved;
        if (x.sample_count != null) return x.sample_count;
        return null;
      });
      const coverage = filtered.map(x => x.final_coverage == null ? null : x.final_coverage);
      const ctx = document.getElementById('coverageChart');
      const datasets = [
        { label: 'episode completion steps', data: completionSteps, borderColor: '#007a78', backgroundColor: 'rgba(0,122,120,0.1)', yAxisID: 'y', tension: 0.2 },
        { label: 'selected samples', data: selectedPairs, borderColor: '#c65d00', backgroundColor: 'rgba(198,93,0,0.1)', yAxisID: 'y1', tension: 0.2 },
        { label: 'final coverage', data: coverage, borderColor: '#4b5bdc', backgroundColor: 'rgba(75,91,220,0.1)', yAxisID: 'y2', tension: 0.2 }
      ];
      if (coverageChart) {
        coverageChart.data.labels = labels;
        coverageChart.data.datasets.forEach((dataset, idx) => {
          dataset.data = datasets[idx].data;
        });
        coverageChart.update('none');
      } else {
        coverageChart = new Chart(ctx, {
          type: 'line',
          data: { labels, datasets },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            transitions: { active: { animation: false }, resize: { animation: false }, show: { animation: false }, hide: { animation: false } },
            layout: { padding: { bottom: 8 } },
            scales: {
              x: { ticks: { maxRotation: 0, autoSkip: true } },
              y: { beginAtZero: true, title: { display: true, text: 'steps' } },
              y1: { beginAtZero: true, position: 'right', grid: { drawOnChartArea: false }, title: { display: true, text: 'samples' } },
              y2: { beginAtZero: true, max: 1, position: 'right', grid: { drawOnChartArea: false }, title: { display: true, text: 'coverage' } }
            }
          }
        });
      }
    }
    function renderLoss(events, data) {
      const meta = data.metadata || {};
      const isCollection = meta.run_type === 'collection' || (data.collection_events || []).length > 0;
      const card = document.getElementById('lossChart').parentElement;
      const chartRow = card.parentElement;
      if (isCollection && !events.length) {
        if (lossChart) lossChart.destroy();
        card.style.display = 'none';
        chartRow.classList.add('collection-only');
        return;
      }
      card.style.display = 'block';
      chartRow.classList.remove('collection-only');
      const filtered = events.filter(x => x.event_type === 'training_epoch');
      const canvas = document.getElementById('lossChart');
      const empty = document.getElementById('lossEmpty');
      if (!filtered.length) {
        if (lossChart) lossChart.destroy();
        canvas.style.display = 'none';
        empty.style.display = 'flex';
        empty.textContent = 'No training metrics for this run yet.';
        return;
      }
      canvas.style.display = 'block';
      empty.style.display = 'none';
      const labels = filtered.map(x => x.epoch);
      const preferredOrder = [
        'total',
        'rule_score_kl',
        'score_kl',
        'score_ce',
        'event',
        'opportunity',
        'valid',
        'energy',
        'compute',
        'comm',
        'comm_risk',
        'aux_total',
        'aux_event',
        'aux_opportunity',
        'aux_valid',
        'aux_energy',
        'aux_compute',
        'aux_comm',
      ];
      const discovered = Array.from(new Set(filtered.flatMap(x => Object.keys({ ...(x.losses || {}), ...(x.val_losses || {}) }))));
      const keys = [
        ...preferredOrder.filter(key => discovered.includes(key)),
        ...discovered.filter(key => !preferredOrder.includes(key)),
      ];
      const colors = ['#004e89','#1a936f','#c05746','#a23b72','#227c9d','#5c8001','#6c757d','#ff7f11','#7b2cbf','#d62828','#3a86ff','#6a4c93','#1982c4','#8ac926','#ffca3a','#ff595e','#577590'];
      const seriesSpecs = keys.flatMap(key => {
        const trainSeries = filtered.map(x => {
          const value = (x.losses || {})[key];
          return Number.isFinite(value) ? value : null;
        });
        const valSeries = filtered.map(x => {
          const value = (x.val_losses || {})[key];
          return Number.isFinite(value) ? value : null;
        });
        const specs = [];
        if (finiteNumbers(trainSeries).length) specs.push({ key, split: 'train', label: key, data: trainSeries });
        if (finiteNumbers(valSeries).length) specs.push({ key, split: 'val', label: `val/${key}`, data: valSeries });
        return specs;
      });
      const zoomSeries = seriesSpecs.filter(spec => {
        const values = finiteNumbers(spec.data);
        return values.length > 0 && values.some(v => v > 0) && Math.max(...values) <= 1.0;
      });
      const zoomMax = zoomSeries.length
        ? Math.max(0.1, ...zoomSeries.map(spec => {
            const values = finiteNumbers(spec.data);
            return (values.length ? Math.max(...values) : 0.0) * 1.15;
          }))
        : 1.0;
      const datasets = seriesSpecs.map((spec, idx) => ({
        label: spec.label,
        data: spec.data,
        borderColor: colors[idx % colors.length],
        backgroundColor: 'transparent',
        tension: 0.2,
        yAxisID: zoomSeries.includes(spec) ? 'yZoom' : 'y',
        borderWidth: zoomSeries.includes(spec) ? 2.6 : 1.8,
        pointRadius: zoomSeries.includes(spec) ? 2.2 : 1.4,
        borderDash: spec.split === 'val' ? [6, 4] : [],
      }));
      const ctx = document.getElementById('lossChart');
      const options = {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        transitions: { active: { animation: false }, resize: { animation: false }, show: { animation: false }, hide: { animation: false } },
        layout: { padding: { bottom: 8 } },
        scales: {
          x: { ticks: { maxRotation: 0, autoSkip: true } },
          y: {
            type: 'linear',
            position: 'left',
            title: { display: true, text: 'full range' }
          },
          yZoom: {
            type: 'linear',
            position: 'right',
            min: 0,
            max: zoomMax,
            grid: { drawOnChartArea: false },
            title: { display: zoomSeries.length > 0, text: 'zoomed 0-1 range' },
            ticks: { stepSize: zoomMax <= 0.25 ? 0.05 : zoomMax <= 0.5 ? 0.1 : 0.2 }
          }
        }
      };
      if (lossChart) {
        lossChart.data.labels = labels;
        lossChart.data.datasets = datasets;
        lossChart.options = options;
        lossChart.update('none');
      } else {
        lossChart = new Chart(ctx, {
          type: 'line',
          data: { labels, datasets },
          options,
        });
      }
    }
    async function loadEpisode() {
      const idx = document.getElementById('episodeInput').value;
      const res = await fetch('/api/episode?run=' + encodeURIComponent(selectedRun) + '&episode=' + encodeURIComponent(idx));
      const data = await res.json();
      document.getElementById('episodeStats').innerText = JSON.stringify(data, null, 2);
    }
    fetchSummary();
    setInterval(fetchSummary, 1000);
  </script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", action="append", default=[])
    parser.add_argument("--run-dirs", nargs="+", default=[])
    parser.add_argument("--watch-glob", action="append", default=[])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    run_dirs = [Path(path) for path in [*args.run_dir, *args.run_dirs]]
    if not run_dirs and not args.watch_glob:
        args.watch_glob = [
            str(default_samples_root() / "*"),
            str(default_runs_root() / "*" / "*"),
        ]
    server = ThreadingHTTPServer((args.host, args.port), _make_handler(run_dirs, args.watch_glob))
    served = ", ".join(str(path) for path in _resolve_run_dirs(run_dirs, args.watch_glob))
    print(f"dashboard serving {served} at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
