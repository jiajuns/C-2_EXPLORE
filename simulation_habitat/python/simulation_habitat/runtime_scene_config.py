from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from .lite_visual_env import MapToHabitat
from .scene_profile import (
    DEFAULT_SCENE_PROFILE_NAME,
    SceneProfile,
    get_scene_profile,
    simulation_habitat_root,
    workspace_root,
)


@dataclass(frozen=True)
class RuntimeSceneConfig:
    scene_profile_name: Optional[str]
    world_name: Optional[str]
    alignment_yaml: Optional[Path]
    map_yaml: Optional[Path]
    scene_glb: Optional[Path]
    scene_dataset_config_file: Optional[Path]
    map_to_habitat: MapToHabitat


@dataclass(frozen=True)
class _AlignmentPayload:
    world_name: Optional[str]
    alignment_yaml: Path
    map_yaml: Optional[Path]
    scene_glb: Optional[Path]
    scene_dataset_config_file: Optional[Path]
    map_to_habitat: MapToHabitat


def _strip_optional_text(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _try_get_scene_profile(name: Optional[str]) -> Optional[SceneProfile]:
    profile_name = _strip_optional_text(name)
    if profile_name is None:
        return None
    try:
        return get_scene_profile(profile_name)
    except KeyError:
        return None


def _resolve_optional_path(raw_path: object, *, base_dir: Path) -> Optional[Path]:
    text = _strip_optional_text(raw_path)
    if text is None:
        return None
    path = Path(text)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _alignment_candidates_for_world(world_name: str) -> tuple[Path, ...]:
    root = workspace_root()
    sim_root = simulation_habitat_root()
    return (
        root / "SenseSimulation" / "src" / "simulation_bringup" / "world" / world_name / "habitat_alignment.yaml",
        root
        / "SenseSimulation"
        / "install"
        / "simulation_bringup"
        / "share"
        / "simulation_bringup"
        / "world"
        / world_name
        / "habitat_alignment.yaml",
        sim_root / "data" / "maps" / world_name / "habitat_alignment.yaml",
    )


def find_alignment_yaml_for_world(world_name: str | None) -> Optional[Path]:
    normalized = _strip_optional_text(world_name)
    if normalized is None:
        return None
    for candidate in _alignment_candidates_for_world(normalized):
        if candidate.exists():
            return candidate.resolve()
    return None


def _load_alignment_yaml(path: Path) -> _AlignmentPayload:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"alignment yaml must contain a mapping: {path}")

    map_to_habitat_payload = payload.get("map_to_habitat") or {}
    if not isinstance(map_to_habitat_payload, dict):
        raise ValueError(f"map_to_habitat must be a mapping in {path}")

    return _AlignmentPayload(
        world_name=_strip_optional_text(payload.get("world_name")) or path.parent.name,
        alignment_yaml=path.resolve(),
        map_yaml=_resolve_optional_path(payload.get("map_yaml"), base_dir=path.parent),
        scene_glb=_resolve_optional_path(payload.get("scene_glb"), base_dir=path.parent),
        scene_dataset_config_file=_resolve_optional_path(
            payload.get("scene_dataset_config_file"), base_dir=path.parent
        ),
        map_to_habitat=MapToHabitat(
            tx_m=float(map_to_habitat_payload.get("tx_m", 0.0)),
            tz_m=float(map_to_habitat_payload.get("tz_m", 0.0)),
            yaw_rad=float(map_to_habitat_payload.get("yaw_rad", 0.0)),
            ground_y_m=float(map_to_habitat_payload.get("ground_y_m", 0.0)),
        ),
    )


def resolve_runtime_scene_config(
    *,
    data_path: str | Path,
    scene_profile: str | None = None,
    world_name: str | None = None,
    scene_glb: str | Path | None = None,
    scene_dataset_config_file: str | Path | None = None,
    map_yaml: str | Path | None = None,
    alignment_yaml: str | Path | None = None,
    tx_m: float | None = None,
    tz_m: float | None = None,
    yaw_rad: float | None = None,
    ground_y_m: float | None = None,
) -> RuntimeSceneConfig:
    del data_path

    normalized_world_name = _strip_optional_text(world_name)
    normalized_scene_profile = _strip_optional_text(scene_profile)
    scene_profile_requested = normalized_scene_profile is not None

    profile = _try_get_scene_profile(normalized_scene_profile)
    profile_lookup_name = normalized_scene_profile

    explicit_alignment_yaml = _resolve_optional_path(alignment_yaml, base_dir=Path.cwd())
    if explicit_alignment_yaml is not None and not explicit_alignment_yaml.exists():
        raise FileNotFoundError(str(explicit_alignment_yaml))

    alignment: Optional[_AlignmentPayload] = None
    if explicit_alignment_yaml is not None:
        alignment = _load_alignment_yaml(explicit_alignment_yaml)

    if profile is None and alignment is None and normalized_scene_profile is not None:
        discovered_alignment_yaml = find_alignment_yaml_for_world(normalized_scene_profile)
        if discovered_alignment_yaml is not None:
            alignment = _load_alignment_yaml(discovered_alignment_yaml)
            if normalized_world_name is None:
                normalized_world_name = normalized_scene_profile

    if not scene_profile_requested and alignment is None and normalized_world_name is not None:
        discovered_alignment_yaml = find_alignment_yaml_for_world(normalized_world_name)
        if discovered_alignment_yaml is not None:
            alignment = _load_alignment_yaml(discovered_alignment_yaml)

    if not scene_profile_requested and profile is None and normalized_world_name is not None:
        profile = _try_get_scene_profile(normalized_world_name)
        if profile is not None and profile_lookup_name is None:
            profile_lookup_name = normalized_world_name

    if (
        profile is None
        and alignment is None
        and normalized_scene_profile is None
        and normalized_world_name is None
        and scene_glb is None
        and map_yaml is None
        and alignment_yaml is None
    ):
        profile = get_scene_profile(DEFAULT_SCENE_PROFILE_NAME)
        profile_lookup_name = DEFAULT_SCENE_PROFILE_NAME

    if profile is None and alignment is None:
        requested_name = normalized_world_name or normalized_scene_profile
        if requested_name is not None and scene_glb is None:
            raise ValueError(
                f"unable to resolve Habitat scene for {requested_name!r}; "
                "provide a known --scene-profile, a --scene-glb, or a --alignment-yaml"
            )

    base_dir = Path.cwd()
    resolved_scene_glb = _resolve_optional_path(scene_glb, base_dir=base_dir)
    resolved_scene_dataset_config = _resolve_optional_path(
        scene_dataset_config_file, base_dir=base_dir
    )
    resolved_map_yaml = _resolve_optional_path(map_yaml, base_dir=base_dir)
    if resolved_scene_glb is None and alignment is not None:
        resolved_scene_glb = alignment.scene_glb
    if resolved_scene_glb is None and profile is not None:
        resolved_scene_glb = profile.scene_glb.resolve()
    if resolved_scene_dataset_config is None and alignment is not None:
        resolved_scene_dataset_config = alignment.scene_dataset_config_file
    if resolved_map_yaml is None and alignment is not None:
        resolved_map_yaml = alignment.map_yaml
    if resolved_map_yaml is None and profile is not None:
        resolved_map_yaml = profile.map_yaml.resolve()

    if resolved_scene_glb is not None and not resolved_scene_glb.exists():
        raise FileNotFoundError(str(resolved_scene_glb))
    if resolved_map_yaml is not None and not resolved_map_yaml.exists():
        raise FileNotFoundError(str(resolved_map_yaml))
    if (
        resolved_scene_dataset_config is not None
        and not resolved_scene_dataset_config.exists()
    ):
        raise FileNotFoundError(str(resolved_scene_dataset_config))

    default_map_to_habitat = MapToHabitat()
    if alignment is not None:
        default_map_to_habitat = alignment.map_to_habitat
    elif profile is not None:
        default_map_to_habitat = profile.alignment

    resolved_world_name = normalized_world_name
    if resolved_world_name is None and alignment is not None:
        resolved_world_name = alignment.world_name
    if resolved_world_name is None and profile is not None:
        resolved_world_name = profile.name

    return RuntimeSceneConfig(
        scene_profile_name=profile.name if profile is not None else profile_lookup_name,
        world_name=resolved_world_name,
        alignment_yaml=alignment.alignment_yaml if alignment is not None else explicit_alignment_yaml,
        map_yaml=resolved_map_yaml,
        scene_glb=resolved_scene_glb,
        scene_dataset_config_file=resolved_scene_dataset_config,
        map_to_habitat=MapToHabitat(
            tx_m=float(default_map_to_habitat.tx_m if tx_m is None else tx_m),
            tz_m=float(default_map_to_habitat.tz_m if tz_m is None else tz_m),
            yaw_rad=float(default_map_to_habitat.yaw_rad if yaw_rad is None else yaw_rad),
            ground_y_m=float(default_map_to_habitat.ground_y_m if ground_y_m is None else ground_y_m),
        ),
    )
