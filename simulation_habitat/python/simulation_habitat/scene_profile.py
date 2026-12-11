from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import yaml


DEFAULT_SCENE_PROFILE_NAME = "mp3d_17DRP5sb8fy_auto"
HM3D_00845_SCENE_PROFILE_NAME = "hm3d_00845_c3WKCnkEdha_auto"


@dataclass(frozen=True)
class SceneAlignment:
    tx_m: float
    tz_m: float
    yaw_rad: float
    ground_y_m: float


@dataclass(frozen=True)
class SpawnPose:
    x: float
    y: float
    z: float
    yaw: float


@dataclass(frozen=True)
class ViewerPose:
    eye_x_m: float
    eye_y_m: float
    eye_z_m: float
    yaw_rad: float
    pitch_rad: float


@dataclass(frozen=True)
class SceneProfile:
    name: str
    map_yaml: Path
    scene_glb: Path
    gazebo_world_dir: Path
    alignment: SceneAlignment
    viewer_pose: ViewerPose
    gazebo_robot_poses: Mapping[str, SpawnPose]
    rl_initial_positions: Tuple[Tuple[float, float], ...]


def workspace_root() -> Path:
    return Path(__file__).resolve().parents[3]


def simulation_habitat_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_scene_profile() -> SceneProfile:
    return _mp3d_17drp5sb8fy_auto_profile()


def _mp3d_17drp5sb8fy_auto_profile() -> SceneProfile:
    root = workspace_root()
    sim_root = simulation_habitat_root()
    return SceneProfile(
        name=DEFAULT_SCENE_PROFILE_NAME,
        map_yaml=sim_root / "data" / "maps" / DEFAULT_SCENE_PROFILE_NAME / "map.yaml",
        scene_glb=sim_root
        / "data"
        / "versioned_data"
        / "mp3d_example_scene_1.1"
        / "17DRP5sb8fy"
        / "17DRP5sb8fy.glb",
        gazebo_world_dir=root / "SenseSimulation" / "src" / "simulation_bringup" / "world" / DEFAULT_SCENE_PROFILE_NAME,
        alignment=SceneAlignment(
            tx_m=0.0,
            tz_m=0.0,
            yaw_rad=0.0,
            ground_y_m=0.07244700193405151,
        ),
        viewer_pose=ViewerPose(
            eye_x_m=-3.3934400558471678,
            eye_y_m=8.5,
            eye_z_m=-1.2420211791992184,
            yaw_rad=0.0,
            pitch_rad=-1.55,
        ),
        gazebo_robot_poses={
            "robot_1": SpawnPose(x=-1.643440055847167, y=-1.2420211791992184, z=0.06, yaw=0.0),
            "robot_2": SpawnPose(x=-10.643440055847169, y=-4.642021179199219, z=0.06, yaw=0.0),
            "robot_3": SpawnPose(x=-8.443440055847168, y=2.657978820800782, z=0.06, yaw=0.0),
            "robot_4": SpawnPose(x=4.156559944152832, y=1.3579788208007812, z=0.06, yaw=0.0),
            "robot_5": SpawnPose(x=3.0565599441528324, y=-4.142021179199219, z=0.06, yaw=0.0),
        },
        rl_initial_positions=(
            (-1.643440055847167, -1.2420211791992184),
            (-10.643440055847169, -4.642021179199219),
            (-8.443440055847168, 2.657978820800782),
            (4.156559944152832, 1.3579788208007812),
            (3.0565599441528324, -4.142021179199219),
            (-5.243440055847167, -5.042021179199219),
            (-5.943440055847168, -0.842021179199218),
            (-0.843440055847168, -5.042021179199219),
        ),
    )


def _hm3d_00845_c3WKCnkEdha_auto_profile() -> SceneProfile:
    root = workspace_root()
    sim_root = simulation_habitat_root()
    return SceneProfile(
        name=HM3D_00845_SCENE_PROFILE_NAME,
        map_yaml=sim_root / "data" / "maps" / HM3D_00845_SCENE_PROFILE_NAME / "map.yaml",
        scene_glb=sim_root
        / "data"
        / "versioned_data"
        / "hm3d-0.2"
        / "hm3d"
        / "val"
        / "00845-c3WKCnkEdha"
        / "c3WKCnkEdha.basis.glb",
        gazebo_world_dir=root / "SenseSimulation" / "src" / "simulation_bringup" / "world" / HM3D_00845_SCENE_PROFILE_NAME,
        alignment=SceneAlignment(
            tx_m=0.0,
            tz_m=0.0,
            yaw_rad=0.0,
            ground_y_m=0.10569097101688385,
        ),
        viewer_pose=ViewerPose(
            eye_x_m=4.340350985527039,
            eye_y_m=14.892954868188429,
            eye_z_m=-3.21796760559082,
            yaw_rad=0.0,
            pitch_rad=-1.55,
        ),
        gazebo_robot_poses={
            "robot_1": SpawnPose(x=6.990350985527039, y=-7.767967605590821, z=0.06, yaw=0.0),
            "robot_2": SpawnPose(x=8.19035098552704, y=-5.76796760559082, z=0.06, yaw=2.155731457160843),
            "robot_3": SpawnPose(x=4.790350985527039, y=-5.86796760559082, z=0.06, yaw=1.2417053218640177),
            "robot_4": SpawnPose(x=7.090350985527039, y=-4.56796760559082, z=0.06, yaw=2.179435230395767),
            "robot_5": SpawnPose(x=-0.20964901447296125, y=-1.46796760559082, z=0.06, yaw=-0.23698224665720646),
        },
        rl_initial_positions=(
            (6.990350985527039, -7.767967605590821),
            (8.19035098552704, -5.76796760559082),
            (4.790350985527039, -5.86796760559082),
            (7.090350985527039, -4.56796760559082),
            (-0.20964901447296125, -1.46796760559082),
            (5.390350985527039, -3.5679676055908196),
            (2.190350985527039, -5.36796760559082),
            (1.1903509855270387, -8.167967605590821),
        ),
    )


# ---------------------------------------------------------------------------
# Config-driven scene loading (YAML-based, no code changes needed)
# ---------------------------------------------------------------------------

def load_scene_profile_from_yaml(yaml_path: Path, *, profile_name: str | None = None) -> SceneProfile:
    """Build a SceneProfile from a habitat_alignment.yaml config file.

    The YAML should contain:
        world_name: <name>
        map_yaml: <path>
        scene_glb: <path>
        map_to_habitat:
          tx_m: ...
          tz_m: ...
          yaw_rad: ...
          ground_y_m: ...
        gazebo_robot_poses:          # optional
          robot_1: {x, y, z, yaw}
          ...
        rl_initial_positions:        # optional
          - [x, y]
          ...
    """
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"habitat_alignment.yaml must be a YAML mapping: {yaml_path}")

    base_dir = yaml_path.parent
    world_name = str(payload.get("world_name", base_dir.name))
    name = profile_name or world_name

    map_yaml_raw = payload.get("map_yaml")
    scene_glb_raw = payload.get("scene_glb")
    map_yaml_path = (base_dir / map_yaml_raw).resolve() if map_yaml_raw else None
    scene_glb_path = (base_dir / scene_glb_raw).resolve() if scene_glb_raw else None

    map_to_hab = payload.get("map_to_habitat") or {}
    alignment = SceneAlignment(
        tx_m=float(map_to_hab.get("tx_m", 0.0)),
        tz_m=float(map_to_hab.get("tz_m", 0.0)),
        yaw_rad=float(map_to_hab.get("yaw_rad", 0.0)),
        ground_y_m=float(map_to_hab.get("ground_y_m", 0.0)),
    )

    # Parse robot poses
    robot_poses_raw = payload.get("gazebo_robot_poses") or {}
    gazebo_robot_poses: Dict[str, SpawnPose] = {}
    for rname, rpose in robot_poses_raw.items():
        gazebo_robot_poses[rname] = SpawnPose(
            x=float(rpose.get("x", 0.0)),
            y=float(rpose.get("y", 0.0)),
            z=float(rpose.get("z", 0.06)),
            yaw=float(rpose.get("yaw", 0.0)),
        )

    # Parse RL initial positions
    rl_raw = payload.get("rl_initial_positions") or []
    rl_initial_positions: List[Tuple[float, float]] = []
    for pos in rl_raw:
        rl_initial_positions.append((float(pos[0]), float(pos[1])))

    # Derive viewer pose from scene center (init position from first robot)
    if gazebo_robot_poses:
        first_pose = next(iter(gazebo_robot_poses.values()))
        eye_x, eye_z = first_pose.x, first_pose.y
    else:
        eye_x, eye_z = 0.0, 0.0

    viewer_pose = ViewerPose(
        eye_x_m=eye_x,
        eye_y_m=15.0,
        eye_z_m=eye_z,
        yaw_rad=0.0,
        pitch_rad=-1.55,
    )

    # gazebo_world_dir: where Gazebo world files live (may not exist yet)
    root = workspace_root()
    gazebo_world_dir = root / "SenseSimulation" / "src" / "simulation_bringup" / "world" / name

    return SceneProfile(
        name=name,
        map_yaml=map_yaml_path,
        scene_glb=scene_glb_path,
        gazebo_world_dir=gazebo_world_dir,
        alignment=alignment,
        viewer_pose=viewer_pose,
        gazebo_robot_poses=gazebo_robot_poses,
        rl_initial_positions=tuple(rl_initial_positions),
    )


def _find_alignment_yaml_for_profile(name: str) -> Path | None:
    """Look for habitat_alignment.yaml in the map directory for a profile name.

    Checks data/maps/{name}/habitat_alignment.yaml
    """
    sim_root = simulation_habitat_root()
    candidate = sim_root / "data" / "maps" / name / "habitat_alignment.yaml"
    if candidate.exists():
        return candidate
    return None


def get_scene_profile(name: str | None = None) -> SceneProfile:
    profile_name = (name or DEFAULT_SCENE_PROFILE_NAME).strip()

    # First try built-in profiles
    builders = {
        DEFAULT_SCENE_PROFILE_NAME: _mp3d_17drp5sb8fy_auto_profile,
        HM3D_00845_SCENE_PROFILE_NAME: _hm3d_00845_c3WKCnkEdha_auto_profile,
    }
    builder = builders.get(profile_name)
    if builder is not None:
        return builder()

    # Fallback: try loading from habitat_alignment.yaml config file
    yaml_path = _find_alignment_yaml_for_profile(profile_name)
    if yaml_path is not None:
        return load_scene_profile_from_yaml(yaml_path, profile_name=profile_name)

    raise KeyError(
        f"unknown scene profile: {profile_name!r}; "
        f"add it to builders dict or create {profile_name}/habitat_alignment.yaml"
    )


def alignment_dict(profile: SceneProfile) -> Dict[str, float]:
    return {
        "tx_m": float(profile.alignment.tx_m),
        "tz_m": float(profile.alignment.tz_m),
        "yaw_rad": float(profile.alignment.yaw_rad),
        "ground_y_m": float(profile.alignment.ground_y_m),
    }
