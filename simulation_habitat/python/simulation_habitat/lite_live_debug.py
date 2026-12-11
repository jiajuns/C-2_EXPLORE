from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .lite_live_window import LiteLiveWindow
from .lite_visual_env import MapToHabitat, MultiLiteCoreEnv, MultiLiteVisualEnv
from .rl_explore_adapter import LiteRLExploreEnv
from .scene_profile import DEFAULT_SCENE_PROFILE_NAME, get_scene_profile
from .vision_ipc import HabitatVisionClient
from st_entrygraph_lite.maps import load_ros_map


def _str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value!r}")


def _build_env(args: argparse.Namespace) -> LiteRLExploreEnv:
    map_to_habitat = MapToHabitat(
        tx_m=float(args.map_to_habitat_tx),
        tz_m=float(args.map_to_habitat_tz),
        yaw_rad=float(args.map_to_habitat_yaw),
        ground_y_m=float(args.map_to_habitat_ground_y),
    )

    visual_env_kwargs = dict(
        num_agents=int(args.robot_count),
        map_yaml=args.map_yaml,
        data_path=args.data_path,
        scene_glb=args.scene_glb,
        width=int(args.width),
        height=int(args.height),
        map_to_habitat=map_to_habitat,
        gpu_device_id=int(args.gpu_device_id),
        seed=None if args.seed is None else int(args.seed),
        scan_source=str(args.lite_scan_source),
        lidar_num_beams=int(args.lite_lidar_num_beams),
        lidar_num_elevation_beams=int(args.lite_lidar_num_elevation_beams),
        lidar_min_elevation_deg=float(args.lite_lidar_min_elevation_deg),
        lidar_max_elevation_deg=float(args.lite_lidar_max_elevation_deg),
        lidar_fov_rad=float(args.lite_lidar_fov_rad),
        lidar_max_range_m=float(args.lite_lidar_max_range_m),
        lidar_sensor_height_m=float(args.lite_lidar_sensor_height_m),
        robot_height_m=float(args.lite_robot_height_m),
        provide_lidar_observation=bool(args.lite_provide_pointcloud),
        depth_source="camera",
        camera_depth_max_range_m=5.0,
        planner_downsample=int(args.planner_downsample),
    )

    if args.vision_mode == "none":
        if args.lite_provide_pointcloud:
            raise ValueError(
                "lite_provide_pointcloud=true requires --vision-mode ipc or embedded"
            )
        visual_env = MultiLiteCoreEnv(**visual_env_kwargs)
    elif args.vision_mode == "ipc":
        client = HabitatVisionClient(address=args.vision_address)
        ping = client.ping()
        if not ping.get("ok", True):
            raise RuntimeError(f"habitat vision sidecar ping failed: {ping}")
        visual_env = MultiLiteVisualEnv(**visual_env_kwargs, render_mode="ipc", vision_client=client)
    elif args.vision_mode == "embedded":
        visual_env = MultiLiteVisualEnv(**visual_env_kwargs, render_mode="embedded")
    else:
        raise ValueError(f"unsupported vision_mode={args.vision_mode!r}")

    return LiteRLExploreEnv(
        visual_env=visual_env,
        max_steps=max(int(args.max_steps), 1),
        max_frontiers=int(args.max_frontiers),
        per_robot_frontiers=int(args.per_robot_frontiers),
        history_capacity=int(args.history_capacity),
        history_spatial_threshold=float(args.history_spatial_threshold),
        coverage_stop_threshold=float(args.coverage_stop_threshold),
        simulate_comm_delivery=bool(args.simulate_comm_delivery),
    )


def _apply_scene_profile_args(args: argparse.Namespace) -> argparse.Namespace:
    profile = get_scene_profile(args.scene_profile) if args.scene_profile else None
    if profile is None:
        return args

    if args.map_yaml is None:
        args.map_yaml = str(profile.map_yaml)
    if args.scene_glb is None:
        args.scene_glb = str(profile.scene_glb)
    if args.data_path is None:
        args.data_path = str(profile.scene_glb.parents[3])
    if args.map_to_habitat_tx is None:
        args.map_to_habitat_tx = float(profile.alignment.tx_m)
    if args.map_to_habitat_tz is None:
        args.map_to_habitat_tz = float(profile.alignment.tz_m)
    if args.map_to_habitat_yaw is None:
        args.map_to_habitat_yaw = float(profile.alignment.yaw_rad)
    if args.map_to_habitat_ground_y is None:
        args.map_to_habitat_ground_y = float(profile.alignment.ground_y_m)
    return args


def _default_reset_poses(args: argparse.Namespace) -> Dict[str, Tuple[float, float, float]]:
    profile = get_scene_profile(args.scene_profile)
    gt_map = load_ros_map(profile.map_yaml)
    poses: Dict[str, Tuple[float, float, float]] = {}
    for robot_idx in range(1, int(args.robot_count) + 1):
        robot_name = f"robot_{robot_idx}"
        pose = profile.gazebo_robot_poses.get(robot_name)
        if pose is None:
            break
        gx, gy = gt_map.world_to_grid(float(pose.x), float(pose.y))
        inside = 0 <= gx < gt_map.width and 0 <= gy < gt_map.height
        if not inside or int(gt_map.grid[gy, gx]) != 0:
            continue
        poses[robot_name] = (float(pose.x), float(pose.y), float(pose.yaw))
    return poses


def _log_attempts(
    info: Mapping[str, Any],
    viewer: LiteLiveWindow,
    *,
    slot_index: int,
    unreachable_clear: bool,
) -> None:
    infos_by_robot = dict(info.get("infos_by_robot", {}) or {})
    for robot_name, robot_info in infos_by_robot.items():
        attempt = robot_info.get("attempt") if isinstance(robot_info, Mapping) else None
        if attempt is None:
            continue
        reachable = bool(getattr(attempt, "reachable", False))
        path_length = float(getattr(attempt, "path_length_m", 0.0))
        delta_known = int(getattr(attempt, "delta_known_cells", 0))
        snapped_goal = bool(robot_info.get("snapped_goal", False)) if isinstance(robot_info, Mapping) else False
        resolved_target_xy = robot_info.get("resolved_target_xy") if isinstance(robot_info, Mapping) else None
        if reachable:
            print(
                f"[lite-debug] {robot_name}: moved path={path_length:.2f}m "
                f"delta_known={delta_known}"
                + (
                    f" snapped_to=({float(resolved_target_xy[0]):.2f}, {float(resolved_target_xy[1]):.2f})"
                    if snapped_goal and resolved_target_xy is not None
                    else ""
                )
            )
        else:
            print(f"[lite-debug] {robot_name}: target unreachable, target cleared")
            if unreachable_clear:
                viewer.clear_manual_target(slot_index, robot_name)


def _run_loop(args: argparse.Namespace) -> int:
    env = _build_env(args)
    viewer = LiteLiveWindow(
        slot_count=1,
        draw_fps=float(args.live_window_fps),
        follow_latest=False,
        title="Lite + Habitat Debug",
        event_log=bool(args.event_log),
    )

    reset_poses = _default_reset_poses(args) if bool(args.use_profile_poses) else None
    env.reset(poses_xy_yaw=reset_poses)
    snapshot_dirty = True

    # Persistent targets: robot_name -> (x, y) goal
    persistent_targets: Dict[str, Tuple[float, float]] = {}
    target_tolerance_m = float(args.target_reached_tolerance_m)

    print("[lite-debug] ready: left-click to set target for selected robot")
    print("[lite-debug] press SPACE to advance one step toward targets")
    print("[lite-debug] press 'c' to clear all targets, 'r' to reset environment")

    try:
        while not viewer.closed:
            viewer.pump_events(max(float(args.loop_sleep_s), 0.001))

            # Handle new manual targets
            manual_targets = viewer.consume_manual_targets(0)
            auto_step = False
            if manual_targets:
                for robot_name, target in manual_targets.items():
                    target_arr = np.asarray(target, dtype=np.float32).reshape(-1)
                    if target_arr.size >= 3:
                        target_full = (float(target_arr[0]), float(target_arr[1]), float(target_arr[2]))
                        persistent_targets[robot_name] = target_full
                        print(f"[lite-debug] {robot_name} target set to ({target_full[0]:.2f}, {target_full[1]:.2f}) yaw={target_full[2]:.3f} ({np.degrees(target_full[2]):.1f}°)")
                    else:
                        target_xy = (float(target_arr[0]), float(target_arr[1]))
                        persistent_targets[robot_name] = target_xy
                        print(f"[lite-debug] {robot_name} target set to ({target_xy[0]:.2f}, {target_xy[1]:.2f})")
                auto_step = True
                snapshot_dirty = True

            # Handle keyboard events
            key_events = viewer.consume_key_events()
            space_step = False
            for key in key_events:
                if key == "c":
                    persistent_targets.clear()
                    print("[lite-debug] all targets cleared")
                elif key == "r":
                    persistent_targets.clear()
                    env.reset(poses_xy_yaw=reset_poses)
                    snapshot_dirty = True
                    print("[lite-debug] environment reset")
                elif key == "space":
                    space_step = True

            # Step when: new target set (auto first step) or SPACE pressed
            if (auto_step or space_step) and persistent_targets:
                target_map: Dict[str, Optional[Tuple[float, float]]] = {}
                reached_robots = []
                for robot_name in env.robot_names:
                    goal = persistent_targets.get(robot_name)
                    if goal is None:
                        target_map[robot_name] = None
                        continue
                    # Use true position for distance check (server position lags behind)
                    pos = env.robot_positions_dict.get(robot_name)
                    if pos is not None:
                        dist = float(np.linalg.norm(pos[:2] - np.array(goal[:2])))
                        if dist <= target_tolerance_m:
                            reached_robots.append(robot_name)
                            target_map[robot_name] = None
                            continue
                    target_map[robot_name] = goal

                for robot_name in reached_robots:
                    del persistent_targets[robot_name]
                    print(f"[lite-debug] {robot_name} reached target")

                if any(v is not None for v in target_map.values()):
                    _, _, done, info = env.step_targets(
                        target_map,
                        allow_manual_override=True,
                    )
                    snapshot_dirty = True
                    if done and bool(args.auto_reset):
                        print("[lite-debug] episode done, resetting environment")
                        persistent_targets.clear()
                        env.reset(poses_xy_yaw=reset_poses)
                        snapshot_dirty = True

            snapshot_getter = getattr(env, "get_visualization_state", None)
            if snapshot_dirty and callable(snapshot_getter):
                viewer.update_slot(
                    slot_index=0,
                    snapshot=snapshot_getter(),
                    meta={
                        "episode_index": "debug",
                        "world_name": Path(str(args.map_yaml)).parent.name if args.map_yaml else str(args.scene_profile),
                    },
                    force_draw=True,
                )
                snapshot_dirty = False
            else:
                viewer.refresh()
    finally:
        viewer.close()
        env.close()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Start a standalone Lite + Habitat debug window without training."
    )
    parser.add_argument("--scene-profile", default=DEFAULT_SCENE_PROFILE_NAME)
    parser.add_argument("--robot-count", type=int, default=2)
    parser.add_argument("--vision-mode", choices=("embedded", "ipc", "none"), default="embedded")
    parser.add_argument("--vision-address", default="/tmp/habitat_vision.sock")
    parser.add_argument("--map-yaml", default=None)
    parser.add_argument("--scene-glb", default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--gpu-device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use-profile-poses", type=_str2bool, default=False)
    parser.add_argument("--auto-reset", type=_str2bool, default=False)
    parser.add_argument("--live-window-fps", type=float, default=8.0)
    parser.add_argument("--event-log", type=_str2bool, default=True)
    parser.add_argument("--loop-sleep-s", type=float, default=0.05)
    parser.add_argument("--target-reached-tolerance-m", type=float, default=0.15)
    parser.add_argument("--clear-unreachable-targets", type=_str2bool, default=True)
    parser.add_argument("--max-steps", type=int, default=512)
    parser.add_argument("--max-frontiers", type=int, default=50)
    parser.add_argument("--per-robot-frontiers", type=int, default=20)
    parser.add_argument("--history-capacity", type=int, default=8)
    parser.add_argument("--history-spatial-threshold", type=float, default=1.0)
    parser.add_argument("--coverage-stop-threshold", type=float, default=0.98)
    parser.add_argument("--planner-downsample", type=int, default=2, help="A* downsampling factor (higher=faster, less precise)")
    parser.add_argument("--map-to-habitat-tx", type=float, default=None)
    parser.add_argument("--map-to-habitat-tz", type=float, default=None)
    parser.add_argument("--map-to-habitat-yaw", type=float, default=None)
    parser.add_argument("--map-to-habitat-ground-y", type=float, default=None)
    parser.add_argument("--lite-scan-source", choices=("grid",), default="grid")
    parser.add_argument(
        "--lite-provide-pointcloud",
        type=_str2bool,
        default=False,
        help="Keep Lite occupancy on the grid scan path but attach Habitat wide point clouds to observations.",
    )
    parser.add_argument("--lite-lidar-num-beams", type=int, default=360)
    parser.add_argument("--lite-lidar-num-elevation-beams", type=int, default=24)
    parser.add_argument("--lite-lidar-min-elevation-deg", type=float, default=-12.0)
    parser.add_argument("--lite-lidar-max-elevation-deg", type=float, default=55.0)
    parser.add_argument("--lite-lidar-fov-rad", type=float, default=float(2.0 * math.pi))
    parser.add_argument("--lite-lidar-max-range-m", type=float, default=15.0)
    parser.add_argument("--lite-lidar-sensor-height-m", type=float, default=0.15)
    parser.add_argument("--lite-robot-height-m", type=float, default=0.2)
    parser.add_argument("--simulate-comm-delivery", type=_str2bool, default=False,
                        help="Enable communication delivery simulation (map/status loss and delay).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args = _apply_scene_profile_args(args)
    if int(args.robot_count) < 2 or int(args.robot_count) > 10:
        parser.error("--robot-count must be within [2, 10]")

    map_yaml = Path(str(args.map_yaml))
    if not map_yaml.exists():
        parser.error(f"map yaml not found: {map_yaml}")

    if args.vision_mode == "embedded":
        scene_glb = Path(str(args.scene_glb))
        if not scene_glb.exists():
            parser.error(f"scene glb not found: {scene_glb}")

    return _run_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
