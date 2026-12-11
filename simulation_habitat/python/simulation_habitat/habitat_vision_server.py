from __future__ import annotations

import argparse
import os
from typing import List

from .runtime_scene_config import resolve_runtime_scene_config
from .scene_profile import DEFAULT_SCENE_PROFILE_NAME
from .vision_ipc import HabitatVisionServer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default="data")
    ap.add_argument("--scene-profile", default=None)
    ap.add_argument("--world-name", "--world", dest="world_name", default=None)
    ap.add_argument("--scene-glb", default=None)
    ap.add_argument("--scene-dataset-config", default=None)
    ap.add_argument(
        "--gt-semantic-diagnostic",
        action="store_true",
        help="enable isolated Habitat GT semantic diagnostics (never normal render)",
    )
    ap.add_argument(
        "--privileged-semantic-labels",
        action="store_true",
        help=(
            "load HM3DSem objects for label-only top-down teacher outcomes; "
            "does not expose a semantic sensor in normal observations"
        ),
    )
    ap.add_argument("--map-yaml", default=None)
    ap.add_argument("--alignment-yaml", default=None)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--robot-count", type=int, default=2)
    ap.add_argument("--address", default="/tmp/habitat_vision.sock")
    ap.add_argument("--gpu-device-id", type=int, default=0)
    ap.add_argument("--provide-lidar", dest="provide_lidar", action="store_true")
    ap.add_argument("--no-lidar", dest="provide_lidar", action="store_false")
    ap.add_argument("--depth-source", choices=("camera", "lidar_projected"), default="camera")
    ap.add_argument("--camera-depth-max-range-m", type=float, default=5.0)
    ap.add_argument("--lidar-num-azimuth-beams", type=int, default=256)
    ap.add_argument("--lidar-num-elevation-beams", type=int, default=24)
    ap.add_argument("--lidar-min-elevation-deg", type=float, default=-12.0)
    ap.add_argument("--lidar-max-elevation-deg", type=float, default=55.0)
    ap.add_argument("--lidar-max-range-m", type=float, default=15.0)
    ap.add_argument("--lidar-min-range-m", type=float, default=0.05)
    ap.add_argument("--lidar-sensor-height-m", type=float, default=0.15)
    ap.add_argument("--lidar-buffer-distance-m", type=float, default=0.02)
    ap.add_argument("--tx", type=float, default=None)
    ap.add_argument("--tz", type=float, default=None)
    ap.add_argument("--yaw", type=float, default=None)
    ap.add_argument("--ground-y", type=float, default=None)
    ap.set_defaults(provide_lidar=True)
    args = ap.parse_args()

    resolved_scene = resolve_runtime_scene_config(
        data_path=args.data_path,
        scene_profile=args.scene_profile,
        world_name=args.world_name,
        scene_glb=args.scene_glb,
        scene_dataset_config_file=args.scene_dataset_config,
        map_yaml=args.map_yaml,
        alignment_yaml=args.alignment_yaml,
        tx_m=args.tx,
        tz_m=args.tz,
        yaw_rad=args.yaw,
        ground_y_m=args.ground_y,
    )
    args.scene_profile = resolved_scene.scene_profile_name or args.scene_profile or DEFAULT_SCENE_PROFILE_NAME
    args.world_name = resolved_scene.world_name or args.world_name
    scene_glb = str(resolved_scene.scene_glb) if resolved_scene.scene_glb is not None else None
    map_yaml = str(resolved_scene.map_yaml) if resolved_scene.map_yaml is not None else None
    scene_dataset_config = (
        str(resolved_scene.scene_dataset_config_file)
        if resolved_scene.scene_dataset_config_file is not None
        else None
    )

    robot_ids: List[str] = [f"robot_{i + 1}" for i in range(int(args.robot_count))]
    server = HabitatVisionServer(
        robot_ids=robot_ids,
        data_path=args.data_path,
        scene_glb=scene_glb,
        scene_dataset_config_file=scene_dataset_config,
        gt_semantic_diagnostic=bool(args.gt_semantic_diagnostic),
        privileged_semantic_labels=bool(args.privileged_semantic_labels),
        map_yaml=map_yaml,
        width=args.width,
        height=args.height,
        map_to_habitat=resolved_scene.map_to_habitat,
        gpu_device_id=args.gpu_device_id,
        address=args.address,
        enable_lidar=bool(args.provide_lidar),
        depth_source=str(args.depth_source),
        camera_depth_max_range_m=float(args.camera_depth_max_range_m),
        lidar_num_azimuth_beams=int(args.lidar_num_azimuth_beams),
        lidar_num_elevation_beams=int(args.lidar_num_elevation_beams),
        lidar_min_elevation_deg=float(args.lidar_min_elevation_deg),
        lidar_max_elevation_deg=float(args.lidar_max_elevation_deg),
        lidar_max_range_m=float(args.lidar_max_range_m),
        lidar_min_range_m=float(args.lidar_min_range_m),
        lidar_sensor_height_m=float(args.lidar_sensor_height_m),
        lidar_buffer_distance_m=float(args.lidar_buffer_distance_m),
    )
    print(
        f"habitat vision server listening on {args.address} "
        f"(robots={robot_ids}, width={args.width}, height={args.height}, "
        f"scene_profile={args.scene_profile}, world_name={args.world_name}, "
        f"scene_glb={scene_glb}, lidar={bool(args.provide_lidar or args.depth_source == 'lidar_projected')}, "
        f"gt_semantic_diagnostic={bool(args.gt_semantic_diagnostic)}, "
        f"privileged_semantic_labels={bool(args.privileged_semantic_labels)}, "
        f"depth_source={args.depth_source}, pid={os.getpid()})",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
