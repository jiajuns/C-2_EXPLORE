from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from st_entrygraph_lite.maps import save_ros_map

from .habitat_lidar import HabitatLidarSpec, build_lidar_map_from_scene, write_point_cloud_ply
from .lite_visual_env import MapToHabitat
from .scene_profile import DEFAULT_SCENE_PROFILE_NAME, get_scene_profile


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default="data")
    ap.add_argument("--scene-profile", default=DEFAULT_SCENE_PROFILE_NAME)
    ap.add_argument("--scene-glb", default=None)
    ap.add_argument("--out", default="data/maps/lidar_auto_map")
    ap.add_argument("--resolution", type=float, default=0.1)
    ap.add_argument("--padding", type=float, default=1.0)
    ap.add_argument("--floor-y", type=float, default=None)
    ap.add_argument("--topdown-eps", type=float, default=0.5)
    ap.add_argument("--scan-stride-m", type=float, default=1.0)
    ap.add_argument("--azimuth-beams", type=int, default=256)
    ap.add_argument("--elevation-beams", type=int, default=8)
    ap.add_argument("--min-elevation-deg", type=float, default=-12.0)
    ap.add_argument("--max-elevation-deg", type=float, default=24.0)
    ap.add_argument("--max-range-m", type=float, default=20.0)
    ap.add_argument("--min-range-m", type=float, default=0.05)
    ap.add_argument("--sensor-height-m", type=float, default=0.15)
    ap.add_argument("--buffer-distance-m", type=float, default=0.02)
    ap.add_argument("--obstacle-min-height-m", type=float, default=0.05)
    ap.add_argument("--obstacle-max-height-m", type=float, default=2.5)
    ap.add_argument("--gpu-device-id", type=int, default=0)
    ap.add_argument("--tx", type=float, default=None)
    ap.add_argument("--tz", type=float, default=None)
    ap.add_argument("--yaw", type=float, default=None)
    ap.add_argument("--ground-y", type=float, default=None)
    args = ap.parse_args()

    profile = get_scene_profile(args.scene_profile) if args.scene_profile else None
    scene_glb = Path(args.scene_glb) if args.scene_glb is not None else Path(profile.scene_glb if profile is not None else "")
    if not scene_glb:
        raise ValueError("scene_glb is required")

    map_to_habitat = MapToHabitat(
        tx_m=float(args.tx) if args.tx is not None else float(profile.alignment.tx_m if profile is not None else 0.0),
        tz_m=float(args.tz) if args.tz is not None else float(profile.alignment.tz_m if profile is not None else 0.0),
        yaw_rad=float(args.yaw) if args.yaw is not None else float(profile.alignment.yaw_rad if profile is not None else 0.0),
        ground_y_m=float(args.ground_y) if args.ground_y is not None else float(profile.alignment.ground_y_m if profile is not None else 0.0),
    )
    lidar_spec = HabitatLidarSpec(
        num_azimuth_beams=int(args.azimuth_beams),
        num_elevation_beams=int(args.elevation_beams),
        min_elevation_deg=float(args.min_elevation_deg),
        max_elevation_deg=float(args.max_elevation_deg),
        max_range_m=float(args.max_range_m),
        min_range_m=float(args.min_range_m),
        sensor_height_m=float(args.sensor_height_m),
        buffer_distance_m=float(args.buffer_distance_m),
    )
    result = build_lidar_map_from_scene(
        scene_glb,
        resolution_m=float(args.resolution),
        floor_y_m=args.floor_y,
        padding_m=float(args.padding),
        topdown_eps_m=float(args.topdown_eps),
        scan_stride_m=float(args.scan_stride_m),
        map_to_habitat=map_to_habitat,
        lidar_spec=lidar_spec,
        obstacle_min_height_m=float(args.obstacle_min_height_m),
        obstacle_max_height_m=float(args.obstacle_max_height_m),
        gpu_device_id=int(args.gpu_device_id),
    )

    out_dir = Path(args.out)
    img_path, yaml_path = save_ros_map(result.gt_map, out_dir, image_name="map.pgm", yaml_name="map.yaml")
    height_path = out_dir / "lidar_height_grid.npy"
    np.save(height_path, result.height_grid_m)
    pointcloud_npz = out_dir / "lidar_points_map.npz"
    np.savez_compressed(pointcloud_npz, xyz=result.point_cloud_xyz_map)
    pointcloud_ply = write_point_cloud_ply(out_dir / "lidar_points_map.ply", result.point_cloud_xyz_map)

    print("wrote:", str(yaml_path))
    print("wrote:", str(img_path))
    print("wrote:", str(height_path))
    print("wrote:", str(pointcloud_npz))
    print("wrote:", str(pointcloud_ply))
    print("floor_y_m:", float(result.floor_y_m))
    print("scan_pose_count:", int(result.scan_pose_count))
    print("point_count:", int(result.point_cloud_xyz_map.shape[0]))
    print("occupied_cells:", int((result.gt_map.grid == 1).sum()))
    print("free_cells:", int((result.gt_map.grid == 0).sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
