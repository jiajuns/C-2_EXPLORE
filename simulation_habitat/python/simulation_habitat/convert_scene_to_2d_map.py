from __future__ import annotations

import argparse
from pathlib import Path

from st_entrygraph_lite.habitat_map import build_2d_occupancy_from_habitat_scene
from st_entrygraph_lite.maps import save_ros_map

from .datasets import ensure_habitat_test_scenes, find_any_scene_glb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default="data")
    ap.add_argument("--scene-glb", default=None)
    ap.add_argument("--out", default="data/maps/auto_map")
    ap.add_argument("--resolution", type=float, default=0.1)
    ap.add_argument("--padding", type=float, default=1.0)
    ap.add_argument("--floor-y", type=float, default=None)
    ap.add_argument("--topdown-eps", type=float, default=0.5)
    args = ap.parse_args()

    data_path = Path(args.data_path)
    test_scenes_dir = ensure_habitat_test_scenes(data_path)
    scene_glb = Path(args.scene_glb) if args.scene_glb is not None else find_any_scene_glb(test_scenes_dir)

    m = build_2d_occupancy_from_habitat_scene(
        scene_glb,
        resolution_m=float(args.resolution),
        padding_m=float(args.padding),
        floor_y_m=args.floor_y,
        topdown_eps_m=float(args.topdown_eps),
    )
    out_dir = Path(args.out)
    _, yaml_path = save_ros_map(m.gt_map, out_dir)
    print("wrote:", str(yaml_path))
    print("floor_y_m:", float(m.floor_y_m))
    print("suggested_init_pose_xy_yaw:", m.suggested_init_pose_xy_yaw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
