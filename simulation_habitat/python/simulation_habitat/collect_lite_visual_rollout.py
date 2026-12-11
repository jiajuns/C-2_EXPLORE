from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from .lite_visual_env import LiteVisualEnv, MapToHabitat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=None)
    ap.add_argument("--out", default="out_rollout")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--data-path", default="data")
    ap.add_argument("--scene-glb", default=None)
    ap.add_argument("--auto-map-resolution", type=float, default=0.1)
    ap.add_argument("--auto-map-padding", type=float, default=1.0)
    ap.add_argument("--auto-map-floor-y", type=float, default=None)
    ap.add_argument("--export-auto-map-dir", default=None)
    ap.add_argument("--tx", type=float, default=0.0)
    ap.add_argument("--tz", type=float, default=0.0)
    ap.add_argument("--yaw", type=float, default=0.0, help="map->habitat yaw (rad)")
    ap.add_argument("--ground-y", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--reset-x", type=float, default=None)
    ap.add_argument("--reset-y", type=float, default=None)
    ap.add_argument("--reset-yaw", type=float, default=0.0)
    args = ap.parse_args()

    map_arg = args.map
    if isinstance(map_arg, str) and map_arg.strip().lower() in {"none", "null", ""}:
        map_arg = None

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env = LiteVisualEnv(
        map_yaml=map_arg,
        data_path=args.data_path,
        scene_glb=args.scene_glb,
        width=args.width,
        height=args.height,
        map_to_habitat=MapToHabitat(tx_m=args.tx, tz_m=args.tz, yaw_rad=args.yaw, ground_y_m=args.ground_y),
        auto_map_resolution_m=float(args.auto_map_resolution),
        auto_map_padding_m=float(args.auto_map_padding),
        auto_map_floor_y_m=args.auto_map_floor_y,
        export_auto_map_dir=args.export_auto_map_dir,
    )
    try:
        reset_pose = None
        if args.reset_x is not None and args.reset_y is not None:
            reset_pose = (float(args.reset_x), float(args.reset_y), float(args.reset_yaw))
        obs = env.reset(pose_xy_yaw=reset_pose)
        for t in range(int(args.steps)):
            frontiers = obs.get("frontiers", [])
            if frontiers:
                obs, reward, _, info = env.step_frontier(0)
            else:
                obs, reward, _, info = env.step_random_frontier()
            if (t % int(args.save_every)) == 0:
                rgb = obs.get("rgb")
                depth = obs.get("depth")
                if isinstance(rgb, np.ndarray):
                    imageio.imwrite(out / f"rgb_{t:04d}.png", rgb)
                if isinstance(depth, np.ndarray):
                    d = depth.astype(np.float32, copy=False)
                    finite = np.isfinite(d)
                    if np.any(finite):
                        min_d = float(np.nanmin(d[finite]))
                        max_d = float(np.nanmax(d[finite]))
                        d_norm = np.zeros_like(d, dtype=np.float32)
                        d_norm[finite] = (d[finite] - min_d) / max(max_d - min_d, 1e-6)
                    else:
                        d_norm = np.zeros_like(d, dtype=np.float32)
                    imageio.imwrite(out / f"depth_{t:04d}.png", (255.0 * d_norm).astype(np.uint8))
            pose = obs.get("pose", (0.0, 0.0, 0.0))
            print(t, float(reward), len(frontiers), pose, info.get("attempt"))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
