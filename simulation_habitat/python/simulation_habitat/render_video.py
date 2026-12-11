from __future__ import annotations

import argparse
import os
from math import pi
from pathlib import Path

import imageio
import numpy as np

from .datasets import ensure_habitat_test_scenes, find_any_scene_glb


def _default_gpu_device_id() -> int:
    env_gpu_device_id = os.environ.get("HABITAT_GPU_DEVICE_ID")
    if env_gpu_device_id is not None:
        return int(env_gpu_device_id)
    if Path("/dev/nvidia0").exists() or Path("/dev/nvidiactl").exists():
        return 0
    return -1


def _depth_to_vis(depth_m: np.ndarray, depth_max_m: float) -> np.ndarray:
    depth = depth_m.astype(np.float32, copy=False)
    depth = np.nan_to_num(depth, nan=depth_max_m, posinf=depth_max_m, neginf=0.0)
    depth = np.clip(depth, 0.0, float(depth_max_m))
    vis = 1.0 - (depth / float(depth_max_m))
    vis_u8 = (vis * 255.0).astype(np.uint8)
    return np.repeat(vis_u8[..., None], 3, axis=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default="data")
    ap.add_argument("--out", default="out_habitat_rgbd.mp4")
    ap.add_argument("--view", choices=["ego", "bird", "ego+bird"], default="ego")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--depth-max-m", type=float, default=5.0)
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--bird-height-m", type=float, default=10.0)
    args = ap.parse_args()

    try:
        import habitat_sim
        import habitat_sim.agent
        from habitat_sim import bindings as hsim
    except Exception as e:
        raise RuntimeError("habitat-sim 未安装或不可用") from e

    data_path = Path(args.data_path)
    test_scenes_dir = ensure_habitat_test_scenes(data_path)
    scene_glb = find_any_scene_glb(test_scenes_dir)

    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = str(scene_glb)
    backend_cfg.gpu_device_id = _default_gpu_device_id()

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = hsim.SensorType.COLOR
    rgb.resolution = [args.height, args.width]
    rgb.position = [0.0, 1.25, 0.0]

    depth = habitat_sim.CameraSensorSpec()
    depth.uuid = "depth"
    depth.sensor_type = hsim.SensorType.DEPTH
    depth.resolution = [args.height, args.width]
    depth.position = [0.0, 1.25, 0.0]

    bird_rgb = habitat_sim.CameraSensorSpec()
    bird_rgb.uuid = "bird_rgb"
    bird_rgb.sensor_type = hsim.SensorType.COLOR
    bird_rgb.resolution = [args.height, args.width]
    bird_rgb.position = [0.0, float(args.bird_height_m), 0.0]
    bird_rgb.orientation = [-pi / 2.0, 0.0, 0.0]

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb, depth, bird_rgb]

    sim_cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
    sim = habitat_sim.Simulator(sim_cfg)
    try:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with imageio.get_writer(out_path, fps=int(args.fps), codec="libx264") as w:
            actions = ["move_forward"] * 8 + ["turn_left"] * 2
            for i in range(int(args.steps)):
                obs = sim.get_sensor_observations() if i == 0 else sim.step(actions[i % len(actions)])
                if args.view == "bird":
                    bird_rgba = obs["bird_rgb"]
                    frame = bird_rgba[..., :3].astype(np.uint8, copy=False)
                else:
                    rgb_rgba = obs["rgb"]
                    rgb_u8 = rgb_rgba[..., :3].astype(np.uint8, copy=False)
                    if args.no_depth:
                        ego_frame = rgb_u8
                    else:
                        depth_m = obs["depth"]
                        depth_vis = _depth_to_vis(depth_m, depth_max_m=float(args.depth_max_m))
                        ego_frame = np.concatenate([rgb_u8, depth_vis], axis=1)
                    if args.view == "ego+bird":
                        bird_rgba = obs["bird_rgb"]
                        bird_u8 = bird_rgba[..., :3].astype(np.uint8, copy=False)
                        frame = np.concatenate([ego_frame, bird_u8], axis=1)
                    else:
                        frame = ego_frame
                w.append_data(frame)

        print("video ok:", str(out_path))
        return 0
    finally:
        sim.close()


if __name__ == "__main__":
    raise SystemExit(main())
