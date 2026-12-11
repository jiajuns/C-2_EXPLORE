from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from .datasets import ensure_habitat_test_scenes, find_any_scene_glb


def _build_sim(scene_glb: Path, width: int, height: int, gpu_device_id: int):
    import habitat_sim
    import habitat_sim.agent
    from habitat_sim import bindings as hsim

    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = str(scene_glb)
    backend_cfg.gpu_device_id = gpu_device_id

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = hsim.SensorType.COLOR
    rgb.resolution = [height, width]
    rgb.position = [0.0, 1.25, 0.0]

    depth = habitat_sim.CameraSensorSpec()
    depth.uuid = "depth"
    depth.sensor_type = hsim.SensorType.DEPTH
    depth.resolution = [height, width]
    depth.position = [0.0, 1.25, 0.0]

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb, depth]

    sim_cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
    return habitat_sim.Simulator(sim_cfg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default="data")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()

    data_path = Path(args.data_path)
    env_gpu_device_id = os.environ.get("HABITAT_GPU_DEVICE_ID")
    gpu_device_id = int(env_gpu_device_id) if env_gpu_device_id is not None else 0
    if env_gpu_device_id is None and gpu_device_id >= 0:
        if not (Path("/dev/nvidia0").exists() or Path("/dev/nvidiactl").exists()):
            gpu_device_id = -1

    try:
        import habitat_sim  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "habitat-sim 未安装或不可用。请先安装 habitat-sim（见 README），并确保 habitat_sim 可被当前 Python 解释器导入"
        ) from e

    test_scenes_dir = ensure_habitat_test_scenes(data_path)
    scene_glb = find_any_scene_glb(test_scenes_dir)

    try:
        sim = _build_sim(scene_glb, width=args.width, height=args.height, gpu_device_id=gpu_device_id)
    except Exception as e:
        raise RuntimeError(
            "\n".join(
                [
                    "Habitat-Sim 初始化失败。",
                    f"gpu_device_id={gpu_device_id}",
                    "排查建议：",
                    "- 确认 nvidia-smi 正常",
                    "- 确认 /dev/nvidia0 与 /dev/nvidiactl 存在（容器需 --gpus all）",
                    "- 可开启 Magnum 的 GPU 验证日志：export MAGNUM_LOG=verbose MAGNUM_GPU_VALIDATION=ON",
                    "- 如需临时兜底：export HABITAT_GPU_DEVICE_ID=-1",
                ]
            )
        ) from e
    agent = sim.initialize_agent(0)

    state = agent.get_state()
    state.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    state.rotation = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    agent.set_state(state)

    obs = sim.get_sensor_observations()
    if "rgb" not in obs or "depth" not in obs:
        raise RuntimeError(f"Expected rgb/depth, got keys={list(obs.keys())}")

    rgb0 = obs["rgb"]
    depth0 = obs["depth"]
    if not isinstance(rgb0, np.ndarray) or not isinstance(depth0, np.ndarray):
        raise RuntimeError("Unexpected observation types")

    for _ in range(args.steps):
        obs = sim.step("move_forward")
        rgb = obs["rgb"]
        depth = obs["depth"]
        if rgb.shape[0] != args.height or rgb.shape[1] != args.width:
            raise RuntimeError(f"RGB shape mismatch: {rgb.shape}")
        if depth.shape[0] != args.height or depth.shape[1] != args.width:
            raise RuntimeError(f"Depth shape mismatch: {depth.shape}")

    sim.close()
    print("habitat smoke test ok:", scene_glb.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
