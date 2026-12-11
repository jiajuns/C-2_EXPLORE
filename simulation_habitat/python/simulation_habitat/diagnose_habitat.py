from __future__ import annotations

import os
from pathlib import Path

from .datasets import ensure_habitat_test_scenes, find_any_scene_glb


def main() -> int:
    try:
        import habitat_sim
        import habitat_sim.agent
        from habitat_sim import bindings as hsim
    except Exception as e:
        raise RuntimeError("habitat-sim 不可用") from e

    env_gpu_device_id = os.environ.get("HABITAT_GPU_DEVICE_ID")
    gpu_device_id = int(env_gpu_device_id) if env_gpu_device_id is not None else 0
    if env_gpu_device_id is None and gpu_device_id >= 0:
        if not (Path("/dev/nvidia0").exists() or Path("/dev/nvidiactl").exists()):
            gpu_device_id = -1

    data_path = Path(os.environ.get("HABITAT_DATA_PATH", "data"))
    test_scenes_dir = ensure_habitat_test_scenes(data_path)
    scene_glb = find_any_scene_glb(test_scenes_dir)

    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = str(scene_glb)
    backend_cfg.gpu_device_id = gpu_device_id

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = hsim.SensorType.COLOR
    rgb.resolution = [32, 32]

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb]

    sim_cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
    try:
        sim = habitat_sim.Simulator(sim_cfg)
    except Exception as e:
        raise RuntimeError(
            "\n".join(
                [
                    "Habitat-Sim 初始化失败。",
                    f"gpu_device_id={gpu_device_id}",
                    "排查建议：",
                    "- 确认 nvidia-smi 正常",
                    "- 确认 /dev/nvidia0 与 /dev/nvidiactl 存在（容器需 --gpus all）",
                    "- 可尝试强制使用 NVIDIA EGL：export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
                    "- 可开启 Magnum 的 GPU 验证日志：export MAGNUM_LOG=verbose MAGNUM_GPU_VALIDATION=ON",
                    "- 如需临时兜底：export HABITAT_GPU_DEVICE_ID=-1",
                ]
            )
        ) from e
    try:
        obs = sim.get_sensor_observations()
        from habitat_sim.bindings import cuda_enabled

        print("habitat_sim_version", getattr(habitat_sim, "__version__", "unknown"))
        print("gpu_device_id", gpu_device_id)
        print("cuda_enabled", bool(cuda_enabled))
        print("rgb_shape", getattr(obs.get("rgb"), "shape", None))
    finally:
        sim.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
