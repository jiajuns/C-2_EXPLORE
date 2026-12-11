from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np

from .datasets import ensure_habitat_test_scenes, find_any_scene_glb
from .frames import habitat_pose_to_ros_pose


def _quat_wxyz_to_rotmat(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = float(math.sqrt(w * w + x * x + y * y + z * z))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rotation_to_rotmat(r: object) -> np.ndarray:
    if isinstance(r, np.ndarray) and r.shape == (4,):
        x, y, z, w = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
        return _quat_wxyz_to_rotmat(w, x, y, z)
    for attr in ("w", "x", "y", "z"):
        if not hasattr(r, attr):
            raise TypeError(f"unsupported rotation type: {type(r)}")
    w = float(getattr(r, "w"))
    x = float(getattr(r, "x"))
    y = float(getattr(r, "y"))
    z = float(getattr(r, "z"))
    return _quat_wxyz_to_rotmat(w, x, y, z)


def _np_to_ros_image(rgb_or_depth: np.ndarray, encoding: str):
    from sensor_msgs.msg import Image

    msg = Image()
    msg.height = int(rgb_or_depth.shape[0])
    msg.width = int(rgb_or_depth.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    if rgb_or_depth.ndim == 3:
        msg.step = int(rgb_or_depth.shape[1] * rgb_or_depth.shape[2])
    else:
        msg.step = int(rgb_or_depth.shape[1] * rgb_or_depth.dtype.itemsize)
    msg.data = rgb_or_depth.tobytes()
    return msg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default="data")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--frame-map", default="map")
    ap.add_argument("--frame-base", default="base_link")
    ap.add_argument("--topic-pose", default="/habitat/pose")
    ap.add_argument("--topic-rgb", default="/habitat/rgb")
    ap.add_argument("--topic-depth", default="/habitat/depth")
    args = ap.parse_args()

    try:
        import habitat_sim
        import habitat_sim.agent
        from habitat_sim import bindings as hsim
    except Exception as e:
        raise RuntimeError(
            "habitat-sim 不可用。请先安装 requirements-habitat.txt（会从源码编译 habitat-sim）"
        ) from e

    try:
        import rclpy
        from geometry_msgs.msg import PoseStamped, TransformStamped
        from tf2_ros import TransformBroadcaster
    except Exception as e:
        raise RuntimeError(
            "rclpy/tf2_ros 不可用。请使用带 ROS2 site-packages 的 Python 解释器运行（例如创建 .venv 时使用 --system-site-packages）"
        ) from e

    if not os.environ.get("ROS_HOME"):
        os.environ["ROS_HOME"] = "/tmp/ros_home"
        os.makedirs(os.environ["ROS_HOME"], exist_ok=True)
    if not os.environ.get("ROS_LOG_DIR"):
        os.environ["ROS_LOG_DIR"] = "/tmp/ros_log"
        os.makedirs(os.environ["ROS_LOG_DIR"], exist_ok=True)

    data_path = Path(args.data_path)
    test_scenes_dir = ensure_habitat_test_scenes(data_path)
    scene_glb = find_any_scene_glb(test_scenes_dir)

    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = str(scene_glb)
    backend_cfg.gpu_device_id = int(os.environ.get("HABITAT_GPU_DEVICE_ID", "0"))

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

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb, depth]

    sim_cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
    sim = habitat_sim.Simulator(sim_cfg)
    agent = sim.initialize_agent(0)

    rclpy.init()
    node = rclpy.create_node("simulation_habitat_ros2_smoke")
    pub_pose = node.create_publisher(PoseStamped, args.topic_pose, 10)
    pub_rgb = node.create_publisher(
        __import__("sensor_msgs.msg", fromlist=["Image"]).Image, args.topic_rgb, 10
    )
    pub_depth = node.create_publisher(
        __import__("sensor_msgs.msg", fromlist=["Image"]).Image, args.topic_depth, 10
    )
    tfb = TransformBroadcaster(node)

    period = 1.0 / max(float(args.hz), 1e-3)
    for step in range(int(args.steps)):
        rclpy.spin_once(node, timeout_sec=0.01)
        obs = sim.step("move_forward")
        state = agent.get_state()
        R_h = _rotation_to_rotmat(state.rotation)
        pose_ros = habitat_pose_to_ros_pose(state.position, R_h)

        now = node.get_clock().now().to_msg()

        msg_pose = PoseStamped()
        msg_pose.header.stamp = now
        msg_pose.header.frame_id = args.frame_map
        msg_pose.pose.position.x = float(pose_ros.position_xyz[0])
        msg_pose.pose.position.y = float(pose_ros.position_xyz[1])
        msg_pose.pose.position.z = float(pose_ros.position_xyz[2])
        msg_pose.pose.orientation.x = float(pose_ros.quat_xyzw[0])
        msg_pose.pose.orientation.y = float(pose_ros.quat_xyzw[1])
        msg_pose.pose.orientation.z = float(pose_ros.quat_xyzw[2])
        msg_pose.pose.orientation.w = float(pose_ros.quat_xyzw[3])
        pub_pose.publish(msg_pose)

        t = TransformStamped()
        t.header.stamp = now
        t.header.frame_id = args.frame_map
        t.child_frame_id = args.frame_base
        t.transform.translation.x = float(pose_ros.position_xyz[0])
        t.transform.translation.y = float(pose_ros.position_xyz[1])
        t.transform.translation.z = float(pose_ros.position_xyz[2])
        t.transform.rotation.x = float(pose_ros.quat_xyzw[0])
        t.transform.rotation.y = float(pose_ros.quat_xyzw[1])
        t.transform.rotation.z = float(pose_ros.quat_xyzw[2])
        t.transform.rotation.w = float(pose_ros.quat_xyzw[3])
        tfb.sendTransform(t)

        rgb_np = obs["rgb"]
        depth_np = obs["depth"]
        if isinstance(rgb_np, np.ndarray) and rgb_np.dtype != np.uint8:
            rgb_np = rgb_np.astype(np.uint8, copy=False)
        if isinstance(depth_np, np.ndarray) and depth_np.dtype != np.float32:
            depth_np = depth_np.astype(np.float32, copy=False)

        msg_rgb = _np_to_ros_image(rgb_np, "rgba8" if rgb_np.shape[-1] == 4 else "rgb8")
        msg_rgb.header.stamp = now
        msg_rgb.header.frame_id = args.frame_base
        pub_rgb.publish(msg_rgb)

        msg_depth = _np_to_ros_image(depth_np, "32FC1")
        msg_depth.header.stamp = now
        msg_depth.header.frame_id = args.frame_base
        pub_depth.publish(msg_depth)

        node.get_logger().info(
            f"step={step} scene={scene_glb.name} ros_p=({pose_ros.position_xyz[0]:.2f},{pose_ros.position_xyz[1]:.2f},{pose_ros.position_xyz[2]:.2f})"
        )

        time.sleep(period)

    sim.close()
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
