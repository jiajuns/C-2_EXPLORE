from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import yaml


def _yaw_to_quat_xyzw(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * float(yaw)
    return 0.0, 0.0, float(math.sin(half)), float(math.cos(half))


@dataclass(frozen=True)
class MapMeta:
    resolution: float
    origin_xyz_yaw: Tuple[float, float, float, float]


def _load_map_meta(map_yaml: Path) -> MapMeta:
    y = yaml.safe_load(map_yaml.read_text(encoding="utf-8"))
    resolution = float(y["resolution"])
    origin = y.get("origin", [0.0, 0.0, 0.0])
    ox, oy, oyaw = float(origin[0]), float(origin[1]), float(origin[2])
    return MapMeta(resolution=resolution, origin_xyz_yaw=(ox, oy, 0.0, oyaw))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--frame-map", default="map")
    ap.add_argument("--frame-base", default="base_link")
    ap.add_argument("--topic-map", default="/habitat_lite/map")
    ap.add_argument("--topic-pose", default="/habitat_lite/pose")
    ap.add_argument("--rate-hz", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--always-frontier-0", action="store_true")
    args = ap.parse_args()

    from st_entrygraph_lite.env import EntryGraphLiteEnv

    try:
        import rclpy
        from geometry_msgs.msg import PoseStamped, TransformStamped
        from nav_msgs.msg import OccupancyGrid
        from tf2_ros import TransformBroadcaster
    except Exception as e:
        raise RuntimeError(
            "rclpy/tf2_ros 不可用。请使用带 ROS2 site-packages 的 Python 解释器运行（例如创建 .venv 时使用 --system-site-packages）"
        ) from e

    ros_home = os.environ.get("ROS_HOME")
    ros_log_dir = os.environ.get("ROS_LOG_DIR")
    if not ros_home:
        os.environ["ROS_HOME"] = "/tmp/ros_home"
        os.makedirs(os.environ["ROS_HOME"], exist_ok=True)
    if not ros_log_dir:
        os.environ["ROS_LOG_DIR"] = "/tmp/ros_log"
        os.makedirs(os.environ["ROS_LOG_DIR"], exist_ok=True)

    rclpy.init()
    node = rclpy.create_node("simulation_habitat_entrygraph_lite")

    map_yaml = Path(args.map)
    meta = _load_map_meta(map_yaml)
    env = EntryGraphLiteEnv(map_yaml=str(map_yaml))
    obs = env.reset()

    pub_map = node.create_publisher(OccupancyGrid, args.topic_map, 1)
    pub_pose = node.create_publisher(PoseStamped, args.topic_pose, 10)
    tfb = TransformBroadcaster(node)

    grid0 = obs["occupancy"]
    height, width = int(grid0.shape[0]), int(grid0.shape[1])
    origin_q = _yaw_to_quat_xyzw(meta.origin_xyz_yaw[3])

    msg_map = OccupancyGrid()
    msg_map.header.frame_id = args.frame_map
    msg_map.info.resolution = float(meta.resolution)
    msg_map.info.width = width
    msg_map.info.height = height
    msg_map.info.origin.position.x = float(meta.origin_xyz_yaw[0])
    msg_map.info.origin.position.y = float(meta.origin_xyz_yaw[1])
    msg_map.info.origin.position.z = float(meta.origin_xyz_yaw[2])
    msg_map.info.origin.orientation.x = float(origin_q[0])
    msg_map.info.origin.orientation.y = float(origin_q[1])
    msg_map.info.origin.orientation.z = float(origin_q[2])
    msg_map.info.origin.orientation.w = float(origin_q[3])

    step = 0
    dt = 1.0 / max(float(args.rate_hz), 1e-3)
    next_pub_time = node.get_clock().now()

    while rclpy.ok() and step < int(args.max_steps):
        rclpy.spin_once(node, timeout_sec=0.1)
        now = node.get_clock().now()
        if now < next_pub_time:
            continue
        next_pub_time = now + rclpy.time.Duration(seconds=dt)

        frontiers = obs["frontiers"]
        if frontiers:
            idx = 0 if args.always_frontier_0 else int(step % len(frontiers))
            obs, _, _, _ = env.step_to_frontier(idx)

        grid = obs["occupancy"].astype(np.int16)
        data = np.where(grid == 1, 100, np.where(grid == 0, 0, -1)).astype(np.int8)

        msg_map.header.stamp = now.to_msg()
        msg_map.data = data.ravel(order="C").tolist()
        pub_map.publish(msg_map)

        x, y, yaw = obs["pose"]
        q = _yaw_to_quat_xyzw(yaw)
        msg_pose = PoseStamped()
        msg_pose.header.stamp = now.to_msg()
        msg_pose.header.frame_id = args.frame_map
        msg_pose.pose.position.x = float(x)
        msg_pose.pose.position.y = float(y)
        msg_pose.pose.position.z = 0.0
        msg_pose.pose.orientation.x = float(q[0])
        msg_pose.pose.orientation.y = float(q[1])
        msg_pose.pose.orientation.z = float(q[2])
        msg_pose.pose.orientation.w = float(q[3])
        pub_pose.publish(msg_pose)

        t = TransformStamped()
        t.header.stamp = now.to_msg()
        t.header.frame_id = args.frame_map
        t.child_frame_id = args.frame_base
        t.transform.translation.x = float(x)
        t.transform.translation.y = float(y)
        t.transform.translation.z = 0.0
        t.transform.rotation.x = float(q[0])
        t.transform.rotation.y = float(q[1])
        t.transform.rotation.z = float(q[2])
        t.transform.rotation.w = float(q[3])
        tfb.sendTransform(t)

        if frontiers:
            node.get_logger().info(f"step={step} frontiers={len(frontiers)} pose=({x:.2f},{y:.2f},{yaw:.2f})")
        else:
            node.get_logger().info(f"step={step} frontiers=0 pose=({x:.2f},{y:.2f},{yaw:.2f})")

        step += 1

    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
