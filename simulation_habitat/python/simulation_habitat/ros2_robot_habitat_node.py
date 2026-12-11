from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .camera_depth_projection import DEFAULT_CAMERA_DEPTH_MAX_RANGE_M, DEFAULT_LIDAR_MAX_RANGE_M, limit_depth_image_range
from .frames import habitat_pose_to_ros_pose
from .habitat_lidar import HabitatLidarSpec, simulate_lidar_scan
from .lite_visual_env import (
    MapToHabitat,
    _build_habitat_sim,
    _make_ros_sensor_specs,
    _project_habitat_lidar_depth_for_agent,
    _resolve_scene_glb_path,
    _yaw_to_quat_wxyz_yup,
)
from .runtime_scene_config import resolve_runtime_scene_config
from .scene_profile import DEFAULT_SCENE_PROFILE_NAME

CURRENT_WORLD_TOPIC = "/current_world_name"
CURRENT_WORLD_WAIT_TIMEOUT_S = 2.0


def _quat_xyzw_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(math.atan2(siny_cosp, cosy_cosp))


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


def _rotation_to_rotmat(rotation: object) -> np.ndarray:
    if isinstance(rotation, np.ndarray) and rotation.shape == (4,):
        x, y, z, w = (float(rotation[0]), float(rotation[1]), float(rotation[2]), float(rotation[3]))
        return _quat_wxyz_to_rotmat(w, x, y, z)
    for attr in ("w", "x", "y", "z"):
        if not hasattr(rotation, attr):
            raise TypeError(f"unsupported rotation type: {type(rotation)}")
    return _quat_wxyz_to_rotmat(
        float(getattr(rotation, "w")),
        float(getattr(rotation, "x")),
        float(getattr(rotation, "y")),
        float(getattr(rotation, "z")),
    )


def _np_to_ros_image(array: np.ndarray, encoding: str):
    from sensor_msgs.msg import Image

    msg = Image()
    msg.height = int(array.shape[0])
    msg.width = int(array.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    if array.ndim == 3:
        msg.step = int(array.shape[1] * array.shape[2])
    else:
        msg.step = int(array.shape[1] * array.dtype.itemsize)
    msg.data = array.tobytes()
    return msg


def _points_xyz_to_pointcloud2(points_xyz: np.ndarray, frame_id: str):
    from sensor_msgs.msg import PointCloud2, PointField

    pts = np.asarray(points_xyz, dtype=np.float32).reshape((-1, 3))
    msg = PointCloud2()
    msg.header.frame_id = str(frame_id)
    msg.height = 1
    msg.width = int(pts.shape[0])
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = int(msg.point_step * max(msg.width, 0))
    msg.is_dense = bool(msg.width > 0)
    msg.data = pts.astype(np.float32, copy=False).tobytes()
    return msg


def _map_points_to_robot_lidar_frame(
    points_xyz_map: np.ndarray,
    pose_xy_yaw: Tuple[float, float, float],
    *,
    sensor_height_m: float,
) -> np.ndarray:
    pts = np.asarray(points_xyz_map, dtype=np.float32).reshape((-1, 3))
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    x_m, y_m, yaw_rad = (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2]))
    dx = pts[:, 0] - x_m
    dy = pts[:, 1] - y_m
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    out = np.empty((pts.shape[0], 3), dtype=np.float32)
    out[:, 0] = c * dx + s * dy
    out[:, 1] = -s * dx + c * dy
    out[:, 2] = pts[:, 2] - float(sensor_height_m)
    return out


def _ros_xy_to_internal_map_xy(x_m: float, y_m: float) -> Tuple[float, float]:
    # The shared Habitat 2D utilities in this repo currently use an internal
    # map plane convention where map_x aligns with -ROS y and map_y aligns with
    # -ROS x. Convert ROS world/odom planar coordinates before applying the
    # standard map->Habitat alignment.
    return float(-y_m), float(-x_m)


def _ros_pose_to_internal_map_pose(pose_xy_yaw: Tuple[float, float, float]) -> Tuple[float, float, float]:
    map_x, map_y = _ros_xy_to_internal_map_xy(float(pose_xy_yaw[0]), float(pose_xy_yaw[1]))
    return map_x, map_y, float(pose_xy_yaw[2])


def _internal_map_points_to_ros_world(points_xyz_map: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_xyz_map, dtype=np.float32).reshape((-1, 3))
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    out = np.empty((pts.shape[0], 3), dtype=np.float32)
    out[:, 0] = -pts[:, 1]
    out[:, 1] = -pts[:, 0]
    out[:, 2] = pts[:, 2]
    return out


def _internal_map_points_to_robot_lidar_frame_ros(
    points_xyz_map: np.ndarray,
    pose_xy_yaw_ros: Tuple[float, float, float],
    *,
    sensor_height_m: float,
) -> np.ndarray:
    points_xyz_ros_world = _internal_map_points_to_ros_world(points_xyz_map)
    return _map_points_to_robot_lidar_frame(
        points_xyz_ros_world,
        pose_xy_yaw_ros,
        sensor_height_m=sensor_height_m,
    )


def _has_nonempty_text(value: object) -> bool:
    return value is not None and str(value).strip() != ""


def _scene_resolution_requested(args: argparse.Namespace) -> bool:
    return any(
        _has_nonempty_text(getattr(args, name, None))
        for name in ("scene_profile", "world_name", "scene_glb", "map_yaml", "alignment_yaml")
    )


def _wait_for_world_name_message(rclpy_module, *, topic: str, timeout_s: float) -> Optional[str]:
    try:
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
        from std_msgs.msg import String
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("rclpy/std_msgs are unavailable") from exc

    wait_timeout_s = max(float(timeout_s), 0.0)
    if wait_timeout_s <= 0.0:
        return None

    node = Node("simulation_habitat_world_name_probe")
    world_name_holder: dict[str, Optional[str]] = {"value": None}
    latching_qos = QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    def _on_world_name(msg: String) -> None:
        world_name = str(msg.data).strip()
        if world_name:
            world_name_holder["value"] = world_name

    subscription = node.create_subscription(String, topic, _on_world_name, latching_qos)
    deadline = time.monotonic() + wait_timeout_s
    try:
        while rclpy_module.ok() and time.monotonic() < deadline and world_name_holder["value"] is None:
            remaining = max(deadline - time.monotonic(), 0.0)
            rclpy_module.spin_once(node, timeout_sec=min(0.1, remaining))
    finally:
        try:
            node.destroy_subscription(subscription)
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
    return world_name_holder["value"]


class RobotLocalHabitatNode:
    def __init__(self, args):
        try:
            import rclpy
            from rclpy.node import Node
            from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
            from geometry_msgs.msg import PoseStamped
            from nav_msgs.msg import Odometry
            from sensor_msgs.msg import Image, PointCloud2
            from std_msgs.msg import String
        except Exception as e:  # pragma: no cover
            raise RuntimeError("rclpy/ROS messages are unavailable") from e

        self._rclpy = rclpy
        self._PoseStamped = PoseStamped
        self._Odometry = Odometry

        self.node = Node(
            "simulation_habitat_robot_local",
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True,
        )

        self.node.declare_parameter("odom_topic", args.odom_topic)
        self.node.declare_parameter("rgb_topic", args.rgb_topic)
        self.node.declare_parameter("depth_topic", args.depth_topic)
        self.node.declare_parameter("aligned_depth_topic", args.aligned_depth_topic)
        self.node.declare_parameter("pose_topic", args.pose_topic)
        self.node.declare_parameter("depth_source", args.depth_source)
        self.node.declare_parameter("camera_depth_max_range_m", args.camera_depth_max_range_m)
        self.node.declare_parameter("lidar_source", args.lidar_source)
        self.node.declare_parameter("lidar_pointcloud_topic", args.lidar_pointcloud_topic)
        self.node.declare_parameter("lidar_frame", args.lidar_frame)
        self.node.declare_parameter("visual_frame", args.visual_frame)
        self.node.declare_parameter("frame_habitat", args.frame_habitat)
        self.node.declare_parameter("width", args.width)
        self.node.declare_parameter("height", args.height)
        self.node.declare_parameter("rate_hz", args.rate_hz)
        self.node.declare_parameter("map_to_habitat_tx_m", args.tx)
        self.node.declare_parameter("map_to_habitat_tz_m", args.tz)
        self.node.declare_parameter("map_to_habitat_yaw_rad", args.yaw)
        self.node.declare_parameter("map_to_habitat_ground_y_m", args.ground_y)
        self.node.declare_parameter("lidar_num_azimuth_beams", args.lidar_num_azimuth_beams)
        self.node.declare_parameter("lidar_num_elevation_beams", args.lidar_num_elevation_beams)
        self.node.declare_parameter("lidar_min_elevation_deg", args.lidar_min_elevation_deg)
        self.node.declare_parameter("lidar_max_elevation_deg", args.lidar_max_elevation_deg)
        self.node.declare_parameter("lidar_max_range_m", args.lidar_max_range_m)
        self.node.declare_parameter("lidar_min_range_m", args.lidar_min_range_m)
        self.node.declare_parameter("lidar_sensor_height_m", args.lidar_sensor_height_m)
        self.node.declare_parameter("lidar_buffer_distance_m", args.lidar_buffer_distance_m)

        self.odom_topic = str(self.node.get_parameter("odom_topic").value)
        self.rgb_topic = str(self.node.get_parameter("rgb_topic").value)
        self.depth_topic = str(self.node.get_parameter("depth_topic").value)
        self.aligned_depth_topic = str(self.node.get_parameter("aligned_depth_topic").value)
        self.pose_topic = str(self.node.get_parameter("pose_topic").value)
        self.depth_source = str(self.node.get_parameter("depth_source").value)
        self.camera_depth_max_range_m = float(self.node.get_parameter("camera_depth_max_range_m").value)
        self.lidar_source = str(self.node.get_parameter("lidar_source").value)
        self.lidar_pointcloud_topic = str(self.node.get_parameter("lidar_pointcloud_topic").value)
        self.lidar_frame = str(self.node.get_parameter("lidar_frame").value)
        self.visual_frame = str(self.node.get_parameter("visual_frame").value)
        self.frame_habitat = str(self.node.get_parameter("frame_habitat").value)
        self.width = int(self.node.get_parameter("width").value)
        self.height = int(self.node.get_parameter("height").value)
        self.rate_hz = float(self.node.get_parameter("rate_hz").value)
        self.map_to_habitat = MapToHabitat(
            tx_m=float(self.node.get_parameter("map_to_habitat_tx_m").value),
            tz_m=float(self.node.get_parameter("map_to_habitat_tz_m").value),
            yaw_rad=float(self.node.get_parameter("map_to_habitat_yaw_rad").value),
            ground_y_m=float(self.node.get_parameter("map_to_habitat_ground_y_m").value),
        )
        if self.lidar_source not in {"gazebo", "habitat"}:
            raise ValueError(f"unsupported lidar_source={self.lidar_source!r}")
        if self.depth_source not in {"camera", "lidar_projected"}:
            raise ValueError(f"unsupported depth_source={self.depth_source!r}")

        self.lidar_spec = HabitatLidarSpec(
            num_azimuth_beams=int(self.node.get_parameter("lidar_num_azimuth_beams").value),
            num_elevation_beams=int(self.node.get_parameter("lidar_num_elevation_beams").value),
            min_elevation_deg=float(self.node.get_parameter("lidar_min_elevation_deg").value),
            max_elevation_deg=float(self.node.get_parameter("lidar_max_elevation_deg").value),
            max_range_m=float(self.node.get_parameter("lidar_max_range_m").value),
            min_range_m=float(self.node.get_parameter("lidar_min_range_m").value),
            sensor_height_m=float(self.node.get_parameter("lidar_sensor_height_m").value),
            buffer_distance_m=float(self.node.get_parameter("lidar_buffer_distance_m").value),
        )

        scene_glb = _resolve_scene_glb_path(args.data_path, args.scene_glb)
        self.sim, self.agents = _build_habitat_sim(
            scene_glb_path=Path(scene_glb),
            width=self.width,
            height=self.height,
            gpu_device_id=args.gpu_device_id,
            num_agents=1,
            enable_physics=self.lidar_source == "habitat" or self.depth_source == "lidar_projected",
            sensor_specs_builder=lambda habitat_sim, hsim, width, height: _make_ros_sensor_specs(
                habitat_sim,
                hsim,
                width=width,
                height=height,
                camera_depth_max_range_m=self.camera_depth_max_range_m,
            ),
        )
        self.agent = self.agents[0]
        self.latest_pose_xy_yaw: Optional[Tuple[float, float, float]] = None
        self.latest_odom_stamp = None
        self.current_world_name = str(args.world_name or "").strip()

        self.node.create_subscription(self._Odometry, self.odom_topic, self._on_odom, 10)
        self.pose_pub = self.node.create_publisher(PoseStamped, self.pose_topic, 10)
        self.rgb_pub = self.node.create_publisher(Image, self.rgb_topic, 10)
        self.depth_pub = self.node.create_publisher(Image, self.depth_topic, 10)
        self.aligned_depth_pub = (
            self.depth_pub
            if self.aligned_depth_topic == self.depth_topic
            else self.node.create_publisher(Image, self.aligned_depth_topic, 10)
        )
        world_name_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.current_world_pub = self.node.create_publisher(String, CURRENT_WORLD_TOPIC, world_name_qos)
        self.lidar_pub = None
        if self.lidar_source == "habitat":
            self.lidar_pub = self.node.create_publisher(PointCloud2, self.lidar_pointcloud_topic, 10)
        if self.current_world_name:
            world_msg = String()
            world_msg.data = self.current_world_name
            self.current_world_pub.publish(world_msg)

        self.timer = self.node.create_timer(1.0 / max(self.rate_hz, 1e-3), self._on_timer)
        self.node.get_logger().info(
            f"RobotLocalHabitatNode ready: domain={os.environ.get('ROS_DOMAIN_ID', '')}, "
            f"odom_topic={self.odom_topic}, lidar_source={self.lidar_source}, "
            f"depth_source={self.depth_source}, aligned_depth_topic={self.aligned_depth_topic}, "
            f"world_name={args.world_name or '<none>'}, scene_glb={Path(scene_glb).name}"
        )
        if self.current_world_name:
            self.node.get_logger().info(
                f"latched {CURRENT_WORLD_TOPIC}={self.current_world_name}"
            )

    def _on_odom(self, msg) -> None:
        pose = msg.pose.pose
        yaw = _quat_xyzw_to_yaw(
            float(pose.orientation.x),
            float(pose.orientation.y),
            float(pose.orientation.z),
            float(pose.orientation.w),
        )
        self.latest_pose_xy_yaw = (float(pose.position.x), float(pose.position.y), float(yaw))
        self.latest_odom_stamp = msg.header.stamp

    def _sync_agent_pose(self, pose_xy_yaw: Tuple[float, float, float]) -> None:
        x_m, y_m, yaw_m = _ros_pose_to_internal_map_pose(pose_xy_yaw)
        c = math.cos(self.map_to_habitat.yaw_rad)
        s = math.sin(self.map_to_habitat.yaw_rad)
        hx = self.map_to_habitat.tx_m + c * x_m - s * y_m
        hz = self.map_to_habitat.tz_m + s * x_m + c * y_m
        hyaw = float(self.map_to_habitat.yaw_rad + yaw_m)
        quat = _yaw_to_quat_wxyz_yup(hyaw)

        state = self.agent.get_state()
        state.position = np.array([hx, float(self.map_to_habitat.ground_y_m), hz], dtype=np.float32)
        if quat is not None:
            state.rotation = quat
        self.agent.set_state(state)

    def _publish_pose(self, stamp_msg) -> None:
        agent_state = self.agent.get_state()
        rotmat = _rotation_to_rotmat(agent_state.rotation)
        pose_ros = habitat_pose_to_ros_pose(agent_state.position, rotmat)
        msg = self._PoseStamped()
        msg.header.stamp = stamp_msg
        msg.header.frame_id = self.frame_habitat
        msg.pose.position.x = float(pose_ros.position_xyz[0])
        msg.pose.position.y = float(pose_ros.position_xyz[1])
        msg.pose.position.z = float(pose_ros.position_xyz[2])
        msg.pose.orientation.x = float(pose_ros.quat_xyzw[0])
        msg.pose.orientation.y = float(pose_ros.quat_xyzw[1])
        msg.pose.orientation.z = float(pose_ros.quat_xyzw[2])
        msg.pose.orientation.w = float(pose_ros.quat_xyzw[3])
        self.pose_pub.publish(msg)

    def _publish_images(self, pose_xy_yaw: Tuple[float, float, float], stamp_msg) -> None:
        sensor_obs = self.sim.get_sensor_observations()
        rgb = sensor_obs.get("rgb")
        if isinstance(rgb, np.ndarray):
            if rgb.dtype != np.uint8:
                rgb = rgb.astype(np.uint8, copy=False)
            rgb_msg = _np_to_ros_image(rgb, "rgba8" if rgb.ndim == 3 and rgb.shape[-1] == 4 else "rgb8")
            rgb_msg.header.stamp = stamp_msg
            rgb_msg.header.frame_id = self.visual_frame
            self.rgb_pub.publish(rgb_msg)

        depth = None
        if self.depth_source == "lidar_projected":
            depth = _project_habitat_lidar_depth_for_agent(
                sim=self.sim,
                agent=self.agent,
                lidar_max_range_m=self.lidar_spec.max_range_m,
                invalid_value=0.0,
            )
        else:
            depth = sensor_obs.get("depth")

        if isinstance(depth, np.ndarray):
            if self.depth_source != "lidar_projected":
                depth = limit_depth_image_range(
                    depth,
                    max_depth_m=self.camera_depth_max_range_m,
                    invalid_value=0.0,
                )
            if depth.dtype != np.float32:
                depth = depth.astype(np.float32, copy=False)
            depth_msg = _np_to_ros_image(depth, "32FC1")
            depth_msg.header.stamp = stamp_msg
            depth_msg.header.frame_id = self.visual_frame
            self.depth_pub.publish(depth_msg)
            if self.aligned_depth_pub is not self.depth_pub:
                aligned_depth_msg = _np_to_ros_image(depth, "32FC1")
                aligned_depth_msg.header.stamp = stamp_msg
                aligned_depth_msg.header.frame_id = self.visual_frame
                self.aligned_depth_pub.publish(aligned_depth_msg)

    def _publish_lidar(self, pose_xy_yaw: Tuple[float, float, float], stamp_msg) -> None:
        if self.lidar_pub is None:
            return
        pose_xy_yaw_map = _ros_pose_to_internal_map_pose(pose_xy_yaw)
        scan = simulate_lidar_scan(
            self.sim,
            pose_xy_yaw=pose_xy_yaw_map,
            map_to_habitat=self.map_to_habitat,
            spec=self.lidar_spec,
        )
        local_points = _internal_map_points_to_robot_lidar_frame_ros(
            scan.points_xyz_map,
            pose_xy_yaw,
            sensor_height_m=self.lidar_spec.sensor_height_m,
        )
        msg = _points_xyz_to_pointcloud2(local_points, self.lidar_frame)
        msg.header.stamp = stamp_msg
        self.lidar_pub.publish(msg)

    def _on_timer(self) -> None:
        if self.latest_pose_xy_yaw is None:
            return
        self._sync_agent_pose(self.latest_pose_xy_yaw)
        stamp_msg = self.latest_odom_stamp
        if stamp_msg is None or (
            int(getattr(stamp_msg, "sec", 0)) == 0
            and int(getattr(stamp_msg, "nanosec", 0)) == 0
        ):
            stamp_msg = self.node.get_clock().now().to_msg()
        self._publish_pose(stamp_msg)
        self._publish_images(self.latest_pose_xy_yaw, stamp_msg)
        if self.lidar_source == "habitat":
            self._publish_lidar(self.latest_pose_xy_yaw, stamp_msg)

    def spin(self) -> int:
        try:
            self._rclpy.spin(self.node)
            return 0
        except Exception as exc:
            if exc.__class__.__name__ != "ExternalShutdownException":
                raise
            return 0
        finally:
            self.sim.close()
            try:
                self.node.destroy_node()
            except Exception:
                pass
            try:
                if self._rclpy.ok():
                    self._rclpy.shutdown()
            except Exception:
                pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default="data")
    ap.add_argument("--scene-profile", default=None)
    ap.add_argument("--world-name", "--world", dest="world_name", default=None)
    ap.add_argument("--scene-glb", default=None)
    ap.add_argument("--map-yaml", default=None)
    ap.add_argument("--alignment-yaml", default=None)
    ap.add_argument("--odom-topic", default="/truth_odom")
    ap.add_argument("--rgb-topic", default="/camera/color/image_raw")
    ap.add_argument("--depth-topic", default="/camera/depth/image_raw")
    ap.add_argument("--aligned-depth-topic", default="/camera/aligned_depth_to_color/image_raw")
    ap.add_argument("--pose-topic", default="/habitat/pose")
    ap.add_argument("--depth-source", choices=("camera", "lidar_projected"), default="camera")
    ap.add_argument("--camera-depth-max-range-m", type=float, default=DEFAULT_CAMERA_DEPTH_MAX_RANGE_M)
    ap.add_argument("--lidar-source", choices=("gazebo", "habitat"), default="gazebo")
    ap.add_argument("--lidar-pointcloud-topic", default="/livox/lidar/pointcloud")
    ap.add_argument("--lidar-frame", default="livox_frame")
    ap.add_argument("--visual-frame", default="base_link")
    ap.add_argument("--frame-habitat", default="habitat_scene")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--rate-hz", type=float, default=5.0)
    ap.add_argument("--gpu-device-id", type=int, default=0)
    ap.add_argument("--tx", type=float, default=None)
    ap.add_argument("--tz", type=float, default=None)
    ap.add_argument("--yaw", type=float, default=None)
    ap.add_argument("--ground-y", type=float, default=None)
    ap.add_argument("--lidar-num-azimuth-beams", type=int, default=256)
    ap.add_argument("--lidar-num-elevation-beams", type=int, default=24)
    ap.add_argument("--lidar-min-elevation-deg", type=float, default=-12.0)
    ap.add_argument("--lidar-max-elevation-deg", type=float, default=55.0)
    ap.add_argument("--lidar-max-range-m", type=float, default=DEFAULT_LIDAR_MAX_RANGE_M)
    ap.add_argument("--lidar-min-range-m", type=float, default=0.05)
    ap.add_argument("--lidar-sensor-height-m", type=float, default=0.15)
    ap.add_argument("--lidar-buffer-distance-m", type=float, default=0.02)
    args = ap.parse_args()

    if not os.environ.get("ROS_HOME"):
        os.environ["ROS_HOME"] = "/tmp/ros_home"
        os.makedirs(os.environ["ROS_HOME"], exist_ok=True)
    if not os.environ.get("ROS_LOG_DIR"):
        os.environ["ROS_LOG_DIR"] = "/tmp/ros_log"
        os.makedirs(os.environ["ROS_LOG_DIR"], exist_ok=True)

    try:
        import rclpy
    except Exception as e:  # pragma: no cover
        raise RuntimeError("rclpy is unavailable") from e

    rclpy.init()
    node = None
    try:
        if not _scene_resolution_requested(args):
            topic_world_name = _wait_for_world_name_message(
                rclpy,
                topic=CURRENT_WORLD_TOPIC,
                timeout_s=CURRENT_WORLD_WAIT_TIMEOUT_S,
            )
            if topic_world_name:
                args.world_name = topic_world_name
                print(
                    f"simulation_habitat: resolved world_name from {CURRENT_WORLD_TOPIC}: {topic_world_name}",
                    flush=True,
                )

        resolved_scene = resolve_runtime_scene_config(
            data_path=args.data_path,
            scene_profile=args.scene_profile,
            world_name=args.world_name,
            scene_glb=args.scene_glb,
            map_yaml=args.map_yaml,
            alignment_yaml=args.alignment_yaml,
            tx_m=args.tx,
            tz_m=args.tz,
            yaw_rad=args.yaw,
            ground_y_m=args.ground_y,
        )
        args.scene_profile = resolved_scene.scene_profile_name or args.scene_profile or DEFAULT_SCENE_PROFILE_NAME
        args.world_name = resolved_scene.world_name or args.world_name
        args.scene_glb = str(resolved_scene.scene_glb) if resolved_scene.scene_glb is not None else None
        args.map_yaml = str(resolved_scene.map_yaml) if resolved_scene.map_yaml is not None else None
        args.tx = float(resolved_scene.map_to_habitat.tx_m)
        args.tz = float(resolved_scene.map_to_habitat.tz_m)
        args.yaw = float(resolved_scene.map_to_habitat.yaw_rad)
        args.ground_y = float(resolved_scene.map_to_habitat.ground_y_m)

        node = RobotLocalHabitatNode(args)
        return node.spin()
    finally:
        if node is None:
            try:
                if rclpy.ok():
                    rclpy.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
