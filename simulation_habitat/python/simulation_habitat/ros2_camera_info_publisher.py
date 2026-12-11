from __future__ import annotations

import argparse
import math
import os


def _make_camera_info_msg(width: int, height: int, *, frame_id: str, hfov_deg: float):
    from sensor_msgs.msg import CameraInfo

    w = max(int(width), 1)
    h = max(int(height), 1)
    hfov_rad = math.radians(float(hfov_deg))
    fx = float(w / (2.0 * math.tan(hfov_rad / 2.0)))
    fy = fx
    cx = float((w - 1) / 2.0)
    cy = float((h - 1) / 2.0)

    msg = CameraInfo()
    msg.width = w
    msg.height = h
    msg.distortion_model = "plumb_bob"
    msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg.k = [
        fx, 0.0, cx,
        0.0, fy, cy,
        0.0, 0.0, 1.0,
    ]
    msg.r = [
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    ]
    msg.p = [
        fx, 0.0, cx, 0.0,
        0.0, fy, cy, 0.0,
        0.0, 0.0, 1.0, 0.0,
    ]
    msg.header.frame_id = str(frame_id)
    return msg


class RobotLocalCameraInfoPublisher:
    def __init__(self, args):
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import CameraInfo
        from nav_msgs.msg import Odometry

        self._rclpy = rclpy
        rclpy.init(args=None)
        self.node = Node("simulation_habitat_camera_info")
        self.odom_topic = str(args.odom_topic)
        self.color_topic = str(args.color_camera_info_topic)
        self.depth_topic = str(args.depth_camera_info_topic)
        self.aligned_depth_topic = str(args.aligned_depth_camera_info_topic)
        self.frame_id = str(args.frame_id)
        self.rate_hz = max(float(args.rate_hz), 1e-3)
        self.latest_odom_stamp = None

        self.color_pub = self.node.create_publisher(CameraInfo, self.color_topic, 10)
        self.depth_pub = self.node.create_publisher(CameraInfo, self.depth_topic, 10)
        self.aligned_depth_pub = (
            self.depth_pub
            if self.aligned_depth_topic == self.depth_topic
            else self.node.create_publisher(CameraInfo, self.aligned_depth_topic, 10)
        )
        self.node.create_subscription(Odometry, self.odom_topic, self._on_odom, 10)
        self.color_msg = _make_camera_info_msg(
            args.width,
            args.height,
            frame_id=self.frame_id,
            hfov_deg=float(args.hfov_deg),
        )
        self.depth_msg = _make_camera_info_msg(
            args.width,
            args.height,
            frame_id=self.frame_id,
            hfov_deg=float(args.hfov_deg),
        )
        self.aligned_depth_msg = _make_camera_info_msg(
            args.width,
            args.height,
            frame_id=self.frame_id,
            hfov_deg=float(args.hfov_deg),
        )
        self.timer = self.node.create_timer(1.0 / self.rate_hz, self._on_timer)
        self.node.get_logger().info(
            "RobotLocalCameraInfoPublisher ready: "
            f"domain={os.environ.get('ROS_DOMAIN_ID', '')}, "
            f"odom_topic={self.odom_topic}, "
            f"color_topic={self.color_topic}, depth_topic={self.depth_topic}, "
            f"aligned_depth_topic={self.aligned_depth_topic}"
        )

    def _on_odom(self, msg) -> None:
        self.latest_odom_stamp = msg.header.stamp

    def _on_timer(self) -> None:
        stamp_msg = self.latest_odom_stamp
        if stamp_msg is None or (
            int(getattr(stamp_msg, "sec", 0)) == 0
            and int(getattr(stamp_msg, "nanosec", 0)) == 0
        ):
            stamp_msg = self.node.get_clock().now().to_msg()
        self.color_msg.header.stamp = stamp_msg
        self.depth_msg.header.stamp = stamp_msg
        self.aligned_depth_msg.header.stamp = stamp_msg
        self.color_pub.publish(self.color_msg)
        self.depth_pub.publish(self.depth_msg)
        if self.aligned_depth_pub is not self.depth_pub:
            self.aligned_depth_pub.publish(self.aligned_depth_msg)

    def spin(self) -> int:
        try:
            self._rclpy.spin(self.node)
            return 0
        except Exception as exc:
            if exc.__class__.__name__ != "ExternalShutdownException":
                raise
            return 0
        finally:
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
    ap.add_argument("--odom-topic", default="/odom")
    ap.add_argument("--color-camera-info-topic", default="/camera/color/camera_info")
    ap.add_argument("--depth-camera-info-topic", default="/camera/depth/camera_info")
    ap.add_argument("--aligned-depth-camera-info-topic", default="/camera/aligned_depth_to_color/camera_info")
    ap.add_argument("--frame-id", default="base_link")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--hfov-deg", type=float, default=90.0)
    ap.add_argument("--rate-hz", type=float, default=5.0)
    node = RobotLocalCameraInfoPublisher(ap.parse_args())
    return node.spin()


if __name__ == "__main__":
    raise SystemExit(main())
