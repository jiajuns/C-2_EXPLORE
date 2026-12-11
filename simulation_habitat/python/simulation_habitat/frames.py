from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np


HABITAT_TO_ROS_R = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def habitat_position_to_ros_xyz(xyz: Iterable[float]) -> Tuple[float, float, float]:
    v = np.asarray(list(xyz), dtype=np.float64).reshape(3)
    out = HABITAT_TO_ROS_R @ v
    return float(out[0]), float(out[1]), float(out[2])


def _rotmat_to_quat_xyzw(R: np.ndarray) -> Tuple[float, float, float, float]:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = float(R[0, 0] + R[1, 1] + R[2, 2])
    if t > 0.0:
        S = np.sqrt(t + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def habitat_rotmat_to_ros_quat_xyzw(R_habitat: np.ndarray) -> Tuple[float, float, float, float]:
    R_habitat = np.asarray(R_habitat, dtype=np.float64).reshape(3, 3)
    T = HABITAT_TO_ROS_R
    R_ros = T @ R_habitat @ T.T
    return _rotmat_to_quat_xyzw(R_ros)


@dataclass(frozen=True)
class Pose3:
    position_xyz: Tuple[float, float, float]
    quat_xyzw: Tuple[float, float, float, float]


def habitat_pose_to_ros_pose(position_xyz: Iterable[float], rotmat_3x3: np.ndarray) -> Pose3:
    p = habitat_position_to_ros_xyz(position_xyz)
    q = habitat_rotmat_to_ros_quat_xyzw(rotmat_3x3)
    return Pose3(position_xyz=p, quat_xyzw=q)

