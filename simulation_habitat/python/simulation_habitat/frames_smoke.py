from __future__ import annotations

import numpy as np

from .frames import HABITAT_TO_ROS_R, habitat_pose_to_ros_pose


def main() -> int:
    R = HABITAT_TO_ROS_R
    should_be_I = R @ R.T
    if not np.allclose(should_be_I, np.eye(3), atol=1e-9):
        raise RuntimeError(f"rotation not orthonormal: {should_be_I}")
    if not np.isclose(float(np.linalg.det(R)), 1.0, atol=1e-9):
        raise RuntimeError(f"rotation det != 1: det={np.linalg.det(R)}")

    p_h = (1.0, 2.0, 3.0)
    R_h = np.eye(3, dtype=np.float64)
    p = habitat_pose_to_ros_pose(p_h, R_h)
    print("habitat_p", p_h, "-> ros_p", p.position_xyz)
    print("ros_q_xyzw", p.quat_xyzw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

