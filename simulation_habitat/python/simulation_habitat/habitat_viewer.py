from __future__ import annotations

import argparse
import ctypes
import importlib.util
import math
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

flags = sys.getdlopenflags()
sys.setdlopenflags(flags | ctypes.RTLD_GLOBAL)

import magnum as mn
import numpy as np
from habitat_sim.utils.common import quat_from_angle_axis
from habitat_sim.utils.settings import default_sim_settings

from .scene_profile import DEFAULT_SCENE_PROFILE_NAME, ViewerPose, get_scene_profile


def _simulation_habitat_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_official_viewer_module():
    viewer_path = _simulation_habitat_root() / "_habitat_sim_src" / "examples" / "viewer.py"
    spec = importlib.util.spec_from_file_location("simulation_habitat_official_viewer", viewer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load Habitat viewer from {viewer_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_viewer_module = _load_official_viewer_module()
_BaseViewer = _viewer_module.HabitatSimInteractiveViewer

_ROBOT_MARKER_COLORS = (
    mn.Color4(0.15, 0.95, 0.25, 1.0),
    mn.Color4(0.15, 0.65, 1.0, 1.0),
    mn.Color4(1.0, 0.72, 0.15, 1.0),
    mn.Color4(1.0, 0.35, 0.25, 1.0),
    mn.Color4(0.85, 0.25, 1.0, 1.0),
)
_VIEWER_TEXT_CAPACITY = 1024


class _GazeboModelPoseTracker:
    def __init__(
        self,
        *,
        robot_names: Dict[str, str],
    ) -> None:
        self._robot_names = {str(robot_name): str(model_name) for robot_name, model_name in robot_names.items()}
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest_poses: Dict[str, tuple[float, float, float, float]] = {}
        self._last_update_monotonic: Optional[float] = None
        self._last_error: Optional[str] = None

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    @property
    def last_update_monotonic(self) -> Optional[float]:
        with self._lock:
            return self._last_update_monotonic

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="viewer-gz-pose-tracker", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def latest_poses(self) -> Dict[str, tuple[float, float, float, float]]:
        with self._lock:
            return dict(self._latest_poses)

    def source_for_robot(self, robot_name: str) -> Optional[str]:
        name = str(robot_name)
        with self._lock:
            if name in self._latest_poses:
                return "gz"
        return None

    def _run(self) -> None:
        if shutil.which("gz") is None:
            with self._lock:
                self._last_error = "gz CLI not found"
            return
        while not self._stop_event.is_set():
            any_success = False
            for robot_name, model_name in self._robot_names.items():
                try:
                    pose = self._query_gazebo_pose(model_name)
                except Exception as exc:
                    with self._lock:
                        self._last_error = f"{type(exc).__name__}: {exc}"
                    continue
                if pose is None:
                    continue
                any_success = True
                with self._lock:
                    self._latest_poses[str(robot_name)] = pose
                    self._last_update_monotonic = time.monotonic()
                    self._last_error = None
            if not any_success:
                time.sleep(0.25)
            else:
                time.sleep(0.1)

    @staticmethod
    def _query_gazebo_pose(robot_name: str) -> Optional[tuple[float, float, float, float]]:
        proc = subprocess.run(
            ["gz", "model", "-m", str(robot_name), "-p"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if proc.returncode != 0:
            stderr = proc.stderr.strip()
            stdout = proc.stdout.strip()
            detail = stderr or stdout
            if detail:
                raise RuntimeError(detail)
            return None
        fields = proc.stdout.strip().split()
        if len(fields) != 6:
            return None
        x_m, y_m, z_m, _roll_rad, _pitch_rad, yaw_rad = (float(v) for v in fields)
        return x_m, y_m, z_m, yaw_rad


def _map_pose_to_habitat_xy(scene_profile, x_m: float, y_m: float) -> tuple[float, float]:
    map_x = -float(y_m)
    map_y = -float(x_m)
    alignment = scene_profile.alignment
    c = math.cos(float(alignment.yaw_rad))
    s = math.sin(float(alignment.yaw_rad))
    hx = float(alignment.tx_m) + c * map_x - s * map_y
    hz = float(alignment.tz_m) + s * map_x + c * map_y
    return hx, hz


def _world_yaw_to_habitat_marker_yaw(scene_profile, yaw_rad: float) -> float:
    # The Gazebo robot model's visual forward axis is opposite to the debug
    # marker arrow we draw in Habitat, so add a 180 deg offset for the marker
    # only. This does not affect any ROS/Habitat pose transforms.
    return float(scene_profile.alignment.yaw_rad + float(yaw_rad) + math.pi)


def _world_pose_to_truth_odom(
    *,
    world_x_m: float,
    world_y_m: float,
    world_yaw_rad: float,
    initial_x_m: float,
    initial_y_m: float,
    initial_yaw_rad: float,
) -> tuple[float, float, float]:
    dx_world = float(world_x_m) - float(initial_x_m)
    dy_world = float(world_y_m) - float(initial_y_m)

    cos_yaw = math.cos(-float(initial_yaw_rad))
    sin_yaw = math.sin(-float(initial_yaw_rad))

    odom_x = cos_yaw * dx_world - sin_yaw * dy_world
    odom_y = sin_yaw * dx_world + cos_yaw * dy_world
    odom_yaw = float(world_yaw_rad) - float(initial_yaw_rad)
    while odom_yaw > math.pi:
        odom_yaw -= 2.0 * math.pi
    while odom_yaw < -math.pi:
        odom_yaw += 2.0 * math.pi
    return odom_x, odom_y, odom_yaw


def _apply_viewer_pose(viewer: _BaseViewer, viewer_pose: ViewerPose) -> None:
    agent = viewer.default_agent
    state = agent.get_state()
    sensor_height = float(viewer.cfg.agents[viewer.agent_id].height)

    eye_position = np.array(
        [viewer_pose.eye_x_m, viewer_pose.eye_y_m, viewer_pose.eye_z_m],
        dtype=np.float32,
    )
    body_position = eye_position - np.array([0.0, sensor_height, 0.0], dtype=np.float32)
    body_rotation = quat_from_angle_axis(
        float(viewer_pose.yaw_rad),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    camera_rotation = body_rotation * quat_from_angle_axis(
        float(viewer_pose.pitch_rad),
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )

    state.position = body_position
    state.rotation = body_rotation
    for sensor_name in list(state.sensor_states.keys()):
        state.sensor_states[sensor_name].position = eye_position.copy()
        state.sensor_states[sensor_name].rotation = camera_rotation

    agent.set_state(state, infer_sensor_states=False, is_initial=True)


class SceneProfileViewer(_BaseViewer):
    def __init__(
        self,
        sim_settings: Dict[str, Any],
        scene_profile_name: str | None,
        raw_start: bool = False,
        *,
        show_robot_markers: bool = True,
    ) -> None:
        self._scene_profile = get_scene_profile(scene_profile_name) if scene_profile_name else None
        self._raw_start = bool(raw_start)
        self._show_robot_markers = bool(show_robot_markers)
        self._odom_pose_tracker: Optional[_GazeboModelPoseTracker] = None
        if self._show_robot_markers and self._scene_profile is not None:
            self._odom_pose_tracker = _GazeboModelPoseTracker(
                robot_names={
                    robot_name: robot_name
                    for robot_name in self._scene_profile.gazebo_robot_poses.keys()
                },
            )
            self._odom_pose_tracker.start()
        super().__init__(sim_settings)
        self.window_text.reserve(_VIEWER_TEXT_CAPACITY)

    def reconfigure_sim(self) -> None:
        super().reconfigure_sim()
        if self._raw_start or self._scene_profile is None:
            return
        _apply_viewer_pose(self, self._scene_profile.viewer_pose)

    def exit_event(self, event):
        if self._odom_pose_tracker is not None:
            self._odom_pose_tracker.close()
        return super().exit_event(event)

    def debug_draw(self):
        super().debug_draw()
        if not self._show_robot_markers or self._scene_profile is None:
            return

        debug_line_render = self.sim.get_debug_line_render()
        debug_line_render.set_line_width(2.5)
        camera_position = self.render_camera.render_camera.node.absolute_translation
        marker_y_default = float(self._scene_profile.alignment.ground_y_m) + 0.08
        live_poses = self._odom_pose_tracker.latest_poses() if self._odom_pose_tracker is not None else {}

        for idx, (robot_name, spawn_pose) in enumerate(self._scene_profile.gazebo_robot_poses.items()):
            color = _ROBOT_MARKER_COLORS[idx % len(_ROBOT_MARKER_COLORS)]
            pose_sample = live_poses.get(robot_name)
            if pose_sample is None:
                x_m = float(spawn_pose.x)
                y_m = float(spawn_pose.y)
                z_m = float(spawn_pose.z)
                yaw_rad = float(spawn_pose.yaw)
            else:
                x_m, y_m, z_m, yaw_rad = pose_sample
            hx, hz = _map_pose_to_habitat_xy(self._scene_profile, x_m, y_m)
            hyaw = _world_yaw_to_habitat_marker_yaw(self._scene_profile, yaw_rad)
            base = mn.Vector3(float(hx), marker_y_default + max(z_m - float(spawn_pose.z), 0.0), float(hz))
            forward = mn.Vector3(float(math.cos(hyaw)), 0.0, float(math.sin(hyaw)))
            left = mn.Vector3(float(-math.sin(hyaw)), 0.0, float(math.cos(hyaw)))
            tip = base + forward * 0.55

            debug_line_render.draw_circle(
                translation=base,
                radius=0.18,
                color=color,
                normal=camera_position - base,
            )
            debug_line_render.draw_transformed_line(base, tip, color)
            debug_line_render.draw_transformed_line(tip, tip - forward * 0.16 + left * 0.10, color)
            debug_line_render.draw_transformed_line(tip, tip - forward * 0.16 - left * 0.10, color)

    def draw_text(self, sensor_spec):
        mn.gl.Renderer.enable(mn.gl.Renderer.Feature.BLENDING)
        mn.gl.Renderer.set_blend_function(
            mn.gl.Renderer.BlendFunction.ONE,
            mn.gl.Renderer.BlendFunction.ONE_MINUS_SOURCE_ALPHA,
        )

        self.shader.bind_vector_texture(self.glyph_cache.texture)
        self.shader.transformation_projection_matrix = self.window_text_transform
        self.shader.color = [1.0, 1.0, 1.0]

        sensor_type_string = str(sensor_spec.sensor_type.name)
        sensor_subtype_string = str(sensor_spec.sensor_subtype.name)
        if self.mouse_interaction == _viewer_module.MouseMode.LOOK:
            mouse_mode_string = "LOOK"
        elif self.mouse_interaction == _viewer_module.MouseMode.GRAB:
            mouse_mode_string = "GRAB"
        else:
            mouse_mode_string = str(self.mouse_interaction)

        robot_lines = []
        live_poses = self._odom_pose_tracker.latest_poses() if self._odom_pose_tracker is not None else {}
        if self._show_robot_markers and self._scene_profile is not None:
            for robot_name, spawn_pose in self._scene_profile.gazebo_robot_poses.items():
                pose_sample = live_poses.get(robot_name)
                if pose_sample is None:
                    x_m = float(spawn_pose.x)
                    y_m = float(spawn_pose.y)
                    yaw_rad = float(spawn_pose.yaw)
                    source = "init"
                else:
                    x_m, y_m, _z_m, yaw_rad = pose_sample
                    source = self._odom_pose_tracker.source_for_robot(robot_name) if self._odom_pose_tracker is not None else "live"
                    source = source or "live"
                truth_x, truth_y, truth_yaw = _world_pose_to_truth_odom(
                    world_x_m=x_m,
                    world_y_m=y_m,
                    world_yaw_rad=yaw_rad,
                    initial_x_m=float(spawn_pose.x),
                    initial_y_m=float(spawn_pose.y),
                    initial_yaw_rad=float(spawn_pose.yaw),
                )
                robot_lines.append(
                    f"{robot_name}({source}) w=({x_m:.2f},{y_m:.2f},{yaw_rad:.2f}) "
                    f"truth=({truth_x:.2f},{truth_y:.2f},{truth_yaw:.2f})"
                )
        tracker_status = "OFF"
        if self._show_robot_markers:
            tracker_status = "WAIT"
            if self._odom_pose_tracker is not None and any(
                self._odom_pose_tracker.source_for_robot(name) == "gz"
                for name in live_poses.keys()
            ):
                tracker_status = "LIVE_GZ"
            elif self._odom_pose_tracker is not None and self._odom_pose_tracker.last_error:
                tracker_status = "ERR"
        text_lines = [
            f"{self.fps} FPS",
            f"Sensor Type: {sensor_type_string}",
            f"Sensor Subtype: {sensor_subtype_string}",
            f"Mouse Interaction Mode: {mouse_mode_string}",
            f"Robot Markers: {tracker_status}",
        ]
        text_lines.extend(robot_lines)
        self.window_text.render("\n".join(text_lines))
        self.shader.draw(self.window_text.mesh)
        mn.gl.Renderer.disable(mn.gl.Renderer.Feature.BLENDING)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-profile", default=DEFAULT_SCENE_PROFILE_NAME)
    parser.add_argument("--scene", default=None, help="scene/stage file to load")
    parser.add_argument("--dataset", default="default", help='dataset configuration file to use (default: "default")')
    parser.add_argument("--disable-physics", action="store_true", help="disable physics simulation (default: False)")
    parser.add_argument(
        "--use-default-lighting",
        action="store_true",
        help="Override configured lighting to use default lighting for the stage.",
    )
    parser.add_argument(
        "--hbao",
        action="store_true",
        help="Enable horizon-based ambient occlusion, which provides soft shadows in corners and crevices.",
    )
    parser.add_argument(
        "--enable-batch-renderer",
        action="store_true",
        help="Enable batch rendering mode. The number of concurrent environments is specified with the num-environments parameter.",
    )
    parser.add_argument(
        "--num-environments",
        default=1,
        type=int,
        help="Number of concurrent environments to batch render. Note that only the first environment simulates physics and can be controlled.",
    )
    parser.add_argument(
        "--composite-files",
        type=str,
        nargs="*",
        help="Composite files that the batch renderer will use in-place of simulation assets to improve memory usage and performance. If none is specified, the original scene files will be loaded from disk.",
    )
    parser.add_argument("--width", default=800, type=int, help="Horizontal resolution of the window.")
    parser.add_argument("--height", default=600, type=int, help="Vertical resolution of the window.")
    parser.add_argument(
        "--raw-start",
        action="store_true",
        help="Disable the profile overview pose and use the Habitat viewer's default start state.",
    )
    parser.add_argument(
        "--hide-robot-markers",
        action="store_true",
        help="Do not draw the Gazebo robot spawn markers from the current scene profile.",
    )
    return parser


def main() -> int:
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.num_environments < 1:
        parser.error("num-environments must be a positive non-zero integer.")
    if args.width < 1:
        parser.error("width must be a positive non-zero integer.")
    if args.height < 1:
        parser.error("height must be a positive non-zero integer.")

    profile = get_scene_profile(args.scene_profile)
    sim_settings: Dict[str, Any] = dict(default_sim_settings)
    sim_settings["scene"] = args.scene or str(profile.scene_glb)
    sim_settings["scene_dataset_config_file"] = args.dataset
    sim_settings["enable_physics"] = not args.disable_physics
    sim_settings["use_default_lighting"] = args.use_default_lighting
    sim_settings["enable_batch_renderer"] = args.enable_batch_renderer
    sim_settings["num_environments"] = args.num_environments
    sim_settings["composite_files"] = args.composite_files
    sim_settings["window_width"] = args.width
    sim_settings["window_height"] = args.height
    sim_settings["default_agent_navmesh"] = False
    sim_settings["enable_hbao"] = args.hbao

    SceneProfileViewer(
        sim_settings,
        scene_profile_name=args.scene_profile,
        raw_start=args.raw_start,
        show_robot_markers=not args.hide_robot_markers,
    ).exec()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
