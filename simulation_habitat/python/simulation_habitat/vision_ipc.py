from __future__ import annotations

import os
import threading
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .camera_depth_projection import DEFAULT_CAMERA_DEPTH_MAX_RANGE_M, DEFAULT_LIDAR_MAX_RANGE_M, limit_depth_image_range
from .habitat_lidar import HabitatLidarSpec, simulate_lidar_scan
from .habitat_semantics import validate_semantic_runtime
from .lite_visual_env import (
    MapToHabitat,
    _build_habitat_sim,
    _compute_bird_view_resolution,
    _compute_bird_view_meta,
    _extract_agent_sensor_observation,
    _lite_visual_pose_xy_yaw,
    _make_lite_bird_sensor_specs,
    _make_lite_primary_sensor_specs,
    _project_habitat_lidar_depth_for_agent,
    _resolve_map_to_habitat,
    _resolve_scene_glb_path,
    _without_gt_semantic_diagnostic,
    _yaw_to_quat_wxyz_yup,
)


PoseXYYaw = Tuple[float, float, float]


def _default_socket_path(name: str = "habitat_vision.sock") -> str:
    return str(Path("/tmp") / name)


class HabitatVisionClient:
    def __init__(
        self,
        address: str | tuple[str, int] | None = None,
        *,
        authkey: bytes = b"habitat-vision",
        family: str = "AF_UNIX",
        timeout_s: float = 10.0,
    ):
        self.address = _default_socket_path() if address is None else address
        self.authkey = authkey
        self.family = family
        self.timeout_s = float(timeout_s)
        self._conn = None
        self._lock = threading.RLock()

    def connect(self) -> None:
        if self._conn is None:
            self._conn = Client(self.address, family=self.family, authkey=self.authkey)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def ping(self) -> Dict[str, Any]:
        return self._request({"cmd": "ping"})

    def render(self, poses_by_robot: Mapping[str, PoseXYYaw]) -> Dict[str, Dict[str, np.ndarray]]:
        response = self._request(
            {
                "cmd": "render",
                "poses": {str(robot_id): tuple(float(v) for v in pose) for robot_id, pose in poses_by_robot.items()},
            }
        )
        observations = response.get("observations", {})
        if not isinstance(observations, dict):
            raise RuntimeError("invalid habitat vision response: missing observations dict")
        return observations

    def render_gt_semantic_diagnostic(
        self,
        poses_by_robot: Mapping[str, PoseXYYaw],
    ) -> Dict[str, Any]:
        """Request the isolated Habitat-GT diagnostic channel."""
        response = self._request(
            {
                "cmd": "render_gt_semantic_diagnostic",
                "poses": {
                    str(robot_id): tuple(float(v) for v in pose)
                    for robot_id, pose in poses_by_robot.items()
                },
            }
        )
        diagnostic = response.get("diagnostic")
        if not isinstance(diagnostic, dict):
            raise RuntimeError(
                "invalid habitat vision response: missing diagnostic dict"
            )
        return diagnostic

    def build_privileged_semantic_grid(
        self,
        *,
        habitat_category_to_ontology: Mapping[str, int],
        ontology_names: Sequence[str],
        ontology_artifact_sha256: str,
    ) -> Dict[str, Any]:
        """Request the static label-only semantic grid once per scene."""

        response = self._request(
            {
                "cmd": "build_privileged_semantic_grid",
                "habitat_category_to_ontology": {
                    str(category): int(index)
                    for category, index in habitat_category_to_ontology.items()
                },
                "ontology_names": [str(value) for value in ontology_names],
                "ontology_artifact_sha256": str(ontology_artifact_sha256),
            }
        )
        grid = response.get("privileged_semantic_grid")
        if not isinstance(grid, dict):
            raise RuntimeError(
                "invalid habitat vision response: missing privileged semantic grid"
            )
        return grid

    def scan_lidar(
        self,
        poses_by_robot: Mapping[str, PoseXYYaw],
        *,
        spec: Optional[HabitatLidarSpec] = None,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        response = self._request(
            {
                "cmd": "scan_lidar",
                "poses": {str(robot_id): tuple(float(v) for v in pose) for robot_id, pose in poses_by_robot.items()},
                "spec": _lidar_spec_to_payload(spec),
            }
        )
        scans = response.get("scans", {})
        if not isinstance(scans, dict):
            raise RuntimeError("invalid habitat vision response: missing scans dict")
        return scans

    def shutdown_server(self) -> Dict[str, Any]:
        return self._request({"cmd": "shutdown"})

    def _request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.connect()
            self._conn.send(payload)
            response = self._conn.recv()
            if not isinstance(response, dict):
                raise RuntimeError(f"invalid habitat vision response type: {type(response)}")
            if not response.get("ok", False):
                raise RuntimeError(response.get("error", "habitat vision sidecar error"))
            return response


class HabitatVisionServer:
    def __init__(
        self,
        *,
        robot_ids: Sequence[str],
        data_path: str | Path = "data",
        scene_glb: Optional[str | Path] = None,
        map_yaml: Optional[str | Path] = None,
        scene_dataset_config_file: Optional[str | Path] = None,
        gt_semantic_diagnostic: bool = False,
        privileged_semantic_labels: bool = False,
        width: int = 320,
        height: int = 240,
        map_to_habitat: Optional[MapToHabitat] = None,
        require_sibling_alignment: bool = False,
        gpu_device_id: int = 0,
        address: str | tuple[str, int] | None = None,
        authkey: bytes = b"habitat-vision",
        family: str = "AF_UNIX",
        enable_lidar: bool = True,
        depth_source: str = "camera",
        camera_depth_max_range_m: float = DEFAULT_CAMERA_DEPTH_MAX_RANGE_M,
        lidar_num_azimuth_beams: int = 256,
        lidar_num_elevation_beams: int = 24,
        lidar_min_elevation_deg: float = -12.0,
        lidar_max_elevation_deg: float = 55.0,
        lidar_max_range_m: float = DEFAULT_LIDAR_MAX_RANGE_M,
        lidar_min_range_m: float = 0.05,
        lidar_sensor_height_m: float = 0.15,
        lidar_buffer_distance_m: float = 0.02,
    ):
        self.robot_ids = [str(robot_id) for robot_id in robot_ids]
        if not self.robot_ids:
            raise ValueError("robot_ids must not be empty")

        self._robot_index = {robot_id: idx for idx, robot_id in enumerate(self.robot_ids)}
        self._address = _default_socket_path() if address is None else address
        self._authkey = authkey
        self._family = family
        self._map_to_habitat = _resolve_map_to_habitat(
            map_yaml,
            map_to_habitat,
            require_sibling_alignment=bool(require_sibling_alignment),
        )
        self._gt_semantic_diagnostic = bool(gt_semantic_diagnostic)
        self._privileged_semantic_labels = bool(privileged_semantic_labels)
        self._semantic_asset_bundle = None
        self._depth_source = str(depth_source)
        if self._depth_source not in {"camera", "lidar_projected"}:
            raise ValueError(f"unsupported depth_source={self._depth_source!r}")
        self._camera_depth_max_range_m = float(camera_depth_max_range_m)
        self._projected_depth_max_range_m = float(lidar_max_range_m)
        self._enable_lidar = bool(enable_lidar or self._depth_source == "lidar_projected")
        self._bird_view_meta = None
        self._gt_map = None
        self._ground_height_grid = None
        self._bird_view_size = (int(width), int(height))
        self._bird_agent_id = len(self.robot_ids)

        scene_glb_path = _resolve_scene_glb_path(data_path, scene_glb)
        self._scene_glb_path = str(Path(scene_glb_path).expanduser().resolve())
        self._map_yaml = (
            None
            if map_yaml is None
            else str(Path(map_yaml).expanduser().resolve())
        )
        resolved_scene_dataset_config = scene_dataset_config_file
        if self._gt_semantic_diagnostic or self._privileged_semantic_labels:
            from .habitat_semantics import resolve_semantic_asset_bundle

            self._semantic_asset_bundle = resolve_semantic_asset_bundle(
                scene_glb_path,
                scene_dataset_config=scene_dataset_config_file,
            )
            resolved_scene_dataset_config = (
                self._semantic_asset_bundle.scene_dataset_config
            )
        if map_yaml is not None:
            from st_entrygraph_lite.maps import (
                load_ground_height_grid,
                load_ros_map,
            )

            gt_map = load_ros_map(map_yaml)
            ground_height_grid = load_ground_height_grid(map_yaml)
            if tuple(ground_height_grid.shape) != tuple(gt_map.grid.shape):
                raise ValueError(
                    "ground_height_grid shape does not match the Habitat map: "
                    f"{ground_height_grid.shape} != {gt_map.grid.shape}"
                )
            if not np.isfinite(ground_height_grid).all():
                raise ValueError("ground_height_grid must contain only finite values")
            self._gt_map = gt_map
            self._ground_height_grid = ground_height_grid
            self._bird_view_size = _compute_bird_view_resolution(gt_map, width=int(width), height=int(height))
            self._bird_view_meta = _compute_bird_view_meta(
                gt_map,
                self._map_to_habitat,
                width=int(self._bird_view_size[0]),
                height=int(self._bird_view_size[1]),
                height_scale=1.0,
                ground_height_grid=ground_height_grid,
            )
        self._sim, self._agents = _build_habitat_sim(
            scene_glb_path=scene_glb_path,
            width=width,
            height=height,
            gpu_device_id=gpu_device_id,
            num_agents=len(self.robot_ids) + 1,
            enable_physics=self._enable_lidar,
            scene_dataset_config_file=resolved_scene_dataset_config,
            sensor_specs_builder=lambda habitat_sim, hsim, width, height, agent_id=None: (
                _make_lite_bird_sensor_specs(
                    habitat_sim,
                    hsim,
                    width=int(self._bird_view_size[0]),
                    height=int(self._bird_view_size[1]),
                )
                if int(agent_id or 0) == int(self._bird_agent_id)
                else _make_lite_primary_sensor_specs(
                    habitat_sim,
                    hsim,
                    width=width,
                    height=height,
                    agent_id=agent_id,
                    camera_depth_max_range_m=self._camera_depth_max_range_m,
                    include_gt_semantic_diagnostic=self._gt_semantic_diagnostic,
                )
            ),
        )
        if self._gt_semantic_diagnostic:
            semantic_scene = getattr(self._sim, "semantic_scene", None)
            semantic_objects = getattr(semantic_scene, "objects", None)
            if not semantic_objects:
                self._sim.close()
                raise RuntimeError(
                    "GT semantic diagnostic requested but Habitat semantic "
                    "object table is empty"
                )
        self._sync_bird_agent_state()

    def close(self) -> None:
        self._sim.close()

    def serve_forever(self) -> None:
        if self._family == "AF_UNIX" and isinstance(self._address, str) and os.path.exists(self._address):
            os.unlink(self._address)

        listener = Listener(self._address, family=self._family, authkey=self._authkey)
        try:
            running = True
            while running:
                conn = listener.accept()
                try:
                    while True:
                        try:
                            payload = conn.recv()
                        except EOFError:
                            break
                        response = self._handle_request(payload)
                        conn.send(response)
                        if payload.get("cmd") == "shutdown" and response.get("ok", False):
                            running = False
                            break
                finally:
                    conn.close()
        finally:
            listener.close()
            self.close()
            if self._family == "AF_UNIX" and isinstance(self._address, str) and os.path.exists(self._address):
                os.unlink(self._address)

    def _handle_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            cmd = str(payload.get("cmd", ""))
            if cmd == "ping":
                return {
                    "ok": True,
                    "robot_ids": list(self.robot_ids),
                    "scene_glb": self._scene_glb_path,
                    "map_yaml": self._map_yaml,
                    "gt_semantic_diagnostic_enabled": bool(
                        self._gt_semantic_diagnostic
                    ),
                    "privileged_semantic_labels_enabled": bool(
                        getattr(self, "_privileged_semantic_labels", False)
                    ),
                }
            if cmd == "render":
                poses_by_robot = payload.get("poses", {})
                observations = self.render(poses_by_robot)
                return {"ok": True, "observations": observations}
            if cmd == "render_gt_semantic_diagnostic":
                poses_by_robot = payload.get("poses", {})
                diagnostic = self.render_gt_semantic_diagnostic(
                    poses_by_robot
                )
                return {"ok": True, "diagnostic": diagnostic}
            if cmd == "build_privileged_semantic_grid":
                grid = self.build_privileged_semantic_grid(
                    habitat_category_to_ontology=payload.get(
                        "habitat_category_to_ontology", {}
                    ),
                    ontology_names=payload.get("ontology_names", ()),
                    ontology_artifact_sha256=str(
                        payload.get("ontology_artifact_sha256", "")
                    ),
                )
                return {"ok": True, "privileged_semantic_grid": grid}
            if cmd == "scan_lidar":
                if not self._enable_lidar:
                    return {"ok": False, "error": "lidar service is disabled for this HabitatVisionServer"}
                poses_by_robot = payload.get("poses", {})
                lidar_spec = _lidar_spec_from_payload(payload.get("spec"))
                scans = self.scan_lidar(poses_by_robot, spec=lidar_spec)
                return {"ok": True, "scans": scans}
            if cmd == "shutdown":
                return {"ok": True, "message": "shutting down"}
            return {"ok": False, "error": f"unknown command: {cmd}"}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def render(self, poses_by_robot: Mapping[str, PoseXYYaw]) -> Dict[str, Dict[str, np.ndarray]]:
        for robot_id, pose in poses_by_robot.items():
            if robot_id not in self._robot_index:
                continue
            self._sync_agent_pose(self._robot_index[robot_id], pose)

        self._sync_bird_agent_state()
        sensor_obs = self._sim.step({idx: "stay" for idx in range(len(self.robot_ids) + 1)})
        observations = {
            robot_id: _without_gt_semantic_diagnostic(
                _extract_agent_sensor_observation(
                    sensor_obs, idx, robot_id=robot_id
                )
            )
            for robot_id, idx in self._robot_index.items()
            if robot_id in poses_by_robot
        }
        if self._depth_source == "lidar_projected":
            for robot_id, pose in poses_by_robot.items():
                idx = self._robot_index.get(robot_id)
                if idx is None or robot_id not in observations:
                    continue
                observations[robot_id]["depth"] = _project_habitat_lidar_depth_for_agent(
                    sim=self._sim,
                    agent=self._agents[idx],
                    lidar_max_range_m=self._projected_depth_max_range_m,
                )
        else:
            for robot_id, agent_obs in observations.items():
                if not isinstance(agent_obs, dict):
                    continue
                depth = agent_obs.get("depth")
                if isinstance(depth, np.ndarray):
                    agent_obs["depth"] = limit_depth_image_range(
                        depth,
                        max_depth_m=self._camera_depth_max_range_m,
                        invalid_value=float("nan"),
                    )
        bird_obs = _extract_agent_sensor_observation(sensor_obs, int(self._bird_agent_id))
        if bird_obs:
            observations["__bird_view__"] = bird_obs
        return observations

    def render_gt_semantic_diagnostic(
        self,
        poses_by_robot: Mapping[str, PoseXYYaw],
    ) -> Dict[str, Any]:
        """Render Habitat GT only through an explicit diagnostic command."""
        if not self._gt_semantic_diagnostic or self._semantic_asset_bundle is None:
            raise RuntimeError("GT semantic diagnostic channel is disabled")
        for robot_id, pose in poses_by_robot.items():
            index = self._robot_index.get(robot_id)
            if index is not None:
                self._sync_agent_pose(index, pose)
        self._sync_bird_agent_state()
        sensor_obs = self._sim.step(
            {idx: "stay" for idx in range(len(self.robot_ids) + 1)}
        )
        semantic_scene = getattr(self._sim, "semantic_scene", None)
        semantic_objects = getattr(semantic_scene, "objects", None)
        frames: Dict[str, np.ndarray] = {}
        summaries: Dict[str, Dict[str, Any]] = {}
        for robot_id, index in self._robot_index.items():
            if robot_id not in poses_by_robot:
                continue
            observation = _extract_agent_sensor_observation(
                sensor_obs, index, robot_id=robot_id
            )
            frame = observation.get("gt_semantic_diagnostic")
            summary = validate_semantic_runtime(
                semantic_objects,
                frame,
                instance_to_category=(
                    self._semantic_asset_bundle.instance_to_category
                ),
            )
            frames[robot_id] = np.asarray(frame).copy()
            summaries[robot_id] = {
                "semantic_object_count": summary.semantic_object_count,
                "semantic_pixel_count": summary.semantic_pixel_count,
                "semantic_nonzero_count": summary.semantic_nonzero_count,
                "semantic_nonzero_fraction": summary.semantic_nonzero_fraction,
                "visible_instance_ids": list(summary.visible_instance_ids),
            }
        if not frames:
            raise ValueError("diagnostic request has no known robot poses")
        return {
            "availability": True,
            "provenance": "habitat_gt_diagnostic",
            "scene_dataset_config": str(
                self._semantic_asset_bundle.scene_dataset_config
            ),
            "semantic_descriptor": str(self._semantic_asset_bundle.semantic_txt),
            "semantic_glb": str(self._semantic_asset_bundle.semantic_glb),
            "mapping_sha256": self._semantic_asset_bundle.mapping_sha256,
            "instance_to_category": {
                str(instance_id): str(category)
                for instance_id, category in sorted(
                    self._semantic_asset_bundle.instance_to_category.items()
                )
            },
            "observations": frames,
            "summaries": summaries,
        }

    def build_privileged_semantic_grid(
        self,
        *,
        habitat_category_to_ontology: Mapping[str, int],
        ontology_names: Sequence[str],
        ontology_artifact_sha256: str,
    ) -> Dict[str, Any]:
        """Build a teacher-only semantic grid without rendering a frame."""

        if not self._privileged_semantic_labels:
            raise RuntimeError(
                "privileged semantic labels were not explicitly enabled"
            )
        if self._semantic_asset_bundle is None:
            raise RuntimeError("privileged semantic asset bundle is missing")
        if self._gt_map is None or self._ground_height_grid is None:
            raise RuntimeError(
                "privileged semantic labels require an explicit occupancy map"
            )
        build_components = getattr(self._sim, "build_semantic_CC_objects", None)
        if not callable(build_components):
            raise RuntimeError(
                "Habitat runtime lacks connected-component semantic OBB support"
            )
        semantic_components = build_components()
        if not semantic_components:
            raise RuntimeError("privileged semantic component table is empty")
        from .privileged_semantic_grid import (
            extract_privileged_semantic_object_footprints,
            rasterize_privileged_semantic_grid,
        )

        object_table = extract_privileged_semantic_object_footprints(
            semantic_components,
            semantic_asset_bundle=self._semantic_asset_bundle,
            map_to_habitat=self._map_to_habitat,
            map_shape=(int(self._gt_map.height), int(self._gt_map.width)),
            map_origin_xy=(
                float(self._gt_map.meta.origin_xy[0]),
                float(self._gt_map.meta.origin_xy[1]),
            ),
            map_resolution_m=float(self._gt_map.meta.resolution),
        )
        return rasterize_privileged_semantic_grid(
            object_table,
            habitat_category_to_ontology=habitat_category_to_ontology,
            ontology_names=ontology_names,
            ontology_artifact_sha256=ontology_artifact_sha256,
            map_shape=(int(self._gt_map.height), int(self._gt_map.width)),
            map_origin_xy=(
                float(self._gt_map.meta.origin_xy[0]),
                float(self._gt_map.meta.origin_xy[1]),
            ),
            map_resolution_m=float(self._gt_map.meta.resolution),
            ground_height_grid=self._ground_height_grid,
        )

    def scan_lidar(
        self,
        poses_by_robot: Mapping[str, PoseXYYaw],
        *,
        spec: Optional[HabitatLidarSpec] = None,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        lidar_spec = spec or HabitatLidarSpec()
        scans: Dict[str, Dict[str, np.ndarray]] = {}
        for robot_id, pose in poses_by_robot.items():
            if robot_id not in self._robot_index:
                continue
            scan = simulate_lidar_scan(
                self._sim,
                pose_xy_yaw=pose,
                map_to_habitat=self._map_to_habitat,
                spec=lidar_spec,
            )
            scans[robot_id] = {
                "hit_mask": np.asarray(scan.hit_mask, dtype=bool),
                "ranges_m": np.asarray(scan.ranges_m, dtype=np.float32),
                "endpoints_xyz_map": np.asarray(scan.endpoints_xyz_map, dtype=np.float32),
                "points_xyz_map": np.asarray(scan.points_xyz_map, dtype=np.float32),
            }
        return scans

    def _sync_agent_pose(self, agent_id: int, pose_xy_yaw: PoseXYYaw) -> None:
        import math

        from .lite_visual_env import _yaw_to_quat_wxyz_yup

        if self._gt_map is not None:
            x_m, y_m, yaw_m = _lite_visual_pose_xy_yaw(self._gt_map, pose_xy_yaw)
        else:
            x_m, y_m, yaw_m = (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2]))
        c = math.cos(self._map_to_habitat.yaw_rad)
        s = math.sin(self._map_to_habitat.yaw_rad)
        hx = self._map_to_habitat.tx_m + c * x_m - s * y_m
        hz = self._map_to_habitat.tz_m + s * x_m + c * y_m

        hyaw = float(self._map_to_habitat.yaw_rad + yaw_m)
        quat = _yaw_to_quat_wxyz_yup(hyaw)

        ground_offset = self._get_ground_height_offset(pose_xy_yaw)
        state = self._agents[agent_id].get_state()
        state.position = np.array(
            [
                hx,
                float(self._map_to_habitat.ground_y_m) + ground_offset,
                hz,
            ],
            dtype=np.float32,
        )
        if quat is not None:
            state.rotation = quat
        # The state returned by Habitat contains explicit sensor transforms
        # from the previous pose.  Re-infer them from the new body transform
        # so IPC sequence renders cannot silently repeat a stale camera.
        self._agents[agent_id].set_state(state, infer_sensor_states=True)
        self._sync_bird_agent_state()

    def _get_ground_height_offset(self, pose_xy_yaw: PoseXYYaw) -> float:
        if self._gt_map is None or self._ground_height_grid is None:
            return 0.0
        gx, gy = self._gt_map.world_to_grid(
            float(pose_xy_yaw[0]), float(pose_xy_yaw[1])
        )
        if 0 <= gx < self._gt_map.width and 0 <= gy < self._gt_map.height:
            return float(self._ground_height_grid[gy, gx])
        return 0.0

    def _sync_bird_agent_state(self) -> None:
        if self._bird_view_meta is None:
            return
        state = self._agents[int(self._bird_agent_id)].get_state()
        state.position = np.array(
            [
                float(self._bird_view_meta["camera_center_hx"]),
                float(self._map_to_habitat.ground_y_m) + float(self._bird_view_meta["camera_height_m"]),
                float(self._bird_view_meta["camera_center_hz"]),
            ],
            dtype=np.float32,
        )
        q = _yaw_to_quat_wxyz_yup(float(self._map_to_habitat.yaw_rad))
        if q is not None:
            state.rotation = q
        self._agents[int(self._bird_agent_id)].set_state(
            state, infer_sensor_states=True
        )


def _lidar_spec_to_payload(spec: Optional[HabitatLidarSpec]) -> Optional[Dict[str, Any]]:
    if spec is None:
        return None
    return {
        "num_azimuth_beams": int(spec.num_azimuth_beams),
        "num_elevation_beams": int(spec.num_elevation_beams),
        "min_azimuth_rad": float(spec.min_azimuth_rad),
        "max_azimuth_rad": float(spec.max_azimuth_rad),
        "min_elevation_deg": float(spec.min_elevation_deg),
        "max_elevation_deg": float(spec.max_elevation_deg),
        "max_range_m": float(spec.max_range_m),
        "min_range_m": float(spec.min_range_m),
        "sensor_height_m": float(spec.sensor_height_m),
        "buffer_distance_m": float(spec.buffer_distance_m),
    }


def _lidar_spec_from_payload(payload: Any) -> HabitatLidarSpec:
    default_spec = HabitatLidarSpec()
    if payload is None:
        return default_spec
    if isinstance(payload, HabitatLidarSpec):
        return payload
    if not isinstance(payload, Mapping):
        raise TypeError(f"unsupported lidar spec payload: {type(payload)}")
    return HabitatLidarSpec(
        num_azimuth_beams=int(payload.get("num_azimuth_beams", default_spec.num_azimuth_beams)),
        num_elevation_beams=int(payload.get("num_elevation_beams", default_spec.num_elevation_beams)),
        min_azimuth_rad=float(payload.get("min_azimuth_rad", -np.pi)),
        max_azimuth_rad=float(payload.get("max_azimuth_rad", np.pi)),
        min_elevation_deg=float(payload.get("min_elevation_deg", default_spec.min_elevation_deg)),
        max_elevation_deg=float(payload.get("max_elevation_deg", default_spec.max_elevation_deg)),
        max_range_m=float(payload.get("max_range_m", default_spec.max_range_m)),
        min_range_m=float(payload.get("min_range_m", default_spec.min_range_m)),
        sensor_height_m=float(payload.get("sensor_height_m", default_spec.sensor_height_m)),
        buffer_distance_m=float(payload.get("buffer_distance_m", default_spec.buffer_distance_m)),
    )
