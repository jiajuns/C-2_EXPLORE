from __future__ import annotations

import argparse
import itertools
import math
import os
import shutil
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from st_entrygraph_lite.maps import PgmMap, load_ros_map, save_ros_map

from .scene_profile import DEFAULT_SCENE_PROFILE_NAME, alignment_dict, get_scene_profile


Rectangle = Tuple[int, int, int, int]
HeightRectangle = Tuple[Rectangle, float]


@dataclass(frozen=True)
class SemanticObstacleBox:
    name: str
    category: str
    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float
    yaw_rad: float


def _occupied_rectangles(m: PgmMap) -> List[Rectangle]:
    occ = np.asarray(m.grid == 1, dtype=bool)
    return _mask_rectangles(occ)


def _mask_rectangles(mask: np.ndarray) -> List[Rectangle]:
    occ = np.asarray(mask, dtype=bool)
    active: dict[Tuple[int, int], Tuple[int, int]] = {}
    rects: List[Rectangle] = []
    for gy in range(int(occ.shape[0])):
        spans: List[Tuple[int, int]] = []
        gx = 0
        while gx < int(occ.shape[1]):
            if not occ[gy, gx]:
                gx += 1
                continue
            start = gx
            while gx < int(occ.shape[1]) and occ[gy, gx]:
                gx += 1
            spans.append((start, gx))

        next_active: dict[Tuple[int, int], Tuple[int, int]] = {}
        for span in spans:
            if span in active:
                y0, _ = active[span]
                next_active[span] = (y0, gy + 1)
            else:
                next_active[span] = (gy, gy + 1)

        for span, (y0, y1) in active.items():
            if span not in next_active:
                rects.append((span[0], span[1], y0, y1))
        active = next_active

    for span, (y0, y1) in active.items():
        rects.append((span[0], span[1], y0, y1))
    return rects


def _outside_wall_rectangles(m: PgmMap) -> List[Rectangle]:
    occ = np.asarray(m.grid == 1, dtype=bool)
    if occ.size == 0:
        return []

    outside = np.zeros_like(occ, dtype=bool)
    q: deque[Tuple[int, int]] = deque()
    h, w = int(occ.shape[0]), int(occ.shape[1])

    def maybe_push(gy: int, gx: int) -> None:
        if 0 <= gy < h and 0 <= gx < w and occ[gy, gx] and not outside[gy, gx]:
            outside[gy, gx] = True
            q.append((gy, gx))

    for gx in range(w):
        maybe_push(0, gx)
        maybe_push(h - 1, gx)
    for gy in range(h):
        maybe_push(gy, 0)
        maybe_push(gy, w - 1)

    while q:
        gy, gx = q.popleft()
        maybe_push(gy - 1, gx)
        maybe_push(gy + 1, gx)
        maybe_push(gy, gx - 1)
        maybe_push(gy, gx + 1)

    free = np.asarray(m.grid == 0, dtype=bool)
    neighbor_free = np.zeros_like(free, dtype=bool)
    neighbor_free[1:, :] |= free[:-1, :]
    neighbor_free[:-1, :] |= free[1:, :]
    neighbor_free[:, 1:] |= free[:, :-1]
    neighbor_free[:, :-1] |= free[:, 1:]
    wall_mask = outside & neighbor_free
    return _mask_rectangles(wall_mask)


def _rect_to_world(m: PgmMap, rect: Rectangle) -> Tuple[float, float, float, float]:
    gx0, gx1, gy0, gy1 = rect
    ox, oy = m.meta.origin_xy
    res = float(m.meta.resolution)
    min_x = ox + gx0 * res
    max_x = ox + gx1 * res
    min_y = oy + gy0 * res
    max_y = oy + gy1 * res
    return min_x, max_x, min_y, max_y


def _height_rectangles(
    height_grid_m: np.ndarray,
    *,
    min_height_m: float,
    quantization_m: float,
) -> List[HeightRectangle]:
    heights = np.asarray(height_grid_m, dtype=np.float32)
    if heights.ndim != 2:
        raise ValueError(f"height_grid_m must be 2D, got shape={heights.shape!r}")
    if quantization_m <= 0.0:
        raise ValueError("quantization_m must be positive")

    occ = heights >= float(min_height_m)
    if not np.any(occ):
        return []

    bucket_ids = np.round(heights / float(quantization_m)).astype(np.int32)
    rectangles: List[HeightRectangle] = []
    for bucket_id in sorted(int(v) for v in np.unique(bucket_ids[occ]).tolist()):
        if bucket_id <= 0:
            continue
        bucket_mask = occ & (bucket_ids == bucket_id)
        for rect in _mask_rectangles(bucket_mask):
            rectangles.append((rect, float(bucket_id) * float(quantization_m)))
    return rectangles


def _inverse_align_xy(
    hx: float,
    hz: float,
    *,
    tx_m: float,
    tz_m: float,
    yaw_rad: float,
) -> Tuple[float, float]:
    dx = float(hx) - float(tx_m)
    dz = float(hz) - float(tz_m)
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    map_x = c * dx + s * dz
    map_y = -s * dx + c * dz
    return float(map_x), float(map_y)


def _iter_default_semantic_categories() -> Tuple[str, ...]:
    return (
        "wall",
        "appliances",
        "bed",
        "cabinet",
        "chair",
        "bathtub",
        "chest_of_drawers",
        "counter",
        "furniture",
        "shelving",
        "shower",
        "sink",
        "sofa",
        "stool",
        "table",
        "toilet",
        "tv_monitor",
    )


def _build_semantic_obstacle_boxes(
    *,
    scene_glb: Path,
    alignment_payload: dict,
    include_categories: Optional[Iterable[str]] = None,
    exclude_categories: Optional[Iterable[str]] = None,
    min_bottom_m: float = -0.15,
    max_bottom_m: float = 0.55,
    min_height_m: float = 0.18,
    min_size_xy_m: float = 0.12,
) -> List[SemanticObstacleBox]:
    try:
        import habitat_sim
        import magnum as mn
    except Exception as e:  # pragma: no cover
        raise RuntimeError("semantic_obb mode requires habitat_sim with magnum support") from e

    include = {str(cat).strip().lower() for cat in (include_categories or _iter_default_semantic_categories()) if str(cat).strip()}
    exclude = {str(cat).strip().lower() for cat in (exclude_categories or ()) if str(cat).strip()}
    ground_y_m = float(alignment_payload.get("ground_y_m", 0.0))
    tx_m = float(alignment_payload.get("tx_m", 0.0))
    tz_m = float(alignment_payload.get("tz_m", 0.0))
    yaw_align = float(alignment_payload.get("yaw_rad", 0.0))

    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = str(scene_glb)
    backend_cfg.gpu_device_id = -1
    cfg = habitat_sim.Configuration(backend_cfg, [habitat_sim.agent.AgentConfiguration()])
    sim = habitat_sim.Simulator(cfg)
    try:
        boxes: List[SemanticObstacleBox] = []
        for obj in sim.semantic_scene.objects:
            category = obj.category.name().strip().lower() if obj.category is not None else ""
            if not category or category in exclude or category not in include:
                continue

            obb = getattr(obj, "obb", None)
            if obb is None:
                continue

            transform = obb.local_to_world
            corners = [
                transform.transform_point(mn.Vector3(float(sx), float(sy), float(sz)))
                for sx, sy, sz in itertools.product((-1.0, 1.0), repeat=3)
            ]
            min_world_y = min(float(point.y) for point in corners)
            max_world_y = max(float(point.y) for point in corners)
            height_m = max_world_y - min_world_y
            bottom_m = min_world_y - ground_y_m
            if height_m < float(min_height_m):
                continue
            if bottom_m < float(min_bottom_m) or bottom_m > float(max_bottom_m):
                continue

            basis_vectors = [
                np.array([float(v.x), float(v.y), float(v.z)], dtype=np.float64)
                for v in (
                    transform.transform_vector(mn.Vector3(1.0, 0.0, 0.0)),
                    transform.transform_vector(mn.Vector3(0.0, 1.0, 0.0)),
                    transform.transform_vector(mn.Vector3(0.0, 0.0, 1.0)),
                )
            ]
            vertical_idx = int(np.argmax([abs(vec[1]) for vec in basis_vectors]))
            horizontal_axes = [basis_vectors[idx] for idx in range(3) if idx != vertical_idx]
            projected_axes = []
            for axis in horizontal_axes:
                map_axis_x, map_axis_y = _inverse_align_xy(
                    axis[0],
                    axis[2],
                    tx_m=0.0,
                    tz_m=0.0,
                    yaw_rad=yaw_align,
                )
                projected_axes.append(np.array([map_axis_x, map_axis_y], dtype=np.float64))

            horizontal_lengths = [float(np.linalg.norm(axis)) * 2.0 for axis in projected_axes]
            if len(horizontal_lengths) != 2:
                continue
            if min(horizontal_lengths) < float(min_size_xy_m):
                continue

            dominant_idx = 0 if horizontal_lengths[0] >= horizontal_lengths[1] else 1
            dominant_axis = projected_axes[dominant_idx]
            if float(np.linalg.norm(dominant_axis)) <= 1e-8:
                continue
            yaw_map = math.atan2(float(dominant_axis[1]), float(dominant_axis[0]))

            center = obb.center
            center_x, center_y = _inverse_align_xy(
                float(center.x),
                float(center.z),
                tx_m=tx_m,
                tz_m=tz_m,
                yaw_rad=yaw_align,
            )
            center_z = 0.5 * (min_world_y + max_world_y) - ground_y_m

            boxes.append(
                SemanticObstacleBox(
                    name=str(getattr(obj, "id", f"obj_{len(boxes)}")),
                    category=category,
                    center_x=float(center_x),
                    center_y=float(center_y),
                    center_z=float(center_z),
                    size_x=float(horizontal_lengths[dominant_idx]),
                    size_y=float(horizontal_lengths[1 - dominant_idx]),
                    size_z=float(height_m),
                    yaw_rad=float(yaw_map),
                )
            )
        return boxes
    finally:
        sim.close()


def _indent(elem: ET.Element, level: int = 0) -> None:
    indent = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = indent + "  "
        for child in elem:
            _indent(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = indent
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = indent


def _text(parent: ET.Element, tag: str, value: object) -> ET.Element:
    child = ET.SubElement(parent, tag)
    child.text = str(value)
    return child


def _add_plane_model(world: ET.Element, plane_size_xy_m: float) -> None:
    model = ET.SubElement(world, "model", {"name": "ground_plane"})
    _text(model, "static", 1)
    link = ET.SubElement(model, "link", {"name": "link"})
    collision = ET.SubElement(link, "collision", {"name": "collision"})
    geometry = ET.SubElement(collision, "geometry")
    plane = ET.SubElement(geometry, "plane")
    _text(plane, "normal", "0 0 1")
    _text(plane, "size", f"{plane_size_xy_m:.3f} {plane_size_xy_m:.3f}")
    surface = ET.SubElement(collision, "surface")
    friction = ET.SubElement(surface, "friction")
    ode = ET.SubElement(friction, "ode")
    _text(ode, "mu", 100)
    _text(ode, "mu2", 50)
    _text(collision, "max_contacts", 10)

    visual = ET.SubElement(link, "visual", {"name": "visual"})
    geometry = ET.SubElement(visual, "geometry")
    plane = ET.SubElement(geometry, "plane")
    _text(plane, "normal", "0 0 1")
    _text(plane, "size", f"{plane_size_xy_m:.3f} {plane_size_xy_m:.3f}")
    material = ET.SubElement(visual, "material")
    script = ET.SubElement(material, "script")
    _text(script, "uri", "file://media/materials/scripts/gazebo.material")
    _text(script, "name", "Gazebo/Grey")


def _add_obstacle_model(
    world: ET.Element,
    *,
    world_name: str,
    m: PgmMap,
    rectangles: Sequence[Rectangle],
    wall_height_m: float,
) -> None:
    model = ET.SubElement(world, "model", {"name": f"{world_name}_obstacles"})
    _text(model, "static", 1)
    half_h = 0.5 * float(wall_height_m)
    for idx, rect in enumerate(rectangles):
        min_x, max_x, min_y, max_y = _rect_to_world(m, rect)
        size_x = max_x - min_x
        size_y = max_y - min_y
        center_x = 0.5 * (min_x + max_x)
        center_y = 0.5 * (min_y + max_y)
        link = ET.SubElement(model, "link", {"name": f"wall_{idx}"})
        _text(link, "pose", f"{center_x:.6f} {center_y:.6f} 0 0 0 0")

        collision = ET.SubElement(link, "collision", {"name": f"wall_{idx}_collision"})
        geometry = ET.SubElement(collision, "geometry")
        box = ET.SubElement(geometry, "box")
        _text(box, "size", f"{size_x:.6f} {size_y:.6f} {wall_height_m:.6f}")
        _text(collision, "pose", f"0 0 {half_h:.6f} 0 0 0")
        _text(collision, "max_contacts", 10)

        visual = ET.SubElement(link, "visual", {"name": f"wall_{idx}_visual"})
        geometry = ET.SubElement(visual, "geometry")
        box = ET.SubElement(geometry, "box")
        _text(box, "size", f"{size_x:.6f} {size_y:.6f} {wall_height_m:.6f}")
        _text(visual, "pose", f"0 0 {half_h:.6f} 0 0 0")
        material = ET.SubElement(visual, "material")
        script = ET.SubElement(material, "script")
        _text(script, "uri", "file://media/materials/scripts/gazebo.material")
        _text(script, "name", "Gazebo/Grey")
        _text(material, "ambient", "1 1 1 1")


def _material_name_for_category(category: str) -> str:
    cat = str(category).strip().lower()
    if cat == "wall":
        return "Gazebo/DarkGrey"
    if cat in {"bed", "sofa", "chair", "stool", "table"}:
        return "Gazebo/Wood"
    if cat in {"sink", "bathtub", "toilet", "shower"}:
        return "Gazebo/White"
    return "Gazebo/Grey"


def _add_semantic_obstacle_model(
    world: ET.Element,
    *,
    world_name: str,
    boxes: Sequence[SemanticObstacleBox],
) -> None:
    model = ET.SubElement(world, "model", {"name": f"{world_name}_semantic_obstacles"})
    _text(model, "static", 1)
    for idx, box in enumerate(boxes):
        link = ET.SubElement(model, "link", {"name": f"{box.category}_{idx}"})
        _text(
            link,
            "pose",
            f"{box.center_x:.6f} {box.center_y:.6f} {box.center_z:.6f} 0 0 {box.yaw_rad:.6f}",
        )

        collision = ET.SubElement(link, "collision", {"name": f"{box.category}_{idx}_collision"})
        geometry = ET.SubElement(collision, "geometry")
        geom_box = ET.SubElement(geometry, "box")
        _text(geom_box, "size", f"{box.size_x:.6f} {box.size_y:.6f} {box.size_z:.6f}")
        _text(collision, "pose", "0 0 0 0 0 0")
        _text(collision, "max_contacts", 10)

        visual = ET.SubElement(link, "visual", {"name": f"{box.category}_{idx}_visual"})
        geometry = ET.SubElement(visual, "geometry")
        geom_box = ET.SubElement(geometry, "box")
        _text(geom_box, "size", f"{box.size_x:.6f} {box.size_y:.6f} {box.size_z:.6f}")
        _text(visual, "pose", "0 0 0 0 0 0")
        material = ET.SubElement(visual, "material")
        script = ET.SubElement(material, "script")
        _text(script, "uri", "file://media/materials/scripts/gazebo.material")
        _text(script, "name", _material_name_for_category(box.category))
        _text(material, "ambient", "1 1 1 1")


def _add_height_obstacle_model(
    world: ET.Element,
    *,
    world_name: str,
    m: PgmMap,
    rectangles: Sequence[HeightRectangle],
) -> None:
    model = ET.SubElement(world, "model", {"name": f"{world_name}_height_obstacles"})
    _text(model, "static", 1)
    for idx, (rect, height_m) in enumerate(rectangles):
        min_x, max_x, min_y, max_y = _rect_to_world(m, rect)
        size_x = max_x - min_x
        size_y = max_y - min_y
        center_x = 0.5 * (min_x + max_x)
        center_y = 0.5 * (min_y + max_y)
        half_h = 0.5 * float(height_m)

        link = ET.SubElement(model, "link", {"name": f"height_{idx}"})
        _text(link, "pose", f"{center_x:.6f} {center_y:.6f} 0 0 0 0")

        collision = ET.SubElement(link, "collision", {"name": f"height_{idx}_collision"})
        geometry = ET.SubElement(collision, "geometry")
        box = ET.SubElement(geometry, "box")
        _text(box, "size", f"{size_x:.6f} {size_y:.6f} {height_m:.6f}")
        _text(collision, "pose", f"0 0 {half_h:.6f} 0 0 0")
        _text(collision, "max_contacts", 10)

        visual = ET.SubElement(link, "visual", {"name": f"height_{idx}_visual"})
        geometry = ET.SubElement(visual, "geometry")
        box = ET.SubElement(geometry, "box")
        _text(box, "size", f"{size_x:.6f} {size_y:.6f} {height_m:.6f}")
        _text(visual, "pose", f"0 0 {half_h:.6f} 0 0 0")
        material = ET.SubElement(visual, "material")
        script = ET.SubElement(material, "script")
        _text(script, "uri", "file://media/materials/scripts/gazebo.material")
        _text(script, "name", "Gazebo/Orange")
        _text(material, "ambient", "1 1 1 1")


def _add_world_metadata(world: ET.Element, *, camera_pose: str) -> None:
    _text(world, "gravity", "0 0 -9.8")
    _text(world, "magnetic_field", "6e-06 2.3e-05 -4.2e-05")
    ET.SubElement(world, "atmosphere", {"type": "adiabatic"})
    physics = ET.SubElement(world, "physics", {"type": "ode"})
    _text(physics, "max_step_size", 0.001)
    _text(physics, "real_time_factor", 1)
    _text(physics, "real_time_update_rate", 1000)
    scene = ET.SubElement(world, "scene")
    _text(scene, "ambient", "0.4 0.4 0.4 1")
    _text(scene, "background", "0.7 0.7 0.7 1")
    _text(scene, "shadows", 1)
    audio = ET.SubElement(world, "audio")
    _text(audio, "device", "default")
    ET.SubElement(world, "wind")
    spherical = ET.SubElement(world, "spherical_coordinates")
    _text(spherical, "surface_model", "EARTH_WGS84")
    _text(spherical, "latitude_deg", 0)
    _text(spherical, "longitude_deg", 0)
    _text(spherical, "elevation", 0)
    _text(spherical, "heading_deg", 0)

    gui = ET.SubElement(world, "gui", {"fullscreen": "0"})
    camera = ET.SubElement(gui, "camera", {"name": "user_camera"})
    _text(camera, "pose", camera_pose)
    _text(camera, "view_controller", "orbit")
    _text(camera, "projection_type", "perspective")

    plugin = ET.SubElement(world, "plugin", {"name": "gazebo_ros_state", "filename": "libgazebo_ros_state.so"})
    ros = ET.SubElement(plugin, "ros")
    _text(ros, "namespace", "/gazebo")
    _text(plugin, "update_rate", 100.0)


def _build_common_world(
    *,
    world_name: str,
    plane_size_xy_m: float,
    camera_pose: str,
) -> Tuple[ET.Element, ET.Element]:
    sdf = ET.Element("sdf", {"version": "1.7"})
    world = ET.SubElement(sdf, "world", {"name": "default"})
    light = ET.SubElement(world, "light", {"name": "sun", "type": "directional"})
    _text(light, "cast_shadows", 1)
    _text(light, "pose", "0 0 10 0 0 0")
    _text(light, "diffuse", "0.8 0.8 0.8 1")
    _text(light, "specular", "0.2 0.2 0.2 1")
    attenuation = ET.SubElement(light, "attenuation")
    _text(attenuation, "range", 1000)
    _text(attenuation, "constant", 0.9)
    _text(attenuation, "linear", 0.01)
    _text(attenuation, "quadratic", 0.001)
    _text(light, "direction", "-0.5 0.1 -0.9")

    _add_plane_model(world, plane_size_xy_m=plane_size_xy_m)
    _add_world_metadata(world, camera_pose=camera_pose)
    return sdf, world


def _default_camera_pose(m: PgmMap) -> str:
    ox, oy = m.meta.origin_xy
    width_m = float(m.width) * float(m.meta.resolution)
    height_m = float(m.height) * float(m.meta.resolution)
    center_x = float(ox) + 0.5 * width_m
    center_y = float(oy) + 0.5 * height_m
    diag_m = math.hypot(width_m, height_m)
    return f"{center_x:.6f} {center_y:.6f} {max(diag_m * 0.9, 18.0):.6f} 0 1.35 -1.57"


def build_gazebo_world_xml(
    m: PgmMap,
    *,
    world_name: str,
    wall_height_m: float,
) -> Tuple[str, int]:
    rectangles = _occupied_rectangles(m)
    width_m = float(m.width) * float(m.meta.resolution)
    height_m = float(m.height) * float(m.meta.resolution)
    plane_size_xy_m = max(width_m, height_m) + 8.0
    sdf, world = _build_common_world(
        world_name=world_name,
        plane_size_xy_m=plane_size_xy_m,
        camera_pose=_default_camera_pose(m),
    )
    _add_obstacle_model(world, world_name=world_name, m=m, rectangles=rectangles, wall_height_m=wall_height_m)
    _indent(sdf)
    xml_text = ET.tostring(sdf, encoding="unicode")
    return f"<?xml version='1.0'?>\n{xml_text}\n", len(rectangles)


def build_gazebo_world_xml_from_semantics(
    m: PgmMap,
    *,
    world_name: str,
    boxes: Sequence[SemanticObstacleBox],
) -> Tuple[str, int]:
    width_m = float(m.width) * float(m.meta.resolution)
    height_m = float(m.height) * float(m.meta.resolution)
    plane_size_xy_m = max(width_m, height_m) + 8.0
    sdf, world = _build_common_world(
        world_name=world_name,
        plane_size_xy_m=plane_size_xy_m,
        camera_pose=_default_camera_pose(m),
    )
    _add_semantic_obstacle_model(world, world_name=world_name, boxes=boxes)
    _indent(sdf)
    xml_text = ET.tostring(sdf, encoding="unicode")
    return f"<?xml version='1.0'?>\n{xml_text}\n", len(boxes)


def build_gazebo_world_xml_hybrid(
    m: PgmMap,
    *,
    world_name: str,
    wall_height_m: float,
    wall_rectangles: Sequence[Rectangle],
    boxes: Sequence[SemanticObstacleBox],
) -> Tuple[str, int, int]:
    width_m = float(m.width) * float(m.meta.resolution)
    height_m = float(m.height) * float(m.meta.resolution)
    plane_size_xy_m = max(width_m, height_m) + 8.0
    sdf, world = _build_common_world(
        world_name=world_name,
        plane_size_xy_m=plane_size_xy_m,
        camera_pose=_default_camera_pose(m),
    )
    _add_obstacle_model(
        world,
        world_name=f"{world_name}_walls",
        m=m,
        rectangles=wall_rectangles,
        wall_height_m=wall_height_m,
    )
    _add_semantic_obstacle_model(world, world_name=world_name, boxes=boxes)
    _indent(sdf)
    xml_text = ET.tostring(sdf, encoding="unicode")
    return f"<?xml version='1.0'?>\n{xml_text}\n", len(wall_rectangles), len(boxes)


def build_gazebo_world_xml_hybrid_lidar(
    m: PgmMap,
    *,
    world_name: str,
    wall_height_m: float,
    wall_rectangles: Sequence[Rectangle],
    height_rectangles: Sequence[HeightRectangle],
) -> Tuple[str, int, int]:
    width_m = float(m.width) * float(m.meta.resolution)
    height_m = float(m.height) * float(m.meta.resolution)
    plane_size_xy_m = max(width_m, height_m) + 8.0
    sdf, world = _build_common_world(
        world_name=world_name,
        plane_size_xy_m=plane_size_xy_m,
        camera_pose=_default_camera_pose(m),
    )
    _add_obstacle_model(
        world,
        world_name=f"{world_name}_walls",
        m=m,
        rectangles=wall_rectangles,
        wall_height_m=wall_height_m,
    )
    _add_height_obstacle_model(
        world,
        world_name=world_name,
        m=m,
        rectangles=height_rectangles,
    )
    _indent(sdf)
    xml_text = ET.tostring(sdf, encoding="unicode")
    return f"<?xml version='1.0'?>\n{xml_text}\n", len(wall_rectangles), len(height_rectangles)


def _write_alignment_yaml(
    out_dir: Path,
    *,
    world_name: str,
    map_yaml: Path,
    scene_glb: Path | None,
    alignment_payload: dict,
    robot_poses_payload: dict,
) -> Path:
    map_yaml_rel = Path(
        os.path.relpath(map_yaml, start=out_dir)
    ).as_posix()
    scene_glb_rel = (
        Path(os.path.relpath(scene_glb, start=out_dir)).as_posix()
        if scene_glb is not None
        else None
    )
    payload = {
        "world_name": world_name,
        "map_yaml": map_yaml_rel,
        "scene_glb": scene_glb_rel,
        "map_to_habitat": alignment_payload,
        "gazebo_robot_poses": robot_poses_payload,
    }
    path = out_dir / "habitat_alignment.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _sync_to_install_share(
    out_dir: Path,
    *,
    world_name: str,
    scene_glb: Path | None,
    alignment_payload: dict,
    robot_poses_payload: dict,
) -> Path | None:
    workspace_root = Path(__file__).resolve().parents[3]
    install_dir = (
        workspace_root
        / "SenseSimulation"
        / "install"
        / "simulation_bringup"
        / "share"
        / "simulation_bringup"
        / "world"
        / world_name
    )
    install_parent = install_dir.parent
    if not install_parent.exists():
        return None
    install_dir.mkdir(parents=True, exist_ok=True)
    for filename in (
        f"{world_name}.world",
        f"{world_name}.yaml",
        f"{world_name}.pgm",
    ):
        src = out_dir / filename
        if src.exists():
            shutil.copy2(src, install_dir / filename)
    map_yaml_path = install_dir / f"{world_name}.yaml"
    if map_yaml_path.exists():
        _write_alignment_yaml(
            install_dir,
            world_name=world_name,
            map_yaml=map_yaml_path,
            scene_glb=scene_glb,
            alignment_payload=alignment_payload,
            robot_poses_payload=robot_poses_payload,
        )
    return install_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-profile", default=DEFAULT_SCENE_PROFILE_NAME)
    ap.add_argument("--map-yaml", default=None)
    ap.add_argument("--scene-glb", default=None)
    ap.add_argument("--world-name", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--wall-height-m", type=float, default=2.5)
    ap.add_argument(
        "--generator",
        choices=("auto", "occupancy_rects", "semantic_obb", "hybrid_semantic", "hybrid_lidar"),
        default="auto",
        help="auto uses hybrid_semantic when a Habitat scene is available, otherwise occupancy_rects",
    )
    ap.add_argument("--height-npy", default=None)
    ap.add_argument("--height-quantization-m", type=float, default=0.25)
    ap.add_argument("--min-column-height-m", type=float, default=0.2)
    args = ap.parse_args()

    profile = get_scene_profile(args.scene_profile) if args.scene_profile else None
    map_yaml = Path(args.map_yaml) if args.map_yaml else (profile.map_yaml if profile is not None else None)
    scene_glb = Path(args.scene_glb) if args.scene_glb else (profile.scene_glb if profile is not None else None)
    if map_yaml is None:
        raise ValueError("--map-yaml is required when no scene profile is provided")
    world_name = args.world_name or (profile.name if profile is not None else map_yaml.parent.name)
    out_dir = Path(args.out_dir) if args.out_dir else (profile.gazebo_world_dir if profile is not None else map_yaml.parent)

    m = load_ros_map(map_yaml)
    generator_mode = str(args.generator)
    if generator_mode == "auto":
        generator_mode = "hybrid_semantic" if scene_glb is not None and scene_glb.exists() else "occupancy_rects"

    if generator_mode in {"semantic_obb", "hybrid_semantic"}:
        if scene_glb is None or not scene_glb.exists():
            raise FileNotFoundError("semantic_obb mode requires an existing --scene-glb")
        alignment_payload = alignment_dict(profile) if profile is not None else {
            "tx_m": 0.0,
            "tz_m": 0.0,
            "yaw_rad": 0.0,
            "ground_y_m": 0.0,
        }
        if generator_mode == "semantic_obb":
            semantic_boxes = _build_semantic_obstacle_boxes(
                scene_glb=scene_glb,
                alignment_payload=alignment_payload,
            )
            world_xml, primitive_count = build_gazebo_world_xml_from_semantics(
                m,
                world_name=world_name,
                boxes=semantic_boxes,
            )
            count_lines = [("semantic_boxes", primitive_count)]
        else:
            wall_rectangles = _outside_wall_rectangles(m)
            semantic_boxes = _build_semantic_obstacle_boxes(
                scene_glb=scene_glb,
                alignment_payload=alignment_payload,
                exclude_categories={"wall"},
            )
            world_xml, wall_count, box_count = build_gazebo_world_xml_hybrid(
                m,
                world_name=world_name,
                wall_height_m=float(args.wall_height_m),
                wall_rectangles=wall_rectangles,
                boxes=semantic_boxes,
            )
            count_lines = [("wall_rectangles", wall_count), ("semantic_boxes", box_count)]
    elif generator_mode == "hybrid_lidar":
        if args.height_npy is None:
            raise ValueError("--height-npy is required for generator=hybrid_lidar")
        height_path = Path(args.height_npy)
        if not height_path.exists():
            raise FileNotFoundError(str(height_path))
        height_grid_m = np.load(height_path)
        height_rectangles = _height_rectangles(
            height_grid_m,
            min_height_m=float(args.min_column_height_m),
            quantization_m=float(args.height_quantization_m),
        )
        wall_rectangles = _outside_wall_rectangles(m)
        world_xml, wall_count, column_count = build_gazebo_world_xml_hybrid_lidar(
            m,
            world_name=world_name,
            wall_height_m=float(args.wall_height_m),
            wall_rectangles=wall_rectangles,
            height_rectangles=height_rectangles,
        )
        count_lines = [("wall_rectangles", wall_count), ("height_columns", column_count)]
    else:
        world_xml, primitive_count = build_gazebo_world_xml(
            m,
            world_name=world_name,
            wall_height_m=float(args.wall_height_m),
        )
        count_lines = [("rectangles", primitive_count)]
    out_dir.mkdir(parents=True, exist_ok=True)
    world_path = out_dir / f"{world_name}.world"
    world_path.write_text(world_xml, encoding="utf-8")
    map_img_path, map_yaml_path = save_ros_map(
        m,
        out_dir,
        image_name=f"{world_name}.pgm",
        yaml_name=f"{world_name}.yaml",
    )

    alignment_payload = alignment_dict(profile) if profile is not None else {
        "tx_m": 0.0,
        "tz_m": 0.0,
        "yaw_rad": 0.0,
        "ground_y_m": 0.0,
    }
    robot_poses_payload = {}
    if profile is not None:
        for robot_name, pose in profile.gazebo_robot_poses.items():
            robot_poses_payload[robot_name] = {
                "x": float(pose.x),
                "y": float(pose.y),
                "z": float(pose.z),
                "yaw": float(pose.yaw),
            }
    alignment_path = _write_alignment_yaml(
        out_dir,
        world_name=world_name,
        map_yaml=map_yaml_path,
        scene_glb=scene_glb,
        alignment_payload=alignment_payload,
        robot_poses_payload=robot_poses_payload,
    )
    install_dir = _sync_to_install_share(
        out_dir,
        world_name=world_name,
        scene_glb=scene_glb,
        alignment_payload=alignment_payload,
        robot_poses_payload=robot_poses_payload,
    )

    print(f"wrote world: {world_path}")
    print(f"wrote map:   {map_yaml_path}")
    print(f"wrote image: {map_img_path}")
    print(f"wrote align: {alignment_path}")
    if install_dir is not None:
        print(f"synced:     {install_dir}")
    print(f"generator:   {generator_mode}")
    for label, count in count_lines:
        print(f"{label}:  {count}")
    print(f"world_name:  {world_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
