from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import yaml

try:
    import numpy as np
except Exception as e:  # pragma: no cover
    raise RuntimeError("st_entrygraph_lite requires numpy") from e


@dataclass(frozen=True)
class MapMeta:
    resolution: float
    origin_xy: Tuple[float, float]
    occupied_thresh: float
    free_thresh: float


@dataclass(frozen=True)
class PgmMap:
    grid: "np.ndarray"
    meta: MapMeta

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        ox, oy = self.meta.origin_xy
        gx = int((x - ox) / self.meta.resolution)
        gy = int((y - oy) / self.meta.resolution)
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        ox, oy = self.meta.origin_xy
        x = (gx + 0.5) * self.meta.resolution + ox
        y = (gy + 0.5) * self.meta.resolution + oy
        return x, y


def _read_pgm(path: Path) -> "np.ndarray":
    data = path.read_bytes()
    if not data.startswith(b"P5"):
        raise ValueError(f"Unsupported PGM format: {path}")

    tokens = []
    idx = 2  # skip magic number
    n = len(data)
    while idx < n and len(tokens) < 3:
        while idx < n and chr(data[idx]).isspace():
            idx += 1
        if idx >= n:
            break
        if data[idx] == ord("#"):
            while idx < n and data[idx] not in (ord("\n"), ord("\r")):
                idx += 1
            continue
        start = idx
        while idx < n and not chr(data[idx]).isspace():
            idx += 1
        tokens.append(data[start:idx])

    if len(tokens) < 3:
        raise ValueError(f"Invalid PGM header: {path}")

    width = int(tokens[0])
    height = int(tokens[1])
    maxval = int(tokens[2])
    if maxval > 255:
        raise ValueError(f"Unsupported PGM maxval {maxval}: {path}")

    while idx < n and chr(data[idx]).isspace():
        idx += 1
    raw = data[idx:]
    img = np.frombuffer(raw, dtype=np.uint8, count=width * height).reshape((height, width))
    return img


def load_ros_map(map_yaml: str | Path) -> PgmMap:
    map_yaml = Path(map_yaml)
    y = yaml.safe_load(map_yaml.read_text(encoding="utf-8"))
    image_path = (map_yaml.parent / y["image"]).resolve()
    resolution = float(y["resolution"])
    origin = y.get("origin", [0.0, 0.0, 0.0])
    origin_xy = (float(origin[0]), float(origin[1]))
    occupied_thresh = float(y.get("occupied_thresh", 0.65))
    free_thresh = float(y.get("free_thresh", 0.196))

    img = _read_pgm(image_path)
    img = np.flipud(img)
    occ_prob = (255.0 - img.astype(np.float32)) / 255.0

    gt = np.zeros_like(img, dtype=np.int8)
    gt[occ_prob >= occupied_thresh] = 1
    gt[occ_prob <= free_thresh] = 0
    mid = (occ_prob > free_thresh) & (occ_prob < occupied_thresh)
    gt[mid] = -1

    return PgmMap(
        grid=gt,
        meta=MapMeta(
            resolution=resolution,
            origin_xy=origin_xy,
            occupied_thresh=occupied_thresh,
            free_thresh=free_thresh,
        ),
    )


def save_ros_map(
    m: PgmMap,
    out_dir: str | Path,
    *,
    image_name: str = "map.pgm",
    yaml_name: str = "map.yaml",
    unknown_gray: int = 205,
    free_gray: int = 254,
    occupied_gray: int = 0,
) -> Tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_path = out_dir / image_name
    yaml_path = out_dir / yaml_name

    grid = m.grid.astype(np.int16, copy=False)
    img = np.full((grid.shape[0], grid.shape[1]), fill_value=unknown_gray, dtype=np.uint8)
    img[grid == 0] = np.uint8(free_gray)
    img[grid == 1] = np.uint8(occupied_gray)
    img = np.flipud(img)

    header = f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode("ascii")
    img_path.write_bytes(header + img.tobytes(order="C"))

    y = {
        "image": img_path.name,
        "resolution": float(m.meta.resolution),
        "origin": [float(m.meta.origin_xy[0]), float(m.meta.origin_xy[1]), 0.0],
        "occupied_thresh": float(m.meta.occupied_thresh),
        "free_thresh": float(m.meta.free_thresh),
        "negate": 0,
    }
    yaml_path.write_text(yaml.safe_dump(y, sort_keys=False), encoding="utf-8")
    return img_path, yaml_path


def save_ground_height_grid(
    ground_height_grid: "np.ndarray",
    out_dir: str | Path,
    *,
    filename: str = "ground_height_grid.npy",
) -> Path:
    """Save the per-cell ground height grid as a .npy file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    np.save(str(path), np.asarray(ground_height_grid, dtype=np.float32))
    return path


def load_ground_height_grid(
    map_yaml: str | Path,
    *,
    filename: str = "ground_height_grid.npy",
) -> "np.ndarray":
    """Load the per-cell ground height grid from a .npy file alongside the map.

    Returns a zero array if the file does not exist (backward compatibility).
    """
    map_yaml = Path(map_yaml)
    path = map_yaml.parent / filename
    if path.exists():
        return np.load(str(path)).astype(np.float32)
    # Fallback: return zero grid matching the map dimensions
    y = yaml.safe_load(map_yaml.read_text(encoding="utf-8"))
    image_path = (map_yaml.parent / y["image"]).resolve()
    img = _read_pgm(image_path)
    return np.zeros((img.shape[0], img.shape[1]), dtype=np.float32)
