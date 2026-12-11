"""Four-mechanism planar-lidar failure footprints on the Lite map grid (v12d taxonomy).

Mechanisms (one mapping table shared by train/dev/test, see 重投计划/盲区四类机制映射.md):
  transparent  glass / windows / mirrors / glass doors / shower screens / glossy panels, vertices in the
               scan band [band_lo, band_hi] (only glass that crosses the scan plane fools the lidar)
  negative     descending stairs / steps / drop-offs: stair-like vertices from below the floor up to step_hi
  overhang     furniture whose occupied volume is above the scan plane over part of its footprint: tables,
               desks, counters, islands, shelving / racks / bookcases / open-frame cabinets, raised-frame
               beds / sofas / chairs / benches, protruding shelves, hanging objects.  overhang_full = vertices in
               [0.05, overhang_hi]; overhang_legs = the same categories inside the scan band (legs, pedestals,
               solid sides: the only part the lidar returns)
  low          obstacles entirely below the scan plane: every non-structural, non-flat instance whose maximum
               height above the floor is in [low_min, low_max] (boxes, bins, shoes, toys, low clutter,
               thresholds) -- per instance, so a tall object is never "low"
Grid / transform: identical to build_blindspot_footprints.py (Z-up mesh -> habitat; Lite map y is the vertical
mirror of the rotated habitat coordinate -- verified flip).  Masks are hole-closed and dilated by one cell.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import binary_closing, binary_dilation

sys.path.insert(0, str(Path.home() / "sjj_ws/g1e"))
from build_semantic_footprints import load_vertices_with_colors, parse_descriptor  # noqa: E402

TRANSPARENT = re.compile(r"mirror|window|glass|sliding door|shower door|shower screen|glossy|display case|vitrine")
TRANSPARENT_EXCL = re.compile(
    r"frame|curtain|shade|shutter|sill|blind|rod|glasses|hourglass|container|cup|bottle|vase|"
    r"lamp|light|knob|handle|hinge|bar\b|soap|shelf|cubby|tap|head|hose|dial|valve|caddy|seat|"
    r"bench|mat|floor|ceiling|tray|base|pipe|battery|utensil|hanger|grab|rail|motor|opener|cleaner|wiper")
NEGATIVE = re.compile(r"stair|\bstep\b|stairwell|staircase|bottom of stairs|\bledge\b|drop")
NEGATIVE_EXCL = re.compile(r"rail|banister|handrail|wall|ceiling|trim|skirt|frame|handle|stepper|stool|doorstep|under|window")
OVERHANG = re.compile(
    r"table|desk|counter|kitchen island|^island$|shelf|shelves|rack|bookcase|bookshelf|cabinet|wardrobe|dresser|"
    r"drawer|nightstand|sideboard|cupboard|bed\b|bed frame|bunk|sofa|couch|chair|armchair|bench|stool|ottoman|"
    r"piano|tv stand|console|hanging|coat|towel rail|vanity")
OVERHANG_EXCL = re.compile(r"lamp|tablet|cloth|organizer|clutter|item|pad|cabinet door|counter door|table stand|"
                           r"bedspread|bed sheet|bedding|pillow|blanket|cushion|mattress cover")
STRUCTURAL = re.compile(r"floor|wall|ceiling|door|window|stair|step|rug|carpet|mat\b|doormat|beam|column|pillar|"
                        r"baseboard|skirting|vent|outlet|socket|switch|light|lamp|frame|curtain|blind|unknown|"
                        r"object$|misc|^$")
LOW_ALWAYS = re.compile(r"threshold|doorstep|door sill")
MECH = ("transparent", "negative", "overhang", "low")


def classify(uniq):
    t = {c for c in uniq if TRANSPARENT.search(c) and not TRANSPARENT_EXCL.search(c)}
    n = {c for c in uniq if NEGATIVE.search(c) and not NEGATIVE_EXCL.search(c)}
    o = {c for c in uniq if OVERHANG.search(c) and not OVERHANG_EXCL.search(c)}
    return t, n, o


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--semantic-root", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--band-lo", type=float, default=0.10)
    ap.add_argument("--band-hi", type=float, default=0.40)
    ap.add_argument("--step-hi", type=float, default=0.20)
    ap.add_argument("--overhang-hi", type=float, default=1.20)
    ap.add_argument("--low-min", type=float, default=0.03)
    ap.add_argument("--low-max", type=float, default=0.22)
    ap.add_argument("--names", default=None, help="optional file with map-dir names to restrict to")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    keep = set(Path(args.names).read_text().split()) if args.names else None
    sem_root = Path(args.semantic_root).expanduser()
    sem_by_id = {d.name.split("-", 1)[1]: d for d in sem_root.iterdir() if d.is_dir() and "-" in d.name}
    from st_entrygraph_lite.maps import load_ros_map
    for li, line in enumerate(Path(args.panel).read_text().splitlines()):
        y = Path(line.strip())
        if not line.strip():
            continue
        mapdir = y.parent
        if keep is not None and mapdir.name not in keep:
            continue
        sid = mapdir.name.split("_")[2]
        if sid not in sem_by_id:
            continue
        out = args.out / f"{mapdir.name}.npz"
        if out.exists():
            continue
        d = sem_by_id[sid]
        meta = yaml.safe_load(y.read_text())
        align = yaml.safe_load((mapdir / "habitat_alignment.yaml").read_text())["map_to_habitat"]
        res = float(meta["resolution"]); ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
        gt = load_ros_map(y).grid
        h, w = gt.shape
        c2c = parse_descriptor(d / f"{sid}.semantic.txt")
        v, col = load_vertices_with_colors(d / f"{sid}.semantic.glb")
        v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)
        key = (col[:, 0].astype(np.int64) << 16) | (col[:, 1].astype(np.int64) << 8) | col[:, 2].astype(np.int64)
        ukeys, inv = np.unique(key, return_inverse=True)
        ucats = np.array([c2c.get("%06X" % int(k), "") for k in ukeys], dtype=object)
        cats = ucats[inv]
        c, s = math.cos(align["yaw_rad"]), math.sin(align["yaw_rad"])
        dx, dz = v[:, 0] - align["tx_m"], v[:, 2] - align["tz_m"]
        mx, my = c * dx + s * dz, -s * dx + c * dz
        my = oy + (oy + h * res) - my                       # verified Lite map mirror
        mzh = v[:, 1] - align["ground_y_m"]
        # heights relative to the actual floor mesh (the alignment ground_y sits ~0.13 m above the floor
        # in HM3D, same offset as found for the rendered depth): median height of "floor" vertices
        is_floor = np.isin(cats, [k for k in set(ucats.tolist()) if re.fullmatch(r"floor|floor /otherroom|ground", k or "")])
        floor_z = float(np.median(mzh[is_floor])) if int(is_floor.sum()) > 1000 else 0.0
        if abs(floor_z) > 0.5:
            floor_z = 0.0
        mzh = mzh - floor_z
        gx = np.floor((mx - ox) / res).astype(int); gy = np.floor((my - oy) / res).astype(int)
        inb = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
        tset, nset, oset = classify(sorted(set(ucats.tolist()) - {""}))
        is_t = np.isin(cats, list(tset)); is_n = np.isin(cats, list(nset)); is_o = np.isin(cats, list(oset))
        band = (mzh >= args.band_lo) & (mzh <= args.band_hi)
        # per-instance max height (instance = colour key) for the "low" mechanism
        inst_max = np.full(len(ukeys), -np.inf); np.maximum.at(inst_max, inv, mzh)
        inst_min = np.full(len(ukeys), np.inf); np.minimum.at(inst_min, inv, mzh)
        low_inst = np.array([
            (bool(LOW_ALWAYS.search(cat)) or (cat != "" and not STRUCTURAL.search(cat)))
            and args.low_min <= mx_ <= args.low_max and mn_ > -0.10
            for cat, mx_, mn_ in zip(ucats.tolist(), inst_max, inst_min)])
        is_l = low_inst[inv]

        def raster(sel):
            m = np.zeros((h, w), bool)
            m[gy[sel], gx[sel]] = True
            m = binary_closing(m, iterations=1)
            return binary_dilation(m, iterations=1)

        masks = {
            "transparent": raster(inb & is_t & band),
            "negative": raster(inb & is_n & (mzh >= -4.0) & (mzh <= args.step_hi)),
            "overhang_full": raster(inb & is_o & (mzh >= 0.05) & (mzh <= args.overhang_hi)),
            "overhang_legs": raster(inb & is_o & band),
            "low": raster(inb & is_l),
        }
        masks["overhang_legs"] &= masks["overhang_full"]
        lowcats = sorted({cat for cat, f in zip(ucats.tolist(), low_inst) if f})
        np.savez_compressed(out, **{k: m.astype(np.uint8) for k, m in masks.items()},
                            categories=json.dumps({"transparent": sorted(tset), "negative": sorted(nset),
                                                   "overhang": sorted(oset), "low": lowcats}),
                            taxonomy="v12d_four_mechanisms.v1", floor_z=floor_z)
        rec = {"scene": mapdir.name, "panel_index": li}
        for k, m in masks.items():
            rec[k] = int(m.sum()); rec[k + "_on_free"] = int((m & (gt == 0)).sum())
        rec["low_instances"] = int(low_inst.sum()); rec["floor_z"] = round(floor_z, 3)
        print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
