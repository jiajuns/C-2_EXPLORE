"""v12d four-mechanism footprints for the MP3D / HSSD test sets (taxonomy v12d_four_mechanisms.v1).

Regexes, height bands, low-instance rule, raster and the verified map mirror are taken from
the shared builder ~/sjj_ws/asym/build_mech_footprints.py (verbatim copy imported here as
`mech`); HM3D-val runs that builder unchanged.  Dataset adaptations (no per-vertex semantic
mesh in MP3D / HSSD):
  MP3D  instances = .house objects (OBB + raw category, '#' -> ' '); member points = dense
        surface samples of the render mesh inside the OBB (+0.05 m).  floor_z = median height
        of points in 'floor'-category OBBs (same regex as the shared builder).  Extra
        transparent source: Matterport 'window*' mesh nodes (glass panes Matterport marks and
        renders transparent).  negative excludes the floor plane |z| < 0.05 m, because an OBB
        also contains the floor around / under a staircase.
  HSSD  instances = scene_instance objects (exact meshes, lexicon class of semantic_id);
        the stage (walls / floors) has no labels, so floor_z = median height of stage + object
        points within 0.3 m of ground_y on nav-free cells.
Output keys = the shared format (transparent, negative, overhang_full, overhang_legs, low,
categories, taxonomy, floor_z) + aliases glass (= transparent) and drop (= negative) so the
code_vis2 loader also reads the files, + meta.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import binary_closing, binary_dilation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path.home() / "sjj_ws/g1e"))
import build_mech_footprints as mech  # noqa: E402  (verbatim copy of the shared v12d builder)
from build_bs_footprints import to_grid, alignment_stats, floor_offset  # noqa: E402

FLOOR_CAT = re.compile(r"floor|floor /otherroom|ground")
# MP3D only: objects whose mpcat40 class is structural or annotation junk are never 'low'
# (e.g. raw 'remove' / 'delete' = mpcat40 void, 'moulding' = wall)
MP3D_STRUCT_MPC = {"void", "wall", "floor", "ceiling", "door", "window", "stairs", "railing", "column", "beam",
                   "unlabeled", "misc"}


def is_low_cat(cat: str) -> bool:
    return bool(mech.LOW_ALWAYS.search(cat)) or (cat != "" and not mech.STRUCTURAL.search(cat))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["mp3d", "hssd"])
    ap.add_argument("--panel", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--indices", default="")
    ap.add_argument("--band-lo", type=float, default=0.10)
    ap.add_argument("--band-hi", type=float, default=0.40)
    ap.add_argument("--step-hi", type=float, default=0.20)
    ap.add_argument("--overhang-hi", type=float, default=1.20)
    ap.add_argument("--low-min", type=float, default=0.03)
    ap.add_argument("--low-max", type=float, default=0.22)
    ap.add_argument("--obb-margin", type=float, default=0.05)
    ap.add_argument("--density", type=float, default=1000.0)
    ap.add_argument("--floor-eps", type=float, default=0.05)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from st_entrygraph_lite.maps import load_ros_map
    from build_bs_footprints import member_points

    sel = {int(v) for v in args.indices.split(",") if v.strip()}
    root = Path(args.data_root).expanduser()
    for li, line in enumerate(Path(args.panel).read_text().splitlines()):
        if not line.strip() or (sel and li not in sel):
            continue
        y = Path(line.strip())
        mapdir = y.parent
        out = args.out / f"{mapdir.name}.npz"
        if out.exists():
            continue
        t0 = time.time()
        meta = yaml.safe_load(y.read_text())
        align = yaml.safe_load((mapdir / "habitat_alignment.yaml").read_text())["map_to_habitat"]
        gt = load_ros_map(y).grid
        h, w = gt.shape
        extra_t = None
        if args.dataset == "mp3d":
            from build_mp3d_footprints import parse_house, sample_points
            sid = mapdir.name.split("_")[1]
            hc, objs = parse_house(root / sid / f"{sid}.house")
            g0 = float(align["ground_y_m"])
            P, extra_t = sample_points(root / sid / f"{sid}.glb", args.density, seed=li, zrange=(g0 - 4.3, g0 + 1.7))
            P = P.astype(np.float64)
            objlist = [(hc.get(ci, ("", ""))[0], ("obb", c, a0, a1, r)) for ci, c, a0, a1, r in objs]
            mpc_of = {hc.get(ci, ("", ""))[0]: hc.get(ci, ("", ""))[1] for ci, *_ in objs}
            v = np.stack([P[:, 0], P[:, 2], -P[:, 1]], axis=1)
        else:
            from hssd_adapter import hssd_scene_points
            P, ol, _ = hssd_scene_points(root, mapdir, align)
            objlist = [(name, geo) for name, _, geo in ol]
            mpc_of = {}
            v = P
        gx, gy, mzh, gyn = to_grid(v, align, meta, h)
        del v
        inb = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
        order = np.argsort(P[:, 0], kind="stable")
        xs = P[order, 0]
        uniq = sorted({c for c, _ in objlist} - {""})
        tset, nset, oset = mech.classify(uniq)
        # floor_z
        floor_src = "measured(nav-free, |z|<0.3)"
        floor_z = None
        if args.dataset == "mp3d":
            fl_idx = [member_points(P, geo, args.obb_margin, order, xs) for c, geo in objlist if FLOOR_CAT.fullmatch(c or "")]
            fl_idx = np.concatenate(fl_idx) if fl_idx else np.zeros(0, int)
            if len(fl_idx) > 1000:
                floor_z = float(np.median(mzh[fl_idx]))
                floor_src = "median of floor-category OBB points"
        if floor_z is None:
            floor_z = floor_offset(gx, gy, mzh, inb, gt)
        if abs(floor_z) > 0.5:
            floor_z, floor_src = 0.0, "reset to 0 (|floor_z| > 0.5)"
        z = mzh - floor_z
        is_t = np.zeros(len(P), bool); is_n = np.zeros(len(P), bool)
        is_o = np.zeros(len(P), bool); is_l = np.zeros(len(P), bool)
        lowcats, n_low = set(), 0
        for cat, geo in objlist:
            kt, kn, ko = cat in tset, cat in nset, cat in oset
            lowc = is_low_cat(cat) and mpc_of.get(cat, "") not in MP3D_STRUCT_MPC
            if not (kt or kn or ko or lowc):
                continue
            idx = member_points(P, geo, args.obb_margin, order, xs)
            if idx is None or len(idx) == 0:
                continue
            if kt:
                is_t[idx] = True
            if kn:
                is_n[idx] = True
            if ko:
                is_o[idx] = True
            if lowc:
                zi = z[idx]
                if args.low_min <= float(zi.max()) <= args.low_max and float(zi.min()) > -0.10:
                    is_l[idx] = True
                    lowcats.add(cat)
                    n_low += 1
        tsrc = sorted(tset)
        if extra_t is not None and extra_t.any():
            is_t |= extra_t
            tsrc = tsrc + ["<matterport window mesh node>"]
        del order, xs
        band = (z >= args.band_lo) & (z <= args.band_hi)

        def raster(s):
            m = np.zeros((h, w), bool)
            m[gy[s], gx[s]] = True
            m = binary_closing(m, iterations=1)
            return binary_dilation(m, iterations=1)

        neg_sel = inb & is_n & (z >= -4.0) & (z <= args.step_hi)
        if args.dataset == "mp3d":
            neg_sel &= np.abs(z) >= args.floor_eps
        masks = {
            "transparent": raster(inb & is_t & band),
            "negative": raster(neg_sel),
            "overhang_full": raster(inb & is_o & (z >= 0.05) & (z <= args.overhang_hi)),
            "overhang_legs": raster(inb & is_o & band),
            "low": raster(inb & is_l),
        }
        masks["overhang_legs"] &= masks["overhang_full"]
        al = alignment_stats(gx, gy, gyn, mzh, gt, h, w)
        mm = {"dataset": args.dataset, "floor_z_source": floor_src, "points": int(len(P)),
              "convention": "map_y = 2*oy + H*res - y_rot (verified mirror)",
              "adaptation": "OBB members (MP3D) / object instances (HSSD); see docstring",
              "params": {k: getattr(args, k) for k in ("band_lo", "band_hi", "step_hi", "overhang_hi", "low_min",
                                                     "low_max", "obb_margin", "density", "floor_eps")}}
        np.savez_compressed(
            out, **{k: m.astype(np.uint8) for k, m in masks.items()},
            glass=masks["transparent"].astype(np.uint8), drop=masks["negative"].astype(np.uint8),
            categories=json.dumps({"transparent": tsrc, "negative": sorted(nset), "overhang": sorted(oset),
                                   "low": sorted(lowcats)}),
            taxonomy="v12d_four_mechanisms.v1", floor_z=floor_z, meta=json.dumps(mm),
        )
        rec = {"scene": mapdir.name, "panel_index": li, "seconds": round(time.time() - t0, 1),
               "floor_z": round(floor_z, 3), "floor_z_source": floor_src, "low_instances": n_low, **al}
        for k, m in masks.items():
            rec[k] = int(m.sum())
            rec[k + "_on_free"] = int((m & (gt == 0)).sum())
        print(json.dumps(rec), flush=True)
        del P, gx, gy, mzh, gyn, inb, z, is_t, is_n, is_o, is_l
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
