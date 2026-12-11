"""Per-scene SegFormer semantic cache on the Lite map grid (blind-spot protocol).

Each scene is rendered once (Habitat-sim, the Lite RGB-D camera: 320x240, hfov 90 deg,
height 1.25 m, depth cap 5 m) from a lattice of free-space viewpoints x 8 headings.
SegFormer-b0 (frozen ADE20K checkpoint + the icfm_indoor16 remap) runs on the GPU in
fp16 batches; every valid depth pixel is projected to its map cell (same pinhole /
camera_to_world convention as TeamWorldBeliefFuser) and the 16-class probabilities are
accumulated per cell.  At simulation time the 'segformer' correction reads this cache
for the cells inside the camera frustum, so a rollout stays at Lite speed.

Validation (held-out): ``--probes`` random poses not on the lattice are rendered and
segmented individually; for every cell hit by >= ``--min-pixels`` pixels of a probe
frame we compare the per-frame argmax with the cache argmax (all classes, and the
hazard mask glass / stairs / table), and the cache hazard mask with the HM3DSem
footprint labels.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

H = Path.home() / "sjj_ws"
HAZARD = {"window_glass_mirror": 1, "stairs_railing": 2, "table_counter": 3}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", default=str(H / "e9_verify/panel_xjx.txt"))
    ap.add_argument("--indices", required=True, help="comma list of panel indices")
    ap.add_argument("--glb-root", default=str(Path.home() / "HM3D/habitat"))
    ap.add_argument("--footprints", default=str(H / "asym/footprints"))
    ap.add_argument("--out", default=str(H / "asym/segcache"))
    ap.add_argument("--spacing-m", type=float, default=0.75)
    ap.add_argument("--headings", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--probes", type=int, default=64)
    ap.add_argument("--min-pixels", type=int, default=5)
    ap.add_argument("--max-depth-m", type=float, default=5.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--checkpoint", default=None, help="SegFormer HF dir (default: frozen ADE20K b0)")
    ap.add_argument("--floor-eps", type=float, default=0.08)
    ap.add_argument("--band-hi", type=float, default=1.3)
    args = ap.parse_args()

    from simulation_habitat.lite_visual_env import (
        MultiLiteVisualEnv,
        _extract_agent_sensor_observation,
        _visual_calibration_from_pose,
    )
    from graph_scorer.runtime_visual_belief import load_runtime_segformer_encoder
    from graph_scorer.visual_world_belief import _project_depth

    A = H / "e9_verify/frozen_artifacts"
    enc = load_runtime_segformer_encoder(
        args.checkpoint or (A / "segformer-b0-finetuned-ade-512-512/489d5cd81a0b59fab9b7ea758d3548ebe99677da"),
        A / "visual_ontology/icfm_indoor16_exact_label_v1.json",
        device=args.device,
    )
    names = list(enc.ontology_names)
    hz_ids = {names.index(k): v for k, v in HAZARD.items()}
    model = enc.model.half() if args.device.startswith("cuda") else enc.model
    remap = enc.ontology_remap.to(args.device)
    mean = torch.tensor(enc.processor.image_mean, device=args.device).view(1, 3, 1, 1)
    std = torch.tensor(enc.processor.image_std, device=args.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def segment(rgbs: np.ndarray) -> torch.Tensor:
        """[B,H,W,3] uint8 -> [B,16,H,W] ontology probabilities (float32, cpu)."""
        x = torch.as_tensor(rgbs, device=args.device).permute(0, 3, 1, 2).float() / 255.0
        hh, ww = x.shape[-2:]
        x = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        if args.device.startswith("cuda"):
            x = x.half()
        logits = model(pixel_values=x).logits.float()
        logits = F.interpolate(logits, size=(hh, ww), mode="bilinear", align_corners=False)
        p = torch.softmax(logits, dim=1)
        q = torch.einsum("os,bshw->bohw", remap.float(), p)
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return q.cpu()

    args_out = Path(args.out)
    args_out.mkdir(parents=True, exist_ok=True)
    panel = [l.strip() for l in Path(args.panel).read_text().splitlines() if l.strip()]
    for idx in [int(v) for v in args.indices.split(",") if v.strip()]:
        y = panel[idx]
        name = Path(y).parent.name
        out = args_out / f"{name}.npz"
        if out.exists():
            print(json.dumps({"scene": name, "skip": "exists"}), flush=True)
            continue
        sid = name.split("_")[2]
        glbs = sorted(Path(args.glb_root).glob(f"*-{sid}/{sid}.basis.glb"))
        if not glbs:
            print(json.dumps({"scene": name, "error": "no glb"}), flush=True)
            continue
        t0 = time.time()
        env = MultiLiteVisualEnv(
            num_agents=1, map_yaml=y, scene_glb=str(glbs[0]), render_mode="embedded",
            width=320, height=240, seed=0, camera_depth_max_range_m=args.max_depth_m,
        )
        nav = np.asarray(env._gt_map.grid)
        hgt, wid = nav.shape
        res = float(env.map_resolution)
        origin = tuple(float(v) for v in env.map_origin_xy)
        free = nav == 0
        clear = free.copy()
        clear[1:, :] &= free[:-1, :]; clear[:-1, :] &= free[1:, :]
        clear[:, 1:] &= free[:, :-1]; clear[:, :-1] &= free[:, 1:]
        step = max(1, int(round(args.spacing_m / res)))
        lattice = [(gx, gy) for gy in range(0, hgt, step) for gx in range(0, wid, step) if clear[gy, gx]]
        poses = []
        for gx, gy in lattice:
            x, yy = env.grid_to_world(gx, gy)
            for k in range(args.headings):
                poses.append((x, yy, 2 * math.pi * k / args.headings))
        rng = np.random.default_rng(idx)
        cand = np.argwhere(clear)
        probe_cells = cand[rng.choice(len(cand), size=min(args.probes, len(cand)), replace=False)]
        probes = []
        for gy, gx in probe_cells:
            x, yy = env.grid_to_world(int(gx), int(gy))
            x += float(rng.uniform(-0.04, 0.04)); yy += float(rng.uniform(-0.04, 0.04))
            probes.append((x, yy, float(rng.uniform(-math.pi, math.pi))))

        sem_sum = torch.zeros((16, hgt, wid))
        geo_top = torch.zeros((hgt, wid)); geo_drop = torch.zeros((hgt, wid)); geo_low = torch.zeros((hgt, wid))
        floor_running = [0.0]; floor_offsets = []
        pix_count = torch.zeros((hgt, wid))
        t_render = t_seg = t_proj = 0.0
        probe_stats = {"cells": 0, "agree_all": 0, "hz_tp": 0, "hz_fp": 0, "hz_fn": 0, "hz_tn": 0}
        probe_maps = []

        def run(batch_poses, accumulate):
            nonlocal t_render, t_seg, t_proj
            ta = time.time()
            rgbs, depths = [], []
            for pose in batch_poses:
                env._sync_agent_pose(0, pose)
                obs = _extract_agent_sensor_observation(env._render_all([{"pose": pose}]), 0, "robot_1")
                rgbs.append(np.asarray(obs["rgb"])[..., :3]); depths.append(np.asarray(obs["depth"], np.float32))
            tb = time.time(); t_render += tb - ta
            prob = segment(np.stack(rgbs))
            tc = time.time(); t_seg += tc - tb
            for b, pose in enumerate(batch_poses):
                cal = _visual_calibration_from_pose(pose, width=320, height=240)
                gx, gy, zh, pix = _project_depth(torch.as_tensor(depths[b]), torch.as_tensor(cal["intrinsics"]),
                                                torch.as_tensor(cal["camera_to_world"]), origin_xy=origin,
                                                resolution_m=res, map_shape=(hgt, wid))
                # Floor offset: the rendered floor sits ~0.1-0.15 m below the map
                # ground_y used by the calibration, so heights are re-referenced
                # to the floor seen in this frame (median height of points that
                # project onto navigable cells below 0.3 m).
                navflat = torch.as_tensor(nav.reshape(-1) == 0)
                fl = navflat[gy * wid + gx] & (zh < 0.3) & (zh > -0.6)
                floor0 = float(zh[fl].median()) if int(fl.sum()) >= 200 else floor_running[0]
                floor_running[0] = 0.9 * floor_running[0] + 0.1 * floor0 if int(fl.sum()) >= 200 else floor_running[0]
                floor_offsets.append(floor0)
                zh = zh - floor0
                if accumulate:
                    # Depth-geometry hazard channel (no semantics): upward-facing
                    # surfaces 0.40-1.10 m high (table / counter tops) and points
                    # seen below the floor plane (descending steps).
                    dz = torch.as_tensor(depths[b], dtype=torch.float32)
                    K = torch.as_tensor(cal["intrinsics"]); c2w = torch.as_tensor(cal["camera_to_world"])
                    vv, uu = torch.meshgrid(torch.arange(dz.shape[0], dtype=torch.float32), torch.arange(dz.shape[1], dtype=torch.float32), indexing="ij")
                    P = torch.stack(((uu - K[0, 2]) * dz / K[0, 0], (vv - K[1, 2]) * dz / K[1, 1], dz), 0)
                    W = (c2w[:3, :3] @ P.reshape(3, -1)).reshape(3, *dz.shape)
                    du = W[:, 1:-1, 2:] - W[:, 1:-1, :-2]; dv = W[:, 2:, 1:-1] - W[:, :-2, 1:-1]
                    nrm = torch.cross(du, dv, dim=0); nrm = nrm / nrm.norm(dim=0, keepdim=True).clamp_min(1e-6)
                    up = torch.zeros(dz.shape, dtype=torch.bool)
                    up[1:-1, 1:-1] = (nrm[2].abs() > 0.9) & torch.isfinite(nrm[2])
                    upf = up.reshape(-1)[pix]
                    top = upf & (zh > 0.40) & (zh < 1.10)
                    drp = zh < -0.15
                    # v12d low mechanism: non-floor surface just above the floor, below the scan plane
                    lowp = (zh > 0.05) & (zh < 0.22)
                    ff = gy * wid + gx
                    geo_top.view(-1).scatter_add_(0, ff[top], torch.ones(int(top.sum())))
                    geo_drop.view(-1).scatter_add_(0, ff[drp], torch.ones(int(drp.sum())))
                    geo_low.view(-1).scatter_add_(0, ff[lowp], torch.ones(int(lowp.sum())))
                # Height band: drop floor (|z| < floor_eps) and ceiling (z > band_hi)
                # points so a 2-D cell carries the label of what stands on it or
                # of a descending step below it, not of the floor/ceiling above.
                keep = ((zh > args.floor_eps) & (zh < args.band_hi)) | ((zh < -args.floor_eps) & (zh > -3.0))
                gx, gy, pix = gx[keep], gy[keep], pix[keep]
                if gx.numel() == 0:
                    continue
                flat = gy * wid + gx
                pp = prob[b].reshape(16, -1)[:, pix]
                if accumulate:
                    sem_sum.view(16, -1).scatter_add_(1, flat.unsqueeze(0).expand(16, -1), pp)
                    pix_count.view(-1).scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
                else:
                    s = torch.zeros((16, hgt * wid)); c = torch.zeros(hgt * wid)
                    s.scatter_add_(1, flat.unsqueeze(0).expand(16, -1), pp)
                    c.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
                    probe_maps.append((s.view(16, hgt, wid), c.view(hgt, wid)))
            t_proj += time.time() - tc

        for i in range(0, len(poses), args.batch):
            run(poses[i:i + args.batch], True)
        for i in range(0, len(probes), args.batch):
            run(probes[i:i + args.batch], False)
        env.close()

        mean_p = sem_sum / pix_count.clamp_min(1.0).unsqueeze(0)
        cache_arg = mean_p.argmax(0).numpy()
        cache_conf = mean_p.max(0).values.numpy()
        seen = pix_count.numpy() >= args.min_pixels

        def hazard_of(arg):
            out = np.zeros(arg.shape, np.uint8)
            for oid, hid in hz_ids.items():
                out[arg == oid] = hid
            return out

        cache_hz = hazard_of(cache_arg)
        for s, c in probe_maps:
            m = (c.numpy() >= args.min_pixels) & seen
            if not m.any():
                continue
            parg = (s / c.clamp_min(1.0).unsqueeze(0)).argmax(0).numpy()
            phz = hazard_of(parg) > 0
            chz = cache_hz > 0
            probe_stats["cells"] += int(m.sum())
            probe_stats["agree_all"] += int((parg == cache_arg)[m].sum())
            probe_stats["hz_tp"] += int((phz & chz)[m].sum()); probe_stats["hz_fp"] += int((~phz & chz)[m].sum())
            probe_stats["hz_fn"] += int((phz & ~chz)[m].sum()); probe_stats["hz_tn"] += int((~phz & ~chz)[m].sum())
        # cache vs HM3DSem footprint labels on seen cells
        fp = np.load(Path(args.footprints) / f"{name}.npz")
        gt_hz = np.zeros((hgt, wid), np.uint8)
        gt_hz[fp["overhang_full"].astype(bool)] = 3
        gt_hz[fp["glass"].astype(bool)] = 1
        gt_hz[fp["drop"].astype(bool)] = 2
        fp_stats = {}
        for hname, hid in HAZARD.items():
            c = (cache_hz == hid) & seen
            g = (gt_hz == hid) & seen
            fp_stats[hname] = {"cache_cells": int(c.sum()), "footprint_cells": int(g.sum()),
                               "precision": round(float((c & g).sum() / max(c.sum(), 1)), 3),
                               "recall": round(float((c & g).sum() / max(g.sum(), 1)), 3)}
        anyc = (cache_hz > 0) & seen
        fp_stats["any_hazard_on_nav_free_cells"] = int((anyc & (nav == 0)).sum())
        np.savez_compressed(
            out, mean_prob=mean_p.numpy().astype(np.float16), pixel_count=pix_count.numpy().astype(np.float32),
            geo_top_count=geo_top.numpy().astype(np.float32), geo_drop_count=geo_drop.numpy().astype(np.float32),
            geo_low_count=geo_low.numpy().astype(np.float32),
            checkpoint=str(args.checkpoint or "frozen_ade20k_b0"),
            ontology_names=json.dumps(names),
            meta=json.dumps({"spacing_m": args.spacing_m, "headings": args.headings, "width": 320, "height": 240,
                             "hfov_deg": 90.0, "camera_height_m": 1.25, "max_depth_m": args.max_depth_m,
                             "floor_eps_m": args.floor_eps, "band_hi_m": args.band_hi,
                             "frames": len(poses)}),
        )
        ps = probe_stats
        rec = {
            "scene": name, "panel_index": idx, "frames": len(poses), "probe_frames": len(probes),
            "seconds_total": round(time.time() - t0, 1), "seconds_render": round(t_render, 1),
            "seconds_segformer": round(t_seg, 1), "seconds_project": round(t_proj, 1),
            "seen_cells": int(seen.sum()),
            "floor_offset_m_median": round(float(np.median(floor_offsets)), 3) if floor_offsets else None,
            "probe_cell_argmax_agreement": round(ps["agree_all"] / max(ps["cells"], 1), 3),
            "cache_hazard_recall_vs_live": round(ps["hz_tp"] / max(ps["hz_tp"] + ps["hz_fn"], 1), 3),
            "cache_hazard_precision_vs_live": round(ps["hz_tp"] / max(ps["hz_tp"] + ps["hz_fp"], 1), 3),
            "probe_hazard_cell_agreement": round((ps["hz_tp"] + ps["hz_tn"]) / max(ps["cells"], 1), 3),
            "probe_cells": ps["cells"], "cache_vs_footprints": fp_stats,
        }
        print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
