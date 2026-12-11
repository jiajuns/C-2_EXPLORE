"""Per-scene SegFormer caches (fine-tuned ALL-45 + frozen b0) for the external test sets.

Generalisation of ~/sjj_ws/asym/build_segformer_cache.py (dev builder) with IDENTICAL
camera, viewpoint lattice, segmentation, projection, floor re-referencing, height band,
depth-geometry channel and output format.  Differences, none of which changes a cache:
  * the scene asset is taken from the map's habitat_alignment.yaml (scene_glb), and an
    optional --scene-dataset-config (HSSD scene_instance.json needs one);
  * both checkpoints segment the SAME rendered frames in one pass (render + projection
    shared); each model's accumulators / output file are separate;
  * probe frames (held-out random poses, statistics only) are scored right after the
    lattice pass instead of being stored first (same numbers, bounded memory);
  * footprint comparison reads the test-set footprints (protocol keys).
Camera convention = the verified dev fix (code_asym lite_visual_env:
camera_to_world column 0 = (sin yaw, -cos yaw); agent at the mirrored map y).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

H = Path.home() / "sjj_ws"
HAZARD = {"window_glass_mirror": 1, "stairs_railing": 2, "table_counter": 3}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--indices", required=True, help="comma list of panel indices")
    ap.add_argument("--footprints", required=True)
    ap.add_argument("--out-ft", required=True)
    ap.add_argument("--out-b0", required=True)
    ap.add_argument("--checkpoint-ft", required=True)
    ap.add_argument("--scene-dataset-config", default=None)
    ap.add_argument("--glb-root", default=None, help="fallback (dev layout <root>/*-<sid>/<sid>.basis.glb) if scene_glb is missing")
    ap.add_argument("--spacing-m", type=float, default=0.75)
    ap.add_argument("--headings", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--probes", type=int, default=64)
    ap.add_argument("--min-pixels", type=int, default=5)
    ap.add_argument("--max-depth-m", type=float, default=5.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--floor-eps", type=float, default=0.08)
    ap.add_argument("--band-hi", type=float, default=1.3)
    ap.add_argument("--geo-low-only", action="store_true",
                    help="re-render the same lattice and ADD geo_low_count (v12d) to existing ft/b0 caches")
    args = ap.parse_args()

    from simulation_habitat.lite_visual_env import (
        MultiLiteVisualEnv,
        _extract_agent_sensor_observation,
        _visual_calibration_from_pose,
    )
    from graph_scorer.runtime_visual_belief import load_runtime_segformer_encoder
    from graph_scorer.visual_world_belief import _project_depth

    A = H / "e9_verify/frozen_artifacts"
    b0_path = A / "segformer-b0-finetuned-ade-512-512/489d5cd81a0b59fab9b7ea758d3548ebe99677da"
    onto = A / "visual_ontology/icfm_indoor16_exact_label_v1.json"
    models = {}
    for tag, ck, outd in (("ft", Path(args.checkpoint_ft), args.out_ft), ("b0", b0_path, args.out_b0)):
        enc = load_runtime_segformer_encoder(ck, onto, device=args.device)
        names = list(enc.ontology_names)
        models[tag] = {
            "enc": enc,
            "model": enc.model.half() if args.device.startswith("cuda") else enc.model,
            "remap": enc.ontology_remap.to(args.device),
            "mean": torch.tensor(enc.processor.image_mean, device=args.device).view(1, 3, 1, 1),
            "std": torch.tensor(enc.processor.image_std, device=args.device).view(1, 3, 1, 1),
            "names": names,
            "ckpt_str": str(ck) if tag == "ft" else "frozen_ade20k_b0",
            "sha": getattr(enc, "checkpoint_sha256", None),
            "out": Path(outd),
        }
        Path(outd).mkdir(parents=True, exist_ok=True)
    names = models["ft"]["names"]
    assert models["b0"]["names"] == names
    hz_ids = {names.index(k): v for k, v in HAZARD.items()}
    print(json.dumps({"checkpoint_sha256": {k: m["sha"] for k, m in models.items()}}), flush=True)

    @torch.no_grad()
    def segment(rgbs: np.ndarray, m) -> torch.Tensor:
        """[B,H,W,3] uint8 -> [B,16,H,W] ontology probabilities (float32, cpu)."""
        x = torch.as_tensor(rgbs, device=args.device).permute(0, 3, 1, 2).float() / 255.0
        hh, ww = x.shape[-2:]
        x = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
        x = (x - m["mean"]) / m["std"]
        if args.device.startswith("cuda"):
            x = x.half()
        logits = m["model"](pixel_values=x).logits.float()
        logits = F.interpolate(logits, size=(hh, ww), mode="bilinear", align_corners=False)
        p = torch.softmax(logits, dim=1)
        q = torch.einsum("os,bshw->bohw", m["remap"].float(), p)
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return q.cpu()

    def hazard_of(arg):
        out = np.zeros(arg.shape, np.uint8)
        for oid, hid in hz_ids.items():
            out[arg == oid] = hid
        return out

    panel = [l.strip() for l in Path(args.panel).read_text().splitlines() if l.strip()]
    for idx in [int(v) for v in args.indices.split(",") if v.strip()]:
        y = panel[idx]
        name = Path(y).parent.name
        if args.geo_low_only:
            if not all((m["out"] / f"{name}.npz").exists() for m in models.values()):
                print(json.dumps({"scene": name, "error": "geo-low-only needs existing caches"}), flush=True)
                continue
            if all("geo_low_count" in np.load(m["out"] / f"{name}.npz").files for m in models.values()):
                print(json.dumps({"scene": name, "skip": "geo_low exists"}), flush=True)
                continue
        elif all((m["out"] / f"{name}.npz").exists() for m in models.values()):
            print(json.dumps({"scene": name, "skip": "exists"}), flush=True)
            continue
        align = yaml.safe_load((Path(y).parent / "habitat_alignment.yaml").read_text())
        scene_asset = str(align["scene_glb"])
        if not Path(scene_asset).exists() and args.glb_root:
            sid = name.split("_")[2]
            scene_asset = str(sorted(Path(args.glb_root).glob(f"*-{sid}/{sid}.basis.glb"))[0])
        t0 = time.time()
        kw = {}
        if args.scene_dataset_config:
            kw["scene_dataset_config_file"] = args.scene_dataset_config
        env = MultiLiteVisualEnv(
            num_agents=1, map_yaml=y, scene_glb=scene_asset, render_mode="embedded",
            width=320, height=240, seed=0, camera_depth_max_range_m=args.max_depth_m, **kw,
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

        acc = {t: {"sem": torch.zeros((16, hgt, wid))} for t in models}
        geo_top = torch.zeros((hgt, wid)); geo_drop = torch.zeros((hgt, wid)); geo_low = torch.zeros((hgt, wid))
        floor_running = [0.0]; floor_offsets = []
        pix_count = torch.zeros((hgt, wid))
        tim = {"render": 0.0, "seg": 0.0, "proj": 0.0}
        pstats = {t: {"cells": 0, "agree_all": 0, "hz_tp": 0, "hz_fp": 0, "hz_fn": 0, "hz_tn": 0} for t in models}
        cache_final = {}
        navflat = torch.as_tensor(nav.reshape(-1) == 0)

        def run(batch_poses, accumulate):
            ta = time.time()
            rgbs, depths = [], []
            for pose in batch_poses:
                env._sync_agent_pose(0, pose)
                obs = _extract_agent_sensor_observation(env._render_all([{"pose": pose}]), 0, "robot_1")
                rgbs.append(np.asarray(obs["rgb"])[..., :3]); depths.append(np.asarray(obs["depth"], np.float32))
            tb = time.time(); tim["render"] += tb - ta
            rgbs = np.stack(rgbs)
            probs = {} if args.geo_low_only else {t: segment(rgbs, m) for t, m in models.items()}
            tc = time.time(); tim["seg"] += tc - tb
            for b, pose in enumerate(batch_poses):
                cal = _visual_calibration_from_pose(pose, width=320, height=240)
                gx, gy, zh, pix = _project_depth(torch.as_tensor(depths[b]), torch.as_tensor(cal["intrinsics"]),
                                                torch.as_tensor(cal["camera_to_world"]), origin_xy=origin,
                                                resolution_m=res, map_shape=(hgt, wid))
                # per-frame floor (dev fix): median height of points on navigable cells below 0.3 m
                fl = navflat[gy * wid + gx] & (zh < 0.3) & (zh > -0.6)
                floor0 = float(zh[fl].median()) if int(fl.sum()) >= 200 else floor_running[0]
                floor_running[0] = 0.9 * floor_running[0] + 0.1 * floor0 if int(fl.sum()) >= 200 else floor_running[0]
                floor_offsets.append(floor0)
                zh = zh - floor0
                if accumulate:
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
                    ff = gy * wid + gx
                    geo_top.view(-1).scatter_add_(0, ff[top], torch.ones(int(top.sum())))
                    geo_drop.view(-1).scatter_add_(0, ff[drp], torch.ones(int(drp.sum())))
                    # v12d low mechanism (build_segformer_cache_v12d.py): surface just above the floor, below the scan plane
                    lowp = (zh > 0.05) & (zh < 0.22)
                    geo_low.view(-1).scatter_add_(0, ff[lowp], torch.ones(int(lowp.sum())))
                keep = ((zh > args.floor_eps) & (zh < args.band_hi)) | ((zh < -args.floor_eps) & (zh > -3.0))
                gx, gy, pix = gx[keep], gy[keep], pix[keep]
                if gx.numel() == 0:
                    continue
                flat = gy * wid + gx
                if accumulate:
                    pix_count.view(-1).scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
                    for t in (models if probs else []):
                        pp = probs[t][b].reshape(16, -1)[:, pix]
                        acc[t]["sem"].view(16, -1).scatter_add_(1, flat.unsqueeze(0).expand(16, -1), pp)
                else:
                    c = torch.zeros(hgt * wid)
                    c.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
                    c = c.view(hgt, wid)
                    for t in models:
                        pp = probs[t][b].reshape(16, -1)[:, pix]
                        s = torch.zeros((16, hgt * wid))
                        s.scatter_add_(1, flat.unsqueeze(0).expand(16, -1), pp)
                        s = s.view(16, hgt, wid)
                        cache_arg, cache_hz, seen = cache_final[t]
                        m = (c.numpy() >= args.min_pixels) & seen
                        if not m.any():
                            continue
                        parg = (s / c.clamp_min(1.0).unsqueeze(0)).argmax(0).numpy()
                        phz = hazard_of(parg) > 0
                        chz = cache_hz > 0
                        ps = pstats[t]
                        ps["cells"] += int(m.sum())
                        ps["agree_all"] += int((parg == cache_arg)[m].sum())
                        ps["hz_tp"] += int((phz & chz)[m].sum()); ps["hz_fp"] += int((~phz & chz)[m].sum())
                        ps["hz_fn"] += int((phz & ~chz)[m].sum()); ps["hz_tn"] += int((~phz & ~chz)[m].sum())
            tim["proj"] += time.time() - tc

        for i in range(0, len(poses), args.batch):
            run(poses[i:i + args.batch], True)
        if args.geo_low_only:
            env.close()
            for t, m in models.items():
                f = m["out"] / f"{name}.npz"
                d = dict(np.load(f))
                cnt_ok = bool(np.array_equal(d["pixel_count"], pix_count.numpy().astype(np.float32)))
                d["geo_low_count"] = geo_low.numpy().astype(np.float32)
                tmp = f.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **d)
                tmp.replace(f)
                print(json.dumps({"scene": name, "panel_index": idx, "model": t, "geo_low_added": True,
                                  "pixel_count_reproduced": cnt_ok, "geo_low_cells": int((geo_low.numpy() > 0).sum()),
                                  "seconds_total": round(time.time() - t0, 1)}), flush=True)
            continue
        seen = pix_count.numpy() >= args.min_pixels
        mean_p = {}
        for t in models:
            mean_p[t] = acc[t]["sem"] / pix_count.clamp_min(1.0).unsqueeze(0)
            arg = mean_p[t].argmax(0).numpy()
            cache_final[t] = (arg, hazard_of(arg), seen)
        for i in range(0, len(probes), args.batch):
            run(probes[i:i + args.batch], False)
        env.close()

        fp = np.load(Path(args.footprints) / f"{name}.npz")
        gt_hz = np.zeros((hgt, wid), np.uint8)
        gt_hz[fp["overhang_full"].astype(bool)] = 3
        gt_hz[fp["glass"].astype(bool)] = 1
        gt_hz[fp["drop"].astype(bool)] = 2
        base = {
            "scene": name, "panel_index": idx, "frames": len(poses), "probe_frames": len(probes),
            "seconds_total": round(time.time() - t0, 1), "seconds_render": round(tim["render"], 1),
            "seconds_segformer_both": round(tim["seg"], 1), "seconds_project": round(tim["proj"], 1),
            "seen_cells": int(seen.sum()),
            "floor_offset_m_median": round(float(np.median(floor_offsets)), 3) if floor_offsets else None,
        }
        for t, m in models.items():
            cache_arg, cache_hz, _ = cache_final[t]
            fp_stats = {}
            for hname, hid in HAZARD.items():
                c = (cache_hz == hid) & seen
                g = (gt_hz == hid) & seen
                fp_stats[hname] = {"cache_cells": int(c.sum()), "footprint_cells": int(g.sum()),
                                   "precision": round(float((c & g).sum() / max(c.sum(), 1)), 3),
                                   "recall": round(float((c & g).sum() / max(g.sum(), 1)), 3)}
            fp_stats["any_hazard_on_nav_free_cells"] = int(((cache_hz > 0) & seen & (nav == 0)).sum())
            np.savez_compressed(
                m["out"] / f"{name}.npz", mean_prob=mean_p[t].numpy().astype(np.float16),
                pixel_count=pix_count.numpy().astype(np.float32),
                geo_top_count=geo_top.numpy().astype(np.float32), geo_drop_count=geo_drop.numpy().astype(np.float32),
                geo_low_count=geo_low.numpy().astype(np.float32),
                checkpoint=m["ckpt_str"],
                ontology_names=json.dumps(names),
                meta=json.dumps({"spacing_m": args.spacing_m, "headings": args.headings, "width": 320, "height": 240,
                                 "hfov_deg": 90.0, "camera_height_m": 1.25, "max_depth_m": args.max_depth_m,
                                 "floor_eps_m": args.floor_eps, "band_hi_m": args.band_hi,
                                 "frames": len(poses)}),
            )
            ps = pstats[t]
            rec = dict(base, model=t, checkpoint_sha256=m["sha"],
                       probe_cell_argmax_agreement=round(ps["agree_all"] / max(ps["cells"], 1), 3),
                       cache_hazard_recall_vs_live=round(ps["hz_tp"] / max(ps["hz_tp"] + ps["hz_fn"], 1), 3),
                       cache_hazard_precision_vs_live=round(ps["hz_tp"] / max(ps["hz_tp"] + ps["hz_fp"], 1), 3),
                       probe_hazard_cell_agreement=round((ps["hz_tp"] + ps["hz_tn"]) / max(ps["cells"], 1), 3),
                       probe_cells=ps["cells"], cache_vs_footprints=fp_stats)
            print(json.dumps(rec), flush=True)
        del acc, mean_p, cache_final
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
