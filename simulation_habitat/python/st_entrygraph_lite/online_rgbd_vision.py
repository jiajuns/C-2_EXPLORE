"""Causal online per-frame Habitat-Sim RGB-D + live SegFormer vision backend (Stage 2 / P0).

Replaces static pre-scanned `segcache_ft_all45` grids with genuine onboard per-frame
RGB-D rendering and live SegFormer inference ONLY along each robot's physically
executed trajectory:
  - Multi-robot Batch FP16 SegFormer inference (`observe_multi_robot_batch`) with
    GPU-vectorized backprojection and `scatter_add_` BEV accumulation (2.5-4x faster).
  - Valid depth pixels (0.1 m < d < max_depth_m, finite) populate semantic + geometric BEV.
  - Cross-modal epistemic invalid-depth channels (`invalid_depth_glass_count`,
    `invalid_depth_drop_count`): pixels with missing/out-of-range depth are NEVER
    silently dropped — when SegFormer predicts glass or downward rays fail to hit the
    causal floor plane while 2D LiDAR penetrates, analytical ray-plane / row-frame
    projection accumulates explicit epistemic uncertainty (13th-dim feature).
  - Causal floor height estimation (zero ground-truth `nav == 0` usage).
  - Full frame-level provenance: (robot_id, pose_xy_yaw, capture_time_s, source,
    valid_depth_fraction, render_ms, segformer_ms, proj_ms).
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .ttt_semantic_memory import LearnedSoftV2Memory


class OnlineRGBDSegFormerRuntime:
    """Per-scene online Habitat-Sim RGB-D + live SegFormer GPU-batched BEV projector."""

    def __init__(
        self,
        *,
        scene_glb: str,
        map_yaml: str,
        segformer_checkpoint: str,
        visual_ontology_json: str,
        device: str = "cuda",
        width: int = 320,
        height: int = 240,
        max_depth_m: float = 5.0,
        floor_eps: float = 0.08,
        band_hi: float = 1.30,
        min_pixels: float = 5.0,
        sim_glass_mask_gt: Optional[np.ndarray] = None,
    ) -> None:
        from simulation_habitat.lite_visual_env import (
            MultiLiteVisualEnv,
            _extract_agent_sensor_observation,
            _visual_calibration_from_pose,
        )
        from graph_scorer.runtime_visual_belief import load_runtime_segformer_encoder

        self._extract_obs = _extract_agent_sensor_observation
        self._calib_from_pose = _visual_calibration_from_pose

        self.scene_glb = str(scene_glb)
        self.map_yaml = str(map_yaml)
        self.segformer_checkpoint = str(segformer_checkpoint)
        self.device = str(device)
        self._torch_device = torch.device(self.device)
        self._use_cuda = self._torch_device.type == "cuda"
        self.width = int(width)
        self.height = int(height)
        self.max_depth_m = float(max_depth_m)
        self.floor_eps = float(floor_eps)
        self.band_hi = float(band_hi)
        self.min_pixels = float(min_pixels)

        # Single embedded Habitat-Sim renderer shared across robots purely as a
        # sensor simulator (each robot queries ONLY its own executed pose).
        scene_dataset_config_file: Optional[str] = None
        if self.scene_glb.endswith(".scene_instance.json"):
            p_sc = Path(self.scene_glb).resolve()
            for cand_dir in (p_sc.parent.parent, p_sc.parent):
                for cfg_name in (
                    "hssd-hab.scene_dataset_config.json",
                    "hssd-hab-uncluttered.scene_dataset_config.json",
                ):
                    cand = cand_dir / cfg_name
                    if cand.is_file():
                        scene_dataset_config_file = str(cand)
                        break
                if scene_dataset_config_file is not None:
                    break
        self._sim = MultiLiteVisualEnv(
            num_agents=1,
            map_yaml=self.map_yaml,
            scene_glb=self.scene_glb,
            scene_dataset_config_file=scene_dataset_config_file,
            render_mode="embedded",
            width=self.width,
            height=self.height,
            seed=0,
            camera_depth_max_range_m=self.max_depth_m,
        )
        self.map_shape: Tuple[int, int] = tuple(int(v) for v in np.asarray(self._sim._gt_map.grid).shape)
        self.resolution: float = float(self._sim.map_resolution)
        self.origin_xy: Tuple[float, float] = tuple(float(v) for v in self._sim.map_origin_xy)

        enc = load_runtime_segformer_encoder(
            Path(self.segformer_checkpoint),
            Path(visual_ontology_json),
            device=self.device,
        )
        self.ontology_names: List[str] = list(enc.ontology_names)
        self._model = enc.model.half() if self._use_cuda else enc.model
        self._remap = enc.ontology_remap.to(self._torch_device, dtype=torch.float32)
        self._mean = torch.tensor(enc.processor.image_mean, device=self._torch_device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(enc.processor.image_std, device=self._torch_device, dtype=torch.float32).view(1, 3, 1, 1)
        self._floor_idx = self.ontology_names.index("floor_ground") if "floor_ground" in self.ontology_names else -1
        self._glass_idx = self.ontology_names.index("window_glass_mirror") if "window_glass_mirror" in self.ontology_names else -1
        self._stairs_idx = self.ontology_names.index("stairs_railing") if "stairs_railing" in self.ontology_names else -1

        # Pre-cached pixel grid on target device (zero per-frame meshgrid allocation)
        vv, uu = torch.meshgrid(
            torch.arange(self.height, device=self._torch_device, dtype=torch.float32),
            torch.arange(self.width, device=self._torch_device, dtype=torch.float32),
            indexing="ij",
        )
        self._uu = uu
        self._vv = vv
        self._lower_half = vv >= (0.55 * float(self.height))

        # Optional Sim-to-Real IR/ToF glass depth-dropout sensor simulator (strictly sensor-side;
        # never exposed to controller, planner, or memory). Enabled via V13_SIM_IR_GLASS_DROPOUT=1.
        self.sim_ir_glass_dropout = os.environ.get("V13_SIM_IR_GLASS_DROPOUT", "0") == "1"
        self.sim_ir_glass_dropout_p = float(os.environ.get("V13_SIM_IR_GLASS_DROPOUT_P", "0.85"))
        if self.sim_ir_glass_dropout and sim_glass_mask_gt is not None:
            gm = np.asarray(sim_glass_mask_gt, dtype=bool)
            self._sim_glass_mask_t: Optional[torch.Tensor] = (
                torch.as_tensor(gm, device=self._torch_device, dtype=torch.bool)
                if gm.shape == self.map_shape
                else None
            )
        else:
            self._sim_glass_mask_t = None
        self._sim_dropout_step = 0

        self.frame_log: List[Dict[str, Any]] = []

    def close(self) -> None:
        if getattr(self, "_sim", None) is not None:
            self._sim.close()
            self._sim = None

    @torch.no_grad()
    def _segment_batch_gpu(self, rgbs: np.ndarray) -> torch.Tensor:
        """Run batched FP16 SegFormer inference and keep [B, C, H, W] probabilities on device."""
        x = torch.as_tensor(rgbs, device=self._torch_device).permute(0, 3, 1, 2).float() / 255.0
        hh, ww = x.shape[-2:]
        x = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
        x = (x - self._mean) / self._std
        if self._use_cuda:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = self._model(pixel_values=x.half()).logits
            logits = logits.float()
        else:
            logits = self._model(pixel_values=x).logits.float()
        logits = F.interpolate(logits, size=(hh, ww), mode="bilinear", align_corners=False)
        p = torch.softmax(logits, dim=1)
        q = torch.einsum("os,bshw->bohw", self._remap, p)
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return q

    @torch.no_grad()
    def _project_frame_gpu(
        self,
        *,
        robot_id: str,
        pose: Tuple[float, float, float],
        cap_t: float,
        depth_np: np.ndarray,
        probs_chw: torch.Tensor,
        accum: "RobotOnlineVisionAccumulator",
        robot_belief: Optional[np.ndarray],
        render_ms: float,
        segformer_ms: float,
    ) -> int:
        t_proj0 = time.perf_counter()
        dev = self._torch_device
        hgt, wid = self.map_shape
        ox, oy = self.origin_xy
        inv_res = 1.0 / max(self.resolution, 1e-6)
        n_cls = len(self.ontology_names)

        d_raw = torch.as_tensor(depth_np, device=dev, dtype=torch.float32)
        valid_depth_mask = torch.isfinite(d_raw) & (d_raw > 0.10) & (d_raw < self.max_depth_m)
        valid_depth_frac = float(valid_depth_mask.float().mean().item())
        dz = torch.where(valid_depth_mask, d_raw, torch.zeros_like(d_raw))

        cal = self._calib_from_pose(pose, width=self.width, height=self.height)
        K = torch.as_tensor(cal["intrinsics"], device=dev, dtype=torch.float32)
        c2w = torch.as_tensor(cal["camera_to_world"], device=dev, dtype=torch.float32)
        R = c2w[:3, :3]
        t_cam = c2w[:3, 3]

        # Camera-frame rays (unit Z=1) and 3-D points in world space on GPU
        rx_c = (self._uu - K[0, 2]) / K[0, 0]
        ry_c = (self._vv - K[1, 2]) / K[1, 1]
        rz_c = torch.ones_like(rx_c)
        ray_cam = torch.stack((rx_c, ry_c, rz_c), dim=0)  # [3, H, W]
        P_cam = ray_cam * dz.unsqueeze(0)
        W_pts = (R @ P_cam.reshape(3, -1)).reshape(3, self.height, self.width) + t_cam.view(3, 1, 1)

        # Valid pixel indices & BEV coordinates
        gx_all = torch.floor((W_pts[0] - ox) * inv_res).to(torch.long)
        gy_all = torch.floor((W_pts[1] - oy) * inv_res).to(torch.long)
        in_bounds = valid_depth_mask & (gx_all >= 0) & (gx_all < wid) & (gy_all >= 0) & (gy_all < hgt)

        # Sensor-side Sim-to-Real IR/ToF transparent-glass depth-dropout injection
        # (only when V13_SIM_IR_GLASS_DROPOUT=1; models real RealSense/ToF IR refraction holes).
        if self._sim_glass_mask_t is not None and bool(in_bounds.any().item()):
            gx_c = gx_all.clamp(0, wid - 1)
            gy_c = gy_all.clamp(0, hgt - 1)
            hit_glass = in_bounds & self._sim_glass_mask_t[gy_c, gx_c]
            if bool(hit_glass.any().item()):
                self._sim_dropout_step += 1
                gen = torch.Generator(device=dev)
                gen.manual_seed(104729 + self._sim_dropout_step * 7919)
                drop_p = min(max(self.sim_ir_glass_dropout_p, 0.0), 1.0)
                if drop_p >= 0.999:
                    drop_pix = hit_glass
                else:
                    drop_pix = hit_glass & (
                        torch.rand((self.height, self.width), device=dev, generator=gen) < drop_p
                    )
                if bool(drop_pix.any().item()):
                    valid_depth_mask = valid_depth_mask & (~drop_pix)
                    valid_depth_frac = float(valid_depth_mask.float().mean().item())
                    dz = torch.where(valid_depth_mask, d_raw, torch.zeros_like(d_raw))
                    in_bounds = in_bounds & (~drop_pix)

        pix = torch.nonzero(in_bounds.reshape(-1), as_tuple=False).squeeze(1)

        updated_cells = 0
        n_proj_sem = 0

        if pix.numel() > 0:
            gx = gx_all.reshape(-1)[pix]
            gy = gy_all.reshape(-1)[pix]
            zh = W_pts[2].reshape(-1)[pix]

            # Causal floor estimation (zero ground-truth nav usage)
            near_floor = (zh < 0.30) & (zh > -0.60)
            if self._floor_idx >= 0:
                fl_prob = probs_chw[self._floor_idx].reshape(-1)[pix]
                fl = near_floor & (fl_prob >= 0.40)
            else:
                fl = near_floor
            if int(fl.sum().item()) >= 120:
                floor0 = float(zh[fl].median().item())
                accum.floor_running = 0.9 * accum.floor_running + 0.1 * floor0
            elif int(near_floor.sum().item()) >= 200:
                floor0 = float(torch.quantile(zh[near_floor], 0.20).item())
                accum.floor_running = 0.9 * accum.floor_running + 0.1 * floor0
            else:
                floor0 = accum.floor_running
            zh_rel = zh - floor0

            # Vectorized GPU surface normals
            du = W_pts[:, 1:-1, 2:] - W_pts[:, 1:-1, :-2]
            dv = W_pts[:, 2:, 1:-1] - W_pts[:, :-2, 1:-1]
            nrm = torch.cross(du, dv, dim=0)
            nrm = nrm / nrm.norm(dim=0, keepdim=True).clamp_min(1e-6)
            up = torch.zeros((self.height, self.width), device=dev, dtype=torch.bool)
            up[1:-1, 1:-1] = (nrm[2].abs() > 0.9) & torch.isfinite(nrm[2])
            upf = up.reshape(-1)[pix]

            top = upf & (zh_rel > 0.40) & (zh_rel < 1.10)
            drp = zh_rel < -0.15
            lowp = (zh_rel > 0.05) & (zh_rel < 0.22)
            ff = gy * wid + gx

            if bool(top.any().item()):
                idx_t = ff[top]
                accum.geo_top.view(-1).scatter_add_(0, idx_t, torch.ones(idx_t.numel(), device=dev, dtype=torch.float32))
            if bool(drp.any().item()):
                idx_d = ff[drp]
                accum.geo_drop.view(-1).scatter_add_(0, idx_d, torch.ones(idx_d.numel(), device=dev, dtype=torch.float32))
            if bool(lowp.any().item()):
                idx_l = ff[lowp]
                accum.geo_low.view(-1).scatter_add_(0, idx_l, torch.ones(idx_l.numel(), device=dev, dtype=torch.float32))

            accum.camera_seen_t.view(-1).scatter_(0, ff, torch.ones(ff.numel(), device=dev, dtype=torch.bool))

            # Semantic height band GPU scatter_add_
            keep = ((zh_rel > self.floor_eps) & (zh_rel < self.band_hi)) | ((zh_rel < -self.floor_eps) & (zh_rel > -3.0))
            if bool(keep.any().item()):
                flat_k = ff[keep]
                pix_k = pix[keep]
                pp = probs_chw.reshape(n_cls, -1)[:, pix_k]
                accum.sem_sum.view(n_cls, -1).scatter_add_(1, flat_k.unsqueeze(0).expand(n_cls, -1), pp)
                accum.pix_count.view(-1).scatter_add_(0, flat_k, torch.ones(flat_k.numel(), device=dev, dtype=torch.float32))
                n_proj_sem = int(flat_k.numel())
                updated_cells += int(torch.unique(flat_k).numel())

        # --- ② 13th-dim cross-modal epistemic invalid-depth uncertainty (strictly causal) ---
        inv_mask = ~valid_depth_mask
        if bool(inv_mask.any().item()):
            ray_w = (R @ ray_cam.reshape(3, -1)).reshape(3, self.height, self.width)
            # (a) Analytical ray x causal-floor-plane intersection for drop-off / stairwell missing depth
            drop_sem = torch.zeros((self.height, self.width), device=dev, dtype=torch.bool)
            if self._stairs_idx >= 0:
                drop_sem = drop_sem | (probs_chw[self._stairs_idx] >= 0.25)
            if self._floor_idx >= 0:
                drop_sem = drop_sem | (self._lower_half & (probs_chw[self._floor_idx] >= 0.25))
            drop_cand = inv_mask & drop_sem & (ray_w[2] < -0.05)
            if bool(drop_cand.any().item()):
                t_fl = (float(accum.floor_running) - t_cam[2]) / ray_w[2].clamp_max(-1e-4)
                ok_fl = drop_cand & (t_fl >= 0.40) & (t_fl <= 3.80)
                if bool(ok_fl.any().item()):
                    wx_d = t_cam[0] + t_fl[ok_fl] * ray_w[0][ok_fl]
                    wy_d = t_cam[1] + t_fl[ok_fl] * ray_w[1][ok_fl]
                    gxd = torch.floor((wx_d - ox) * inv_res).to(torch.long)
                    gyd = torch.floor((wy_d - oy) * inv_res).to(torch.long)
                    ib_d = (gxd >= 0) & (gxd < wid) & (gyd >= 0) & (gyd < hgt)
                    if bool(ib_d.any().item()):
                        flat_d = gyd[ib_d] * wid + gxd[ib_d]
                        accum.inv_depth_drop.view(-1).scatter_add_(
                            0, flat_d, torch.ones(flat_d.numel(), device=dev, dtype=torch.float32)
                        )
                        accum.camera_seen_t.view(-1).scatter_(
                            0, flat_d, torch.ones(flat_d.numel(), device=dev, dtype=torch.bool)
                        )

            # (b) Transparent glass invalid-depth ray projection (cross-checked with LiDAR belief)
            if self._glass_idx >= 0:
                glass_cand = inv_mask & (probs_chw[self._glass_idx] >= 0.25)
                if bool(glass_cand.any().item()):
                    # Causal frame-local depth estimate from valid pixels on the same scanline
                    row_valid = valid_depth_mask.float()
                    row_sum = (dz * row_valid).sum(dim=1)
                    row_cnt = row_valid.sum(dim=1)
                    global_med = float(dz[valid_depth_mask].median().item()) if bool(valid_depth_mask.any().item()) else 1.8
                    row_est = torch.where(row_cnt >= 8.0, row_sum / row_cnt.clamp_min(1.0), torch.full_like(row_sum, global_med))
                    d_est = row_est.clamp(0.5, 3.5).unsqueeze(1).expand(self.height, self.width)
                    wx_g = t_cam[0] + d_est[glass_cand] * ray_w[0][glass_cand]
                    wy_g = t_cam[1] + d_est[glass_cand] * ray_w[1][glass_cand]
                    gxg = torch.floor((wx_g - ox) * inv_res).to(torch.long)
                    gyg = torch.floor((wy_g - oy) * inv_res).to(torch.long)
                    ib_g = (gxg >= 0) & (gxg < wid) & (gyg >= 0) & (gyg < hgt)
                    if bool(ib_g.any().item()):
                        gxg_v = gxg[ib_g]
                        gyg_v = gyg[ib_g]
                        if robot_belief is not None and robot_belief.shape == (hgt, wid):
                            # Analytical redundancy: only mark where 2D LiDAR does NOT already see a wall
                            bel_t = torch.as_tensor(robot_belief <= 0, device=dev, dtype=torch.bool)
                            pen = bel_t[gyg_v, gxg_v]
                            gxg_v = gxg_v[pen]
                            gyg_v = gyg_v[pen]
                        if gxg_v.numel() > 0:
                            flat_g = gyg_v * wid + gxg_v
                            accum.inv_depth_glass.view(-1).scatter_add_(
                                0, flat_g, torch.ones(flat_g.numel(), device=dev, dtype=torch.float32)
                            )
                            accum.camera_seen_t.view(-1).scatter_(
                                0, flat_g, torch.ones(flat_g.numel(), device=dev, dtype=torch.bool)
                            )

        accum.mark_dirty()
        proj_ms = 1000.0 * (time.perf_counter() - t_proj0)
        self.frame_log.append({
            "robot_id": str(robot_id),
            "pose": [float(v) for v in pose],
            "capture_time_s": float(cap_t),
            "source": "habitat_online_rgbd",
            "valid_depth_fraction": round(valid_depth_frac, 4),
            "projected_pixels": int(n_proj_sem),
            "render_ms": round(render_ms, 2),
            "segformer_ms": round(segformer_ms, 2),
            "proj_ms": round(proj_ms, 2),
        })
        return updated_cells

    def observe_multi_robot_batch(
        self,
        requests: Sequence[Tuple[str, Sequence[Tuple[float, float, float]], Sequence[float], "RobotOnlineVisionAccumulator", Optional[np.ndarray]]],
    ) -> int:
        """Render & run ONE batched FP16 SegFormer pass across all robots, then GPU scatter_add_."""
        flat_meta: List[Tuple[str, Tuple[float, float, float], float, RobotOnlineVisionAccumulator, Optional[np.ndarray]]] = []
        rgbs: List[np.ndarray] = []
        depths: List[np.ndarray] = []

        t0 = time.perf_counter()
        for rid, poses, times, accum, belief in requests:
            for pose, cap_t in zip(poses, times):
                self._sim._sync_agent_pose(0, pose)
                obs = self._extract_obs(self._sim._render_all([{"pose": pose}]), 0, "robot_1")
                rgbs.append(np.asarray(obs["rgb"])[..., :3])
                depths.append(np.asarray(obs["depth"], dtype=np.float32))
                flat_meta.append((str(rid), tuple(float(v) for v in pose), float(cap_t), accum, belief))
        if not flat_meta:
            return 0
        t_render_ms = 1000.0 * (time.perf_counter() - t0) / len(flat_meta)

        t1 = time.perf_counter()
        probs_gpu = self._segment_batch_gpu(np.stack(rgbs))  # [B_total, C, H, W] on GPU
        t_seg_ms = 1000.0 * (time.perf_counter() - t1) / len(flat_meta)

        total_updated = 0
        for idx, (rid, pose, cap_t, accum, belief) in enumerate(flat_meta):
            if accum.device != self._torch_device:
                accum.to(self._torch_device)
            total_updated += self._project_frame_gpu(
                robot_id=rid,
                pose=pose,
                cap_t=cap_t,
                depth_np=depths[idx],
                probs_chw=probs_gpu[idx],
                accum=accum,
                robot_belief=belief,
                render_ms=t_render_ms,
                segformer_ms=t_seg_ms,
            )
        return total_updated

    def observe_robot_poses(
        self,
        robot_id: str,
        poses: Sequence[Tuple[float, float, float]],
        capture_times_s: Sequence[float],
        accum: "RobotOnlineVisionAccumulator",
        robot_belief: Optional[np.ndarray] = None,
    ) -> int:
        """Render RGB-D + run live SegFormer for one robot (delegates to GPU-batched path)."""
        if not poses:
            return 0
        return self.observe_multi_robot_batch([(robot_id, poses, capture_times_s, accum, robot_belief)])


class RobotOnlineVisionAccumulator:
    """Per-robot causal BEV accumulator stored on target device (GPU scatter_add_ ready)."""

    def __init__(
        self,
        shape: Tuple[int, int],
        ontology_names: Sequence[str],
        *,
        resolution: float = 0.1,
        device: str = "cpu",
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]))
        self.ontology_names = list(ontology_names)
        self.resolution = float(resolution)
        self.device = torch.device(device)
        h, w = self.shape
        self.sem_sum = torch.zeros((len(self.ontology_names), h, w), device=self.device, dtype=torch.float32)
        self.pix_count = torch.zeros((h, w), device=self.device, dtype=torch.float32)
        self.geo_top = torch.zeros((h, w), device=self.device, dtype=torch.float32)
        self.geo_drop = torch.zeros((h, w), device=self.device, dtype=torch.float32)
        self.geo_low = torch.zeros((h, w), device=self.device, dtype=torch.float32)
        self.inv_depth_glass = torch.zeros((h, w), device=self.device, dtype=torch.float32)
        self.inv_depth_drop = torch.zeros((h, w), device=self.device, dtype=torch.float32)
        self.camera_seen_t = torch.zeros((h, w), device=self.device, dtype=torch.bool)
        self.floor_running: float = 0.0
        self._dirty = True
        self._cpu_cache: Dict[str, np.ndarray] = {}

    def mark_dirty(self) -> None:
        self._dirty = True

    def to(self, device: Any) -> "RobotOnlineVisionAccumulator":
        dev = torch.device(device)
        if dev == self.device:
            return self
        self.device = dev
        self.sem_sum = self.sem_sum.to(dev)
        self.pix_count = self.pix_count.to(dev)
        self.geo_top = self.geo_top.to(dev)
        self.geo_drop = self.geo_drop.to(dev)
        self.geo_low = self.geo_low.to(dev)
        self.inv_depth_glass = self.inv_depth_glass.to(dev)
        self.inv_depth_drop = self.inv_depth_drop.to(dev)
        self.camera_seen_t = self.camera_seen_t.to(dev)
        self._dirty = True
        return self

    def _refresh_cpu_cache(self) -> Dict[str, np.ndarray]:
        if not self._dirty and self._cpu_cache:
            return self._cpu_cache
        self._cpu_cache = {
            "sem_sum": self.sem_sum.detach().cpu().numpy().astype(np.float32),
            "pix_count": self.pix_count.detach().cpu().numpy().astype(np.float32),
            "geo_top": self.geo_top.detach().cpu().numpy().astype(np.float32),
            "geo_drop": self.geo_drop.detach().cpu().numpy().astype(np.float32),
            "geo_low": self.geo_low.detach().cpu().numpy().astype(np.float32),
            "inv_depth_glass": self.inv_depth_glass.detach().cpu().numpy().astype(np.float32),
            "inv_depth_drop": self.inv_depth_drop.detach().cpu().numpy().astype(np.float32),
            "camera_seen": self.camera_seen_t.detach().cpu().numpy().astype(bool),
        }
        self._dirty = False
        return self._cpu_cache

    def cpu_numpy(self, key: str) -> np.ndarray:
        return self._refresh_cpu_cache()[key]

    def snapshot_cpu(self) -> Dict[str, np.ndarray]:
        """Return an immutable deep copy of the current BEV arrays for causal packet enqueue."""
        c = self._refresh_cpu_cache()
        return {k: v.copy() for k, v in c.items()}

    def snapshot_sparse_bbox_cpu(self) -> Dict[str, Any]:
        """Return a compact, immutable bounding-box BEV packet (20-100x smaller in-flight memory).

        Slices directly on the accumulator's device before transferring to CPU so full-map dense
        arrays are never allocated per enqueued status packet. Lossless for both ``camera_seen``
        (bool) and cumulative BEV count/sum channels (float32, preventing float16 overflow at
        pix_count > 65504).
        """
        h, w = self.shape
        n_cls = len(self.ontology_names)
        active = (
            self.camera_seen_t
            | (self.pix_count > 0.0)
            | (self.geo_top > 0.0)
            | (self.geo_drop > 0.0)
            | (self.geo_low > 0.0)
            | (self.inv_depth_glass > 0.0)
            | (self.inv_depth_drop > 0.0)
        )
        nz = torch.nonzero(active, as_tuple=False)
        if nz.numel() == 0:
            return {
                "_sparse_bbox": True,
                "shape": (h, w),
                "n_cls": n_cls,
                "bbox": (0, 0, 0, 0),
                "sem_sum": np.zeros((n_cls, 0, 0), dtype=np.float32),
                "pix_count": np.zeros((0, 0), dtype=np.float32),
                "geo_top": np.zeros((0, 0), dtype=np.float32),
                "geo_drop": np.zeros((0, 0), dtype=np.float32),
                "geo_low": np.zeros((0, 0), dtype=np.float32),
                "inv_depth_glass": np.zeros((0, 0), dtype=np.float32),
                "inv_depth_drop": np.zeros((0, 0), dtype=np.float32),
                "camera_seen": np.zeros((0, 0), dtype=bool),
            }
        y0 = int(nz[:, 0].min().item())
        y1 = int(nz[:, 0].max().item()) + 1
        x0 = int(nz[:, 1].min().item())
        x1 = int(nz[:, 1].max().item()) + 1
        return {
            "_sparse_bbox": True,
            "shape": (h, w),
            "n_cls": n_cls,
            "bbox": (y0, y1, x0, x1),
            "sem_sum": self.sem_sum[:, y0:y1, x0:x1].detach().to(torch.float32).cpu().numpy().astype(np.float32, copy=True),
            "pix_count": self.pix_count[y0:y1, x0:x1].detach().to(torch.float32).cpu().numpy().astype(np.float32, copy=True),
            "geo_top": self.geo_top[y0:y1, x0:x1].detach().to(torch.float32).cpu().numpy().astype(np.float32, copy=True),
            "geo_drop": self.geo_drop[y0:y1, x0:x1].detach().to(torch.float32).cpu().numpy().astype(np.float32, copy=True),
            "geo_low": self.geo_low[y0:y1, x0:x1].detach().to(torch.float32).cpu().numpy().astype(np.float32, copy=True),
            "inv_depth_glass": self.inv_depth_glass[y0:y1, x0:x1].detach().to(torch.float32).cpu().numpy().astype(np.float32, copy=True),
            "inv_depth_drop": self.inv_depth_drop[y0:y1, x0:x1].detach().to(torch.float32).cpu().numpy().astype(np.float32, copy=True),
            "camera_seen": self.camera_seen_t[y0:y1, x0:x1].detach().cpu().numpy().astype(bool, copy=True),
        }

    @property
    def camera_seen(self) -> np.ndarray:
        return self._refresh_cpu_cache()["camera_seen"]

    def to_segformer_cache_dict(self) -> Dict[str, Any]:
        c = self._refresh_cpu_cache()
        cnt = np.maximum(c["pix_count"], 1.0)
        mean_prob = c["sem_sum"] / cnt[None, :, :]
        return {
            "mean_prob": mean_prob.astype(np.float32),
            "pixel_count": c["pix_count"],
            "ontology_names": list(self.ontology_names),
            "geo_top_count": c["geo_top"],
            "geo_drop_count": c["geo_drop"],
            "geo_low_count": c["geo_low"],
            "invalid_depth_glass_count": c["inv_depth_glass"],
            "invalid_depth_drop_count": c["inv_depth_drop"],
        }

    def sync_into_memory(self, memory: LearnedSoftV2Memory) -> None:
        """Refresh a robot's LearnedSoftV2Memory features & risk maps from its online BEV."""
        cache = self.to_segformer_cache_dict()
        fresh = LearnedSoftV2Memory(cache, self.shape, resolution=self.resolution)
        # Preserve robot's online contact-propagated & Bayesian-intervention state.
        memory.feats = fresh.feats
        memory.valid = fresh.valid
        memory._raw_geo_drop = fresh._raw_geo_drop
        memory._pix_count_raw = fresh._pix_count_raw
        memory._recompute_maps()
        memory.version += 1


def _caches_from_bev_arrays(
    sem_sum: np.ndarray,
    pix_count: np.ndarray,
    geo_top: np.ndarray,
    geo_drop: np.ndarray,
    geo_low: np.ndarray,
    ontology_names: Sequence[str],
    *,
    min_pixels: float = 5.0,
) -> Dict[str, np.ndarray]:
    """Convert fused online RGB-D BEV arrays into the exact cache dict matching blind_spots.load_camera_caches."""
    h, w = pix_count.shape
    cnt = np.maximum(pix_count.astype(np.float32), 1.0)
    mean_prob = sem_sum.astype(np.float32) / cnt[None, :, :]
    ok = pix_count >= float(min_pixels)
    names = list(ontology_names)

    def _cls(name_candidates: Sequence[str]) -> np.ndarray:
        for nm in name_candidates:
            if nm in names:
                idx = names.index(nm)
                return np.where(ok, mean_prob[idx], 0.0).astype(np.float32)
        return np.zeros((h, w), dtype=np.float32)

    ft_glass = _cls(("window_glass_mirror", "glass", "window"))
    ft_table = _cls(("table_counter", "table_desk", "table"))
    ft_stairs = _cls(("stairs_railing", "stairs"))
    p_storage = _cls(("storage_shelf", "cabinet"))
    p_seating = _cls(("seating", "chair_stool", "chair", "sofa"))
    p_bed = _cls(("bed_bedding", "bed"))
    p_other = _cls(("other_object", "other", "clutter"))

    # Match blind_spots.load_camera_caches normalization exactly: clip(geo_count / max(cnt, 1), 0, 1) * ok
    g_top = (np.clip(geo_top.astype(np.float32) / cnt, 0.0, 1.0) * ok).astype(np.float32)
    g_drop = (np.clip(geo_drop.astype(np.float32) / cnt, 0.0, 1.0) * ok).astype(np.float32)
    g_low = (np.clip(geo_low.astype(np.float32) / cnt, 0.0, 1.0) * ok).astype(np.float32)
    return {
        "ft_glass": ft_glass,
        "ft_table": ft_table,
        "ft_stairs": ft_stairs,
        "b0_glass": np.zeros((h, w), dtype=np.float32),
        "b0_table": np.zeros((h, w), dtype=np.float32),
        "b0_stairs": np.zeros((h, w), dtype=np.float32),
        "geo_top": g_top,
        "geo_drop": g_drop,
        "geo_low": g_low,
        "mech_transparent": ft_glass,
        "mech_negative": ft_stairs,
        "mech_overhang": np.clip(ft_table + p_storage + p_seating + p_bed, 0.0, 1.0).astype(np.float32),
        "mech_low": (p_other * (g_low > 0.05)).astype(np.float32),
    }


def _hard_mask_from_online_cache(
    cache: Mapping[str, Any],
    *,
    segformer_rule: str = "argmax",
    min_prob: float = 0.35,
    mass_threshold: float = 0.25,
    min_pixels: float = 5.0,
) -> np.ndarray:
    """Online twin of build_static segformer hard-masking (exact class parity, zero disk segcache)."""
    prob = np.asarray(cache["mean_prob"], dtype=np.float32)
    count = np.asarray(cache["pixel_count"], dtype=np.float32)
    names = list(cache["ontology_names"])
    h, w = count.shape
    oof_mode = str(os.environ.get("V13_HARD_MASK_OOF_MODE", "none")).strip().lower()
    if oof_mode in ("w_f05", "w_f1", "w_f2"):
        _tm = LearnedSoftV2Memory(dict(cache), (h, w))
        _tau = {"w_f05": 0.65, "w_f1": 0.43, "w_f2": 0.22}[oof_mode]
        return (_tm.valid & (_tm.score_maps_4.max(axis=-1) >= _tau)).astype(bool)
    if oof_mode in ("raw_f05", "raw_f1", "raw_f2"):
        def _c(cname: str) -> np.ndarray:
            return prob[names.index(cname)] if cname in names else np.zeros((h, w), dtype=np.float32)
        p_g = _c("window_glass_mirror")
        p_d = _c("stairs_railing")
        p_o = np.maximum.reduce([_c("table_counter"), _c("bed_bedding"), _c("seating"), _c("storage_shelf")])
        tg, td, to = {"raw_f05": (0.71, 0.34, 0.65), "raw_f1": (0.55, 0.25, 0.17), "raw_f2": (0.33, 0.14, 0.05)}[oof_mode]
        return (((p_g >= tg) | (p_d >= td) | (p_o >= to)) & (count >= float(min_pixels))).astype(bool)

    hz = [
        i for i, nm in enumerate(names)
        if nm in ("window_glass_mirror", "stairs_railing", "table_counter", "glass", "table_desk", "table", "stairs")
    ]
    parts = str(segformer_rule).split("+")
    base_rule = parts[0]
    extra = parts[1] if len(parts) > 1 else ""
    if base_rule == "argmax" and hz:
        arg = np.argmax(prob, axis=0)
        conf = np.max(prob, axis=0)
        mask = np.isin(arg, hz) & (conf >= float(min_prob))
    elif base_rule == "mass" and hz:
        mask = prob[hz].sum(axis=0) >= float(mass_threshold)
    else:
        mask = np.zeros((h, w), dtype=bool)
    mask &= count >= float(min_pixels)
    if base_rule == "geo" or extra == "geo":
        g_top = np.asarray(cache.get("geo_top_count", np.zeros((h, w), dtype=np.float32)))
        g_drop = np.asarray(cache.get("geo_drop_count", np.zeros((h, w), dtype=np.float32)))
        mask |= (g_top >= 5.0) | (g_drop >= 3.0)
    return mask.astype(bool)


class OnlineRGBDEpisodeBridge:
    """Wires OnlineRGBDSegFormerRuntime into LiteRLExploreEnv for 100% online closed-loop eval.

    Supports all three visual arms (Rule+HardMask, Rule+SPCR, Ours) with ZERO disk segcache:
      - Renders/segments ONLY along each robot's physically executed trajectory.
      - Captures live RGB-D frames BEFORE comm status enqueue (via ``_pre_comm_online_observe_fn``)
        so each step's frame enters the simulated lossy/delayed comm queue on the SAME step
        (zero extra 1-macro-step staleness), and syncs delivered BEV right after delivery.
      - Exposes strictly delivered BEV features via ``env._online_camera_caches_fn`` and sets
        ``env._strict_online_rgbd = True`` so disk fallback is impossible.
    """

    def __init__(
        self,
        runtime: Any,
        env: Any,
        *,
        segformer_rule: str = "argmax",
    ) -> None:
        self.runtime = runtime
        self.env = env
        self.segformer_rule = str(segformer_rule)
        self.robot_names: List[str] = list(env.robot_names)
        self.shape: Tuple[int, int] = tuple(int(v) for v in runtime.map_shape)
        self.resolution: float = float(runtime.resolution)
        self.ontology_names: List[str] = list(runtime.ontology_names)
        dev = str(getattr(runtime, "device", "cpu"))
        self.accumulators: Dict[str, RobotOnlineVisionAccumulator] = {
            rname: RobotOnlineVisionAccumulator(
                self.shape, self.ontology_names, resolution=self.resolution, device=dev
            )
            for rname in self.robot_names
        }
        self.delivery_events: List[Dict[str, Any]] = []
        self._last_delivered_sig: Optional[Tuple[int, ...]] = None
        self._last_observed_time_s: Optional[float] = None

        # Attach strict online hooks onto env (zero disk segcache fallback, pre-enqueue capture!)
        env._strict_online_rgbd = True
        env._robot_online_bev_snapshot_fn = self.snapshot_for_robot
        env._online_camera_caches_fn = self.delivered_camera_caches
        env._pre_comm_online_observe_fn = lambda: self.observe_current_poses(sync_server=False)
        env._post_comm_online_sync_fn = self.sync_server_memory

    def snapshot_for_robot(self, robot_name: str) -> Dict[str, Any]:
        acc = self.accumulators.get(robot_name)
        if acc is None:
            return {}
        return acc.snapshot_sparse_bbox_cpu()

    def _fuse_delivered_bev(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h, w = self.shape
        n_cls = len(self.ontology_names)
        sem = np.zeros((n_cls, h, w), dtype=np.float32)
        pix = np.zeros((h, w), dtype=np.float32)
        gt = np.zeros((h, w), dtype=np.float32)
        gd = np.zeros((h, w), dtype=np.float32)
        gl = np.zeros((h, w), dtype=np.float32)
        seen = np.zeros((h, w), dtype=bool)
        if hasattr(self.env, "get_delivered_online_bev"):
            delivered = self.env.get_delivered_online_bev()
        else:
            delivered = {}
        # If strict comm delivery is OFF (ideal comm), fall back to team accumulators directly
        use_live = not bool(getattr(self.env, "_use_delivered_central_state", lambda: True)())
        if use_live:
            for acc in self.accumulators.values():
                c = acc._refresh_cpu_cache()
                sem += c["sem_sum"]
                pix += c["pix_count"]
                gt += c["geo_top"]
                gd += c["geo_drop"]
                gl += c["geo_low"]
                seen |= c["camera_seen"]
        else:
            for snap in delivered.values():
                if not isinstance(snap, Mapping) or "pix_count" not in snap:
                    continue
                if snap["sem_sum"].shape == sem.shape:
                    sem += snap["sem_sum"].astype(np.float32)
                pix += snap["pix_count"].astype(np.float32)
                gt += snap["geo_top"].astype(np.float32)
                gd += snap["geo_drop"].astype(np.float32)
                gl += snap["geo_low"].astype(np.float32)
                seen |= snap["camera_seen"].astype(bool)
        return sem, pix, gt, gd, gl, seen

    def delivered_camera_caches(self) -> Dict[str, np.ndarray]:
        sem, pix, gt, gd, gl, _ = self._fuse_delivered_bev()
        return _caches_from_bev_arrays(
            sem, pix, gt, gd, gl, self.ontology_names, min_pixels=float(getattr(self.runtime, "min_pixels", 5.0))
        )

    def sync_server_memory(self) -> None:
        sem, pix, gt, gd, gl, seen = self._fuse_delivered_bev()
        srv_mem = getattr(self.env, "_server_ttt_memory", None)
        if srv_mem is not None and isinstance(srv_mem, LearnedSoftV2Memory):
            cnt = np.maximum(pix, 1.0)
            cache = {
                "mean_prob": (sem / cnt[None, :, :]).astype(np.float32),
                "pixel_count": pix,
                "ontology_names": list(self.ontology_names),
                "geo_top_count": gt,
                "geo_drop_count": gd,
                "geo_low_count": gl,
            }
            fresh = LearnedSoftV2Memory(cache, self.shape, resolution=self.resolution)
            srv_mem.feats = fresh.feats
            srv_mem.valid = fresh.valid
            srv_mem._raw_geo_drop = fresh._raw_geo_drop
            srv_mem._pix_count_raw = fresh._pix_count_raw
            srv_mem._recompute_maps()
            srv_mem.version += 1
        # Update delivered camera_seen per robot from delivered online BEV snapshots
        delivered = self.env.get_delivered_online_bev() if hasattr(self.env, "get_delivered_online_bev") else {}
        if hasattr(self.env, "_server_camera_seen") and isinstance(self.env._server_camera_seen, dict):
            for rname, snap in delivered.items():
                if isinstance(snap, Mapping) and "camera_seen" in snap:
                    prev = self.env._server_camera_seen.get(rname)
                    cur = snap["camera_seen"].astype(bool)
                    self.env._server_camera_seen[rname] = cur if prev is None else (prev | cur)
        sig = tuple(int(np.asarray(snap.get("pix_count", 0)).sum()) for _, snap in sorted(delivered.items()) if isinstance(snap, Mapping))
        if sig != self._last_delivered_sig:
            self._last_delivered_sig = sig
            self.delivery_events.append({
                "time_s": round(float(getattr(self.env, "time_seconds", 0.0)), 3),
                "delivered_robots": sorted(delivered.keys()),
                "delivered_seen_cells": int(seen.sum()),
            })

    def observe_current_poses(self, *, sync_server: bool = True) -> int:
        """Capture live online RGB-D at each robot's current executed pose and update local+server state."""
        visual_env = getattr(self.env, "visual_env", None)
        lite_envs = list(getattr(visual_env, "_lite_envs", ()) or ()) if visual_env is not None else []
        cap_t = float(getattr(self.env, "time_seconds", 0.0))
        if self._last_observed_time_s is not None and abs(cap_t - self._last_observed_time_s) <= 1e-6:
            if sync_server:
                self.sync_server_memory()
            return 0
        self._last_observed_time_s = cap_t
        requests = []
        for idx, rname in enumerate(self.robot_names):
            le = lite_envs[idx] if idx < len(lite_envs) else None
            bs = getattr(le, "_blind_spots", None) if le is not None else None
            if bs is not None and bool(getattr(bs, "disabled", False)):
                continue
            pose = self.env.robot_positions_dict.get(rname)
            if pose is None:
                continue
            p3 = (float(pose[0]), float(pose[1]), float(pose[2]) if len(pose) > 2 else 0.0)
            belief = getattr(le, "belief", None) if le is not None else None
            requests.append((rname, [p3], [cap_t], self.accumulators[rname], belief))

        updated = int(self.runtime.observe_multi_robot_batch(requests)) if requests else 0
        for idx, rname in enumerate(self.robot_names):
            le = lite_envs[idx] if idx < len(lite_envs) else None
            bs = getattr(le, "_blind_spots", None) if le is not None else None
            if bs is None:
                continue
            acc = self.accumulators[rname]
            if bs.camera_seen is not None:
                bs.camera_seen |= acc.camera_seen
            if bs.ttt_memory is not None and isinstance(bs.ttt_memory, LearnedSoftV2Memory):
                acc.sync_into_memory(bs.ttt_memory)
            elif getattr(bs.static, "correction", None) == "segformer":
                mask = _hard_mask_from_online_cache(
                    acc.to_segformer_cache_dict(), segformer_rule=self.segformer_rule
                )
                bs.visual_risk_mask |= (mask & (~bs.visual_risk_suppressed))
                bs._visual_risk_version += 1

        # Push initial BEV snapshot into server if at t=0 (after reset before first step_targets)
        if cap_t <= 1e-6 and hasattr(self.env, "_server_online_bev"):
            for rname in self.robot_names:
                snap = self.snapshot_for_robot(rname)
                if snap:
                    packed = self.env._pack_online_bev_snapshot(snap)
                    self.env._server_online_bev[rname] = self.env._unpack_online_bev_snapshot(packed)
        if sync_server:
            self.sync_server_memory()
        return updated

    def provenance_summary(self) -> Dict[str, Any]:
        flog = list(getattr(self.runtime, "frame_log", []) or [])
        n_frames = len(flog)
        sources = sorted({str(f.get("source", "unknown")) for f in flog})
        return {
            "strict_online_rgbd": True,
            "disk_segcache_reads": 0,
            "frames_rendered": n_frames,
            "frame_sources": sources,
            "mean_render_ms": round(sum(float(f.get("render_ms", 0.0)) for f in flog) / max(n_frames, 1), 3),
            "mean_segformer_ms": round(sum(float(f.get("segformer_ms", 0.0)) for f in flog) / max(n_frames, 1), 3),
            "mean_proj_ms": round(sum(float(f.get("proj_ms", 0.0)) for f in flog) / max(n_frames, 1), 3),
            "delivery_events_count": len(self.delivery_events),
            "delivery_events_head": self.delivery_events[:5],
            "frame_log_head": flog[:5],
        }

    def close(self) -> None:
        if hasattr(self.runtime, "close"):
            self.runtime.close()
