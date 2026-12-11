"""Runtime twin of the vis_v1 collector camera sidecar, for the closed-loop evaluator (NOT wired).

The v12 model needs ``history["camera_hazard_pair"]`` at every decision.  The collector builds it in
code_vis ``collect_one_step_teacher_dataset._vis_v1_attach_camera_features``; an evaluator must build it
with the same function, the same frontier order and the same padding, or train and serve see different
features.  Intended call site (code_vis scripts/evaluate_rollout_behavior.py, where ``history`` is assembled
before ``model(...)``):

    if getattr(model, "camera_evidence_v12", None) is not None:
        from graph_scorer.v12_camera_runtime import camera_history_for_decision
        history.update(camera_history_for_decision(env, robot_names, num_frontiers))

Without the blind-spot protocol installed (legacy panels) there are no camera caches; run those arms
with V12_CAMERA_MISSING_POLICY=zero (explicit camera-off; printed as a warning at model construction).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch

from graph_scorer.model.camera_evidence_v12 import AVAILABLE_KEY, CAMERA_KEY, CAMERA_PAIR_FEATURES

_CACHE: Dict[Any, Any] = {}


def camera_history_for_decision(env: Any, robot_names: Sequence[str], num_frontiers: int,
                                ft_dir: str = None, b0_dir: str = None) -> Dict[str, torch.Tensor]:
    install = getattr(env, "_blind_spot_install", None)
    if install is None:
        return {}  # model guard decides (error, or zeros under missing_policy=zero)
    from st_entrygraph_lite import blind_spots as _bs
    from st_entrygraph_lite.blind_spots import camera_features_for_sample, load_camera_caches
    VIS_FEATURES = _bs.CAMERA_MECH_PAIR_FEATURES if CAMERA_KEY == "camera_mech_pair" else _bs.CAMERA_PAIR_FEATURES

    if tuple(VIS_FEATURES) != tuple(CAMERA_PAIR_FEATURES):
        raise RuntimeError("code_vis camera feature list differs from the v12 model schema")
    online_fn = getattr(env, "_online_camera_caches_fn", None)
    strict_online = bool(getattr(env, "_strict_online_rgbd", False)) or (
        os.environ.get("V13_STRICT_ONLINE_RGBD", "0") == "1"
    )
    if callable(online_fn):
        caches = online_fn()
    else:
        if strict_online or bool(install.get("online_rgbd_mode", False)):
            raise RuntimeError(
                "strict online RGB-D mode forbids disk segcache fallback, "
                "but env._online_camera_caches_fn is not attached"
            )
        scene = Path(str(install["footprint_file"])).stem
        caches = _CACHE.get(scene)
        if caches is None:
            caches = load_camera_caches(scene, ft_dir or os.environ.get("BLIND_SPOT_SEGCACHE_FT"),
                                        b0_dir or os.environ.get("BLIND_SPOT_SEGCACHE_B0"))
            _CACHE.clear()
            _CACHE[scene] = caches
    frontiers = list(getattr(env, "selected_frontiers", []) or [])[:num_frontiers]
    fxy = [(float(f.centroid.x), float(f.centroid.y)) for f in frontiers]
    if hasattr(env, "get_central_robot_pose"):
        rxy = [tuple(float(v) for v in np.asarray(env.get_central_robot_pose(n), float)[:2]) for n in robot_names]
    else:
        rxy = [tuple(float(v) for v in np.asarray(env.robot_positions_dict[n], float)[:2]) for n in robot_names]
    delivered_seen = env.get_delivered_camera_seen() if hasattr(env, "get_delivered_camera_seen") else None
    feats = camera_features_for_sample(
        env.visual_env,
        caches,
        rxy,
        fxy,
        camera_seen_override=delivered_seen,
        server_ttt_memory=getattr(env, "_server_ttt_memory", None),
        server_global_map=getattr(env, "server_global_map", None),
    )
    pair = feats[CAMERA_KEY].to(torch.float16).to(torch.float32)  # collector stores fp16
    if pair.shape[1] < num_frontiers:  # same zero padding as the collector
        pad = torch.zeros((pair.shape[0], num_frontiers - pair.shape[1], pair.shape[2]), dtype=pair.dtype)
        pair = torch.cat([pair, pad], dim=1)
    return {CAMERA_KEY: pair, AVAILABLE_KEY: torch.tensor(True)}
