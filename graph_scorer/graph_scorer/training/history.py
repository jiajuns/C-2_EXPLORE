"""Composite history helpers for the lite graph scorer pipeline."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from graph_scorer.consequence_features import GAIN_PATH_PATCH_ELIGIBLE_CHANNEL

DEFAULT_HISTORY_STATE_DIM = 194


def build_composite_state(pos: Any, robot_emb: Any, locked_frontier_emb: Any) -> torch.Tensor:
    """Build ``[pos || robot_emb || locked_frontier_emb]`` as a 194-dim tensor."""
    # ``pos`` normally comes from numpy/CPU memory while encoder embeddings
    # live on the inference device.  Pick the embedding device *before* the
    # concatenation; calling ``.to(device)`` on the concatenated result is too
    # late because torch.cat rejects mixed CPU/CUDA inputs.
    if isinstance(robot_emb, torch.Tensor):
        device = robot_emb.device
    elif isinstance(locked_frontier_emb, torch.Tensor):
        device = locked_frontier_emb.device
    else:
        device = torch.device("cpu")

    pos_t = torch.as_tensor(pos, dtype=torch.float32, device=device).flatten()[:2]
    if pos_t.numel() < 2:
        pos_t = torch.cat(
            [
                pos_t,
                torch.zeros(
                    2 - pos_t.numel(),
                    dtype=torch.float32,
                    device=device,
                ),
            ]
        )

    robot_t = torch.as_tensor(
        robot_emb,
        dtype=torch.float32,
        device=device,
    ).flatten()
    frontier_t = torch.as_tensor(
        locked_frontier_emb,
        dtype=torch.float32,
        device=device,
    ).flatten()
    return torch.cat([pos_t, robot_t, frontier_t], dim=0)


class CompositeHistoryBuffer:
    """Small per-robot rolling buffer for composite history states."""

    def __init__(self, max_len: int = 20):
        self.max_len = max_len
        self._data: Dict[str, Deque[torch.Tensor]] = defaultdict(lambda: deque(maxlen=max_len))

    def append(self, robot_name: str, state: torch.Tensor) -> None:
        self._data[robot_name].append(state.detach().cpu().float())

    def get(self, robot_name: str) -> List[torch.Tensor]:
        return list(self._data.get(robot_name, []))

    def clear(self) -> None:
        self._data.clear()


def pad_histories(
    histories: Sequence[Sequence[Any]],
    max_len: int,
    device: Optional[torch.device] = None,
    state_dim: int = DEFAULT_HISTORY_STATE_DIM,
) -> Dict[str, Any]:
    """Pad per-robot history lists into tensors for ``CollaborativeScorer``."""
    num_robots = len(histories)
    states = torch.zeros(num_robots, max_len, state_dim, dtype=torch.float32, device=device)
    mask = torch.zeros(num_robots, max_len, dtype=torch.bool, device=device)

    for robot_idx, history in enumerate(histories):
        if not history:
            states[robot_idx, -1] = 0.0
            mask[robot_idx, -1] = True
            continue

        tensors = [torch.as_tensor(item, dtype=torch.float32, device=device).flatten() for item in history]
        tensors = tensors[-max_len:]
        start = max_len - len(tensors)
        for offset, tensor in enumerate(tensors):
            width = min(tensor.numel(), state_dim)
            states[robot_idx, start + offset, :width] = tensor[:width]
            mask[robot_idx, start + offset] = True

    return {"history_states": states, "history_mask": mask}


def _frontier_pos(cluster: Any) -> Optional[np.ndarray]:
    """Parse a frontier position; return None (not a fake origin) when unparseable.

    Returning ``[0, 0]`` for unparseable frontiers used to create spurious
    matches for targets near the origin; unparseable entries are now skipped.
    """
    if cluster is None:
        return None
    centroid = getattr(cluster, "centroid", None)
    if centroid is None and isinstance(cluster, dict):
        centroid = cluster.get("centroid", cluster.get("xy"))
    if centroid is not None:
        x = getattr(centroid, "x", None)
        y = getattr(centroid, "y", None)
        if x is not None and y is not None:
            try:
                return np.array([float(x), float(y)], dtype=np.float32)
            except (TypeError, ValueError):
                return None
        try:
            arr = np.asarray(centroid, dtype=np.float32).flatten()
        except (TypeError, ValueError):
            return None
        return arr[:2] if arr.size >= 2 else None
    if isinstance(cluster, torch.Tensor):
        cluster = cluster.detach().cpu().numpy()
    try:
        arr = np.asarray(cluster, dtype=np.float32).flatten()
    except (TypeError, ValueError):
        return None
    return arr[:2] if arr.size >= 2 else None


def _match_target_to_frontier(
    target: Any,
    frontiers: Sequence[Any],
    target_present: bool = True,
    max_match_distance_m: Optional[float] = 1.5,
) -> Optional[int]:
    """Match a locked target to the nearest frontier, within a tolerance.

    Without the tolerance a long-gone/far target was force-matched to the
    nearest frontier, feeding the history a wrong locked-frontier embedding.
    Default 1.5 m matches the deployment decoder's spatial match tolerance.
    """
    if not target_present or target is None or len(frontiers) == 0:
        return None
    target_arr = np.asarray(target, dtype=np.float32).flatten()
    if target_arr.size < 2:
        return None

    indices: List[int] = []
    positions: List[np.ndarray] = []
    for idx, frontier in enumerate(frontiers):
        pos = _frontier_pos(frontier)
        if pos is None:
            continue
        indices.append(idx)
        positions.append(pos)
    if not positions:
        return None
    distances = np.linalg.norm(np.stack(positions, axis=0) - target_arr[:2], axis=1)
    best = int(np.argmin(distances))
    if max_match_distance_m is not None and float(distances[best]) > float(max_match_distance_m):
        return None
    return indices[best]


def _get_memory_fields(
    memory: Any,
    use_richer_history: bool,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[bool], List[np.ndarray], List[np.ndarray], List[bool]]:
    if memory is None:
        return [], [], [], [], [], [], []

    rich = None
    if hasattr(memory, "get_memory"):
        try:
            rich = memory.get_memory(use_richer_history=True)
        except TypeError:
            rich = None

    if isinstance(rich, tuple) and len(rich) >= 6:
        steps, targets, target_xy, target_changed, target_relative_xy, target_context = rich[:6]
        target_present = list(rich[6]) if len(rich) >= 7 else [True for _ in targets]
        if use_richer_history:
            return (
                list(steps),
                list(targets),
                list(target_xy),
                [bool(v) for v in target_changed],
                list(target_relative_xy),
                list(target_context),
                [bool(v) for v in target_present],
            )
        return (
            list(steps),
            list(targets),
            [np.asarray(t[:2], dtype=np.float32) for t in targets],
            [False for _ in targets],
            [np.asarray(t[:2], dtype=np.float32) - np.asarray(s[:2], dtype=np.float32) for s, t in zip(steps, targets)],
            [np.asarray(t[:6], dtype=np.float32) for t in targets],
            [bool(v) for v in target_present],
        )

    steps, targets = memory.get_memory()
    steps = list(steps)
    targets = list(targets)
    return (
        steps,
        targets,
        [np.asarray(t[:2], dtype=np.float32) for t in targets],
        [False for _ in targets],
        [np.asarray(t[:2], dtype=np.float32) - np.asarray(s[:2], dtype=np.float32) for s, t in zip(steps, targets)],
        [np.asarray(t[:6], dtype=np.float32) for t in targets],
        [True for _ in targets],
    )


def _pad_sidecar_tensor(
    histories: Sequence[Sequence[Any]],
    max_len: int,
    device: Optional[torch.device],
    state_dim: int,
) -> torch.Tensor:
    padded = pad_histories(histories, max_len=max_len, device=device, state_dim=state_dim)["history_states"]
    return padded


def _derive_composite_state_dim(robot_embeddings: torch.Tensor, frontier_embeddings: torch.Tensor) -> int:
    robot_dim = int(robot_embeddings.shape[-1])
    frontier_dim = int(frontier_embeddings.shape[-1])
    return 2 + robot_dim + frontier_dim


def build_lite_history_batch(
    env: Any,
    robot_names: Sequence[str],
    robot_embeddings: torch.Tensor,
    frontier_embeddings: torch.Tensor,
    assignments: Optional[Mapping[int, int]] = None,
    max_len: int = 20,
    device: Optional[torch.device] = None,
    use_richer_history: bool = False,
    include_consequence_geometry: bool = False,
    include_gain_path_visibility: bool = False,
    include_gain_path_patch: bool = False,
    belief_astar_distance_m: Optional[torch.Tensor] = None,
    consequence_execution_horizon_m: Optional[float] = None,
    consequence_scan_spacing_m: float = 1.0,
    gain_path_patch_size: int = 80,
    gain_path_patch_resolution_m: float = 0.5,
    include_gain_physical_contract: bool = False,
    gain_patch_eligible_channel: int = GAIN_PATH_PATCH_ELIGIBLE_CHANNEL,
) -> Dict[str, torch.Tensor]:
    """Build composite history tensors from ``LiteRLExploreEnv`` short-term memory."""
    if include_gain_physical_contract and not include_gain_path_patch:
        raise ValueError(
            "include_gain_physical_contract requires include_gain_path_patch"
        )
    if int(gain_patch_eligible_channel) < 0:
        raise ValueError("gain_patch_eligible_channel must be non-negative")
    device = device or robot_embeddings.device
    frontiers = list(getattr(env, "selected_frontiers", []))
    short_memories = getattr(env, "short_term_memories", {}) or {}
    composite_state_dim = _derive_composite_state_dim(robot_embeddings, frontier_embeddings)

    histories: List[List[torch.Tensor]] = []
    target_xys: List[List[np.ndarray]] = []
    target_changeds: List[List[bool]] = []
    target_relative_xys: List[List[np.ndarray]] = []
    target_contexts: List[List[np.ndarray]] = []
    target_presents: List[List[bool]] = []

    for robot_idx, robot_name in enumerate(robot_names):
        robot_emb = robot_embeddings[robot_idx].detach().to(device=device, dtype=torch.float32)
        memory = short_memories.get(robot_name)
        robot_history: List[torch.Tensor] = []
        robot_target_xy: List[np.ndarray] = []
        robot_target_changed: List[bool] = []
        robot_target_relative_xy: List[np.ndarray] = []
        robot_target_context: List[np.ndarray] = []
        robot_target_present: List[bool] = []

        steps, targets, richer_target_xy, richer_target_changed, richer_target_relative_xy, richer_target_context, richer_target_present = _get_memory_fields(
            memory,
            use_richer_history,
        )

        for step, target, target_xy, changed, rel_xy, context, present in list(
            zip(steps, targets, richer_target_xy, richer_target_changed, richer_target_relative_xy, richer_target_context, richer_target_present)
        )[-max_len:]:
            frontier_idx = _match_target_to_frontier(target, frontiers, target_present=bool(present))
            if frontier_idx is not None and frontier_idx < frontier_embeddings.size(0):
                locked_frontier_emb = frontier_embeddings[frontier_idx].detach().to(device=device, dtype=torch.float32)
            else:
                locked_frontier_emb = torch.zeros(frontier_embeddings.size(1), dtype=torch.float32, device=device)
            robot_history.append(build_composite_state(step[:2], robot_emb, locked_frontier_emb).to(device))
            robot_target_xy.append(np.asarray(target_xy, dtype=np.float32).reshape(-1)[:2])
            robot_target_changed.append(bool(changed))
            robot_target_relative_xy.append(np.asarray(rel_xy, dtype=np.float32).reshape(-1)[:2])
            robot_target_context.append(np.asarray(context, dtype=np.float32).reshape(-1)[:6])
            robot_target_present.append(bool(present))

        if not robot_history:
            pos = np.zeros(2, dtype=np.float32)
            server_positions = getattr(env, "_server_robot_positions", None)
            if server_positions is not None and robot_name in server_positions:
                pos = np.asarray(server_positions[robot_name], dtype=np.float32).flatten()[:2]
            else:
                positions = getattr(env, "robot_positions_dict", {}) or {}
                if robot_name in positions:
                    pos = np.asarray(positions[robot_name], dtype=np.float32).flatten()[:2]

            assigned_frontier = assignments.get(robot_idx) if assignments is not None else None
            if assigned_frontier is not None and assigned_frontier < frontier_embeddings.size(0):
                locked_frontier_emb = frontier_embeddings[assigned_frontier].detach().to(device=device, dtype=torch.float32)
            else:
                locked_frontier_emb = torch.zeros(frontier_embeddings.size(1), dtype=torch.float32, device=device)
            robot_history.append(build_composite_state(pos, robot_emb, locked_frontier_emb).to(device))

            if use_richer_history:
                robot_target_xy.append(np.zeros(2, dtype=np.float32))
                robot_target_changed.append(False)
                robot_target_relative_xy.append(np.zeros(2, dtype=np.float32))
                robot_target_context.append(np.zeros(6, dtype=np.float32))
                robot_target_present.append(False)

        histories.append(robot_history)
        target_xys.append(robot_target_xy)
        target_changeds.append(robot_target_changed)
        target_relative_xys.append(robot_target_relative_xy)
        target_contexts.append(robot_target_context)
        target_presents.append(robot_target_present)

    batch = pad_histories(histories, max_len=max_len, device=device, state_dim=composite_state_dim)

    if use_richer_history:
        batch["history_target_xy"] = _pad_sidecar_tensor(target_xys, max_len=max_len, device=device, state_dim=2)
        batch["history_target_changed"] = _pad_sidecar_tensor(target_changeds, max_len=max_len, device=device, state_dim=1).squeeze(-1).bool()
        batch["history_target_relative_xy"] = _pad_sidecar_tensor(target_relative_xys, max_len=max_len, device=device, state_dim=2)
        batch["history_target_context"] = _pad_sidecar_tensor(target_contexts, max_len=max_len, device=device, state_dim=6)
        batch["history_target_present"] = _pad_sidecar_tensor(target_presents, max_len=max_len, device=device, state_dim=1).squeeze(-1).bool()
        # World->[0,1] frame for the raw-meter history_target_xy sidecar:
        # downstream consumers (switch pair features) need it to compare
        # locked targets against normalized graph frontier centroids.
        try:
            (x_min, x_max), (y_min, y_max) = env.visual_env.map_bounds_xy
            batch["map_bounds_xy"] = ((float(x_min), float(x_max)), (float(y_min), float(y_max)))
        except Exception:
            pass

    # The physical Gain fallback needs only frontier geometry; communication
    # geometry still remains opt-in separately.  Keep the legacy default
    # output unchanged and materialize this extra contract only when asked.
    if include_consequence_geometry or include_gain_physical_contract:
        from graph_scorer.consequence_features import (
            frontier_gain_geometry_features,
        )

        batch["frontier_gain_geometry"] = frontier_gain_geometry_features(
            env,
            int(frontier_embeddings.size(0)),
        ).to(device=device)
        if include_consequence_geometry:
            from graph_scorer.consequence_features import comm_path_geometry_features

            if belief_astar_distance_m is None:
                raise ValueError(
                    "include_consequence_geometry requires belief_astar_distance_m"
                )
            batch["comm_path_geometry"] = comm_path_geometry_features(
                env,
                robot_names,
                int(frontier_embeddings.size(0)),
                belief_astar_distance_m,
                execution_horizon_m=consequence_execution_horizon_m,
            ).to(device=device)

    if include_gain_path_visibility:
        from graph_scorer.consequence_features import gain_path_visibility_features

        if consequence_execution_horizon_m is None:
            raise ValueError(
                "include_gain_path_visibility requires "
                "consequence_execution_horizon_m"
            )
        batch["gain_path_visibility"] = gain_path_visibility_features(
            env,
            robot_names,
            int(frontier_embeddings.size(0)),
            execution_horizon_m=float(consequence_execution_horizon_m),
            scan_spacing_m=float(consequence_scan_spacing_m),
        ).to(device=device)

    if include_gain_path_patch:
        from graph_scorer.consequence_features import gain_path_patch_features

        if consequence_execution_horizon_m is None:
            raise ValueError(
                "include_gain_path_patch requires consequence_execution_horizon_m"
            )
        gain_patch, gain_patch_anchor = gain_path_patch_features(
            env,
            robot_names,
            int(frontier_embeddings.size(0)),
            execution_horizon_m=float(consequence_execution_horizon_m),
            scan_spacing_m=float(consequence_scan_spacing_m),
            patch_size=int(gain_path_patch_size),
            patch_resolution_m=float(gain_path_patch_resolution_m),
        )
        batch["gain_path_patch"] = gain_patch.to(device=device)
        # Alignment metadata is not a model input.  The collector uses it to
        # rasterize branch-derived discovery labels into the exact same frame.
        batch["gain_path_patch_anchor_grid"] = gain_patch_anchor.to(device=device)
        from graph_scorer.consequence_features import gain_path_patch_provenance

        batch["gain_path_patch_provenance"] = gain_path_patch_provenance(
            env,
            execution_horizon_m=float(consequence_execution_horizon_m),
            scan_spacing_m=float(consequence_scan_spacing_m),
            patch_size=int(gain_path_patch_size),
            patch_resolution_m=float(gain_path_patch_resolution_m),
            eligible_channel=int(gain_patch_eligible_channel),
        )
        if include_gain_physical_contract:
            from graph_scorer.consequence_features import (
                _gain_patch_pool_scale,
                _map_resolution,
                gain_patch_physical_upper_bound,
            )

            native_resolution = float(_map_resolution(env))
            pooling_scale, resolved_patch_resolution = _gain_patch_pool_scale(
                native_resolution,
                float(gain_path_patch_resolution_m),
            )
            upper, patch_valid = gain_patch_physical_upper_bound(
                batch["gain_path_patch"],
                batch["gain_path_patch_anchor_grid"],
                batch["frontier_gain_geometry"],
                patch_resolution_m=float(resolved_patch_resolution),
                pooling_scale=pooling_scale,
                eligible_channel=int(gain_patch_eligible_channel),
            )
            batch["gain_patch_input_valid"] = patch_valid.to(device=device)
            batch["gain_physical_upper_bound_m2"] = upper.to(device=device)

    return batch
