"""Opt-in 2D-lidar blind-spot protocol for the Lite simulator (asym branch).

The default Lite simulator raycasts a perfect planar lidar against the
navigation occupancy map, so every obstacle is seen exactly.  Real planar lidar
has three systematic blind spots that a camera can resolve:

  glass     rays pass through glass / mirrors at scan height; the robot believes
            the glass cell is free, motion is still blocked by the glass.
  drop      descending stairs / steps are invisible to a planar scan; the region
            looks like free floor, driving into it is a hazard (cliff stop).
  overhang  table / desk / counter tops are above the scan plane; only legs or
            solid sides return, the interior looks free, motion collides.

``BlindSpotModel`` is attached to every ``EntryGraphLiteEnv`` of a rollout when
``--blind-spot-footprints-dir`` is given.  With no model attached the Lite env is
byte-identical to the legacy simulator.

Protocol (shared by every arm that loads footprints, whatever the sensing set):
  * motion truth  = navigation occupancy  OR  drop cells (a wheeled robot cannot
    use stairs).  Ordinary obstacles stay known to the execution planner exactly
    as in the legacy simulator; contact-capable cells are the motion-blocking
    cells the robot may not know about (drop cells that the navmesh marks free,
    plus the cells of every *enabled* sensing blind spot).  Executed paths are
    truncated at the first contact-capable cell, the robot stops in front of it
    and marks the contacted cell as occupied in its own belief (bumper / cliff
    sensor).
  * sensing      = navigation occupancy with the enabled blind-spot cells made
    transparent (the perception layer the lidar rays are cast against).
  * coverage     = denominator restricted to drop-free floor in the components of
    the robot start poses (set by ``install_blind_spots``), identical for every
    protocol arm.
  * vision correction ``oracle`` = every labelled blind-spot cell inside a
    90-degree, ``camera_range_m`` camera frustum with line of sight (walls
    occlude, blind-spot cells do not) is marked occupied in the belief at every
    scan.  It is a non-learned upper bound for camera evidence.
"""

from __future__ import annotations

import copy
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .grid import bresenham
from .planner import PlanResult

BLIND_SPOT_KINDS = ("glass", "drop", "overhang", "low")
# v12d four-mechanism taxonomy: transparent (= internal "glass"), negative (= "drop"), overhang, low.
KIND_ALIASES = {"transparent": "glass", "negative": "drop", "glass": "glass", "drop": "drop",
                "overhang": "overhang", "low": "low"}
MECHANISMS = ("transparent", "negative", "overhang", "low")
VISION_CORRECTIONS = ("none", "oracle", "segformer", "ttt_memory", "gdnv2_memory", "gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only")
METRIC_KEYS = (
    "actions",
    "contact_events",
    "wall_collisions",
    "vision_stops",
    "vision_stop_time_s",
    "vision_stop_true_positives",
    "vision_stop_false_positives",
    "vision_stop_revoked",
    "hazard_entry_events",
    "glass_collisions",
    "overhang_collisions",
    "low_collisions",
    "stuck_events",
    "path_to_contact_m",
    "unreachable_target_actions",
    "path_wasted_on_unreachable_targets_m",
    "wasted_path_m",
    "vision_marked_cells",
    "no_plan_actions",
    "no_plan_truly_reachable_actions",
)


def parse_kinds(raw: Optional[str]) -> Tuple[str, ...]:
    if raw is None:
        return ()
    text = str(raw).strip().lower()
    if text in {"", "none", "off"}:
        return ()
    if text == "all":
        return BLIND_SPOT_KINDS
    kinds = tuple(dict.fromkeys(KIND_ALIASES.get(part.strip(), part.strip()) for part in text.split(",") if part.strip()))
    bad = [kind for kind in kinds if kind not in BLIND_SPOT_KINDS]
    if bad:
        raise ValueError(f"unknown lidar blind-spot kinds {bad}; expected {BLIND_SPOT_KINDS}")
    return kinds


def _empty_metrics() -> Dict[str, float]:
    return {key: 0.0 if key.endswith(("_m", "_s")) else 0 for key in METRIC_KEYS}


@dataclass
class BlindSpotStatic:
    """Immutable per-scene arrays shared by all robots and branches."""

    kinds: Tuple[str, ...]
    correction: str
    perception_grid: np.ndarray       # int8, what lidar rays are cast against
    planner_constraint: np.ndarray    # int8, obstacles the execution planner knows
    contact_capable: np.ndarray       # bool, motion-blocking cells unknown to the planner
    label: np.ndarray                 # uint8 0 none, 1 glass, 2 drop, 3 overhang
    motion_free_component: np.ndarray # int32 connected components of true motion-free floor
    vision_mark: np.ndarray           # bool, labelled motion-blocking cells (camera evidence)
    camera_stop: np.ndarray           # bool, camera occluders (walls / ordinary obstacles)
    camera_hfov_rad: float
    camera_range_m: float
    camera_num_rays: int
    contact_patch_cells: int
    stuck_threshold_m: float
    snap_radius_cells: int
    cell_counts: Dict[str, int] = field(default_factory=dict)
    # code_vis2 hazard dynamics (default "none" = code_vis behaviour)
    hazard_dynamics: str = "none"
    drop_mode: str = "disable"          # disable | stop
    drop_stop_s: float = 60.0
    collision_stop_s: float = 5.0
    backoff_m: float = 0.3
    ttt_memory: Any = None


class BlindSpotModel:
    """Per-robot view: shared static arrays plus this robot's metrics."""

    LABELS = {1: "glass", 2: "drop", 3: "overhang", 4: "low"}   # glass = transparent, drop = negative

    DYN_METRICS = ("robots_disabled", "collision_stops", "drop_stops", "time_lost_s")

    def __init__(self, static: BlindSpotStatic, *, camera_features: bool = False, ttt_memory: Any = None):
        self.static = static
        self.ttt_memory = static.ttt_memory if ttt_memory is None else ttt_memory
        self._owns_ttt_memory = ttt_memory is not None
        self.metrics: Dict[str, float] = _empty_metrics()
        self.dynamic = static.hazard_dynamics == "realistic"
        self.disabled = False
        self.pending_stop_s = 0.0
        if self.dynamic:
            self.metrics.update({k: 0 if k != "time_lost_s" else 0.0 for k in self.DYN_METRICS})
        # Camera-observed cell mask (realistic frustum + line of sight), kept
        # only on the live rollout when camera features are requested; branch
        # forks (teacher rollouts) do not need it.
        self.camera_features = bool(camera_features)
        self.camera_seen: Optional[np.ndarray] = (
            np.zeros(static.label.shape, bool)
            if (self.camera_features or static.correction != "none")
            else None
        )
        # Revocable local visual-risk layer: vision stops write here instead of
        # mutating the lidar occupancy grid, and can be revoked cleanly.
        self.visual_risk_mask: np.ndarray = np.zeros(static.label.shape, bool)
        self.visual_risk_suppressed: np.ndarray = np.zeros(static.label.shape, bool)
        self._visual_risk_version: int = 0
        self._vision_stop_counts: Dict[Tuple[int, int], int] = {}
        self._next_contact_seq: int = 0
        self.contact_events_log: List[Dict[str, Any]] = []
        self._ttt_marked: Optional[np.ndarray] = (
            np.zeros(static.label.shape, bool) if static.correction in ("ttt_memory", "gdnv2_memory", "gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only") else None
        )
        self._ttt_synced_version: int = -1

    # --- lifecycle -------------------------------------------------------
    def fork(self) -> "BlindSpotModel":
        cloned_mem = self.ttt_memory.clone() if (self.ttt_memory is not None and hasattr(self.ttt_memory, "clone")) else self.ttt_memory
        branch = BlindSpotModel(self.static, camera_features=self.camera_features, ttt_memory=cloned_mem)
        # physical robot state (not metrics) carries into teacher branches
        branch.disabled = self.disabled
        branch.pending_stop_s = self.pending_stop_s
        if branch.camera_seen is not None and self.camera_seen is not None:
            branch.camera_seen[:] = self.camera_seen
        branch.visual_risk_mask[:] = self.visual_risk_mask
        branch.visual_risk_suppressed[:] = self.visual_risk_suppressed
        branch._visual_risk_version = int(self._visual_risk_version)
        branch._vision_stop_counts = dict(self._vision_stop_counts)
        branch._next_contact_seq = int(self._next_contact_seq)
        branch.contact_events_log = copy.deepcopy(self.contact_events_log)
        return branch

    def reset_metrics(self) -> None:
        self.metrics = _empty_metrics()
        self.disabled = False
        self.pending_stop_s = 0.0
        if self.dynamic:
            self.metrics.update({k: 0 if k != "time_lost_s" else 0.0 for k in self.DYN_METRICS})
        if self.camera_seen is not None:
            self.camera_seen[...] = False
        self.visual_risk_mask[...] = False
        self.visual_risk_suppressed[...] = False
        self._visual_risk_version = 0
        self._vision_stop_counts.clear()
        self._next_contact_seq = 0
        self.contact_events_log.clear()
        if self._owns_ttt_memory and self.static.ttt_memory is not None and hasattr(self.static.ttt_memory, "clone"):
            self.ttt_memory = self.static.ttt_memory.clone()

    def snapshot(self) -> Dict[str, Any]:
        snap: Dict[str, Any] = dict(self.metrics)
        if self.camera_seen is not None:
            snap["__camera_seen__"] = self.camera_seen.copy()
        if self.dynamic:
            snap["__dyn__"] = (bool(self.disabled), float(self.pending_stop_s))
        snap["__visual_risk__"] = (
            self.visual_risk_mask.copy(),
            self.visual_risk_suppressed.copy(),
            int(self._visual_risk_version),
            dict(self._vision_stop_counts),
        )
        snap["__contact_log__"] = (
            int(self._next_contact_seq),
            copy.deepcopy(self.contact_events_log),
        )
        if self.ttt_memory is not None and hasattr(self.ttt_memory, "snapshot_state"):
            snap["__ttt_memory__"] = self.ttt_memory.snapshot_state()
        return snap

    def restore(self, snap: Optional[Dict[str, Any]]) -> None:
        if snap is not None:
            snap = dict(snap)
            seen = snap.pop("__camera_seen__", None)
            dyn = snap.pop("__dyn__", None)
            vrisk = snap.pop("__visual_risk__", None)
            clog = snap.pop("__contact_log__", None)
            tmem = snap.pop("__ttt_memory__", None)
            if dyn is not None:
                self.disabled, self.pending_stop_s = bool(dyn[0]), float(dyn[1])
            if vrisk is not None:
                self.visual_risk_mask[...] = np.asarray(vrisk[0], bool)
                self.visual_risk_suppressed[...] = np.asarray(vrisk[1], bool)
                self._visual_risk_version = int(vrisk[2])
                self._vision_stop_counts = dict(vrisk[3]) if len(vrisk) >= 4 else {}
            if clog is not None:
                self._next_contact_seq = int(clog[0])
                self.contact_events_log = copy.deepcopy(clog[1])
            if tmem is not None and self.ttt_memory is not None and hasattr(self.ttt_memory, "restore_state"):
                self.ttt_memory.restore_state(tmem)
            self.metrics = snap
            if self.camera_seen is not None and seen is not None:
                self.camera_seen[...] = np.asarray(seen, bool)

    # --- sensing ---------------------------------------------------------
    @property
    def perception_grid(self) -> np.ndarray:
        return self.static.perception_grid

    @property
    def planner_constraint(self) -> np.ndarray:
        return self.static.planner_constraint

    def ttt_avoid_mask(self) -> Optional[np.ndarray]:
        st = self.static
        tm = self.ttt_memory
        if st.correction not in ("ttt_memory", "gdnv2_memory", "gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only") or tm is None or self.camera_seen is None:
            return self.visual_risk_mask.copy() if bool(self.visual_risk_mask.any()) else None
        return ((self.camera_seen & tm.mark_map) | self.visual_risk_mask) & ~self.visual_risk_suppressed

    def ttt_avoid_tiers(self) -> list:
        st = self.static
        tm = self.ttt_memory
        not_suppressed = ~self.visual_risk_suppressed
        if st.correction not in ("ttt_memory", "gdnv2_memory", "gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only") or tm is None or self.camera_seen is None:
            if bool(self.visual_risk_mask.any()):
                return [self.visual_risk_mask & not_suppressed]
            return []
        seen = self.camera_seen
        if st.correction in ("gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only"):
            return [
                ((seen & tm.mark_map) | self.visual_risk_mask) & not_suppressed,
                (seen & tm.mark_fatal) & not_suppressed,
                (seen & tm.mark_drop_only) & not_suppressed,
            ]
        return [((seen & tm.mark_map) | self.visual_risk_mask) & not_suppressed]

    def ttt_soft_cost_grid(self) -> Optional[np.ndarray]:
        """Continuous cell traversal cost multiplier (>= 1.0) on observed non-suppressed cells."""
        if self.static.correction == "none":
            return None
        tm = self.ttt_memory
        if tm is None or self.camera_seen is None or not hasattr(tm, "soft_cost_grid"):
            return None
        active_seen = self.camera_seen & ~self.visual_risk_suppressed
        return tm.soft_cost_grid(active_seen)

    def ttt_version(self) -> Tuple[int, int]:
        st = self.static
        tm = self.ttt_memory
        mem_ver = -1
        if st.correction in ("ttt_memory", "gdnv2_memory", "gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only") and tm is not None:
            mem_ver = int(tm.version)
        return (mem_ver, int(self._visual_risk_version))

    def revoke_visual_risk(self, cell_xy: Optional[Tuple[int, int]] = None) -> int:
        """Revoke a local visual-risk alert so a false-positive corridor becomes traversable again."""
        h, w = self.visual_risk_mask.shape
        if cell_xy is None:
            active = self.visual_risk_mask.copy()
            count = int(active.sum())
            self.visual_risk_mask[...] = False
            self.visual_risk_suppressed |= active
            self._visual_risk_version += 1
            return count
        cx, cy = int(cell_xy[0]), int(cell_xy[1])
        if not (0 <= cx < w and 0 <= cy < h):
            return 0
        was_active = bool(self.visual_risk_mask[cy, cx] or self._vision_stop_marked(cx, cy))
        self.visual_risk_mask[cy, cx] = False
        self.visual_risk_suppressed[cy, cx] = True
        self._visual_risk_version += 1
        return 1 if was_active else 0

    def apply_vision_correction(self, belief: np.ndarray, pose_xy_yaw, world_to_grid, resolution: float) -> int:
        st = self.static
        hard_mask_revocable = os.environ.get("V13_HARD_MASK_REVOCABLE", "0") == "1"
        marking = st.correction == "oracle" or (st.correction == "segformer" and not hard_mask_revocable)
        if not marking and self.camera_seen is None:
            return 0
        seen = self.camera_seen
        x, y, yaw = (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2]))
        sx, sy = world_to_grid(x, y)
        h, w = belief.shape
        marked = 0
        angles = np.linspace(-st.camera_hfov_rad / 2.0, st.camera_hfov_rad / 2.0, st.camera_num_rays)
        for a in angles.tolist():
            ex, ey = world_to_grid(x + st.camera_range_m * math.cos(yaw + a), y + st.camera_range_m * math.sin(yaw + a))
            for cx, cy in bresenham(sx, sy, ex, ey)[1:]:
                if cx < 0 or cy < 0 or cx >= w or cy >= h:
                    break
                # Stage 1 causal occlusion: stop camera rays only on cells the robot has
                # already observed as occupied in its own belief (never on GT blind-spot labels).
                was_observed_occ = int(belief[cy, cx]) > 0
                if seen is not None:
                    seen[cy, cx] = True
                if marking and st.vision_mark[cy, cx] and not self.visual_risk_suppressed[cy, cx] and belief[cy, cx] != 1:
                    belief[cy, cx] = 1
                    marked += 1
                if was_observed_occ:
                    break

        self.metrics["vision_marked_cells"] += marked
        return marked

    def _vision_stop_marked(self, cx: int, cy: int) -> bool:
        """Use decoupled high-confidence camera evidence only after observation."""
        st = self.static
        if st.correction == "none":
            return False
        if self.visual_risk_suppressed[cy, cx]:
            return False
        if self.visual_risk_mask[cy, cx]:
            return True
        if self.camera_seen is None or not self.camera_seen[cy, cx]:
            return False
        if st.correction in ("oracle", "segformer"):
            return bool(st.vision_mark[cy, cx])
        if self.ttt_memory is None:
            return False
        if hasattr(self.ttt_memory, "is_brake_marked"):
            return bool(self.ttt_memory.is_brake_marked(cx, cy))
        return bool(self.ttt_memory.is_marked(cx, cy))

    # --- motion ----------------------------------------------------------
    def truncate_plan(
        self, plan: PlanResult, resolution: float, *, max_distance_m: Optional[float] = None,
    ) -> Tuple[PlanResult, Optional[Tuple[int, int]], Optional[str]]:
        """Resolve visual stops and physical contact within the current movement budget."""
        st = self.static
        path = [tuple(int(v) for v in p) for p in plan.path]
        if len(path) < 2:
            return plan, None, None
        h, w = st.perception_grid.shape
        distance_cap = math.inf if max_distance_m is None else max_distance_m
        kept: List[Tuple[int, int]] = [path[0]]
        length = 0.0
        for i in range(1, len(path)):
            seg = bresenham(path[i - 1][0], path[i - 1][1], path[i][0], path[i][1])
            for cx, cy in seg[1:]:
                if length >= distance_cap:
                    return plan, None, None
                px, py = kept[-1]
                advance = math.hypot(cx - px, cy - py) * resolution
                if 0 <= cx < w and 0 <= cy < h:
                    if self._vision_stop_marked(cx, cy):
                        return PlanResult(path=kept, length_m=length), (cx, cy), "vision_stop"
                    # The next cell begins halfway between grid centers. A budget
                    # that ends before that boundary cannot produce a contact.
                    if length + 0.5 * advance > distance_cap:
                        return plan, None, None
                    if st.contact_capable[cy, cx]:
                        label = self.LABELS.get(int(st.label[cy, cx]), "other")
                        return PlanResult(path=kept, length_m=length), (cx, cy), label
                length += advance
                kept.append((cx, cy))
        return plan, None, None

    # --- code_vis2 hazard dynamics -------------------------------------
    def consume_pending_stop(self, budget_m: float, speed_mps: float) -> Tuple[float, float]:
        """Charge a pending safety stop against this step: returns (remaining budget m, seconds spent)."""
        if not self.dynamic or self.pending_stop_s <= 0.0:
            return budget_m, 0.0
        need_m = self.pending_stop_s * max(speed_mps, 1e-3)
        used_m = min(need_m, max(budget_m, 0.0))
        spent_s = used_m / max(speed_mps, 1e-3)
        self.pending_stop_s = max(self.pending_stop_s - spent_s, 0.0)
        self.metrics["time_lost_s"] += float(spent_s)
        return budget_m - used_m, spent_s

    def on_contact(self, label: Optional[str]) -> Tuple[bool, float]:
        """Apply realistic dynamics for a lidar-blind contact.  Returns (back_off, immediate stop seconds)."""
        st = self.static
        if not self.dynamic or label is None or label == "vision_stop":
            return False, 0.0
        if label == "drop":
            if st.drop_mode == "disable":
                if not self.disabled:
                    self.disabled = True
                    self.metrics["robots_disabled"] = 1
                return False, 0.0
            self.metrics["drop_stops"] += 1
            self.pending_stop_s += float(st.drop_stop_s)
            return True, 0.0
        self.metrics["collision_stops"] += 1
        self.pending_stop_s += float(st.collision_stop_s)
        return True, 0.0

    def observe_executed_safe(self, executed_cells: Iterable[Tuple[int, int]]) -> int:
        st = self.static
        if self.ttt_memory is None:
            return 0
        if (
            getattr(self.ttt_memory, "bayes_intervention", False)
            and hasattr(self.ttt_memory, "observe_safe_intervention")
        ):
            pts = list(executed_cells)
            # Clear local visual risk on any cell physically traversed without collision.
            h, w = self.visual_risk_mask.shape
            cleared_any = False
            for cx, cy in pts:
                ix, iy = int(cx), int(cy)
                if 0 <= ix < w and 0 <= iy < h and bool(self.visual_risk_mask[iy, ix]):
                    self.visual_risk_mask[iy, ix] = False
                    cleared_any = True
            if cleared_any:
                self._visual_risk_version += 1
            return int(self.ttt_memory.observe_safe_intervention(pts, self.camera_seen))
        if st.correction in ("ttt_memory", "gdnv2_memory", "gdnv2_matrix", "gdnv2_distill"):
            return int(self.ttt_memory.observe_safe(executed_cells))
        return 0

    def mark_contact(
        self, belief: np.ndarray, contact_xy: Tuple[int, int], *, vision_stop: bool = False,
    ) -> None:
        """Write revocable visual risk on vision_stop; write one occupied cell + SPCR on actual contact."""
        st = self.static
        cx, cy = int(contact_xy[0]), int(contact_xy[1])
        h, w = belief.shape
        if not (0 <= cx < w and 0 <= cy < h):
            return
        if vision_stop:
            # Evaluator-only TP/FP accounting (never read by controller).
            if bool(st.contact_capable[cy, cx]):
                self.metrics["vision_stop_true_positives"] += 1
            else:
                self.metrics["vision_stop_false_positives"] += 1
            # Visual alerts must NOT permanently overwrite the lidar occupancy map.
            cnt = int(self._vision_stop_counts.get((cx, cy), 0)) + 1
            self._vision_stop_counts[(cx, cy)] = cnt
            auto_revoke_after = int(os.environ.get("V13_AUTO_REVOKE_AFTER", "0"))
            brake_mode = str(getattr(self.ttt_memory, "brake_mode", "")) if self.ttt_memory is not None else ""
            if brake_mode in ("fatal_only_soft", "fatal_confirmed_only"):
                confirmed = bool(
                    self.ttt_memory is not None
                    and (
                        (hasattr(self.ttt_memory, "is_fatal_contact_propagated") and self.ttt_memory.is_fatal_contact_propagated(cx, cy))
                        or (hasattr(self.ttt_memory, "is_geometric_cliff") and self.ttt_memory.is_geometric_cliff(cx, cy))
                    )
                )
            elif brake_mode == "learned_clean_fatal":
                confirmed = bool(
                    self.ttt_memory is not None
                    and hasattr(self.ttt_memory, "is_fatal_contact_propagated")
                    and self.ttt_memory.is_fatal_contact_propagated(cx, cy)
                )
            elif brake_mode == "learned_clean_revocable":
                # Only confirmed fatal drop-off propagation is unrevocable; inferred overhang/glass
                # alerts still trigger a first cautious brake + replan, then revoke if forced through.
                pd = getattr(self.ttt_memory, "propagated_drop", None) if self.ttt_memory is not None else None
                confirmed = bool(pd is not None and pd[cy, cx])
            else:
                confirmed = bool(
                    self.ttt_memory is not None
                    and hasattr(self.ttt_memory, "is_contact_propagated")
                    and self.ttt_memory.is_contact_propagated(cx, cy)
                )
            if auto_revoke_after > 0 and cnt >= auto_revoke_after and not confirmed:
                # Controlled cautious probe: revoke unconfirmed visual alert after
                # pausing so a doorway false positive cannot deadlock the robot.
                self.visual_risk_mask[cy, cx] = False
                self.visual_risk_suppressed[cy, cx] = True
                self.metrics["vision_stop_revoked"] += 1
            else:
                self.visual_risk_mask[cy, cx] = True
                self.visual_risk_suppressed[cy, cx] = False
            self._visual_risk_version += 1
            return
        belief[cy, cx] = 1
        self.visual_risk_mask[cy, cx] = False
        self.visual_risk_suppressed[cy, cx] = False
        self._visual_risk_version += 1
        if self._ttt_marked is not None:
            self._ttt_marked[cy, cx] = False
        self._next_contact_seq += 1
        sig_mech = None
        sig_vec = None
        if (
            self.ttt_memory is not None
            and hasattr(self.ttt_memory, "extract_contact_signature")
        ):
            extracted = self.ttt_memory.extract_contact_signature((cx, cy), self.camera_seen)
            if extracted is not None:
                sig_mech, sig_vec = extracted
        self.contact_events_log.append({
            "seq": int(self._next_contact_seq),
            "xy": (cx, cy),
            "camera_seen_at_contact": bool(self.camera_seen[cy, cx]) if self.camera_seen is not None else False,
            "mech_col": sig_mech,
            "feature_vec": sig_vec,
        })
        if self.ttt_memory is None:
            return
        if hasattr(self.ttt_memory, "propagate_contact_region"):
            self.ttt_memory.propagate_contact_region(contact_xy, self.camera_seen)
            if (
                getattr(self.ttt_memory, "bayes_intervention", False)
                and sig_mech is not None
                and sig_vec is not None
                and hasattr(self.ttt_memory, "register_contact_signature")
            ):
                self.ttt_memory.register_contact_signature(sig_mech, sig_vec)
        elif self.camera_seen is not None and self.camera_seen[cy, cx]:
            self.ttt_memory.observe_contact(contact_xy)

    def record_action(
        self,
        start_xy: Tuple[int, int],
        target_xy: Tuple[int, int],
        executed_length_m: float,
        contact_label: Optional[str],
    ) -> None:
        m = self.metrics
        m["actions"] += 1
        if contact_label == "vision_stop":
            m["vision_stops"] += 1
            m["path_to_contact_m"] += float(executed_length_m)
        elif contact_label == "wall":
            m["wall_collisions"] += 1
            m["path_to_contact_m"] += float(executed_length_m)
            if float(executed_length_m) < self.static.stuck_threshold_m:
                m["stuck_events"] += 1
        elif contact_label is not None:
            m["contact_events"] += 1
            m["path_to_contact_m"] += float(executed_length_m)
            if contact_label == "drop":
                m["hazard_entry_events"] += 1
            elif contact_label == "glass":
                m["glass_collisions"] += 1
            elif contact_label == "overhang":
                m["overhang_collisions"] += 1
            elif contact_label == "low":
                m["low_collisions"] += 1
            if float(executed_length_m) < self.static.stuck_threshold_m:
                m["stuck_events"] += 1
        unreachable = not self.target_truly_reachable(start_xy, target_xy)
        if unreachable:
            m["unreachable_target_actions"] += 1
            m["path_wasted_on_unreachable_targets_m"] += float(executed_length_m)
        if unreachable or contact_label is not None:
            m["wasted_path_m"] += float(executed_length_m)

    def record_no_plan(self, start_xy: Tuple[int, int], target_xy: Tuple[int, int], belief: np.ndarray) -> None:
        """A decision whose target had no belief-feasible path (robot idles)."""

        m = self.metrics
        m["no_plan_actions"] += 1
        reachable = self.target_truly_reachable(start_xy, target_xy)
        if reachable:
            m["no_plan_truly_reachable_actions"] += 1
        if os.environ.get("BLIND_SPOT_DEBUG"):
            tx, ty = int(target_xy[0]), int(target_xy[1])
            h, w = belief.shape
            win = belief[max(0, ty - 3):min(h, ty + 4), max(0, tx - 3):min(w, tx + 4)]
            lab = self.static.label[max(0, ty - 5):min(h, ty + 6), max(0, tx - 5):min(w, tx + 6)]
            print(
                f"[blind-spot-debug] no_plan start={tuple(start_xy)} target={tuple(target_xy)} "
                f"truly_reachable={reachable} belief_free={int((win == 0).sum())} "
                f"belief_unknown={int((win == -1).sum())} labels_near={np.bincount(lab.ravel(), minlength=4).tolist()}",
                file=sys.stderr, flush=True,
            )

    def _component_near(self, xy: Tuple[int, int], radius: int) -> set:
        comp = self.static.motion_free_component
        h, w = comp.shape
        x, y = int(xy[0]), int(xy[1])
        win = comp[max(0, y - radius):min(h, y + radius + 1), max(0, x - radius):min(w, x + radius + 1)]
        return set(int(v) for v in np.unique(win) if v > 0)

    def target_truly_reachable(self, start_xy: Tuple[int, int], target_xy: Tuple[int, int]) -> bool:
        start = self._component_near(start_xy, 3)
        goal = self._component_near(target_xy, self.static.snap_radius_cells)
        return bool(start & goal)


def load_footprint_masks(path: Path, shape: Tuple[int, int]) -> Dict[str, np.ndarray]:
    data = np.load(str(path))
    out = {}
    v12d = "transparent" in data.files            # four-mechanism footprints (build_mech_footprints.py)
    src = {"glass": "transparent", "drop": "negative"} if v12d else {}
    for key in ("glass", "drop", "overhang_full", "overhang_legs"):
        arr = np.asarray(data[src.get(key, key)]).astype(bool)
        if arr.shape != tuple(shape):
            raise ValueError(f"footprint {path} key {key} shape {arr.shape} != map {shape}")
        out[key] = arr
    out["low"] = np.asarray(data["low"]).astype(bool) if "low" in data.files else np.zeros(tuple(shape), bool)
    return out


def build_static(
    nav_grid: np.ndarray,
    masks: Dict[str, np.ndarray],
    *,
    kinds: Sequence[str],
    correction: str,
    resolution: float,
    start_cells: Sequence[Tuple[int, int]],
    camera_hfov_deg: float = 90.0,
    camera_range_m: float = 4.0,
    camera_num_rays: int = 90,
    contact_patch_cells: int = 2,
    stuck_threshold_m: float = 0.3,
    snap_radius_m: float = 0.5,
    segformer_cache: Optional[Dict[str, Any]] = None,
    segformer_min_pixels: int = 5,
    segformer_min_prob: float = 0.35,
    segformer_rule: str = "argmax",
    segformer_mass_threshold: float = 0.25,
    hazard_dynamics: str = "none",
    drop_mode: str = "disable",
    drop_stop_s: float = 60.0,
    collision_stop_s: float = 5.0,
    backoff_m: float = 0.3,
    risk_memory_mode: str = "auto",
) -> Tuple[BlindSpotStatic, np.ndarray]:
    """Return the static model and the coverage reference grid."""

    from scipy.ndimage import label as cc_label

    correction = str(correction).strip().lower()
    if correction not in VISION_CORRECTIONS:
        raise ValueError(f"vision correction must be one of {VISION_CORRECTIONS}")
    if correction in ("segformer", "ttt_memory", "gdnv2_memory", "gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only") and segformer_cache is None:
        raise ValueError(f"{correction} correction needs a per-scene SegFormer cache")
    nav = np.asarray(nav_grid)
    nav_occ = nav == 1
    glass = masks["glass"] & nav_occ
    overhang_block = masks["overhang_full"] & nav_occ
    overhang_invisible = overhang_block & ~masks["overhang_legs"]
    drop = masks["drop"]
    low = masks.get("low", np.zeros(nav.shape, bool))
    label = np.zeros(nav.shape, np.uint8)
    label[overhang_block] = 3
    label[low] = 4
    label[glass] = 1
    label[drop] = 2

    perception = nav.astype(np.int8, copy=True)
    sensing_blind = np.zeros(nav.shape, bool)
    if "glass" in kinds:
        perception[glass] = 0
        sensing_blind |= glass
    if "drop" in kinds:
        perception[drop & nav_occ] = 0
        sensing_blind |= drop & nav_occ
    if "overhang" in kinds:
        perception[overhang_invisible] = 0
        sensing_blind |= overhang_invisible
    if "low" in kinds:
        # obstacles entirely below the scan plane never return a beam
        perception[low & nav_occ] = 0
        sensing_blind |= low & nav_occ

    planner_constraint = nav.astype(np.int8, copy=True)
    planner_constraint[sensing_blind] = 0
    # motion truth: nav-free drop cells and nav-free low obstacles are always unseen hazards
    contact_capable = sensing_blind | (drop & (nav == 0)) | (low & (nav == 0))

    motion_free = (nav == 0) & ~drop & ~low
    comp, _ = cc_label(motion_free, structure=np.ones((3, 3), bool))
    keep = set()
    h, w = nav.shape
    for gx, gy in start_cells:
        y0, y1 = max(0, gy - 3), min(h, gy + 4)
        x0, x1 = max(0, gx - 3), min(w, gx + 4)
        keep |= set(int(v) for v in np.unique(comp[y0:y1, x0:x1]) if v > 0)
    if os.environ.get("BLIND_SPOT_COVREF_BIGCOMP") == "1":
        # random-start collection: also keep every motion-free component at
        # least 10% the size of the largest one (starts are sampled there).
        sizes = np.bincount(comp.ravel())
        sizes[0] = 0
        if sizes.max() > 0:
            keep |= set(int(i) for i in np.nonzero(sizes >= 0.1 * sizes.max())[0])
    reachable = np.isin(comp, list(keep)) if keep else motion_free
    coverage_ref = np.where(reachable, 0, 1).astype(nav.dtype)
    vision_mark = (label > 0) & ((nav_occ) | drop | low)
    segformer_counts: Dict[str, int] = {}
    if correction == "segformer":
        # Camera evidence = cached SegFormer argmax (window_glass_mirror,
        # stairs_railing, table_counter) on any cell, including false positives
        # on free floor; visibility still follows the true geometry below.
        prob = np.asarray(segformer_cache["mean_prob"], dtype=np.float32)
        count = np.asarray(segformer_cache["pixel_count"], dtype=np.float32)
        names = list(segformer_cache["ontology_names"])
        hz = [names.index(k) for k in ("window_glass_mirror", "stairs_railing", "table_counter")]
        if prob.shape[1:] != nav.shape:
            raise ValueError("segformer cache shape does not match the map")
        arg = prob.argmax(0)
        conf = prob.max(0)
        oof_mode = str(os.environ.get("V13_HARD_MASK_OOF_MODE", "none")).strip().lower()
        if oof_mode in ("w_f05", "w_f1", "w_f2"):
            from .ttt_semantic_memory import LearnedSoftV2Memory
            _tm = LearnedSoftV2Memory(segformer_cache, nav.shape, resolution=float(resolution))
            _tau = {"w_f05": 0.65, "w_f1": 0.43, "w_f2": 0.22}[oof_mode]
            vision_mark = _tm.valid & (_tm.score_maps_4.max(axis=-1) >= _tau)
        elif oof_mode in ("raw_f05", "raw_f1", "raw_f2"):
            def _cls(cname: str) -> np.ndarray:
                return prob[names.index(cname)] if cname in names else np.zeros(nav.shape, np.float32)
            _p_glass = _cls("window_glass_mirror")
            _p_drop = _cls("stairs_railing")
            _p_over = np.maximum.reduce([
                _cls("table_counter"), _cls("bed_bedding"), _cls("seating"), _cls("storage_shelf"),
            ])
            _taus = {
                "raw_f05": (0.71, 0.34, 0.65),
                "raw_f1": (0.55, 0.25, 0.17),
                "raw_f2": (0.33, 0.14, 0.05),
            }[oof_mode]
            vision_mark = (
                (_p_glass >= _taus[0]) | (_p_drop >= _taus[1]) | (_p_over >= _taus[2])
            ) & (count >= float(segformer_min_pixels))
        else:
            rule = str(segformer_rule)
            base_rule, _, extra = rule.partition("+")
            if base_rule == "argmax":
                vision_mark = np.isin(arg, hz) & (conf >= float(segformer_min_prob))
            elif base_rule == "mass":
                # Hazard probability mass (glass + stairs + table) above a threshold:
                # roughly doubles recall of contact-capable cells at similar precision.
                vision_mark = prob[hz].sum(0) >= float(segformer_mass_threshold)
            elif base_rule == "geo":
                vision_mark = np.zeros(nav.shape, bool)
            else:
                raise ValueError("segformer_rule must be argmax, mass, geo, argmax+geo or mass+geo")
            vision_mark &= count >= float(segformer_min_pixels)
            if base_rule == "geo" or extra == "geo":
                # Depth-geometry channel: upward surfaces 0.4-1.1 m (table tops) or
                # points below the floor plane (descending steps) seen by the camera.
                if "geo_top_count" not in segformer_cache:
                    raise ValueError("segformer cache has no depth-geometry channel; rebuild it")
                geo = (np.asarray(segformer_cache["geo_top_count"]) >= 5) | (np.asarray(segformer_cache["geo_drop_count"]) >= 3)
                segformer_counts["geo_marked"] = int(geo.sum())
                vision_mark |= geo
        segformer_counts.update({
            "segformer_marked": int(vision_mark.sum()),
            "segformer_marked_true_label": int((vision_mark & (label > 0)).sum()),
            "segformer_marked_nav_free_non_drop": int((vision_mark & (nav == 0) & ~drop).sum()),
            "segformer_recall_of_contact_capable": int((vision_mark & contact_capable).sum()),
        })
    _MEMORY_MODES = ("ttt_memory", "gdnv2_memory", "gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only")
    eff_mem_mode = correction if str(risk_memory_mode) in ("", "auto", "none") else str(risk_memory_mode)
    if str(risk_memory_mode) == "none":
        eff_mem_mode = "none"
    ttt_memory = None
    if eff_mem_mode in _MEMORY_MODES:
        if segformer_cache is None:
            raise ValueError(f"risk memory mode {eff_mem_mode!r} requires segformer_cache")
        from .ttt_semantic_memory import (
            TeamTTTSemanticMemory,
            TeamGDNv2SemanticMemory,
            TeamGDNv2MatrixMemory,
            TeamGDNv2DistillMemory,
            StaticSoftMatrixMemory,
        )
        if eff_mem_mode == "gdnv2_distill":
            ttt_memory = TeamGDNv2DistillMemory(segformer_cache, nav.shape, resolution=float(resolution))
        elif eff_mem_mode == "gdnv2_matrix":
            ttt_memory = TeamGDNv2MatrixMemory(segformer_cache, nav.shape)
        elif eff_mem_mode == "learned_soft_v2":
            from .ttt_semantic_memory import LearnedSoftV2Memory
            ttt_memory = LearnedSoftV2Memory(segformer_cache, nav.shape, resolution=float(resolution))
        elif eff_mem_mode == "prior_only":
            from .ttt_semantic_memory import LearnedSoftV2Memory
            ttt_memory = LearnedSoftV2Memory(segformer_cache, nav.shape, resolution=float(resolution), prior_only=True)
        elif eff_mem_mode == "static_soft_v2":
            from .ttt_semantic_memory import StaticSoftV2Memory
            ttt_memory = StaticSoftV2Memory(segformer_cache, nav.shape, resolution=float(resolution))
        elif eff_mem_mode == "static_soft":
            ttt_memory = StaticSoftMatrixMemory(segformer_cache, nav.shape)
        elif eff_mem_mode == "gdnv2_memory":
            ttt_memory = TeamGDNv2SemanticMemory(segformer_cache, nav.shape)
        else:
            ttt_memory = TeamTTTSemanticMemory(segformer_cache, nav.shape)
        if correction in _MEMORY_MODES:
            vision_mark = ttt_memory.mark_map.copy()
    camera_stop = (perception == 1)
    static = BlindSpotStatic(
        ttt_memory=ttt_memory,
        kinds=tuple(kinds),
        correction=correction,
        perception_grid=perception,
        planner_constraint=planner_constraint,
        contact_capable=contact_capable,
        label=label,
        motion_free_component=comp.astype(np.int32),
        vision_mark=vision_mark,
        camera_stop=camera_stop,
        camera_hfov_rad=math.radians(float(camera_hfov_deg)),
        camera_range_m=float(camera_range_m),
        camera_num_rays=int(camera_num_rays),
        contact_patch_cells=int(contact_patch_cells),
        stuck_threshold_m=float(stuck_threshold_m),
        snap_radius_cells=int(math.ceil(float(snap_radius_m) / float(resolution))),
        hazard_dynamics=str(hazard_dynamics),
        drop_mode=str(drop_mode),
        drop_stop_s=float(drop_stop_s),
        collision_stop_s=float(collision_stop_s),
        backoff_m=float(backoff_m),
        cell_counts={
            "glass_blocking": int(glass.sum()),
            "drop": int(drop.sum()),
            "drop_on_nav_free": int((drop & (nav == 0)).sum()),
            "low": int(low.sum()),
            "low_on_nav_free": int((low & (nav == 0)).sum()),
            "overhang_blocking": int(overhang_block.sum()),
            "overhang_invisible": int(overhang_invisible.sum()),
            "sensing_blind": int(sensing_blind.sum()),
            "contact_capable": int(contact_capable.sum()),
            "nav_free": int((nav == 0).sum()),
            "coverage_reference_free": int(reachable.sum()),
            **segformer_counts,
        },
    )
    return static, coverage_ref


def install_blind_spots(
    visual_env: Any,
    *,
    footprints_dir: Path,
    map_yaml: str,
    kinds: Sequence[str],
    correction: str,
    camera_range_m: float = 4.0,
    segformer_cache_dir: Optional[Path] = None,
    segformer_rule: str = "argmax",
    camera_features: bool = False,
    hazard_dynamics: str = "none",
    drop_mode: str = "disable",
    drop_stop_s: float = 60.0,
    collision_stop_s: float = 5.0,
    backoff_m: float = 0.3,
    risk_memory_mode: str = "auto",
    online_rgbd_mode: bool = False,
) -> Dict[str, Any]:
    """Attach the protocol to every Lite robot env of ``visual_env``."""

    from .maps import PgmMap

    scene = Path(map_yaml).expanduser().parent.name
    fp = Path(footprints_dir).expanduser() / f"{scene}.npz"
    if not fp.exists():
        raise FileNotFoundError(f"blind-spot footprints missing for {scene}: {fp}")
    lite_envs = list(visual_env._lite_envs)
    nav_map = lite_envs[0]._nav_gt
    if lite_envs[0]._planner_map_source != "belief_free":
        raise ValueError("lidar blind spots require planner_map_source='belief_free'")
    masks = load_footprint_masks(fp, nav_map.grid.shape)
    _MEM_CORRS = ("segformer", "ttt_memory", "gdnv2_memory", "gdnv2_matrix", "gdnv2_distill", "static_soft", "static_soft_v2", "learned_soft_v2", "prior_only")
    eff_mem_mode = str(correction) if str(risk_memory_mode) in ("", "auto") else str(risk_memory_mode)
    needs_cache = (str(correction) in _MEM_CORRS) or (eff_mem_mode in _MEM_CORRS)
    segformer_cache = None
    if needs_cache:
        if online_rgbd_mode:
            # Strict online RGB-D mode: initialize empty zero BEV cache with exact canonical
            # icfm_indoor16 ontology names so BOTH Rule+HardMask (segformer) and SPCR/Ours
            # initialize cleanly without touching any disk segcache file!
            h_g, w_g = nav_map.grid.shape
            segformer_cache = {
                "mean_prob": np.zeros((16, h_g, w_g), dtype=np.float32),
                "pixel_count": np.zeros((h_g, w_g), dtype=np.float32),
                "ontology_names": [
                    "wall_structure", "floor_ground", "ceiling", "door_opening",
                    "window_glass_mirror", "stairs_railing", "seating", "table_counter",
                    "storage_shelf", "bed_bedding", "kitchen_appliance", "bathroom_fixture",
                    "soft_furnishing", "plant_nature", "person_animal", "other_object",
                ],
                "geo_top_count": np.zeros((h_g, w_g), dtype=np.float32),
                "geo_drop_count": np.zeros((h_g, w_g), dtype=np.float32),
                "geo_low_count": np.zeros((h_g, w_g), dtype=np.float32),
            }
        else:
            if segformer_cache_dir is None:
                raise ValueError(
                    f"--vision-blind-spot-correction {correction} (risk_memory_mode={eff_mem_mode}) "
                    "needs --blind-spot-segformer-cache-dir"
                )
            cache_path = Path(segformer_cache_dir).expanduser() / f"{scene}.npz"
            if not cache_path.exists():
                raise FileNotFoundError(f"segformer cache missing for {scene}: {cache_path}")
            import json as _json

            raw = np.load(str(cache_path))
            segformer_cache = {
                "mean_prob": raw["mean_prob"],
                "pixel_count": raw["pixel_count"],
                "ontology_names": _json.loads(str(raw["ontology_names"])),
            }
            for key in ("geo_top_count", "geo_drop_count", "geo_low_count"):
                if key in raw.files:
                    segformer_cache[key] = raw[key]
    starts = [nav_map.world_to_grid(float(p[0]), float(p[1])) for p in visual_env._suggested_reset_poses]
    static, coverage_ref = build_static(
        nav_map.grid,
        masks,
        kinds=kinds,
        correction=correction,
        resolution=float(nav_map.meta.resolution),
        start_cells=starts,
        camera_range_m=camera_range_m,
        snap_radius_m=float(lite_envs[0]._target_snap_radius_m),
        segformer_cache=segformer_cache,
        segformer_rule=segformer_rule,
        hazard_dynamics=hazard_dynamics,
        drop_mode=drop_mode,
        drop_stop_s=drop_stop_s,
        collision_stop_s=collision_stop_s,
        backoff_m=backoff_m,
        risk_memory_mode=risk_memory_mode,
    )
    if str(hazard_dynamics) not in ("none", "realistic"):
        raise ValueError("hazard_dynamics must be none or realistic")
    for env in lite_envs:
        robot_ttt = static.ttt_memory.clone() if (static.ttt_memory is not None and hasattr(static.ttt_memory, "clone")) else static.ttt_memory
        env._blind_spots = BlindSpotModel(static, camera_features=bool(camera_features), ttt_memory=robot_ttt)
    # Coverage accounting only: every protocol arm shares this reference grid.
    visual_env._gt_map = PgmMap(grid=coverage_ref, meta=nav_map.meta)
    return {
        "footprint_file": str(fp),
        "kinds": list(kinds),
        "vision_correction": str(correction),
        "risk_memory_mode": str(eff_mem_mode),
        "online_rgbd_mode": bool(online_rgbd_mode),
        "camera_range_m": float(camera_range_m),
        "segformer_rule": str(segformer_rule) if str(correction) == "segformer" else None,
        **({"hazard_dynamics": {"mode": "realistic", "drop_mode": str(drop_mode), "drop_stop_s": float(drop_stop_s),
                                "collision_stop_s": float(collision_stop_s), "backoff_m": float(backoff_m)}}
           if str(hazard_dynamics) == "realistic" else {}),
        "cell_counts": dict(static.cell_counts),
    }


def collect_metrics(visual_env: Any) -> Dict[str, Any]:
    dump = os.environ.get("BLIND_SPOT_DEBUG_DUMP")
    if dump and visual_env._lite_envs:
        env0 = visual_env._lite_envs[0]
        np.savez_compressed(
            dump,
            beliefs=np.stack([np.asarray(e._state.grid) for e in visual_env._lite_envs]),
            poses=np.asarray([e._pose for e in visual_env._lite_envs]),
            nav=np.asarray(env0._nav_gt.grid),
            label=env0._blind_spots.static.label,
            perception=env0._blind_spots.static.perception_grid,
            coverage_ref=np.asarray(visual_env._gt_map.grid),
        )
    per_robot = {}
    total = _empty_metrics()
    for rid, env in zip(visual_env._robot_ids, visual_env._lite_envs):
        model = getattr(env, "_blind_spots", None)
        if model is None:
            continue
        per_robot[rid] = dict(model.metrics)
        for key in METRIC_KEYS:
            total[key] += model.metrics[key]
        for key in BlindSpotModel.DYN_METRICS:
            if key in model.metrics:
                total[key] = total.get(key, 0) + model.metrics[key]
    return {"total": total, "per_robot": per_robot}



# ---------------------------------------------------------------------------
# Phase-2 camera evidence for learned scores (inputs) + privileged aux targets
# ---------------------------------------------------------------------------
CAMERA_BEV_CHANNELS = (
    "seen", "ft_glass", "ft_stairs", "ft_table", "b0_glass", "b0_stairs", "b0_table", "geo_top", "geo_drop",
)
CAMERA_PAIR_FEATURES = (
    "line_max_glass", "line_max_table", "line_max_stairs", "line_max_geo", "line_seen_frac",
    "disk_max_glass", "disk_max_table", "disk_max_stairs", "disk_max_geo", "disk_seen_frac",
)
AUX_PAIR_TARGETS = ("line_has_contact_cell", "disk_has_contact_cell", "line_has_glass_cell", "target_truly_reachable")


def load_camera_caches(scene: str, ft_dir: Optional[str], b0_dir: Optional[str]) -> Dict[str, np.ndarray]:
    """Static per-scene SegFormer (fine-tuned + frozen b0) and depth-geometry layers."""

    import json as _json

    out: Dict[str, np.ndarray] = {}
    for tag, d in (("ft", ft_dir), ("b0", b0_dir)):
        if not d:
            continue
        raw = np.load(str(Path(d).expanduser() / f"{scene}.npz"))
        names = _json.loads(str(raw["ontology_names"]))
        prob = np.asarray(raw["mean_prob"], np.float32)
        cnt = np.asarray(raw["pixel_count"], np.float32)
        ok = cnt >= 5
        for k, cname in (("glass", "window_glass_mirror"), ("stairs", "stairs_railing"), ("table", "table_counter")):
            out[f"{tag}_{k}"] = np.where(ok, prob[names.index(cname)], 0.0).astype(np.float32)
        if tag == "ft" and "geo_top_count" in raw.files:
            out["geo_top"] = np.clip(np.asarray(raw["geo_top_count"], np.float32) / np.maximum(cnt, 1.0), 0, 1) * ok
            out["geo_drop"] = np.clip(np.asarray(raw["geo_drop_count"], np.float32) / np.maximum(cnt, 1.0), 0, 1) * ok
            if "geo_low_count" in raw.files:
                out["geo_low"] = np.clip(np.asarray(raw["geo_low_count"], np.float32) / np.maximum(cnt, 1.0), 0, 1) * ok
        if tag == "ft":
            # v12d four-mechanism camera evidence (SegFormer ontology -> mechanism, see 盲区四类机制映射.md)
            P = lambda cname: np.where(ok, prob[names.index(cname)], 0.0).astype(np.float32)
            out["mech_transparent"] = P("window_glass_mirror")
            out["mech_negative"] = P("stairs_railing")
            out["mech_overhang"] = np.clip(P("table_counter") + P("storage_shelf") + P("seating") + P("bed_bedding"), 0.0, 1.0)
            out["mech_low"] = (P("other_object") * (out.get("geo_low", np.zeros_like(prob[0])) > 0.05)).astype(np.float32)
    return out


CAMERA_MECH_PAIR_FEATURES = (
    "line_max_transparent", "line_max_negative", "line_max_overhang", "line_max_low", "line_seen_frac",
    "disk_max_transparent", "disk_max_negative", "disk_max_overhang", "disk_max_low", "disk_seen_frac",
)
AUX_MECH_PAIR_TARGETS = ("touches_transparent", "touches_negative", "touches_overhang", "touches_low")


def mechanism_layers(caches: Mapping[str, np.ndarray], seen: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-mechanism camera evidence on seen cells: SegFormer class mass fused with depth geometry."""
    z = np.zeros(seen.shape, np.float32)
    g = lambda k: caches.get(k, z)
    return {
        "transparent": np.where(seen, g("mech_transparent"), 0.0),
        "negative": np.where(seen, np.maximum(g("mech_negative"), g("geo_drop")), 0.0),
        "overhang": np.where(seen, np.maximum(g("mech_overhang"), g("geo_top")), 0.0),
        "low": np.where(seen, np.maximum(g("mech_low"), g("geo_low")), 0.0),
    }


def camera_features_for_sample(visual_env: Any, caches: Mapping[str, np.ndarray], robot_xy: Sequence[Sequence[float]],
                               frontier_xy: Sequence[Sequence[float]], disk_radius_m: float = 1.0,
                               *, camera_seen_override: Optional[np.ndarray] = None,
                               server_ttt_memory: Optional[Any] = None,
                               server_global_map: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Team camera evidence at the decision state.

    Inputs (deployable): cached SegFormer / depth-geometry layers restricted to cells the
    team's cameras have actually seen.  ``aux`` holds privileged blind-spot ground truth
    (HM3DSem footprints + true geometry) for auxiliary targets only.
    """

    import torch

    envs = list(visual_env._lite_envs)
    model0 = envs[0]._blind_spots
    st = model0.static
    h, w = st.label.shape
    if camera_seen_override is not None:
        seen = np.asarray(camera_seen_override, dtype=bool)
        if seen.shape != (h, w):
            raise ValueError(f"camera_seen_override shape {seen.shape} != {(h, w)}")
    else:
        seen = np.zeros((h, w), bool)
        for e in envs:
            m = getattr(e, "_blind_spots", None)
            if m is not None and m.camera_seen is not None:
                seen |= m.camera_seen
    layers = {"seen": seen.astype(np.float32)}
    for k in CAMERA_BEV_CHANNELS[1:]:
        layers[k] = np.where(seen, caches.get(k, np.zeros((h, w), np.float32)), 0.0).astype(np.float32)
    bev = np.stack([layers[k] for k in CAMERA_BEV_CHANNELS])
    res = float(envs[0]._state.resolution)
    w2g = envs[0]._state.world_to_grid
    geo = np.maximum(layers["geo_top"], layers["geo_drop"])
    n, mfr = len(robot_xy), len(frontier_xy)
    pair = np.zeros((n, mfr, len(CAMERA_PAIR_FEATURES)), np.float32)
    aux = np.zeros((n, mfr, len(AUX_PAIR_TARGETS)), np.float32)
    rr = int(math.ceil(disk_radius_m / res))
    disk_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for j, fxy in enumerate(frontier_xy):
        fx, fy = w2g(float(fxy[0]), float(fxy[1]))
        ys, xs = np.mgrid[max(0, fy - rr):min(h, fy + rr + 1), max(0, fx - rr):min(w, fx + rr + 1)]
        sel = (xs - fx) ** 2 + (ys - fy) ** 2 <= rr * rr
        disk_cache[j] = (ys[sel], xs[sel])
    for i, rxy in enumerate(robot_xy):
        sx, sy = w2g(float(rxy[0]), float(rxy[1]))
        for j, fxy in enumerate(frontier_xy):
            fx, fy = w2g(float(fxy[0]), float(fxy[1]))
            cells = [(cx, cy) for cx, cy in bresenham(sx, sy, fx, fy) if 0 <= cx < w and 0 <= cy < h]
            dy, dx = disk_cache[j]
            for off, (yy, xx) in ((0, (np.asarray([c[1] for c in cells], int), np.asarray([c[0] for c in cells], int))), (5, (dy, dx))):
                if yy.size == 0:
                    continue
                pair[i, j, off + 0] = layers["ft_glass"][yy, xx].max()
                pair[i, j, off + 1] = layers["ft_table"][yy, xx].max()
                pair[i, j, off + 2] = layers["ft_stairs"][yy, xx].max()
                pair[i, j, off + 3] = geo[yy, xx].max()
                pair[i, j, off + 4] = seen[yy, xx].mean()
            ly = np.asarray([c[1] for c in cells], int); lx = np.asarray([c[0] for c in cells], int)
            if ly.size:
                aux[i, j, 0] = float(st.contact_capable[ly, lx].any())
                aux[i, j, 2] = float((st.label[ly, lx] == 1).any())
            if dy.size:
                aux[i, j, 1] = float(st.contact_capable[dy, dx].any())
            aux[i, j, 3] = float(model0.target_truly_reachable((sx, sy), (fx, fy)))
    want_neural_geo = os.environ.get("V13_NEURAL_GEODESIC_BELIEF", "0") == "1"
    require_neural_geo = os.environ.get("V13_REQUIRE_GEODESIC_BELIEF", "0") == "1"
    use_neural_geo = (
        want_neural_geo
        and server_ttt_memory is not None
        and getattr(server_ttt_memory, "risk_maps_4", None) is not None
        and np.asarray(server_ttt_memory.risk_maps_4).shape[:2] == (h, w)
    )
    if require_neural_geo:
        if not want_neural_geo:
            raise RuntimeError("V13_REQUIRE_GEODESIC_BELIEF=1 requires V13_NEURAL_GEODESIC_BELIEF=1")
        if not use_neural_geo:
            raise RuntimeError(
                "V13_REQUIRE_GEODESIC_BELIEF=1 but server_ttt_memory with risk_maps_4 is unavailable "
                "(set BLIND_SPOT_RISK_MEMORY=learned_soft_v2 or BLIND_SPOT_CORRECTION=learned_soft_v2)"
            )
        if server_global_map is None or np.asarray(server_global_map).shape != (h, w):
            raise RuntimeError(
                f"V13_REQUIRE_GEODESIC_BELIEF=1 requires delivered server_global_map with shape {(h, w)}"
            )
    if use_neural_geo:
        rmap = np.asarray(server_ttt_memory.risk_maps_4, dtype=np.float32) * seen[..., None]
        mech = {
            "transparent": rmap[..., 0],
            "negative": rmap[..., 1],
            "overhang": rmap[..., 2],
            "low": rmap[..., 3],
        }
        risk_source = "server_ttt_memory_posterior"
    else:
        mech = mechanism_layers(caches, seen)
        risk_source = "raw_mechanism_cache"

    # Optional coarse-grid delivered geodesic path tracing with automatic fine-grid (ds=1)
    # fallback for narrow doorways blocked by coarse downsampling. Under use_neural_geo=True,
    # pairs NEVER fall back to through-wall straight-line Bresenham.
    # pair_path_type codes: 2=delivered_geodesic_coarse, 1=delivered_geodesic_fine,
    # 0=unreachable_in_delivered_map (under geodesic) or straight_line_bresenham (when use_neural_geo=False).
    geo_pair_vals: Dict[Tuple[int, int], Tuple[float, float, float, float, float]] = {}
    geo_pair_gt_mech: Dict[Tuple[int, int], Tuple[bool, bool, bool, bool]] = {}
    geo_pair_gt_line: Dict[Tuple[int, int], Tuple[bool, bool]] = {}
    pair_path_type = np.zeros((n, mfr), dtype=np.uint8)
    geodesic_active = bool(
        use_neural_geo
        and server_global_map is not None
        and np.asarray(server_global_map).shape == (h, w)
    )
    if geodesic_active and n > 0 and mfr > 0:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra as _sp_dijkstra

        srv_arr = np.asarray(server_global_map)
        cost_fine_raw = (
            server_ttt_memory.expected_risk_cost_grid(seen)
            if hasattr(server_ttt_memory, "expected_risk_cost_grid")
            else None
        )
        if cost_fine_raw is None or cost_fine_raw.shape != (h, w):
            cost_fine_raw = np.ones((h, w), dtype=np.float32)
        cc_fine_raw = np.asarray(st.contact_capable, dtype=bool)
        lb_fine_raw = np.asarray(st.label)

        def _trace_geodesic_level(ds_lvl: int, target_pairs: List[Tuple[int, int]], code_val: int) -> None:
            if not target_pairs:
                return
            pad_h = (ds_lvl - (h % ds_lvl)) % ds_lvl
            pad_w = (ds_lvl - (w % ds_lvl)) % ds_lvl
            ch = (h + pad_h) // ds_lvl
            cw = (w + pad_w) // ds_lvl
            free_f = (srv_arr == 0)
            occ_f = (srv_arr > 0)
            cost_f = cost_fine_raw
            if pad_h or pad_w:
                free_f = np.pad(free_f, ((0, pad_h), (0, pad_w)), constant_values=False)
                occ_f = np.pad(occ_f, ((0, pad_h), (0, pad_w)), constant_values=True)
                cost_f = np.pad(cost_f, ((0, pad_h), (0, pad_w)), constant_values=1.0)
            if ds_lvl > 1:
                lvl_free = free_f.reshape(ch, ds_lvl, cw, ds_lvl).any(axis=(1, 3)) & (
                    ~occ_f.reshape(ch, ds_lvl, cw, ds_lvl).any(axis=(1, 3))
                )
                lvl_cost = cost_f.reshape(ch, ds_lvl, cw, ds_lvl).max(axis=(1, 3)).astype(np.float32)
            else:
                lvl_free = free_f
                lvl_cost = cost_f.astype(np.float32)
            n_free = int(lvl_free.sum())
            if n_free <= 0:
                return
            lvl_mech: Dict[str, np.ndarray] = {}
            for mname in MECHANISMS:
                arr_m = mech[mname]
                if pad_h or pad_w:
                    arr_m = np.pad(arr_m, ((0, pad_h), (0, pad_w)), constant_values=0.0)
                lvl_mech[mname] = arr_m.reshape(ch, ds_lvl, cw, ds_lvl).max(axis=(1, 3)).astype(np.float32) if ds_lvl > 1 else arr_m.astype(np.float32)
            seen_pad = np.pad(seen, ((0, pad_h), (0, pad_w)), constant_values=False) if (pad_h or pad_w) else seen
            lvl_seen = seen_pad.reshape(ch, ds_lvl, cw, ds_lvl).any(axis=(1, 3)).astype(np.float32) if ds_lvl > 1 else seen_pad.astype(np.float32)
            cc_p = np.pad(cc_fine_raw, ((0, pad_h), (0, pad_w)), constant_values=False) if (pad_h or pad_w) else cc_fine_raw
            lb_p = np.pad(lb_fine_raw, ((0, pad_h), (0, pad_w)), constant_values=0) if (pad_h or pad_w) else lb_fine_raw
            lvl_gt_contact = cc_p.reshape(ch, ds_lvl, cw, ds_lvl).any(axis=(1, 3)) if ds_lvl > 1 else cc_p
            lvl_gt_glass = (lb_p == 1).reshape(ch, ds_lvl, cw, ds_lvl).any(axis=(1, 3)) if ds_lvl > 1 else (lb_p == 1)
            lvl_gt_mech = {
                lid: ((cc_p & (lb_p == lid)).reshape(ch, ds_lvl, cw, ds_lvl).any(axis=(1, 3)) if ds_lvl > 1 else (cc_p & (lb_p == lid)))
                for lid in (1, 2, 3, 4)
            }

            node_id = np.full((ch, cw), -1, dtype=np.int32)
            node_id[lvl_free] = np.arange(n_free, dtype=np.int32)
            ny_of, nx_of = np.nonzero(lvl_free)
            cost_nodes = lvl_cost[lvl_free]
            src_l, dst_l, w_l = [], [], []
            for dy, dx, step_d in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.4142135), (1, -1, 1.4142135)):
                y0_s, y1_s = max(0, -dy), min(ch, ch - dy)
                x0_s, x1_s = max(0, -dx), min(cw, cw - dx)
                u = node_id[y0_s:y1_s, x0_s:x1_s]
                v = node_id[y0_s + dy:y1_s + dy, x0_s + dx:x1_s + dx]
                ok = (u >= 0) & (v >= 0)
                if dy != 0 and dx != 0:
                    # Prevent diagonal corner-cutting across thin walls
                    o1 = node_id[y0_s + dy:y1_s + dy, x0_s:x1_s]
                    o2 = node_id[y0_s:y1_s, x0_s + dx:x1_s + dx]
                    ok = ok & (o1 >= 0) & (o2 >= 0)
                if bool(ok.any()):
                    uu = u[ok]; vv = v[ok]
                    ew = (step_d * 0.5 * (cost_nodes[uu] + cost_nodes[vv])).astype(np.float32)
                    src_l.append(uu); dst_l.append(vv); w_l.append(ew)
                    src_l.append(vv); dst_l.append(uu); w_l.append(ew)
            if not src_l:
                return
            g_csr = csr_matrix(
                (np.concatenate(w_l), (np.concatenate(src_l), np.concatenate(dst_l))),
                shape=(n_free, n_free),
            )

            # Wall-safe fine-grid BFS snapping: never jump across occupied cells (occ_f)
            free_fine = (srv_arr == 0)
            occ_fine = (srv_arr > 0)
            max_snap_steps = 3 * ds_lvl + 1

            def _snap(gx: int, gy: int) -> int:
                fx0 = min(w - 1, max(0, int(gx)))
                fy0 = min(h - 1, max(0, int(gy)))
                if occ_fine[fy0, fx0]:
                    return -1
                if free_fine[fy0, fx0]:
                    cy0, cx0 = fy0 // ds_lvl, fx0 // ds_lvl
                    if 0 <= cy0 < ch and 0 <= cx0 < cw and node_id[cy0, cx0] >= 0:
                        return int(node_id[cy0, cx0])
                    seeds = [(fy0, fx0)]
                else:
                    # Unknown border cell (e.g. frontier edge): seed only from immediately adjacent free fine cells
                    seeds = []
                    for ddy in (-1, 0, 1):
                        for ddx in (-1, 0, 1):
                            if ddy == 0 and ddx == 0:
                                continue
                            ny, nx = fy0 + ddy, fx0 + ddx
                            if 0 <= ny < h and 0 <= nx < w and free_fine[ny, nx]:
                                if ddy != 0 and ddx != 0 and (occ_fine[fy0 + ddy, fx0] or occ_fine[fy0, fx0 + ddx]):
                                    continue
                                seeds.append((ny, nx))
                    if not seeds:
                        return -1

                visited = set(seeds)
                frontier_q = [(sy, sx, 0) for sy, sx in seeds]
                head = 0
                while head < len(frontier_q):
                    fy, fx, dist = frontier_q[head]
                    head += 1
                    cy, cx = fy // ds_lvl, fx // ds_lvl
                    if 0 <= cy < ch and 0 <= cx < cw and node_id[cy, cx] >= 0:
                        return int(node_id[cy, cx])
                    if dist >= max_snap_steps:
                        continue
                    for ddy, ddx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                        ny, nx = fy + ddy, fx + ddx
                        if not (0 <= ny < h and 0 <= nx < w):
                            continue
                        if (ny, nx) in visited or not free_fine[ny, nx]:
                            continue
                        if ddy != 0 and ddx != 0 and (not free_fine[fy + ddy, fx] or not free_fine[fy, fx + ddx]):
                            continue
                        visited.add((ny, nx))
                        frontier_q.append((ny, nx, dist + 1))
                return -1

            r_need = sorted({i for i, _ in target_pairs})
            f_need = sorted({j for _, j in target_pairs})
            r_nodes = {i: _snap(*w2g(float(robot_xy[i][0]), float(robot_xy[i][1]))) for i in r_need}
            f_nodes = {j: _snap(*w2g(float(frontier_xy[j][0]), float(frontier_xy[j][1]))) for j in f_need}
            valid_r_idx = [i for i in r_need if r_nodes[i] >= 0]
            if not valid_r_idx:
                return
            _, preds = _sp_dijkstra(
                g_csr, directed=False, indices=[r_nodes[i] for i in valid_r_idx], return_predecessors=True
            )
            pairs_by_r: Dict[int, List[int]] = {}
            for i, j in target_pairs:
                pairs_by_r.setdefault(i, []).append(j)
            for row_k, i in enumerate(valid_r_idx):
                rn = r_nodes[i]
                pred_row = preds[row_k]
                for j in pairs_by_r.get(i, ()):
                    fn = f_nodes.get(j, -1)
                    if fn < 0:
                        continue
                    if fn == rn:
                        arr_c = np.array([rn], dtype=np.int32)
                    else:
                        if pred_row[fn] < 0:
                            continue
                        chain = []
                        cur = fn
                        guard = n_free + 2
                        while cur >= 0 and guard > 0:
                            chain.append(cur)
                            if cur == rn:
                                break
                            cur = int(pred_row[cur])
                            guard -= 1
                        if not chain or chain[-1] != rn:
                            continue
                        arr_c = np.asarray(chain, dtype=np.int32)
                    cy_p = ny_of[arr_c]
                    cx_p = nx_of[arr_c]
                    geo_pair_vals[(i, j)] = (
                        float(lvl_mech["transparent"][cy_p, cx_p].max()),
                        float(lvl_mech["negative"][cy_p, cx_p].max()),
                        float(lvl_mech["overhang"][cy_p, cx_p].max()),
                        float(lvl_mech["low"][cy_p, cx_p].max()),
                        float(lvl_seen[cy_p, cx_p].mean()),
                    )
                    geo_pair_gt_mech[(i, j)] = (
                        bool(lvl_gt_mech[1][cy_p, cx_p].any()),
                        bool(lvl_gt_mech[2][cy_p, cx_p].any()),
                        bool(lvl_gt_mech[3][cy_p, cx_p].any()),
                        bool(lvl_gt_mech[4][cy_p, cx_p].any()),
                    )
                    geo_pair_gt_line[(i, j)] = (
                        bool(lvl_gt_contact[cy_p, cx_p].any()),
                        bool(lvl_gt_glass[cy_p, cx_p].any()),
                    )
                    pair_path_type[i, j] = np.uint8(code_val)

        ds = max(1, int(os.environ.get("V13_ALLOC_GEODESIC_DS", "2")))
        all_pairs = [(i, j) for i in range(n) for j in range(mfr)]
        _trace_geodesic_level(ds, all_pairs, code_val=(2 if ds > 1 else 1))
        if ds > 1:
            unresolved = [(i, j) for (i, j) in all_pairs if (i, j) not in geo_pair_vals]
            if unresolved:
                _trace_geodesic_level(1, unresolved, code_val=1)

    mpair = np.zeros((n, mfr, len(CAMERA_MECH_PAIR_FEATURES)), np.float32)
    maux = np.zeros((n, mfr, len(AUX_MECH_PAIR_TARGETS)), np.float32)
    lab_ids = (1, 2, 3, 4)       # transparent(glass), negative(drop), overhang, low
    straight_fallback_count = 0
    for i, rxy in enumerate(robot_xy):
        sx, sy = w2g(float(rxy[0]), float(rxy[1]))
        for j, fxy in enumerate(frontier_xy):
            fx, fy = w2g(float(fxy[0]), float(fxy[1]))
            cells = [(cx, cy) for cx, cy in bresenham(sx, sy, fx, fy) if 0 <= cx < w and 0 <= cy < h]
            ly_line = np.asarray([c[1] for c in cells], int)
            lx_line = np.asarray([c[0] for c in cells], int)
            dy, dx = disk_cache[j]
            if (i, j) in geo_pair_vals:
                mpair[i, j, 0:5] = geo_pair_vals[(i, j)]
            elif geodesic_active:
                # Under V13_NEURAL_GEODESIC_BELIEF=1, NEVER fall back to through-wall straight-line
                # Bresenham when a pair is unreachable even on fine ds=1 delivered free space.
                # Line features stay 0.0 and pair_path_type[i, j] == 0 records unreachability.
                aux[i, j, 0] = 0.0
                aux[i, j, 2] = 0.0
            elif ly_line.size > 0:
                straight_fallback_count += 1
                for k, mname in enumerate(MECHANISMS):
                    mpair[i, j, k] = mech[mname][ly_line, lx_line].max()
                mpair[i, j, 4] = seen[ly_line, lx_line].mean()
            if dy.size > 0:
                for k, mname in enumerate(MECHANISMS):
                    mpair[i, j, 5 + k] = mech[mname][dy, dx].max()
                mpair[i, j, 9] = seen[dy, dx].mean()
            if (i, j) in geo_pair_gt_mech:
                # Strictly align BOTH aux_blindspot_pair_mech AND aux_blindspot_pair line_contact/line_glass
                # to the exact same delivered geodesic path + target disk used by camera_mech_pair!
                g_mech = geo_pair_gt_mech[(i, j)]
                g_contact, g_glass = geo_pair_gt_line[(i, j)]
                aux[i, j, 0] = float(g_contact)
                aux[i, j, 2] = float(g_glass)
                disk_cc = st.contact_capable[dy, dx] if dy.size else np.zeros((0,), dtype=bool)
                disk_lb = st.label[dy, dx] if dy.size else np.zeros((0,), dtype=np.int32)
                for k, lid in enumerate(lab_ids):
                    disk_hit = bool((disk_cc & (disk_lb == lid)).any()) if dy.size else False
                    maux[i, j, k] = float(g_mech[k] or disk_hit)
            elif geodesic_active:
                # Unreachable in delivered map: only disk ground truth (no through-wall line)
                if dy.size:
                    cc = st.contact_capable[dy, dx]; lb = st.label[dy, dx]
                    for k, lid in enumerate(lab_ids):
                        maux[i, j, k] = float((cc & (lb == lid)).any())
            else:
                ay = np.concatenate([ly_line, dy]); ax = np.concatenate([lx_line, dx])
                if ay.size:
                    cc = st.contact_capable[ay, ax]; lb = st.label[ay, ax]
                    for k, lid in enumerate(lab_ids):
                        maux[i, j, k] = float((cc & (lb == lid)).any())
    q = lambda a: torch.as_tensor(np.clip(np.round(np.asarray(a) * 255.0), 0, 255).astype(np.uint8))
    coarse_cnt = int((pair_path_type == 2).sum())
    fine_cnt = int((pair_path_type == 1).sum())
    unreach_cnt = int((pair_path_type == 0).sum()) if geodesic_active else 0
    path_source = "delivered_geodesic" if geodesic_active else "straight_line_bresenham"
    return {
        "camera_mech_pair": torch.as_tensor(mpair, dtype=torch.float16),
        "camera_mech_pair_features": list(CAMERA_MECH_PAIR_FEATURES),
        "aux_blindspot_pair_mech": torch.as_tensor(maux, dtype=torch.uint8),
        "aux_blindspot_pair_mech_targets": list(AUX_MECH_PAIR_TARGETS),
        "camera_hazard_bev": q(bev),
        "camera_hazard_bev_channels": list(CAMERA_BEV_CHANNELS),
        "camera_hazard_pair": torch.as_tensor(pair, dtype=torch.float16),
        "camera_hazard_pair_features": list(CAMERA_PAIR_FEATURES),
        "aux_blindspot_label_bev": torch.as_tensor(st.label.astype(np.uint8)),
        "aux_blindspot_contact_bev": torch.as_tensor(st.contact_capable.astype(np.uint8)),
        "aux_blindspot_pair": torch.as_tensor(aux, dtype=torch.uint8),
        "aux_blindspot_pair_targets": list(AUX_PAIR_TARGETS),
        "camera_pair_path_type": torch.as_tensor(pair_path_type, dtype=torch.uint8),
        "camera_path_source": path_source,
        "camera_risk_source": risk_source,
        "camera_geodesic_pair_count": int(coarse_cnt + fine_cnt),
        "camera_geodesic_coarse_count": coarse_cnt,
        "camera_geodesic_fine_count": fine_cnt,
        "camera_geodesic_unreachable_count": unreach_cnt,
        "camera_straight_line_fallback_count": int(straight_fallback_count),
    }
