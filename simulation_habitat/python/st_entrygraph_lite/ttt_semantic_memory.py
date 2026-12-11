"""Team-Shared Fast-Weight Semantic Hazard Memory (WVN + TTT-Linear style).

Inspired by:
  - Wild Visual Navigation (Frey et al., ETH RSL, RSS 2023): online self-supervised
    traversability adaptation from real robot proprioception/contact projected back
    into the navigation costmap.
  - TTT-Linear (Sun et al., ICML 2024): lightweight fast-weight inner memory W_t
    updated online via closed-form elastic ridge regression (< 0.1 ms/step, zero backprop).

All robots in an episode share one TeamTTTSemanticMemory attached to BlindSpotStatic.
Only realized robot interactions (safe traversed cells -> y=0, real blind-spot
contacts -> y=1) update W_t; zero ground-truth / oracle leakage.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Tuple
import numpy as np


class TeamTTTSemanticMemory:
    FEATURE_DIM = 12

    def __init__(
        self,
        segformer_cache: Dict[str, Any],
        shape: Tuple[int, int],
        *,
        prior_lambda: float = 8.0,
        pos_weight: float = 3.0,
        safe_weight: float = 0.25,
        threshold: float = 0.45,
        unmark_margin: float = 0.05,
        min_pixels: float = 5.0,
    ) -> None:
        h, w = int(shape[0]), int(shape[1])
        prob = np.asarray(segformer_cache["mean_prob"], dtype=np.float32)
        count = np.asarray(segformer_cache["pixel_count"], dtype=np.float32)
        raw_names = segformer_cache["ontology_names"]
        if isinstance(raw_names, np.ndarray) and raw_names.ndim == 0:
            import json
            names = list(json.loads(str(raw_names.item())))
        else:
            names = [str(x) for x in list(raw_names)]

        if prob.shape[1:] != (h, w):
            raise ValueError(f"segformer cache shape {prob.shape[1:]} != map shape {(h, w)}")

        def _cls(cname: str) -> np.ndarray:
            if cname in names:
                return prob[names.index(cname)]
            return np.zeros((h, w), dtype=np.float32)

        geo_drop = np.asarray(segformer_cache.get("geo_drop_count", np.zeros((h, w))), dtype=np.float32)
        geo_top = np.asarray(segformer_cache.get("geo_top_count", np.zeros((h, w))), dtype=np.float32)
        geo_low = np.asarray(segformer_cache.get("geo_low_count", np.zeros((h, w))), dtype=np.float32)

        # Build compact [H, W, 12] visual-geometric feature map once per scene
        feats = np.zeros((h, w, self.FEATURE_DIM), dtype=np.float32)
        feats[..., 0] = _cls("window_glass_mirror")
        feats[..., 1] = _cls("stairs_railing")
        feats[..., 2] = _cls("table_counter")
        feats[..., 3] = _cls("bed_bedding")
        feats[..., 4] = _cls("seating")
        feats[..., 5] = _cls("storage_shelf")
        feats[..., 6] = _cls("floor_ground")
        feats[..., 7] = np.minimum(np.log1p(np.maximum(geo_drop, 0.0)) / 6.0, 1.0)
        feats[..., 8] = np.minimum(np.log1p(np.maximum(geo_top, 0.0)) / 6.0, 1.0)
        feats[..., 9] = np.minimum(np.log1p(np.maximum(geo_low, 0.0)) / 6.0, 1.0)
        feats[..., 10] = np.minimum(np.maximum(count, 0.0) / 20.0, 1.0)
        feats[..., 11] = 1.0  # bias

        self.feats = feats
        self.valid = (
            (count >= float(min_pixels))
            | (geo_drop >= 2.0)
            | (geo_top >= 3.0)
            | (geo_low >= 2.0)
        )
        self.shape = (h, w)

        # Physics-grounded elastic prior W_0 (safe at t=0, high recall on real blind spots)
        self.w0 = np.array(
            [1.60, 1.60, 1.30, 0.85, 0.65, 0.75, -0.55, 1.80, 1.30, 1.50, 0.0, -0.25],
            dtype=np.float64,
        )
        self.prior_lambda = float(prior_lambda)
        self.pos_weight = float(pos_weight)
        self.safe_weight = float(safe_weight)
        self.threshold = float(threshold)
        self.unmark_margin = float(unmark_margin)

        self.A = np.eye(self.FEATURE_DIM, dtype=np.float64) * self.prior_lambda
        self.b = self.prior_lambda * self.w0.copy()
        self.w = self.w0.copy()
        self.version = 0
        self.n_safe_updates = 0
        self.n_contact_updates = 0
        self.applied_contact_ids: set = set()
        self._score_map: np.ndarray = np.zeros((h, w), dtype=np.float32)
        self._mark_map: np.ndarray = np.zeros((h, w), dtype=bool)
        self._recompute_maps()

    _SHARED_IMMUTABLE_ATTRS = frozenset({
        "feats", "valid", "shape", "w0", "W0", "D", "B_safe", "W_pos",
        "decay", "b_safe", "w_pos", "taus", "_raw_geo_drop",
        "_coarse_cx", "_coarse_cy",
    })

    def clone(self) -> "TeamTTTSemanticMemory":
        """Lightweight per-robot / per-server copy sharing immutable scene features."""
        import copy as _copy
        obj = type(self).__new__(type(self))
        for k, v in self.__dict__.items():
            if k in self._SHARED_IMMUTABLE_ATTRS:
                obj.__dict__[k] = v
            elif isinstance(v, np.ndarray):
                obj.__dict__[k] = v.copy()
            elif isinstance(v, set):
                obj.__dict__[k] = set(v)
            elif isinstance(v, list):
                obj.__dict__[k] = _copy.deepcopy(v)
            else:
                obj.__dict__[k] = v
        return obj

    def snapshot_state(self) -> Dict[str, Any]:
        import copy as _copy
        snap: Dict[str, Any] = {}
        for k, v in self.__dict__.items():
            if k in self._SHARED_IMMUTABLE_ATTRS:
                continue
            if isinstance(v, np.ndarray):
                snap[k] = v.copy()
            elif isinstance(v, set):
                snap[k] = set(v)
            elif isinstance(v, list):
                snap[k] = _copy.deepcopy(v)
            else:
                snap[k] = v
        return snap

    def restore_state(self, snap: Dict[str, Any]) -> None:
        import copy as _copy
        for k, v in snap.items():
            if isinstance(v, np.ndarray):
                self.__dict__[k] = v.copy()
            elif isinstance(v, set):
                self.__dict__[k] = set(v)
            elif isinstance(v, list):
                self.__dict__[k] = _copy.deepcopy(v)
            else:
                self.__dict__[k] = v

    def apply_contact_event(
        self,
        event_id: Any,
        contact_xy: Tuple[int, int],
        camera_seen: Optional[np.ndarray],
        *,
        correction: Optional[str] = None,
        mech_col: Optional[int] = None,
        feature_vec: Optional[Iterable[float]] = None,
    ) -> int:
        """Idempotently apply a delivered contact event (never propagates the same event twice)."""
        import os as _os
        if getattr(self, "prior_only", False) or _os.environ.get("LEARNED_SOFT_V2_PRIOR_ONLY", "0") == "1":
            return 0
        if event_id in self.applied_contact_ids:
            return 0
        self.applied_contact_ids.add(event_id)
        cx, cy = int(contact_xy[0]), int(contact_xy[1])
        h, w = self.shape
        added = 0
        if 0 <= cx < w and 0 <= cy < h:
            if hasattr(self, "propagate_contact_region"):
                added = int(self.propagate_contact_region((cx, cy), camera_seen))
            elif camera_seen is not None and bool(camera_seen[cy, cx]):
                added = int(self.observe_contact((cx, cy)))
        if (
            getattr(self, "bayes_intervention", False)
            and mech_col is not None
            and feature_vec is not None
            and hasattr(self, "register_contact_signature")
        ):
            if self.register_contact_signature(int(mech_col), feature_vec):
                added += 1
        return added

    def _recompute_maps(self) -> None:
        scores = np.tensordot(self.feats, self.w.astype(np.float32), axes=([-1], [0]))
        self._score_map = scores
        self._mark_map = self.valid & (scores >= self.threshold)

    def _solve_and_refresh(self) -> None:
        try:
            self.w = np.linalg.solve(self.A, self.b)
        except np.linalg.LinAlgError:
            self.w = np.linalg.lstsq(self.A, self.b, rcond=None)[0]
        self.version += 1
        self._recompute_maps()

    def observe_safe(self, cells: Iterable[Tuple[int, int]], max_cells: int = 12) -> int:
        h, w = self.shape
        pts = []
        for cx, cy in cells:
            if 0 <= cx < w and 0 <= cy < h and self.valid[cy, cx]:
                pts.append((cy, cx))
        if not pts:
            return 0
        if len(pts) > max_cells:
            idx = np.linspace(0, len(pts) - 1, max_cells, dtype=int)
            pts = [pts[i] for i in idx]
        ys = np.array([p[0] for p in pts], dtype=np.intp)
        xs = np.array([p[1] for p in pts], dtype=np.intp)
        X = self.feats[ys, xs].astype(np.float64)
        self.A += self.safe_weight * (X.T @ X)
        # y = 0 -> b unchanged
        self.n_safe_updates += len(pts)
        self._solve_and_refresh()
        return len(pts)

    def observe_contact(self, contact_xy: Tuple[int, int], radius: int = 1) -> int:
        cx, cy = int(contact_xy[0]), int(contact_xy[1])
        h, w = self.shape
        pts = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                ny, nx = cy + dy, cx + dx
                if 0 <= nx < w and 0 <= ny < h and self.valid[ny, nx]:
                    pts.append((ny, nx))
        if not pts:
            return 0
        ys = np.array([p[0] for p in pts], dtype=np.intp)
        xs = np.array([p[1] for p in pts], dtype=np.intp)
        X = self.feats[ys, xs].astype(np.float64)
        self.A += self.pos_weight * (X.T @ X)
        self.b += self.pos_weight * X.sum(axis=0)
        self.n_contact_updates += len(pts)
        self._solve_and_refresh()
        return len(pts)

    def is_marked(self, cx: int, cy: int) -> bool:
        return bool(self._mark_map[cy, cx])

    def is_brake_marked(self, cx: int, cy: int) -> bool:
        bmap = getattr(self, "_brake_map", None)
        if bmap is not None:
            return bool(bmap[cy, cx])
        return self.is_marked(cx, cy)

    def is_contact_propagated(self, cx: int, cy: int) -> bool:
        prop = getattr(self, "propagated_all", None)
        return bool(prop is not None and prop[cy, cx])

    def is_fatal_contact_propagated(self, cx: int, cy: int) -> bool:
        pf = getattr(self, "propagated_fatal", None)
        pd = getattr(self, "propagated_drop", None)
        return bool((pf is not None and pf[cy, cx]) or (pd is not None and pd[cy, cx]))

    def is_geometric_cliff(self, cx: int, cy: int) -> bool:
        gd = getattr(self, "_raw_geo_drop", None)
        return bool(gd is not None and float(gd[cy, cx]) >= 2.0)

    def expected_risk_cost_grid(self, camera_seen: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Unified Bayesian expected traversal cost field c(x) >= 1.0 on camera-seen cells.

        Shared identically by single-robot Soft-Cost A* and central geodesic Dijkstra risk
        integration / neural pair belief features (eliminating duplicate local vs global rules):
            c(x) = 1 + sum_m lambda_m P(h_m(x)=1 | H_t) + lambda_prop I_prop(x) + lambda_fatal I_fatal(x).
        """
        rmap = getattr(self, "risk_maps_4", None)
        if rmap is None or camera_seen is None:
            return None
        seen = np.asarray(camera_seen, dtype=bool)
        if not bool(seen.any()):
            return None
        extra = (
            10.0 * rmap[..., 0]
            + 20.0 * rmap[..., 1]
            + 4.0 * rmap[..., 2]
            + 2.0 * rmap[..., 3]
        )
        prop_all = getattr(self, "propagated_all", None)
        if prop_all is not None:
            extra = extra + 8.0 * prop_all.astype(np.float32)
        prop_fatal = getattr(self, "propagated_fatal", None)
        if prop_fatal is not None:
            extra = extra + 16.0 * prop_fatal.astype(np.float32)
        prop_drop = getattr(self, "propagated_drop", None)
        if prop_drop is not None:
            extra = extra + 20.0 * prop_drop.astype(np.float32)
        return (1.0 + np.where(seen, extra, 0.0)).astype(np.float32)

    def soft_cost_grid(self, camera_seen: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Return continuous cell traversal cost multiplier (>= 1.0) on camera-seen cells."""
        return self.expected_risk_cost_grid(camera_seen)

    def should_unmark(self, cx: int, cy: int) -> bool:
        return bool((not self.valid[cy, cx]) or (self._score_map[cy, cx] < (self.threshold - self.unmark_margin)))

    @property
    def mark_map(self) -> np.ndarray:
        return self._mark_map


class TeamGDNv2SemanticMemory(TeamTTTSemanticMemory):
    """Gated DeltaNet-2 (GDNv2, NVlabs 2026) style decoupled erase/write fast-weight memory.

    Fixes 3 limitations of plain ridge/TTT-Linear:
      1) Channel-wise decay D_t prevents late-episode ossification across rooms
         (slow decay on physical depth geometry, faster decay on appearance semantics).
      2) Decoupled channel-wise erase gate b_t (safe traversals selectively erase
         false-positive appearance channels without erasing fatal geo_drop memory).
      3) Decoupled channel-wise write gate w_t (real contacts write sharply into active
         blind-spot channels even late in the episode).
    """

    def __init__(self, segformer_cache: Dict[str, Any], shape: Tuple[int, int], **kwargs: Any) -> None:
        super().__init__(segformer_cache, shape, **kwargs)
        # Channel order:
        # [0:glass, 1:stairs, 2:table, 3:bed, 4:seating, 5:shelf, 6:floor,
        #  7:geo_drop, 8:geo_top, 9:geo_low, 10:pix_cnt, 11:bias]
        self.decay = np.array(
            [0.95, 0.96, 0.93, 0.93, 0.93, 0.93, 0.94, 0.995, 0.985, 0.990, 0.95, 0.97],
            dtype=np.float64,
        )
        # Erase gate on safe traversal (y=0): strong on noisy furniture, near-zero on fatal geo_drop
        self.b_safe = np.array(
            [0.10, 0.08, 0.22, 0.22, 0.22, 0.22, 0.12, 0.01, 0.10, 0.08, 0.02, 0.06],
            dtype=np.float64,
        )
        # Write gate on real blind-spot contact (y=1): strong plasticity on hazard channels
        self.w_pos = np.array(
            [0.55, 0.55, 0.38, 0.35, 0.35, 0.35, 0.08, 0.60, 0.42, 0.55, 0.05, 0.12],
            dtype=np.float64,
        )
        self.delta_s = np.zeros(self.FEATURE_DIM, dtype=np.float64)

    def _apply_delta(self) -> None:
        np.clip(self.delta_s, -1.5, 2.0, out=self.delta_s)
        self.w = self.w0 + self.delta_s
        self.version += 1
        self._recompute_maps()

    def observe_safe(self, cells: Iterable[Tuple[int, int]], max_cells: int = 12) -> int:
        h, w = self.shape
        pts = []
        for cx, cy in cells:
            if 0 <= cx < w and 0 <= cy < h and self.valid[cy, cx]:
                pts.append((cy, cx))
        if not pts:
            return 0
        if len(pts) > max_cells:
            idx = np.linspace(0, len(pts) - 1, max_cells, dtype=int)
            pts = [pts[i] for i in idx]
        ys = np.array([p[0] for p in pts], dtype=np.intp)
        xs = np.array([p[1] for p in pts], dtype=np.intp)
        X = self.feats[ys, xs].astype(np.float64)
        # Channel-wise decay
        self.delta_s *= self.decay
        # Surprise-gated decoupled erase on false-positive cells
        preds = X @ (self.w0 + self.delta_s)
        fp_mask = preds > 0.25
        if np.any(fp_mask):
            Xf = X[fp_mask]
            pf = preds[fp_mask]
            norms = np.linalg.norm(Xf, axis=1, keepdims=True) + 1e-6
            K = Xf / norms
            # Average decoupled erase step across surprised safe cells
            erase_vec = np.mean((pf[:, None]) * (K * self.b_safe[None, :]), axis=0)
            self.delta_s -= erase_vec
        self.n_safe_updates += len(pts)
        self._apply_delta()
        return len(pts)

    def observe_contact(self, contact_xy: Tuple[int, int], radius: int = 1) -> int:
        cx, cy = int(contact_xy[0]), int(contact_xy[1])
        h, w = self.shape
        pts = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                ny, nx = cy + dy, cx + dx
                if 0 <= nx < w and 0 <= ny < h and self.valid[ny, nx]:
                    pts.append((ny, nx))
        if not pts:
            return 0
        ys = np.array([p[0] for p in pts], dtype=np.intp)
        xs = np.array([p[1] for p in pts], dtype=np.intp)
        X = self.feats[ys, xs].astype(np.float64)
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
        K = X / norms
        preds = X @ (self.w0 + self.delta_s)
        err = np.maximum(0.0, 1.0 - preds)
        # Decoupled high-plasticity write on real blind-spot contact
        write_vec = np.mean((err[:, None]) * (K * self.w_pos[None, :]), axis=0)
        self.delta_s = self.delta_s * self.decay + write_vec
        self.n_contact_updates += len(pts)
        self._apply_delta()
        return len(pts)


class TeamGDNv2MatrixMemory(TeamTTTSemanticMemory):
    """Full Matrix-State GDNv2 Semantic Hazard Memory: S_t in R^{12 x 4}.

    4 decoupled columns: [0: glass, 1: drop (fatal), 2: overhang, 3: low].
    Features:
      - Independent channel-wise decay D[:, c], erase gate B[:, c], write gate W[:, c].
      - Contact-label-specific decoupled write (only updates matching mechanism column(s)).
      - Exposes 3-tier hierarchical avoidance masks (mark_all, mark_fatal, mark_drop_only)
        so Pass 2 unblocks furniture doorways while STILL protecting against fatal stairs/glass.
      - Exposes score_penalty_matrix() for high-level v12d frontier score feedback (< 0.15 ms).
    """

    MECH_IDX = {"glass": 0, "transparent": 0, "drop": 1, "negative": 1, "overhang": 2, "low": 3}

    def __init__(self, segformer_cache: Dict[str, Any], shape: Tuple[int, int], **kwargs: Any) -> None:
        super().__init__(segformer_cache, shape, **kwargs)
        # 12 features x 4 mechanism columns: [glass, drop, overhang, low]
        # Feats: [0:glass, 1:stairs, 2:table, 3:bed, 4:seating, 5:shelf, 6:floor,
        #         7:geo_drop, 8:geo_top, 9:geo_low, 10:pix_cnt, 11:bias]
        self.W0 = np.zeros((self.FEATURE_DIM, 4), dtype=np.float64)
        # Precision-calibrated prior (high precision on free space; avoids blanket vision_stop)
        # col 0: glass
        self.W0[:, 0] = [1.65, 0.05, 0.00, 0.00, 0.00, 0.00, -0.55, 0.00, 0.00, 0.00, 0.0, -0.45]
        # col 1: drop (fatal downward stairs)
        self.W0[:, 1] = [0.00, 1.55, 0.00, 0.00, 0.00, 0.00, -0.50, 1.85, 0.00, 0.05, 0.0, -0.45]
        # col 2: overhang (tables, beds, seating, shelves, geo_top)
        self.W0[:, 2] = [0.00, 0.00, 1.35, 0.80, 0.60, 0.75, -0.60, 0.00, 1.45, 0.05, 0.0, -0.45]
        # col 3: low (<= 0.22m obstacles)
        self.W0[:, 3] = [0.00, 0.00, 0.10, 0.05, 0.20, 0.10, -0.55, 0.00, 0.05, 1.85, 0.0, -0.45]

        # Per-column channel-wise decay D[:, c]
        self.D = np.full((self.FEATURE_DIM, 4), 0.94, dtype=np.float64)
        self.D[:, 1] = 0.985        # fatal drop column decays slowly
        self.D[7, 1] = 0.996        # geo_drop almost never forgotten
        self.D[8, 2] = 0.985        # geo_top slow decay
        self.D[9, 3] = 0.990        # geo_low slow decay

        # Decoupled erase gate B_safe[:, c] (safe traversal y=0)
        self.B_safe = np.full((self.FEATURE_DIM, 4), 0.14, dtype=np.float64)
        self.B_safe[:, 0] = 0.10    # glass: moderate erase
        self.B_safe[:, 1] = 0.04    # drop: very conservative erase
        self.B_safe[7, 1] = 0.005   # geo_drop: near-zero erase (never forget stairs!)
        self.B_safe[:, 2] = 0.25    # overhang: fast erase on doorway false positives
        self.B_safe[:, 3] = 0.16    # low: moderate erase

        # Decoupled write gate W_pos[:, c] (real physical contact y=1)
        self.W_pos = np.full((self.FEATURE_DIM, 4), 0.35, dtype=np.float64)
        self.W_pos[:, 0] = 0.55
        self.W_pos[:, 1] = 0.65     # fatal drop: strongest immediate write
        self.W_pos[:, 2] = 0.38
        self.W_pos[:, 3] = 0.55
        self.W_pos[6, :] = 0.05     # don't corrupt floor weight on contact
        self.W_pos[11, :] = 0.10

        self.taus = np.array([0.55, 0.50, 0.60, 0.55], dtype=np.float32)
        self.delta_S = np.zeros((self.FEATURE_DIM, 4), dtype=np.float64)
        self.S = self.W0.copy()
        self.score_maps_4 = np.zeros((self.shape[0], self.shape[1], 4), dtype=np.float32)
        self.risk_maps_4 = np.zeros((self.shape[0], self.shape[1], 4), dtype=np.float32)
        self.mark_drop_only = np.zeros(self.shape, dtype=bool)
        self.mark_fatal = np.zeros(self.shape, dtype=bool)
        self._recompute_maps()

    def _recompute_maps(self) -> None:
        if not hasattr(self, "S"):
            super()._recompute_maps()
            return
        scores4 = np.tensordot(self.feats, self.S.astype(np.float32), axes=([-1], [0]))
        self.score_maps_4 = scores4
        # Smooth [0, 1] risk per mechanism for high-level frontier scoring
        self.risk_maps_4 = np.clip(scores4, 0.0, 1.0) * self.valid[..., None]
        m_glass = self.valid & (scores4[..., 0] >= self.taus[0])
        m_drop = self.valid & (scores4[..., 1] >= self.taus[1])
        m_over = self.valid & (scores4[..., 2] >= self.taus[2])
        m_low = self.valid & (scores4[..., 3] >= self.taus[3])
        self.mark_drop_only = m_drop
        self.mark_fatal = m_drop | m_glass
        self._mark_map = m_drop | m_glass | m_over | m_low
        self._score_map = scores4.max(axis=-1)

    def _apply_delta_S(self) -> None:
        np.clip(self.delta_S, -1.4, 2.0, out=self.delta_S)
        self.S = self.W0 + self.delta_S
        self.version += 1
        self._recompute_maps()

    def observe_safe(self, cells: Iterable[Tuple[int, int]], max_cells: int = 12) -> int:
        h, w = self.shape
        pts = [(cy, cx) for cx, cy in cells if 0 <= cx < w and 0 <= cy < h and self.valid[cy, cx]]
        if not pts:
            return 0
        if len(pts) > max_cells:
            idx = np.linspace(0, len(pts) - 1, max_cells, dtype=int)
            pts = [pts[i] for i in idx]
        ys = np.array([p[0] for p in pts], dtype=np.intp)
        xs = np.array([p[1] for p in pts], dtype=np.intp)
        X = self.feats[ys, xs].astype(np.float64)
        self.delta_S *= self.D
        preds = X @ self.S  # [K, 4]
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
        K = X / norms
        for c in range(4):
            fp = preds[:, c] > 0.25
            if np.any(fp):
                erase_c = np.mean((preds[fp, c:c+1]) * (K[fp] * self.B_safe[None, :, c]), axis=0)
                self.delta_S[:, c] -= erase_c
        self.n_safe_updates += len(pts)
        self._apply_delta_S()
        return len(pts)

    def observe_contact(self, contact_xy: Tuple[int, int], radius: int = 1, contact_label: Optional[str] = None) -> int:
        if contact_label == "vision_stop":
            return 0
        cx, cy = int(contact_xy[0]), int(contact_xy[1])
        h, w = self.shape
        pts = [
            (cy + dy, cx + dx)
            for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if 0 <= cx + dx < w and 0 <= cy + dy < h and self.valid[cy + dy, cx + dx]
        ]
        if not pts:
            return 0
        ys = np.array([p[0] for p in pts], dtype=np.intp)
        xs = np.array([p[1] for p in pts], dtype=np.intp)
        X = self.feats[ys, xs].astype(np.float64)
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
        K = X / norms
        preds = X @ self.S  # [K, 4]
        self.delta_S *= self.D
        if contact_label in self.MECH_IDX:
            cols = [self.MECH_IDX[contact_label]]
        else:
            # Fallback: update column with highest feature response
            cols = [int(np.argmax(preds.mean(axis=0)))]
        for c in cols:
            err = np.maximum(0.0, 1.0 - preds[:, c])
            write_c = np.mean((err[:, None]) * (K * self.W_pos[None, :, c]), axis=0)
            self.delta_S[:, c] += write_c
        self.n_contact_updates += len(pts)
        self._apply_delta_S()
        return len(pts)

    def score_penalty_matrix(
        self,
        env: Any,
        robot_names: Iterable[str],
        frontier_xys: Iterable[Tuple[float, float]],
    ) -> Optional[np.ndarray]:
        """Compute [N, M] high-level score penalty from online-updated 4-col GDNv2 risk memory."""
        f_list = list(frontier_xys)
        r_list = list(robot_names)
        if not f_list or not r_list:
            return None
        lite_envs = list(getattr(env, "_lite_envs", []) or [])
        if not lite_envs:
            return None
        # Team-union camera_seen mask
        h, w = self.shape
        team_seen = np.zeros((h, w), dtype=bool)
        for le in lite_envs:
            bs = getattr(le, "_blind_spots", None)
            if bs is not None and bs.camera_seen is not None:
                team_seen |= bs.camera_seen
        if not bool(team_seen.any()):
            return None
        seen_risk = self.risk_maps_4 * team_seen[..., None]
        w2g = lite_envs[0]._state.world_to_grid
        n_r, n_f = len(r_list), len(f_list)
        pen = np.zeros((n_r, n_f), dtype=np.float32)
        # Pre-convert frontier grid coords
        f_gx = np.empty(n_f, dtype=np.float32)
        f_gy = np.empty(n_f, dtype=np.float32)
        for j, (fx, fy) in enumerate(f_list):
            gx, gy = w2g(float(fx), float(fy))
            f_gx[j] = float(gx)
            f_gy[j] = float(gy)
        t_lin = np.linspace(0.1, 1.0, 14, dtype=np.float32)[None, :]  # [1, 14]
        for i, le in enumerate(lite_envs[:n_r]):
            rx, ry = w2g(float(le._pose[0]), float(le._pose[1]))
            # Sample 14 points along straight line from robot i to all M frontiers at once: [M, 14]
            xs = np.clip(np.rint(rx + (f_gx[:, None] - rx) * t_lin).astype(np.intp), 0, w - 1)
            ys = np.clip(np.rint(ry + (f_gy[:, None] - ry) * t_lin).astype(np.intp), 0, h - 1)
            r_line = seen_risk[ys, xs]  # [M, 14, 4]
            max_drop = r_line[..., 1].max(axis=1)
            max_glass = r_line[..., 0].max(axis=1)
            mean_over = r_line[..., 2].mean(axis=1)
            mean_low = r_line[..., 3].mean(axis=1)
            # Soft score penalty: strongly discourage routing across known fatal drops & glass
            pen[i] = 0.42 * max_drop + 0.20 * max_glass + 0.08 * mean_over + 0.08 * mean_low
        return pen

    def score_penalty_matrix_delivered(
        self,
        env: Any,
        robot_names: Iterable[str],
        frontiers: Iterable[Any],
    ) -> Optional[np.ndarray]:
        """Causal delivered-snapshot [N, M] dimensionless risk matrix in [0, 1].

        Reads ONLY server-delivered camera_seen, server-delivered robot poses, and
        this server SPCR memory instance (never live robot local state).
        Accepts either frontier objects with `.centroid.{x,y}` or `(x, y)` tuples.
        """
        r_list = list(robot_names)
        f_raw = list(frontiers)
        if not r_list or not f_raw:
            return None
        visual_env = getattr(env, "visual_env", env)
        lite_envs = list(getattr(visual_env, "_lite_envs", ()) or ())
        if not lite_envs:
            return None
        team_seen = env.get_delivered_camera_seen() if hasattr(env, "get_delivered_camera_seen") else None
        if team_seen is None or not bool(np.asarray(team_seen).any()):
            return None
        h, w = self.shape
        seen_mask = np.asarray(team_seen, dtype=bool)
        if seen_mask.shape != (h, w):
            return None
        seen_risk = self.risk_maps_4 * seen_mask[..., None]
        w2g = lite_envs[0]._state.world_to_grid
        n_r, n_f = len(r_list), len(f_raw)
        pen = np.zeros((n_r, n_f), dtype=np.float32)
        f_gx = np.empty(n_f, dtype=np.float32)
        f_gy = np.empty(n_f, dtype=np.float32)
        for j, item in enumerate(f_raw):
            if hasattr(item, "centroid"):
                fx, fy = float(item.centroid.x), float(item.centroid.y)
            else:
                fx, fy = float(item[0]), float(item[1])
            gx, gy = w2g(fx, fy)
            f_gx[j] = float(gx)
            f_gy[j] = float(gy)
        t_lin = np.linspace(0.1, 1.0, 14, dtype=np.float32)[None, :]
        import os as _os
        use_geodesic = _os.environ.get("V13_ALLOC_GEODESIC", "0") == "1"
        srv_map = getattr(env, "server_global_map", None) if use_geodesic else None

        coarse_free = None
        coarse_risk = None
        ds = max(1, int(_os.environ.get("V13_ALLOC_GEODESIC_DS", "2")))
        ch = cw = 0
        node_id_grid = None
        risk_nodes = None
        csr_graph = None
        if (
            use_geodesic
            and srv_map is not None
            and np.asarray(srv_map).shape == (h, w)
        ):
            srv_arr = np.asarray(srv_map)
            pad_h = (ds - (h % ds)) % ds
            pad_w = (ds - (w % ds)) % ds
            ch = (h + pad_h) // ds
            cw = (w + pad_w) // ds
            free_fine = (srv_arr == 0)
            occ_fine = (srv_arr > 0)
            # Unified Bayesian expected risk field normalized to [0, 1] (same equation as Soft-Cost A*)
            cost_fine = self.expected_risk_cost_grid(seen_mask)
            if cost_fine is not None and cost_fine.shape == (h, w):
                risk_fine = np.clip((cost_fine - 1.0) / 36.0, 0.0, 1.0).astype(np.float32)
            else:
                risk_fine = np.zeros((h, w), dtype=np.float32)
            if pad_h or pad_w:
                free_fine = np.pad(free_fine, ((0, pad_h), (0, pad_w)), constant_values=False)
                occ_fine = np.pad(occ_fine, ((0, pad_h), (0, pad_w)), constant_values=True)
                risk_fine = np.pad(risk_fine, ((0, pad_h), (0, pad_w)), constant_values=0.0)
            # Wall-safe coarse traversability: block has free space and NO occupied wall cell
            coarse_free = free_fine.reshape(ch, ds, cw, ds).any(axis=(1, 3)) & (
                ~occ_fine.reshape(ch, ds, cw, ds).any(axis=(1, 3))
            )
            coarse_risk = risk_fine.reshape(ch, ds, cw, ds).max(axis=(1, 3))

            # Build sparse C-Dijkstra graph over all free coarse cells in one vectorized pass
            n_free = int(coarse_free.sum())
            if n_free > 0:
                from scipy.sparse import csr_matrix
                from scipy.sparse.csgraph import dijkstra as _sp_dijkstra

                node_id_grid = np.full((ch, cw), -1, dtype=np.int32)
                fy_idx, fx_idx = np.nonzero(coarse_free)
                node_id_grid[fy_idx, fx_idx] = np.arange(n_free, dtype=np.int32)
                risk_nodes = coarse_risk[fy_idx, fx_idx].astype(np.float32)

                rows_l, cols_l, wts_l = [], [], []
                alpha_geo = 8.0
                for dy, dx, step_len in (
                    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                    (-1, -1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (1, 1, 1.4142),
                ):
                    ny = fy_idx + dy
                    nx = fx_idx + dx
                    ib = (ny >= 0) & (ny < ch) & (nx >= 0) & (nx < cw)
                    u_ids = np.arange(n_free, dtype=np.int32)[ib]
                    v_ids = node_id_grid[ny[ib], nx[ib]]
                    ok = v_ids >= 0
                    if bool(ok.any()):
                        u_ok = u_ids[ok]
                        v_ok = v_ids[ok]
                        rows_l.append(u_ok)
                        cols_l.append(v_ok)
                        wts_l.append((step_len * (1.0 + alpha_geo * risk_nodes[v_ok])).astype(np.float32))
                if rows_l:
                    csr_graph = csr_matrix(
                        (np.concatenate(wts_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                        shape=(n_free, n_free),
                    )

        def _snap_coarse_node(cx0: int, cy0: int, max_rad: int = 3) -> int:
            if node_id_grid is None:
                return -1
            cx0 = max(0, min(cw - 1, cx0))
            cy0 = max(0, min(ch - 1, cy0))
            nid = int(node_id_grid[cy0, cx0])
            if nid >= 0:
                return nid
            for rad in range(1, max_rad + 1):
                for oy in range(-rad, rad + 1):
                    ny = cy0 + oy
                    if not (0 <= ny < ch):
                        continue
                    for ox in range(-rad, rad + 1):
                        if max(abs(ox), abs(oy)) != rad:
                            continue
                        nx = cx0 + ox
                        if 0 <= nx < cw:
                            cand = int(node_id_grid[ny, nx])
                            if cand >= 0:
                                return cand
            return -1

        r_poses_grid: List[Tuple[float, float]] = []
        r_nodes: List[int] = []
        for rname in r_list:
            if hasattr(env, "get_central_robot_pose"):
                rpose = env.get_central_robot_pose(rname)
            else:
                rpose = env.robot_positions_dict[rname]
            rx, ry = w2g(float(rpose[0]), float(rpose[1]))
            r_poses_grid.append((float(rx), float(ry)))
            r_nodes.append(_snap_coarse_node(int(rx) // ds, int(ry) // ds, max_rad=3) if csr_graph is not None else -1)

        pred_all = None
        dist_all = None
        valid_r_indices = [idx for idx, nid in enumerate(r_nodes) if nid >= 0]
        if csr_graph is not None and valid_r_indices:
            from scipy.sparse.csgraph import dijkstra as _sp_dijkstra
            src_nodes = [r_nodes[idx] for idx in valid_r_indices]
            dist_sub, pred_sub = _sp_dijkstra(
                csr_graph, directed=True, indices=src_nodes, return_predecessors=True
            )
            dist_all = {idx: dist_sub[k] for k, idx in enumerate(valid_r_indices)}
            pred_all = {idx: pred_sub[k] for k, idx in enumerate(valid_r_indices)}

        f_nodes = [
            _snap_coarse_node(int(f_gx[j]) // ds, int(f_gy[j]) // ds, max_rad=3) if csr_graph is not None else -1
            for j in range(n_f)
        ]

        for i, (rx, ry) in enumerate(r_poses_grid):
            # Straight-line baseline penalty (fallback for disconnected unknown pockets)
            xs = np.clip(np.rint(rx + (f_gx[:, None] - rx) * t_lin).astype(np.intp), 0, w - 1)
            ys = np.clip(np.rint(ry + (f_gy[:, None] - ry) * t_lin).astype(np.intp), 0, h - 1)
            r_line = seen_risk[ys, xs]  # [M, 14, 4]
            max_drop = r_line[..., 1].max(axis=1)
            max_glass = r_line[..., 0].max(axis=1)
            mean_over = r_line[..., 2].mean(axis=1)
            mean_low = r_line[..., 3].mean(axis=1)
            line_pen = np.clip(0.50 * max_drop + 0.30 * max_glass + 0.12 * mean_over + 0.08 * mean_low, 0.0, 1.0)

            if pred_all is not None and i in pred_all and risk_nodes is not None:
                src_n = r_nodes[i]
                d_row = dist_all[i]
                p_row = pred_all[i]
                for j in range(n_f):
                    dst_n = f_nodes[j]
                    if dst_n < 0 or not np.isfinite(d_row[dst_n]):
                        pen[i, j] = float(line_pen[j])
                        continue
                    # Backtrack shortest geodesic path from frontier to robot
                    cur = dst_n
                    rmax = 0.0
                    rsum = 0.0
                    hops = 0
                    while cur != src_n and cur >= 0 and hops < 4096:
                        rv = float(risk_nodes[cur])
                        if rv > rmax:
                            rmax = rv
                        rsum += rv
                        hops += 1
                        cur = int(p_row[cur])
                    if cur == src_n:
                        geo_p = 0.55 * rmax + 0.45 * (rsum / max(1, hops))
                        pen[i, j] = float(np.clip(geo_p, 0.0, 1.0))
                    else:
                        pen[i, j] = float(line_pen[j])
            else:
                pen[i] = line_pen
        return pen


class TeamGDNv2DistillMemory(TeamGDNv2MatrixMemory):
    """Unbounded-Capacity Dynamic Spatial-Slot GDNv2 + Online Fast-to-Slow Distillation.

    No hard slot cap K_max. Instead, memory capacity self-regulates via 3 CLS/MKD rules:
      1) Surprise-gated dynamic slot spawning in novel spatial regions (Titans-style).
      2) Fast-to-slow momentum distillation from local slots into global S_slow (MKD-OCL).
      3) Similarity-triggered slot merging + redundant slot absorption into S_slow.
    """

    def __init__(
        self,
        segformer_cache: Dict[str, Any],
        shape: Tuple[int, int],
        *,
        resolution: float = 0.1,
        spawn_radius_m: float = 4.0,
        blend_sigma_m: float = 3.0,
        surprise_spawn_thresh: float = 0.30,
        merge_frob_thresh: float = 0.25,
        absorb_frob_thresh: float = 0.12,
        distill_eta_contact: float = 0.08,
        distill_eta_safe: float = 0.04,
        **kwargs: Any,
    ) -> None:
        res = max(float(resolution), 1e-3)
        self.spawn_radius_cells = float(spawn_radius_m) / res
        self.blend_sigma_sq = (float(blend_sigma_m) / res) ** 2
        self.surprise_spawn_thresh = float(surprise_spawn_thresh)
        self.merge_frob_thresh = float(merge_frob_thresh)
        self.absorb_frob_thresh = float(absorb_frob_thresh)
        self.distill_eta_contact = float(distill_eta_contact)
        self.distill_eta_safe = float(distill_eta_safe)
        self.slots: list = []  # unbounded list of {'cx': float, 'cy': float, 'delta_S': (12,4), 'count': int}
        self.slots_spawned = 0
        self.slots_merged = 0
        self.slots_absorbed = 0
        # Precompute coarse grid coordinates (4x downsample) for fast spatial blending
        h, w = int(shape[0]), int(shape[1])
        self._ds = 4
        ch = max(1, (h + self._ds - 1) // self._ds)
        cw = max(1, (w + self._ds - 1) // self._ds)
        cy_grid, cx_grid = np.meshgrid(
            np.arange(ch, dtype=np.float32) * self._ds + self._ds * 0.5,
            np.arange(cw, dtype=np.float32) * self._ds + self._ds * 0.5,
            indexing="ij",
        )
        self._coarse_cy = cy_grid
        self._coarse_cx = cx_grid
        super().__init__(segformer_cache, shape, **kwargs)

    def _recompute_maps(self) -> None:
        if not hasattr(self, "S"):
            super()._recompute_maps()
            return
        # Base prediction from global slow consolidated memory
        scores_slow = np.tensordot(self.feats, self.S.astype(np.float32), axes=([-1], [0]))
        if not self.slots:
            scores4 = scores_slow
        else:
            h, w = self.shape
            ds = self._ds
            # Compute spatial blend weights on coarse grid: slow weight = 0.35 baseline
            w_slow_c = np.full(self._coarse_cx.shape, 0.35, dtype=np.float32)
            slot_ws_c = []
            for sl in self.slots:
                d2 = (self._coarse_cx - sl["cx"]) ** 2 + (self._coarse_cy - sl["cy"]) ** 2
                slot_ws_c.append(np.exp(-0.5 * d2 / self.blend_sigma_sq).astype(np.float32))
            w_sum_c = w_slow_c.copy()
            for sw in slot_ws_c:
                w_sum_c += sw
            inv_sum_c = 1.0 / np.maximum(w_sum_c, 1e-6)
            # Accumulate blended residual over slow memory
            scores4 = scores_slow.copy()
            for sl, sw_c in zip(self.slots, slot_ws_c):
                # Relative weight of this local slot vs slow memory
                alpha_c = sw_c * inv_sum_c
                alpha = np.repeat(np.repeat(alpha_c, ds, axis=0), ds, axis=1)[:h, :w]
                diff_S = (sl["delta_S"] - self.delta_S).astype(np.float32)
                if float(np.abs(diff_S).max()) > 1e-5:
                    delta_scores = np.tensordot(self.feats, diff_S, axes=([-1], [0]))
                    scores4 += alpha[..., None] * delta_scores
        self.score_maps_4 = scores4
        self.risk_maps_4 = np.clip(scores4, 0.0, 1.0) * self.valid[..., None]
        m_glass = self.valid & (scores4[..., 0] >= self.taus[0])
        m_drop = self.valid & (scores4[..., 1] >= self.taus[1])
        m_over = self.valid & (scores4[..., 2] >= self.taus[2])
        m_low = self.valid & (scores4[..., 3] >= self.taus[3])
        self.mark_drop_only = m_drop
        self.mark_fatal = m_drop | m_glass
        self._mark_map = m_drop | m_glass | m_over | m_low
        self._score_map = scores4.max(axis=-1)

    def _find_or_spawn_slot(self, cx: float, cy: float, surprise: float) -> Optional[dict]:
        best_idx = -1
        best_d2 = float("inf")
        for i, sl in enumerate(self.slots):
            d2 = (sl["cx"] - cx) ** 2 + (sl["cy"] - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_idx = i
        if best_idx >= 0 and best_d2 <= (self.spawn_radius_cells ** 2):
            return self.slots[best_idx]
        if surprise >= self.surprise_spawn_thresh:
            new_slot = {
                "cx": float(cx),
                "cy": float(cy),
                "delta_S": self.delta_S.copy(),
                "count": 0,
            }
            self.slots.append(new_slot)
            self.slots_spawned += 1
            return new_slot
        return None

    def _consolidate_slots(self, updated_slot: Optional[dict], eta: float) -> None:
        # 1. Fast-to-slow momentum online distillation (MKD-OCL)
        if updated_slot is not None:
            np.clip(updated_slot["delta_S"], -1.4, 2.0, out=updated_slot["delta_S"])
            self.delta_S = (1.0 - eta) * self.delta_S + eta * updated_slot["delta_S"]
        np.clip(self.delta_S, -1.4, 2.0, out=self.delta_S)

        # 2. Similarity-triggered online merging (adjacent slots with similar weights)
        merge_r2 = (1.8 * self.spawn_radius_cells) ** 2
        i = 0
        while i < len(self.slots):
            j = i + 1
            merged = False
            while j < len(self.slots):
                si, sj = self.slots[i], self.slots[j]
                d2 = (si["cx"] - sj["cx"]) ** 2 + (si["cy"] - sj["cy"]) ** 2
                if d2 <= merge_r2:
                    frob = float(np.linalg.norm(si["delta_S"] - sj["delta_S"]))
                    if frob < self.merge_frob_thresh:
                        ci = max(1, si["count"])
                        cj = max(1, sj["count"])
                        tot = ci + cj
                        si["cx"] = (si["cx"] * ci + sj["cx"] * cj) / tot
                        si["cy"] = (si["cy"] * ci + sj["cy"] * cj) / tot
                        si["delta_S"] = (si["delta_S"] * ci + sj["delta_S"] * cj) / tot
                        si["count"] = tot
                        self.slots.pop(j)
                        self.slots_merged += 1
                        merged = True
                        break
                j += 1
            if not merged:
                i += 1

        # 3. Redundant slot absorption into global slow memory
        kept = []
        for sl in self.slots:
            if sl["count"] >= 3 and float(np.linalg.norm(sl["delta_S"] - self.delta_S)) < self.absorb_frob_thresh:
                self.delta_S = 0.95 * self.delta_S + 0.05 * sl["delta_S"]
                self.slots_absorbed += 1
            else:
                kept.append(sl)
        self.slots = kept

    def observe_safe(self, cells: Iterable[Tuple[int, int]], max_cells: int = 12) -> int:
        h, w = self.shape
        pts = [(cy, cx) for cx, cy in cells if 0 <= cx < w and 0 <= cy < h and self.valid[cy, cx]]
        if not pts:
            return 0
        if len(pts) > max_cells:
            idx = np.linspace(0, len(pts) - 1, max_cells, dtype=int)
            pts = [pts[i] for i in idx]
        ys = np.array([p[0] for p in pts], dtype=np.intp)
        xs = np.array([p[1] for p in pts], dtype=np.intp)
        X = self.feats[ys, xs].astype(np.float64)
        cy_mean, cx_mean = float(ys.mean()), float(xs.mean())
        preds_cur = self.score_maps_4[ys, xs].astype(np.float64)
        surprise = float(np.maximum(0.0, preds_cur - 0.25).max())

        slot = self._find_or_spawn_slot(cx_mean, cy_mean, surprise)
        target_dS = slot["delta_S"] if slot is not None else self.delta_S
        target_dS *= self.D
        S_eff = self.W0 + target_dS
        preds = X @ S_eff
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
        K = X / norms
        for c in range(4):
            fp = preds[:, c] > 0.25
            if np.any(fp):
                erase_c = np.mean((preds[fp, c:c+1]) * (K[fp] * self.B_safe[None, :, c]), axis=0)
                target_dS[:, c] -= erase_c
        if slot is not None:
            slot["count"] += 1
        self.n_safe_updates += len(pts)
        self._consolidate_slots(slot, self.distill_eta_safe)
        self._apply_delta_S()
        return len(pts)

    def observe_contact(self, contact_xy: Tuple[int, int], radius: int = 1, contact_label: Optional[str] = None) -> int:
        if contact_label == "vision_stop":
            return 0
        cx, cy = int(contact_xy[0]), int(contact_xy[1])
        h, w = self.shape
        pts = [
            (cy + dy, cx + dx)
            for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if 0 <= cx + dx < w and 0 <= cy + dy < h and self.valid[cy + dy, cx + dx]
        ]
        if not pts:
            return 0
        ys = np.array([p[0] for p in pts], dtype=np.intp)
        xs = np.array([p[1] for p in pts], dtype=np.intp)
        X = self.feats[ys, xs].astype(np.float64)
        preds_cur = self.score_maps_4[ys, xs].astype(np.float64)
        if contact_label in self.MECH_IDX:
            cols = [self.MECH_IDX[contact_label]]
        else:
            cols = [int(np.argmax(preds_cur.mean(axis=0)))]
        surprise = float(np.maximum(0.0, 1.0 - preds_cur[:, cols]).max())

        slot = self._find_or_spawn_slot(float(cx), float(cy), surprise)
        target_dS = slot["delta_S"] if slot is not None else self.delta_S
        target_dS *= self.D
        S_eff = self.W0 + target_dS
        preds = X @ S_eff
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
        K = X / norms
        for c in cols:
            err = np.maximum(0.0, 1.0 - preds[:, c])
            write_c = np.mean((err[:, None]) * (K * self.W_pos[None, :, c]), axis=0)
            target_dS[:, c] += write_c
        if slot is not None:
            slot["count"] += 1
        self.n_contact_updates += len(pts)
        self._consolidate_slots(slot, self.distill_eta_contact)
        self._apply_delta_S()
        return len(pts)


class StaticSoftMatrixMemory(TeamGDNv2MatrixMemory):
    """Frozen-prior ablation arm: identical W0, 3-tier A*, and score penalty, but ZERO online updates."""

    def observe_safe(self, cells: Iterable[Tuple[int, int]], max_cells: int = 12) -> int:
        return 0

    def observe_contact(self, contact_xy: Tuple[int, int], radius: int = 1, contact_label: Optional[str] = None) -> int:
        return 0


class StaticSoftV2Memory(StaticSoftMatrixMemory):
    """Hierarchical soft semantic memory:
      1) Sensitive depth cliff guard (geo_drop_count >= 2 -> immediate drop protection).
      2) Contact-triggered object-level semantic flood-fill (VLMaps/ConceptGraphs style):
         when a robot bumps a glass wall or long table, BFS-propagates within camera_seen
         cells sharing the same semantic/mechanism signature (up to 2.5m / 150 cells) so
         the whole team avoids the entire glass wall / table after 1 contact.
    """

    def __init__(self, segformer_cache: Dict[str, Any], shape: Tuple[int, int], *, resolution: float = 0.1, **kwargs: Any) -> None:
        self._raw_geo_drop = np.asarray(segformer_cache.get("geo_drop_count", np.zeros(shape)), dtype=np.float32)
        self._res = max(float(resolution), 1e-3)
        self.propagated_all = np.zeros(shape, dtype=bool)
        self.propagated_fatal = np.zeros(shape, dtype=bool)
        self.propagated_drop = np.zeros(shape, dtype=bool)
        self.n_propagated_cells = 0
        super().__init__(segformer_cache, shape, **kwargs)

    def _recompute_maps(self) -> None:
        super()._recompute_maps()
        if not hasattr(self, "_raw_geo_drop") or not hasattr(self, "mark_drop_only"):
            return
        # Sensitive depth cliff guard: >= 2 depth pixels below floor plane -> fatal drop
        cliff = self._raw_geo_drop >= 2.0
        self.mark_drop_only = self.mark_drop_only | cliff | self.propagated_drop
        self.mark_fatal = self.mark_fatal | cliff | self.propagated_fatal | self.propagated_drop
        self._mark_map = self._mark_map | cliff | self.propagated_all | self.propagated_fatal | self.propagated_drop
        self.risk_maps_4[..., 1] = np.where(cliff | self.propagated_drop, 1.0, self.risk_maps_4[..., 1])
        self.risk_maps_4[..., 0] = np.where(self.propagated_fatal & ~self.propagated_drop, np.maximum(self.risk_maps_4[..., 0], 0.9), self.risk_maps_4[..., 0])

    def propagate_contact_region(
        self,
        contact_xy: Tuple[int, int],
        camera_seen: Optional[np.ndarray],
        *,
        max_radius_m: float = 2.5,
        max_cells: int = 150,
    ) -> int:
        import os as _os
        if getattr(self, "prior_only", False) or _os.environ.get("LEARNED_SOFT_V2_PRIOR_ONLY", "0") == "1":
            return 0
        if camera_seen is None:
            return 0
        cx, cy = int(contact_xy[0]), int(contact_xy[1])
        h, w = self.shape
        if not (0 <= cx < w and 0 <= cy < h):
            return 0
        if not (camera_seen[cy, cx] and self.valid[cy, cx]):
            return 0
        col = int(np.argmax(self.score_maps_4[cy, cx]))
        max_r_cells = int(round(max_radius_m / self._res))
        r2_max = max_r_cells * max_r_cells
        # Semantic similarity criterion: camera-seen cells with matching mechanism score >= 0.15
        # or matching dominant semantic channel >= 0.20
        score_ch = self.score_maps_4[..., col]
        sem_idx = {0: 0, 1: 1, 2: 2, 3: 9}.get(col, 0)
        sem_ch = self.feats[..., sem_idx]

        from collections import deque
        q = deque([(cx, cy)])
        visited = {(cx, cy)}
        added = 0
        while q and added < max_cells:
            x, y = q.popleft()
            self.propagated_all[y, x] = True
            if col in (0, 1):
                self.propagated_fatal[y, x] = True
            if col == 1:
                self.propagated_drop[y, x] = True
            added += 1
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if (nx, ny) in visited or not (0 <= nx < w and 0 <= ny < h):
                        continue
                    if (nx - cx) ** 2 + (ny - cy) ** 2 > r2_max:
                        continue
                    if not (camera_seen[ny, nx] and self.valid[ny, nx]):
                        continue
                    if score_ch[ny, nx] >= 0.15 or sem_ch[ny, nx] >= 0.20:
                        visited.add((nx, ny))
                        q.append((nx, ny))
        if added > 0:
            self.n_propagated_cells += added
            self.version += 1
            self._recompute_maps()
        return added


class LearnedSoftV2Memory(StaticSoftV2Memory):
    """100% Data-Driven Interactive Semantic Memory (zero hand-tuned weights).

    W_learned (12x4) and F1-optimal thresholds are fitted strictly by L2 logistic
    regression on the 45 training scenes (OOF SegFormer cache), zero dev/test leakage.
    """

    W_LEARNED_DEFAULT = np.array([
        [ 4.664, -0.328, -0.490, -0.870],
        [-1.019,  6.133, -2.274,  0.164],
        [-3.044, -2.008,  2.427,  1.009],
        [-1.749, -1.806,  2.147, -1.385],
        [-2.159, -2.190,  6.253, -0.907],
        [ 0.834, -0.927,  2.691,  0.035],
        [-1.281, -1.239, -1.147, -0.959],
        [-0.654,  2.065, -0.540, -0.046],
        [-0.732, -1.754,  1.531, -1.471],
        [ 1.579,  0.252, -0.169,  1.616],
        [ 0.158,  1.086,  1.328, -0.119],
        [-3.676, -3.109, -2.817, -3.243],
    ], dtype=np.float32)
    TAUS_LEARNED_DEFAULT = np.array([0.16, 0.33, 0.41, 0.09], dtype=np.float32)
    # 45-train OOF F0.5 high-precision emergency brake thresholds (zero Dev-16 tuning)
    TAUS_BRAKE_F05 = np.array([0.75, 0.56, 0.65, 1.01], dtype=np.float32)

    def __init__(self, segformer_cache: Dict[str, Any], shape: Tuple[int, int], *, resolution: float = 0.1, prior_only: Optional[bool] = None, **kwargs: Any) -> None:
        import os as _os
        self.prior_only = bool(prior_only) if prior_only is not None else (_os.environ.get("LEARNED_SOFT_V2_PRIOR_ONLY", "0") == "1")
        self.interactive_updates_enabled = not self.prior_only
        self.brake_mode = str(_os.environ.get("V13_BRAKE_MODE", "fatal_f05")).strip().lower()
        self.bayes_intervention = (not self.prior_only) and (_os.environ.get("V13_BAYES_INTERVENTION", "0") == "1")
        self._pix_count_raw = np.asarray(
            segformer_cache.get("pixel_count", np.zeros(shape, dtype=np.float32)),
            dtype=np.float32,
        )
        self.delta_logits = np.zeros((*shape, 4), dtype=np.float32)
        self.contact_signatures: List[Tuple[int, List[float]]] = []
        self.contact_sig_safe_counts: List[int] = []
        self.contact_sig_gains: List[float] = []
        self.n_safe_interventions = 0
        self.n_sig_transfers = 0
        self.n_sig_falsifications = 0
        self._brake_map = np.zeros(shape, dtype=bool)
        super().__init__(segformer_cache, shape, resolution=resolution, **kwargs)
        self.W0 = self.W_LEARNED_DEFAULT.astype(np.float64)
        self.S = self.W0.copy()
        self.taus = self.TAUS_LEARNED_DEFAULT.copy()
        self._recompute_maps()

    def extract_contact_signature(
        self,
        contact_xy: Tuple[int, int],
        camera_seen: Optional[np.ndarray],
    ) -> Optional[Tuple[int, List[float]]]:
        """Extract causal (mech_col, unit_feat_10) from robot's own observed features at contact."""
        if camera_seen is None:
            return None
        cx, cy = int(contact_xy[0]), int(contact_xy[1])
        h, w = self.shape
        if not (0 <= cx < w and 0 <= cy < h):
            return None
        if not (bool(camera_seen[cy, cx]) and bool(self.valid[cy, cx])):
            return None
        vec = np.asarray(self.feats[cy, cx, :10], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-4:
            return None
        col = int(np.argmax(self.score_maps_4[cy, cx]))
        return col, (vec / norm).tolist()

    def register_contact_signature(
        self,
        mech_col: int,
        unit_vec: Iterable[float],
        *,
        max_signatures: int = 16,
    ) -> bool:
        """Record a confirmed physical contact feature signature for cross-room Bayesian prior boost."""
        import os as _os
        if getattr(self, "prior_only", False) or _os.environ.get("LEARNED_SOFT_V2_PRIOR_ONLY", "0") == "1":
            return False
        col = int(mech_col)
        if not (0 <= col < 4):
            return False
        vec = np.asarray(list(unit_vec), dtype=np.float32)
        if vec.shape != (10,):
            return False
        norm = float(np.linalg.norm(vec))
        if norm < 1e-4:
            return False
        vec = vec / norm
        for prev_col, prev_v in self.contact_signatures:
            if prev_col == col and float(np.dot(vec, np.asarray(prev_v, dtype=np.float32))) >= 0.985:
                return False
        if not hasattr(self, "contact_sig_safe_counts"):
            self.contact_sig_safe_counts = [0] * len(self.contact_signatures)
        if not hasattr(self, "contact_sig_gains"):
            self.contact_sig_gains = [0.8] * len(self.contact_signatures)
        if len(self.contact_signatures) >= max_signatures:
            self.contact_signatures.pop(0)
            if self.contact_sig_safe_counts:
                self.contact_sig_safe_counts.pop(0)
            if self.contact_sig_gains:
                self.contact_sig_gains.pop(0)
        self.contact_signatures.append((col, vec.tolist()))
        self.contact_sig_safe_counts.append(0)
        self.contact_sig_gains.append(0.8)
        self.n_sig_transfers += 1
        self.version += 1
        self._recompute_maps()
        return True

    def observe_safe_intervention(
        self,
        cells: Iterable[Tuple[int, int]],
        camera_seen: Optional[np.ndarray],
        *,
        radius_m: float = 2.0,
        cos_thresh: float = 0.90,
        beta_safe: float = 1.2,
    ) -> int:
        """Negative Bayesian intervention do(traverse): debias visually flagged cells proven safe.

        Strict safety invariants:
          1) Never downgrades empirically contacted cells (``propagated_all``, ``propagated_fatal``, or ``propagated_drop``).
          2) Strictly protects channel 1 (``drop``) from negative de-biasing everywhere
             (neither exact traversed cells, nor neighboring cells, nor drop contact signatures;
             only non-drop channels [0, 2, 3] are de-biased).
          3) Restricted strictly to cells already observed in ``camera_seen``.
        """
        import os as _os
        if getattr(self, "prior_only", False) or _os.environ.get("LEARNED_SOFT_V2_PRIOR_ONLY", "0") == "1":
            return 0
        if not getattr(self, "bayes_intervention", False) or camera_seen is None:
            return 0
        seen = np.asarray(camera_seen, dtype=bool)
        h, w = self.shape
        triggered: List[Tuple[int, int]] = []
        visited_pts = set()
        for cx, cy in cells:
            ix, iy = int(cx), int(cy)
            if (ix, iy) in visited_pts or not (0 <= ix < w and 0 <= iy < h):
                continue
            visited_pts.add((ix, iy))
            if not (bool(seen[iy, ix]) and bool(self.valid[iy, ix])):
                continue
            if (
                bool(self.propagated_drop[iy, ix])
                or bool(self.propagated_fatal[iy, ix])
                or bool(self.propagated_all[iy, ix])
            ):
                continue
            # Only trigger when there was genuine LiDAR-vs-Vision conflict on this cell
            if (
                float(self.score_maps_4[iy, ix].max()) >= 0.20
                or bool(self._mark_map[iy, ix])
                or bool(self._brake_map[iy, ix])
            ):
                triggered.append((ix, iy))
        if not triggered:
            return 0

        r_cells = max(1, int(round(radius_m / self._res)))
        r2_max = r_cells * r_cells
        updated_cells = 0
        for ix, iy in triggered:
            # 1) Exact traversed cell: physically proven safe -> strong negative log-odds
            # Strictly protect channel 1 (drop) from negative de-biasing; only debias [0, 2, 3].
            self.delta_logits[iy, ix, [0, 2, 3]] = np.maximum(
                -4.0, self.delta_logits[iy, ix, [0, 2, 3]] - 3.0
            )
            updated_cells += 1

            # 2) Local similarity debiasing on non-drop conflict channels within camera_seen
            f0 = np.asarray(self.feats[iy, ix, :10], dtype=np.float32)
            n0 = float(np.linalg.norm(f0))
            if n0 < 1e-4:
                continue
            u0 = f0 / n0
            # Smooth conjugate Beta-Bernoulli signature reliability posterior:
            # g_eff = g0 / (1 + 0.5 * n_safe) — zero discrete step-function thresholds.
            sigs = getattr(self, "contact_signatures", None)
            if sigs:
                pc_here = float(self._pix_count_raw[iy, ix]) if getattr(self, "_pix_count_raw", None) is not None else 8.0
                if pc_here >= 4.0:
                    scounts = getattr(self, "contact_sig_safe_counts", None)
                    sgains = getattr(self, "contact_sig_gains", None)
                    if scounts is None or len(scounts) != len(sigs):
                        scounts = [0] * len(sigs)
                        self.contact_sig_safe_counts = scounts
                    if sgains is None or len(sgains) != len(sigs):
                        sgains = [0.8] * len(sigs)
                        self.contact_sig_gains = sgains
                    for sidx, (scol, svec) in enumerate(sigs):
                        if int(scol) == 1:
                            # Strictly protect channel 1 (drop) signatures from negative falsification.
                            continue
                        if float(np.dot(u0, np.asarray(svec, dtype=np.float32))) >= 0.94:
                            scounts[sidx] += 1
                            sgains[sidx] = float(0.8 / (1.0 + 0.5 * float(scounts[sidx])))
                            self.n_sig_falsifications = int(getattr(self, "n_sig_falsifications", 0)) + 1
            probs0 = self.score_maps_4[iy, ix]
            active_non_drop = [c for c in (0, 2, 3) if float(probs0[c]) >= 0.20]
            if not active_non_drop:
                continue

            y0, y1 = max(0, iy - r_cells), min(h, iy + r_cells + 1)
            x0, x1 = max(0, ix - r_cells), min(w, ix + r_cells + 1)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            in_disk = ((yy - iy) ** 2 + (xx - ix) ** 2) <= r2_max
            cand = (
                in_disk
                & seen[y0:y1, x0:x1]
                & self.valid[y0:y1, x0:x1]
                & (~self.propagated_drop[y0:y1, x0:x1])
                & (~self.propagated_fatal[y0:y1, x0:x1])
                & (~self.propagated_all[y0:y1, x0:x1])
            )
            if not bool(cand.any()):
                continue
            cy_rel, cx_rel = np.nonzero(cand)
            sub_f = self.feats[y0 + cy_rel, x0 + cx_rel, :10].astype(np.float32)
            sub_n = np.linalg.norm(sub_f, axis=1)
            ok = sub_n >= 1e-4
            if not bool(ok.any()):
                continue
            cos = (sub_f[ok] @ u0) / sub_n[ok]
            match = cos >= float(cos_thresh)
            if not bool(match.any()):
                continue
            my = y0 + cy_rel[ok][match]
            mx = x0 + cx_rel[ok][match]
            mc = cos[match].astype(np.float32)
            for c in active_non_drop:
                self.delta_logits[my, mx, c] = np.maximum(
                    -4.0, self.delta_logits[my, mx, c] - (float(beta_safe) * mc)
                )
            updated_cells += int(my.size)

        if updated_cells > 0:
            self.n_safe_interventions += len(triggered)
            self.version += 1
            self._recompute_maps()
        return updated_cells

    def _recompute_maps(self) -> None:
        if not hasattr(self, "S") or not hasattr(self, "_raw_geo_drop") or not hasattr(self, "mark_drop_only"):
            super()._recompute_maps()
            return
        logits = np.tensordot(self.feats, self.S.astype(np.float32), axes=([-1], [0]))
        if getattr(self, "bayes_intervention", False) and hasattr(self, "delta_logits"):
            logits = logits + self.delta_logits
            sigs = getattr(self, "contact_signatures", None)
            if sigs and bool(self.valid.any()):
                vy, vx = np.nonzero(self.valid)
                vf = self.feats[vy, vx, :10].astype(np.float32)
                vn = np.linalg.norm(vf, axis=1, keepdims=True)
                valid_n = (vn[:, 0] >= 1e-4)
                if bool(valid_n.any()):
                    vu = vf[valid_n] / vn[valid_n]
                    vvy = vy[valid_n]
                    vvx = vx[valid_n]
                    # Observation-confidence gating: prevents sparse 1-2 pixel edge noise at 4.5 m
                    # from being pushed over F0.5 hard braking by broadcast teammate signatures.
                    pc_raw = getattr(self, "_pix_count_raw", None)
                    if pc_raw is not None and pc_raw.shape == self.shape:
                        pix_w = np.clip(pc_raw[vvy, vvx] / 8.0, 0.0, 1.0).astype(np.float32)
                    else:
                        pix_w = np.ones(vvy.size, dtype=np.float32)
                    sgains = getattr(self, "contact_sig_gains", None)
                    sig_boost = np.zeros((vvy.size, 4), dtype=np.float32)
                    for sidx, (scol, svec) in enumerate(sigs):
                        gain = float(sgains[sidx]) if (sgains is not None and sidx < len(sgains)) else 0.8
                        cos = vu @ np.asarray(svec, dtype=np.float32)
                        hit = cos >= 0.96
                        if bool(hit.any()):
                            sig_boost[hit, scol] = np.maximum(
                                sig_boost[hit, scol],
                                gain * cos[hit] * pix_w[hit],
                            )
                    # Never override cells already directly proven safe by physical traversal
                    safe_lock = self.delta_logits[vvy, vvx] <= -2.0
                    sig_boost = np.where(safe_lock, 0.0, np.minimum(sig_boost, 2.5))
                    logits[vvy, vvx] = logits[vvy, vvx] + sig_boost
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        self.score_maps_4 = probs
        self.risk_maps_4 = probs * self.valid[..., None]
        mode = getattr(self, "brake_mode", "fatal_f05")
        use_raw_cliff = mode not in ("learned_clean", "learned_clean_fatal", "learned_clean_revocable")
        cliff = (self._raw_geo_drop >= 2.0) if use_raw_cliff else np.zeros(self.shape, dtype=bool)
        m_glass = self.valid & (probs[..., 0] >= self.taus[0])
        m_drop = (self.valid & (probs[..., 1] >= self.taus[1])) | cliff | self.propagated_drop
        m_over = self.valid & (probs[..., 2] >= self.taus[2])
        m_low = self.valid & (probs[..., 3] >= self.taus[3])
        self.mark_drop_only = m_drop
        self.mark_fatal = m_drop | m_glass | self.propagated_fatal
        self._mark_map = m_drop | m_glass | m_over | m_low | self.propagated_all | self.propagated_fatal
        self._score_map = probs.max(axis=-1)
        self.risk_maps_4[..., 1] = np.where(m_drop, 1.0, self.risk_maps_4[..., 1])
        self.risk_maps_4[..., 0] = np.where(self.propagated_fatal & ~m_drop, np.maximum(self.risk_maps_4[..., 0], 0.9), self.risk_maps_4[..., 0])

        # Decoupled emergency-braking mask: high-precision OOF F0.5 / geometric cliff / SPCR confirmed
        confirmed_all = cliff | self.propagated_all | self.propagated_fatal | self.propagated_drop
        confirmed_fatal = cliff | self.propagated_fatal | self.propagated_drop
        if mode == "legacy_all":
            self._brake_map = self._mark_map.copy()
        elif mode == "plan_only":
            self._brake_map = confirmed_all.copy()
        elif mode in ("fatal_only_soft", "learned_clean_fatal"):
            # Only fatal hazards (confirmed fatal contact, F0.5 glass/drop; no raw cliff in learned_clean_fatal)
            b_glass = self.valid & (probs[..., 0] >= self.TAUS_BRAKE_F05[0])
            b_drop = self.valid & (probs[..., 1] >= self.TAUS_BRAKE_F05[1])
            self._brake_map = confirmed_fatal | b_glass | b_drop
        elif mode in ("learned_clean", "learned_clean_revocable"):
            # 100% 45-train learned drop/glass F0.5 + genuine SPCR contact-confirmed propagation (zero raw gd>=2 hack)
            b_glass = self.valid & (probs[..., 0] >= self.TAUS_BRAKE_F05[0])
            b_drop = self.valid & (probs[..., 1] >= self.TAUS_BRAKE_F05[1])
            self._brake_map = confirmed_all | b_glass | b_drop
        elif mode == "fatal_confirmed_only":
            # Ultra-clean braking: ONLY depth cliff + confirmed fatal glass/drop contacts + F0.5 drop.
            b_drop = self.valid & (probs[..., 1] >= self.TAUS_BRAKE_F05[1])
            self._brake_map = confirmed_fatal | b_drop
        elif mode == "spcr_confirmed":
            b_drop = self.valid & (probs[..., 1] >= self.TAUS_BRAKE_F05[1])
            self._brake_map = confirmed_all | b_drop
        elif mode == "f05_all":
            b_glass = self.valid & (probs[..., 0] >= self.TAUS_BRAKE_F05[0])
            b_drop = self.valid & (probs[..., 1] >= self.TAUS_BRAKE_F05[1])
            b_over = self.valid & (probs[..., 2] >= self.TAUS_BRAKE_F05[2])
            self._brake_map = confirmed_all | b_glass | b_drop | b_over
        else:
            # Default: fatal_f05 (high-precision glass/drop + depth cliff + SPCR contact-confirmed)
            b_glass = self.valid & (probs[..., 0] >= self.TAUS_BRAKE_F05[0])
            b_drop = self.valid & (probs[..., 1] >= self.TAUS_BRAKE_F05[1])
            self._brake_map = confirmed_all | b_glass | b_drop
