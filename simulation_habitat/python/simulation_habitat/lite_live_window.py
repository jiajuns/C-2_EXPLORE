from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Dict, List, Mapping, Optional

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")
if "MPLBACKEND" not in os.environ:
    try:
        import PyQt6  # noqa: F401
    except Exception:
        pass
    else:
        os.environ["MPLBACKEND"] = "QtAgg"

import numpy as np

from .map_drawing import draw_map_snapshot, ROBOT_COLORS


@dataclass
class _SlotFrame:
    snapshot: Dict[str, Any]
    meta: Dict[str, Any] = field(default_factory=dict)
    updated_at: float = 0.0


class LiteLiveWindow:
    """
    Lightweight real-time viewer for Lite + Habitat rollouts.

    Keyboard:
    - Left/Right or [ / ]: switch parallel environment slot
    - Up/Down: switch robot within selected slot
    - a: toggle auto-follow latest-updated slot
    - c: clear manual target for selected robot
    - q: close viewer only

    Mouse:
    - Left press: choose target position for selected robot
    - Drag with left held: choose target heading
    - Release left: commit the target pose
    - Right press while left is held: cancel the in-progress target selection
    - Right click on map without dragging: clear manual target for selected robot
    """

    def __init__(
        self,
        *,
        slot_count: int,
        draw_fps: float = 5.0,
        follow_latest: bool = False,
        title: str = "Lite + Habitat Live",
        event_log: bool = False,
    ):
        self.slot_count = max(int(slot_count), 1)
        self.draw_period_s = 0.0 if float(draw_fps) <= 0.0 else 1.0 / float(draw_fps)
        self.follow_latest = bool(follow_latest)
        self.title = str(title)
        self.event_log = bool(event_log)
        self._slots: Dict[int, _SlotFrame] = {}
        self._selected_slot = 0
        self._selected_robot_index = 0
        self._last_draw_time = 0.0
        self._closed = False
        self._manual_targets: Dict[int, Dict[str, np.ndarray]] = {}
        self._pending_targets: Dict[int, Dict[str, np.ndarray]] = {}
        self._manual_target_lock = Lock()
        self._dragging: Optional[Dict[str, Any]] = None
        self._event_seq = 0
        self._redraw_requested = False
        self._key_event_buffer: List[str] = []

        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")
        import matplotlib
        if "MPLBACKEND" not in os.environ:
            try:
                import PyQt6  # noqa: F401
            except Exception:
                pass
            else:
                matplotlib.use("QtAgg")
        matplotlib.rcParams["toolbar"] = "None"
        import matplotlib.pyplot as plt

        self._plt = plt
        self._plt.ion()
        self._fig = self._plt.figure(figsize=(15, 9))
        try:
            self._fig.canvas.manager.set_window_title(self.title)
        except Exception:
            pass
        grid = self._fig.add_gridspec(4, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0, 1.0, 0.35])
        self._ax_map = self._fig.add_subplot(grid[:3, 0])
        self._ax_rgb = self._fig.add_subplot(grid[0, 1])
        self._ax_depth = self._fig.add_subplot(grid[1, 1])
        self._ax_bird = self._fig.add_subplot(grid[2, 1])
        self._ax_info = self._fig.add_subplot(grid[3, :])
        self._ax_info.axis("off")
        # Fixed layout: reserve top space for suptitle, no tight_layout recalc
        self._fig.subplots_adjust(left=0.06, right=0.99, top=0.91, bottom=0.05, wspace=0.25, hspace=0.3)
        self._coord_text = self._fig.text(
            0.01, 0.01, "", fontsize=9, fontfamily="monospace",
            color="#333333", ha="left", va="bottom",
            bbox=dict(facecolor=(1, 1, 1, 0.8), edgecolor="#999999", pad=2.0),
        )
        self._fig.canvas.mpl_connect("key_press_event", self._on_key_press)
        self._fig.canvas.mpl_connect("close_event", self._on_close)
        self._fig.canvas.mpl_connect("button_press_event", self._on_button_press)
        self._fig.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self._fig.canvas.mpl_connect("button_release_event", self._on_button_release)
        self._fig.canvas.mpl_connect("axes_leave_event", self._on_axes_leave)

    @property
    def closed(self) -> bool:
        return bool(self._closed)

    @property
    def needs_redraw(self) -> bool:
        return bool(self._redraw_requested)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._plt.close(self._fig)
        except Exception:
            pass

    def pump_events(self, timeout_s: float = 0.0) -> None:
        if self._closed:
            return
        delay_s = max(float(timeout_s), 0.001)
        try:
            self._plt.pause(delay_s)
        except Exception:
            time.sleep(delay_s)

    def refresh(self, *, force: bool = False) -> None:
        if self._closed:
            return
        self._draw(force=(bool(force) or self._redraw_requested))

    def _log_event(self, name: str, **fields: Any) -> None:
        if not self.event_log:
            return
        self._event_seq += 1
        parts = [f"{key}={value}" for key, value in fields.items()]
        suffix = "" if not parts else " " + " ".join(parts)
        print(f"[lite-live-window] #{self._event_seq:04d} {name}{suffix}", flush=True)

    def _request_redraw(self) -> None:
        self._redraw_requested = True
        try:
            self._fig.canvas.draw_idle()
        except Exception:
            pass

    def get_manual_targets(self, slot_index: int) -> Dict[str, np.ndarray]:
        with self._manual_target_lock:
            targets = self._manual_targets.get(int(slot_index), {})
            return {robot_name: np.asarray(target, dtype=np.float32).copy() for robot_name, target in targets.items()}

    def consume_manual_targets(self, slot_index: int) -> Dict[str, np.ndarray]:
        with self._manual_target_lock:
            targets = self._pending_targets.pop(int(slot_index), {})
            copied = {robot_name: np.asarray(target, dtype=np.float32).copy() for robot_name, target in targets.items()}
            active_targets = self._manual_targets.get(int(slot_index))
            if active_targets:
                for robot_name, target in copied.items():
                    current = active_targets.get(robot_name)
                    if current is None:
                        continue
                    current_arr = np.asarray(current, dtype=np.float32).reshape(-1)
                    target_arr = np.asarray(target, dtype=np.float32).reshape(-1)
                    if current_arr.shape == target_arr.shape and np.allclose(current_arr, target_arr, atol=1e-6):
                        active_targets.pop(robot_name, None)
                if not active_targets:
                    self._manual_targets.pop(int(slot_index), None)
            if copied:
                summary = {
                    robot_name: tuple(float(v) for v in np.asarray(target, dtype=np.float32).reshape(-1)[:3])
                    for robot_name, target in copied.items()
                }
                self._log_event("consume", slot=slot_index, targets=summary)
            return copied

    def clear_manual_target(self, slot_index: int, robot_name: str) -> None:
        with self._manual_target_lock:
            slot_targets = self._manual_targets.get(int(slot_index))
            if slot_targets:
                slot_targets.pop(str(robot_name), None)
                if not slot_targets:
                    self._manual_targets.pop(int(slot_index), None)
        self._log_event("clear", slot=slot_index, robot=robot_name)

    def clear_reached_manual_targets(
        self,
        slot_index: int,
        robot_positions: Mapping[str, Any],
        *,
        tolerance_m: float = 0.35,
    ) -> None:
        with self._manual_target_lock:
            slot_targets = self._manual_targets.get(int(slot_index))
            if not slot_targets:
                return
            to_remove: List[str] = []
            for robot_name, target in slot_targets.items():
                pos = robot_positions.get(robot_name)
                if pos is None:
                    continue
                pos_xy = np.asarray(pos, dtype=np.float32).reshape(-1)
                if pos_xy.size < 2:
                    continue
                if float(np.linalg.norm(pos_xy[:2] - np.asarray(target, dtype=np.float32)[:2])) <= float(tolerance_m):
                    to_remove.append(robot_name)
            for robot_name in to_remove:
                slot_targets.pop(robot_name, None)
            if not slot_targets:
                self._manual_targets.pop(int(slot_index), None)

    def update_slot(
        self,
        *,
        slot_index: int,
        snapshot: Mapping[str, Any],
        meta: Optional[Mapping[str, Any]] = None,
        force_draw: bool = False,
    ) -> None:
        if self._closed:
            return
        idx = int(slot_index)
        now = time.time()
        self._slots[idx] = _SlotFrame(snapshot=dict(snapshot), meta=dict(meta or {}), updated_at=now)
        if self.follow_latest:
            self._selected_slot = idx
        self._draw(force=(force_draw or self._redraw_requested))

    def _on_close(self, _event) -> None:
        self._closed = True

    def _on_axes_leave(self, event) -> None:
        if getattr(event, "inaxes", None) is self._ax_map:
            self._coord_text.set_text("")
            try:
                self._fig.canvas.draw_idle()
            except Exception:
                pass

    def _update_coord_display(
        self, cursor_x: float, cursor_y: float,
        target_x: Optional[float] = None, target_y: Optional[float] = None,
        *,
        request_redraw: bool = True,
    ) -> None:
        parts = [f"cursor: x={cursor_x:+.3f}  y={cursor_y:+.3f}"]
        if target_x is not None and target_y is not None:
            parts.append(f"target: x={target_x:+.3f}  y={target_y:+.3f}")
        text = "  " + "  |  ".join(parts) + "  "
        self._coord_text.set_text(text)
        if request_redraw:
            try:
                self._fig.canvas.draw_idle()
            except Exception:
                pass

    def consume_key_events(self) -> List[str]:
        """Return and clear buffered key events since last call."""
        events = list(self._key_event_buffer)
        self._key_event_buffer.clear()
        return events

    def _on_key_press(self, event) -> None:
        if self._closed:
            return
        key = str(getattr(event, "key", "") or "").lower()
        if key in {"q", "escape"}:
            self.close()
            return
        if key in {"right", "]"}:
            self._selected_slot = (self._selected_slot + 1) % self.slot_count
            self.follow_latest = False
            self._draw(force=True)
            return
        if key in {"left", "["}:
            self._selected_slot = (self._selected_slot - 1) % self.slot_count
            self.follow_latest = False
            self._draw(force=True)
            return
        # Buffer keys for external consumption
        if key in {"c", "r", " "}:
            self._key_event_buffer.append("space" if key == " " else key)
            return
        if key == "up":
            self._selected_robot_index += 1
            self._draw(force=True)
            return
        if key == "down":
            self._selected_robot_index -= 1
            self._draw(force=True)
            return
        if key == "a":
            self.follow_latest = not self.follow_latest
            self._draw(force=True)
            return
        if key == "c":
            frame = self._slots.get(self._selected_slot)
            if frame is not None:
                robot_names = list(frame.snapshot.get("robot_names", []))
                if robot_names:
                    robot_name = robot_names[self._selected_robot_index % len(robot_names)]
                    self.clear_manual_target(self._selected_slot, robot_name)
                    self._update_coord_display(0.0, 0.0)  # clear target from display
                    self._request_redraw()

    def _on_button_press(self, event) -> None:
        if self._closed or event.inaxes is not self._ax_map:
            return
        if event.xdata is None or event.ydata is None:
            return
        if int(getattr(event, "button", 0) or 0) == 3:
            if self._dragging is not None:
                self._log_event(
                    "cancel",
                    slot=int(self._dragging["slot_index"]),
                    robot=str(self._dragging["robot_name"]),
                    x=round(float(event.xdata), 3),
                    y=round(float(event.ydata), 3),
                )
                self.clear_manual_target(int(self._dragging["slot_index"]), str(self._dragging["robot_name"]))
                self._dragging = None
                self._update_coord_display(float(event.xdata), float(event.ydata))
                self._request_redraw()
                return
            frame = self._slots.get(self._selected_slot)
            if frame is None:
                return
            robot_names = list(frame.snapshot.get("robot_names", []))
            if not robot_names:
                return
            robot_name = robot_names[self._selected_robot_index % len(robot_names)]
            self._log_event(
                "right_clear",
                slot=int(self._selected_slot),
                robot=str(robot_name),
                x=round(float(event.xdata), 3),
                y=round(float(event.ydata), 3),
            )
            self.clear_manual_target(self._selected_slot, robot_name)
            self._update_coord_display(float(event.xdata), float(event.ydata))
            self._request_redraw()
            return
        if int(getattr(event, "button", 0) or 0) != 1:
            return

        frame = self._slots.get(self._selected_slot)
        if frame is None:
            return
        robot_names = list(frame.snapshot.get("robot_names", []))
        if not robot_names:
            return
        robot_name = robot_names[self._selected_robot_index % len(robot_names)]
        robot_positions = dict(frame.snapshot.get("robot_positions", {}) or {})
        agents = dict(frame.snapshot.get("agents", {}) or {})

        if robot_name in robot_names:
            self._selected_robot_index = robot_names.index(robot_name)
        robot_pose = np.asarray(robot_positions.get(robot_name, np.zeros(3, dtype=np.float32)), dtype=np.float32).reshape(-1)
        agent_pose = np.asarray((agents.get(robot_name, {}) or {}).get("pose", robot_pose), dtype=np.float32).reshape(-1)
        start_yaw = float(agent_pose[2]) if agent_pose.size >= 3 else (float(robot_pose[2]) if robot_pose.size >= 3 else 0.0)
        anchor_xy = np.array([float(event.xdata), float(event.ydata)], dtype=np.float32)
        self._dragging = {
            "slot_index": int(self._selected_slot),
            "robot_name": str(robot_name),
            "anchor_xy": anchor_xy.copy(),
            "start_yaw": start_yaw,
        }
        self._set_manual_target(
            int(self._selected_slot),
            str(robot_name),
            float(event.xdata),
            float(event.ydata),
            target_xy=anchor_xy,
            direction_xy=anchor_xy,
            default_yaw=start_yaw,
        )
        self._update_coord_display(float(event.xdata), float(event.ydata), float(event.xdata), float(event.ydata))
        self._log_event(
            "press",
            slot=int(self._selected_slot),
            robot=str(robot_name),
            x=round(float(event.xdata), 3),
            y=round(float(event.ydata), 3),
            yaw=round(float(start_yaw), 3),
        )
        self._request_redraw()

    def _on_mouse_move(self, event) -> None:
        if self._closed:
            return

        if self._dragging is not None:
            # Drag handling: update target and redraw (skip coord display to avoid split redraw)
            if event.inaxes is not self._ax_map:
                return
            if event.xdata is None or event.ydata is None:
                return
            self._set_manual_target(
                int(self._dragging["slot_index"]),
                str(self._dragging["robot_name"]),
                float(self._dragging["anchor_xy"][0]),
                float(self._dragging["anchor_xy"][1]),
                target_xy=np.asarray(self._dragging["anchor_xy"], dtype=np.float32),
                direction_xy=np.array([float(event.xdata), float(event.ydata)], dtype=np.float32),
                default_yaw=float(self._dragging["start_yaw"]),
            )
            self._update_coord_display(
                float(event.xdata), float(event.ydata),
                float(self._dragging["anchor_xy"][0]), float(self._dragging["anchor_xy"][1]),
                request_redraw=False,
            )
            self._log_event(
                "move",
                slot=int(self._dragging["slot_index"]),
                robot=str(self._dragging["robot_name"]),
                target_x=round(float(self._dragging["anchor_xy"][0]), 3),
                target_y=round(float(self._dragging["anchor_xy"][1]), 3),
                dir_x=round(float(event.xdata), 3),
                dir_y=round(float(event.ydata), 3),
            )
            self._request_redraw()
            return

        # Non-drag: update coordinate display only
        if event.inaxes is self._ax_map and event.xdata is not None and event.ydata is not None:
            self._update_coord_display(float(event.xdata), float(event.ydata))
        elif self._coord_text.get_text():
            self._coord_text.set_text("")
            try:
                self._fig.canvas.draw_idle()
            except Exception:
                pass

    def _on_button_release(self, event) -> None:
        if self._dragging is None:
            return
        if int(getattr(event, "button", 1) or 1) != 1:
            return
        slot_index = int(self._dragging["slot_index"])
        robot_name = str(self._dragging["robot_name"])

        # Snap target to nearest reachable cell in exploration map
        frame = self._slots.get(slot_index)
        if frame is not None:
            current_targets = self.get_manual_targets(slot_index)
            target = current_targets.get(robot_name)
            if target is not None:
                snap = self._snap_to_reachable(frame.snapshot, float(target[0]), float(target[1]))
                if snap is not None:
                    yaw = float(target[2]) if target.shape[0] >= 3 else 0.0
                    snapped = np.array([snap[0], snap[1], yaw], dtype=np.float32)
                    with self._manual_target_lock:
                        slot_targets = self._manual_targets.setdefault(slot_index, {})
                        slot_targets[robot_name] = snapped
                    with self._manual_target_lock:
                        pending_targets = self._pending_targets.setdefault(slot_index, {})
                        pending_targets[robot_name] = snapped.copy()
                    self._update_coord_display(
                        float(event.xdata) if event.xdata is not None else float(snapped[0]),
                        float(event.ydata) if event.ydata is not None else float(snapped[1]),
                        float(snapped[0]), float(snapped[1]),
                    )
                    self._log_event(
                        "release",
                        slot=slot_index,
                        robot=robot_name,
                        x=round(float(snapped[0]), 3),
                        y=round(float(snapped[1]), 3),
                        yaw=round(float(yaw), 3),
                    )
                    self._dragging = None
                    self._request_redraw()
                    return

        # Fallback: send target as-is
        current_targets = self.get_manual_targets(slot_index)
        target = current_targets.get(robot_name)
        if target is not None:
            with self._manual_target_lock:
                pending_targets = self._pending_targets.setdefault(slot_index, {})
                pending_targets[robot_name] = np.asarray(target, dtype=np.float32).copy()
            self._update_coord_display(
                float(event.xdata) if event.xdata is not None else float(target[0]),
                float(event.ydata) if event.ydata is not None else float(target[1]),
                float(target[0]), float(target[1]),
            )
            self._log_event(
                "release",
                slot=slot_index,
                robot=robot_name,
                x=round(float(target[0]), 3),
                y=round(float(target[1]), 3),
                yaw=round(float(target[2]), 3) if target.shape[0] >= 3 else None,
            )
        self._dragging = None
        self._request_redraw()

    @staticmethod
    def _snap_to_reachable(
        snapshot: Mapping[str, Any], wx: float, wy: float, max_radius_m: float = 2.0
    ) -> Optional[Tuple[float, float]]:
        """Find the nearest reachable cell in the exploration map to (wx, wy)."""
        occ = snapshot.get("global_map")
        bounds = snapshot.get("map_bounds_xy")
        if not isinstance(occ, np.ndarray) or occ.size == 0 or bounds is None:
            return None
        (x_min, x_max), (y_min, y_max) = bounds
        h, w = occ.shape
        res_x = (x_max - x_min) / max(w, 1)
        res_y = (y_max - y_min) / max(h, 1)
        # World to grid
        gx = int((wx - x_min) / res_x)
        gy = int((wy - y_min) / res_y)
        if 0 <= gx < w and 0 <= gy < h and occ[gy, gx] == 0:
            return (wx, wy)  # Already reachable
        # Search in expanding radius
        max_cells = int(max(max_radius_m / max(res_x, 1e-6), max_radius_m / max(res_y, 1e-6)))
        for r in range(1, max_cells + 1):
            best = None
            best_d2 = float("inf")
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if abs(dx) != r and abs(dy) != r:
                        continue
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < w and 0 <= ny < h and occ[ny, nx] == 0:
                        d2 = dx * dx + dy * dy
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (nx, ny)
            if best is not None:
                bx, by = best
                return (x_min + (bx + 0.5) * res_x, y_min + (by + 0.5) * res_y)
        return None

    def _set_manual_target(
        self,
        slot_index: int,
        robot_name: str,
        x: float,
        y: float,
        *,
        target_xy: np.ndarray,
        direction_xy: np.ndarray,
        default_yaw: float,
    ) -> None:
        delta = np.asarray(direction_xy[:2], dtype=np.float32) - np.asarray(target_xy[:2], dtype=np.float32)
        if float(np.linalg.norm(delta)) > 1e-4:
            yaw = float(np.arctan2(float(delta[1]), float(delta[0])))
        else:
            yaw = float(default_yaw)
        with self._manual_target_lock:
            slot_targets = self._manual_targets.setdefault(int(slot_index), {})
            slot_targets[str(robot_name)] = np.array([float(target_xy[0]), float(target_xy[1]), yaw], dtype=np.float32)
        self._log_event(
            "preview",
            slot=int(slot_index),
            robot=str(robot_name),
            x=round(float(target_xy[0]), 3),
            y=round(float(target_xy[1]), 3),
            yaw=round(float(yaw), 3),
        )

    def _pick_robot(self, snapshot: Mapping[str, Any], x: float, y: float) -> str:
        robot_positions = dict(snapshot.get("robot_positions", {}) or {})
        if not robot_positions:
            return ""
        bounds = snapshot.get("map_bounds_xy") or ((0.0, 1.0), (0.0, 1.0))
        (x_min, x_max), (y_min, y_max) = bounds
        diag = float(np.hypot(float(x_max) - float(x_min), float(y_max) - float(y_min)))
        threshold = max(0.45, diag * 0.05)
        best_name = ""
        best_dist = float("inf")
        for robot_name, pos in robot_positions.items():
            pos_xy = np.asarray(pos, dtype=np.float32).reshape(-1)
            if pos_xy.size < 2:
                continue
            dist = float(np.hypot(float(pos_xy[0]) - float(x), float(pos_xy[1]) - float(y)))
            if dist < best_dist:
                best_dist = dist
                best_name = str(robot_name)
        return best_name if best_dist <= threshold else ""

    def _draw(self, *, force: bool = False) -> None:
        if self._closed:
            return
        if not self._slots:
            return
        now = time.time()
        if not force and self.draw_period_s > 0.0 and (now - self._last_draw_time) < self.draw_period_s:
            return
        frame = self._slots.get(self._selected_slot)
        if frame is None:
            latest_slot = max(self._slots.items(), key=lambda item: item[1].updated_at)[0]
            self._selected_slot = int(latest_slot)
            frame = self._slots[self._selected_slot]
        self._draw_frame(frame)
        self._last_draw_time = now
        self._redraw_requested = False

    def _draw_frame(self, frame: _SlotFrame) -> None:
        snapshot = frame.snapshot
        meta = frame.meta

        robot_names = list(snapshot.get("robot_names", []))
        if robot_names:
            self._selected_robot_index %= len(robot_names)
            selected_robot = robot_names[self._selected_robot_index]
        else:
            self._selected_robot_index = 0
            selected_robot = ""

        self._draw_map(snapshot, selected_robot)
        self._draw_robot_views(snapshot, selected_robot)
        self._draw_info_panel(snapshot, selected_robot)

        world_name = str(meta.get("world_name", "") or "<default>")
        slot_prefix = f"slot {self._selected_slot + 1}/{self.slot_count} | " if self.slot_count > 1 else ""
        line1 = (
            f"{self.title} | {slot_prefix}world={world_name} | "
            f"step {snapshot.get('step_count', 0)} | "
            f"coverage {100.0 * float(snapshot.get('coverage_rate', 0.0)):.2f}%"
        )
        if self.slot_count > 1:
            line2 = "keys: [ ] / ← → switch slot | ↑ ↓ switch robot | a auto-follow | c clear target | q quit"
        else:
            line2 = "keys: ↑ ↓ switch robot | a auto-follow | c clear target | q quit"
        line3 = "mouse: left-click set target | drag set yaw"
        self._fig.suptitle(f"{line1}\n{line2}\n{line3}", fontsize=10)
        self._fig.canvas.draw_idle()

    def _draw_map(self, snapshot: Mapping[str, Any], selected_robot: str) -> None:
        bounds = snapshot.get("map_bounds_xy") or ((0.0, 1.0), (0.0, 1.0))
        (x_min, x_max), (y_min, y_max) = bounds

        # Use shared map drawing for core rendering
        cmap = self._plt.cm.get_cmap("tab10", max(len(snapshot.get("robot_positions", {})), 1))
        colors = [cmap(i) for i in range(max(len(snapshot.get("robot_positions", {})), 1))]

        draw_map_snapshot(
            self._ax_map, snapshot,
            title="Global occupancy / frontiers / drag robots",
            coloring="rgb",
            selected_robot=selected_robot,
            colors=colors,
        )

        # Overlay ground truth free areas as light green tint (drawn AFTER since draw_map_snapshot clears ax)
        gt_map = snapshot.get("ground_truth_map")
        if isinstance(gt_map, np.ndarray) and gt_map.size > 0:
            gt_overlay = np.full((gt_map.shape[0], gt_map.shape[1], 4), 0, dtype=np.uint8)
            free_mask = (gt_map == 0)
            gt_overlay[free_mask] = [180, 230, 180, 90]  # light green, alpha ~35%
            self._ax_map.imshow(
                gt_overlay, origin="lower",
                extent=[x_min, x_max, y_min, y_max],
                interpolation="nearest", zorder=1,
            )

        # lite_live_window extras: manual targets, yaw arrows
        robot_positions = dict(snapshot.get("robot_positions", {}) or {})
        manual_targets = self.get_manual_targets(self._selected_slot)

        for idx, robot_name in enumerate(robot_positions):
            pos = np.asarray(robot_positions[robot_name], dtype=np.float32).reshape(-1)
            if pos.size < 2:
                continue
            color = colors[idx % len(colors)]
            x, y = float(pos[0]), float(pos[1])

            manual_target = manual_targets.get(robot_name)
            if manual_target is not None:
                target_xy = np.asarray(manual_target, dtype=np.float32).reshape(-1)
                if target_xy.size >= 2:
                    mx, my = float(target_xy[0]), float(target_xy[1])
                    self._ax_map.plot([x, mx], [y, my], color=color, linestyle=":", linewidth=1.6, alpha=0.95)
                    self._ax_map.scatter([mx], [my], s=44, c=[color], marker="D", edgecolors="black", linewidths=0.6, zorder=10)
                    target_yaw = float(target_xy[2]) if target_xy.size >= 3 else 0.0
                    arrow_len = 1.5
                    tx = mx + arrow_len * float(np.cos(target_yaw))
                    ty = my + arrow_len * float(np.sin(target_yaw))
                    self._ax_map.annotate(
                        "", xy=(tx, ty), xytext=(mx, my),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5,
                                        mutation_scale=18, alpha=0.9),
                        zorder=10,
                    )

            agent_state = (snapshot.get("agents", {}) or {}).get(robot_name, {})
            pose = agent_state.get("pose")
            if isinstance(pose, (list, tuple)) and len(pose) >= 3:
                yaw = float(pose[2])
                self._ax_map.annotate(
                    "", xy=(x + 1.0 * float(np.cos(yaw)), y + 1.0 * float(np.sin(yaw))),
                    xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2,
                                    mutation_scale=16, alpha=0.9),
                    zorder=10,
                )

        self._ax_map.set_xlabel("x (m)")
        self._ax_map.set_ylabel("y (m)")
        # Use same bounds as draw_map_snapshot so click coordinates match image extent

    def _draw_robot_views(self, snapshot: Mapping[str, Any], selected_robot: str) -> None:
        self._ax_rgb.clear()
        self._ax_depth.clear()
        self._ax_bird.clear()

        agents = dict(snapshot.get("agents", {}) or {})
        agent_state = dict(agents.get(selected_robot, {}) or {})
        rgb = agent_state.get("rgb")
        depth = agent_state.get("depth")
        bird_rgb = snapshot.get("bird_view_rgb")
        if not isinstance(bird_rgb, np.ndarray):
            bird_rgb = agent_state.get("bird_rgb")
        bird_ortho_map = snapshot.get("ground_truth_map")
        bird_meta = dict(snapshot.get("bird_view_meta", {}) or {})
        bounds = snapshot.get("map_bounds_xy") or ((0.0, 1.0), (0.0, 1.0))
        (x_min, x_max), (y_min, y_max) = bounds

        if isinstance(rgb, np.ndarray) and rgb.size > 0:
            rgb_img = np.asarray(rgb)
            if rgb_img.ndim == 3 and rgb_img.shape[-1] == 4:
                rgb_img = rgb_img[..., :3]
            self._ax_rgb.imshow(rgb_img)
        else:
            self._ax_rgb.text(0.5, 0.5, "No RGB", ha="center", va="center", transform=self._ax_rgb.transAxes)
        self._ax_rgb.set_title(f"RGB: {selected_robot or '-'}")
        self._ax_rgb.axis("off")

        if isinstance(depth, np.ndarray) and depth.size > 0:
            depth_img = np.asarray(depth, dtype=np.float32)
            finite = np.isfinite(depth_img)
            if np.any(finite):
                min_v = float(np.nanmin(depth_img[finite]))
                max_v = float(np.nanmax(depth_img[finite]))
                denom = max(max_v - min_v, 1e-6)
                depth_vis = np.full_like(depth_img, np.nan, dtype=np.float32)
                depth_vis[finite] = np.clip((depth_img[finite] - min_v) / denom, 0.0, 1.0)
                cmap = self._plt.get_cmap("viridis").copy()
                cmap.set_bad(color=(0.0, 0.0, 0.0, 1.0))
                self._ax_depth.imshow(np.ma.masked_invalid(depth_vis), cmap=cmap)
                self._ax_depth.text(
                    0.02,
                    0.02,
                    f"valid {int(finite.sum())}",
                    color="white",
                    fontsize=9,
                    ha="left",
                    va="bottom",
                    transform=self._ax_depth.transAxes,
                    bbox=dict(facecolor=(0.0, 0.0, 0.0, 0.45), edgecolor="none", pad=2.0),
                )
            else:
                self._ax_depth.imshow(np.zeros_like(depth_img, dtype=np.float32), cmap="gray")
                self._ax_depth.text(
                    0.5,
                    0.5,
                    "No Valid Depth",
                    color="white",
                    ha="center",
                    va="center",
                    transform=self._ax_depth.transAxes,
                )
        else:
            self._ax_depth.text(0.5, 0.5, "No Depth", ha="center", va="center", transform=self._ax_depth.transAxes)
        self._ax_depth.set_title(f"Depth: {selected_robot or '-'}")
        self._ax_depth.axis("off")

        if isinstance(bird_rgb, np.ndarray) and bird_rgb.size > 0:
            bird_img = np.asarray(bird_rgb)
            if bird_img.ndim == 3 and bird_img.shape[-1] == 4:
                bird_img = bird_img[..., :3]
            self._ax_bird.imshow(bird_img)
            self._draw_bird_robot_markers(
                snapshot,
                selected_robot,
                bird_meta=bird_meta,
                image_width=int(bird_img.shape[1]),
                image_height=int(bird_img.shape[0]),
            )
            title = f"Habitat Bird View: {selected_robot or '-'}"
            self._ax_bird.set_title(title)
            self._ax_bird.axis("off")
            return

        if isinstance(bird_ortho_map, np.ndarray) and bird_ortho_map.size > 0:
            occ = np.asarray(bird_ortho_map, dtype=np.int16)
            img = np.zeros((occ.shape[0], occ.shape[1], 3), dtype=np.uint8)
            img[occ == -1] = (96, 104, 112)
            img[occ == 0] = (229, 233, 240)
            img[occ == 1] = (38, 42, 48)
            self._ax_bird.imshow(
                img,
                origin="lower",
                extent=[float(x_min), float(x_max), float(y_min), float(y_max)],
                interpolation="nearest",
            )
            self._draw_bird_robot_markers(snapshot, selected_robot)
        else:
            self._ax_bird.text(
                0.5,
                0.5,
                "No Habitat Bird View",
                ha="center",
                va="center",
                transform=self._ax_bird.transAxes,
            )
        title = f"Fallback Bird View: {selected_robot or '-'}"
        self._ax_bird.set_title(title)
        self._ax_bird.set_xlabel("x (m)")
        self._ax_bird.set_ylabel("y (m)")
        self._ax_bird.set_aspect("equal", adjustable="box")
        self._ax_bird.set_xlim(float(x_min), float(x_max))
        self._ax_bird.set_ylim(float(y_min), float(y_max))

    def _draw_bird_robot_markers(
        self,
        snapshot: Mapping[str, Any],
        selected_robot: str,
        bird_meta: Optional[Mapping[str, Any]] = None,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None,
    ) -> None:
        robot_positions = dict(snapshot.get("robot_positions", {}) or {})
        cmap = self._plt.cm.get_cmap("tab10", max(len(robot_positions), 1))
        use_image_overlay = (
            isinstance(bird_meta, Mapping)
            and image_width is not None
            and image_height is not None
            and image_width > 0
            and image_height > 0
        )
        habitat_bounds = None
        alignment = None
        if use_image_overlay:
            habitat_bounds = bird_meta.get("view_habitat_bounds_xz", bird_meta.get("habitat_bounds_xz"))
            alignment = bird_meta.get("map_to_habitat")
            if not isinstance(habitat_bounds, (list, tuple)) or len(habitat_bounds) != 2:
                use_image_overlay = False
            if not isinstance(alignment, Mapping):
                use_image_overlay = False

        if use_image_overlay:
            x_bounds = habitat_bounds[0]
            z_bounds = habitat_bounds[1]
            if (
                not isinstance(x_bounds, (list, tuple))
                or not isinstance(z_bounds, (list, tuple))
                or len(x_bounds) != 2
                or len(z_bounds) != 2
            ):
                use_image_overlay = False
            else:
                min_hx, max_hx = float(x_bounds[0]), float(x_bounds[1])
                min_hz, max_hz = float(z_bounds[0]), float(z_bounds[1])
                span_x = max(max_hx - min_hx, 1e-6)
                span_z = max(max_hz - min_hz, 1e-6)
                tx_m = float(alignment.get("tx_m", 0.0))
                tz_m = float(alignment.get("tz_m", 0.0))
                yaw_rad = float(alignment.get("yaw_rad", 0.0))
                c = float(np.cos(yaw_rad))
                s = float(np.sin(yaw_rad))

        for idx, robot_name in enumerate(robot_positions):
            pose = np.asarray(robot_positions[robot_name], dtype=np.float32).reshape(-1)
            if pose.size < 2:
                continue
            if use_image_overlay:
                map_x = float(pose[0])
                map_y = float(pose[1])
                hx = tx_m + c * map_x - s * map_y
                hz = tz_m + s * map_x + c * map_y
                px = (hx - min_hx) / span_x * max(int(image_width) - 1, 1)
                py = (1.0 - (hz - min_hz) / span_z) * max(int(image_height) - 1, 1)
                px = float(np.clip(px, 0.0, max(int(image_width) - 1, 0)))
                py = float(np.clip(py, 0.0, max(int(image_height) - 1, 0)))
            else:
                px = float(pose[0])
                py = float(pose[1])
            yaw = float(pose[2]) if pose.size >= 3 else 0.0
            color = cmap(idx)

            self._ax_bird.scatter([px], [py], s=54, c=[color], edgecolors="black", linewidths=0.8, zorder=5)
            label = robot_name + (" *" if robot_name == selected_robot else "")
            label_dx = 6.0 if use_image_overlay else 0.08
            label_dy = -6.0 if use_image_overlay else 0.08
            self._ax_bird.text(px + label_dx, py + label_dy, label, color=color, fontsize=8, weight="bold", zorder=6)
            arrow_dx = 16.0 * float(np.cos(yaw)) if use_image_overlay else 0.35 * float(np.cos(yaw))
            arrow_dy = -16.0 * float(np.sin(yaw)) if use_image_overlay else 0.35 * float(np.sin(yaw))
            arrow_width = 1.2 if use_image_overlay else 0.02
            head_width = 6.0 if use_image_overlay else 0.12
            head_length = 6.0 if use_image_overlay else 0.12
            self._ax_bird.arrow(
                px,
                py,
                arrow_dx,
                arrow_dy,
                width=arrow_width,
                head_width=head_width,
                head_length=head_length,
                length_includes_head=True,
                color=color,
                alpha=0.9,
                zorder=5,
            )

            # Draw true position ghost when server-reported position is stale
            agents = dict(snapshot.get("agents", {}) or {})
            agent = dict(agents.get(robot_name, {}) or {})
            if bool(agent.get("pose_stale", False)):
                true_pose = agent.get("true_pose")
                if true_pose is not None and len(true_pose) >= 2:
                    if use_image_overlay:
                        tpx = tx_m + c * float(true_pose[0]) - s * float(true_pose[1])
                        tpz = tz_m + s * float(true_pose[0]) + c * float(true_pose[1])
                        tpx = (tpx - min_hx) / span_x * max(int(image_width) - 1, 1)
                        tpz = (1.0 - (tpz - min_hz) / span_z) * max(int(image_height) - 1, 1)
                    else:
                        tpx = float(true_pose[0])
                        tpz = float(true_pose[1])
                    self._ax_bird.scatter(
                        [tpx], [tpz], s=36, facecolors="none",
                        edgecolors=[color], linewidths=1.2, linestyles="dashed",
                        zorder=4, alpha=0.7,
                    )

    def _draw_info_panel(self, snapshot: Mapping[str, Any], selected_robot: str) -> None:
        """Draw selected robot status in the info axes."""
        self._ax_info.clear()
        self._ax_info.axis("off")

        if not selected_robot:
            return

        robot_positions = dict(snapshot.get("robot_positions", {}) or {})
        agents = dict(snapshot.get("agents", {}) or {})
        pos = np.asarray(robot_positions.get(selected_robot, np.zeros(3)), dtype=np.float32).reshape(-1)
        if pos.size < 2:
            return

        x, y = float(pos[0]), float(pos[1])
        yaw = float(pos[2]) * 180.0 / np.pi if pos.size >= 3 else 0.0

        agent = dict(agents.get(selected_robot, {}) or {})
        battery_soc = agent.get("battery_soc")
        battery_warn = agent.get("battery_warning", False)
        comm_latency = agent.get("comm_latency_ms")
        comm_loss = agent.get("comm_packet_loss")
        comm_bw = agent.get("comm_bandwidth_mbps")
        comm_status = agent.get("comm_status")
        cpu_usage = agent.get("cpu_usage_percent")
        task_load = agent.get("task_load_percent")
        current_tasks = agent.get("current_tasks")
        max_tasks = agent.get("max_tasks")
        pose_stale = bool(agent.get("pose_stale", False))
        true_pose = agent.get("true_pose")

        conn_names = {0: "DISCONNECTED", 1: "CONNECTING", 2: "CONNECTED"}

        stale_tag = " [STALE]" if pose_stale else ""

        # Line 1: robot name, position, yaw
        line1 = f"  {selected_robot}  pos=({x:+.2f}, {y:+.2f})  yaw={yaw:+.1f}deg{stale_tag}"
        if pose_stale and true_pose is not None:
            tx, ty = float(true_pose[0]), float(true_pose[1])
            line1 += f"  true=({tx:+.2f}, {ty:+.2f})"

        # Line 2: battery, comm
        line2_parts = []
        if battery_soc is not None:
            warn_str = " LOW" if battery_warn else ""
            line2_parts.append(f"battery={float(battery_soc):.1f}%{warn_str}")
        if comm_status is not None:
            line2_parts.append(f"comm={conn_names.get(int(comm_status), str(comm_status))}")
        if comm_latency is not None:
            line2_parts.append(f"latency={float(comm_latency):.1f}ms")
        if comm_loss is not None:
            line2_parts.append(f"loss={float(comm_loss):.1f}%")
        if comm_bw is not None:
            line2_parts.append(f"bw={float(comm_bw):.1f}Mbps")
        line2 = "  " + "  |  ".join(line2_parts)

        # Line 3: compute
        line3_parts = []
        if cpu_usage is not None:
            line3_parts.append(f"cpu={float(cpu_usage):.1f}%")
        if task_load is not None:
            line3_parts.append(f"task_load={float(task_load):.1f}%")
        if current_tasks is not None and max_tasks is not None and int(max_tasks) > 0:
            line3_parts.append(f"tasks={int(current_tasks)}/{int(max_tasks)}")
        line3 = "  " + "  |  ".join(line3_parts) if line3_parts else ""

        # Line 4: communication effects
        line4_parts = []
        srv_fc = snapshot.get("server_frontier_count")
        true_fc = snapshot.get("true_frontier_count")
        true_cov = snapshot.get("true_coverage_rate")
        srv_cov = snapshot.get("coverage_rate")
        map_queue = snapshot.get("map_update_queue_size", 0)
        if true_fc is not None and srv_fc is not None and int(true_fc) != int(srv_fc):
            line4_parts.append(f"frontier: srv={int(srv_fc)} true={int(true_fc)}")
        if true_cov is not None and srv_cov is not None and abs(float(true_cov) - float(srv_cov)) > 0.001:
            line4_parts.append(f"coverage: srv={float(srv_cov)*100:.1f}% true={float(true_cov)*100:.1f}%")
        if int(map_queue) > 0:
            line4_parts.append(f"map_queue={int(map_queue)}")
        line4 = "  " + "  |  ".join(line4_parts) if line4_parts else ""

        # Line 5: sub-step comm statistics
        line5_parts = []
        lat_p95 = agent.get("comm_latency_p95")
        loss_rate_val = agent.get("comm_packet_loss_rate")
        bw_mean = agent.get("comm_bandwidth_mean")
        qd_p95 = agent.get("comm_queue_delay_p95")
        bo_ratio = agent.get("comm_blackout_ratio")
        if lat_p95 is not None:
            line5_parts.append(f"lat_p95={float(lat_p95):.1f}ms")
        if loss_rate_val is not None:
            line5_parts.append(f"loss={float(loss_rate_val)*100:.1f}%")
        if bw_mean is not None:
            line5_parts.append(f"bw={float(bw_mean):.1f}Mbps")
        if qd_p95 is not None and float(qd_p95) > 0.1:
            line5_parts.append(f"qdelay_p95={float(qd_p95):.1f}ms")
        if bo_ratio is not None and float(bo_ratio) > 0.0:
            line5_parts.append(f"blackout={float(bo_ratio)*100:.0f}%")
        line5 = "  " + "  |  ".join(line5_parts) if line5_parts else ""

        lines = [line1, line2]
        if line3:
            lines.append(line3)
        if line4:
            lines.append(line4)
        if line5:
            lines.append(line5)

        self._ax_info.text(
            0.02, 0.5, "\n".join(lines),
            transform=self._ax_info.transAxes,
            fontsize=9, fontfamily="monospace",
            verticalalignment="center",
            color="black",
        )
