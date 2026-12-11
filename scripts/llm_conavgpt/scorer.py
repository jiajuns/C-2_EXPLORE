"""Co-NavGPT-style LLM frontier assignment baseline for multi-robot exploration.

Design (matching the unified harness protocol):
- Input: pre-decision delayed server belief (robot positions, valid frontiers with
  centroids & pixel sizes, per-robot Euclidean distances, and each robot's previous
  assigned target). Never reads ground-truth maps.
- Prompt: Co-NavGPT structured frontier assignment prompt adapted for pure geometric
  multi-robot exploration (maximize union coverage, avoid inter-robot overlap, avoid
  unnecessary target switching).
- Output: strict JSON ranking of up to top-3 valid frontier IDs per robot. Converted
  to an [N, M] score matrix (rank 1/2/3 -> 3.0/2.0/1.0, unranked valid cells ->
  distance tie-breaker below 0, invalid cells -> -1e9) and passed into the shared
  masked Hungarian decoder, identical to every other baseline arm.
- Reproducibility & fail-closed accounting: temperature=0.0, fixed seed, optional
  JSONL trace of every prompt/response, and per-episode parse/fallback statistics.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

INVALID_SCORE = -1.0e9
_RANK_SCORES = (3.0, 2.0, 1.0)
_SYSTEM_PROMPT = (
    "You are a multi-robot exploration coordinator. Assign each robot a ranked "
    "list of up to 3 distinct valid frontier IDs to explore unknown space quickly "
    "while minimizing inter-robot overlap and unnecessary target switching.\n"
    "Rules:\n"
    "1. Choose ONLY frontier IDs from each robot's listed valid candidates.\n"
    "2. Spread robots toward different frontiers/regions to avoid redundant travel.\n"
    "3. Prefer continuing toward a robot's previous target if a nearby valid frontier "
    "still has good size, unless another frontier is clearly better for team coverage.\n"
    "4. Output ONLY a compact JSON object with schema:\n"
    '{"rankings": {"<robot_name>": [<best_id>, <2nd_id>, <3rd_id>], ...}}\n'
    "No explanation, no markdown, no extra text."
)


def _frontier_centroid_xy(frontier: Any) -> Tuple[float, float]:
    centroid = getattr(frontier, "centroid", None)
    if centroid is not None and hasattr(centroid, "x") and hasattr(centroid, "y"):
        return float(centroid.x), float(centroid.y)
    if isinstance(frontier, Mapping):
        if "centroid" in frontier and isinstance(frontier["centroid"], (list, tuple)):
            return float(frontier["centroid"][0]), float(frontier["centroid"][1])
        return float(frontier.get("x", 0.0)), float(frontier.get("y", 0.0))
    return float(frontier[0]), float(frontier[1])


def _frontier_size(frontier: Any) -> int:
    cells = getattr(frontier, "cells", None)
    if cells is not None:
        return int(len(cells))
    size = getattr(frontier, "size", None)
    if size is not None:
        return int(size)
    if isinstance(frontier, Mapping):
        return int(frontier.get("size", 0))
    return 0


def parse_llm_rankings(
    raw_text: str,
    robot_names: Sequence[str],
    valid_mask: np.ndarray,
) -> Tuple[Dict[str, List[int]], bool]:
    """Parse JSON rankings from raw LLM output and filter to valid frontier IDs."""
    text = str(raw_text or "").strip()
    # Strip optional reasoning blocks or markdown fences
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}, False
    candidate = text[start : end + 1]
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        # Try fixing trailing commas
        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            return {}, False
    if not isinstance(payload, Mapping):
        return {}, False
    raw_rankings = payload.get("rankings", payload)
    if not isinstance(raw_rankings, Mapping):
        return {}, False

    num_robots, num_frontiers = int(valid_mask.shape[0]), int(valid_mask.shape[1])
    parsed: Dict[str, List[int]] = {}
    for r_idx, name in enumerate(robot_names):
        if r_idx >= num_robots:
            break
        raw_list = raw_rankings.get(name)
        if raw_list is None:
            raw_list = raw_rankings.get(f"R{r_idx}") or raw_rankings.get(str(r_idx))
        if isinstance(raw_list, (int, str)):
            raw_list = [raw_list]
        if not isinstance(raw_list, Sequence) or isinstance(raw_list, (str, bytes)):
            continue
        cleaned_ids: List[int] = []
        seen = set()
        for item in raw_list:
            if isinstance(item, str):
                m = re.search(r"\d+", item)
                if not m:
                    continue
                fid = int(m.group(0))
            elif isinstance(item, (int, np.integer)):
                fid = int(item)
            elif isinstance(item, float) and math.isfinite(item):
                fid = int(round(item))
            else:
                continue
            if 0 <= fid < num_frontiers and bool(valid_mask[r_idx, fid]) and fid not in seen:
                seen.add(fid)
                cleaned_ids.append(fid)
                if len(cleaned_ids) >= len(_RANK_SCORES):
                    break
        if cleaned_ids:
            parsed[name] = cleaned_ids
    return parsed, bool(parsed)


class LlmCoNavGPTScorer:
    """OpenAI-compatible LLM frontier assignment baseline (Co-NavGPT style)."""

    def __init__(
        self,
        *,
        api_base: str = "http://127.0.0.1:8000/v1",
        model: str = "Qwen3.5-9B",
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 256,
        timeout_s: float = 30.0,
        seed: int = 0,
        max_candidates_per_robot: int = 10,
        trace_jsonl: Optional[Path] = None,
    ) -> None:
        self.api_base = str(api_base).rstrip("/")
        self.model = str(model)
        self.api_key = str(api_key)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.seed = int(seed)
        self.max_candidates_per_robot = max(int(max_candidates_per_robot), 3)
        self.trace_jsonl = None if trace_jsonl is None else Path(trace_jsonl)
        self.reset()

    def reset(self) -> None:
        self._prev_targets: Dict[str, Optional[Tuple[float, float]]] = {}
        self._step_idx = 0
        self._total_calls = 0
        self._parse_ok_calls = 0
        self._parse_fail_calls = 0
        self._http_fail_calls = 0
        self._total_rows = 0
        self._llm_valid_rows = 0
        self._fallback_rows = 0
        self._latencies_ms: List[float] = []
        self._prompt_tokens_total = 0
        self._completion_tokens_total = 0

    def record_goals(
        self,
        assignments: Mapping[int, int],
        robot_names: Sequence[str],
        frontier_xys: Sequence[Tuple[float, float]],
    ) -> None:
        for r_idx, name in enumerate(robot_names):
            f_idx = assignments.get(r_idx, -1)
            if f_idx is not None and 0 <= int(f_idx) < len(frontier_xys):
                xy = frontier_xys[int(f_idx)]
                self._prev_targets[str(name)] = (float(xy[0]), float(xy[1]))
            else:
                self._prev_targets[str(name)] = None

    def prepare(
        self,
        env: Any,
        robot_names: Sequence[str],
        num_frontiers: int,
        valid_mask: torch.Tensor,
    ) -> Tuple[str, List[str], np.ndarray, np.ndarray, List[Tuple[float, float]]]:
        names = [str(n) for n in robot_names]
        n = len(names)
        m = int(num_frontiers)
        vm = torch.as_tensor(valid_mask).detach().cpu().numpy().astype(bool)
        if vm.ndim == 1:
            vm = np.broadcast_to(vm[None, :], (n, m)).copy()
        else:
            vm = vm[:n, :m].copy()

        frontiers = list(getattr(env, "selected_frontiers", []) or [])[:m]
        f_xys = [_frontier_centroid_xy(f) for f in frontiers]
        f_sizes = [_frontier_size(f) for f in frontiers]
        while len(f_xys) < m:
            f_xys.append((0.0, 0.0))
            f_sizes.append(0)

        # Read pre-decision server belief positions (fall back to robot_positions_dict)
        server_pos = getattr(env, "_server_robot_positions", None) or {}
        pos_dict = getattr(env, "robot_positions_dict", None) or {}
        r_xys: List[Tuple[float, float]] = []
        for name in names:
            raw_p = server_pos.get(name, pos_dict.get(name, (0.0, 0.0)))
            arr = np.asarray(raw_p, dtype=np.float64).reshape(-1)
            r_xys.append((float(arr[0]), float(arr[1])))

        dists = np.full((n, m), np.inf, dtype=np.float64)
        for i in range(n):
            rx, ry = r_xys[i]
            for j in range(m):
                if vm[i, j]:
                    fx, fy = f_xys[j]
                    dists[i, j] = math.hypot(fx - rx, fy - ry)

        # Compact candidate shortlist per robot so 10-robot prompts stay fast & reliable
        shown_frontiers = set()
        robot_cands: List[List[Tuple[int, float]]] = []
        for i in range(n):
            valid_js = [j for j in range(m) if vm[i, j]]
            valid_js.sort(key=lambda j: (dists[i, j], -f_sizes[j], j))
            top_js = valid_js[: self.max_candidates_per_robot]
            shown_frontiers.update(top_js)
            robot_cands.append([(j, dists[i, j]) for j in top_js])

        lines = [f"Step {self._step_idx}. Frontiers (id: xy, size):"]
        for j in sorted(shown_frontiers):
            fx, fy = f_xys[j]
            lines.append(f"  {j}: ({fx:.1f},{fy:.1f}), sz={f_sizes[j]}")
        lines.append("Robots (name: pos, prev_target, nearest valid frontier_id(dist_m)):")
        for i, name in enumerate(names):
            rx, ry = r_xys[i]
            pt = self._prev_targets.get(name)
            pt_s = "none" if pt is None else f"({pt[0]:.1f},{pt[1]:.1f})"
            cand_s = ", ".join(f"{j}({d:.1f}m)" for j, d in robot_cands[i]) or "none"
            lines.append(f"  {name}: ({rx:.1f},{ry:.1f}), prev={pt_s}, cands=[{cand_s}]")
        lines.append("Return JSON rankings only.")
        prompt = "\n".join(lines)
        return prompt, names, vm, dists, f_xys

    def _call_llm(self, user_prompt: str) -> Tuple[Optional[str], Dict[str, Any]]:
        url = f"{self.api_base}/chat/completions"
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
            latency_ms = (time.perf_counter() - t0) * 1000.0
            obj = json.loads(raw)
            content = obj["choices"][0]["message"]["content"]
            usage = obj.get("usage") or {}
            return content, {
                "ok": True,
                "latency_ms": latency_ms,
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            }
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError, OSError) as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return None, {"ok": False, "latency_ms": latency_ms, "error": repr(exc)}

    def _append_trace(self, record: Mapping[str, Any]) -> None:
        if self.trace_jsonl is None:
            return
        self.trace_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def score_prepared(
        self,
        prompt: str,
        robot_names: Sequence[str],
        valid_mask: np.ndarray,
        dists: np.ndarray,
        frontier_xys: Sequence[Tuple[float, float]],
    ) -> torch.Tensor:
        del frontier_xys
        n, m = int(valid_mask.shape[0]), int(valid_mask.shape[1])
        scores = np.full((n, m), INVALID_SCORE, dtype=np.float32)
        if n == 0 or m == 0 or not bool(valid_mask.any()):
            self._step_idx += 1
            return torch.from_numpy(scores)

        # Base greedy distance tie-breaker strictly below 0 for all valid cells
        finite_d = np.where(valid_mask & np.isfinite(dists), dists, 0.0)
        for i in range(n):
            for j in range(m):
                if valid_mask[i, j]:
                    scores[i, j] = float(-1.0e-3 * finite_d[i, j] - 1.0e-4)

        self._total_calls += 1
        raw_reply, meta = self._call_llm(prompt)
        self._latencies_ms.append(float(meta.get("latency_ms", 0.0)))
        self._prompt_tokens_total += int(meta.get("prompt_tokens", 0))
        self._completion_tokens_total += int(meta.get("completion_tokens", 0))

        parsed: Dict[str, List[int]] = {}
        parse_ok = False
        if raw_reply is not None:
            parsed, parse_ok = parse_llm_rankings(raw_reply, robot_names, valid_mask)
        else:
            self._http_fail_calls += 1

        if parse_ok:
            self._parse_ok_calls += 1
        else:
            self._parse_fail_calls += 1

        for i, name in enumerate(robot_names):
            if not bool(valid_mask[i].any()):
                continue
            self._total_rows += 1
            ranked = parsed.get(name)
            if ranked:
                self._llm_valid_rows += 1
                for rank_idx, fid in enumerate(ranked):
                    bonus = _RANK_SCORES[min(rank_idx, len(_RANK_SCORES) - 1)]
                    scores[i, fid] = float(bonus - 1.0e-3 * finite_d[i, fid])
            else:
                self._fallback_rows += 1
                # Greedy fallback on this row (negative distance)
                for j in range(m):
                    if valid_mask[i, j]:
                        scores[i, j] = float(-finite_d[i, j])

        self._append_trace(
            {
                "step": int(self._step_idx),
                "prompt": prompt,
                "reply": raw_reply,
                "parse_ok": bool(parse_ok),
                "parsed": parsed,
                "meta": meta,
            }
        )
        self._step_idx += 1
        return torch.from_numpy(scores)

    def episode_stats(self) -> Dict[str, Any]:
        total_rows = max(self._total_rows, 1)
        total_calls = max(self._total_calls, 1)
        return {
            "llm_model": self.model,
            "llm_api_base": self.api_base,
            "llm_temperature": float(self.temperature),
            "llm_total_calls": int(self._total_calls),
            "llm_parse_ok_calls": int(self._parse_ok_calls),
            "llm_parse_fail_calls": int(self._parse_fail_calls),
            "llm_http_fail_calls": int(self._http_fail_calls),
            "llm_parse_success_rate": float(self._parse_ok_calls / total_calls) if self._total_calls else 0.0,
            "llm_valid_row_fraction": float(self._llm_valid_rows / total_rows) if self._total_rows else 0.0,
            "llm_fallback_row_fraction": float(self._fallback_rows / total_rows) if self._total_rows else 0.0,
            "llm_mean_latency_ms": float(np.mean(self._latencies_ms)) if self._latencies_ms else 0.0,
            "llm_prompt_tokens_total": int(self._prompt_tokens_total),
            "llm_completion_tokens_total": int(self._completion_tokens_total),
        }
