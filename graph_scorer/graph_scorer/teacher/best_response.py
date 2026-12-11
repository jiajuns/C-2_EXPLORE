"""Iterated best-response joint teacher whose cost grows linearly with team size.

The exact joint teacher enumerates K^N joint actions and is only practical for N=2.
Here the team starts from the distance-Hungarian joint action and improves it by
Gauss-Seidel best response: robot by robot, every shortlisted candidate is tried
with the teammates held at the current joint action (swapping if a teammate holds
that frontier); each trial is rolled forward on an isolated fork for ``horizon``
macro steps (first step = the trial joint action, then a nearest-frontier Hungarian
continuation) and scored by the mean true team-union coverage over those steps.
The best trial replaces the joint action.  Passes repeat until no robot changes.

Cost per decision: passes * sum_i |shortlist_i| fork rollouts (memoised).
The conditional value Q[i, j] of the last evaluation of each cell is returned as
the score matrix, so a student can be trained on "value of pair (i, j) given what
the teammates are currently doing".
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


@dataclass
class BestResponseResult:
    assignment: List[int]                      # frontier index per robot (-1 idle)
    scores: torch.Tensor                       # [N, M] conditional values, -inf unevaluated
    evaluated: torch.Tensor                    # [N, M] bool
    debug: Dict[str, Any] = field(default_factory=dict)


def union_true_coverage(env: Any) -> float:
    gt_free = np.asarray(env.visual_env._gt_map.grid) == 0
    sensed = np.zeros_like(gt_free, dtype=bool)
    for name in env.robot_names:
        local = env.robot_local_maps.get(name)
        if local is not None:
            sensed |= (np.asarray(local) == 0) & gt_free
    return float(sensed.sum() / max(int(gt_free.sum()), 1))


def nearest_hungarian_targets(env: Any) -> Optional[Dict[str, Optional[Tuple[float, float]]]]:
    frontiers = list(getattr(env, "selected_frontiers", []) or [])
    names = list(env.robot_names)
    if not frontiers:
        return None
    pos = np.asarray([np.asarray(env.robot_positions_dict[n], float)[:2] for n in names])
    cen = np.asarray([[f.centroid.x, f.centroid.y] for f in frontiers], float)
    cost = np.linalg.norm(pos[:, None] - cen[None], axis=-1)
    rows, cols = linear_sum_assignment(cost)
    out: Dict[str, Optional[Tuple[float, float]]] = {n: None for n in names}
    for r, c in zip(rows, cols):
        out[names[r]] = (float(cen[c, 0]), float(cen[c, 1]))
    # with more robots than frontiers, unmatched robots share their nearest frontier
    for r, n in enumerate(names):
        if out[n] is None:
            c = int(np.argmin(cost[r]))
            out[n] = (float(cen[c, 0]), float(cen[c, 1]))
    return out


def _delta_outcome(cur: Optional[np.ndarray], base: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if cur is None:
        return None
    if base is None:
        return cur.copy()
    return np.maximum(cur - base, 0.0).astype(np.float32)


def rollout_value(fork_fn: Callable[[], Any], names: Sequence[str], first: Mapping[str, Any],
                  horizon: int, path_weight: float = 0.0) -> float:
    """Mean true team-union coverage over `horizon` macro steps: the given first joint action,
    then a nearest-frontier Hungarian continuation (minus path_weight * team path metres)."""
    branch = fork_fn()
    hazard_events = 0.0
    try:
        path0 = float(getattr(branch, "path_length_meters", 0.0))
        covs = []
        want = os.environ.get("BR_OUTCOME_TARGETS") == "1"
        outcome0 = _blind_spot_robot_outcomes(branch) if want else None
        contact0 = _blind_spot_contact_events(branch)
        branch.step_targets(dict(first))
        covs.append(union_true_coverage(branch))
        # v12d: per-robot outcome of its OWN leg to the first target = metrics accrued AFTER the
        # branch start while the continuation keeps sending the robot to that same target
        # (strictly delta = branch_end - branch_start; never includes pre-branch historical events).
        leg = _delta_outcome(_blind_spot_robot_outcomes(branch), outcome0) if want else None
        on_leg = [first.get(nm) is not None for nm in names] if want else None
        for _ in range(max(int(horizon) - 1, 0)):
            nxt = nearest_hungarian_targets(branch)
            if nxt is None:
                covs.append(covs[-1])
                continue
            if want and leg is not None:
                for k, nm in enumerate(names):
                    if on_leg[k]:
                        a, b = first.get(nm), nxt.get(nm)
                        on_leg[k] = b is not None and a is not None and float(np.hypot(a[0] - b[0], a[1] - b[1])) <= 0.5
            branch.step_targets(nxt)
            covs.append(union_true_coverage(branch))
            if want and leg is not None:
                cur = _delta_outcome(_blind_spot_robot_outcomes(branch), outcome0)
                if cur is not None:
                    for k in range(min(len(names), cur.shape[0])):
                        if on_leg[k]:
                            leg[k] = cur[k]
        path_m = max(float(getattr(branch, "path_length_meters", path0)) - path0, 0.0)
        hazard_events = max(_blind_spot_contact_events(branch) - contact0, 0.0)
        global _LAST_OUTCOME
        _LAST_OUTCOME = _delta_outcome(_blind_spot_robot_outcomes(branch), outcome0) if want else None
        global _LAST_OUTCOME_LEG
        _LAST_OUTCOME_LEG = leg if want else None
    finally:
        close = getattr(branch, "close", None)
        if callable(close):
            close()
    # vis_v1: blind-spot world -- collisions / drop-offs during the rollout are
    # penalised per event (BR_HAZARD_PENALTY, default 0 = legacy value).
    return float(np.mean(covs)) - float(path_weight) * path_m - float(os.environ.get("BR_HAZARD_PENALTY", "0") or 0.0) * hazard_events


_LAST_OUTCOME: Optional[np.ndarray] = None
_LAST_OUTCOME_LEG: Optional[np.ndarray] = None
OUTCOME_FIELDS = ("collisions", "hazard_entries", "wasted_path_m")


def _blind_spot_robot_outcomes(branch: Any) -> Optional[np.ndarray]:
    """[N,3] cumulative per-robot (glass+overhang+low collisions, drop hazard entries, wasted path m).

    Callers evaluating a counterfactual branch MUST subtract the branch-start baseline
    captured before stepping so pre-branch historical events are never attributed to a candidate.
    """
    lites = list(getattr(getattr(branch, "visual_env", None), "_lite_envs", []) or [])
    if not lites or getattr(lites[0], "_blind_spots", None) is None:
        return None
    out = np.zeros((len(lites), 3), np.float32)
    for i, lite in enumerate(lites):
        m = lite._blind_spots.metrics
        out[i] = (float(m.get("glass_collisions", 0)) + float(m.get("overhang_collisions", 0)) + float(m.get("low_collisions", 0)),
                  float(m.get("hazard_entry_events", 0)), float(m.get("wasted_path_m", 0.0)))
    return out


def _blind_spot_contact_events(branch: Any) -> float:
    total = 0.0
    for lite in list(getattr(getattr(branch, "visual_env", None), "_lite_envs", []) or []):
        model = getattr(lite, "_blind_spots", None)
        if model is not None:
            total += float(model.metrics.get("contact_events", 0))
    return total


def best_response_plan(
    env: Any,
    *,
    robot_names: Sequence[str],
    candidates: Mapping[str, Sequence[Any]],   # robot -> [FrontierCandidate(frontier_index, target_xy)]
    num_frontiers: int,
    horizon: int = 3,
    passes: int = 2,
    path_weight: float = 0.0,
    fork_fn: Optional[Callable[[], Any]] = None,
) -> BestResponseResult:
    names = list(robot_names)
    n = len(names)
    fork_fn = fork_fn or env.fork
    cand_by_robot = {r: {int(c.frontier_index): tuple(map(float, c.target_xy)) for c in candidates.get(r, ())}
                     for r in names}
    xy_of = {}
    for r in names:
        xy_of.update(cand_by_robot[r])
    cache: Dict[Tuple[int, ...], Tuple[float, float, float]] = {}
    outcome_of: Dict[Tuple[int, ...], np.ndarray] = {}
    outcome_leg_of: Dict[Tuple[int, ...], np.ndarray] = {}

    def value(joint: Tuple[int, ...]) -> float:
        if joint in cache:
            return cache[joint][0]
        first = {names[i]: (None if joint[i] < 0 else xy_of[joint[i]]) for i in range(n)}
        v = rollout_value(fork_fn, names, first, horizon, path_weight)
        cache[joint] = (v, 0.0, 0.0)
        if _LAST_OUTCOME is not None:
            outcome_of[joint] = _LAST_OUTCOME
        if _LAST_OUTCOME_LEG is not None:
            outcome_leg_of[joint] = _LAST_OUTCOME_LEG
        return v

    # initial joint action: distance Hungarian restricted to each robot's shortlist
    pos = np.asarray([np.asarray(env.robot_positions_dict[r], float)[:2] for r in names])
    cols = sorted(xy_of)
    big = 1e6
    cost = np.full((n, max(len(cols), 1)), big)
    for i, r in enumerate(names):
        for j, f in enumerate(cols):
            if f in cand_by_robot[r]:
                cost[i, j] = float(np.hypot(*(pos[i] - np.asarray(xy_of[f]))))
    joint = [-1] * n
    if cols:
        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            if cost[i, j] < big:
                joint[i] = cols[j]
    # robots left idle (more robots than frontiers) take their nearest shortlisted frontier
    for i, r in enumerate(names):
        if joint[i] < 0 and cand_by_robot[r]:
            joint[i] = min(cand_by_robot[r], key=lambda f: np.hypot(*(pos[i] - np.asarray(xy_of[f]))))
    init_joint = tuple(joint)
    best_v = value(init_joint)
    q = torch.full((n, int(num_frontiers)), float("-inf"))
    evaluated = torch.zeros((n, int(num_frontiers)), dtype=torch.bool)
    outcome = torch.zeros((n, int(num_frontiers), 3), dtype=torch.float32)
    outcome_mask = torch.zeros((n, int(num_frontiers)), dtype=torch.bool)
    outcome_leg = torch.zeros((n, int(num_frontiers), 3), dtype=torch.float32)
    changes, used_passes = 0, 0
    for p in range(max(int(passes), 1)):
        used_passes = p + 1
        changed = False
        for i, r in enumerate(names):
            best_trial, best_trial_v = tuple(joint), best_v
            for f in cand_by_robot[r]:
                trial = list(joint)
                holder = next((k for k in range(n) if k != i and trial[k] == f), None)
                if holder is not None and f in cand_by_robot[names[holder]]:
                    trial[holder] = joint[i] if joint[i] in cand_by_robot[names[holder]] else -1
                trial[i] = f
                v = value(tuple(trial))
                if 0 <= f < int(num_frontiers):
                    q[i, f] = v
                    evaluated[i, f] = True
                    oc = outcome_of.get(tuple(trial))
                    if oc is not None and i < oc.shape[0]:
                        # same conditional semantics as q[i, f]: robot i's own outcome in the
                        # last trial where it was sent to f (teammates at the then-current joint)
                        outcome[i, f] = torch.as_tensor(oc[i])
                        outcome_mask[i, f] = True
                    ol = outcome_leg_of.get(tuple(trial))
                    if ol is not None and i < ol.shape[0]:
                        outcome_leg[i, f] = torch.as_tensor(ol[i])
                if v > best_trial_v + 1e-9:
                    best_trial, best_trial_v = tuple(trial), v
            if best_trial != tuple(joint):
                joint, best_v, changed = list(best_trial), best_trial_v, True
                changes += 1
        if not changed:
            break
    return BestResponseResult(
        assignment=list(joint), scores=q, evaluated=evaluated,
        debug={"oracle_kind": "best_response", "robot_count": n, "horizon": int(horizon),
               "passes_used": used_passes, "changes": changes, "rollouts": len(cache),
               "init_value": float(cache[init_joint][0]), "final_value": float(best_v),
               "init_joint": list(init_joint), "final_joint": list(joint),
               "_trials": {k: float(v[0]) for k, v in cache.items()},
               "_outcome": outcome if bool(outcome_mask.any()) else None, "_outcome_mask": outcome_mask,
               "_outcome_leg": outcome_leg if outcome_leg_of else None},
    )


@dataclass
class _Cand:
    frontier_index: int
    target_xy: Tuple[float, float]


def attach_best_response_sidecar(sample: Dict[str, Any], *, builder: Callable[[Sequence[Any]], Any],
                                 robot_names: Sequence[str], selected_targets: Mapping[str, Sequence[Any]],
                                 num_frontiers: int, horizon: int, passes: int) -> Dict[str, Any]:
    """Add br_teacher_scores / br_teacher_assignment / br_evaluated_mask to a collector sample.

    ``builder([])`` must return an isolated env at the decision state (the collector's
    planner env builder); every rollout uses its own fresh branch.
    """
    root = builder([])
    try:
        # every robot gets its nearest valid frontiers (so no teammate is frozen idle in
        # the rollouts), merged with the collector's own labelled candidates
        from graph_scorer.teacher.oracle_headroom import _valid_mask_from_env, select_frontier_candidates
        shortlist = int(os.environ.get("BR_SHORTLIST", "4"))
        vm = _valid_mask_from_env(root, robot_names=robot_names, num_frontiers=int(num_frontiers))
        near = select_frontier_candidates(root, robot_names=robot_names, valid_mask=vm, shortlist=shortlist)
        cands = {}
        for r in robot_names:
            merged = {int(c.frontier_index): (float(c.target_xy[0]), float(c.target_xy[1])) for c in near.get(r, ())}
            for f, xy in selected_targets.get(r, ()):
                if 0 <= int(f) < int(num_frontiers):
                    merged.setdefault(int(f), (float(xy[0]), float(xy[1])))
            cands[r] = [_Cand(f, xy) for f, xy in merged.items()]
        res = best_response_plan(root, robot_names=robot_names, candidates=cands, num_frontiers=num_frontiers,
                                 horizon=horizon, passes=passes, fork_fn=lambda: builder([]))
    finally:
        close = getattr(root, "close", None)
        if callable(close):
            close()
    sample["br_teacher_scores"] = res.scores
    sample["br_teacher_assignment"] = torch.as_tensor(res.assignment, dtype=torch.long)
    sample["br_evaluated_mask"] = res.evaluated
    oc = res.debug.pop("_outcome", None)
    ocm = res.debug.pop("_outcome_mask", None)
    ol = res.debug.pop("_outcome_leg", None)
    if oc is not None:
        # privileged per-pair regression targets.  v12d: aux_blindspot_outcome = the robot's OWN leg to the
        # frontier (pair-attributable); the whole H-step team window is kept as aux_blindspot_outcome_window
        if ol is not None and os.environ.get("BR_OUTCOME_OWN_LEG", "1") == "1":
            sample["aux_blindspot_outcome"] = ol
            sample["aux_blindspot_outcome_window"] = oc
            sample["aux_blindspot_outcome_semantics"] = "own_leg_v12d"
        else:
            sample["aux_blindspot_outcome"] = oc
        sample["aux_blindspot_outcome_mask"] = ocm
        sample["aux_blindspot_outcome_fields"] = list(OUTCOME_FIELDS)
    trials = res.debug.pop("_trials", {})
    if trials:
        sample["br_trial_joints"] = torch.as_tensor([list(j) for j in trials], dtype=torch.long)
        sample["br_trial_values"] = torch.as_tensor([v for v in trials.values()], dtype=torch.float32)
    sample.setdefault("meta", {})["best_response"] = res.debug
    # context so the executed joint can be valued after the execute policy has chosen it
    return {"builder": builder, "robot_names": list(robot_names), "horizon": int(horizon),
            "num_frontiers": int(num_frontiers)}


def evaluate_executed_joint(sample: Dict[str, Any], ctx: Mapping[str, Any],
                            execute_target_map: Mapping[str, Any], execute_meta: Mapping[str, Any]) -> None:
    """Value the joint action the execute policy actually took (same rollout as the BR trials).

    Stores br_exec_joint [N], br_exec_value and the BR regret of the executed joint
    (best trial value - executed value); used for the trust-region filter of on-policy data.
    """
    names = list(ctx["robot_names"])
    joint = []
    for n in names:
        m = execute_meta.get(n) if isinstance(execute_meta, Mapping) else None
        joint.append(int((m or {}).get("chosen_frontier_index", -1)) if isinstance(m, Mapping) else -1)
    first = {n: (None if execute_target_map.get(n) is None else tuple(map(float, execute_target_map[n]))) for n in names}
    v = rollout_value(lambda: ctx["builder"]([]), names, first, int(ctx["horizon"]))
    sample["br_exec_joint"] = torch.as_tensor(joint, dtype=torch.long)
    sample["br_exec_value"] = float(v)
    best = float(sample["br_trial_values"].max()) if "br_trial_values" in sample else float(v)
    sample.setdefault("meta", {}).setdefault("best_response", {})["exec_regret"] = max(best - float(v), 0.0)
