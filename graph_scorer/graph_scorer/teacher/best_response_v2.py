"""Multiagent rollout teacher v2 (one-robot-at-a-time rollout over a strong base policy).

Differences to ``best_response.py`` (v1), each motivated by the closed-loop diagnosis:

1. Base policy.  v1 values every trial joint with a nearest-frontier Hungarian
   continuation and starts the coordinate ascent from the distance-Hungarian joint.
   v2 starts from the joint action of a *base policy* pi and uses the same pi as the
   continuation inside every forked rollout.  With a deterministic simulator and a
   rollout to the episode deadline, Q_pi(x, a_final) >= Q_pi(x, pi(x)) = J_pi(x) at
   every state, which is the multiagent-rollout cost-improvement property
   (Bertsekas 2020): the closed-loop teacher is no worse than pi.  Base policies:
     rule     -- the closed-loop ``hungarian_rule`` arm, decoded exactly as the
                 evaluator does (cheap; statistically tied with the champion).
     nearest  -- v1's nearest-frontier Hungarian continuation (for ablation).
     champion -- the champion scorer through the evaluator's own decision function
                 (exact but ~2 orders of magnitude slower per rollout step).
2. Horizon / value.  v1: mean union coverage over H=8 macro steps.  v2: roll out to the
   episode deadline (remaining macro steps, capped by ``hmax``), stop the branch as
   the evaluator does (fused coverage >= stop), credit coverage 1.0 for the steps
   after completion, and add ``reach_bonus`` if the branch completes.  This is the
   coverage-AUC-to-deadline with completion credit, i.e. the closed-loop objective.
3. Candidates.  v1: 4 nearest frontiers.  v2: k_near nearest + k_util highest
   rule-utility + k_large largest clusters + the base action, so far / large
   frontiers are evaluated too and the evaluated set is not systematically near.

Cost per decision: 1 + passes * sum_i (|C_i| - 1) rollouts of <= hmax macro steps
(memoised), i.e. linear in the number of robots.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from graph_scorer.teacher.best_response import nearest_hungarian_targets, union_true_coverage

_ERB = None


def _erb():
    """Lazy import of the evaluator module (scripts/ is not a package)."""
    global _ERB
    if _ERB is None:
        scripts = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import evaluate_rollout_behavior as erb  # noqa: E402
        _ERB = erb
    return _ERB


@dataclass
class BR2Config:
    base: str = "rule"            # rule | nearest | champion
    hmax: int = 30                # cap on rollout macro steps
    max_steps: int = 30           # episode deadline (macro steps)
    stop_coverage: float = 0.95   # evaluator stop rule on fused coverage
    reach_bonus: float = 0.1
    k_near: int = 3
    k_util: int = 2
    k_large: int = 1
    passes: int = 1
    multistart: int = 0           # 1: also try the distance-Hungarian and nearest-Hungarian joints as starts
    rule_beta: float = 1.0
    rule_visibility_radius_m: float = 3.0

    @classmethod
    def from_env(cls, **overrides: Any) -> "BR2Config":
        c = cls(
            base=os.environ.get("BR2_BASE", "rule"),
            hmax=int(os.environ.get("BR2_HMAX", "30")),
            max_steps=int(os.environ.get("BR2_MAX_STEPS", "30")),
            stop_coverage=float(os.environ.get("BR2_STOP", "0.95")),
            reach_bonus=float(os.environ.get("BR2_REACH_BONUS", "0.1")),
            k_near=int(os.environ.get("BR2_K_NEAR", "3")),
            k_util=int(os.environ.get("BR2_K_UTIL", "2")),
            k_large=int(os.environ.get("BR2_K_LARGE", "1")),
            passes=int(os.environ.get("BR2_PASSES", "1")),
            multistart=int(os.environ.get("BR2_MULTISTART", "0")),
        )
        for k, v in overrides.items():
            setattr(c, k, v)
        return c


# ----------------------------------------------------------------------------- base policies
class BasePolicy:
    name = "base"

    def act(self, env: Any, prev_targets: Mapping[str, Any], step_index: int) -> Optional[Dict[str, Any]]:
        """Return the executed target map {robot: (x, y) | None} or None (no assignment = episode ends)."""
        raise NotImplementedError

    def joint(self, env: Any, prev_targets: Mapping[str, Any], step_index: int) -> Tuple[Optional[Dict[str, Any]], List[int]]:
        tm = self.act(env, prev_targets, step_index)
        return tm, _targets_to_joint(env, tm)


class NearestPolicy(BasePolicy):
    name = "nearest"

    def act(self, env, prev_targets, step_index):
        return nearest_hungarian_targets(env)


class EvaluatorPolicy(BasePolicy):
    """Exactly the closed-loop arm's decision: evaluator._predict_assignment + execution target map."""

    def __init__(self, scorer: str, *, model: Any = None, aux_contract: Any = None,
                 visual_runtime: Any = None, switch_penalty_alpha: float = 0.0,
                 beta: float = 1.0, visibility_radius_m: float = 3.0):
        self.scorer = scorer
        self.name = scorer if scorer != "model" else "champion"
        self.model = model
        self.aux_contract = aux_contract
        self.visual_runtime = visual_runtime
        self.alpha = float(switch_penalty_alpha)
        self.beta = float(beta)
        self.vis_r = float(visibility_radius_m)
        self.device = torch.device("cpu")
        self.calls = 0
        self.seconds = 0.0

    def act(self, env, prev_targets, step_index):
        erb = _erb()
        names = list(env.robot_names)
        t0 = time.perf_counter()
        kw = dict(scorer=self.scorer, assignment_decode="hungarian", baseline_beta=self.beta,
                  baseline_visibility_radius_m=self.vis_r, eval_seed=0, step_index=int(step_index),
                  previous_target_xy=[prev_targets.get(n) for n in names])
        if self.scorer == "model":
            kw.update(switch_penalty_alpha=self.alpha, switch_penalty_mode="const", switch_penalty_const=0.15,
                      aux_contract=self.aux_contract, visual_belief_runtime=self.visual_runtime,
                      visual_decision_id=f"br2:{id(env)}:{int(step_index)}")
        assignments, _, _, info = erb._predict_assignment(env, self.model, self.device, **kw)
        tm = erb._rollout_execution_target_map(env, names, assignments, info)
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        return tm


def load_champion_policy(model_path: str, *, camera: str = "camera_off") -> EvaluatorPolicy:
    """Champion as base policy.  camera_off: map-only belief (Lite env, no frame).

    camera='on' requires a visual runtime that has been fed RGB-D frames by a Habitat
    env; forked Lite branches cannot render, so the branch belief can only reuse the
    root's causal frames (documented approximation, not used in the v11 labels).
    """
    erb = _erb()
    model, aux = erb._load_model(model_path, torch.device("cpu"))
    model.eval()
    vr = None
    if camera == "camera_off":
        erb._apply_spatial_completion_intervention(model, "camera_off")
        from graph_scorer.runtime_visual_belief import RuntimeVisualWorldBelief
        W = "/data/e1b_work/frozen_artifacts"
        vr = RuntimeVisualWorldBelief.from_segformer(
            os.environ.get("BR2_SEGFORMER", f"{W}/segformer-b0-finetuned-ade-512-512/489d5cd81a0b59fab9b7ea758d3548ebe99677da"),
            os.environ.get("BR2_ONTOLOGY", f"{W}/visual_ontology/icfm_indoor16_exact_label_v1.json"), device="cpu")
        vr.map_only = True
    return EvaluatorPolicy("model", model=model, aux_contract=aux, visual_runtime=vr, switch_penalty_alpha=1.0)


def make_base_policy(cfg: BR2Config) -> BasePolicy:
    if cfg.base == "nearest":
        return NearestPolicy()
    if cfg.base == "rule":
        return EvaluatorPolicy("hungarian_rule", beta=cfg.rule_beta, visibility_radius_m=cfg.rule_visibility_radius_m)
    if cfg.base == "champion":
        return load_champion_policy(os.environ.get("BR2_CHAMPION", "/data/e1b_work/scale/br/champion_noccsh.pt"),
                                    camera=os.environ.get("BR2_CAMERA", "camera_off"))
    raise ValueError(f"unknown BR2 base policy {cfg.base!r}")


# ----------------------------------------------------------------------------- helpers
def _frontier_xy(env: Any) -> np.ndarray:
    fr = list(getattr(env, "selected_frontiers", []) or [])
    return np.asarray([[float(f.centroid.x), float(f.centroid.y)] for f in fr], float).reshape(-1, 2)


def _targets_to_joint(env: Any, tm: Optional[Mapping[str, Any]], tol: float = 1e-4) -> List[int]:
    names = list(env.robot_names)
    if tm is None:
        return [-1] * len(names)
    cen = _frontier_xy(env)
    out = []
    for n in names:
        t = tm.get(n)
        if t is None or cen.shape[0] == 0:
            out.append(-1)
            continue
        d = np.hypot(cen[:, 0] - float(t[0]), cen[:, 1] - float(t[1]))
        j = int(np.argmin(d))
        out.append(j if d[j] <= tol else -1)
    return out


def fused_coverage(env: Any) -> float:
    return float(getattr(env, "coverage_rate", 0.0))


def _cell_counts(env: Any) -> np.ndarray:
    erb = _erb()
    fr = list(getattr(env, "selected_frontiers", []) or [])
    return np.asarray([float(erb._frontier_cell_count(f) or 0.0) for f in fr], float)


def build_shortlist(env: Any, robot_names: Sequence[str], valid_mask: torch.Tensor, base_joint: Sequence[int],
                    cfg: BR2Config) -> Dict[str, List[int]]:
    """k nearest + k highest rule utility + k largest clusters + the base action, per robot."""
    erb = _erb()
    names = list(robot_names)
    m = int(valid_mask.shape[1])
    cen = _frontier_xy(env)[:m]
    pos = np.asarray([np.asarray(env.robot_positions_dict[n], float)[:2] for n in names])
    util = None
    if cfg.k_util > 0 and m > 0:
        util, _ = erb._classical_baseline_scores(env, names, m, valid_mask, scorer="hungarian_rule",
                                                 beta=cfg.rule_beta, visibility_radius_m=cfg.rule_visibility_radius_m,
                                                 seed=0, step_index=0)
        util = util.numpy()
    counts = _cell_counts(env)[:m] if cfg.k_large > 0 else None
    out: Dict[str, List[int]] = {}
    for i, n in enumerate(names):
        valid = [j for j in range(m) if bool(valid_mask[i, j])]
        chosen: List[int] = []

        def add(js):
            for j in js:
                if j in valid and j not in chosen:
                    chosen.append(int(j))

        if base_joint[i] >= 0:
            add([int(base_joint[i])])
        if valid:
            d = np.hypot(cen[valid, 0] - pos[i, 0], cen[valid, 1] - pos[i, 1])
            add([valid[k] for k in np.argsort(d, kind="stable")[: cfg.k_near]])
            if util is not None:
                u = util[i, valid]
                add([valid[k] for k in np.argsort(-u, kind="stable")[: cfg.k_util]])
            if counts is not None:
                c = counts[valid]
                add([valid[k] for k in np.argsort(-c, kind="stable")[: cfg.k_large]])
        out[n] = chosen
    return out


# ----------------------------------------------------------------------------- renderer-free guard
def assert_renderer_free(branch: Any) -> None:
    """Privileged teacher rollouts never render: every fork must be the Lite map-only path.

    ``MultiLiteVisualEnv.fork`` drops the Habitat simulator, the IPC vision client and the
    Habitat lidar; a Lite env has none to begin with.  Anything else is a hard error.
    """
    vis = getattr(branch, "visual_env", None)
    bad = []
    if vis is None:
        bad.append("no visual_env")
    else:
        if str(getattr(vis, "_render_mode", "none")) != "none":
            bad.append(f"render_mode={getattr(vis, '_render_mode', None)!r}")
        if getattr(vis, "_sim", None) is not None:
            bad.append("habitat simulator attached")
        if getattr(vis, "_vision_client", None) is not None:
            bad.append("vision IPC client attached")
        if bool(getattr(vis, "_use_habitat_lidar_observation", False)):
            bad.append("habitat lidar observation enabled")
    if bad:
        raise AssertionError("BR2 rollout branch is not renderer-free: " + "; ".join(bad))


def assert_map_only_base(base: "BasePolicy") -> None:
    vr = getattr(base, "visual_runtime", None)
    if vr is not None and not bool(getattr(vr, "map_only", False)):
        raise AssertionError("BR2 base policy must use the map-only (camera_off) belief inside rollouts")
    model = getattr(base, "model", None)
    if model is not None and vr is not None and not bool(getattr(model, "camera_off_intervention", False)):
        raise AssertionError("BR2 champion base policy must carry the camera_off intervention")


# ----------------------------------------------------------------------------- rollout value
def rollout_value_v2(fork_fn: Callable[[], Any], names: Sequence[str], first: Mapping[str, Any],
                     base: BasePolicy, *, step_index: int, horizon: int, cfg: BR2Config) -> Dict[str, float]:
    """First joint action, then the base policy to the deadline; completion-aware value."""
    branch = fork_fn()
    assert_renderer_free(branch)
    covs: List[float] = []
    completed = False
    t_steps = 0
    try:
        path0 = float(getattr(branch, "path_length_meters", 0.0))
        tm = dict(first)
        prev = dict(first)
        for k in range(max(int(horizon), 1)):
            if k > 0:
                if fused_coverage(branch) >= cfg.stop_coverage:
                    completed = True
                    break
                tm = base.act(branch, prev, step_index + k)
                if tm is None:          # the evaluator would terminate here (no assignment)
                    break
            branch.step_targets(tm)
            t_steps += 1
            prev = dict(tm)
            covs.append(union_true_coverage(branch))
        if not completed and fused_coverage(branch) >= cfg.stop_coverage:
            completed = True
        path_m = max(float(getattr(branch, "path_length_meters", path0)) - path0, 0.0)
    finally:
        close = getattr(branch, "close", None)
        if callable(close):
            close()
    h = max(int(horizon), 1)
    tail = 1.0 if completed else covs[-1]
    seq = covs + [tail] * (h - len(covs))
    value = float(np.mean(seq[:h])) + (float(cfg.reach_bonus) if completed else 0.0)
    return {"value": value, "completed": float(completed), "final_cov": float(covs[-1]),
            "steps": float(t_steps), "path_m": float(path_m)}


@dataclass
class BR2Result:
    assignment: List[int]
    target_map: Dict[str, Any]
    scores: torch.Tensor
    evaluated: torch.Tensor
    debug: Dict[str, Any] = field(default_factory=dict)


def br2_plan(env: Any, *, robot_names: Sequence[str], valid_mask: torch.Tensor, step_index: int,
             base: BasePolicy, cfg: BR2Config, prev_targets: Optional[Mapping[str, Any]] = None,
             fork_fn: Optional[Callable[[], Any]] = None) -> BR2Result:
    t_start = time.perf_counter()
    names = list(robot_names)
    n = len(names)
    m = int(valid_mask.shape[1])
    fork_fn = fork_fn or env.fork
    prev_targets = dict(prev_targets or {nm: None for nm in names})
    cen = _frontier_xy(env)
    horizon = max(1, min(int(cfg.hmax), int(cfg.max_steps) - int(step_index)))

    assert_map_only_base(base)
    base_tm, base_joint = base.joint(env, prev_targets, step_index)
    if base_tm is None:
        base_tm = {nm: None for nm in names}
    cands = build_shortlist(env, names, valid_mask, base_joint, cfg)
    xy_of = {j: (float(cen[j, 0]), float(cen[j, 1])) for j in range(min(m, cen.shape[0]))}

    cache: Dict[Tuple[int, ...], Dict[str, float]] = {}

    def first_of(joint: Tuple[int, ...]) -> Dict[str, Any]:
        out = {}
        for i, nm in enumerate(names):
            if joint[i] == base_joint[i]:
                out[nm] = base_tm.get(nm)    # keep the base policy's exact executed target (KEEP semantics)
            else:
                out[nm] = None if joint[i] < 0 else xy_of[joint[i]]
        return out

    def value(joint: Tuple[int, ...]) -> float:
        if joint not in cache:
            cache[joint] = rollout_value_v2(fork_fn, names, first_of(joint), base,
                                            step_index=step_index, horizon=horizon, cfg=cfg)
        return cache[joint]["value"]

    joint = list(base_joint)
    base_key = tuple(base_joint)
    best_v = value(base_key)
    starts_tried = 0
    if int(cfg.multistart) > 0:
        # Alternative complete joints (accepted only if strictly better than the base joint,
        # so the cost-improvement argument is unchanged): v1's distance-Hungarian start over
        # the shortlist and the nearest-frontier Hungarian joint.
        from scipy.optimize import linear_sum_assignment as _lsa
        pos = np.asarray([np.asarray(env.robot_positions_dict[nm], float)[:2] for nm in names])
        cols = sorted({f for nm in names for f in cands[nm]})
        alts = []
        if cols:
            cost = np.full((n, len(cols)), 1e6)
            for i, nm in enumerate(names):
                for jj, f in enumerate(cols):
                    if f in cands[nm]:
                        cost[i, jj] = float(np.hypot(*(pos[i] - np.asarray(xy_of[f]))))
            ri, ci = _lsa(cost)
            alt = [-1] * n
            for i, jj in zip(ri, ci):
                if cost[i, jj] < 1e6:
                    alt[i] = cols[jj]
            for i, nm in enumerate(names):
                if alt[i] < 0 and cands[nm]:
                    alt[i] = min(cands[nm], key=lambda f: np.hypot(*(pos[i] - np.asarray(xy_of[f]))))
            alts.append(tuple(alt))
        alts.append(tuple(_targets_to_joint(env, nearest_hungarian_targets(env))))
        for alt in alts:
            if alt == tuple(joint) or all(a < 0 for a in alt):
                continue
            starts_tried += 1
            v = value(alt)
            if v > best_v + 1e-9:
                joint, best_v = list(alt), v
    q = torch.full((n, m), float("-inf"))
    evaluated = torch.zeros((n, m), dtype=torch.bool)
    for i in range(n):
        if 0 <= base_joint[i] < m:
            q[i, base_joint[i]] = cache[base_key]["value"]
            evaluated[i, base_joint[i]] = True
    if tuple(joint) != base_key:        # a multistart joint replaced the base joint
        for i in range(n):
            if 0 <= joint[i] < m:
                q[i, joint[i]] = best_v
                evaluated[i, joint[i]] = True
    changes, used_passes = 0, 0
    for p in range(max(int(cfg.passes), 1)):
        used_passes = p + 1
        changed = False
        for i in range(n):
            best_trial, best_trial_v = tuple(joint), best_v
            for f in cands[names[i]]:
                trial = list(joint)
                if trial[i] == f:
                    v = best_v
                else:
                    holder = next((k for k in range(n) if k != i and trial[k] == f), None)
                    if holder is not None and (joint[i] in cands[names[holder]] or joint[i] < 0):
                        trial[holder] = joint[i]
                    trial[i] = f
                    v = value(tuple(trial))
                if 0 <= f < m:
                    q[i, f] = v
                    evaluated[i, f] = True
                if v > best_trial_v + 1e-9:
                    best_trial, best_trial_v = tuple(trial), v
            if best_trial != tuple(joint):
                joint, best_v, changed = list(best_trial), best_trial_v, True
                changes += 1
        if not changed:
            break
    final_tm = first_of(tuple(joint))
    return BR2Result(
        assignment=list(joint), target_map=final_tm, scores=q, evaluated=evaluated,
        debug={"oracle_kind": "best_response_v2", "base": base.name, "robot_count": n, "horizon": int(horizon),
               "step_index": int(step_index), "passes_used": used_passes, "changes": changes,
               "rollouts": len(cache), "base_value": float(cache[base_key]["value"]), "final_value": float(best_v),
               "base_completed": float(cache[base_key]["completed"]),
               "final_completed": float(cache[tuple(joint)]["completed"]),
               "base_joint": list(base_joint), "final_joint": list(joint),
               "shortlist_sizes": [len(cands[nm]) for nm in names], "starts_tried": int(starts_tried),
               "seconds": float(time.perf_counter() - t_start),
               "rollout_steps": float(sum(c["steps"] for c in cache.values())),
               "_trials": {k: float(v["value"]) for k, v in cache.items()}},
    )


_BASE_CACHE: Dict[str, BasePolicy] = {}


def cached_base_policy(cfg: BR2Config) -> BasePolicy:
    key = cfg.base
    if key not in _BASE_CACHE:
        _BASE_CACHE[key] = make_base_policy(cfg)
    return _BASE_CACHE[key]


def attach_br2_sidecar(sample: Dict[str, Any], *, root_env: Any, robot_names: Sequence[str], step_index: int,
                       prev_targets: Optional[Mapping[str, Any]] = None, cfg: Optional[BR2Config] = None) -> Dict[str, Any]:
    """Collector hook (online labelling, e.g. the camera-on re-collection): attach br2_* fields.

    ``root_env`` is the decision-state env; it may be the camera-on visual env -- every rollout is
    a ``fork()`` and is asserted renderer-free (Lite map-only), so the teacher never renders.
    """
    cfg = cfg or BR2Config.from_env()
    base = cached_base_policy(cfg)
    m = int(torch.as_tensor(sample["action_mask"]).shape[1])
    vm = _erb()._valid_mask(root_env, list(robot_names), m)
    res = br2_plan(root_env, robot_names=robot_names, valid_mask=vm, step_index=int(step_index), base=base,
                   cfg=cfg, prev_targets=prev_targets)
    trials = res.debug.pop("_trials", {})
    sample["br2_teacher_scores"] = res.scores
    sample["br2_teacher_assignment"] = torch.as_tensor(res.assignment, dtype=torch.long)
    sample["br2_evaluated_mask"] = res.evaluated
    sample["br2_base_joint"] = torch.as_tensor(res.debug["base_joint"], dtype=torch.long)
    if trials:
        sample["br2_trial_joints"] = torch.as_tensor([list(j) for j in trials], dtype=torch.long)
        sample["br2_trial_values"] = torch.as_tensor(list(trials.values()), dtype=torch.float32)
    sample.setdefault("meta", {})["best_response_v2"] = {**res.debug, "br2_config": dict(cfg.__dict__)}
    return sample
