"""v11 dual-teacher targets: improved joint (rollout) teacher + frozen RL teacher.

Env-gated, default off.  With the defaults (BR_FIELD_PREFIX=br, DUAL_RL_W=0) every
function here reproduces the v10 inline code in teacher_trainer.py bit for bit
(see tests/test_dual_teacher_v11.py).

Fields read from a sample (prefix P = BR_FIELD_PREFIX, "br" or "br2"):
  P_teacher_scores [N,M]   conditional rollout values, -inf where not evaluated
  P_evaluated_mask [N,M]   cells the joint teacher evaluated
  P_teacher_assignment [N] converged joint action (-1 idle)
  P_trial_joints [T,N], P_trial_values [T]   (whole-assignment contrast)
  meta["best_response"] (init_value, final_value) or meta["best_response_v2"] (base_value, final_value)
  rl_teacher_logits [N,M], rl_teacher_valid_mask [N,M]  (only when DUAL_RL_W > 0)

Target construction (row r, valid cells V_r, evaluated cells E_r, scale s):
  B = rownorm(q on E_r) in [-s, 0]; B = -1.5 s on V_r \\ E_r        (v10 semantics)
  R = rownorm(RL logits on V_r & rl_valid) in [-s, 0]; -1.5 s elsewhere on V_r
  T = (1 - w) B + w R                                               (w = DUAL_RL_W)
  assignment = P_teacher_assignment if w == 0 else Hungarian(T)
Anchor blend (BR_ANCHOR_W = a, anchor rownorm A, w_eff = a or 0 by BR_GAIN_MIN):
  evaluated cells:   w_eff T + (1 - w_eff) A
  unevaluated cells: BR_UNEVAL_ANCHOR=1 replaces only the joint teacher's share by the
                     anchor:  w_eff (w R + (1 - w) A) + (1 - w_eff) A   (== A when w == 0,
                     i.e. exactly the v10 fix); otherwise the plain blend.
"""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Tuple

import torch


def br_prefix() -> str:
    p = os.environ.get("BR_FIELD_PREFIX", "br").strip()
    if p not in {"br", "br2"}:
        raise ValueError(f"BR_FIELD_PREFIX must be br or br2, got {p!r}")
    return p


def dual_rl_weight() -> float:
    w = float(os.environ.get("DUAL_RL_W", "0") or 0.0)
    if not 0.0 <= w <= 1.0:
        raise ValueError("DUAL_RL_W must be in [0, 1]")
    return w


def br_field(sample: Mapping[str, Any], name: str, prefix: Optional[str] = None):
    return sample.get(f"{prefix or br_prefix()}_{name}")


def br_gain(sample: Mapping[str, Any], prefix: Optional[str] = None) -> float:
    prefix = prefix or br_prefix()
    meta = sample.get("meta") or {}
    if prefix == "br2":
        m = meta.get("best_response_v2") or {}
        return float(m.get("final_value", 0.0)) - float(m.get("base_value", 0.0))
    m = meta.get("best_response") or {}
    return float(m.get("final_value", 0.0)) - float(m.get("init_value", 0.0))


def rownorm_on_mask(values: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor, scale: float) -> torch.Tensor:
    """v10 row normalisation: masked cells -> (v - max) / max(max - min, 1e-4) * scale,
    valid-but-unmasked -> -1.5 scale, invalid -> -1e9."""
    out = torch.full_like(values, -1e9)
    out[valid] = -1.5 * scale
    for r in range(values.shape[0]):
        if bool(mask[r].any()):
            row = values[r][mask[r]]
            hi, lo = float(row.max()), float(row.min())
            out[r][mask[r]] = (row - hi) / max(hi - lo, 1e-4) * scale
    return out


def _hungarian(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    from scipy.optimize import linear_sum_assignment

    cost = (-scores).detach().cpu().double().numpy()
    cost[~valid.cpu().numpy()] = 1e6
    rows, cols = linear_sum_assignment(cost)
    a = torch.full((scores.shape[0],), -1, dtype=torch.long)
    for r, c in zip(rows, cols):
        if bool(valid[r, c]):
            a[r] = int(c)
    return a


def dual_teacher_targets(sample: Mapping[str, Any], valid_mask: torch.Tensor, *, scale: float,
                         prefix: Optional[str] = None, w_rl: Optional[float] = None
                         ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Returns (teacher_scores [N,M] cpu, teacher_assignment [N] cpu, rl_rownorm or None)."""
    prefix = prefix or br_prefix()
    w = dual_rl_weight() if w_rl is None else float(w_rl)
    vm = torch.as_tensor(valid_mask).detach().to("cpu", dtype=torch.bool)
    q = torch.as_tensor(sample[f"{prefix}_teacher_scores"], dtype=torch.float32)
    m = torch.as_tensor(sample[f"{prefix}_evaluated_mask"], dtype=torch.bool)
    if vm.dim() == 1:
        vm = vm.unsqueeze(0).expand_as(m)
    m = m & vm & torch.isfinite(q)
    b = rownorm_on_mask(q, m, vm, scale)
    a = torch.as_tensor(sample[f"{prefix}_teacher_assignment"], dtype=torch.long).clone()
    for r in range(a.numel()):
        if a[r] < 0 or a[r] >= m.shape[1] or not bool(m[r, a[r]]):
            a[r] = -1
    if w <= 0.0:
        return b, a, None
    if sample.get("rl_teacher_logits") is None:
        raise KeyError("DUAL_RL_W > 0 but the sample has no rl_teacher_logits (run the v11 relabel)")
    logits = torch.as_tensor(sample["rl_teacher_logits"], dtype=torch.float32)
    rl_valid = torch.as_tensor(sample.get("rl_teacher_valid_mask", torch.isfinite(logits)), dtype=torch.bool)
    if logits.shape != q.shape or rl_valid.shape != q.shape:
        raise ValueError(f"rl_teacher_logits shape {tuple(logits.shape)} != teacher {tuple(q.shape)}")
    rmask = vm & rl_valid & torch.isfinite(logits)
    rn = rownorm_on_mask(logits, rmask, vm, scale)
    t = torch.full_like(b, -1e9)
    t[vm] = (1.0 - w) * b[vm] + w * rn[vm]
    return t, _hungarian(t, vm), rn


def anchor_blend(teacher: torch.Tensor, anchor_rownorm_rows, valid: torch.Tensor, *, w_eff: float,
                 evaluated: Optional[torch.Tensor] = None, uneval_anchor: bool = False,
                 rl_rownorm: Optional[torch.Tensor] = None, w_rl: float = 0.0) -> torch.Tensor:
    """Row-wise blend; anchor_rownorm_rows[r] is the anchor rownorm over valid[r] cells."""
    blended = torch.full_like(teacher, -1e9)
    for r in range(teacher.shape[0]):
        m = valid[r]
        if not bool(m.any()):
            continue
        an = anchor_rownorm_rows[r]
        blended[r][m] = w_eff * teacher[r][m] + (1.0 - w_eff) * an
        if uneval_anchor and evaluated is not None:
            ev = evaluated[r][m]
            if w_rl > 0.0 and rl_rownorm is not None:
                unev = w_eff * (w_rl * rl_rownorm[r][m] + (1.0 - w_rl) * an) + (1.0 - w_eff) * an
            else:
                unev = an
            blended[r][m] = torch.where(ev, blended[r][m], unev)
    return blended
