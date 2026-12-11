"""Looped pair-grid refiner: team-size-agnostic interaction between robot-frontier pairs.

The champion scores every (robot i, frontier j) pair independently and leaves all
coordination to the Hungarian decode.  This module lets the pair representations
talk to each other with one weight-shared block applied T times (a looped
transformer), so the same parameters run for any team size N and frontier count M:

  row attention     pair (i, j) attends over the other frontiers j' of robot i
  column attention  pair (i, j) attends over the other robots i' competing for j
  claim message     a tentative soft assignment P (Sinkhorn over the masked grid) is
                    computed from the current state; each pair receives how strongly
                    the other robots claim frontier j and frontiers near j
                    (sum_{k != i} sum_j' P[k, j'] * exp(-d(j, j') / sigma))
  feed-forward

Size generalization choices (each one removes a quantity whose scale depends on N or M):
  * attention logits are multiplied by log(n_keys) / log(reference_keys)
    (entropy-invariant scaling, so attention does not flatten when N or M grows);
  * the claim features are sums of assignment mass, not means or (N-1)-normalised counts;
  * the loop count grows with the problem size: T = base_loops + ceil(log2(max(N, 2))) - 1
    unless an explicit loop count is passed (training samples T to make every
    iterate a valid answer).

The output projection is zero-initialised, so adding ``refiner(x)`` to a frozen
checkpoint's pair representation leaves its outputs unchanged at initialisation.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_sinkhorn(logits: torch.Tensor, mask: torch.Tensor, iters: int = 5, tau: float = 1.0) -> torch.Tensor:
    """Soft one-to-one assignment over a masked [N, M] grid (rows sum to 1, columns to <= 1)."""
    neg = torch.finfo(logits.dtype).min / 4
    log_p = torch.where(mask, logits / tau, torch.full_like(logits, neg))
    for _ in range(int(iters)):
        log_p = log_p - torch.logsumexp(log_p, dim=1, keepdim=True)
        col = torch.logsumexp(log_p, dim=0, keepdim=True)
        log_p = log_p - torch.clamp(col, min=0.0)  # only shrink over-claimed columns
    p = torch.exp(log_p) * mask
    return p


class _AxisAttention(nn.Module):
    """Pre-norm multi-head attention along one axis of the [N, M, h] grid."""

    def __init__(self, width: int, heads: int, reference_keys: float, spatial_bias: bool = False):
        super().__init__()
        self.heads = int(heads)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.log_ref = math.log(max(float(reference_keys), 2.0))
        self.spatial_bias = bool(spatial_bias)
        if self.spatial_bias:
            # Per-head learnable spatial distance decay for competing frontiers (init near soft locality)
            self.spatial_decay_raw = nn.Parameter(torch.zeros(self.heads))
        else:
            self.spatial_decay_raw = None

    def forward(
        self,
        h: torch.Tensor,
        key_mask: torch.Tensor,
        pair_dist: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # h: [B, L, width] sequences along the attended axis; key_mask: [B, L]
        b, length, width = h.shape
        dh = width // self.heads
        q, k, v = self.qkv(self.norm(h)).view(b, length, 3, self.heads, dh).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B, H, L, dh]
        n_keys = key_mask.sum(-1).clamp_min(2).to(h.dtype)  # [B]
        scale = (torch.log(n_keys) / self.log_ref).view(b, 1, 1, 1) / math.sqrt(dh)
        att = (q @ k.transpose(-1, -2)) * scale
        if (
            self.spatial_decay_raw is not None
            and pair_dist is not None
            and tuple(pair_dist.shape) == (length, length)
        ):
            decay = F.softplus(self.spatial_decay_raw).to(h.dtype).view(1, self.heads, 1, 1)
            att = att - decay * pair_dist.to(device=h.device, dtype=h.dtype).view(1, 1, length, length)
        att = att.masked_fill(~key_mask.view(b, 1, 1, length), float("-inf"))
        att = torch.softmax(att, dim=-1)
        att = torch.nan_to_num(att, nan=0.0)  # rows with no valid key
        y = (att @ v).transpose(1, 2).reshape(b, length, width)
        return self.out(y)


class PairGridRefiner(nn.Module):
    def __init__(
        self,
        input_dim: int,
        width: int = 64,
        heads: int = 4,
        base_loops: int = 3,
        max_loops: int = 8,
        reference_robots: float = 3.0,
        reference_frontiers: float = 6.0,
        sinkhorn_iters: int = 5,
        claim_sigma: float = 0.08,
        attn_res: bool = False,
        spatial_bias: bool = False,
    ):
        super().__init__()
        self.base_loops, self.max_loops = int(base_loops), int(max_loops)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.attn_res = bool(attn_res)
        self.spatial_bias = bool(spatial_bias)
        self.inp = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, width))
        self.row_attn = _AxisAttention(width, heads, reference_frontiers, spatial_bias=self.spatial_bias)
        self.col_attn = _AxisAttention(width, heads, reference_robots, spatial_bias=False)
        self.probe = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.claim = nn.Sequential(nn.Linear(4, width), nn.GELU(), nn.Linear(width, width))
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.log_sigma = nn.Parameter(torch.tensor(math.log(claim_sigma)))
        if self.attn_res:
            # Depth-wise Attention Residuals (AttnRes, 2026): prevents representation dilution
            # across T=3..8 weight-shared loops by dynamically attending over [h_0, ..., h_t].
            self.depth_key_norm = nn.LayerNorm(width)
            self.depth_query = nn.Linear(width, width, bias=False)
            self.depth_out_query = nn.Parameter(torch.zeros(width))
        else:
            self.depth_key_norm = None
            self.depth_query = None
            self.depth_out_query = None
        self.out = nn.Linear(width, input_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _depth_attend(self, hist: list[torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        """Attention Residual aggregation over depth states hist=[h_0..h_t] -> [N, M, width]."""
        stacked = torch.stack(hist, dim=0)  # [S, N, M, W]
        keys = self.depth_key_norm(stacked)
        scale = 1.0 / math.sqrt(float(stacked.size(-1)))
        if query.dim() == 1:
            logits = torch.einsum("w,snmw->snm", query, keys) * scale
        else:
            logits = torch.einsum("nmw,snmw->snm", query, keys) * scale
        w = torch.softmax(logits, dim=0).unsqueeze(-1)  # [S, N, M, 1]
        return (w * stacked).sum(dim=0)

    def attach_extra_evidence(self, extra_dim: int) -> None:
        """v12: add zero-initialised per-pair evidence channels (e.g. camera hazard embedding).

        Called after construction so a refiner without extra evidence keeps the exact
        v11 parameter set / RNG order.  ``extra_in`` maps the evidence into the refiner's
        hidden width and is added to the projected pair token before the first loop; it is
        bias-free and zero-initialised, so the refiner output is unchanged at attach time and
        an all-zero evidence tensor (camera off / dropped) contributes exactly nothing.
        """
        extra_dim = int(extra_dim)
        if extra_dim <= 0:
            raise ValueError("extra evidence dim must be positive")
        width = self.inp[1].out_features
        ref = self.inp[1].weight
        self.extra_in = nn.Linear(extra_dim, width, bias=False).to(device=ref.device, dtype=ref.dtype)
        nn.init.zeros_(self.extra_in.weight)

    def loops_for(self, num_robots: int) -> int:
        return min(self.max_loops, self.base_loops + max(math.ceil(math.log2(max(int(num_robots), 2))) - 1, 0))

    def forward(
        self,
        pair: torch.Tensor,                 # [N, M, input_dim]
        mask: torch.Tensor,                 # [N, M] bool, valid pairs
        frontier_xy: Optional[torch.Tensor] = None,  # [M, 2] normalised positions
        loops: Optional[int] = None,
        extra: Optional[torch.Tensor] = None,  # [N, M, extra_dim] (v12 camera evidence), needs attach_extra_evidence
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        n, m, _ = pair.shape
        mask = mask.bool()
        if n == 0 or m == 0 or not bool(mask.any()):
            return torch.zeros_like(pair), {"loops": torch.tensor(0)}
        t_loops = int(loops) if loops is not None else self.loops_for(n)
        h = self.inp(pair)
        if extra is not None:
            extra_in = getattr(self, "extra_in", None)
            if extra_in is None:
                raise ValueError("pair-grid refiner received extra evidence but attach_extra_evidence was not called")
            h = h + extra_in(extra.to(h.dtype)) * mask.unsqueeze(-1).to(h.dtype)
        if frontier_xy is not None:
            dist = torch.cdist(frontier_xy.to(h.dtype), frontier_xy.to(h.dtype))  # [M, M]
        else:
            dist = None
        others = 1.0 - torch.eye(n, device=pair.device, dtype=h.dtype)  # [N, N]
        p = torch.zeros((n, m), device=pair.device, dtype=h.dtype)
        hist = [h] if self.attn_res else None
        probe_logits_list = []
        for _ in range(max(t_loops, 1)):
            h_step = self._depth_attend(hist, self.depth_query(h)) if (self.attn_res and len(hist) > 1) else h
            h_step = h_step + self.row_attn(h_step, mask, pair_dist=dist)         # over frontiers of each robot
            h_step = h_step + self.col_attn(h_step.transpose(0, 1), mask.t()).transpose(0, 1)  # over robots of each frontier
            logits = self.probe(h_step).squeeze(-1)
            probe_logits_list.append(logits)
            p = masked_sinkhorn(logits, mask, iters=self.sinkhorn_iters)
            col_others = others @ p                                               # [N, M]: sum_{k!=i} P[k, j]
            if dist is not None:
                kern = torch.exp(-dist / torch.exp(self.log_sigma))               # [M, M]
                near_others = col_others @ kern                                   # sum_{k!=i} sum_j' P[k,j'] K(j',j)
                own_near = p @ kern
            else:
                near_others = col_others
                own_near = p
            feats = torch.stack([col_others, near_others, p, own_near], dim=-1)
            h_step = h_step + self.claim(feats) * mask.unsqueeze(-1)
            h = h_step + self.ffn(h_step)
            if self.attn_res:
                hist.append(h)
        h_out = self._depth_attend(hist, self.depth_out_query) if self.attn_res else h
        delta = self.out(h_out) * mask.unsqueeze(-1)
        return delta, {
            "loops": torch.tensor(t_loops),
            "soft_assignment": p,
            "probe_logits_list": probe_logits_list,
        }


class PairGridDecisionHead(PairGridRefiner):
    """Decision layer over the pair grid that reads all consequence-head predictions.

    Input per pair: the trunk representation ``score_mid`` concatenated with the head
    evidence (row-standardised coverage gain and travel cost, communication risk,
    switching risk + availability, and optionally the 5th blind-spot hazard cost +
    exact zero masking when camera is off/dropped).  The same looped row/column/claim
    block (with optional AttnRes + spatial bias) mixes pairs across robots and frontiers;
    a zero-initialised linear readout turns the result into an additive score correction.
    """

    EVIDENCE_DIM = 5

    def __init__(self, trunk_dim: int, include_hazard: bool = False, detach_consequences: bool = False, **kwargs):
        self.include_hazard = bool(include_hazard)
        self.detach_consequences = bool(detach_consequences)
        ev_dim = 6 if self.include_hazard else self.EVIDENCE_DIM
        super().__init__(int(trunk_dim) + ev_dim, **kwargs)
        width = self.out.in_features
        self.out = nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def _row_standardise(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.to(x.dtype)
        cnt = m.sum(1, keepdim=True).clamp_min(1.0)
        mean = (x * m).sum(1, keepdim=True) / cnt
        var = (((x - mean) * m) ** 2).sum(1, keepdim=True) / cnt
        return ((x - mean) / var.clamp_min(1e-6).sqrt()) * m

    def evidence(
        self,
        gain,
        travel,
        comm,
        switch,
        switch_available,
        mask,
        hazard_cost=None,
        hazard_available=None,
    ):
        f = [
            self._row_standardise(torch.nan_to_num(gain.float()), mask),
            self._row_standardise(torch.nan_to_num(travel.float()), mask),
            torch.nan_to_num(comm.float()).clamp(0, 1) * mask,
            torch.nan_to_num(switch.float()).clamp(0, 1) * mask * switch_available.float(),
            switch_available.float() * mask,
        ]
        if self.include_hazard:
            if hazard_cost is not None and hazard_available is not None:
                h_avail = hazard_available.to(dtype=torch.bool, device=mask.device) & mask.to(dtype=torch.bool)
                h_norm = self._row_standardise(torch.nan_to_num(hazard_cost.float()), mask) * h_avail.float()
            else:
                h_norm = torch.zeros_like(f[0])
            f.append(h_norm)
        return torch.stack(f, dim=-1)

    def forward(self, score_mid, mask, evidence, frontier_xy=None, loops=None):  # type: ignore[override]
        tokens = torch.cat([score_mid, evidence.to(score_mid.dtype)], dim=-1)
        delta, info = super().forward(tokens, mask, frontier_xy, loops=loops)
        if delta.shape[-1] != 1:  # empty-grid early return of the parent keeps the token width
            return torch.zeros(mask.shape, dtype=score_mid.dtype, device=score_mid.device), info
        return delta.squeeze(-1) * mask.to(delta.dtype), info
