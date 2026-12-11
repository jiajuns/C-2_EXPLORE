"""Budgeted stratified sampled joint teacher for 3/4-robot label production.

Standalone implementation of design doc section 5.3.2 that does NOT modify
``team_choice_sampler``.  The environment is abstracted behind an
``evaluate_fn(action) -> float`` callback so the module is unit-testable on
synthetic return tables and can later be bound to real branch execution.

Action encoding: a tuple of column indices over the extended decision space
``[N, M+N]`` where column ``M+i`` is robot ``i``'s private KEEP/NOOP action.
Shared (active) columns are used at most once per action.

DEADLINE-MODE NOTE: 3/4R sampled-teacher claims stay deferred; this module
exists so the mechanism is implemented and calibratable, not to unfreeze the
paper scope.  Sampled outputs carry ``sampled_`` prefixes and must never be
reported under exact-label names (doc section 5.3.2 tilde contract).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from graph_scorer.rl.matching_ppo import (
    build_private_extended_mask,
    enumerate_private_matchings,
)

Action = Tuple[int, ...]

STRATUM_PRIORITY = ("force", "anchor", "proxy", "uniform", "refine")


@dataclass
class SampledJointTeacherConfig:
    budget_base: int = 80
    budget_per_edge: int = 4
    support_target: int = 4
    quota_anchor: float = 0.10
    quota_force: float = 0.30
    quota_proxy: float = 0.20
    quota_uniform: float = 0.15
    quota_refine: float = 0.25
    seed: int = 0

    def validate(self) -> None:
        quotas = (
            self.quota_anchor,
            self.quota_force,
            self.quota_proxy,
            self.quota_uniform,
            self.quota_refine,
        )
        if any(q < 0.0 for q in quotas) or abs(sum(quotas) - 1.0) > 1.0e-9:
            raise ValueError("stratum quotas must be non-negative and sum to 1")
        if self.budget_base <= 0 or self.budget_per_edge < 0:
            raise ValueError("budget terms must be positive")
        if self.support_target <= 0:
            raise ValueError("support_target must be positive")


def count_private_matchings(extended_mask: torch.Tensor) -> int:
    """Exact count of legal matchings without materialising them."""

    rows = extended_mask.detach().cpu()
    num_robots = rows.shape[0]
    num_shared = rows.shape[1] - num_robots

    def visit(robot: int, used: frozenset) -> int:
        if robot == num_robots:
            return 1
        total = 0
        for column in torch.nonzero(rows[robot], as_tuple=False).flatten().tolist():
            if column < num_shared and column in used:
                continue
            if column < num_shared:
                total += visit(robot + 1, used | {column})
            else:
                total += visit(robot + 1, used)
        return total

    return visit(0, frozenset())


def _count_with_edge(
    extended_mask: torch.Tensor, robot: int, column: int, positive: bool
) -> int:
    """Count matchings with ``a_robot == column`` (positive) or ``!=``."""

    rows = extended_mask.detach().cpu().clone()
    if positive:
        keep = torch.zeros_like(rows[robot])
        keep[column] = rows[robot, column]
        rows[robot] = keep
    else:
        rows[robot, column] = False
    if not bool(rows[robot].any()):
        return 0
    return count_private_matchings(rows)


class SampledJointTeacher:
    """Budgeted stratified sampler producing tilde max-marginal labels."""

    def __init__(self, config: Optional[SampledJointTeacherConfig] = None) -> None:
        self.config = config or SampledJointTeacherConfig()
        self.config.validate()

    # ------------------------------------------------------------------
    # proposal helpers (must never see returns except the refine stratum)
    # ------------------------------------------------------------------

    def _random_completion(
        self,
        rows: torch.Tensor,
        num_shared: int,
        rng: random.Random,
        pinned: Optional[Tuple[int, int]] = None,
        forbidden: Optional[Tuple[int, int]] = None,
    ) -> Optional[Action]:
        num_robots = rows.shape[0]
        order = list(range(num_robots))
        rng.shuffle(order)
        chosen: Dict[int, int] = {}
        used: set = set()
        if pinned is not None:
            robot, column = pinned
            chosen[robot] = column
            if column < num_shared:
                used.add(column)
        for robot in order:
            if robot in chosen:
                continue
            options = [
                c
                for c in torch.nonzero(rows[robot], as_tuple=False)
                .flatten()
                .tolist()
                if not (c < num_shared and c in used)
            ]
            if forbidden is not None and forbidden[0] == robot:
                options = [c for c in options if c != forbidden[1]]
            if not options:
                return None
            column = rng.choice(options)
            chosen[robot] = column
            if column < num_shared:
                used.add(column)
        return tuple(chosen[r] for r in range(num_robots))

    def _greedy_by_rule(
        self,
        rows: torch.Tensor,
        num_shared: int,
        rule_scores: torch.Tensor,
        maximize: bool,
    ) -> Action:
        num_robots = rows.shape[0]
        used: set = set()
        chosen: List[int] = []
        for robot in range(num_robots):
            options = [
                c
                for c in torch.nonzero(rows[robot], as_tuple=False)
                .flatten()
                .tolist()
                if not (c < num_shared and c in used)
            ]
            def key(c: int) -> float:
                if c < num_shared:
                    return float(rule_scores[robot, c])
                return float("-inf") if maximize else float("inf")
            column = max(options, key=key) if maximize else min(options, key=key)
            chosen.append(column)
            if column < num_shared:
                used.add(column)
        return tuple(chosen)

    # ------------------------------------------------------------------
    # main entry
    # ------------------------------------------------------------------

    def collect(
        self,
        valid_mask: torch.Tensor,
        evaluate_fn: Callable[[Action], float],
        anchor_actions: Optional[Sequence[Action]] = None,
        rule_scores: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        cfg = self.config
        extended_mask = build_private_extended_mask(valid_mask)
        rows = extended_mask.detach().cpu()
        num_robots, num_columns = rows.shape
        num_shared = num_columns - num_robots
        legal_edges = int(valid_mask.sum().item())
        total_actions = count_private_matchings(extended_mask)
        budget = min(total_actions, cfg.budget_base + cfg.budget_per_edge * legal_edges)
        rng = random.Random(cfg.seed)

        proposal_sources: Dict[Action, set] = {}
        stratum_stats = {
            name: {"requested": 0, "unique": 0, "accepted": 0}
            for name in STRATUM_PRIORITY
        }

        def propose(action: Optional[Action], stratum: str) -> None:
            stratum_stats[stratum]["requested"] += 1
            if action is None:
                return
            if action not in proposal_sources:
                proposal_sources[action] = set()
                stratum_stats[stratum]["unique"] += 1
            proposal_sources[action].add(stratum)

        exact_mode = total_actions <= budget
        if exact_mode:
            for row in enumerate_private_matchings(extended_mask).tolist():
                propose(tuple(int(v) for v in row), "force")
        else:
            # Stratum: anchors.
            for action in list(anchor_actions or [])[
                : max(1, int(cfg.quota_anchor * budget))
            ]:
                propose(tuple(int(v) for v in action), "anchor")
            # Stratum: per-edge force-in / force-out (hard support constraint).
            for robot in range(num_robots):
                for column in torch.nonzero(rows[robot], as_tuple=False).flatten().tolist():
                    for _ in range(cfg.support_target):
                        propose(
                            self._random_completion(
                                rows, num_shared, rng, pinned=(robot, column)
                            ),
                            "force",
                        )
                        propose(
                            self._random_completion(
                                rows, num_shared, rng, forbidden=(robot, column)
                            ),
                            "force",
                        )
            # Stratum: frozen-rule proxies (near/far style greedy + perturbations).
            if rule_scores is not None:
                for maximize in (True, False):
                    base = self._greedy_by_rule(rows, num_shared, rule_scores, maximize)
                    propose(base, "proxy")
                    for _ in range(max(1, int(cfg.quota_proxy * budget) // 2 - 1)):
                        propose(
                            self._random_completion(
                                rows,
                                num_shared,
                                rng,
                                pinned=(
                                    rng.randrange(num_robots),
                                    base[rng.randrange(num_robots)],
                                )
                                if rng.random() < 0.5
                                else None,
                            ),
                            "proxy",
                        )
            # Stratum: uniform random legal actions.
            for _ in range(max(1, int(cfg.quota_uniform * budget))):
                propose(self._random_completion(rows, num_shared, rng), "uniform")

        # Evaluate the pre-refinement proposal set.  The refine stratum keeps
        # its preregistered share of the budget (doc 5.3.2 balance rule).
        refine_share = 0 if exact_mode else int(cfg.quota_refine * budget)
        pre_budget = max(1, budget - refine_share)
        ordered = list(proposal_sources.keys())[:pre_budget]
        returns: Dict[Action, float] = {}
        for action in ordered:
            returns[action] = float(evaluate_fn(action))

        # Stratum: refinement around best-observed (only stratum seeing returns).
        pre_refine_actions = set(returns)
        if not exact_mode and returns:
            refine_budget = max(0, budget - len(returns))
            best_action = max(returns, key=returns.get)
            candidates: List[Action] = []
            for robot in range(num_robots):
                for column in torch.nonzero(rows[robot], as_tuple=False).flatten().tolist():
                    if column == best_action[robot]:
                        continue
                    used = {
                        c for r, c in enumerate(best_action) if r != robot and c < num_shared
                    }
                    if column < num_shared and column in used:
                        continue
                    mutated = list(best_action)
                    mutated[robot] = column
                    candidates.append(tuple(mutated))
            rng.shuffle(candidates)
            for action in candidates[:refine_budget]:
                if action in pre_refine_actions:
                    continue
                propose(action, "refine")
                if action not in returns and (
                    proposal_sources.get(action, set()) <= {"refine"}
                ):
                    returns[action] = float(evaluate_fn(action))

        proposal_owner: Dict[Action, str] = {}
        for action in returns:
            owner = next(
                s for s in STRATUM_PRIORITY if s in proposal_sources.get(action, {"force"})
            )
            proposal_owner[action] = owner
            stratum_stats[owner]["accepted"] += 1

        # ------------------------------------------------------------------
        # tilde label assembly with feasibility / measured / train masks
        # ------------------------------------------------------------------
        neg_inf = float("-inf")
        m_plus = torch.full((num_robots, num_columns), neg_inf)
        m_minus = torch.full((num_robots, num_columns), neg_inf)
        n_plus = torch.zeros((num_robots, num_columns), dtype=torch.long)
        n_minus = torch.zeros((num_robots, num_columns), dtype=torch.long)
        for action, value in returns.items():
            for robot in range(num_robots):
                column = action[robot]
                m_plus[robot, column] = max(float(m_plus[robot, column]), value)
                n_plus[robot, column] += 1
                for other in torch.nonzero(rows[robot], as_tuple=False).flatten().tolist():
                    if other != column:
                        m_minus[robot, other] = max(
                            float(m_minus[robot, other]), value
                        )
                        n_minus[robot, other] += 1

        feasible_plus = torch.zeros_like(extended_mask)
        feasible_minus = torch.zeros_like(extended_mask)
        support_plus = torch.zeros((num_robots, num_columns), dtype=torch.long)
        support_minus = torch.zeros((num_robots, num_columns), dtype=torch.long)
        for robot in range(num_robots):
            for column in torch.nonzero(rows[robot], as_tuple=False).flatten().tolist():
                k_plus = _count_with_edge(extended_mask, robot, column, True)
                k_minus = _count_with_edge(extended_mask, robot, column, False)
                feasible_plus[robot, column] = k_plus > 0
                feasible_minus[robot, column] = k_minus > 0
                support_plus[robot, column] = min(cfg.support_target, k_plus)
                support_minus[robot, column] = min(cfg.support_target, k_minus)

        measured_plus = feasible_plus & (n_plus >= 1)
        measured_minus = feasible_minus & (n_minus >= 1)
        train_plus = feasible_plus & (n_plus >= support_plus)
        train_minus = feasible_minus & (n_minus >= support_minus)
        advantage = torch.where(
            measured_plus & measured_minus,
            m_plus - m_minus,
            torch.zeros_like(m_plus),
        )
        best_action = max(returns, key=returns.get) if returns else None
        complete = bool(
            torch.equal(train_plus, feasible_plus)
            and torch.equal(train_minus, feasible_minus)
        )
        return {
            "mode": "exact" if exact_mode else "sampled",
            "budget": int(budget),
            "action_count_total": int(total_actions),
            "action_count_evaluated": int(len(returns)),
            "coverage_ratio": float(len(returns)) / float(total_actions),
            "sampled_m_plus": m_plus,
            "sampled_m_minus": m_minus,
            "sampled_advantage": advantage,
            "mplus_feasible_mask": feasible_plus,
            "mminus_feasible_mask": feasible_minus,
            "mplus_measured_mask": measured_plus,
            "mminus_measured_mask": measured_minus,
            "mplus_mask": train_plus,
            "mminus_mask": train_minus,
            "edge_positive_sample_count": n_plus,
            "edge_negative_sample_count": n_minus,
            "best_observed_assignment": (
                torch.tensor(best_action, dtype=torch.long)
                if best_action is not None
                else None
            ),
            "best_observed_return": (
                float(returns[best_action]) if best_action is not None else None
            ),
            "snapshot_support_complete": complete,
            "stratum_stats": stratum_stats,
            "proposal_owner": dict(proposal_owner),
            "returns_by_action": {
                tuple(k): float(v) for k, v in returns.items()
            },
        }
