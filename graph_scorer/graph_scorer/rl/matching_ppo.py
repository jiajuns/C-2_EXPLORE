"""Matching-residual PPO over the deployed score-matrix contract.

Implements the frozen mechanism of design doc section 12.3.2 as new,
default-off components:

1. ``enumerate_private_matchings``: legal joint assignments over the
   ``[N, M+N]`` decision matrix where column ``M+i`` is robot ``i``'s
   private KEEP/NOOP action.  Every robot selects exactly one column;
   shared (active) columns are used at most once.
2. ``MatchingGibbsPolicy``: exact Gibbs distribution over legal matchings
   with temperature ``tau_ref``; MAP decoding is plain Hungarian on the
   same matrix, so training probability and deployment share one contract.
3. ``ResidualScoreActor``: bounded, row-degauged, zero-initialised matrix
   residual ``delta_S = alpha * P_row[tanh g(features)]``.
4. ``TeamRecurrentCritic``: team-level recurrent state-value estimator.
5. ``MatchingPPORolloutStorage`` / ``StructuredPPOTrainer``: clipped PPO
   with exact matching log-probs and an exact reference-KL penalty to the
   frozen branch policy.

IMPLEMENTATION-UNFROZEN / ACTIVATION-GATED: per the amended contract these
classes may exist and be tested, but they must not run in any formal
experiment before Gate-P1 passes.  Nothing here is imported by the
deployment path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from graph_scorer.assignment import solve_assignment


def build_private_extended_mask(valid_mask: torch.Tensor) -> torch.Tensor:
    """Extend an active-pair mask ``[N, M]`` to ``[N, M+N]`` private columns.

    Column ``M+i`` is legal only for robot ``i`` and is always available,
    which encodes the KEEP/NOOP contract of design doc section 4.5.
    """

    if valid_mask.dim() != 2 or valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be a bool tensor with shape [N, M]")
    num_robots, num_frontiers = valid_mask.shape
    private = torch.eye(num_robots, dtype=torch.bool, device=valid_mask.device)
    return torch.cat((valid_mask, private), dim=1)


def enumerate_private_matchings(extended_mask: torch.Tensor) -> torch.Tensor:
    """Enumerate all legal joint matchings for a ``[N, M+N]`` mask.

    Returns a ``[A, N]`` long tensor of column indices.  Shared columns
    (``< M``) may be used at most once; private columns are per-robot by
    construction of the mask.  The all-private matching is legal, matching
    the ``allow_noop=True, require_at_least_one_action=False`` contract.
    """

    if extended_mask.dim() != 2 or extended_mask.dtype != torch.bool:
        raise ValueError("extended_mask must be a bool tensor [N, M+N]")
    num_robots = extended_mask.shape[0]
    num_columns = extended_mask.shape[1]
    num_shared = num_columns - num_robots
    if num_shared < 0:
        raise ValueError("extended_mask must contain one private column per robot")
    rows = extended_mask.detach().cpu()
    for robot in range(num_robots):
        if not bool(rows[robot, num_shared + robot]):
            raise ValueError("private column must be legal for its own robot")

    results: List[List[int]] = []
    current: List[int] = []
    used_shared: set = set()

    def visit(robot: int) -> None:
        if robot == num_robots:
            results.append(list(current))
            return
        choices = torch.nonzero(rows[robot], as_tuple=False).flatten().tolist()
        for column in choices:
            if column < num_shared and column in used_shared:
                continue
            current.append(int(column))
            if column < num_shared:
                used_shared.add(int(column))
            visit(robot + 1)
            if column < num_shared:
                used_shared.remove(int(column))
            current.pop()

    visit(0)
    return torch.tensor(results, dtype=torch.long, device=extended_mask.device)


class MatchingGibbsPolicy:
    """Exact Gibbs distribution over enumerated legal matchings."""

    def __init__(self, tau_ref: float = 1.0) -> None:
        if float(tau_ref) <= 0.0:
            raise ValueError("tau_ref must be positive")
        self.tau_ref = float(tau_ref)

    def joint_logits(
        self, decision_scores: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        if decision_scores.dim() != 2:
            raise ValueError("decision_scores must have shape [N, M+N]")
        num_robots = decision_scores.shape[0]
        if actions.dim() != 2 or actions.shape[1] != num_robots:
            raise ValueError("actions must have shape [A, N]")
        robot_ids = torch.arange(num_robots, device=decision_scores.device)
        selected = decision_scores[robot_ids.unsqueeze(0), actions]
        return selected.sum(dim=-1) / self.tau_ref

    def log_probs(
        self, decision_scores: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        logits = self.joint_logits(decision_scores, actions)
        return logits - torch.logsumexp(logits, dim=0)

    def sample(
        self,
        decision_scores: torch.Tensor,
        actions: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> int:
        probs = self.log_probs(decision_scores, actions).exp()
        index = torch.multinomial(probs, num_samples=1, generator=generator)
        return int(index.item())

    def entropy(
        self, decision_scores: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        log_p = self.log_probs(decision_scores, actions)
        return -(log_p.exp() * log_p).sum()

    def kl_to(
        self,
        decision_scores_p: torch.Tensor,
        decision_scores_q: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Exact ``KL(p || q)`` over the shared enumerated action table."""

        log_p = self.log_probs(decision_scores_p, actions)
        log_q = self.log_probs(decision_scores_q, actions)
        return (log_p.exp() * (log_p - log_q)).sum()

    @staticmethod
    def map_assignment(
        decision_scores: torch.Tensor, extended_mask: torch.Tensor
    ) -> torch.Tensor:
        """MAP decoding = Hungarian on the same matrix (deployment contract)."""

        result = solve_assignment(
            decision_scores.detach().cpu().numpy(),
            extended_mask.detach().cpu().numpy(),
            maximize=True,
        )
        num_robots = decision_scores.shape[0]
        assignment = torch.full((num_robots,), -1, dtype=torch.long)
        for robot, column in result["assignments"].items():
            assignment[int(robot)] = int(column)
        if bool((assignment < 0).any()):
            raise RuntimeError(
                "Hungarian must assign every robot under the private-column mask"
            )
        return assignment


class ResidualScoreActor(nn.Module):
    """Bounded, row-degauged, zero-initialised matrix residual."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 64,
        alpha: float = 1.0,
        context_dim: int = 0,
    ) -> None:
        super().__init__()
        if feature_dim <= 0 or hidden_dim <= 0 or alpha < 0.0 or context_dim < 0:
            raise ValueError("invalid ResidualScoreActor configuration")
        self.alpha = float(alpha)
        self.context_dim = int(context_dim)
        self.net = nn.Sequential(
            nn.Linear(feature_dim + context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        final = self.net[-1]
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(
        self,
        features: torch.Tensor,
        extended_mask: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if features.dim() != 3:
            raise ValueError("features must have shape [N, M+N, D]")
        if tuple(extended_mask.shape) != tuple(features.shape[:2]):
            raise ValueError("extended_mask must match features leading shape")
        value = features
        if self.context_dim:
            if context is None or context.shape[-1] != self.context_dim:
                raise ValueError("context must have shape [context_dim]")
            expanded = context.view(1, 1, -1).expand(
                features.shape[0], features.shape[1], -1
            )
            value = torch.cat((features, expanded), dim=-1)
        raw = torch.tanh(self.net(value).squeeze(-1)) * self.alpha
        raw = raw.masked_fill(~extended_mask, 0.0)
        # Row de-gauge: subtract the mean over legal columns so the residual
        # carries no per-row constant (unidentifiable under matching).
        legal_counts = extended_mask.sum(dim=1).clamp_min(1).to(raw.dtype)
        row_mean = raw.sum(dim=1) / legal_counts
        raw = raw - row_mean.unsqueeze(1)
        return raw.masked_fill(~extended_mask, 0.0)


class TeamRecurrentCritic(nn.Module):
    """Team-level recurrent state-value estimator."""

    def __init__(self, feature_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.cell = nn.GRUCell(feature_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.hidden_dim = int(hidden_dim)

    def initial_state(self, device: Optional[torch.device] = None) -> torch.Tensor:
        return torch.zeros(1, self.hidden_dim, device=device)

    def forward(
        self, pooled_features: torch.Tensor, hidden: torch.Tensor
    ) -> tuple:
        next_hidden = self.cell(pooled_features.view(1, -1), hidden)
        value = self.head(next_hidden).squeeze()
        return value, next_hidden


@dataclass
class MatchingPPORolloutStorage:
    """Flat storage for exact-matching PPO transitions."""

    features: List[torch.Tensor] = field(default_factory=list)
    branch_scores: List[torch.Tensor] = field(default_factory=list)
    extended_masks: List[torch.Tensor] = field(default_factory=list)
    action_tables: List[torch.Tensor] = field(default_factory=list)
    action_indices: List[int] = field(default_factory=list)
    old_log_probs: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)

    def add(
        self,
        features: torch.Tensor,
        branch_scores: torch.Tensor,
        extended_mask: torch.Tensor,
        action_table: torch.Tensor,
        action_index: int,
        old_log_prob: float,
        reward: float,
        value: float,
    ) -> None:
        self.features.append(features.detach())
        self.branch_scores.append(branch_scores.detach())
        self.extended_masks.append(extended_mask.detach())
        self.action_tables.append(action_table.detach())
        self.action_indices.append(int(action_index))
        self.old_log_probs.append(float(old_log_prob))
        self.rewards.append(float(reward))
        self.values.append(float(value))

    def __len__(self) -> int:
        return len(self.rewards)

    def returns_and_advantages(self, gamma: float = 1.0) -> tuple:
        """Return one-step Monte Carlo targets for independent episodes.

        ``collect_one_step_episode`` appends complete, mutually independent
        episodes.  The flat storage has no continuation/done linkage, so
        discounting across adjacent entries would make a sample's target
        depend on the arbitrary collection order.  Keep ``gamma`` in the
        signature for API compatibility, but one-step returns are exactly
        the observed rewards.
        """

        del gamma
        returns_t = torch.tensor(self.rewards, dtype=torch.float32)
        values_t = torch.tensor(self.values, dtype=torch.float32)
        advantages = returns_t - values_t
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=False) + 1.0e-8
            )
        return returns_t, advantages

    def clear(self) -> None:
        for name in (
            "features",
            "branch_scores",
            "extended_masks",
            "action_tables",
            "action_indices",
            "old_log_probs",
            "rewards",
            "values",
        ):
            getattr(self, name).clear()


class StructuredPPOTrainer:
    """Clipped PPO with exact matching log-probs and reference-KL penalty."""

    def __init__(
        self,
        actor: ResidualScoreActor,
        critic: TeamRecurrentCritic,
        policy: MatchingGibbsPolicy,
        lr: float = 3.0e-4,
        clip_param: float = 0.2,
        kl_coef: float = 0.5,
        entropy_coef: float = 0.0,
        value_coef: float = 0.5,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.policy = policy
        self.clip_param = float(clip_param)
        self.kl_coef = float(kl_coef)
        self.entropy_coef = float(entropy_coef)
        self.value_coef = float(value_coef)
        self.optimizer = torch.optim.Adam(
            list(actor.parameters()) + list(critic.parameters()), lr=float(lr)
        )

    def final_scores(
        self,
        branch_scores: torch.Tensor,
        features: torch.Tensor,
        extended_mask: torch.Tensor,
    ) -> torch.Tensor:
        residual = self.actor(features, extended_mask)
        return branch_scores + residual

    def update(
        self, storage: MatchingPPORolloutStorage, epochs: int = 4
    ) -> Dict[str, float]:
        if len(storage) == 0:
            raise ValueError("rollout storage is empty")
        returns, advantages = storage.returns_and_advantages()
        metrics = {"policy_loss": 0.0, "value_loss": 0.0, "kl": 0.0}
        steps = 0
        for _ in range(int(epochs)):
            hidden = self.critic.initial_state()
            batch_losses = []
            for index in range(len(storage)):
                features = storage.features[index]
                branch = storage.branch_scores[index]
                mask = storage.extended_masks[index]
                table = storage.action_tables[index]
                final = self.final_scores(branch, features, mask)
                log_probs = self.policy.log_probs(final, table)
                chosen = log_probs[storage.action_indices[index]]
                ratio = torch.exp(
                    chosen - torch.tensor(storage.old_log_probs[index])
                )
                advantage = advantages[index]
                surrogate_one = ratio * advantage
                surrogate_two = torch.clamp(
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                ) * advantage
                policy_loss = -torch.min(surrogate_one, surrogate_two)
                pooled = features.mean(dim=(0, 1))
                value, hidden = self.critic(pooled, hidden)
                value_loss = torch.nn.functional.smooth_l1_loss(
                    value, returns[index]
                )
                kl = self.policy.kl_to(final, branch, table)
                entropy = self.policy.entropy(final, table)
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    + self.kl_coef * kl
                    - self.entropy_coef * entropy
                )
                batch_losses.append(loss)
                hidden = hidden.detach()
                metrics["policy_loss"] += float(policy_loss.detach())
                metrics["value_loss"] += float(value_loss.detach())
                metrics["kl"] += float(kl.detach())
                steps += 1
            # One optimizer step per epoch over the mean batch loss.
            # Per-sample Adam steps let high-frequency actions win by step
            # count regardless of advantage magnitude and drive tanh into
            # saturation; batch averaging keeps the gradient proportional
            # to p(a) * advantage as the policy gradient requires.
            self.optimizer.zero_grad()
            torch.stack(batch_losses).mean().backward()
            self.optimizer.step()
        for key in metrics:
            metrics[key] /= max(1, steps)
        return metrics


def collect_one_step_episode(
    trainer: StructuredPPOTrainer,
    storage: MatchingPPORolloutStorage,
    branch_scores: torch.Tensor,
    features: torch.Tensor,
    extended_mask: torch.Tensor,
    reward_fn: Callable[[torch.Tensor], float],
    generator: Optional[torch.Generator] = None,
) -> float:
    """Sample one matching, execute ``reward_fn`` and store the transition."""

    table = enumerate_private_matchings(extended_mask)
    with torch.no_grad():
        final = trainer.final_scores(branch_scores, features, extended_mask)
        log_probs = trainer.policy.log_probs(final, table)
        index = trainer.policy.sample(final, table, generator=generator)
        pooled = features.mean(dim=(0, 1))
        value, _ = trainer.critic(pooled, trainer.critic.initial_state())
    action = table[index]
    reward = float(reward_fn(action))
    storage.add(
        features,
        branch_scores,
        extended_mask,
        table,
        index,
        float(log_probs[index]),
        reward,
        float(value),
    )
    return reward
