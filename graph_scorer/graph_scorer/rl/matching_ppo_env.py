"""Lite-env binding for matching-residual PPO (activation-gated).

Thin composition of the Gate-P1 pilot's frozen decision seam and the
matching PPO components: the frozen scorer provides the [N, M+N] branch
matrix through the ordinary rollout path, the residual actor perturbs it,
one legal matching is sampled from the exact Gibbs distribution, and the
environment executes it through ``step_targets``.  Rewards are true-free
coverage deltas; per-episode reward-to-go is written back into storage so
PPO targets follow the gamma=1 episode-return contract of doc 12.3.2.

IMPLEMENTATION-UNFROZEN / ACTIVATION-GATED: smoke use only until Gate-P1
passes; never imported by deployment code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from graph_scorer.rl.matching_ppo import (
    MatchingPPORolloutStorage,
    StructuredPPOTrainer,
)
from graph_scorer.teacher.joint_projection import enumerate_exact_joint_actions


@dataclass(frozen=True)
class _ActionShim:
    """Minimal RankedAction-compatible carrier for pilot helpers."""

    columns: tuple
    one_step_score: float = 0.0


def build_cell_features(
    scores: torch.Tensor, active_column_count: int
) -> torch.Tensor:
    """Compact per-cell features independent of the frontier count.

    Channels: z-normalised branch score, private-column flag, normalised
    robot index, within-row score rank (normalised).  Fixed width 4 so the
    residual actor works across scenes with varying M.
    """

    num_robots, num_columns = scores.shape
    value = scores.to(torch.float32)
    flat = value[torch.isfinite(value)]
    center = flat.mean() if flat.numel() else torch.tensor(0.0)
    scale = flat.std(unbiased=False) if flat.numel() > 1 else torch.tensor(1.0)
    z = (value - center) / (scale + 1.0e-6)
    z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    is_private = torch.zeros_like(value)
    is_private[:, active_column_count:] = 1.0
    robot_idx = (
        torch.arange(num_robots, dtype=torch.float32)
        .view(-1, 1)
        .expand(num_robots, num_columns)
        / max(1, num_robots - 1)
    )
    rank = torch.argsort(torch.argsort(z, dim=1), dim=1).to(torch.float32)
    rank = rank / max(1, num_columns - 1)
    return torch.stack((z, is_private, robot_idx, rank), dim=-1)


FEATURE_DIM = 4


def collect_matching_ppo_episode(
    env: Any,
    model: Any,
    device: torch.device,
    trainer: StructuredPPOTrainer,
    storage: MatchingPPORolloutStorage,
    *,
    max_steps: int,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, Any]:
    """Roll one episode with the sampled Gibbs policy; store PPO targets."""

    # Local imports keep graph_scorer importable without the script package.
    from scripts.run_longterm_headroom_pilot import (
        _coverage,
        _live_decision_state,
        _step_targets,
        _target_map,
    )

    start_index = len(storage)
    rewards_raw: List[float] = []
    _, coverage_before = _coverage(env)
    executed = []
    for _ in range(int(max_steps)):
        state = _live_decision_state(env, model=model, device=device)
        branch = state.scores.to(torch.float32)
        mask = state.valid_mask
        table = enumerate_exact_joint_actions(
            mask,
            active_column_count=state.active_column_count,
            private_column_semantic=state.private_semantics,
            physical_target_ids=state.physical_target_ids,
            allow_noop=True,
            require_at_least_one_action=False,
        )
        features = build_cell_features(branch, state.active_column_count)
        with torch.no_grad():
            final = trainer.final_scores(branch, features, mask)
            log_probs = trainer.policy.log_probs(final, table)
            index = trainer.policy.sample(final, table, generator=generator)
            pooled = features.mean(dim=(0, 1))
            value, _ = trainer.critic(pooled, trainer.critic.initial_state())
        action = _ActionShim(tuple(int(v) for v in table[index].tolist()))
        target_map = _target_map(action, state, list(env.robot_names))
        before = coverage_before
        done = _step_targets(env, target_map)
        _, coverage_before = _coverage(env)
        reward = float(coverage_before - before)
        rewards_raw.append(reward)
        executed.append(action.columns)
        storage.add(
            features,
            branch,
            mask,
            table,
            index,
            float(log_probs[index]),
            reward,
            float(value),
        )
        if done:
            break

    # Rewrite this episode's rewards as reward-to-go so the storage's
    # per-entry return equals the gamma=1 episode-return PPO target.
    suffix = 0.0
    for offset in range(len(rewards_raw) - 1, -1, -1):
        suffix += rewards_raw[offset]
        storage.rewards[start_index + offset] = float(suffix)
    return {
        "steps": len(rewards_raw),
        "coverage_gain": float(sum(rewards_raw)),
        "executed_actions": executed,
    }
